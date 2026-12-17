"""PPO for many agents at once.

Every agent has its own policy and value network, its own optimizer state and its own data, so the
agents learn independently, exactly as if each were trained alone. The parameters of all agents
live in flat float32 arrays, one row per agent (`Layout` gives the offset of every weight and
bias), which the compiled kernels of ditrl.training.kernels.fused read and update, so the Python
overhead of a step is paid once for the whole group instead of once per agent.

The algorithm follows stable-baselines3's PPO (and sb3-contrib's MaskablePPO for masked actions)
with its defaults: separate policy and value networks with tanh, orthogonal initialization (gain
sqrt(2) for hidden layers, 0.01 for the policy head, 1 for the value head), Adam with eps 1e-5,
generalized advantage estimation, the clipped surrogate objective, advantages normalized per
minibatch, value loss without clipping, the gradient norm of each agent clipped separately. Masked
actions get the logit -1e8, as in sb3-contrib. A continuous action is Gaussian with a learned,
state-independent log standard deviation that starts at 0, and is clipped to [-1, 1] only when it
is executed. The entropy bonus is not implemented: every method of the plan uses ent_coef 0, and a
group with another value is refused.

torch draws the initial weights, computes the values that bootstrap a rollout and seeds the sample
order of every update, as it did when the whole trainer ran in torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ditrl.training.kernels import fused, gpu

ADAM_EPS = 1e-5       # stable-baselines3's default for PPO


@dataclass(frozen=True)
class PPOConfig:
    """stable-baselines3's PPO defaults; every agent of a group shares them."""
    learning_rate: float = 3e-4
    n_steps: int = 2048        # samples per agent and rollout (all of its environments together)
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: tuple = (64, 64)


class Layout:
    """Offsets of the weights W[in, out] and biases b[out] of an MLP in a flat parameter row."""

    def __init__(self, sizes: list[int]):
        self.sizes = np.array(sizes, np.int64)
        offsets, at = [], 0
        for i in range(len(sizes) - 1):
            offsets.append((at, at + sizes[i] * sizes[i + 1]))   # W, then b
            at += sizes[i] * sizes[i + 1] + sizes[i + 1]
        self.offsets = np.array(offsets, np.int64)
        self.size = at

    def weight(self, flat: np.ndarray, layer: int) -> np.ndarray:
        """View of W[layer] for every agent: [A, in, out]."""
        w0, b0 = self.offsets[layer]
        return flat[:, w0:b0].reshape(flat.shape[0], self.sizes[layer], self.sizes[layer + 1])

    def bias(self, flat: np.ndarray, layer: int) -> np.ndarray:
        _, b0 = self.offsets[layer]
        return flat[:, b0:b0 + self.sizes[layer + 1]]


def _orthogonal(rows: int, cols: int, gain: float, generator: torch.Generator) -> torch.Tensor:
    """torch.nn.init.orthogonal_ for a weight of shape (rows, cols), with a given generator."""
    flat = torch.randn(max(rows, cols), min(rows, cols), generator=generator, dtype=torch.float32)
    q, r = torch.linalg.qr(flat)
    q = q * torch.sign(torch.diagonal(r))
    if rows < cols:
        q = q.T
    return gain * q[:rows, :cols]


def _initialize(flat: np.ndarray, layout: Layout, gains: list[float], seeds: list[int]) -> None:
    """Orthogonal weights for every agent (layer i of the agent with seed s draws from a generator
    seeded s * 1000 + i); the biases stay 0."""
    sizes = [int(s) for s in layout.sizes]
    for i in range(len(sizes) - 1):
        w = torch.stack([_orthogonal(sizes[i + 1], sizes[i], gains[i],
                                     torch.Generator().manual_seed(int(s) * 1000 + i)).T
                         for s in seeds])
        layout.weight(flat, i)[:] = w.numpy()


class Agents:
    """The policy and value networks of A agents and their Adam state."""

    def __init__(self, n_obs: int, n_actions: int, continuous: bool, cfg: PPOConfig,
                 seeds: list[int]):
        if cfg.ent_coef != 0.0:
            raise ValueError("the compiled update has no entropy bonus (ent_coef must be 0)")
        self.cfg, self.continuous, self.n_agents = cfg, continuous, len(seeds)
        hidden = list(cfg.net_arch)
        root2 = math.sqrt(2)
        self.pi_layout = Layout([n_obs, *hidden, n_actions])
        self.vf_layout = Layout([n_obs, *hidden, 1])
        self.pi_flat = np.zeros((self.n_agents, self.pi_layout.size), np.float32)
        self.vf_flat = np.zeros((self.n_agents, self.vf_layout.size), np.float32)
        _initialize(self.pi_flat, self.pi_layout, [root2] * len(hidden) + [0.01],
                    [s * 2 for s in seeds])
        _initialize(self.vf_flat, self.vf_layout, [root2] * len(hidden) + [1.0],
                    [s * 2 + 1 for s in seeds])
        self.log_std = np.zeros((self.n_agents, n_actions), np.float32)
        self.m_pi, self.v_pi = np.zeros_like(self.pi_flat), np.zeros_like(self.pi_flat)
        self.m_vf, self.v_vf = np.zeros_like(self.vf_flat), np.zeros_like(self.vf_flat)
        self.m_ls, self.v_ls = np.zeros_like(self.log_std), np.zeros_like(self.log_std)
        self.adam_steps = np.zeros(self.n_agents, np.int64)
        self.rng = np.random.default_rng(int(seeds[0]) + 12345)
        # torch views of the value network's parameters, for `value`
        self._vf_layers = [(torch.from_numpy(self.vf_layout.weight(self.vf_flat, i)),
                            torch.from_numpy(self.vf_layout.bias(self.vf_flat, i)))
                           for i in range(len(hidden) + 1)]

    def act(self, obs: np.ndarray, masks: np.ndarray | None, deterministic: bool = False):
        """Actions, their log-probabilities and the values for obs[A, N, n_obs], with masks[A, N,
        actions] or None (fused.act). The random numbers come from this group's generator and are
        drawn even for deterministic actions."""
        o = np.ascontiguousarray(obs, np.float32)
        n_agents, n = o.shape[0], o.shape[1]
        n_act = int(self.pi_layout.sizes[-1])
        has_masks = masks is not None
        m = masks if has_masks else np.zeros((n_agents, 1, 1), np.bool_)
        uniforms = self.rng.random((n_agents, n), dtype=np.float32)
        normals = (self.rng.standard_normal((n_agents, n, n_act), dtype=np.float32)
                   if self.continuous else np.zeros((n_agents, 1, 1), np.float32))
        actions_d = np.zeros((n_agents, n), np.int64)
        actions_c = np.zeros((n_agents, n, n_act), np.float32)
        log_probs = np.zeros((n_agents, n), np.float32)
        values = np.zeros((n_agents, n), np.float32)
        fused.act(self.pi_flat, self.vf_flat, self.log_std, self.pi_layout.sizes,
                  self.pi_layout.offsets, self.vf_layout.sizes, self.vf_layout.offsets, o, m,
                  has_masks, self.continuous, deterministic, uniforms, normals, actions_d,
                  actions_c, log_probs, values)
        return (actions_c if self.continuous else actions_d), log_probs, values

    def value(self, obs: np.ndarray) -> np.ndarray:
        """Values of obs[A, N, n_obs], computed by torch."""
        x = torch.from_numpy(np.ascontiguousarray(obs, np.float32))
        last = len(self._vf_layers) - 1
        for i, (w, b) in enumerate(self._vf_layers):
            x = torch.baddbmm(b.unsqueeze(1), x, w)
            if i < last:
                x = torch.tanh(x)
        return x.squeeze(-1).numpy()

    def update(self, obs, actions, log_probs, advantages, returns, masks, active,
               generator: torch.Generator) -> None:
        """n_epochs passes of minibatch updates over the samples [A, N, ...] of every agent
        (masks None for an action without masks); agents that are not `active` keep their
        parameters and Adam state. The sample order of every epoch comes from `generator`."""
        cfg = self.cfg
        n_agents, n = obs.shape[0], obs.shape[1]
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator))
        keys = np.random.default_rng(seed).random((n_agents, cfg.n_epochs, n))
        orders = np.empty(keys.shape, np.int64)
        for a, epoch in np.argwhere(fused.sample_orders(keys, orders)):   # equal keys: numpy's
            orders[a, epoch] = np.argsort(keys[a, epoch])
        if self.continuous:
            actions_c = np.ascontiguousarray(actions, np.float32)
            actions_d = np.zeros((n_agents, 1), np.int64)
        else:
            actions_d = np.ascontiguousarray(actions, np.int64)
            actions_c = np.zeros((n_agents, 1, 1), np.float32)
        has_masks = masks is not None
        masks = (np.ascontiguousarray(masks, np.bool_) if has_masks
                 else np.zeros((n_agents, 1, 1), np.bool_))
        obs, old_logp, adv, ret = (np.ascontiguousarray(x, np.float32)
                                   for x in (obs, log_probs, advantages, returns))
        active = np.ascontiguousarray(active, np.bool_)
        device = self._gpu(n)
        if device is not None and gpu.try_update(device, self, obs, actions_d, actions_c,
                                                 old_logp, adv, ret, masks, has_masks, orders,
                                                 active):
            return
        fused.update(self.pi_flat, self.vf_flat, self.log_std, self.pi_layout.sizes,
                     self.pi_layout.offsets, self.vf_layout.sizes, self.vf_layout.offsets,
                     self.m_pi, self.v_pi, self.m_vf, self.v_vf, self.m_ls, self.v_ls,
                     self.adam_steps, obs, actions_d, actions_c, old_logp, adv, ret, masks,
                     has_masks, self.continuous, orders, cfg.batch_size, cfg.clip_range,
                     cfg.vf_coef, cfg.max_grad_norm, cfg.learning_rate, ADAM_EPS, active)

    def _gpu(self, n: int):
        """ditrl.training.kernels.gpu's update where it gives the bits of fused.update: a GPU, the
        C library's tanh, exp and log rebuilt (fused.FASTMATH), and the shapes its kernels are
        written for."""
        cfg = self.cfg
        if not (fused.FASTMATH and tuple(cfg.net_arch) == (gpu.HIDDEN, gpu.HIDDEN)
                and cfg.batch_size == gpu.BS and n % gpu.BS == 0
                and self.pi_layout.sizes[0] <= gpu.HIDDEN and self.pi_layout.sizes[-1] <= 16):
            return None
        return gpu.gpu_update()
