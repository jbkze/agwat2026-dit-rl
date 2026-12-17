"""PPO for many agents at once.

Every agent has its own policy and value network, its own optimizer state and its own data, so the agents learn independently, exactly as if each were trained alone. Their networks are stored stacked along a first axis, so one matrix product serves all of them, and the Python overhead of a step is paid once for the whole group instead of once per agent.

The algorithm follows stable-baselines3's PPO (and sb3-contrib's MaskablePPO for masked actions) with its defaults: separate policy and value networks with tanh, orthogonal initialization (gain sqrt(2) for hidden layers, 0.01 for the policy head, 1 for the value head), Adam with eps 1e-5, generalized advantage estimation, the clipped surrogate objective, advantages normalized per minibatch, value loss without clipping, the gradient norm of each agent clipped separately. Masked actions get the logit -1e8, as in sb3-contrib. A continuous action is Gaussian with a learned, state-independent log standard deviation that starts at 0, and is clipped to [-1, 1] only when it is executed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

MASKED_LOGIT = -1e8   # sb3-contrib's value for impossible actions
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


def _orthogonal(rows: int, cols: int, gain: float, generator: torch.Generator) -> torch.Tensor:
    """torch.nn.init.orthogonal_ for a weight of shape (rows, cols), with a given generator."""
    flat = torch.randn(max(rows, cols), min(rows, cols), generator=generator, dtype=torch.float32)
    q, r = torch.linalg.qr(flat)
    q = q * torch.sign(torch.diagonal(r))
    if rows < cols:
        q = q.T
    return gain * q[:rows, :cols]


class Stack:
    """Weights and biases of one network for every agent: a list of (W[A, in, out], b[A, out])."""

    def __init__(self, sizes: list[int], gains: list[float], seeds: list[int]):
        self.layers = []
        for i in range(len(sizes) - 1):
            w = torch.stack([_orthogonal(sizes[i + 1], sizes[i], gains[i],
                                         torch.Generator().manual_seed(int(s) * 1000 + i)).T
                             for s in seeds]).contiguous()
            b = torch.zeros(len(seeds), sizes[i + 1])
            self.layers.append((w.requires_grad_(), b.requires_grad_()))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x[A, N, in] -> out[A, N, out], tanh between hidden layers, none after the last."""
        last = len(self.layers) - 1
        for i, (w, b) in enumerate(self.layers):
            x = torch.baddbmm(b.unsqueeze(1), x, w)
            if i < last:
                x = torch.tanh(x)
        return x

    def parameters(self) -> list[torch.Tensor]:
        return [p for layer in self.layers for p in layer]


class Agents:
    """The policy and value networks of A agents and their optimizer."""

    def __init__(self, n_obs: int, n_actions: int, continuous: bool, cfg: PPOConfig,
                 seeds: list[int]):
        self.cfg = cfg
        self.continuous = continuous
        self.n_agents = len(seeds)
        hidden = list(cfg.net_arch)
        root2 = math.sqrt(2)
        self.pi = Stack([n_obs, *hidden, n_actions], [root2] * len(hidden) + [0.01],
                        [s * 2 for s in seeds])
        self.vf = Stack([n_obs, *hidden, 1], [root2] * len(hidden) + [1.0],
                        [s * 2 + 1 for s in seeds])
        self.log_std = torch.zeros(self.n_agents, n_actions, requires_grad=True)
        self.params = self.pi.parameters() + self.vf.parameters()
        if continuous:
            self.params.append(self.log_std)
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.steps = torch.zeros(self.n_agents)

    # --- policy ----------------------------------------------------------------------------------
    def distribution(self, obs: torch.Tensor, masks: torch.Tensor | None):
        out = self.pi(obs)
        if self.continuous:
            std = torch.exp(self.log_std).unsqueeze(1).expand_as(out)
            return torch.distributions.Normal(out, std)
        if masks is not None:
            out = torch.where(masks, out, torch.tensor(MASKED_LOGIT))
        return torch.distributions.Categorical(logits=out)

    def log_prob(self, dist, actions: torch.Tensor) -> torch.Tensor:
        if self.continuous:
            return dist.log_prob(actions).sum(-1)
        return dist.log_prob(actions)

    def entropy(self, dist) -> torch.Tensor:
        return dist.entropy().sum(-1) if self.continuous else dist.entropy()

    @torch.no_grad()
    def act(self, obs: torch.Tensor, masks: torch.Tensor | None, deterministic: bool = False):
        """Actions, their log-probabilities and the values for obs[A, N, n_obs]."""
        dist = self.distribution(obs, masks)
        if deterministic:
            actions = dist.mean if self.continuous else dist.probs.argmax(-1)
        else:
            actions = dist.sample()
        return actions, self.log_prob(dist, actions), self.vf(obs).squeeze(-1)

    @torch.no_grad()
    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.vf(obs).squeeze(-1)

    # --- update ----------------------------------------------------------------------------------
    def update(self, rollout: dict, active: torch.Tensor, generator: torch.Generator) -> dict:
        """n_epochs passes of minibatch updates over each agent's rollout; agents that are not
        `active` keep their parameters and optimizer state unchanged."""
        cfg = self.cfg
        n = rollout["obs"].shape[1]
        agent = torch.arange(self.n_agents).unsqueeze(1)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "updates": 0}
        for _ in range(cfg.n_epochs):
            order = torch.argsort(torch.rand(self.n_agents, n, generator=generator), dim=1)
            for start in range(0, n, cfg.batch_size):
                idx = order[:, start:start + cfg.batch_size]
                mb = {k: v[agent, idx] for k, v in rollout.items()}
                dist = self.distribution(mb["obs"], mb.get("masks"))
                logp = self.log_prob(dist, mb["actions"])
                values = self.vf(mb["obs"]).squeeze(-1)
                adv = mb["advantages"]
                if adv.shape[1] > 1:
                    adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)
                ratio = torch.exp(logp - mb["log_probs"])
                surrogate = torch.min(adv * ratio,
                                      adv * torch.clamp(ratio, 1 - cfg.clip_range, 1 + cfg.clip_range))
                policy_loss = -surrogate.mean(1)
                value_loss = ((mb["returns"] - values) ** 2).mean(1)
                entropy = self.entropy(dist).mean(1)
                loss = policy_loss - cfg.ent_coef * entropy + cfg.vf_coef * value_loss
                grads = torch.autograd.grad(loss.sum(), self.params)
                self._adam(grads, active)
                stats["policy_loss"] += float(policy_loss[active].mean()) if active.any() else 0.0
                stats["value_loss"] += float(value_loss[active].mean()) if active.any() else 0.0
                stats["entropy"] += float(entropy[active].mean()) if active.any() else 0.0
                stats["updates"] += 1
        return stats

    @torch.no_grad()
    def _adam(self, grads, active: torch.Tensor) -> None:
        """Adam step per agent after clipping each agent's gradient norm, as
        torch.nn.utils.clip_grad_norm_ does for a single agent."""
        cfg = self.cfg
        sq = sum((g.reshape(self.n_agents, -1) ** 2).sum(1) for g in grads)
        coef = torch.clamp(cfg.max_grad_norm / (torch.sqrt(sq) + 1e-6), max=1.0)
        self.steps += active.float()
        b1, b2 = 0.9, 0.999
        bias1 = 1 - b1 ** self.steps.clamp(min=1)
        bias2 = 1 - b2 ** self.steps.clamp(min=1)
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            shape = (self.n_agents,) + (1,) * (p.dim() - 1)
            on = active.reshape(shape)
            g = g * coef.reshape(shape)
            m.copy_(torch.where(on, b1 * m + (1 - b1) * g, m))
            v.copy_(torch.where(on, b2 * v + (1 - b2) * g * g, v))
            step = cfg.learning_rate * m / bias1.reshape(shape) / (
                torch.sqrt(v / bias2.reshape(shape)) + ADAM_EPS)
            p.sub_(torch.where(on, step, torch.zeros_like(step)))


def advantages(rewards, values, dones, last_values, gamma: float, lam: float):
    """Generalized advantage estimation over a rollout [T, A, E] (stable-baselines3's form: a
    done step does not bootstrap from the next value)."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(last_values)
    for t in reversed(range(T)):
        next_values = last_values if t == T - 1 else values[t + 1]
        keep = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * keep - values[t]
        last = delta + gamma * lam * keep * last
        adv[t] = last
    return adv, adv + values


def to_tensor(x: np.ndarray, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype)
