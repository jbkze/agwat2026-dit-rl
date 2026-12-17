"""The PPO update of ditrl.training.ppo as one compiled function, parallel over agents.

torch spends most of an update on the fixed cost of many small operations. Here each agent's minibatch update (forward pass, the gradients of the clipped surrogate and the value loss written out by hand, gradient-norm clipping and Adam) runs as one compiled loop, and the agents run on all cores at once. An agent has about 10,000 parameters, which stay in the processor's cache for its whole update.

Nothing is allocated per minibatch: every agent gets its workspaces once per update, and the layers write into slots of them. The matrix products are those of ditrl.training.kernels.blas, which give the bits of numba's np.dot (OpenBLAS) without calling it, and tanh and exp come from ditrl.training.kernels.fastmath where a quick check at import finds that it gives the C library's bits. The update and act_agent therefore give the same bits as with np.dot, np.tanh and np.exp.

Parameters of all agents live in flat float32 arrays, one row per agent (`Layout` gives the offset of every weight and bias), so that torch can read the same memory for sampling actions. `ditrl batch check` compares this update with torch's automatic gradients.

The entropy bonus is not implemented: every method of the plan uses ent_coef 0, and a group with another value is refused.
"""

from __future__ import annotations

import math
import os

import numpy as np
from numba import njit, prange

from ditrl.training.kernels import fastmath
from ditrl.training.kernels.blas import dot, dot_nt, dot_tn, gemv_agents, view2d
from ditrl.training.ppo import ADAM_EPS

LOG_2PI = math.log(2 * math.pi)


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


@njit(cache=True)
def _libm_tanh_into(src, dst):
    for i in range(src.size):
        dst[i] = np.tanh(src[i])


@njit(cache=True, inline="always")
def _libm_exp(x):
    return np.exp(x)


@njit(cache=True, inline="always")
def _libm_log(x):
    return np.log(x)


@njit(cache=True)
def _fastmath_mismatches(x):
    """Values of x for which ditrl.training.kernels.fastmath's tanh, exp or log gives other bits than numba's
    np.tanh, np.exp or np.log (the C library)."""
    t = np.empty_like(x)
    fastmath.tanh32_into(x, t)
    bad = 0
    for i in range(x.size):
        if (fastmath._differ(t[i], np.tanh(x[i]))
                or fastmath._differ(fastmath.exp32(x[i]), np.exp(x[i]))
                or fastmath._differ(fastmath.log32(x[i]), np.log(x[i]))):
            bad += 1
    return bad


@njit(cache=True)
def _wide_tanh_mismatches(x):
    """Values of x for which the 16-wide tanh gives other bits than numba's np.tanh. A function of
    its own, so that numba compiles the AVX-512 code only where the processor has AVX-512."""
    v = np.empty_like(x)
    fastmath.tanh32_vec_into(x, v)
    bad = 0
    for i in range(x.size):
        if fastmath._differ(v[i], np.tanh(x[i])):
            bad += 1
    return bad


def _fastmath_agrees() -> bool:
    """A quick check that fastmath reproduces this machine's C library: 4 million random bit
    patterns and every multiple of 2^-16 in [-10, 10]. fastmath.verify() checks all 2^32 inputs
    (50 s); DITRL_FASTMATH=0 turns fastmath off."""
    if os.environ.get("DITRL_FASTMATH", "1") == "0":
        return False
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.integers(0, 2**32, 1 << 22, dtype=np.uint32).view(np.float32),
                        (np.arange(-10 * 2**16, 10 * 2**16 + 1) / 2**16).astype(np.float32)])
    if _fastmath_mismatches(x):
        return False
    return not fastmath.HAS_AVX512 or _wide_tanh_mismatches(x) == 0


# The tanh of the hidden layers and every exp of the update and of act_agent: fastmath where it
# gives the C library's bits, else the library. numba compiles the choice into its cache, so after
# a change of DITRL_FASTMATH (or of the C library) the cache must be cleared.
FASTMATH = _fastmath_agrees()
if not FASTMATH:
    tanh_into = _libm_tanh_into
elif fastmath.HAS_AVX512:   # 16 values per register, the same bits (fastmath.tanh32_vec_into)
    tanh_into = fastmath.tanh32_vec_into
else:
    tanh_into = fastmath.tanh32_into
exp = fastmath.exp32 if FASTMATH else _libm_exp
log = fastmath.log32 if FASTMATH else _libm_log


@njit(cache=True)
def _slot(buf, slot, rows, cols, width):
    """View [rows, cols] of slot `slot` of a workspace with slots of rows * width floats."""
    at = slot * rows * width
    return view2d(buf, at, rows, cols)


@njit(cache=True)
def _forward(x, flat, sizes, offsets, buf, slot0, width):
    """MLP forward for a minibatch x[bs, in], without allocating: the output of layer l (after
    tanh, none for the last layer) goes to slot slot0 + l of buf. Returns the last output."""
    bs = x.shape[0]
    n_layers = offsets.shape[0]
    h = x
    for layer in range(n_layers):
        w0, b0 = offsets[layer]
        n_in, n_out = sizes[layer], sizes[layer + 1]
        w = view2d(flat, w0, n_in, n_out)
        b = flat[b0:b0 + n_out]
        z = _slot(buf, slot0 + layer, bs, n_out, width)
        dot(h, w, z)
        for i in range(bs):
            for j in range(n_out):
                z[i, j] += b[j]
        if layer < n_layers - 1:
            flat_z = buf[(slot0 + layer) * bs * width:][:bs * n_out]
            tanh_into(flat_z, flat_z)
        h = z
    return h


@njit(cache=True)
def _backward(delta, x, flat, grad, sizes, offsets, buf, slot0, width, back, gw, wt):
    """Gradients of the MLP parameters for the output gradient delta[bs, out], added to grad.
    The inputs of the layers are x and the slots of `_forward`; back (two slots), gw and wt are
    workspaces of bs * width and width * width floats."""
    bs = delta.shape[0]
    n_layers = offsets.shape[0]
    for layer in range(n_layers - 1, -1, -1):
        w0, b0 = offsets[layer]
        n_in, n_out = sizes[layer], sizes[layer + 1]
        a = x if layer == 0 else _slot(buf, slot0 + layer - 1, bs, n_in, width)
        g = view2d(gw, 0, n_in, n_out)
        dot_tn(a, delta, g)
        for p in range(n_in):
            for j in range(n_out):
                grad[w0 + p * n_out + j] += g[p, j]
        # bias: one sum over the minibatch per output, with the loop over outputs innermost so
        # that it is vectorized (gw is free again)
        s = gw[:n_out]
        for j in range(n_out):
            s[j] = np.float32(0.0)
        for i in range(bs):
            for j in range(n_out):
                s[j] += delta[i, j]
        for j in range(n_out):
            grad[b0 + j] += s[j]
        if layer > 0:
            w = view2d(flat, w0, n_in, n_out)
            d = _slot(back, layer & 1, bs, n_in, width)
            dot_nt(delta, w, view2d(wt, 0, n_out, n_in), d)
            for i in range(bs):
                for j in range(n_in):
                    d[i, j] *= np.float32(1.0) - a[i, j] * a[i, j]
            delta = d


@njit(cache=True)
def _exp_into(t):
    """t[q] = exp(t[q]) in a loop of its own, which LLVM vectorizes."""
    for q in range(t.size):
        t[q] = exp(t[q])


@njit(cache=True)
def _discrete_head(a, idx, out, delta, actions_d, old_logp, masks, has_masks, advs, clip_range,
                   t, row):
    """The categorical policy's part of the PPO gradient for agent a's minibatch: masked logits
    (written into out), log-softmax, ratio, clip and d(loss)/d(logits) into delta. Every value is
    computed with the operations and the order of a loop over samples; only the exps of all
    samples are taken together (t: bs * n_act floats, row: 3 * bs), so that they vectorize."""
    bs, n_act = out.shape
    mxs = row[:bs]
    lses = row[bs:2 * bs]
    ratios = row[2 * bs:3 * bs]
    for i in range(bs):
        k = idx[i]
        mx = np.float32(-3.0e38)
        for j in range(n_act):
            if has_masks and not masks[a, k, j]:
                out[i, j] = np.float32(-1e8)
            mx = max(mx, out[i, j])
        mxs[i] = mx
    for i in range(bs):
        for j in range(n_act):
            t[i * n_act + j] = out[i, j] - mxs[i]
    _exp_into(t)
    for i in range(bs):
        s = np.float32(0.0)
        for j in range(n_act):
            s += t[i * n_act + j]
        lses[i] = mxs[i] + log(s)
    for i in range(bs):
        k = idx[i]
        ratios[i] = (out[i, actions_d[a, k]] - lses[i]) - old_logp[a, k]
    _exp_into(ratios)
    for i in range(bs):
        for j in range(n_act):
            t[i * n_act + j] = out[i, j] - lses[i]
    _exp_into(t)
    lo = np.float32(1.0 - clip_range)
    hi = np.float32(1.0 + clip_range)
    for i in range(bs):
        k = idx[i]
        ratio = ratios[i]
        s1 = advs[i] * ratio
        s2 = advs[i] * min(max(ratio, lo), hi)
        # d(-mean(min(s1, s2)))/d logp: the unclipped branch passes the gradient
        g = -advs[i] * ratio / bs if s1 <= s2 else np.float32(0.0)
        for j in range(n_act):
            onehot = np.float32(1.0) if j == actions_d[a, k] else np.float32(0.0)
            delta[i, j] = g * (onehot - t[i * n_act + j])


@njit(cache=True)
def _minibatch_grads(a, epoch, start, pi, vf, log_std, pi_sizes, pi_offsets, vf_sizes, vf_offsets,
                     obs, actions_d, actions_c, old_logp, adv_all, ret_all, masks, has_masks,
                     continuous, orders, batch_size, clip_range, vf_coef, g_pi, g_vf, g_ls, x_ws,
                     acts, back, gw, wt, delta_ws, advs_ws, std):
    """The gradients of agent a for the minibatch at `start` of `epoch`, into g_pi, g_vf, g_ls
    (the workspaces are the agent's)."""
    n = orders.shape[2]
    n_act = pi_sizes[-1]
    n_obs = obs.shape[2]
    width = max(pi_sizes.max(), vf_sizes.max())
    vf_slot = pi_offsets.shape[0]
    stop = min(start + batch_size, n)
    bs = stop - start
    idx = orders[a, epoch, start:stop]
    x = view2d(x_ws, 0, bs, n_obs)
    for i in range(bs):
        x[i] = obs[a, idx[i]]
    g_pi[:] = 0.0
    g_vf[:] = 0.0
    g_ls[:] = 0.0
    # advantages normalized over the minibatch (unbiased standard deviation)
    advs = advs_ws[:bs]
    for i in range(bs):
        advs[i] = adv_all[a, idx[i]]
    if bs > 1:
        # what advs.mean() gives inside a parallel function, where numba turns it into a
        # reduction: a float64 sum in sample order, divided by the count
        c = 0.0
        for i in range(bs):
            c += advs[i]
        mean = c / bs
        var = np.float32(0.0)
        for i in range(bs):
            var += (advs[i] - mean) ** 2
        sd = np.sqrt(var / (bs - 1))
        for i in range(bs):
            advs[i] = (advs[i] - mean) / (sd + np.float32(1e-8))
    # policy: log-probability of the stored action, its gradient wrt the head
    out = _forward(x, pi[a], pi_sizes, pi_offsets, acts, 0, width)
    delta = view2d(delta_ws, 0, bs, n_act)
    if continuous:
        for j in range(n_act):
            std[j] = exp(log_std[a, j])
        for i in range(bs):
            k = idx[i]
            lp = np.float32(0.0)
            for j in range(n_act):
                z = (actions_c[a, k, j] - out[i, j]) / std[j]
                lp += -np.float32(0.5) * z * z - log_std[a, j] - np.float32(0.5 * LOG_2PI)
            ratio = exp(lp - old_logp[a, k])
            s1 = advs[i] * ratio
            lo = np.float32(1.0 - clip_range)
            hi = np.float32(1.0 + clip_range)
            s2 = advs[i] * min(max(ratio, lo), hi)
            # d(-mean(min(s1, s2)))/d logp: the unclipped branch passes the gradient
            g = -advs[i] * ratio / bs if s1 <= s2 else np.float32(0.0)
            for j in range(n_act):
                diff = actions_c[a, k, j] - out[i, j]
                delta[i, j] = g * diff / (std[j] * std[j])
                g_ls[j] += g * (diff * diff / (std[j] * std[j]) - np.float32(1.0))
    else:   # back (2 * rows * width floats) is free until _backward
        _discrete_head(a, idx, out, delta, actions_d, old_logp, masks, has_masks, advs,
                       clip_range, back[:bs * n_act], back[back.size - 3 * bs:])
    _backward(delta, x, pi[a], g_pi, pi_sizes, pi_offsets, acts, 0, width, back, gw,
              wt)
    # value: vf_coef * mean((returns - values)^2)
    values = _forward(x, vf[a], vf_sizes, vf_offsets, acts, vf_slot, width)
    dv = view2d(delta_ws, 0, bs, 1)
    for i in range(bs):
        dv[i, 0] = np.float32(vf_coef * 2.0 / bs) * (values[i, 0] - ret_all[a, idx[i]])
    _backward(dv, x, vf[a], g_vf, vf_sizes, vf_offsets, acts, vf_slot, width, back,
              gw, wt)

BLOCK = 4   # agents that go through their minibatches side by side


@njit(parallel=True, cache=True)
def update(pi, vf, log_std, pi_sizes, pi_offsets, vf_sizes, vf_offsets,
           m_pi, v_pi, m_vf, v_vf, m_ls, v_ls, adam_steps,
           obs, actions_d, actions_c, old_logp, adv_all, ret_all, masks, has_masks, continuous,
           orders, batch_size, clip_range, vf_coef, max_grad_norm, lr, eps, active):
    """n_epochs x minibatches of PPO for every active agent (orders[A, epochs, N] holds each
    agent's sample order per epoch). Agents run in blocks of BLOCK: every agent of a block computes
    its gradients as alone, and then the gradient norms of the block are summed in one loop, each
    in parameter order, so that the additions of one agent do not wait for each other."""
    n_agents = pi.shape[0]
    n_epochs = orders.shape[1]
    n = orders.shape[2]
    b1, b2 = 0.9, 0.999
    n_act = pi_sizes[-1]
    n_obs = obs.shape[2]
    rows = min(batch_size, n)
    width = max(pi_sizes.max(), vf_sizes.max())
    n_pi, n_vf, n_ls = pi.shape[1], vf.shape[1], log_std.shape[1]
    for blk in prange((n_agents + BLOCK - 1) // BLOCK):
        a0 = blk * BLOCK
        g_pi = np.zeros((BLOCK, n_pi), np.float32)
        g_vf = np.zeros((BLOCK, n_vf), np.float32)
        g_ls = np.zeros((BLOCK, n_ls), np.float32)
        # workspaces of the agents, for all their minibatches
        x_ws = np.empty((BLOCK, rows * n_obs), np.float32)
        acts = np.empty((BLOCK, 2 * pi_offsets.shape[0] * rows * width), np.float32)
        back = np.empty((BLOCK, 2 * rows * width), np.float32)
        gw = np.empty((BLOCK, width * width), np.float32)
        wt = np.empty((BLOCK, width * width), np.float32)
        delta_ws = np.empty((BLOCK, rows * width), np.float32)
        advs_ws = np.empty((BLOCK, rows), np.float32)
        std = np.empty((BLOCK, n_act), np.float32)
        sq = np.zeros(BLOCK, np.float32)
        on = np.zeros(BLOCK, np.bool_)
        for q in range(BLOCK):
            on[q] = a0 + q < n_agents and active[a0 + q]
        if not on.any():
            continue
        for epoch in range(n_epochs):
            for start in range(0, n, batch_size):
                for q in range(BLOCK):
                    if on[q]:
                        _minibatch_grads(a0 + q, epoch, start, pi, vf, log_std, pi_sizes,
                                         pi_offsets, vf_sizes, vf_offsets, obs, actions_d,
                                         actions_c, old_logp, adv_all, ret_all, masks, has_masks,
                                         continuous, orders, batch_size, clip_range, vf_coef,
                                         g_pi[q], g_vf[q], g_ls[q], x_ws[q], acts[q], back[q],
                                         gw[q], wt[q], delta_ws[q], advs_ws[q], std[q])
                # one gradient norm over all parameters of each agent, clipped as torch does
                for q in range(BLOCK):
                    sq[q] = np.float32(0.0)
                for j in range(n_pi):
                    for q in range(BLOCK):
                        sq[q] += g_pi[q, j] * g_pi[q, j]
                for j in range(n_vf):
                    for q in range(BLOCK):
                        sq[q] += g_vf[q, j] * g_vf[q, j]
                if continuous:
                    for j in range(n_ls):
                        for q in range(BLOCK):
                            sq[q] += g_ls[q, j] * g_ls[q, j]
                for q in range(BLOCK):
                    if not on[q]:
                        continue
                    a = a0 + q
                    coef = min(np.float32(max_grad_norm) / (np.sqrt(sq[q]) + np.float32(1e-6)),
                               np.float32(1.0))
                    adam_steps[a] += 1
                    t = adam_steps[a]
                    bias1 = 1.0 - b1 ** t
                    bias2 = 1.0 - b2 ** t
                    step_size = np.float32(lr / bias1)
                    root2 = np.float32(math.sqrt(bias2))
                    _adam(pi[a], g_pi[q], m_pi[a], v_pi[a], coef, b1, b2, step_size, root2, eps)
                    _adam(vf[a], g_vf[q], m_vf[a], v_vf[a], coef, b1, b2, step_size, root2, eps)
                    if continuous:
                        _adam(log_std[a], g_ls[q], m_ls[a], v_ls[a], coef, b1, b2, step_size,
                              root2, eps)


@njit(cache=True, error_model="numpy")
def _adam(p, g, m, v, coef, b1, b2, step_size, root2, eps):
    """One Adam step. numpy's error model drops the check for division by zero, so that the loop
    is vectorized; every element is computed alone, so the bits are the same."""
    for j in range(p.shape[0]):
        gj = g[j] * coef
        m[j] = np.float32(b1) * m[j] + np.float32(1.0 - b1) * gj
        v[j] = np.float32(b2) * v[j] + np.float32(1.0 - b2) * gj * gj
        p[j] -= step_size * m[j] / (np.sqrt(v[j]) / root2 + np.float32(eps))


@njit(parallel=True, cache=True)
def sample_orders(keys, orders):
    """orders[a, e] = np.argsort(keys[a, e]) for keys in [0, 1), by a bucket sort (one bucket per
    key, then insertion sort within a bucket), which is several times faster than numpy's sort.
    For distinct keys the order is unique, so it equals numpy's. Returns ties[a, e], True where a
    row has equal keys, for which numpy's unstable sort may order them otherwise: the caller sorts
    those rows with np.argsort."""
    n_agents, n_epochs, n = keys.shape
    ties = np.zeros((n_agents, n_epochs), np.bool_)
    for r in prange(n_agents * n_epochs):
        a, e = r // n_epochs, r % n_epochs
        key = keys[a, e]
        out = orders[a, e]
        start = np.zeros(n + 1, np.int64)
        for i in range(n):
            start[min(int(key[i] * n), n - 1) + 1] += 1
        for b in range(n):
            start[b + 1] += start[b]
        fill = start[:n].copy()
        for i in range(n):
            b = min(int(key[i] * n), n - 1)
            out[fill[b]] = i
            fill[b] += 1
        for b in range(n):
            for j in range(start[b] + 1, start[b + 1]):
                i = out[j]
                k = j
                while k > start[b] and key[out[k - 1]] > key[i]:
                    out[k] = out[k - 1]
                    k -= 1
                out[k] = i
        for j in range(1, n):
            if key[out[j - 1]] == key[out[j]]:
                ties[a, e] = True
    return ties


@njit(cache=True)
def advantages(rewards, values, dones, last_values, gamma, gamma_lam, adv, ret):
    """ditrl.training.ppo.advantages (generalized advantage estimation) for rollout buffers
    [T, A, E] and the values after them [A, E], written to adv and ret [A, T * E], the order of
    the samples in FusedAgents.update. torch's float32 operations in the same order: gamma and
    gamma * lam (computed in float64, as Python does) are float32."""
    n_steps, n_agents, envs = rewards.shape
    for a in range(n_agents):
        for e in range(envs):
            last = np.float32(0.0)
            for t in range(n_steps - 1, -1, -1):
                next_value = last_values[a, e] if t == n_steps - 1 else values[t + 1, a, e]
                keep = np.float32(1.0) - dones[t, a, e]
                delta = (rewards[t, a, e] + gamma * next_value * keep) - values[t, a, e]
                last = delta + gamma_lam * keep * last
                adv[a, t * envs + e] = last
                ret[a, t * envs + e] = last + values[t, a, e]


def _gpu_for(agents, n):
    """ditrl.training.kernels.gpu's update where it gives this update's bits: a GPU, the C library's tanh,
    exp and log rebuilt (FASTMATH), and the shapes its kernels are written for."""
    from ditrl.training.kernels import gpu
    cfg = agents.cfg
    if not (FASTMATH and tuple(cfg.net_arch) == (gpu.HIDDEN, gpu.HIDDEN)
            and cfg.batch_size == gpu.BS and n % gpu.BS == 0
            and agents.pi_layout.sizes[0] <= gpu.HIDDEN and agents.pi_layout.sizes[-1] <= 16):
        return None
    return gpu.gpu_update()


class FusedAgents:
    """ditrl.training.ppo.Agents with the compiled update: the same initialization and sampling
    (torch reads the flat parameter rows through views), `update` runs `update` above."""

    def __init__(self, n_obs: int, n_actions: int, continuous: bool, cfg, seeds: list[int]):
        import torch

        from ditrl.training.ppo import Agents
        if cfg.ent_coef != 0.0:
            raise ValueError("the compiled update has no entropy bonus (ent_coef must be 0)")
        ref = Agents(n_obs, n_actions, continuous, cfg, seeds)
        self.cfg, self.continuous, self.n_agents = cfg, continuous, len(seeds)
        hidden = list(cfg.net_arch)
        self.pi_layout = Layout([n_obs, *hidden, n_actions])
        self.vf_layout = Layout([n_obs, *hidden, 1])
        self.pi_flat = np.zeros((self.n_agents, self.pi_layout.size), np.float32)
        self.vf_flat = np.zeros((self.n_agents, self.vf_layout.size), np.float32)
        self.log_std = ref.log_std.detach().numpy().copy()
        for flat, layout, stack in ((self.pi_flat, self.pi_layout, ref.pi),
                                    (self.vf_flat, self.vf_layout, ref.vf)):
            for i, (w, b) in enumerate(stack.layers):
                layout.weight(flat, i)[:] = w.detach().numpy()
                layout.bias(flat, i)[:] = b.detach().numpy()
            # torch views on the same memory, for sampling actions
            stack.layers = [(torch.from_numpy(layout.weight(flat, i)),
                             torch.from_numpy(layout.bias(flat, i)))
                            for i in range(len(stack.layers))]
        ref.log_std = torch.from_numpy(self.log_std)
        self.ref = ref
        self.m_pi, self.v_pi = np.zeros_like(self.pi_flat), np.zeros_like(self.pi_flat)
        self.m_vf, self.v_vf = np.zeros_like(self.vf_flat), np.zeros_like(self.vf_flat)
        self.m_ls, self.v_ls = np.zeros_like(self.log_std), np.zeros_like(self.log_std)
        self.adam_steps = np.zeros(self.n_agents, np.int64)
        self.rng = np.random.default_rng(int(seeds[0]) + 12345)

    def act(self, obs, masks, deterministic: bool = False):
        """As Agents.act, compiled (see `act`), with random numbers from this group's generator."""
        import torch
        o = np.ascontiguousarray(obs.numpy(), np.float32)
        n_agents, n = o.shape[0], o.shape[1]
        n_act = int(self.pi_layout.sizes[-1])
        has_masks = masks is not None
        m = masks.numpy() if has_masks else np.zeros((n_agents, 1, 1), np.bool_)
        uniforms = self.rng.random((n_agents, n), dtype=np.float32)
        normals = (self.rng.standard_normal((n_agents, n, n_act), dtype=np.float32)
                   if self.continuous else np.zeros((n_agents, 1, 1), np.float32))
        actions_d = np.zeros((n_agents, n), np.int64)
        actions_c = np.zeros((n_agents, n, n_act), np.float32)
        log_probs = np.zeros((n_agents, n), np.float32)
        values = np.zeros((n_agents, n), np.float32)
        act(self.pi_flat, self.vf_flat, self.log_std, self.pi_layout.sizes, self.pi_layout.offsets,
            self.vf_layout.sizes, self.vf_layout.offsets, o, m, has_masks, self.continuous,
            deterministic, uniforms, normals, actions_d, actions_c, log_probs, values)
        actions = actions_c if self.continuous else actions_d
        return torch.from_numpy(actions), torch.from_numpy(log_probs), torch.from_numpy(values)

    def value(self, obs):
        return self.ref.value(obs)

    def update(self, rollout: dict, active, generator) -> dict:
        import torch
        cfg = self.cfg
        obs = rollout["obs"].numpy()
        n_agents, n = obs.shape[0], obs.shape[1]
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator))
        rng = np.random.default_rng(seed)
        keys = rng.random((n_agents, cfg.n_epochs, n))
        orders = np.empty(keys.shape, np.int64)
        for a, epoch in np.argwhere(sample_orders(keys, orders)):   # equal keys: numpy's order
            orders[a, epoch] = np.argsort(keys[a, epoch])
        actions = rollout["actions"].numpy()
        if self.continuous:
            actions_c = np.ascontiguousarray(actions, np.float32)
            actions_d = np.zeros((n_agents, 1), np.int64)
        else:
            actions_d = np.ascontiguousarray(actions, np.int64)
            actions_c = np.zeros((n_agents, 1, 1), np.float32)
        has_masks = "masks" in rollout
        masks = rollout["masks"].numpy() if has_masks else np.zeros((n_agents, 1, 1), np.bool_)
        device = _gpu_for(self, n)
        if device is not None:
            from ditrl.training.kernels.gpu import try_update
            if try_update(device, self, obs, actions_d, actions_c,
                          np.ascontiguousarray(rollout["log_probs"].numpy(), np.float32),
                          np.ascontiguousarray(rollout["advantages"].numpy(), np.float32),
                          np.ascontiguousarray(rollout["returns"].numpy(), np.float32), masks,
                          has_masks, orders, np.asarray(active)):
                return {}
        update(self.pi_flat, self.vf_flat, self.log_std, self.pi_layout.sizes,
               self.pi_layout.offsets, self.vf_layout.sizes, self.vf_layout.offsets,
               self.m_pi, self.v_pi, self.m_vf, self.v_vf, self.m_ls, self.v_ls, self.adam_steps,
               np.ascontiguousarray(obs, np.float32), actions_d, actions_c,
               np.ascontiguousarray(rollout["log_probs"].numpy(), np.float32),
               np.ascontiguousarray(rollout["advantages"].numpy(), np.float32),
               np.ascontiguousarray(rollout["returns"].numpy(), np.float32), masks, has_masks,
               self.continuous, orders, cfg.batch_size, cfg.clip_range, cfg.vf_coef,
               cfg.max_grad_norm, cfg.learning_rate, ADAM_EPS,
               np.ascontiguousarray(np.asarray(active), np.bool_))
        return {}


@njit(parallel=True, cache=True)
def act(pi, vf, log_std, pi_sizes, pi_offsets, vf_sizes, vf_offsets, obs, masks, has_masks,
        continuous, deterministic, uniforms, normals, actions_d, actions_c, log_probs, values):
    """Actions, their log-probabilities and the values for obs[A, N, n_obs] of every agent: the
    policy's sampling of ditrl.training.ppo.Agents.act, with the random numbers given
    (uniforms[A, N] for a discrete, normals[A, N, n_act] for a continuous action)."""
    for a in prange(pi.shape[0]):
        act_agent(a, pi, vf, log_std, pi_sizes, pi_offsets, vf_sizes, vf_offsets, obs, masks,
                  has_masks, continuous, deterministic, uniforms, normals, actions_d, actions_c,
                  log_probs, values)


@njit(cache=True)
def act_agent(a, pi, vf, log_std, pi_sizes, pi_offsets, vf_sizes, vf_offsets, obs, masks,
              has_masks, continuous, deterministic, uniforms, normals, actions_d, actions_c,
              log_probs, values):
    """`act` for agent a."""
    x = np.ascontiguousarray(obs[a])
    width = max(pi_sizes.max(), vf_sizes.max())
    n_layers = pi_offsets.shape[0]
    buf = np.empty(2 * n_layers * x.shape[0] * width, np.float32)
    out = _forward(x, pi[a], pi_sizes, pi_offsets, buf, 0, width)
    v = _forward(x, vf[a], vf_sizes, vf_offsets, buf, n_layers, width)
    n_act = out.shape[1]
    for i in range(x.shape[0]):
        values[a, i] = v[i, 0]
        if continuous:
            lp = np.float32(0.0)
            for j in range(n_act):
                std = exp(log_std[a, j])
                z = np.float32(0.0) if deterministic else normals[a, i, j]
                actions_c[a, i, j] = out[i, j] + std * z
                lp += -np.float32(0.5) * z * z - log_std[a, j] - np.float32(0.5 * LOG_2PI)
            log_probs[a, i] = lp
        else:
            mx = np.float32(-3.0e38)
            for j in range(n_act):
                if has_masks and not masks[a, i, j]:
                    out[i, j] = np.float32(-1e8)
                mx = max(mx, out[i, j])
            s = np.float32(0.0)
            for j in range(n_act):
                s += exp(out[i, j] - mx)
            lse = mx + log(s)
            if deterministic:
                pick = 0
                for j in range(1, n_act):
                    if out[i, j] > out[i, pick]:
                        pick = j
            else:   # inverse transform of one uniform number
                u = uniforms[a, i]
                c = np.float32(0.0)
                pick = n_act - 1
                for j in range(n_act):
                    if has_masks and not masks[a, i, j]:
                        continue
                    c += exp(out[i, j] - lse)
                    if u < c:
                        pick = j
                        break
                while has_masks and not masks[a, i, pick]:   # rounding left u above c
                    pick -= 1
            actions_d[a, i] = pick
            log_probs[a, i] = out[i, pick] - lse


# --- act_agent for one row, in two parts, so that the policy's outputs can be reused ------------
@njit(cache=True)
def policy_row(a, pi, vf, pi_sizes, pi_offsets, vf_sizes, vf_offsets, obs, masks, has_masks,
               continuous, out_row):
    """The policy's output for the one observation obs[a, 0] as act_agent computes it: the
    logits (masked ones at -1e8) or the mean into out_row; returns (lse, value), lse being the
    log-sum-exp of the logits (0 for a continuous action)."""
    x = np.ascontiguousarray(obs[a])
    width = max(pi_sizes.max(), vf_sizes.max())
    n_layers = pi_offsets.shape[0]
    buf = np.empty(2 * n_layers * x.shape[0] * width, np.float32)
    out = _forward(x, pi[a], pi_sizes, pi_offsets, buf, 0, width)
    v = _forward(x, vf[a], vf_sizes, vf_offsets, buf, n_layers, width)
    n_act = out.shape[1]
    lse = np.float32(0.0)
    if not continuous:
        mx = np.float32(-3.0e38)
        for j in range(n_act):
            if has_masks and not masks[a, 0, j]:
                out[0, j] = np.float32(-1e8)
            mx = max(mx, out[0, j])
        s = np.float32(0.0)
        for j in range(n_act):
            s += exp(out[0, j] - mx)
        lse = mx + log(s)
    for j in range(n_act):
        out_row[j] = out[0, j]
    return lse, v[0, 0]


@njit(cache=True)
def _forward_agents(x, flat, agents, sizes, offsets, h0, h1, xs, ys):
    """The MLP of agent agents[g] on row g of x[G, in], for all G agents side by side (blas.
    gemv_agents), with the bits of _forward on that row alone. The layers alternate between the
    flat workspaces h0 and h1 (G * width floats each); returns the view of the last layer."""
    G = x.shape[0]
    n_layers = offsets.shape[0]
    h = x
    for layer in range(n_layers):
        w0, b0 = offsets[layer]
        n_out = sizes[layer + 1]
        buf = h0 if layer % 2 == 0 else h1
        z = view2d(buf, 0, G, n_out)
        gemv_agents(h, flat, agents, w0, n_out, z, xs, ys)
        for g in range(G):
            a = agents[g]
            for j in range(n_out):
                z[g, j] += flat[a, b0 + j]
        if layer < n_layers - 1:   # the rows of all agents at once
            flat_z = buf[:G * n_out]
            tanh_into(flat_z, flat_z)
        h = z
    return h


@njit(cache=True)
def policy_rows(agents, pi, vf, pi_sizes, pi_offsets, vf_sizes, vf_offsets, obs, masks,
                has_masks, continuous, out_rows, lses, values, x_ws, h0, h1, xs, ys):
    """policy_row for every agent of `agents` at once: row g of out_rows, lses[g] and values[g]
    get what policy_row(agents[g], ...) returns, bit for bit. x_ws holds G * n_obs floats, h0 and
    h1 G * width, xs and ys width."""
    G = agents.shape[0]
    n_obs = obs.shape[2]
    x = view2d(x_ws, 0, G, n_obs)
    for g in range(G):
        for p in range(n_obs):
            x[g, p] = obs[agents[g], 0, p]
    out = _forward_agents(x, pi, agents, pi_sizes, pi_offsets, h0, h1, xs, ys)
    n_act = out.shape[1]
    for g in range(G):
        a = agents[g]
        lse = np.float32(0.0)
        if not continuous:
            mx = np.float32(-3.0e38)
            for j in range(n_act):
                if has_masks and not masks[a, 0, j]:
                    out[g, j] = np.float32(-1e8)
                mx = max(mx, out[g, j])
            s = np.float32(0.0)
            for j in range(n_act):
                s += exp(out[g, j] - mx)
            lse = mx + log(s)
        lses[g] = lse
        for j in range(n_act):
            out_rows[g, j] = out[g, j]
    v = _forward_agents(x, vf, agents, vf_sizes, vf_offsets, h0, h1, xs, ys)
    for g in range(G):
        values[g] = v[g, 0]


@njit(cache=True)
def sample_row(a, out_row, lse, value, log_std, masks, has_masks, continuous, uniforms, normals,
               actions_d, actions_c, log_probs, values):
    """act_agent's sampling (not deterministic) for the one row of agent a, from policy_row's
    outputs."""
    n_act = out_row.shape[0]
    values[a, 0] = value
    if continuous:
        lp = np.float32(0.0)
        for j in range(n_act):
            std = exp(log_std[a, j])
            z = normals[a, 0, j]
            actions_c[a, 0, j] = out_row[j] + std * z
            lp += -np.float32(0.5) * z * z - log_std[a, j] - np.float32(0.5 * LOG_2PI)
        log_probs[a, 0] = lp
    else:
        u = uniforms[a, 0]
        c = np.float32(0.0)
        pick = n_act - 1
        for j in range(n_act):
            if has_masks and not masks[a, 0, j]:
                continue
            c += exp(out_row[j] - lse)
            if u < c:
                pick = j
                break
        while has_masks and not masks[a, 0, pick]:   # rounding left u above c
            pick -= 1
        actions_d[a, 0] = pick
        log_probs[a, 0] = out_row[pick] - lse
