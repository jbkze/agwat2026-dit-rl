"""The PPO update of ditrl.training.kernels.fused on the integrated GPU, with the same bits.

`GpuUpdate.update` does what `fused.update` does, for all agents of a group at once: one work group
per agent on the OpenCL device runs its minibatches (ppo_update.cl). The kernels repeat the CPU's
floating-point operations in the same order, and tanh, exp and log are the C library's, rebuilt
operation by operation (fastmath.cl). The Adam step sizes, which numba computes with float64 powers,
are computed on the CPU by the same expressions and passed in.

One process at a time has the device: a process that finds it busy updates on the CPU instead
(`try_update`), which gives the same bits, so with many worker processes the GPU adds to the CPU
cores instead of becoming their bottleneck. It is off by default (DITRL_GPU=1 turns it on): on the
laptop the GPU shares the power budget of the CPU, so under full load it adds no throughput. Where
on, it is used where an OpenCL device is present, the fast math functions match this machine's C
library (fused.FASTMATH) and the networks have the shapes the kernels are written for (two hidden
layers of 64 units, minibatches of 64). `ditrl batch regress compare` checks the bits as a whole.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).parent
WG = 256
BS = 64
HIDDEN = 64
WORK = 12 * BS * HIDDEN


@njit(cache=True)
def _adam_scalars(steps0, n_mb, active, lr, out_step, out_root):
    """The step size and the root of Adam's second bias correction for the next n_mb steps of
    each active agent, as fused.update computes them."""
    b1, b2 = 0.9, 0.999
    for a in range(steps0.shape[0]):
        if not active[a]:
            continue
        for s in range(n_mb):
            t = steps0[a] + 1 + s
            bias1 = 1.0 - b1 ** t
            bias2 = 1.0 - b2 ** t
            out_step[a, s] = np.float32(lr / bias1)
            out_root[a, s] = np.float32(math.sqrt(bias2))


def _source() -> str:
    return (HERE / "fastmath.cl").read_text(encoding="utf-8") + "\n" + \
        (HERE / "ppo_update.cl").read_text(encoding="utf-8")


class GpuUpdate:
    """The OpenCL context, program and buffers of one process."""

    def __init__(self):
        import pyopencl as cl
        self.cl = cl
        platforms = cl.get_platforms()
        devices = [d for p in platforms for d in p.get_devices(cl.device_type.GPU)]
        if not devices:
            raise RuntimeError("no OpenCL GPU")
        self.ctx = cl.Context([devices[0]])
        self.queue = cl.CommandQueue(self.ctx)
        self.program = cl.Program(self.ctx, _source()).build(
            options=["-cl-fp32-correctly-rounded-divide-sqrt"])
        self.kernel = self.program.ppo_update
        self.buffers = {}

    def _buf(self, name, array=None, nbytes=None):
        cl = self.cl
        size = array.nbytes if array is not None else nbytes
        b = self.buffers.get(name)
        if b is None or b.size < size:
            b = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, max(size, 4))
            self.buffers[name] = b
        if array is not None:
            cl.enqueue_copy(self.queue, b, np.ascontiguousarray(array), is_blocking=True)
        return b

    def update(self, agents, obs, actions_d, actions_c, old_logp, adv, ret, masks, has_masks,
               orders, active):
        """fused.update for every agent, on the GPU; parameters, Adam moments and step counts of
        `agents` are updated in place."""
        cl = self.cl
        cfg = agents.cfg
        A, N, n_obs = obs.shape
        n_act = int(agents.pi_layout.sizes[-1])
        n_epochs = orders.shape[1]
        n_mb = n_epochs * (N // BS)
        steps = np.zeros((A, n_mb), np.float32)
        roots = np.zeros((A, n_mb), np.float32)
        active = np.ascontiguousarray(active, np.bool_)
        _adam_scalars(agents.adam_steps, n_mb, active, cfg.learning_rate, steps, roots)
        P_pi, P_vf = agents.pi_flat.shape[1], agents.vf_flat.shape[1]
        b = {name: self._buf(name, arr) for name, arr in (
            ("pi", agents.pi_flat), ("vf", agents.vf_flat), ("ls", agents.log_std),
            ("m_pi", agents.m_pi), ("v_pi", agents.v_pi), ("m_vf", agents.m_vf),
            ("v_vf", agents.v_vf), ("m_ls", agents.m_ls), ("v_ls", agents.v_ls),
            ("obs", obs.astype(np.float32, copy=False)),
            ("act_d", actions_d.astype(np.int32)), ("act_c", actions_c.astype(np.float32, copy=False)),
            ("logp", old_logp), ("adv", adv), ("ret", ret),
            ("masks", masks.astype(np.uint8)), ("orders", orders.astype(np.int32)),
            ("steps", steps), ("roots", roots), ("active", active.astype(np.uint8)))}
        b["work"] = self._buf("work", nbytes=A * WORK * 4)
        b["grads"] = self._buf("grads", nbytes=A * (P_pi + P_vf + n_act) * 4)
        f = np.float32
        per_launch = 1   # epochs per launch, so that no launch runs long enough for a GPU reset
        mb = 0
        for epoch in range(0, n_epochs, per_launch):
            e1 = min(epoch + per_launch, n_epochs)
            self.kernel(self.queue, (WG * A,), (WG,),
                        b["pi"], b["vf"], b["ls"], b["m_pi"], b["v_pi"], b["m_vf"], b["v_vf"],
                        b["m_ls"], b["v_ls"], b["obs"], b["act_d"], b["act_c"], b["logp"],
                        b["adv"], b["ret"], b["masks"], b["orders"], b["steps"], b["roots"],
                        b["active"], b["work"], b["grads"],
                        np.int32(N), np.int32(n_obs), np.int32(n_act), np.int32(P_pi),
                        np.int32(P_vf), np.int32(agents.continuous), np.int32(has_masks),
                        np.int32(epoch), np.int32(e1), np.int32(n_epochs), np.int32(mb),
                        np.int32(n_mb), f(1.0 - cfg.clip_range), f(1.0 + cfg.clip_range),
                        f(cfg.vf_coef * 2.0 / BS), f(cfg.max_grad_norm), f(1e-5), f(0.9),
                        f(1.0 - 0.9), f(0.999), f(1.0 - 0.999))
            mb += (e1 - epoch) * (N // BS)
        for name, arr in (("pi", agents.pi_flat), ("vf", agents.vf_flat), ("ls", agents.log_std),
                          ("m_pi", agents.m_pi), ("v_pi", agents.v_pi), ("m_vf", agents.m_vf),
                          ("v_vf", agents.v_vf), ("m_ls", agents.m_ls), ("v_ls", agents.v_ls)):
            cl.enqueue_copy(self.queue, arr, b[name])
        self.queue.finish()
        agents.adam_steps[active] += n_mb


class DeviceLock:
    """A lock file that one process at a time holds while it uses the GPU (taken without
    waiting)."""

    def __init__(self):
        self.path = Path(tempfile.gettempdir()) / "ditrl-gpu.lock"
        self.handle = open(self.path, "a+b")

    def acquire(self) -> bool:
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def release(self) -> None:
        if os.name == "nt":
            import msvcrt
            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.handle, fcntl.LOCK_UN)


_LOCK = None


def try_update(gpu: GpuUpdate, *args) -> bool:
    """gpu.update(*args) if no other process is using the GPU; False, without updating, if one
    is."""
    global _LOCK
    if _LOCK is None:
        _LOCK = DeviceLock()
    if not _LOCK.acquire():
        return False
    try:
        gpu.update(*args)
    finally:
        _LOCK.release()
    return True


_GPU = None


def gpu_update():
    """The process's GpuUpdate where DITRL_GPU=1 and an OpenCL GPU is usable, else None."""
    global _GPU
    if _GPU is None:
        _GPU = False
        if os.environ.get("DITRL_GPU", "0") == "1":
            try:
                _GPU = GpuUpdate()
            except Exception:   # no pyopencl, no device, or the program does not build
                _GPU = False
    return _GPU or None
