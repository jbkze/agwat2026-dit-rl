"""Reference trainings of the batched trainer, and the check that a faster trainer reproduces them.

`record` trains a few small groups that cover what the ablation varies (budget handling, reward, its
weight, a penalty, a budget list, observation scaling, two environments per agent, a continuous
action, agents that stop early) and stores everything a training produces: the blocks of the
stopping rule, the learning curve, the test and validation seasons and the final parameters and
optimizer state. `compare` trains the same groups with the current code and reports every value that
is not identical. As with `ditrl golden`, equality is exact.

The references hold for the machine that recorded them: the crop model and BLAS give the same bits
on one machine only. They also hold for one math thread only, as the command line sets it
(`OMP_NUM_THREADS` and the others = 1): BLAS and torch give other bits with more threads, so
`record` and `compare` refuse to run otherwise.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from ditrl.crop.season import StartStates
from ditrl.paths import REPO
from ditrl.plan import Plan
from ditrl.training.observations import resolve
from ditrl.training.ppo import PPOConfig
from ditrl.training.train import AgentJob, Group, train_group

DIR = REPO / "data" / "regress"
DEPTHS = [0, 1, 2, 3, 5, 8, 13, 21, 34]
# short trainings that stop at different points: blocks of 1,024 steps, stop after two blocks
# without progress
TRAINING = {"block_steps": 1024, "tolerance": 0.0, "patience": 2, "min_steps": 2048,
            "max_steps": 10240}
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _groups(plan: Plan) -> dict:
    tunis, nebraska = plan.sites["tunis"], plan.sites["nebraska"]

    def job(site, name, seed, **kw):
        return AgentJob(name=name, seed=seed, train_years=site.train_years,
                        val_years=site.val_years[:3], test_years=site.test_years[:3],
                        **{"budget": 300.0, "constraint": "mask", "reward": "dense", **kw})

    tunis_jobs = [job(tunis, "mask_dense", 0), job(tunis, "clip_dense", 1, constraint="clip"),
                  job(tunis, "reject_terminal", 2, constraint="reject", reward="terminal"),
                  job(tunis, "penalty_dense", 3, constraint="penalty", penalty=1.0),
                  job(tunis, "mask_weighted", 4, dense_weight=0.1),
                  job(tunis, "mask_pooled", 5, budget=[150.0, 300.0, 500.0]),
                  job(tunis, "mask_terminal_low", 6, budget=150.0, reward="terminal")]
    nebraska_jobs = [job(nebraska, "kelly_scaled", 10, budget=75.0, normalize=True),
                     job(nebraska, "kelly_clip_terminal", 11, budget=100.0, constraint="clip",
                         reward="terminal"),
                     job(nebraska, "kelly_scaled_pooled", 12, budget=[75.0, 125.0],
                         normalize=True)]
    continuous_jobs = [job(tunis, "cont_clip", 20, constraint="clip"),
                       job(tunis, "cont_reject_terminal", 21, constraint="reject",
                           reward="terminal")]
    return {
        "tunis_drl1": (tunis, Group(resolve("DRL1"), 5, PPOConfig(), TRAINING, 2048,
                                    depths=DEPTHS), tunis_jobs),
        "nebraska_kelly_two_envs": (nebraska, Group(resolve("KELLY"), 5, PPOConfig(), TRAINING,
                                                    2048, envs_per_agent=2, depths=DEPTHS),
                                    nebraska_jobs),
        "tunis_continuous": (tunis, Group(resolve("DRL1"), 5, PPOConfig(), TRAINING, 2048,
                                          max_depth=34.0), continuous_jobs),
    }


def _check_threads() -> None:
    wrong = [v for v in THREAD_VARIABLES if os.environ.get(v) != "1"]
    if wrong:
        raise SystemExit(f"{', '.join(wrong)} must be 1, as `ditrl batch regress` sets them: "
                         "BLAS and torch give other bits with more threads")


def _train(site, group, jobs) -> tuple[list, dict]:
    keep = {}
    out = train_group(StartStates(site), group, jobs, seed=7, log=lambda *a: None, keep=keep)
    agents = keep["agents"]
    arrays = {name: np.asarray(getattr(agents, name)) for name in
              ("pi_flat", "vf_flat", "log_std", "m_pi", "v_pi", "m_vf", "v_vf", "m_ls", "v_ls",
               "adam_steps")}
    outcomes = [{"steps_trained": o.steps_trained, "stopped_by": o.stopped_by, "blocks": o.blocks,
                 "curve": o.curve, "seasons": o.seasons} for o in out]
    return outcomes, arrays


def _exact(value):
    """Floats as their exact hexadecimal form, so that JSON keeps every bit."""
    if isinstance(value, float):
        return float.hex(value)
    if isinstance(value, dict):
        return {k: _exact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_exact(v) for v in value]
    if isinstance(value, (np.floating,)):
        return float.hex(float(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def record(plan: Plan) -> None:
    _check_threads()
    DIR.mkdir(parents=True, exist_ok=True)
    for name, (site, group, jobs) in _groups(plan).items():
        t = time.perf_counter()
        outcomes, arrays = _train(site, group, jobs)
        (DIR / f"{name}.json").write_text(json.dumps(_exact(outcomes)), encoding="utf-8")
        np.savez(DIR / f"{name}.npz", **arrays)
        steps = [o["steps_trained"] for o in outcomes]
        print(f"{name}: recorded {len(jobs)} trainings, steps {steps}, "
              f"{time.perf_counter() - t:.0f} s")


def _differences(a, b, path="") -> list[str]:
    """Where two JSON values differ, as one line per difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return [f"{path}: keys {sorted(a)} against {sorted(b)}"]
        return [d for k in a for d in _differences(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} against {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _differences(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} against {b!r}"]


def compare(plan: Plan) -> bool:
    _check_threads()
    ok = True
    for name, (site, group, jobs) in _groups(plan).items():
        t = time.perf_counter()
        outcomes, arrays = _train(site, group, jobs)
        ref = json.loads((DIR / f"{name}.json").read_text(encoding="utf-8"))
        diffs = _differences(ref, json.loads(json.dumps(_exact(outcomes))))
        stored = np.load(DIR / f"{name}.npz")
        diffs += [f"array {k} differs" for k in stored.files
                  if not np.array_equal(stored[k], arrays[k])]
        ok = ok and not diffs
        print(f"{name}: {'identical' if not diffs else f'{len(diffs)} differences'} "
              f"({time.perf_counter() - t:.0f} s)")
        for d in diffs[:10]:
            print("   ", d)
    return ok


