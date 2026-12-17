"""DRL jobs of the plan, trained in groups with the batched trainer.

    ditrl --runs runs/batch batch run <selection> [--max-agents N] [--envs-per-agent E]
                                                  [--workers W] [--threads T]

The DRL jobs of the selection are grouped by what the agents of a group must share (site, features,
actions, decision interval, PPO settings, stopping rule, evaluation interval), every group is
trained by ditrl.training.train, and every job gets the same files as a job of `ditrl run`, so
`ditrl export` and the reports read them unchanged. Its weights are in model.npz instead of
model.zip. Finished jobs are skipped; a group is trained again only for its unfinished jobs.

With `--workers W`, W processes train the groups side by side, each with `--threads T` threads.
Processes scale better than threads. On an M3 MacBook Air (4 performance and 4 efficiency cores),
stage2 ran at 77,000 agent steps per second as one process of 8 threads, 98,000 as 4 processes of
1 thread and 107,000 as 4 processes of 2 threads or 8 of 1. The default on Apple silicon is
therefore one process per performance core, and on other machines one process per core, leaving
two cores free. Each process gets an equal share of the cores as threads. W and T do not affect
the results: an agent's random numbers depend on the group it is trained in, which only
`--max-agents` and the plan decide, and the threads split work between independent agents and
seasons.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from ditrl.crop.season import StartStates
from ditrl.plan import Job, Plan
from ditrl.runner import LOG_FORMAT, manifest
from ditrl.store import RESULT, Store, write_csv, write_json
from ditrl.tasks import year_split
from ditrl.training.observations import resolve
from ditrl.training.ppo import PPOConfig
from ditrl.training.train import AgentJob, Group, train_group

log = logging.getLogger("ditrl")
PPO_KEYS = ("learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda",
            "clip_range", "ent_coef", "vf_coef", "max_grad_norm")


def ppo_config(cfg: dict) -> PPOConfig:
    ppo = dict(cfg.get("ppo", {}))
    arch = ppo.pop("policy_kwargs", {}).get("net_arch")
    unknown = set(ppo) - set(PPO_KEYS)
    if unknown:
        raise ValueError(f"PPO settings the batched trainer does not know: {sorted(unknown)}")
    return PPOConfig(**ppo, **({"net_arch": tuple(arch)} if arch else {}))


def group_key(job: Job) -> str:
    cfg = job.config
    shared = {"site": job.site, "observation": cfg.get("observation", "DRL1"),
              "depths": cfg.get("depths"), "max_depth": cfg.get("max_depth"),
              "interval": cfg["interval"], "ppo": cfg.get("ppo", {}), "training": cfg["training"],
              "eval_every": cfg["eval_every"]}
    return json.dumps(shared, sort_keys=True)


def agent_job(job: Job, plan: Plan) -> AgentJob:
    cfg = job.config
    if cfg.get("noise"):
        raise ValueError(f"{job.id}: observation noise is only for evaluation jobs")
    train, val, test = year_split(job, plan)
    budget = (cfg["budget_pool"] if cfg.get("budget_pool")
              else np.inf if job.budget is None else float(job.budget))
    return AgentJob(name=job.id, seed=job.seed, budget=budget,
                    constraint=cfg.get("constraint", "clip"), reward=cfg.get("reward", "terminal"),
                    train_years=list(train), val_years=list(val), test_years=list(test),
                    penalty=cfg.get("penalty", 0.0), dense_weight=cfg.get("dense_weight", 1.0),
                    normalize=bool(cfg.get("normalize")),
                    normalize_seasons=cfg.get("normalize_seasons", 20))


def _write(job: Job, outcome, store: Store, group: Group, envs: int, seconds: float,
           commit: str, agents, index: int) -> None:
    out = store.job_dir(job)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "job.json", job.to_dict())
    seasons = outcome.seasons
    write_csv(out / "seasons.csv", [{"split": split, **s} for split in ("test", "val")
                                    for s in seasons[split]])
    write_csv(out / "learning.csv", outcome.curve)
    write_csv(out / "convergence.csv", outcome.blocks)
    if outcome.scale is not None:
        write_json(out / "scale.json", {"mean": outcome.scale[0].tolist(),
                                        "std": outcome.scale[1].tolist()})
    params = {k: getattr(group.ppo, k) for k in PPO_KEYS}
    params.update(net_arch=str(list(group.ppo.net_arch)),
                  algorithm="batched PPO (ditrl.training)", envs_per_agent=envs, seed=job.seed)
    write_json(out / "hyperparameters.json", params)
    np.savez_compressed(out / "model.npz", policy=agents.pi_flat[index],
                        value=agents.vf_flat[index], log_std=agents.log_std[index],
                        policy_sizes=agents.pi_layout.sizes, value_sizes=agents.vf_layout.sizes)
    result = {"steps_trained": outcome.steps_trained, "stopped_by": outcome.stopped_by,
              "resumed_at": 0,
              "test_mean_yield_t_ha": float(np.mean([s["yield_t_ha"] for s in seasons["test"]])),
              "val_mean_yield_t_ha": float(np.mean([s["yield_t_ha"] for s in seasons["val"]])),
              "seconds": round(seconds, 1), "commit": commit, "trainer": "batch"}
    write_json(out / RESULT, result)


def _chunks(plan: Plan, store: Store, selection: list[str], max_agents: int) -> list[list[Job]]:
    """The unfinished DRL jobs of the selection, in groups of at most max_agents."""
    jobs = [j for j in plan.jobs(selection) if j.kind == "drl" and not store.done(j)]
    groups: dict[str, list[Job]] = {}
    for job in jobs:
        groups.setdefault(group_key(job), []).append(job)
    log.info("%d unfinished DRL jobs in %d groups", len(jobs), len(groups))
    return [members[lo:lo + max_agents] for members in groups.values()
            for lo in range(0, len(members), max_agents)]


_STARTS: dict[str, StartStates] = {}   # per process: the season starts of each site


def train_chunk(plan: Plan, store: Store, chunk: list[Job], envs: int, commit: str,
                number: int) -> int:
    """Train one group of jobs and write their files; returns the number of jobs."""
    first = chunk[0]
    cfg = first.config
    group = Group(features=resolve(cfg.get("observation", "DRL1")), interval=cfg["interval"],
                  ppo=ppo_config(cfg), training=cfg["training"], eval_every=cfg["eval_every"],
                  envs_per_agent=envs, depths=cfg.get("depths"), max_depth=cfg.get("max_depth"),
                  prices=plan.prices)
    site = plan.sites[first.site]
    starts = _STARTS.setdefault(site.name, StartStates(site))
    log.info("group %d: %d agents (%s, first job %s)", number, len(chunk), first.experiment,
             first.id)
    t0 = time.perf_counter()
    holder = {}
    outcomes = train_group(starts, group, [agent_job(j, plan) for j in chunk], seed=first.seed,
                           log=log.info, keep=holder)
    seconds = (time.perf_counter() - t0) / len(chunk)
    for i, (job, outcome) in enumerate(zip(chunk, outcomes)):
        _write(job, outcome, store, group, envs, seconds, commit, holder["agents"], i)
    return len(chunk)


def _worker(raw: dict, root: str, chunk: list[Job], envs: int, commit: str, number: int,
            threads: int = 1) -> int:
    import numba
    import torch
    torch.set_num_threads(1)
    numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, force=True)
    return train_chunk(Plan(raw), Store(root), chunk, envs, commit, number)


def run(plan: Plan, store: Store, selection: list[str], max_agents: int, envs: int,
        workers: int = 1, threads: int | None = None) -> int:
    """Train the unfinished DRL jobs of the selection in groups, on `workers` processes of
    `threads` threads each (None: numba's own number in one process, else 1); returns the number
    of groups."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, force=True)
    store.manifests.mkdir(parents=True, exist_ok=True)
    info = manifest(selection, None, 0)
    info["trainer"] = {"kind": "batch", "max_agents": max_agents, "envs_per_agent": envs,
                       "workers": workers, "threads": threads}
    write_json(store.manifests / f"{info['started'].replace(':', '')}_{info['host']}_batch.json",
               info)
    # largest groups first, so that the small remainders fill the processes at the end; a group's
    # outcomes depend only on its jobs and its seed, not on when it runs
    chunks = sorted(_chunks(plan, store, selection, max_agents), key=len, reverse=True)
    if workers <= 1:
        if threads:
            import numba
            numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
        for number, chunk in enumerate(chunks, 1):
            train_chunk(plan, store, chunk, envs, info["commit"], number)
        return len(chunks)
    # numba's threads of every process, and one thread for the rest: set before the processes
    # start and import numba
    single = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    single["NUMBA_NUM_THREADS"] = str(max(1, threads or 1))
    saved = {k: os.environ.get(k) for k in single}
    os.environ.update(single)
    try:
        # spawned, not forked (Linux's default): a forked process keeps the numba configuration of
        # the parent, which has imported numba, and numba then refuses the thread count above
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_worker, plan.raw, str(store.root), chunk, envs, info["commit"],
                                   number, threads or 1) for number, chunk in enumerate(chunks, 1)]
            for future in as_completed(futures):
                future.result()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return len(chunks)
