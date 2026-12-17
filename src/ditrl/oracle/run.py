"""Solving the cases of an oracle, behind `ditrl getoptis oracle` and `ditrl cma oracle`.

The runs of a case go in rounds until the best value no longer rises. The cases are spread over
worker processes, and every finished case is appended to `cases.jsonl` at once, so a stopped job
continues where it stopped. The search itself is the oracle's own (`ditrl.oracle.getoptis`,
`ditrl.oracle.cma`): a module with `search(model, case, settings, seeds)`, one Run per seed, and
`STRICT_BUDGET`.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numba import set_num_threads

from ditrl.oracle.cases import case_id, cases, decode_action, shard_of, yield_model
from ditrl.oracle.settings import ORACLES, OracleSettings
from ditrl.plan import Plan


class Run(NamedTuple):
    """One run of a search: the best value it found, that schedule (mm per day) and the number
    of simulations it took."""

    value: float
    schedule: np.ndarray
    evaluations: int


def solve(settings: OracleSettings, case: dict, seed: int) -> dict:
    """All runs of one case, in rounds, until the best value has settled; run k gets the seed
    `seed * 1000 + k`. The best schedule is decoded onto the case's action space."""
    oracle = import_module(ORACLES[settings.section][0])
    t0 = time.perf_counter()
    model = yield_model(settings, case)
    rounds = settings.rounds
    values, schedules, evaluations = [], [], 0
    converged = False
    while len(values) < rounds.max:
        before = max(values) if values else -np.inf
        seeds = [seed * 1000 + len(values) + i for i in range(rounds.size)]
        for found in oracle.search(model, case, settings, seeds):
            values.append(found.value)
            schedules.append(found.schedule)
            evaluations += found.evaluations
        if len(values) > rounds.size and max(values) - before <= rounds.converged_within:
            converged = True
            break
    best = int(np.argmax(values))
    schedule = schedules[best][None]
    action = settings.actions[case["actions"]]
    if action:
        schedule = decode_action(schedule, action)
    schedule = schedule[0]
    water = float(schedule.sum())
    if oracle.STRICT_BUDGET:
        if water > case["budget_mm"]:
            raise RuntimeError(f"{case_id(case)}: the best schedule uses {water} mm of "
                               f"{case['budget_mm']} mm")
        written = schedule.tolist()   # unrounded: rounding could exceed the budget
    else:
        written = np.round(schedule, 6).tolist()
    return {**case, "id": case_id(case), "best_yield_t_ha": float(values[best]),
            "best_schedule_mm": written, "irrigation_mm": water, "runs": len(values),
            "run_best_values": values, "converged": converged, "evaluations": evaluations,
            "seconds": round(time.perf_counter() - t0, 1), "seed": seed}


def _solve_in_worker(settings: OracleSettings, case: dict, seed: int) -> dict:
    set_num_threads(1)
    return solve(settings, case, seed)


def run(plan: Plan, out_dir: Path, workers: int, limit: int | None = None,
        shard: tuple[int, int] | None = None, section: str = "getoptis_oracle") -> int:
    """Solve every case (of the shard) not yet in out_dir/cases.jsonl; returns the number of
    open cases left. `section` picks the oracle: getoptis_oracle or cma_oracle. A case's seed is
    its place in the list of all cases."""
    settings = OracleSettings.from_plan(plan, section)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cases.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}
    numbered = list(enumerate(cases(settings)))
    if shard is not None:
        numbered = shard_of(numbered, *shard)
    todo = [(i, c) for i, c in numbered if case_id(c) not in done]
    if limit is not None:   # a smoke test: only the first open cases
        todo = todo[:limit]
    total = len(numbered)
    print(f"{total} cases, {len(done)} done, {len(todo)} to solve with {workers} workers")
    t0 = time.perf_counter()
    finished = 0
    with ProcessPoolExecutor(workers) as pool, path.open("a") as f:
        futures = [pool.submit(_solve_in_worker, settings, c, i) for i, c in todo]
        for future in as_completed(futures):
            f.write(json.dumps(future.result()) + "\n")
            f.flush()
            os.fsync(f.fileno())
            finished += 1
            elapsed = time.perf_counter() - t0
            (out_dir / "progress.json").write_text(json.dumps(
                {"step": section, "done_this_run": finished, "done": len(done) + finished,
                 "total": total, "seconds": round(elapsed, 1)}))
            if finished % 20 == 0 or finished == len(todo):
                print(f"{len(done) + finished} of {total} cases, {elapsed / 60:.1f} min")
    (out_dir / "summary.json").write_text(json.dumps({"cases": total,
                                                      "solved": len(done) + finished}))
    (out_dir / "DONE").write_text("")
    return total - len(done) - finished
