"""Speed of the crop model: the fork, one season at a time, against the compiled daily step over batches of seasons (plan section `speed`).

Both get the same decisions, a random depth every few days as in the DRL environment, and the final yields and water use of the fork's seasons must equal those of the compiled step bit for bit. With `with_golden`, the reference seasons are recorded again on this machine and the ports and the compiled step are compared against them, so a different platform cannot pass unnoticed.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
from numba import config as numba_config
from numba import get_num_threads, set_num_threads

from ditrl.crop.season import StartStates
from ditrl.plan import Plan
from ditrl.crop.fork import SeasonStarts, season_result


def _decisions(cfg: dict, n: int, max_decisions: int) -> np.ndarray:
    rng = np.random.default_rng(cfg["seed"])
    return rng.choice(np.asarray(cfg["depths"], float), size=(n, max_decisions))


def _fork(site, years, decisions, interval) -> tuple[float, np.ndarray]:
    """Seconds per season and (yield, irrigation) of each season through the fork."""
    starts = SeasonStarts(site)
    for year in set(years):
        starts(year)  # the start templates are not part of the timing
    results = []
    t0 = time.perf_counter()
    for i, year in enumerate(years):
        model = starts(year)
        k = 0
        while not model._clock_struct.model_is_finished:
            model._param_struct.IrrMngt.depth = decisions[i, k]
            model.run_model(num_steps=1, initialize_model=False)
            model._param_struct.IrrMngt.depth = 0.0
            if not model._clock_struct.model_is_finished:
                model.run_model(num_steps=interval - 1, initialize_model=False)
            k += 1
        r = season_result(model)
        results.append((r["yield_t_ha"], r["irrigation_mm"]))
    return (time.perf_counter() - t0) / len(years), np.array(results)


def _compiled(starts, years, decisions, interval) -> tuple[float, float, np.ndarray]:
    """Seconds per season to build the batch and to simulate it, and (yield, irrigation)."""
    t0 = time.perf_counter()
    batch = starts.batch(years)
    t1 = time.perf_counter()
    k = 0
    while not batch.finished.all():
        batch.advance(decisions[:len(years), k], days=interval)
        k += 1
    t2 = time.perf_counter()
    n = len(years)
    return (t1 - t0) / n, (t2 - t1) / n, batch.final[:, [0, 3]].copy()


def _golden(plan: Plan, out_dir: Path) -> dict:
    from ditrl.crop import golden
    from ditrl.crop.fork import PORTS
    from ditrl.paths import REPO
    changed = golden.record(plan)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / plan.raw["golden"]["digest"], out_dir / "digest_here.csv")
    return {"reference_seasons_differing_from_git_digest": changed,
            "ports_identical": golden.compare(plan, sorted(PORTS)),
            "compiled_step_identical": golden.compare(plan, [], compiled_season=True)}


def run(plan: Plan, out_dir: Path, with_golden: bool = False) -> dict:
    cfg = plan.raw["speed"]
    site = plan.sites[cfg["site"]]
    years = site.train_years
    interval = cfg["interval"]
    largest = max(cfg["batch_sizes"])
    max_decisions = 400 // interval  # more decisions than any season has days
    decisions = _decisions(cfg, largest, max_decisions)
    season_years = [years[i % len(years)] for i in range(largest)]
    max_threads = get_num_threads()
    report = {
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "cpu_count": os.cpu_count(), "numba_threads": max_threads,
                    "numba_threading_layer": numba_config.THREADING_LAYER,
                    "commit": os.environ.get("DITRL_COMMIT", "unknown")},
        "settings": cfg,
    }
    if with_golden:
        report["golden"] = _golden(plan, out_dir)
        print(json.dumps(report["golden"]))

    n_fork = cfg["fork_seasons"]
    fork_seconds, fork_results = _fork(site, season_years[:n_fork], decisions, interval)
    report["fork"] = {"seconds_per_season": fork_seconds, "seasons_per_second": 1 / fork_seconds}
    print(f"fork: {fork_seconds * 1000:.1f} ms per season")

    starts = StartStates(site)
    t0 = time.perf_counter()
    for year in years:
        starts.season(year)
    report["start_states_seconds_per_year"] = (time.perf_counter() - t0) / len(years)
    set_num_threads(max_threads)
    _compiled(starts, season_years[:8], decisions, interval)  # compiles, if not cached

    rows = []
    for size in cfg["batch_sizes"]:
        for threads in cfg["threads"]:
            if threads > max_threads or (size == 1 and threads > 1):
                continue
            set_num_threads(threads)
            setup, sim, results = _compiled(starts, season_years[:size], decisions, interval)
            same = None
            if size >= n_fork:
                same = bool(np.array_equal(results[:n_fork], fork_results))
            rows.append({"batch": size, "threads": threads, "setup_seconds_per_season": setup,
                         "simulation_seconds_per_season": sim, "seasons_per_second": 1 / sim,
                         "times_the_fork": fork_seconds / sim, "same_as_fork": same})
            print(f"batch {size:6d}, {threads:2d} threads: {sim * 1e6:9.1f} us per season, "
                  f"{1 / sim:9.0f} seasons/s, {fork_seconds / sim:7.0f}x the fork, setup "
                  f"{setup * 1e6:7.1f} us per season, same yields as the fork: {same}")
    set_num_threads(max_threads)
    report["compiled"] = rows

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "speed.json").write_text(json.dumps(report, indent=2, default=str))
    return report
