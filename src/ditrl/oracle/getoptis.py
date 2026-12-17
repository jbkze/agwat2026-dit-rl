"""The GET-OPTIS oracle of every context, year and budget (plan section `getoptis_oracle`).

Every case is one year, one budget and one action space. Its runs go in rounds through `ditrl.getoptis.run_many` on the compiled crop model until the best value no longer rises; the cases are spread over worker processes, and every finished case is appended to `cases.jsonl` at once, so a stopped job continues where it stopped.

The cases, the yield models, the decoding onto the agents' decisions and the job loop serve the CMA-ES oracle too (`ditrl.oracle.cma`, plan section `cma_oracle`); `section` names the plan section.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
from numba import njit

from ditrl.crop.pyfloat import numpy_sum
from ditrl.plan import Plan
from ditrl.sites import inclusive_range

_MODELS: dict = {}   # per worker process: compiled yield models by (section, context, year)


def cases(plan: Plan, section: str = "getoptis_oracle") -> list[dict]:
    """Every case of the oracle: share budgets first, then the fixed ones (only with
    `fixed_budgets: site`), year by year."""
    cfg = plan.raw[section]
    kinds = ["share"]
    if cfg.get("fixed_budgets") == "site":
        kinds.append("fixed")
    found = []
    for kind in kinds:
        for name, ctx in cfg["contexts"].items():
            site = plan.sites[ctx["site"]]
            if kind == "share":
                budgets = [round(cfg["demand_mm"][name] * s) for s in cfg["demand_shares"]]
            else:
                budgets = [b for b in site.budgets if b > 0]
            for year in inclusive_range(ctx["years"]):
                for budget in budgets:
                    for actions in cfg["actions"]:
                        found.append({"context": name, "year": year, "budget_mm": float(budget),
                                      "budget_kind": kind, "actions": actions})
    return found


def case_id(case: dict) -> str:
    return f"{case['context']}_{case['year']}_B{case['budget_mm']:g}_{case['actions']}"


def decode(rows: np.ndarray, interval: int, first_day: int, depths: np.ndarray | None,
           max_depth: float | None = None) -> np.ndarray:
    """Schedules (mm per day) onto the agents' decisions: on each decision day the largest
    allowed depth not above the water scheduled since the previous decision; the rest carries
    over, so the decoded schedule never uses more water than the original one. Without `depths`
    the action is continuous: any depth up to `max_depth`."""
    rows = np.ascontiguousarray(rows, np.float64)
    if depths is None:
        return _decode_continuous(rows, interval, first_day, float(max_depth))
    return _decode(rows, interval, first_day, np.asarray(depths, np.float64))


@njit(cache=True)
def _decode_continuous(rows, interval, first_day, max_depth):
    """decode for a continuous action 0..max_depth, compiled."""
    out = np.zeros_like(rows)
    for i in range(rows.shape[0]):
        carry = numpy_sum(rows[i, :first_day])
        for t in range(first_day, rows.shape[1], interval):
            water = carry + numpy_sum(rows[i, t:t + interval])
            pick = min(water, max_depth)
            out[i, t] = pick
            carry = water - pick
    return out


@njit(cache=True)
def _decode(rows, interval, first_day, depths):
    """decode, compiled; the sums are numpy's (pairwise) sums of the slices."""
    out = np.zeros_like(rows)
    for i in range(rows.shape[0]):
        carry = numpy_sum(rows[i, :first_day])
        for t in range(first_day, rows.shape[1], interval):
            water = carry + numpy_sum(rows[i, t:t + interval])
            pick = -np.inf
            for d in depths:
                if d <= water + 1e-9 and d > pick:
                    pick = d
            out[i, t] = pick
            carry = water - pick
    return out


def decode_action(rows: np.ndarray, action: dict) -> np.ndarray:
    """decode with the settings of one action space of the plan (`depths` or `max_depth`)."""
    return decode(rows, action["interval"], action["first_day"], action.get("depths"),
                  action.get("max_depth"))


class DecodedYields:
    """A yield model that evaluates schedules after `decode_action`, through the compiled
    model's `evaluate_decisions` with a cache of season states of its own."""

    def __init__(self, model, action: dict, cache_size: int):
        from ditrl.getoptis.algorithm import StateCache
        self.model, self.action = model, action
        self.cache = StateCache(cache_size)

    def evaluate_many(self, rows: np.ndarray) -> np.ndarray:
        first_day, interval = self.action["first_day"], self.action["interval"]
        decoded = decode_action(rows, self.action)
        return self.model.evaluate_decisions(decoded[:, first_day::interval], first_day,
                                             interval, self.cache)


def _model(plan: Plan, context: str, year: int, section: str = "getoptis_oracle"):
    from ditrl.getoptis.algorithm import CompiledYields
    key = (section, context, year)
    if key not in _MODELS:
        cfg = plan.raw[section]
        ctx = cfg["contexts"][context]
        site = plan.sites[ctx["site"]]
        iwc = site.initial_water_content
        model = CompiledYields(years=[year], soil=site.soil, crop=site.crop,
                               start=site.planting_date, end=site.season_end,
                               weather=site.weather, rain=ctx.get("rain", site.rain),
                               max_irr=cfg["max_irr"], initial_water=iwc)
        _MODELS[key] = model
    return _MODELS[key]


def solve(plan: Plan, case: dict, seed: int) -> dict:
    """All runs of one case, in rounds, until the best value has settled."""
    from numba import set_num_threads

    from ditrl.getoptis.algorithm import MatlabRandom, Settings, run_many
    set_num_threads(1)
    cfg = plan.raw["getoptis_oracle"]
    t0 = time.perf_counter()
    model = _model(plan, case["context"], case["year"])
    action = cfg["actions"][case["actions"]]
    if action:
        model = DecodedYields(model, action, cfg["state_cache"])
    st = replace(Settings(), watervol_mm=case["budget_mm"],
                 season=cfg["season_days"][case["context"]], **cfg["settings"])
    rule = cfg["runs"]
    values, calendars, evaluations = [], [], 0
    converged = False
    while len(values) < rule["max"]:
        seeds = [seed * 1000 + len(values) + i for i in range(rule["round"])]
        results = run_many(model, [st] * len(seeds), [MatlabRandom(s) for s in seeds])
        before = max(values) if values else -np.inf
        values += [r.best_value for r in results]
        calendars += [r.best_calendar / st.multi for r in results]
        evaluations += sum(r.evaluations for r in results)
        if len(values) > rule["round"] and max(values) - before <= rule["converged_within"]:
            converged = True
            break
    best = int(np.argmax(values))
    schedule = calendars[best][None]
    if action:
        schedule = decode_action(schedule, action)
    return {**case, "id": case_id(case), "best_yield_t_ha": float(values[best]),
            "best_schedule_mm": np.round(schedule[0], 6).tolist(),
            "irrigation_mm": float(schedule[0].sum()), "runs": len(values),
            "run_best_values": values, "converged": converged, "evaluations": evaluations,
            "seconds": round(time.perf_counter() - t0, 1), "seed": seed}


def _solve_in_worker(plan_raw: dict, case: dict, seed: int, section: str) -> dict:
    plan = Plan(plan_raw)
    if section == "cma_oracle":
        from ditrl.oracle import cma
        return cma.solve(plan, case, seed)
    return solve(plan, case, seed)


def shard_of(all_cases: list[dict], index: int, count: int) -> list[dict]:
    """Part `index` of `count` (1-based) as one contiguous block, so that the first parts hold the
    budgets that come first (the shares of the demand)."""
    if not 1 <= index <= count:
        raise ValueError(f"shard {index}/{count} does not exist")
    bounds = np.linspace(0, len(all_cases), count + 1).round().astype(int)
    return all_cases[bounds[index - 1]:bounds[index]]


def run(plan: Plan, out_dir: Path, workers: int, limit: int | None = None,
        shard: tuple[int, int] | None = None, section: str = "getoptis_oracle") -> int:
    """Solve every case (of the shard) not yet in out_dir/cases.jsonl; returns the number of
    open cases left. `section` picks the oracle: getoptis_oracle or cma_oracle."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cases.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}
    numbered = list(enumerate(cases(plan, section)))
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
        futures = [pool.submit(_solve_in_worker, plan.raw, c, i, section) for i, c in todo]
        for future in as_completed(futures):
            result = future.result()
            f.write(json.dumps(result) + "\n")
            f.flush()
            os.fsync(f.fileno())
            finished += 1
            elapsed = time.perf_counter() - t0
            (out_dir / "progress.json").write_text(json.dumps(
                {"step": section, "done_this_run": finished, "done": len(done) + finished,
                 "total": total, "seconds": round(elapsed, 1)}))
            if finished % 20 == 0 or finished == len(todo):
                print(f"{len(done) + finished} of {total} cases, {elapsed / 60:.1f} min")
    (out_dir / "summary.json").write_text(json.dumps({"cases": total, "solved": len(done) + finished}))
    (out_dir / "DONE").write_text("")
    return total - len(done) - finished
