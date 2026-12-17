"""The CMA-ES oracle of every context, year and budget (plan section `cma_oracle`).

The cases, the yield models and the action spaces are those of the GET-OPTIS oracle (`ditrl.oracle.getoptis`), and so is the job loop (`getoptis_oracle.run` with `section="cma_oracle"`); only the search differs. One run is pycma's BIPOP-CMA-ES (`cma.fmin2` with `bipop=True`) over a fixed number of irrigation events, each a day and a depth. A schedule that uses more water than the budget is scaled down to it before it is simulated, so every simulated schedule keeps the budget. Runs go in rounds, each with its own seed and number of evaluations, until the best value no longer rises.
"""

from __future__ import annotations

import math
import time

import cma
import numpy as np

from ditrl.oracle.getoptis import DecodedYields, _model, case_id, decode_action
from ditrl.plan import Plan

# Scaled-down schedules use slightly less than the budget, so that rounding never lifts the sum
# above it.
_BELOW_BUDGET = 1 - 1e-12


def schedules(genomes: np.ndarray, n_events: int, days: int, event_mm: float,
              budget: float) -> np.ndarray:
    """Daily depths (mm) [n, days] of genomes [n, 2 * n_events] in [0, 1]: the first half are the
    events' days, the second half their depths up to event_mm. Events on one day add up and are
    capped at event_mm; a schedule above the budget is scaled down to it."""
    genomes = np.clip(genomes, 0.0, 1.0)
    day = (genomes[:, :n_events] * days).astype(int)
    day = np.minimum(day, days - 1)
    depth = event_mm * genomes[:, n_events:]
    rows = np.repeat(np.arange(len(genomes)), n_events)
    out = np.zeros((len(genomes), days))
    np.add.at(out, (rows, day.ravel()), depth.ravel())
    out = np.minimum(out, event_mm)
    total = out.sum(axis=1)
    over = total > budget
    out[over] *= (budget * _BELOW_BUDGET / total[over])[:, None]
    return out


def run_one(model, days: int, budget: float, settings: dict, seed: int) -> dict:
    """One BIPOP-CMA-ES run of `settings["evaluations"]` simulations (plus at most one
    population); returns the best value, its schedule and the number of simulations."""
    n_events = settings["events_per_max"] * math.ceil(budget / settings["event_mm"])
    rng = np.random.default_rng(seed)
    best = {"value": -np.inf, "schedule": None, "evaluations": 0}

    def objective(genomes) -> list:
        rows = schedules(np.asarray(genomes), n_events, days, settings["event_mm"], budget)
        parts = []
        for start in range(0, len(rows), settings["batch_rows"]):
            part = model.evaluate_many(rows[start:start + settings["batch_rows"]])
            parts.append(part[:, 0])
        values = np.concatenate(parts)
        best["evaluations"] += len(rows)
        i = int(np.argmax(values))
        if values[i] > best["value"]:
            best["value"] = float(values[i])
            best["schedule"] = rows[i].copy()
        return list(-values)

    def spent(es) -> bool:
        return best["evaluations"] >= settings["evaluations"]

    def start() -> np.ndarray:
        return rng.uniform(0.0, 1.0, 2 * n_events)

    # pycma takes seed 0 as "seed from the clock"
    options = {"bounds": [0, 1], "seed": seed + 1, "verbose": -9, "termination_callback": spent}
    cma.fmin2(None, start, settings["sigma0"], options, restarts=settings["restarts"],
              bipop=True, parallel_objective=objective)
    return best


def solve(plan: Plan, case: dict, seed: int) -> dict:
    """All runs of one case, in rounds, until the best value has settled."""
    from numba import set_num_threads
    set_num_threads(1)
    cfg = plan.raw["cma_oracle"]
    t0 = time.perf_counter()
    budget = case["budget_mm"]
    days = cfg["season_days"][case["context"]]
    model = _model(plan, case["context"], case["year"], "cma_oracle")
    action = cfg["actions"][case["actions"]]
    if action:
        model = DecodedYields(model, action, cfg["state_cache"])
    rule = cfg["runs"]
    values, found, evaluations = [], [], 0
    converged = False
    while len(values) < rule["max"]:
        before = max(values) if values else -np.inf
        for _ in range(rule["round"]):
            result = run_one(model, days, budget, cfg["cma"], seed * 1000 + len(values))
            values.append(result["value"])
            found.append(result["schedule"])
            evaluations += result["evaluations"]
        if len(values) > rule["round"] and max(values) - before <= rule["converged_within"]:
            converged = True
            break
    best = int(np.argmax(values))
    schedule = found[best][None]
    if action:
        schedule = decode_action(schedule, action)
    water = float(schedule[0].sum())
    if water > budget:
        raise RuntimeError(f"{case_id(case)}: the best schedule uses {water} mm of {budget} mm")
    return {**case, "id": case_id(case), "best_yield_t_ha": float(values[best]),
            "best_schedule_mm": schedule[0].tolist(),   # unrounded: rounding could exceed the budget
            "irrigation_mm": water, "runs": len(values),
            "run_best_values": values, "converged": converged, "evaluations": evaluations,
            "seconds": round(time.perf_counter() - t0, 1), "seed": seed}


if __name__ == "__main__":   # quick self-check of the encoding
    g = np.random.default_rng(0).uniform(0, 1, (200, 12))
    s = schedules(g, 6, 134, 50.0, 143.0)
    assert s.shape == (200, 134) and s.min() >= 0 and s.max() <= 50.0
    assert (s.sum(axis=1) <= 143.0).all()
    print("schedules keep the budget and the event cap")
