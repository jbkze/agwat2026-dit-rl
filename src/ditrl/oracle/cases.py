"""The cases of an oracle and what every oracle does with them: the yield model of a case, the
decoding of schedules onto the agents' action spaces, and shards of the case list.

Every case is one context (a site's weather), one year, one budget and one action space.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ditrl.crop.pyfloat import numpy_sum
from ditrl.getoptis import CompiledYields, StateCache
from ditrl.oracle.settings import OracleSettings

_MODEL: dict = {}   # per worker process: the compiled model of the last context and year


def cases(settings: OracleSettings) -> list[dict]:
    """Every case of the oracle: share budgets first, then the fixed ones (only with
    `fixed_budgets: site`), year by year."""
    kinds = ["share", "fixed"] if settings.fixed_budgets else ["share"]
    found = []
    for kind in kinds:
        for name, ctx in settings.contexts.items():
            if kind == "share":
                budgets = [round(ctx.demand_mm * s) for s in settings.demand_shares]
            else:
                budgets = [b for b in ctx.site.budgets if b > 0]
            for year in ctx.years:
                for budget in budgets:
                    for actions in settings.actions:
                        found.append({"context": name, "year": year, "budget_mm": float(budget),
                                      "budget_kind": kind, "actions": actions})
    return found


def case_id(case: dict) -> str:
    """The name of a case in cases.jsonl, e.g. tunis_1979_B143_agents."""
    return f"{case['context']}_{case['year']}_B{case['budget_mm']:g}_{case['actions']}"


def shard_of(all_cases: list[dict], index: int, count: int) -> list[dict]:
    """Part `index` of `count` (1-based) as one contiguous block, so that the first parts hold the
    budgets that come first (the shares of the demand)."""
    if not 1 <= index <= count:
        raise ValueError(f"shard {index}/{count} does not exist")
    bounds = np.linspace(0, len(all_cases), count + 1).round().astype(int)
    return all_cases[bounds[index - 1]:bounds[index]]


def yield_model(settings: OracleSettings, case: dict):
    """The compiled crop model of the case's context and year, through DecodedYields if the case's
    action space has decisions. A worker keeps only the model of its last context and year: the
    cases come year by year, and every model holds a batch of seasons."""
    key = (settings.section, case["context"], case["year"])
    if key not in _MODEL:
        _MODEL.clear()
        ctx = settings.contexts[case["context"]]
        site = ctx.site
        _MODEL[key] = CompiledYields(years=[case["year"]], soil=site.soil, crop=site.crop,
                                     start=site.planting_date, end=site.season_end,
                                     weather=site.weather, rain=ctx.rain, max_irr=settings.max_irr,
                                     initial_water=site.initial_water_content)
    action = settings.actions[case["actions"]]
    if action:
        return DecodedYields(_MODEL[key], action, settings.state_cache)
    return _MODEL[key]


def decode_action(rows: np.ndarray, action: dict) -> np.ndarray:
    """Schedules (mm per day) onto the decisions of an action space of the plan: every `interval`
    days from `first_day` on, the largest allowed depth not above the water scheduled since the
    previous decision; the rest carries over, so the decoded schedule never uses more water than
    the original one. The allowed depths are `depths`, or any depth up to `max_depth`."""
    rows = np.ascontiguousarray(rows, np.float64)
    if action.get("depths") is None:
        return _decode_continuous(rows, action["interval"], action["first_day"],
                                  float(action["max_depth"]))
    return _decode(rows, action["interval"], action["first_day"],
                   np.asarray(action["depths"], np.float64))


@njit(cache=True)
def _decode_continuous(rows, interval, first_day, max_depth):
    """decode_action for a continuous action 0..max_depth, compiled."""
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
    """decode_action for a list of depths, compiled; the sums are numpy's (pairwise) sums of the
    slices."""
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


class DecodedYields:
    """A yield model that evaluates schedules after `decode_action`, through the compiled
    model's `evaluate_decisions` with a cache of season states of its own."""

    def __init__(self, model, action: dict, cache_size: int):
        self.model, self.action = model, action
        self.cache = StateCache(cache_size)

    def evaluate_many(self, rows: np.ndarray) -> np.ndarray:
        first_day, interval = self.action["first_day"], self.action["interval"]
        decoded = decode_action(rows, self.action)
        return self.model.evaluate_decisions(decoded[:, first_day::interval], first_day,
                                             interval, self.cache)
