"""GET-OPTIS, the genetic algorithm for one irrigation schedule per season, ported from MATLAB.

Line-by-line port of `GET_OPTIS_2019.m` (TU Dresden, version 2.1) and its helpers `GO_Crossover.m`,
`GO_Mutate.m`, `GO_FixSchedule.m`, `GO_KillMinWater.m`, `GO_CalendToSchedule.m`,
`GO_ScheduleToCalend.m`, `randfixedsum.m` and `CalculateObjectiveFun.m`, in the configuration the
MATLAB entry point hard-codes: flexible dates (`opt.mode = 1`), mutation only after a lost
tournament (`opt.muttype = 2`), no adaptive mutation widths (`opt.dvar = 0`), objective = quantile
of the yields (`conf.obj_function = 1`), no restart from a crashed run. The other branches are not
reachable from `GET_OPTIS_2019.m` and are not ported; `opt.mode = 2` would even fail there, because
it reads `conf.irr.skip_days`, which is never set.

The port keeps every floating-point operation in MATLAB's order, so that a recorded random stream
gives the same numbers as Octave running the original files. Odd MATLAB behaviour is kept and
marked with "MATLAB quirk".

Water volumes are held in "scaled" units (mm times `Settings.multi`), as in MATLAB; the yield model
receives millimetres.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

YieldModel = Callable[[np.ndarray], np.ndarray]
"""Daily irrigation depths in mm for the season -> one yield per simulated year."""

REALMAX = np.finfo(float).max  # randfixedsum.m:58, MATLAB `realmax`
TINY = 2.0**-1074  # randfixedsum.m:60, smallest positive double


@dataclass(frozen=True)
class Settings:
    """GET-OPTIS settings with the MATLAB defaults; the comment names the line they come from."""

    watervol_mm: float = 800.0  # GET_OPTIS_2019.m:64, argument q (getoptis.batch passes 800)
    mindt: int = 0  # :63, argument dt, minimum gap in days between events (getoptis.batch: 0)
    quantile: float = 0.1  # :70, argument yield_quantile (getoptis.batch: 0.1)
    season: int = 130  # :62, days in the schedule
    maxvol_mm: float = 50.0  # :65, largest single event
    minvol_mm: float = 1.0  # :66, smallest single event
    popsize: int = 10  # :72
    endgen: int = 80  # :73, the loop stops when `generation` reaches this value (:203)
    stagnation: int = 10  # :80, generations in the improvement window
    tournsize: int = 5  # :82
    crossprob: float = 1 / 3  # :83
    crosspart: float = 0.8  # :84, chance that a parent's event survives the crossover
    multi: float = 1000.0  # :86, `10^3`, scale factor for water volumes
    min_irrs: int = 2  # :92, fewest events a crossover child may have

    @property
    def irr_factor(self) -> float:
        """:74, crowds the initial events into the first part of the season (uses mm)."""
        return min(2.0, max(math.floor(math.sqrt(1000 / self.watervol_mm) * 10) / 10, 1.0))

    @property
    def watervol(self) -> float:
        """:96, seasonal budget in scaled units."""
        return self.watervol_mm * self.multi

    @property
    def minvol(self) -> float:
        """:97"""
        return self.minvol_mm * self.multi

    @property
    def maxvol(self) -> float:
        """:98"""
        return self.maxvol_mm * self.multi

    @property
    def dt(self) -> float:
        """:101, standard deviation of the date mutation in days."""
        return max(1, math.floor((5 + 5 * (45 - self.watervol / 10**4) / 30) / self.irr_factor))

    @property
    def dw(self) -> float:
        """:102, standard deviation of the volume mutation in scaled units."""
        return 1500 - math.floor(self.multi * (45 - self.watervol / 10**4) / 30)

    @property
    def ini_min_irrs(self) -> int:
        """:106, fewest events a schedule may have."""
        return math.ceil(self.watervol / self.maxvol)

    @property
    def ini_max_irrs(self) -> int:
        """:107"""
        return math.floor(self.watervol / self.minvol)

    @property
    def max_irrs(self) -> int:
        """:267, most events a mutated schedule may have."""
        return math.floor(self.season / (self.mindt + 1))

    @property
    def initial_size(self) -> int:
        """:77 and :126, `popsize + popsize/2` random schedules; the best `popsize` stay."""
        return math.floor(self.popsize + self.popsize / 2)


class MatlabRandom:
    """The random primitives the MATLAB code calls, drawn from numpy.

    Replace it by a subclass that replays a recorded stream to reproduce a MATLAB or Octave run.
    """

    def __init__(self, seed: int | None = None) -> None:
        self.gen = np.random.default_rng(seed)  # seed None = `rng("shuffle")`, GET_OPTIS_2019.m:122

    def rand(self, n: int | None = None) -> float | np.ndarray:
        """`rand` (scalar) or `rand(n, 1)` / `rand(1, n)`: uniform on (0, 1)."""
        return float(self.gen.random()) if n is None else self.gen.random(n)

    def randn(self) -> float:
        """Scalar `randn`."""
        return float(self.gen.standard_normal())

    def randi(self, lo: int, hi: int) -> int:
        """`randi([lo hi])`."""
        return int(self.gen.integers(lo, hi, endpoint=True))

    def randperm(self, n: int, k: int) -> np.ndarray:
        """`randperm(n, k)`: k distinct integers from 1..n, as doubles."""
        return self.gen.permutation(n)[:k] + 1.0

    def normrnd(self, mu: float, sigma: float) -> float:
        """`normrnd(mu, sigma)`, computed as MATLAB's normrnd.m does: `randn .* sigma + mu`."""
        return self.randn() * sigma + mu


@dataclass
class Result:
    """Everything one run produced, in MATLAB's layout: row i of `irrs` belongs to `res[i]`."""

    res: np.ndarray  # objective values, initial best `popsize` first, then `popsize` per generation
    irrs: np.ndarray  # calendars in scaled units, one row per entry of `res`
    generation: int  # value of MATLAB's `generation` counter when the loop ended
    evaluations: int  # calls of the yield model

    @property
    def best(self) -> int:
        """:298, index of the first maximum."""
        return int(np.argmax(self.res))

    @property
    def best_value(self) -> float:
        return float(self.res[self.best])

    @property
    def best_calendar(self) -> np.ndarray:
        """:299, best calendar in scaled units (MATLAB's `irrmax`); divide by `Settings.multi`."""
        return self.irrs[self.best]


# --- arithmetic exactly as MATLAB/Octave does it -------------------------------------------------


def seqsum(x: np.ndarray) -> float:
    """`sum(x)` adding left to right, as Octave does (numpy's sum adds pairwise)."""
    return float(np.cumsum(x)[-1]) if len(x) else 0.0


def mround(x: float | np.ndarray) -> float | np.ndarray:
    """MATLAB `round`: halves away from zero (numpy rounds halves to even)."""
    t = np.trunc(x)
    return np.where(np.abs(x - t) >= 0.5, t + np.sign(x), t)[()]


def matlab_quantile(x: np.ndarray, p: float) -> float:
    """MATLAB's default `quantile(x, p)` for a vector without NaN.

    Follows prctile.m, which `quantile` calls with `100*p`: the sorted values sit at the
    probabilities (i - 0.5)/n, with linear interpolation between them (numpy's method="hazen"),
    evaluated with MATLAB's formula so that the last bit matches.
    """
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    r = (100 * p / 100) * n
    k = math.floor(r + 0.5)  # 1-based index of the value just below r
    kp1 = k + 1
    r = r - k
    k, kp1 = max(k, 1), min(kp1, n)
    if r == -0.5 or x[k - 1] == x[kp1 - 1]:  # exact hit or identical neighbours: copy the value
        return float(x[k - 1])
    return float((0.5 + r) * x[kp1 - 1] + (0.5 - r) * x[k - 1])


# --- operators --------------------------------------------------------------------------------


def randfixedsum(n: int, s: float, a: float, b: float, rng: MatlabRandom) -> np.ndarray:
    """randfixedsum.m with m = 1: n values in [a, b] that sum to s, uniform on that set.

    Roger Stafford's algorithm. The volume output `v` is not computed, GET-OPTIS discards it.
    """
    if n < 1 or s < n * a or s > n * b or a >= b:  # randfixedsum.m:43-47
        raise ValueError("randfixedsum needs n >= 1, n*a <= s <= n*b and a < b")
    s = (s - n * a) / (b - a)
    k = max(min(math.floor(s), n - 1), 0)
    s = max(min(s, k + 1), k)
    s1 = s - np.arange(k, k - n, -1, dtype=float)
    s2 = np.arange(k + n, k, -1, dtype=float) - s
    w = np.zeros((n, n + 1))
    w[0, 1] = REALMAX
    t = np.zeros((n - 1, n))
    for i in range(2, n + 1):
        tmp1 = w[i - 2, 1 : i + 1] * s1[:i] / i
        tmp2 = w[i - 2, 0:i] * s2[n - i : n] / i
        w[i - 1, 1 : i + 1] = tmp1 + tmp2
        tmp3 = w[i - 1, 1 : i + 1] + TINY
        tmp4 = s2[n - i : n] > s1[:i]
        t[i - 2, :i] = (tmp2 / tmp3) * tmp4 + (1 - tmp1 / tmp3) * ~tmp4
    x = np.zeros(n)
    rt = rng.rand(n - 1)  # random choice of the simplex type
    rs = rng.rand(n - 1)  # random position inside the simplex
    j = k + 1  # 1-based column of t
    sm, pr = 0.0, 1.0
    for i in range(n - 1, 0, -1):
        e = float(rt[n - i - 1] <= t[i - 1, j - 1])
        sx = rs[n - i - 1] ** (1 / i)
        sm = sm + (1 - sx) * pr * s / (i + 1)
        pr = sx * pr
        x[n - i - 1] = sm + pr * e
        s = s - e
        j = j - int(e)
    x[n - 1] = sm + pr * s
    order = np.argsort(rng.rand(n), kind="stable")  # random permutation via sort(rand(n, 1))
    return (b - a) * x[order] + a


def calend_to_schedule(calendar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GO_CalendToSchedule.m: days (1-based) and volumes of the days with water."""
    days = np.flatnonzero(calendar > 0)
    return days + 1.0, calendar[days].astype(float)


def schedule_to_calend(days: np.ndarray, water: np.ndarray, season: int) -> np.ndarray:
    """GO_ScheduleToCalend.m: events after the season are dropped, events on one day add up."""
    calendar = np.zeros(season)
    for d, v in zip(days, water):
        if d <= season:
            calendar[int(d) - 1] += v
    return calendar


def kill_min_water(water: np.ndarray) -> np.ndarray:
    """GO_KillMinWater.m: remove the smallest event(s) and spread their water over the others."""
    water = water.copy()
    if np.count_nonzero(water > 0) > 1:
        minw = water[water > 0].min()
        hit = water == minw
        res_water = minw * np.count_nonzero(hit)
        water[hit] = 0
        rest = water != 0
        water[rest] = water[rest] + res_water / np.count_nonzero(rest)
    return water


def fix_schedule(days: np.ndarray, water: np.ndarray, st: Settings) -> np.ndarray:
    """GO_FixSchedule.m (mode 1): merge events closer than `mindt`, then apply the volume limits."""
    water = water.astype(float)
    if len(days) > 1:  # join events at most `mindt` days after the last kept one
        lastday, last = days[0], 0
        for i in range(1, len(days)):
            if days[i] - lastday <= st.mindt:
                water[last] = water[last] + water[i]
                water[i] = 0
            else:
                lastday, last = days[i], i
    nonzero = water != 0
    count = np.count_nonzero(nonzero)
    if count == st.ini_min_irrs:  # exactly the minimum number: all events get the same volume
        water[nonzero] = seqsum(water[nonzero]) / count
    elif count > st.ini_min_irrs:  # shave the largest event to maxvol - 1, spread the excess
        while water.max() > st.maxvol:
            i = int(np.argmax(water))
            excess = water[i] - st.maxvol + 1
            water[i] = water[i] - excess
            # MATLAB quirk: the shaved event gets a share too unless it is exactly maxvol - 1.
            share = (water != 0) & (water != st.maxvol - 1)
            with np.errstate(divide="ignore"):
                water[share] = water[share] + excess / np.float64(np.count_nonzero(share))
    else:  # too few events: the schedule is emptied
        water[:] = 0
        return water
    while np.any(water > 0) and water[water > 0].min() < st.minvol:
        water = kill_min_water(water)
    return water


def crossover(irr1: np.ndarray, irr2: np.ndarray, st: Settings, rng: MatlabRandom) -> np.ndarray:
    """GO_Crossover.m: keep each event of each parent with chance `crosspart`, rescale to budget.

    MATLAB quirk: events both parents have on the same day are added up. If the child has fewer
    than `min_irrs` events, `crosspart` moves towards 1 and the draw is repeated; if the parents
    have fewer than two event days together, this loops forever, as in MATLAB.
    """
    def draw(part: float) -> np.ndarray:
        keep1 = np.floor(rng.rand(len(irr1)) + part)  # MATLAB draws the mask for irr1 first
        keep2 = np.floor(rng.rand(len(irr2)) + part)
        return keep1 * irr1 + keep2 * irr2

    part = st.crosspart
    child = draw(part)
    while np.count_nonzero(child > 0) < st.min_irrs:
        part = part + (1 - part) * rng.rand(1)[0]
        child = draw(part)
    return child / seqsum(child) * st.watervol


def mutate(
    days: np.ndarray, water: np.ndarray, st: Settings, rng: MatlabRandom
) -> tuple[np.ndarray, np.ndarray]:
    """GO_Mutate.m (mode 1): move every event to a free day near a random shift, jitter its volume.

    A day is free if it keeps more than `mindt` days to all other events and to the season ends.
    MATLAB quirk (GO_Mutate.m:26): if an event finds no free day, the function returns at once,
    with the events moved so far, unsorted and not rescaled to the budget.
    """
    days, water = days.astype(float), water.astype(float)
    if st.mindt == 0:
        return _mutate_no_gap(days, water, st, rng)
    oldwater = water.copy()
    first = True
    while np.any(np.diff(days) <= st.mindt) or first:
        for d in range(len(days)):
            others = np.unique(np.delete(days, d))
            bounds = np.concatenate(([-st.mindt], others, [st.season + st.mindt]))
            gaps = np.flatnonzero(np.diff(bounds) >= (st.mindt + 1) * 2)
            if gaps.size == 0:
                return days, water
            free = np.concatenate(
                [np.arange(bounds[g] + st.mindt + 1, bounds[g + 1] - st.mindt) for g in gaps]
            )  # MATLAB: (lo + mindt+1):(hi - (mindt+1)), inclusive
            target = mround(days[d] + rng.normrnd(0, st.dt))
            days[d] = free[np.argmin(np.abs(free - target))]
            water[d] = max(0.0, mround(water[d] + rng.normrnd(0, st.dw)))
        order = np.argsort(days, kind="stable")
        days, water = days[order], water[order]
        first = False
    total = seqsum(water)
    return days, (oldwater if total == 0 else water / total * st.watervol)


def _mround_scalar(x: float) -> float:
    """mround for one number, without numpy's overhead (same result)."""
    t = math.trunc(x)
    return float(t + math.copysign(1.0, x)) if abs(x - t) >= 0.5 else float(t)


def _mutate_no_gap(days: np.ndarray, water: np.ndarray, st: Settings,
                   rng: MatlabRandom) -> tuple[np.ndarray, np.ndarray]:
    """`mutate` for mindt = 0, with the same random draws in the same order and the same result.

    With mindt = 0 a day is free if no other event lies on it and it lies in 1 .. season - 1
    (GO_Mutate.m's ranges exclude the last day). The nearest free day to the target is found by
    looking outward from it, the smaller day first, which is the first minimum that
    `argmin(abs(free - target))` returns over the sorted free days."""
    oldwater = water.copy()
    last = st.season - 1   # largest free day
    first = True
    while first or np.any(np.diff(days) <= 0):
        taken = np.zeros(st.season + 2, np.int64)
        for day in days:
            if 1 <= day <= last:
                taken[int(day)] += 1
        for d in range(len(days)):
            own = int(days[d]) if 1 <= days[d] <= last else -1
            if own >= 0:
                taken[own] -= 1
            if not (taken[1:last + 1] == 0).any():   # no free day: GO_Mutate.m:26 returns
                return days, water
            target = _mround_scalar(days[d] + rng.normrnd(0, st.dt))
            pick = _nearest_free(taken, int(target), last)
            days[d] = float(pick)
            taken[pick] += 1
            water[d] = max(0.0, _mround_scalar(water[d] + rng.normrnd(0, st.dw)))
        order = np.argsort(days, kind="stable")
        days, water = days[order], water[order]
        first = False
    total = seqsum(water)
    return days, (oldwater if total == 0 else water / total * st.watervol)


def _nearest_free(taken: np.ndarray, target: int, last: int) -> int:
    """The free day in 1 .. last nearest to target, the smaller one on a tie."""
    if target < 1:
        d = 1
        while taken[d]:
            d += 1
        return d
    if target > last:
        d = last
        while taken[d]:
            d -= 1
        return d
    for k in range(last):
        if target - k >= 1 and not taken[target - k]:
            return target - k
        if target + k <= last and not taken[target + k]:
            return target + k
    raise RuntimeError("no free day")   # excluded by the caller


# --- the algorithm ------------------------------------------------------------------------------


def run(model: YieldModel, st: Settings = Settings(), rng: MatlabRandom | None = None) -> Result:
    """GET_OPTIS_2019.m: maximise `quantile(model(schedule), st.quantile)` over one season."""
    return run_many(model, [st], [rng or MatlabRandom()])[0]


def run_many(model: YieldModel, settings: Sequence[Settings],
             rngs: Sequence[MatlabRandom]) -> list[Result]:
    """Several GET-OPTIS runs on one yield model (for example other budgets or seeds), side by
    side. Each run is exactly `run` with its settings and random stream.

    The runs advance one generation at a time, and a model with an `evaluate_many(calendars)`
    method (one row of daily depths in mm per schedule -> one row of yields per schedule) gets
    the new schedules of every run of a generation in one call; other models are called once per
    schedule. Within a generation no step reads the objective of another slot of the same
    generation (tournaments and mates come from the previous one), so evaluating the slots after
    the generation's random draws instead of in between changes no draw and no result.

    Runs with plain `MatlabRandom` streams go through the compiled operators
    (`ditrl.getoptis.compiled`), which give the same results; a replayed stream (a subclass)
    goes through this Python port."""
    if all(type(rng) is MatlabRandom for rng in rngs):
        return _run_many_compiled(model, settings, rngs)
    runs = [_algorithm(st, rng) for st, rng in zip(settings, rngs)]
    requests = [next(r) for r in runs]
    results: list[Result | None] = [None] * len(runs)
    while any(r is None for r in results):
        open_runs = [i for i, r in enumerate(results) if r is None]
        rows = [requests[i] for i in open_runs]
        if any(len(r) for r in rows):
            yields = _yields(model, np.vstack([r for r in rows if len(r)]))
        at = 0
        for i, r in zip(open_runs, rows):
            answer = yields[at:at + len(r)] if len(r) else np.zeros((0, 0))
            at += len(r)
            try:
                requests[i] = runs[i].send(answer)
            except StopIteration as stop:
                results[i] = stop.value
    return results


def _yields(model: YieldModel, rows: np.ndarray) -> np.ndarray:
    """One row of yields per row of daily depths (mm)."""
    if hasattr(model, "evaluate_many"):
        return np.asarray(model.evaluate_many(rows), dtype=float)
    return np.vstack([np.asarray(model(row), dtype=float) for row in rows])


def _run_many_compiled(model: YieldModel, settings: Sequence[Settings],
                       rngs: Sequence[MatlabRandom]) -> list[Result]:
    """run_many with the compiled operators: the same generations, draws and model calls."""
    from ditrl.getoptis.algorithm import compiled as gc
    pars = [gc.params(st) for st in settings]
    gens = [rng.gen for rng in rngs]
    count = len(settings)

    # :123-190, the random initial schedules, evaluated together; the best `popsize` stay
    initial = [gc.initial(g, p) for g, p in zip(gens, pars)]
    yields = _yields(model, np.vstack([c / st.multi for c, st in zip(initial, settings)]))
    res, irrs = [], []
    at = 0
    for c, st, p in zip(initial, settings, pars):
        values = np.zeros(len(c))
        gc.objectives(yields[at:at + len(c)], st.quantile, values, np.arange(len(c)))
        at += len(c)
        keep = np.argsort(-values, kind="stable")[:p.popsize]
        res.append(np.zeros(max(p.endgen, 1) * p.popsize))
        irrs.append(np.zeros((len(res[-1]), p.season)))
        res[-1][:p.popsize] = values[keep]
        irrs[-1][:p.popsize] = c[keep]
    evaluations = [p.initial_size for p in pars]
    generation = [1] * count
    pending = [np.empty(p.popsize, np.int64) for p in pars]
    results: list[Result | None] = [None] * count
    while any(r is None for r in results):
        asked = []
        for i in range(count):
            if results[i] is not None:
                continue
            n = gc.generation(gens[i], pars[i], res[i], irrs[i], generation[i], pending[i])
            if n < 0:
                end = generation[i] * pars[i].popsize
                results[i] = Result(res[i][:end].copy(), irrs[i][:end].copy(), generation[i],
                                    evaluations[i])
                continue
            asked.append((i, pending[i][:n].copy()))
            evaluations[i] += n
            generation[i] += 1
        asked = [(i, slots) for i, slots in asked if len(slots)]
        if not asked:
            continue
        yields = _yields(model, np.vstack([irrs[i][slots] / settings[i].multi
                                           for i, slots in asked]))
        at = 0
        for i, slots in asked:
            gc.objectives(yields[at:at + len(slots)], settings[i].quantile, res[i], slots)
            at += len(slots)
    return results


def _algorithm(st: Settings, rng: MatlabRandom):
    """GET_OPTIS_2019.m as a generator: yields the daily depths (mm) of the schedules to be
    evaluated, one row each, receives their yields (one row per schedule) and returns the
    Result."""
    P = st.popsize
    evaluations = 0
    pending: list[int] = []   # slots whose objective is computed at the end of the generation

    def evaluate(slot: int) -> None:
        pending.append(slot)

    def flush():
        nonlocal evaluations
        if not pending:
            return
        rows = np.vstack([irrs[s][: st.season] / st.multi for s in pending])
        yields = yield rows
        evaluations += len(pending)
        for slot, y in zip(pending, yields):   # CalculateObjectiveFun.m
            res[slot] = matlab_quantile(y, st.quantile)
        pending.clear()

    # :123-185, random initial schedules
    res: list[float] = []
    irrs: list[np.ndarray] = []
    day_limit = math.ceil(st.season / st.irr_factor)
    for _ in range(st.initial_size):
        drawn = rng.randi(st.ini_min_irrs, st.ini_max_irrs)
        count = math.ceil(min(st.season / st.irr_factor, drawn))
        days = np.sort(rng.randperm(day_limit, count))
        water = randfixedsum(count, st.watervol, st.minvol, st.maxvol, rng)
        # Evaluated even when fix_schedule emptied the schedule (no 0 shortcut here).
        irrs.append(schedule_to_calend(days, fix_schedule(days, water, st), st.season))
        res.append(0.0)
        evaluate(len(res) - 1)
    yield from flush()

    # :188-190, keep the best `popsize` (MATLAB's sort keeps ties in their original order)
    keep = np.argsort(-np.asarray(res), kind="stable")[:P]
    res = [res[i] for i in keep]
    irrs = [irrs[i] for i in keep]

    def improving() -> bool:
        """:194-200, did the best value rise within the last `stagnation` generations?"""
        window = np.asarray(res[max(0, len(res) - P * st.stagnation) :])
        return window.reshape(-1, P).max(axis=1).min() < max(res[-P:])

    generation = 1
    while improving() or generation <= st.stagnation:
        if generation == st.endgen:  # :203
            break
        for indi in range(P):
            slot = generation * P + indi  # 0-based; MATLAB's k + indi
            irrs.append(irrs[slot - P])  # each slot starts as a copy of its predecessor
            res.append(res[slot - P])

            lost = False  # selection: tournament against random members of the last generation
            for _ in range(st.tournsize):
                contender = generation * P - math.ceil(P * rng.rand())
                if res[contender] > res[slot]:
                    lost = True
                    res[slot], irrs[slot] = res[contender], irrs[contender]
            if not lost:  # opt.muttype = 2: only a slot that lost its tournament is changed
                continue

            if rng.rand() < st.crossprob:
                mate = generation * P - math.ceil(P * rng.rand())
                for _ in range(st.tournsize):
                    contender = generation * P - math.ceil(P * rng.rand())
                    if res[contender] > res[mate]:
                        mate = contender
                irrs[slot] = crossover(irrs[slot], irrs[mate], st, rng)

            days, water = mutate(*calend_to_schedule(irrs[slot]), st, rng)
            if len(water) < st.ini_min_irrs or len(water) > st.max_irrs:
                # :266-269, objective 0 without a model run; MATLAB quirk: the slot keeps the
                # unmutated calendar from the selection/crossover step.
                res[slot] = 0.0
                continue
            irrs[slot] = schedule_to_calend(days, fix_schedule(days, water, st), st.season)
            evaluate(slot)
        yield from flush()
        generation += 1

    return Result(np.asarray(res), np.vstack(irrs), generation, evaluations)


# --- yield model ------------------------------------------------------------------------------


class AquaCropYields:
    """AquaCrop-OSPy yields of one fixed schedule over several years, a `YieldModel`.

    The defaults reproduce `librun_aquacrop/run_aquacrop.py`, which the MATLAB code calls with
    `conf.startyear = 1982`, `conf.endyear = 2018` (Python's range, so 1982-2017): maize on sand at
    Champion, Nebraska (AquaCrop's `champion_climate.txt`, with rain), sown on 1 May, simulated to
    9 November, soil water at the wilting point at the start, schedule from 1 May (irrigation
    method 3). Pass other weather, years or soil to evaluate the experiment's own sites.
    """

    def __init__(
        self,
        weather: pd.DataFrame | None = None,
        years: Sequence[int] = range(1982, 2018),
        soil: str = "Sand",
        crop: str = "Maize",
        start: str = "05/01",
        end: str = "11/09",
        initial_water: str = "PWP",
    ) -> None:
        import ditrl.crop  # noqa: F401  (prepares the fork's import)
        from aquacrop.utils import get_filepath, prepare_weather

        if weather is None:
            weather = prepare_weather(get_filepath("champion_climate.txt"))
        self.weather = weather
        self.years, self.soil, self.crop = list(years), soil, crop
        self.start, self.end, self.initial_water = start, end, initial_water

    def __call__(self, depths_mm: np.ndarray) -> np.ndarray:
        from aquacrop import AquaCropModel, Crop, InitialWaterContent, IrrigationManagement, Soil

        yields = []
        for year in self.years:
            dates = pd.date_range(f"{year}/{self.start}", f"{year}/{self.end}")[: len(depths_mm)]
            # Built as in run_aquacrop.py (object columns), so AquaCrop reads the same table.
            schedule = pd.DataFrame([dates, depths_mm]).T
            schedule.columns = ["Date", "Depth"]
            model = AquaCropModel(
                sim_start_time=f"{year}/{self.start}",
                sim_end_time=f"{year}/{self.end}",
                weather_df=self.weather,
                soil=Soil(soil_type=self.soil),
                crop=Crop(self.crop, planting_date=self.start),
                initial_water_content=InitialWaterContent(
                    wc_type="Prop", method="Layer", depth_layer=[1], value=[self.initial_water]
                ),
                irrigation_management=IrrigationManagement(irrigation_method=3, Schedule=schedule),
            )
            model.run_model(till_termination=True)
            yields.append(model._outputs.final_stats["Dry yield (tonne/ha)"].to_numpy()[0])
        return np.asarray(yields, dtype=float)


class CompiledYields:
    """The yields of `AquaCropYields`, from the compiled crop model (ditrl.crop.season), for
    many schedules at once (`evaluate_many`).

    Same setup as AquaCropYields. The schedule is applied through irrigation method 5 with the
    same per-event cap (`MaxIrr`, 25 mm by default) instead of method 3: both compute
    min(MaxIrr, depth of the day). Every season starts from the model's initial state, before its
    first day, so that the schedule applies from the first day on. The yields are identical to
    AquaCropYields bit for bit on the same machine (`ditrl getoptis check`).

    Work that a schedule shares with one simulated before is not repeated: up to its first
    irrigated day every schedule follows the season without irrigation, whose state before each
    day is kept, and `evaluate_decisions` continues schedules made of decisions from the stored
    state after their longest known first decisions. The daily step is deterministic, so a
    season continued from a copy of its state ends exactly as one run from its start."""

    def __init__(self, years: Sequence[int] = range(1982, 2018), soil: str = "Sand",
                 crop: str = "Maize", start: str = "05/01", end: str = "11/09",
                 initial_water: str | dict = "PWP",
                 weather: str = "aquacrop:champion_climate.txt",
                 rain: bool = True, max_irr: float | None = None) -> None:
        """`max_irr` caps every single event (mm); None keeps AquaCrop's default of 25 mm, as
        the original setup does. `initial_water` is a water content of the whole profile ("PWP",
        "FC") or the keywords of AquaCrop's InitialWaterContent."""
        from ditrl.sites import Site
        from ditrl.crop.fork import new_model  # first: prepares the AquaCrop fork for import
        from aquacrop import IrrigationManagement  # noqa: I001
        from ditrl.crop.season import StartStates

        self.years = list(years)
        site = Site(name="getoptis", weather=weather, rain=rain, soil=soil, crop=crop,
                    planting_date=start, season_end=end,
                    initial_water_content=(initial_water if isinstance(initial_water, dict)
                                           else {"wc_type": "Prop", "method": "Layer",
                                                 "depth_layer": [1], "value": [initial_water]}),
                    train_years=self.years, val_years=[], test_years=[], budgets=[])

        cap = {} if max_irr is None else {"MaxIrr": float(max_irr)}

        def initialized(year: int):
            model = new_model(site, year, IrrigationManagement(irrigation_method=5, **cap))
            model._initialize()
            return model

        self.starts = StartStates(site, models=initialized)
        self._batch = None
        self.rainfed = self._rainfed()

    def _seasons(self, rows: int):
        """A batch of at least `rows` seasons, row r in year r % years (kept between calls), and
        its state records as raw bytes."""
        n_years = len(self.years)
        if self._batch is None or len(self._batch.state) < rows:
            size = max(rows, 2 * len(self._batch.state) if self._batch else 0)
            size = -(-size // n_years) * n_years
            self._batch = self.starts.batch([self.years[r % n_years] for r in range(size)])
        return self._batch, _raw(self._batch.state)

    def _rainfed(self) -> SeasonStates:
        """The state of every year's season before each day, without irrigation: entry
        [year, day] (the last one repeats the finished season)."""
        n_years = len(self.years)
        batch, raw = self._seasons(n_years)
        days = []
        while True:
            days.append(SeasonStates.of(batch, raw, np.arange(n_years)))
            if batch.finished[:n_years].all():
                break
            batch.advance(np.zeros(len(batch.state)), 1)
        return SeasonStates.stack(days, axis=1)

    def _start(self, n: int, first_day: np.ndarray):
        """The batch with n schedules x years seasons, each at the state before day first_day
        (per schedule) of the season without irrigation; the rows after them are finished."""
        n_years = len(self.years)
        batch, raw = self._seasons(n * n_years)
        day = np.minimum(np.repeat(first_day, n_years), self.rainfed.t_now.shape[1] - 1)
        self.rainfed.take((np.tile(np.arange(n_years), n), day)).put(batch, raw,
                                                                     np.arange(n * n_years))
        batch.finished[n * n_years:] = True
        return batch, raw

    def evaluate_many(self, depths_mm: np.ndarray) -> np.ndarray:
        """Yields [n schedules, years] for daily depths [n, days] from the start date."""
        depths_mm = np.ascontiguousarray(np.atleast_2d(depths_mm), dtype=float)
        n, n_years = len(depths_mm), len(self.years)
        wet = depths_mm != 0
        first = np.where(wet.any(axis=1), wet.argmax(axis=1), depths_mm.shape[1])
        batch, _ = self._start(n, first)
        # Rows after the n x years seasons are finished, so they never read their schedule row.
        batch.run_schedules(np.repeat(depths_mm, n_years, axis=0))
        return batch.final[:n * n_years, 0].reshape(n, n_years).copy()

    def evaluate_decisions(self, decisions: np.ndarray, first_day: int, interval: int,
                           cache: StateCache) -> np.ndarray:
        """Yields [n schedules, years] of schedules that irrigate decisions[i, j] mm on day
        first_day + j * interval and nothing on any other day. A season starts from the stored
        state after its longest first decisions found in `cache`, runs one decision at a time
        and stores the state after each decision it adds."""
        decisions = np.ascontiguousarray(np.atleast_2d(decisions), dtype=float)
        n, n_decisions = decisions.shape
        n_years = len(self.years)
        m = n * n_years
        batch, raw = self._start(n, np.full(n, first_day))
        cache.prepare((tuple(self.years), first_day, interval), raw.shape[1],
                      batch.final.shape[1], m * n_decisions)
        start = np.empty(m, np.int64)   # decisions already behind the stored state
        node = np.empty(m, np.int64)    # the cache's node of the decisions so far
        _find(cache.children, n_years, decisions, start, node)
        batch.finished[:m] |= start > 0   # until their own decision comes up
        depth = np.zeros(len(batch.state))
        for j in range(n_decisions + 1):
            _load(j, start, node, n_years, cache.state, cache.t_now, cache.finished,
                  cache.final, raw, batch.t_now, batch.finished, batch.final)
            if j == n_decisions:
                break
            depth[:m] = np.repeat(decisions[:, j], n_years)
            batch.advance(depth, interval)
            _store(j, start, node, n_years, decisions, cache.children, cache.count, cache.state,
                   cache.t_now, cache.finished, cache.final, raw, batch.t_now, batch.finished,
                   batch.final)
        batch.advance(np.zeros(len(batch.state)), _REST_OF_SEASON)
        return batch.final[:m, 0].reshape(n, n_years).copy()

    def __call__(self, depths_mm: np.ndarray) -> np.ndarray:
        return self.evaluate_many(depths_mm[None])[0]


_REST_OF_SEASON = 10**6   # days for SeasonBatch.advance: every season finishes before


def _raw(records: np.ndarray) -> np.ndarray:
    """A structured array as one row of bytes per record (plain copies, no field-wise casts)."""
    return records.view(np.uint8).reshape(len(records), -1)


@dataclass
class SeasonStates:
    """Everything that continues a season of a SeasonBatch: the state record (as bytes), the day,
    the finished flag and the final values."""

    state: np.ndarray
    t_now: np.ndarray
    finished: np.ndarray
    final: np.ndarray

    @classmethod
    def of(cls, batch, raw: np.ndarray, rows: np.ndarray) -> SeasonStates:
        return cls(raw[rows], batch.t_now[rows], batch.finished[rows], batch.final[rows])

    @classmethod
    def stack(cls, parts: list[SeasonStates], axis: int) -> SeasonStates:
        return cls(*(np.stack([getattr(p, f) for p in parts], axis=axis)
                     for f in ("state", "t_now", "finished", "final")))

    def take(self, index) -> SeasonStates:
        return SeasonStates(self.state[index], self.t_now[index], self.finished[index],
                            self.final[index])

    def put(self, batch, raw: np.ndarray, rows: np.ndarray) -> None:
        raw[rows] = self.state
        batch.t_now[rows] = self.t_now
        batch.finished[rows] = self.finished
        batch.final[rows] = self.final


class StateCache:
    """Season states by the decisions that led to them (CompiledYields.evaluate_decisions), as a
    tree: node `years + k` holds state k and is reached from its parent node by one decision; the
    nodes 0 .. years - 1 are the seasons' starts. It holds at most `size` states and starts empty
    again when a call might need more room than is left."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.setup = None
        self.children = None
        self.count = np.zeros(1, np.int64)   # states held

    def prepare(self, setup: tuple, state_bytes: int, final_columns: int, needed: int) -> None:
        """Empty the cache if it is full or belongs to other years or decision days."""
        from numba import typed, types
        if needed > self.size:
            raise ValueError(f"one call may add {needed} states, the cache holds {self.size}")
        if setup != self.setup or self.count[0] + needed > self.size:
            if setup != self.setup:
                self.setup = setup
                self.state = np.empty((self.size, state_bytes), np.uint8)
                self.t_now = np.empty(self.size, np.int64)
                self.finished = np.empty(self.size, np.bool_)
                self.final = np.empty((self.size, final_columns))
            self.children = typed.Dict.empty(types.UniTuple(types.float64, 2), types.int64)
            self.count[0] = 0


@njit(cache=True)
def _find(children, n_years, decisions, start, node):
    """For season r = i * years + y: the deepest node along decisions[i] from the start of year y,
    and its depth (the number of decisions behind its state)."""
    for i in range(decisions.shape[0]):
        for y in range(n_years):
            r = i * n_years + y
            at = y
            depth = 0
            for j in range(decisions.shape[1]):
                key = (float(at), decisions[i, j])
                if key not in children:
                    break
                at = children[key]
                depth = j + 1
            start[r] = depth
            node[r] = at


@njit(cache=True)
def _load(j, start, node, n_years, c_state, c_t_now, c_finished, c_final, raw, t_now, finished,
          final):
    """The stored states of the seasons that continue from decision j > 0 into their rows."""
    if j == 0:
        return
    for r in range(start.shape[0]):
        if start[r] == j:
            k = node[r] - n_years
            raw[r] = c_state[k]
            t_now[r] = c_t_now[k]
            finished[r] = c_finished[k]
            final[r] = c_final[k]


@njit(cache=True)
def _store(j, start, node, n_years, decisions, children, count, c_state, c_t_now, c_finished,
           c_final, raw, t_now, finished, final):
    """After decision j: the node of every running season moves on by its decision, and a new
    node stores the season's state."""
    for r in range(start.shape[0]):
        if start[r] > j:
            continue
        key = (float(node[r]), decisions[r // n_years, j])
        if key in children:
            child = children[key]
        else:
            k = count[0]
            count[0] = k + 1
            child = n_years + k
            children[key] = child
            c_state[k] = raw[r]
            c_t_now[k] = t_now[r]
            c_finished[k] = finished[r]
            c_final[k] = final[r]
        node[r] = child


def _run_chunk(model_kwargs: dict, settings: list[Settings], seeds: list[int]) -> list[Result]:
    """One worker of run_parallel: its own compiled model, its runs side by side, one thread."""
    from numba import set_num_threads
    set_num_threads(1)
    model = CompiledYields(**model_kwargs)
    return run_many(model, settings, [MatlabRandom(s) for s in seeds])


def run_parallel(model_kwargs: dict, settings: Sequence[Settings], seeds: Sequence[int],
                 workers: int) -> list[Result]:
    """run_many spread over `workers` processes, each with its own CompiledYields(**model_kwargs).
    With many runs the time goes to the operators of the genetic algorithm (Python), which this
    spreads over the cores. Each run is still exactly `run` with its settings and seed."""
    from concurrent.futures import ProcessPoolExecutor
    chunks = [c for c in np.array_split(np.arange(len(settings)), workers) if len(c)]
    with ProcessPoolExecutor(len(chunks)) as pool:
        futures = [pool.submit(_run_chunk, model_kwargs, [settings[i] for i in c],
                               [int(seeds[i]) for i in c]) for c in chunks]
        parts = [f.result() for f in futures]
    return [r for part in parts for r in part]


if __name__ == "__main__":  # quick self-check; the bit-for-bit comparison with Octave lives outside
    assert mround(np.array([2.5, -2.5, 0.49999999999999994])).tolist() == [3.0, -3.0, 0.0]
    assert matlab_quantile(np.arange(1.0, 11.0), 0.1) == 1.5  # values sit at (i - 0.5)/n
    x = randfixedsum(40, 800e3, 1e3, 50e3, MatlabRandom(1))
    assert abs(x.sum() - 800e3) < 1e-6 and x.min() >= 1e3 and x.max() <= 50e3
    toy = run(lambda dv: np.array([np.minimum(dv, 10.0).sum()]), Settings(200, 2), MatlabRandom(1))
    print(f"toy run: {toy.generation - 1} generations, {toy.evaluations} evaluations")
