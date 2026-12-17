"""The genetic algorithm of `ditrl.getoptis`, compiled with numba.

Every operator here does what its namesake in the Python port (`ditrl.getoptis.algorithm`) does,
with the same random draws in the same order and the same floating-point operations, so a run gives
every objective value and every calendar of the port bit for bit. numba draws from the run's own
`numpy.random.Generator`, and its `random`, `standard_normal`, `integers` and `permutation` give
numpy's numbers. The port stays the reference: it is the line-by-line translation of the MATLAB
code and the only one that accepts a replayed random stream (`MatlabRandom` subclasses).

A run advances one generation per call of `generation`, which returns the slots whose schedules
need the yield model; the caller (`ditrl.getoptis.runs`) evaluates the slots of all runs at once
and writes their objective values with `objectives`.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from ditrl.crop.pyfloat import c_pow
from ditrl.getoptis.algorithm import REALMAX, TINY


class Params(NamedTuple):
    """The numbers of an `algorithm.Settings` that the operators read."""

    popsize: int
    season: int
    mindt: int
    endgen: int
    stagnation: int
    tournsize: int
    min_irrs: int
    ini_min_irrs: int
    ini_max_irrs: int
    max_irrs: int
    initial_size: int
    day_limit: int
    season_per_factor: float
    crossprob: float
    crosspart: float
    watervol: float
    minvol: float
    maxvol: float
    dt: float
    dw: float


def params(st) -> Params:
    """The Params of a Settings."""
    return Params(st.popsize, st.season, st.mindt, st.endgen, st.stagnation, st.tournsize,
                  st.min_irrs, st.ini_min_irrs, st.ini_max_irrs, st.max_irrs, st.initial_size,
                  math.ceil(st.season / st.irr_factor), st.season / st.irr_factor,
                  float(st.crossprob), float(st.crosspart), float(st.watervol),
                  float(st.minvol), float(st.maxvol), float(st.dt), float(st.dw))


# --- arithmetic ----------------------------------------------------------------------------------


@njit(cache=True)
def seqsum(x):
    """algorithm.seqsum: x[0] + x[1] + ... from the left (numpy's cumsum)."""
    if x.shape[0] == 0:
        return 0.0
    total = x[0]
    for i in range(1, x.shape[0]):
        total += x[i]
    return total


@njit(cache=True)
def mround(x):
    """algorithm._mround_scalar; also algorithm.mround wherever a -0.0 cannot reach the result."""
    t = float(math.trunc(x))
    if abs(x - t) >= 0.5:
        return t + math.copysign(1.0, x)
    return t


@njit(cache=True)
def normrnd(g, sigma):
    """MatlabRandom.normrnd(0, sigma)."""
    return g.standard_normal() * sigma + 0.0


@njit(cache=True)
def quantile(x, p):
    """algorithm.matlab_quantile."""
    x = np.sort(x)
    n = x.shape[0]
    r = (100 * p / 100) * n
    k = math.floor(r + 0.5)
    kp1 = k + 1
    r = r - k
    k = max(k, 1)
    kp1 = min(kp1, n)
    if r == -0.5 or x[k - 1] == x[kp1 - 1]:
        return x[k - 1]
    return (0.5 + r) * x[kp1 - 1] + (0.5 - r) * x[k - 1]


@njit(cache=True)
def objectives(yields, p, res, slots):
    """CalculateObjectiveFun.m for the rows of `yields`, written to res[slots]."""
    for i in range(slots.shape[0]):
        res[slots[i]] = quantile(yields[i], p)


# --- operators -----------------------------------------------------------------------------------


@njit(cache=True)
def randfixedsum(n, s, a, b, g):
    """algorithm.randfixedsum."""
    if n < 1 or s < n * a or s > n * b or a >= b:
        raise ValueError("randfixedsum needs n >= 1, n*a <= s <= n*b and a < b")
    s = (s - n * a) / (b - a)
    k = max(min(math.floor(s), n - 1), 0)
    s = max(min(s, k + 1), k)
    s1 = np.empty(n)
    s2 = np.empty(n)
    for i in range(n):
        s1[i] = s - (k - i)
        s2[i] = (k + n - i) - s
    w = np.zeros((n, n + 1))
    w[0, 1] = REALMAX
    t = np.zeros((max(n - 1, 0), n))
    for i in range(2, n + 1):
        for c in range(i):
            tmp1 = w[i - 2, c + 1] * s1[c] / i
            tmp2 = w[i - 2, c] * s2[n - i + c] / i
            w[i - 1, c + 1] = tmp1 + tmp2
            tmp3 = w[i - 1, c + 1] + TINY
            up = 1.0 if s2[n - i + c] > s1[c] else 0.0
            t[i - 2, c] = (tmp2 / tmp3) * up + (1 - tmp1 / tmp3) * (1.0 - up)
    x = np.zeros(n)
    rt = g.random(n - 1)
    rs = g.random(n - 1)
    j = k + 1
    sm = 0.0
    pr = 1.0
    for i in range(n - 1, 0, -1):
        e = 1.0 if rt[n - i - 1] <= t[i - 1, j - 1] else 0.0
        sx = c_pow(rs[n - i - 1], 1 / i)
        sm = sm + (1 - sx) * pr * s / (i + 1)
        pr = sx * pr
        x[n - i - 1] = sm + pr * e
        s = s - e
        j = j - int(e)
    x[n - 1] = sm + pr * s
    order = np.argsort(g.random(n), kind="mergesort")
    out = np.empty(n)
    for i in range(n):
        out[i] = (b - a) * x[order[i]] + a
    return out


@njit(cache=True)
def schedule_to_calend(days, water, season, out):
    """algorithm.schedule_to_calend, into `out`."""
    out[:] = 0.0
    for i in range(days.shape[0]):
        if days[i] <= season:
            out[int(days[i]) - 1] += water[i]


@njit(cache=True)
def kill_min_water(water):
    """algorithm.kill_min_water, in place."""
    positive = 0
    minw = np.inf
    for v in water:
        if v > 0:
            positive += 1
            minw = min(minw, v)
    if positive > 1:
        hits = 0
        for i in range(water.shape[0]):
            if water[i] == minw:
                hits += 1
                water[i] = 0.0
        res_water = minw * hits
        rest = 0
        for v in water:
            if v != 0:
                rest += 1
        if rest == 0:  # every event was the smallest: numpy divides by zero and adds nothing
            return
        share = res_water / rest
        for i in range(water.shape[0]):
            if water[i] != 0:
                water[i] = water[i] + share


@njit(cache=True)
def _min_positive(water):
    """Smallest positive value, inf if there is none."""
    m = np.inf
    for v in water:
        if v > 0 and v < m:
            m = v
    return m


@njit(cache=True)
def fix_schedule(days, water, par):
    """algorithm.fix_schedule, on a copy of `water`."""
    water = water.copy()
    n = days.shape[0]
    if n > 1:
        lastday = days[0]
        last = 0
        for i in range(1, n):
            if days[i] - lastday <= par.mindt:
                water[last] = water[last] + water[i]
                water[i] = 0.0
            else:
                lastday = days[i]
                last = i
    count = 0
    for v in water:
        if v != 0:
            count += 1
    if count == par.ini_min_irrs:
        total = 0.0
        started = False
        for v in water:
            if v != 0:
                total = total + v if started else v
                started = True
        for i in range(n):
            if water[i] != 0:
                water[i] = total / count
    elif count > par.ini_min_irrs:
        while water.max() > par.maxvol:
            i = np.argmax(water)
            excess = water[i] - par.maxvol + 1
            water[i] = water[i] - excess
            share = 0
            for v in water:
                if v != 0 and v != par.maxvol - 1:
                    share += 1
            add = excess / share if share else np.inf
            for v_i in range(n):
                if water[v_i] != 0 and water[v_i] != par.maxvol - 1:
                    water[v_i] = water[v_i] + add
    else:
        water[:] = 0.0
        return water
    while _min_positive(water) < par.minvol:
        kill_min_water(water)
    return water


@njit(cache=True)
def crossover(irr1, irr2, par, g):
    """algorithm.crossover."""
    n = irr1.shape[0]
    part = par.crosspart
    child = np.empty(n)
    while True:
        r1 = g.random(n)
        r2 = g.random(n)
        positive = 0
        for i in range(n):
            child[i] = math.floor(r1[i] + part) * irr1[i] + math.floor(r2[i] + part) * irr2[i]
            if child[i] > 0:
                positive += 1
        if positive >= par.min_irrs:
            break
        part = part + (1 - part) * g.random()
    total = seqsum(child)
    for i in range(n):
        child[i] = child[i] / total * par.watervol
    return child


@njit(cache=True)
def _nearest_free(taken, target, last):
    """algorithm._nearest_free."""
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
    return -1


@njit(cache=True)
def _sort_events(days, water):
    order = np.argsort(days, kind="mergesort")
    return days[order], water[order]


@njit(cache=True)
def _any_gap_at_most(days, mindt):
    for i in range(1, days.shape[0]):
        if days[i] - days[i - 1] <= mindt:
            return True
    return False


@njit(cache=True)
def _rescaled(days, water, oldwater, par):
    total = seqsum(water)
    if total == 0:
        return days, oldwater
    out = np.empty_like(water)
    for i in range(water.shape[0]):
        out[i] = water[i] / total * par.watervol
    return days, out


@njit(cache=True)
def mutate_no_gap(days, water, par, g):
    """algorithm._mutate_no_gap (mindt = 0)."""
    days = days.copy()
    water = water.copy()
    oldwater = water.copy()
    last = par.season - 1
    first = True
    while first or _any_gap_at_most(days, 0):
        taken = np.zeros(par.season + 2, np.int64)
        for day in days:
            if 1 <= day <= last:
                taken[int(day)] += 1
        for d in range(days.shape[0]):
            own = int(days[d]) if 1 <= days[d] <= last else -1
            if own >= 0:
                taken[own] -= 1
            free = False
            for day in range(1, last + 1):
                if taken[day] == 0:
                    free = True
                    break
            if not free:
                return days, water
            target = mround(days[d] + normrnd(g, par.dt))
            pick = _nearest_free(taken, int(target), last)
            days[d] = float(pick)
            taken[pick] += 1
            v = mround(water[d] + normrnd(g, par.dw))
            water[d] = v if v > 0.0 else 0.0
        days, water = _sort_events(days, water)
        first = False
    return _rescaled(days, water, oldwater, par)


@njit(cache=True)
def mutate_gap(days, water, par, g):
    """algorithm.mutate for mindt > 0."""
    days = days.copy()
    water = water.copy()
    oldwater = water.copy()
    mindt = par.mindt
    n = days.shape[0]
    first = True
    while _any_gap_at_most(days, mindt) or first:
        for d in range(n):
            others = np.unique(np.concatenate((days[:d], days[d + 1:])))
            bounds = np.empty(others.shape[0] + 2)
            bounds[0] = -mindt
            bounds[1:-1] = others
            bounds[-1] = par.season + mindt
            best = np.inf
            pick = np.nan
            found = False
            for gi in range(bounds.shape[0] - 1):
                if bounds[gi + 1] - bounds[gi] >= (mindt + 1) * 2:
                    found = True
            if not found:
                return days, water
            target = mround(days[d] + normrnd(g, par.dt))
            for gi in range(bounds.shape[0] - 1):
                if bounds[gi + 1] - bounds[gi] >= (mindt + 1) * 2:
                    v = bounds[gi] + mindt + 1
                    hi = bounds[gi + 1] - mindt
                    while v < hi:
                        dist = abs(v - target)
                        if dist < best:
                            best = dist
                            pick = v
                        v += 1.0
            days[d] = pick
            v = mround(water[d] + normrnd(g, par.dw))
            water[d] = v if v > 0.0 else 0.0
        days, water = _sort_events(days, water)
        first = False
    return _rescaled(days, water, oldwater, par)


@njit(cache=True)
def _events(calendar):
    """algorithm.calend_to_schedule."""
    n = 0
    for v in calendar:
        if v > 0:
            n += 1
    days = np.empty(n)
    water = np.empty(n)
    j = 0
    for i in range(calendar.shape[0]):
        if calendar[i] > 0:
            days[j] = i + 1.0
            water[j] = calendar[i]
            j += 1
    return days, water


# --- the algorithm -------------------------------------------------------------------------------


@njit(cache=True)
def initial(g, par):
    """GET_OPTIS_2019.m:123-185, the `initial_size` random calendars (scaled units)."""
    out = np.zeros((par.initial_size, par.season))
    for row in range(par.initial_size):
        drawn = g.integers(par.ini_min_irrs, par.ini_max_irrs + 1)
        count = math.ceil(min(par.season_per_factor, drawn))
        days = np.sort(g.permutation(par.day_limit)[:count] + 1.0)
        water = randfixedsum(count, par.watervol, par.minvol, par.maxvol, g)
        schedule_to_calend(days, fix_schedule(days, water, par), par.season, out[row])
    return out


@njit(cache=True)
def _improving(res, generation, par):
    """algorithm.get_optis.improving."""
    P = par.popsize
    end = generation * P
    start = max(0, end - P * par.stagnation)
    lowest = np.inf
    for row in range(start, end, P):
        top = res[row]
        for i in range(row + 1, row + P):
            if res[i] > top:
                top = res[i]
        lowest = min(lowest, top)
    last = res[end - P]
    for i in range(end - P + 1, end):
        if res[i] > last:
            last = res[i]
    return lowest < last


@njit(cache=True)
def generation(g, par, res, irrs, gen, pending):
    """One generation of GET_OPTIS_2019.m:194-293 for `gen`: fills res/irrs of its slots and writes
    the slots that need the yield model to `pending`. Returns their number, or -1 if the run ended
    before this generation."""
    P = par.popsize
    if not (_improving(res, gen, par) or gen <= par.stagnation):
        return -1
    if gen == par.endgen:
        return -1
    n_pending = 0
    for indi in range(P):
        slot = gen * P + indi
        irrs[slot] = irrs[slot - P]
        res[slot] = res[slot - P]
        src = slot - P
        lost = False
        for _ in range(par.tournsize):
            contender = gen * P - math.ceil(P * g.random())
            if res[contender] > res[slot]:
                lost = True
                res[slot] = res[contender]
                src = contender
        if src != slot - P:
            irrs[slot] = irrs[src]
        if not lost:
            continue
        if g.random() < par.crossprob:
            mate = gen * P - math.ceil(P * g.random())
            for _ in range(par.tournsize):
                contender = gen * P - math.ceil(P * g.random())
                if res[contender] > res[mate]:
                    mate = contender
            irrs[slot] = crossover(irrs[slot], irrs[mate], par, g)
        days, water = _events(irrs[slot])
        if par.mindt == 0:
            days, water = mutate_no_gap(days, water, par, g)
        else:
            days, water = mutate_gap(days, water, par, g)
        if water.shape[0] < par.ini_min_irrs or water.shape[0] > par.max_irrs:
            res[slot] = 0.0
            continue
        schedule_to_calend(days, fix_schedule(days, water, par), par.season, irrs[slot])
        pending[n_pending] = slot
        n_pending += 1
    return n_pending
