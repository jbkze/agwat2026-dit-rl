"""Many DRL environments at once, on the compiled crop model.

`BatchEnv` steps every season of a batch with one call. Each season has its own budget, budget
handling, reward, penalty, training years and observation scaling, so different ablation cells and
seeds share one batch, as long as they observe the same features, choose from the same actions and
decide at the same interval. Observations, rewards and action masks follow
`ditrl.training.env.IrrigationEnv` exactly; `ditrl batch check` compares the two step by step.

A season that ends is started again at once from a random year of its own training years, and the
step reports its final yield and water use, as a vectorized environment of stable-baselines3 does.
With `auto_reset=False` a finished season stays finished, for evaluation on fixed years.

The crop state of a season after k decisions depends only on its year and on the k depths applied so
far, and seasons repeat such beginnings often (over a full training about three quarters of all
decision intervals). `BatchEnv` therefore keeps a tree of beginnings: every year is a root and every
applied depth leads to a child. A beginning seen for the first time only gets a number; when it
comes again, the state the simulation left is stored, and from then on a decision interval that
follows this path copies the stored state instead of simulating its days. The stored bytes are the
ones the simulation wrote, so the results are the same. Most beginnings of the early, random part of
a training never come again, so storing only repeated ones keeps the stored states for the paths
that are actually reused. When the stored states fill their space they are dropped (the numbers
stay), and when the numbers fill theirs the tree starts again.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange, types
from numba.typed import Dict

from ditrl.crop.season import StartStates, advance_season
from ditrl.training import observations
from ditrl.training.observations import (FLUX, FORECAST_DAYS, GROWTH_STAGES, PRECIPITATION,
                                         REFERENCE_ET)
from ditrl.training.spec import BUDGET_TOLERANCE_MM, CONSTRAINTS, REWARDS

# the codes of the budget handlings and rewards: their positions in ditrl.training.spec
MASK, REJECT, PENALTY = (CONSTRAINTS.index(c) for c in ("mask", "reject", "penalty"))
DENSE, PROFIT = REWARDS.index("dense"), REWARDS.index("profit")

# the code of a feature in observe_season is its position here
FEATURES = ["remaining_budget", "root_zone_water", "deep_percolation", "expansion_stress",
            "growth_stage", "day_of_month", "month", "relative_depletion", "days_after_planting",
            "irrigation_so_far", "canopy_cover", "biomass", "weather_last_7_days",
            "weather_season_sum", "weather_yesterday", "growth_stage_one_hot",
            "weather_next_7_days"]
if FEATURES != list(observations.FEATURES):
    raise ImportError("observe_season does not cover observations.FEATURES in their order")
WIDTHS = np.array([observations.width([f]) for f in FEATURES], np.int64)

WR, DEEP_PERC, ES, ES_POT, TR, TR_POT = (FLUX[k] for k in ("Wr", "DeepPerc", "Es", "EsPot", "Tr",
                                                             "TrPot"))
DRY_YIELD, IRRIGATION = 0, 3   # columns of SeasonBatch.final


@njit(cache=True)
def _weather_block(weather, lo, hi, out, k, mean):
    """Sum (or mean) of precipitation and reference ET over the days [lo, hi), in day order, as
    numpy sums a block of rows. An empty block gives 0 and 0."""
    p = 0.0
    e = 0.0
    for d in range(lo, hi):
        p += weather[d, PRECIPITATION]
        e += weather[d, REFERENCE_ET]
    n = hi - lo
    if mean:
        if n > 0:
            p = p / n
            e = e / n
        else:
            p = 0.0
            e = 0.0
    out[k] = p
    out[k + 1] = e


@njit(parallel=True, cache=True)
def _observe(codes, state, flux, weather, day_of_month, month, t_now, remaining, scale_mean,
             scale_std, scaled, obs):
    """Observation of every season (float32, as IrrigationEnv), optionally scaled."""
    for b in prange(state.shape[0]):
        observe_season(b, codes, state, flux, weather, day_of_month, month, t_now, remaining[b],
                       scale_mean, scale_std, scaled, obs)


@njit(cache=True)
def observe_season(b, codes, state, flux, weather, day_of_month, month, t_now, remaining,
                   scale_mean, scale_std, scaled, obs):
    """Observation of season b into obs[b]; `remaining` is its remaining budget."""
    n_days = weather.shape[1]
    s = state[b]
    t = t_now[b]
    values = np.empty(obs.shape[1])
    k = 0
    for code in codes:
        if code == 0:   # remaining_budget
            values[k] = remaining
        elif code == 1:   # root_zone_water
            values[k] = flux[b, WR]
        elif code == 2:   # deep_percolation
            values[k] = flux[b, DEEP_PERC]
        elif code == 3:   # expansion_stress
            values[k] = s.exp
        elif code == 4:   # growth_stage
            values[k] = s.growth_stage
        elif code == 5:   # day_of_month
            values[k] = day_of_month[b, t]
        elif code == 6:   # month
            values[k] = month[b, t]
        elif code == 7:   # relative_depletion
            values[k] = s.depletion / s.taw if s.taw > 0 else 0.0
        elif code == 8:   # days_after_planting
            values[k] = s.dap
        elif code == 9:   # irrigation_so_far
            values[k] = s.irr_cum
        elif code == 10:   # canopy_cover
            values[k] = s.canopy_cover
        elif code == 11:   # biomass
            values[k] = s.biomass
        elif code == 12:   # weather_last_7_days
            _weather_block(weather[b], max(0, t - FORECAST_DAYS), max(0, t), values, k, True)
        elif code == 13:   # weather_season_sum
            _weather_block(weather[b], max(0, t - s.dap), max(0, t), values, k, False)
        elif code == 14:   # weather_yesterday
            _weather_block(weather[b], max(0, t - 1), max(0, t), values, k, True)
        elif code == 15:   # growth_stage_one_hot
            stage = min(max(s.growth_stage - 1, 0), GROWTH_STAGES - 1)
            for i in range(GROWTH_STAGES):
                values[k + i] = 1.0 if i == stage else 0.0
        else:   # weather_next_7_days
            _weather_block(weather[b], t, min(t + FORECAST_DAYS, n_days), values, k, True)
        k += WIDTHS[code]
    for i in range(obs.shape[1]):
        v = np.float32(values[i])
        if scaled[b]:
            v = np.float32((np.float64(v) - scale_mean[b, i]) / scale_std[b, i])
        obs[b, i] = v


class BatchEnv:
    """A batch of DRL environments of one site that share features, actions and interval.

    Per season: `budgets` (mm, inf for none; or a list, from which every new season draws its
    budget, so that one policy learns all of them), `constraints` and `rewards` (names as in
    ditrl.training.spec), `penalties`, `dense_weights` (the stepwise relative ET of the dense
    reward is multiplied by it; 1 is IrrigationEnv's dense reward), `years` (each season draws its
    seasons from its own list) and optionally `scale` ((mean, std) per season, or None for
    unscaled seasons)."""

    def __init__(self, starts: StartStates, features: list[str], interval: int, budgets,
                 constraints, rewards, years, *, depths=None, max_depth=None, penalties=None,
                 dense_weights=None, scale=None, prices: dict | None = None, seed: int = 0,
                 auto_reset: bool = True, cache_size: int = 600_000):
        if (depths is None) == (max_depth is None):
            raise ValueError("set depths (discrete) or max_depth (continuous)")
        n = len(budgets)
        self.starts = starts
        self.n = n
        self.interval = int(interval)
        self.auto_reset = auto_reset
        self.codes = np.array([FEATURES.index(f) for f in features], np.int64)
        self.width = int(sum(WIDTHS[c] for c in self.codes))
        self.depths = None if depths is None else np.asarray(depths, np.float64)
        self.max_depth = None if max_depth is None else float(max_depth)
        pools = [list(np.atleast_1d(np.asarray(b, np.float64))) for b in budgets]
        self.budget_pool = np.zeros((n, max(len(p) for p in pools)))
        self.budget_pool_size = np.array([len(p) for p in pools], np.int64)
        for b, p in enumerate(pools):
            self.budget_pool[b, :len(p)] = p
        self.budget = self.budget_pool[:, 0].copy()
        self.constraint = np.array([CONSTRAINTS.index(c) for c in constraints], np.int64)
        self.reward_kind = np.array([REWARDS.index(r) for r in rewards], np.int64)
        self.penalty = np.zeros(n) if penalties is None else np.asarray(penalties, np.float64)
        self.dense_weight = (np.ones(n) if dense_weights is None
                             else np.asarray(dense_weights, np.float64))
        if self.depths is None and (self.constraint == MASK).any():
            raise ValueError("an action mask needs a discrete action set (depths)")
        prices = prices or {}
        self.prices = (prices.get("crop_usd_per_t", 0.0), prices.get("irrigation_usd_per_mm", 0.0),
                       prices.get("fixed_usd_per_ha", 0.0))
        self.rng = np.random.default_rng(seed)

        # the start of every year any season may draw, and each season's rows in that table
        all_years = sorted({int(y) for ys in years for y in ys})
        self.table = starts.table(all_years)
        row_of = {y: i for i, y in enumerate(all_years)}
        longest = max(len(ys) for ys in years)
        self.pool = np.zeros((n, longest), np.int64)
        self.pool_size = np.array([len(ys) for ys in years], np.int64)
        for b, ys in enumerate(years):
            self.pool[b, :len(ys)] = [row_of[int(y)] for y in ys]
        self.year_of_row = np.array(all_years, np.int64)

        self.scaled = np.zeros(n, np.bool_)
        self.scale_mean = np.zeros((n, self.width))
        self.scale_std = np.ones((n, self.width))
        if scale is not None:
            for b, sc in enumerate(scale):
                if sc is not None:
                    self.scaled[b] = True
                    self.scale_mean[b] = sc[0]
                    self.scale_std[b] = sc[1]

        self.batch = starts.batch([all_years[0]] * n)
        self.used = np.zeros(n)
        self.year = np.zeros(n, np.int64)
        self.obs = np.zeros((n, self.width), np.float32)

        # the tree of season beginnings: numbers below len(all_years) are the years; up to
        # cache_size stored states and eight times as many numbered beginnings
        self.n_roots = len(all_years)
        self.cache_size = int(cache_size) if cache_size > 0 else 0
        size = self.cache_size
        keys = 8 * size + self.n_roots if size else 0
        self.node = np.full(n, -1, np.int64)
        self.tree = Dict.empty(key_type=types.UniTuple(types.int64, 2), value_type=types.int64)
        # numbers given, states stored, the limit of numbers, restarts of the tree
        self.tree_count = np.array([self.n_roots, 0, keys, 0], np.int64)
        self.tree_slot = np.full(keys, -1, np.int64)   # stored state of each number, or -1
        self.tree_state = np.zeros((size, self.batch.state.dtype.itemsize), np.uint8)
        self.tree_flux = np.zeros((size, self.batch.water_flux.shape[2]))
        self.tree_t_now = np.zeros(size, np.int64)
        self.tree_finished = np.zeros(size, np.bool_)
        self.tree_final = np.zeros((size, self.batch.final.shape[1]))

    # --- episodes --------------------------------------------------------------------------------
    def _start(self, idx: np.ndarray, rows: np.ndarray, budgets=None) -> None:
        StartStates.reset_rows(self.batch, idx, self.table, rows)
        self.node[idx] = rows
        self.used[idx] = 0.0
        self.year[idx] = self.year_of_row[rows]
        if budgets is None:
            pick = self.rng.integers(0, self.budget_pool_size[idx])
            self.budget[idx] = self.budget_pool[idx, pick]
        else:
            self.budget[idx] = budgets

    def reset(self, years=None, budgets=None) -> np.ndarray:
        """Start every season: in `years` (one per season) or in a random training year, with
        `budgets` (one per season) or a budget drawn from the season's list."""
        idx = np.arange(self.n)
        if years is None:
            rows = self.pool[idx, self.rng.integers(0, self.pool_size)]
        else:
            rows = np.searchsorted(self.year_of_row, np.asarray(years, np.int64))
        self._start(idx, rows, None if budgets is None else np.asarray(budgets, np.float64))
        self._observe()
        return self.obs.copy()   # a copy: the next step overwrites self.obs

    @property
    def remaining(self) -> np.ndarray:
        return self.budget - self.used

    @property
    def finished(self) -> np.ndarray:
        return self.batch.finished

    def action_masks(self) -> np.ndarray:
        """True for every depth that fits into the remaining budget (n x actions)."""
        return self.depths[None, :] <= (self.remaining + BUDGET_TOLERANCE_MM)[:, None]

    def policy_masks(self) -> np.ndarray:
        """The masks the policy samples with: `action_masks` for the seasons with the "mask"
        constraint, every depth for the others (n x actions)."""
        return np.where((self.constraint == MASK)[:, None], self.action_masks(), True)

    def _observe(self) -> None:
        b = self.batch
        _observe(self.codes, b.state, b.water_flux[:, 0], b.weather, b.day_of_month, b.month,
                 b.t_now, self.remaining, self.scale_mean, self.scale_std, self.scaled, self.obs)

    # --- one decision ----------------------------------------------------------------------------
    def proposed_depth(self, actions) -> np.ndarray:
        """The depth (mm) every season's action proposes: a depth of the action set, or a
        continuous action in [-1, 1] (clipped) mapped linearly to 0..max_depth."""
        if self.depths is not None:
            return self.depths[np.asarray(actions, np.int64)]
        a = np.clip(np.asarray(actions, np.float32).reshape(self.n), -1.0, 1.0).astype(np.float64)
        return (a + 1.0) / 2.0 * self.max_depth

    def step(self, actions):
        """Apply one decision in every running season. Returns the observations, rewards and
        done flags, and for the seasons that ended their year, yield and water use."""
        n = self.n
        reward, done = np.zeros(n), np.zeros(n, np.bool_)
        ended_year, ended_dead = np.zeros(n, np.int64), np.zeros(n, np.bool_)
        ended_yield, ended_irrigation = np.zeros(n), np.zeros(n)
        if env_step(self.proposed_depth(actions), self.rng, *self.compiled_args(), reward, done,
                    ended_year, ended_yield, ended_irrigation, ended_dead):
            raise RuntimeError("a masked depth was proposed")
        ended = {"index": np.flatnonzero(done), "year": ended_year[done],
                 "yield_t_ha": ended_yield[done], "irrigation_mm": ended_irrigation[done],
                 "crop_dead": ended_dead[done]}
        return self.obs.copy(), reward, done, ended   # a copy, as in reset

    def compiled_args(self) -> tuple:
        """Everything `env_step` needs besides the depths, the generator and the outputs."""
        if getattr(self, "_args", None) is None:
            b = self.batch
            if b.record_outputs:
                raise ValueError("a BatchEnv needs a batch without recorded outputs")
            # a season starts by copying the bytes of its year's rows, which is what
            # StartStates.reset_rows does with numpy
            pairs = [(getattr(b, key), self.table[key]) for key in self.table if key != "last_flux"]
            pairs.append((b.water_flux, self.table["last_flux"]))
            rows = lambda a: np.ascontiguousarray(a).view(np.uint8).reshape(len(a), -1)  # noqa
            for dst, _ in pairs:
                if not dst.flags.c_contiguous:
                    raise ValueError("batch arrays must be contiguous")
            dst = tuple(rows(d) for d, _ in pairs)
            src = tuple(rows(s) for _, s in pairs)
            self._args = (
                self.budget, self.used, self.constraint, self.reward_kind, self.penalty,
                self.dense_weight, np.array(self.prices, np.float64), self.auto_reset, self.pool,
                self.pool_size, self.budget_pool, self.budget_pool_size, self.year,
                self.year_of_row, dst, src, self.interval, b.state, b.crop, b.weather,
                b.in_window, b.harvest_today, b.last_day, b.t_now, b.finished, b.prof, b.soil,
                b.field_season, b.field_fallow, b.irr, b.co2, b.evap_time_steps, b.water_storage,
                b.water_flux, b.crop_growth, b.water_stress, b.final, b.rz_cache,
                self.cache_size, self.n_roots, self.node, self.tree, self.tree_count,
                self.tree_slot, self.tree_state, self.tree_flux, self.tree_t_now,
                self.tree_finished, self.tree_final, b.state.view(np.uint8).reshape(self.n, -1),
                b.water_flux[:, 0], b.day_of_month, b.month, self.codes, self.scale_mean,
                self.scale_std, self.scaled, self.obs)
        return self._args


@njit(cache=True, inline="always")
def _copy(dst, src):
    """dst[:] = src[:] for 1-D arrays of one length, as a plain loop: numba's slice assignment
    copies element by element through its general indexing, about 5 ns a byte."""
    for i in range(dst.shape[0]):
        dst[i] = src[i]


@njit(cache=True)
def env_step(proposed, rng, budget, used, constraint, reward_kind, penalty, dense_weight, prices,
             auto_reset, pool, pool_size, budget_pool, budget_pool_size, year, year_of_row,
             dst_rows, src_rows, interval, state, crop, weather, in_window, harvest_today,
             last_day, t_now, finished, prof, soil, field_season, field_fallow, irr, co2,
             evap_time_steps, water_storage, water_flux, crop_growth, water_stress, final,
             rz_cache, cache_size, n_roots, node, tree, tree_count, tree_slot, tree_state,
             tree_flux, tree_t_now, tree_finished, tree_final, state_bytes, flux_now, day_of_month,
             month, codes, scale_mean, scale_std, scaled, obs, reward, done, ended_year,
             ended_yield, ended_irrigation, ended_dead):
    """BatchEnv.step for the proposed depths (mm), compiled: budget handling, the days of the
    decision interval, rewards, the restart of finished seasons (random numbers from `rng` in the
    order numpy draws them) and the next observations. Returns True, and changes nothing, if a
    masked depth was proposed for a running season."""
    n = proposed.shape[0]
    for b in range(n):
        if (not finished[b] and constraint[b] == MASK
                and proposed[b] > budget[b] - used[b] + BUDGET_TOLERANCE_MM):
            return True
    active = ~finished
    rejected = np.zeros(n, np.bool_)
    if cache_size > 0 and tree_count[0] >= tree_count[2]:   # no number left: start again
        tree.clear()
        tree_count[0] = n_roots
        tree_count[1] = 0
        tree_count[3] += 1
        tree_slot[:] = -1
        node[:] = -1
    if cache_size > 0 and tree_count[1] >= cache_size:   # no space left: drop the states
        tree_slot[:] = -1
        tree_count[1] = 0
    bits = np.empty(1)
    bits_int = bits.view(np.int64)
    for b in range(n):
        remaining = budget[b] - used[b]
        infeasible = proposed[b] > remaining + BUDGET_TOLERANCE_MM
        rejected[b] = infeasible and (constraint[b] == REJECT or constraint[b] == PENALTY)
        depth = 0.0 if rejected[b] else proposed[b]
        applied = min(max(depth, 0.0), max(remaining, 0.0))
        if not active[b]:
            applied = 0.0
        used[b] += applied
        cached = cache_size > 0 and active[b] and node[b] >= 0
        child = -1
        slot = -1
        key = (node[b], np.int64(0))
        if cached:
            bits[0] = applied
            key = (node[b], bits_int[0])
            if key in tree:
                child = tree[key]
                slot = tree_slot[child]
        if slot >= 0:   # a repeated beginning: copy the state the simulation left
            _copy(state_bytes[b], tree_state[slot])
            _copy(flux_now[b], tree_flux[slot])
            t_now[b] = tree_t_now[slot]
            finished[b] = tree_finished[slot]
            _copy(final[b], tree_final[slot])
            node[b] = child
        else:
            advance_season(b, state, crop, weather, in_window, harvest_today, last_day, t_now,
                           finished, applied, interval, prof, soil, field_season, field_fallow,
                           irr, co2, evap_time_steps, False, water_storage, water_flux,
                           crop_growth, water_stress, final, rz_cache)
            if cached and child >= 0:   # seen before: store the state
                new = tree_count[1]
                if new < cache_size:
                    _copy(tree_state[new], state_bytes[b])
                    _copy(tree_flux[new], flux_now[b])
                    tree_t_now[new] = t_now[b]
                    tree_finished[new] = finished[b]
                    _copy(tree_final[new], final[b])
                    tree_slot[child] = new
                    tree_count[1] = new + 1
                node[b] = child
            elif cached:   # seen for the first time: a number only
                new = tree_count[0]
                if new < tree_count[2]:
                    tree[key] = new
                    tree_slot[new] = -1
                    tree_count[0] = new + 1
                    node[b] = new
                else:
                    node[b] = -1
    crop_price, water_price, fixed = prices[0], prices[1], prices[2]
    n_done = 0
    for b in range(n):
        done[b] = finished[b] and active[b]
        flux = water_flux[b, 0]
        et = flux[TR] + flux[ES]
        et_pot = flux[TR_POT] + flux[ES_POT]
        dense = et / et_pot if et_pot > 0 else 0.0
        r = dense_weight[b] * dense if reward_kind[b] == DENSE else 0.0
        if done[b]:
            if reward_kind[b] == PROFIT:
                r = crop_price * final[b, DRY_YIELD] - water_price * final[b, IRRIGATION] - fixed
            else:
                r = final[b, DRY_YIELD]
        if rejected[b] and constraint[b] == PENALTY:
            r = r - penalty[b]
        reward[b] = r if active[b] else 0.0
        if done[b]:
            n_done += 1
            ended_year[b] = year[b]
            ended_yield[b] = final[b, DRY_YIELD]
            ended_irrigation[b] = final[b, IRRIGATION]
            ended_dead[b] = state[b].crop_dead
    if auto_reset and n_done > 0:
        idx = np.flatnonzero(done)
        rows = np.empty(n_done, np.int64)
        for k in range(n_done):   # first every season's year, then every season's budget
            rows[k] = pool[idx[k], rng.integers(0, pool_size[idx[k]])]
        for k in range(n_done):
            b = idx[k]
            for a in range(len(dst_rows)):
                _copy(dst_rows[a][b], src_rows[a][rows[k]])
            node[b] = rows[k]
            used[b] = 0.0
            year[b] = year_of_row[rows[k]]
        for k in range(n_done):
            b = idx[k]
            budget[b] = budget_pool[b, rng.integers(0, budget_pool_size[b])]
    for b in range(n):
        if finished[b]:   # finished and not restarted: never used
            obs[b, :] = 0.0
        else:
            observe_season(b, codes, state, flux_now, weather, day_of_month, month, t_now,
                           budget[b] - used[b], scale_mean, scale_std, scaled, obs)
    return False
