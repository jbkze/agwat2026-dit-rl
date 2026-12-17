"""AquaCrop's daily step, compiled, over a batch of seasons.

The fork's daily step (`aquacrop.timestep.run_single_timestep`) is Python code around its solver
functions. Here the same step is one compiled function, `_day`, which calls the processes
(ditrl.crop.processes) in the fork's order on the records of a season (ditrl.crop.records).
`SeasonBatch.advance` runs days for all seasons of a batch in parallel. `StartStates` builds the
start of each year's season once from a started model of the fork, so the model setup and the
first day stay with the fork, and afterwards starts seasons by copying arrays.

Only the setup of this study is supported: one season that starts at planting, irrigation method 5
(the caller sets the depth of each day), no water table, a field without bunds, mulches or
inhibited runoff, and a fruit or grain crop with its calendar in days whose stress thresholds
follow the reference evapotranspiration. `records.check` refuses any other model. Without a water
table there is no capillary rise and no groundwater inflow, and the field capacities stay as they
are; with method 5 there is neither pre-irrigation nor net irrigation; without bunds no water stays
on the surface. The state fields of these processes keep their start values.

`ditrl golden compare` checks the step against reference seasons of the fork.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ditrl.crop.fork import SeasonStarts
from ditrl.crop.processes.biomass import biomass_accumulation
from ditrl.crop.processes.canopy import canopy_cover
from ditrl.crop.processes.development import growing_degree_day, growth_stage
from ditrl.crop.processes.drainage import drainage
from ditrl.crop.processes.evaporation import soil_evaporation
from ditrl.crop.processes.germination import germination
from ditrl.crop.processes.harvest_index import harvest_index, reference_harvest_index
from ditrl.crop.processes.infiltration import infiltration
from ditrl.crop.processes.irrigation import irrigation
from ditrl.crop.processes.root_zone import root_zone_water, update_root_zone
from ditrl.crop.processes.roots import root_development
from ditrl.crop.processes.runoff import runoff as surface_runoff
from ditrl.crop.processes.transpiration import transpiration
from ditrl.crop.records import (EXTRA_FIELDS, OUTPUT_COLUMNS, OUTPUT_TABLES, check, scratch,
                                season_arrays, site_record, state_dtype)


# --- one day of one season -----------------------------------------------------------------------
@njit(cache=True, error_model="numpy")
def _day(s, c, site, rz, t, weather, in_window, harvest_today, last_day, depth, co2_now, co2_ref,
         ws_row, wf_row, cg_row, wst_row, final):
    """Day t of a season, in the order of the fork's daily step: the state `s`, the crop `c`, the
    site and the season's scratch record `rz` (ditrl.crop.records), the day's weather and
    calendar, the irrigation depth (mm) and the CO2 concentrations. Writes the rows of the fork's
    output tables for the day and, at harvest, the final values. Returns True when the season is
    finished."""
    temp_min = weather[0]
    temp_max = weather[1]
    precipitation = weather[2]
    et0 = weather[3]
    growing_season = in_window and (not s.crop_mature) and (not s.crop_dead)

    # counters and weather of the day
    if growing_season:
        s.dap = s.dap + 1
        gdd = growing_degree_day(c, temp_max, temp_min)
        s.gdd = gdd
        s.gdd_cum = s.gdd_cum + gdd
    else:
        s.dap = 0
        gdd = 0.3  # the fork's fixed value outside the season
        s.gdd_cum = 0.0
    s.growing_season = growing_season
    s.time_step_counter = t
    s.precipitation = precipitation
    s.temp_max = temp_max
    s.temp_min = temp_min
    s.et0 = et0

    # the processes; the root zone of the day is computed once its depth is known
    root_development(s, c, site, growing_season)
    deep_perc = drainage(s, site, rz.flux_out)
    runoff, infl = surface_runoff(s, site, precipitation, growing_season)
    update_root_zone(rz, site, s.dzsum, s.z_root, c.Zmin, c.Aer)
    irr = irrigation(s, c, site, rz, depth, precipitation, runoff, growing_season)
    deep_perc, runoff, infl = infiltration(s, site, rz.flux_out, infl, irr, deep_perc, runoff,
                                           growing_season)
    germination(s, c, site, gdd, growing_season)
    growth_stage(s, c, growing_season)
    canopy_cover(s, c, site, rz, et0, growing_season)
    es_act, es_pot = soil_evaporation(s, c, site, et0, infl, precipitation, irr, growing_season)
    tr_act, tr_pot_ns, tr_pot = transpiration(s, c, site, rz, et0, co2_now, co2_ref, gdd,
                                              growing_season)
    s.t_pot = tr_pot
    wr, _, dr, dr_top = root_zone_water(rz, site.dz, s.th)  # no process after this changes th
    reference_harvest_index(s, c, growing_season)
    biomass_accumulation(s, c, tr_act, tr_pot_ns, et0, growing_season)
    harvest_index(s, c, rz, dr, dr_top, et0, temp_max, temp_min, growing_season)

    # yield, and maturity
    s.YieldPot = (s.biomass_ns / 100) * s.harvest_index
    if growing_season:
        s.DryYield = (s.biomass / 100) * s.harvest_index_adj
        s.FreshYield = s.DryYield / (c.YldWC / 100)
        if s.dap >= c.Maturity:
            s.crop_mature = True
        irr_day = irr
        irr_total = s.irr_cum
    else:
        s.DryYield = 0.0
        s.FreshYield = 0.0
        s.depletion = dr
        s.taw = rz.rz_taw
        irr_day = 0.0
        irr_total = 0.0

    _output_rows(s, t, growing_season, gdd, wr, irr_day, infl, runoff, deep_perc, es_act, es_pot,
                 tr_act, tr_pot, ws_row, wf_row, cg_row, wst_row)

    # harvest: the final values once, then the season is finished
    if (s.crop_mature or s.crop_dead or harvest_today) and not s.harvest_flag:
        final[0] = s.DryYield
        final[1] = s.FreshYield
        final[2] = s.YieldPot
        final[3] = irr_total
        final[4] = t
        s.harvest_flag = True
    return last_day or s.harvest_flag


@njit(cache=True, inline="always")
def _output_rows(s, t, growing_season, gdd, wr, irr, infl, runoff, deep_perc, es_act, es_pot,
                 tr_act, tr_pot, ws_row, wf_row, cg_row, wst_row):
    """The day's rows of the fork's output tables: water storage, water flux, crop growth and
    water stress. Capillary rise and groundwater inflow are zero."""
    ws_row[0] = t
    ws_row[1] = growing_season
    ws_row[2] = s.dap
    ws_row[3:] = s.th
    wf_row[0] = t
    wf_row[1] = 0  # the season
    wf_row[2] = s.dap
    wf_row[3] = wr
    wf_row[4] = s.z_gw
    wf_row[5] = s.surface_storage
    wf_row[6] = irr
    wf_row[7] = infl
    wf_row[8] = runoff
    wf_row[9] = deep_perc
    wf_row[10] = 0.0
    wf_row[11] = 0.0
    wf_row[12] = es_act
    wf_row[13] = es_pot
    wf_row[14] = tr_act
    wf_row[15] = tr_pot
    cg_row[0] = t
    cg_row[1] = 0
    cg_row[2] = s.dap
    cg_row[3] = s.growth_stage
    cg_row[4] = gdd
    cg_row[5] = s.gdd_cum
    cg_row[6] = s.z_root
    cg_row[7] = s.canopy_cover
    cg_row[8] = s.canopy_cover_ns
    cg_row[9] = s.biomass
    cg_row[10] = s.biomass_ns
    cg_row[11] = s.harvest_index
    cg_row[12] = s.harvest_index_adj
    cg_row[13] = s.DryYield
    cg_row[14] = s.FreshYield
    cg_row[15] = s.YieldPot
    cg_row[16] = s.crop_dead
    wst_row[0] = t
    wst_row[1] = 0
    wst_row[2] = s.dap
    wst_row[3] = s.exp
    wst_row[4] = s.sto
    wst_row[5] = s.sen
    wst_row[6] = s.pol
    wst_row[7] = s.sto_lin


# --- days of a batch -----------------------------------------------------------------------------
@njit(cache=True)
def advance_season(b, state, crop, weather, in_window, harvest_today, last_day, t_now, finished,
                   depth_first, n_days, site, co2, record_outputs, water_storage, water_flux,
                   crop_growth, water_stress, final, scratch):
    """Up to `n_days` days of season b, if it is not finished: `depth_first` mm on the first day,
    then no irrigation, as one decision interval of the environment. Without `record_outputs`
    every day writes its output rows into row 0."""
    for k in range(n_days):
        if finished[b]:
            break
        t = t_now[b]
        row = 0
        if record_outputs:
            row = t
        depth = 0.0
        if k == 0:
            depth = depth_first
        done = _day(state[b], crop[b], site[0], scratch[b], t, weather[b, t], in_window[b, t],
                    harvest_today[b, t], last_day[b, t], depth, co2[b, 0], co2[b, 1],
                    water_storage[b, row], water_flux[b, row], crop_growth[b, row],
                    water_stress[b, row], final[b])
        finished[b] = done
        if not done:
            t_now[b] = t + 1


@njit(parallel=True, cache=True)
def _advance(state, crop, weather, in_window, harvest_today, last_day, t_now, finished, depths,
             n_days, site, co2, record_outputs, water_storage, water_flux, crop_growth,
             water_stress, final, scratch):
    """`advance_season` for every season of the batch, in parallel."""
    for b in prange(state.shape[0]):
        advance_season(b, state, crop, weather, in_window, harvest_today, last_day, t_now,
                       finished, depths[b], n_days, site, co2, record_outputs, water_storage,
                       water_flux, crop_growth, water_stress, final, scratch)


@njit(parallel=True, cache=True)
def _run_schedules(state, crop, weather, in_window, harvest_today, last_day, t_now, finished,
                   schedules, site, co2, water_storage, water_flux, crop_growth, water_stress,
                   final, scratch):
    """Every season to its end, with schedules[b, t] mm on day t (0 mm after the schedule)."""
    for b in prange(state.shape[0]):
        while not finished[b]:
            t = t_now[b]
            depth = 0.0
            if t < schedules.shape[1]:
                depth = schedules[b, t]
            done = _day(state[b], crop[b], site[0], scratch[b], t, weather[b, t],
                        in_window[b, t], harvest_today[b, t], last_day[b, t], depth, co2[b, 0],
                        co2[b, 1], water_storage[b, 0], water_flux[b, 0], crop_growth[b, 0],
                        water_stress[b, 0], final[b])
            finished[b] = done
            if not done:
                t_now[b] = t + 1


# --- seasons -------------------------------------------------------------------------------------
class StartStates:
    """Start states of the seasons of one site. A season's start is built once per year from a
    started model of the fork (`ditrl.crop.fork.SeasonStarts`, which also runs the first day);
    after that, starting a season means copying arrays."""

    def __init__(self, site, models=None):
        """`models(year)` gives the started model of a year; by default the site's
        `SeasonStarts`, whose first day has already run without irrigation."""
        self.site = site
        self._models = models or SeasonStarts(site)
        self._site_record: np.ndarray | None = None
        self._state_dtype: np.dtype | None = None
        self._steps = 0
        self._seasons: dict[int, dict[str, np.ndarray]] = {}

    def season(self, year: int) -> dict[str, np.ndarray]:
        """The start of the season of `year` (built on first use, then kept)."""
        if year not in self._seasons:
            model = self._models(year)
            site = site_record(model)
            if self._site_record is None:
                self._site_record = site
                self._state_dtype = state_dtype(model)
                self._steps = len(model._clock_struct.time_span)
            check(model, site, self._site_record, self._steps)
            self._seasons[year] = season_arrays(model, self._state_dtype)
        return self._seasons[year]

    def batch(self, years, record_outputs: bool = False) -> SeasonBatch:
        """A batch with one season per entry of `years`, each at its start. With `record_outputs`
        the daily output tables of every season are kept (memory grows with the batch); without,
        only the state and the final values are."""
        parts = [self.season(int(y)) for y in years]
        arrays = {key: np.concatenate([p[key] for p in parts])
                  for key in parts[0] if record_outputs or key not in OUTPUT_TABLES}
        return SeasonBatch(self._site_record, arrays, record_outputs)

    def reset(self, batch: SeasonBatch, indices, years) -> None:
        """Put the seasons `indices` of the batch back to the start of `years`."""
        for b, year in zip(indices, years):
            for key, value in self.season(int(year)).items():
                if key in OUTPUT_TABLES and not batch.record_outputs:
                    continue
                getattr(batch, key)[b] = value[0]
            if not batch.record_outputs:
                batch.water_flux[b, 0] = self.season(int(year))["last_flux"][0]

    def table(self, years) -> dict[str, np.ndarray]:
        """The starts of `years` stacked, one row per year, for `reset_rows` (no output tables)."""
        parts = [self.season(int(y)) for y in years]
        return {key: np.concatenate([p[key] for p in parts])
                for key in parts[0] if key not in OUTPUT_TABLES}

    @staticmethod
    def reset_rows(batch: SeasonBatch, indices: np.ndarray, table: dict, rows: np.ndarray) -> None:
        """Put the seasons `indices` back to the starts in `rows` of `table`, all at once."""
        for key, values in table.items():
            if key == "last_flux":
                if not batch.record_outputs:
                    batch.water_flux[indices, 0] = values[rows]
            else:
                getattr(batch, key)[indices] = values[rows]


class SeasonBatch:
    """Seasons that run together through the compiled daily step, made by `StartStates.batch`:
    the site record (`site`), the per-season arrays of records.season_arrays as attributes of the
    same names, each season's scratch record (`scratch`, records.scratch) and the output tables."""

    def __init__(self, site: np.ndarray, arrays: dict[str, np.ndarray], record_outputs: bool):
        self.site = site
        self.record_outputs = record_outputs
        for key, value in arrays.items():
            setattr(self, key, value)
        n = len(self.state)
        self.scratch = scratch(n, site.dtype["dz"].shape[0])
        if not record_outputs:  # one row per season and table, overwritten every day
            for name, columns in zip(OUTPUT_TABLES, OUTPUT_COLUMNS):
                setattr(self, name, np.zeros((n, 1, columns)))
            self.water_flux[:, 0] = arrays["last_flux"]

    @property
    def outputs(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in OUTPUT_TABLES}

    def advance(self, depths, days: int = 1) -> None:
        """Run `days` days of every unfinished season, with depth[b] mm on the first day."""
        _advance(self.state, self.crop, self.weather, self.in_window, self.harvest_today,
                 self.last_day, self.t_now, self.finished,
                 np.ascontiguousarray(depths, np.float64), int(days), self.site, self.co2,
                 self.record_outputs, self.water_storage, self.water_flux, self.crop_growth,
                 self.water_stress, self.final, self.scratch)

    def run_schedules(self, schedules: np.ndarray) -> None:
        """Run every season to its end, with schedules[b, t] mm on day t of the simulation (the
        fork's irrigation method 3 gives the same depths through method 5). Only without
        recorded outputs."""
        if self.record_outputs:
            raise ValueError("run_schedules keeps no daily outputs")
        _run_schedules(self.state, self.crop, self.weather, self.in_window, self.harvest_today,
                       self.last_day, self.t_now, self.finished,
                       np.ascontiguousarray(schedules, np.float64), self.site, self.co2,
                       self.water_storage, self.water_flux, self.crop_growth, self.water_stress,
                       self.final, self.scratch)

    def state_of(self, b: int) -> dict[str, np.ndarray]:
        """Every number of the state of season b, as the fork's state fields."""
        names = [n for n in self.state.dtype.names if n not in EXTRA_FIELDS]
        return {n: np.array(self.state[b][n], np.float64) for n in names}  # copies, not views
