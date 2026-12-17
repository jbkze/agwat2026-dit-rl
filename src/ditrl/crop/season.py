"""AquaCrop's daily step, compiled, over a batch of seasons.

The fork's daily step (`aquacrop.timestep.run_single_timestep`) is Python code around the solver functions. Here the same step is one compiled function: the model state of each season is one entry of a structured array, the crop parameters of each season another one, and `SeasonBatch.advance` runs days for all seasons of the batch in parallel. `StartStates` builds the start of each year's season once from a started model of the fork (so the model setup and the first day stay with the fork) and afterwards starts seasons by copying arrays.

Only the setup of this study is supported: one season that starts at planting, irrigation method 5 (the caller sets the depth of each day), no water table. `SeasonBatch` refuses any other model. Without a water table, capillary rise and groundwater inflow are zero and the field capacities are not adjusted, and with method 5 there is no pre-irrigation, so those four functions are left out.

`ditrl golden compare --season compiled` checks the step against the reference seasons.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

import ditrl.crop  # noqa: F401  (prepares the fork's import)
from aquacrop.entities.crop import CropStructNT
from aquacrop.entities.soilProfile import SoilProfileNT
from ditrl.crop.processes.root_zone_water import (cache_width, root_zone_dynamic,
                                            root_zone_static_cached)
from ditrl.crop.processes.biomass_accumulation import biomass_accumulation
from ditrl.crop.processes.canopy_cover import canopy_cover
from ditrl.crop.processes.drainage import drainage
from ditrl.crop.processes.germination import germination
from ditrl.crop.processes.growing_degree_day import growing_degree_day
from ditrl.crop.processes.growth_stage import growth_stage
from ditrl.crop.processes.harvest_index import harvest_index
from ditrl.crop.processes.HIref_current_day import HIref_current_day
from ditrl.crop.processes.infiltration import infiltration
from ditrl.crop.processes.irrigation import irrigation
from ditrl.crop.processes.rainfall_partition import (compartment_weights, curve_number,
                                               rainfall_partition)
from ditrl.crop.processes.root_development import root_constants, root_development
from ditrl.crop.processes.soil_evaporation import soil_evaporation
from ditrl.crop.processes.transpiration import transpiration
from ditrl.crop.processes.water_stress import stress_constants
from ditrl.crop.fork import SeasonStarts

DEPTH_SET_BY_CALLER = 5  # the only irrigation method supported here
NO_WATER_TABLE = 0

# State fields that hold flags, and fields that the solver functions need as integers. Every other
# number of the state is a float, also where the fork starts it as the integer 0.
BOOL_FIELDS = ("crop_dead", "crop_mature", "germination", "growing_season", "harvest_flag",
               "pre_adj", "premat_senes", "protected_seed", "stage2", "yield_form")
INT_FIELDS = ("dap", "delayed_cds", "day_submerged", "age_days", "age_days_ns", "aer_days",
              "growth_stage", "time_step_counter")
EXTRA_FIELDS = ("dzsum",)  # cumulative depths of the profile, capped on the first rainy day

OUTPUT_TABLES = ("water_storage", "water_flux", "crop_growth", "water_stress")
OUTPUT_COLUMNS = (15, 16, 17, 8)  # columns of the fork's daily tables, for 12 compartments
FINAL_COLUMNS = ("dry_yield", "fresh_yield", "yield_potential", "irrigation", "harvest_step")


# --- the site's arrays, and the profile tuple with the season's own cumulative depths ----------
def site_record(prof, **arrays) -> np.ndarray:
    """The arrays of the fork's soil profile tuple and the other `arrays` of a site as one record
    (in an array of length 1), one field per array.

    For an array that comes from Python, the compiled code calls numba's reference counting each
    time the array is passed on or taken out of a tuple; views of a record's fields need none.
    With the profile as views of this record, the code of `_day` holds 18 calls of NRT_incref
    and 26 of NRT_decref instead of 92 and 100, and a day of SeasonBatch.run_schedules takes
    about 10 % less time."""
    arrays = {**{name: getattr(prof, name) for name in SoilProfileNT._fields}, **arrays}
    record = np.zeros(1, [(name, value.dtype, value.shape) for name, value in arrays.items()])
    for name, value in arrays.items():
        record[0][name] = value
    return record


@njit(cache=True)
def with_dzsum(p, dzsum):
    """The soil profile of the record `p` (site_record) as the fork's tuple, with its cumulative
    depths replaced by `dzsum`."""
    return SoilProfileNT(p.Comp[:], p.dz[:], p.Layer[:], dzsum, p.th_fc[:], p.th_s[:],
                         p.th_wp[:], p.Ksat[:], p.Penetrability[:], p.th_dry[:], p.tau[:],
                         p.zBot[:], p.z_top[:], p.zMid[:], p.th_fc_Adj[:], p.aCR[:], p.bCR[:])


@njit(cache=True, inline="always")
def _copy_into(dst, src):
    """dst[:] = src[:] for 1-D arrays of one length, as a plain loop."""
    for i in range(dst.shape[0]):
        dst[i] = src[i]


assert SoilProfileNT._fields == (
    "Comp", "dz", "Layer", "dzsum", "th_fc", "th_s", "th_wp", "Ksat", "Penetrability", "th_dry",
    "tau", "zBot", "z_top", "zMid", "th_fc_Adj", "aCR", "bCR"), "the fork's profile tuple changed"


# --- one day of one season -----------------------------------------------------------------------
@njit(cache=True, error_model="numpy")
def _day(s, c, t, weather, in_window, harvest_today, last_day, depth,
         prof0, soil, field_season, field_fallow, irr, co2_current, co2_ref, evap_time_steps,
         ws_row, wf_row, cg_row, wst_row, final, rz_row):
    """One day of AquaCrop's daily step for the state `s` and crop `c`, in the order of the fork.
    Writes the output rows of the day and, at harvest, the final values (the record `rz_row`
    keeps the season's static root zone between days and holds the buffers of drainage and
    infiltration). Returns True when the season is finished."""
    temp_min = weather[0]
    temp_max = weather[1]
    precipitation = weather[2]
    et0 = weather[3]
    (z_top, n_comp, soil_cn, adj_cn, z_cn, z_germ, evap_z_min, evap_z_max, rew, kex, fwcc,
     f_wrel_exp, f_evap) = soil
    irr_method, app_eff, max_irr, irr_interval, max_irr_season, wet_surf, net_irr_smt = irr
    site = prof0[0]  # the site's arrays (site_record)

    growing_season = in_window and (not s.crop_mature) and (not s.crop_dead)
    if growing_season:
        sr_inhb, bunds, z_bund, cn, cn_bot, cn_top, mulches, f_mulch, mulch_pct = field_season
    else:
        sr_inhb, bunds, z_bund, cn, cn_bot, cn_top, mulches, f_mulch, mulch_pct = field_fallow

    # time counters
    if growing_season:
        s.dap = s.dap + 1
        gdd = growing_degree_day(c.GDDmethod, c.Tupp, c.Tbase, temp_max, temp_min)
        s.gdd = gdd
        s.gdd_cum = s.gdd_cum + gdd
        s.growing_season = True
    else:
        s.growing_season = False
        s.dap = 0
        gdd = 0.3
        s.gdd_cum = 0.0
    s.time_step_counter = t
    s.precipitation = precipitation
    s.temp_max = temp_max
    s.temp_min = temp_min
    s.et0 = et0

    # views of the state's arrays ([:] gives the array type the ports take), no copies: th is
    # read until drainage and infiltration return new water contents, which are copied into it,
    # th_fc_adj is only read, and the runoff caps dzsum in place
    th = s.th[:]
    th_fc_adj = s.th_fc_Adj[:]
    dzsum = s.dzsum[:]
    prof = with_dzsum(site, dzsum)

    # 2. root development (1. groundwater table: none)
    z_root = root_development(
        c.Zmin, c.CalendarType, c.root_z_ini, c.root_t0, c.MaxRooting, c.Zmax, c.root_exponent,
        c.fshape_ex, c.root_exp_fshape_ex, c.p_up, c.fshape_w, c.exp_fshape_w, prof.Layer,
        prof.dz, prof.dzsum, prof.Penetrability, prof.th_fc, prof.th_wp, c.root_n_layer,
        c.root_layer, c.root_z_soil, c.root_comp, s.dap, s.z_root, s.delayed_cds, s.gdd_cum,
        s.delayed_gdds, s.tr_ratio, th, s.canopy_cover, s.canopy_cover_ns, s.germination, s.z_gw,
        gdd, growing_season, NO_WATER_TABLE)
    s.z_root = z_root if growing_season else 0.0
    pre_irr = 0.0  # 3. pre-irrigation: only with net irrigation (method 4)

    # 4. drainage, into the season's buffers (no allocation); its new water contents go into the
    # state's array, whose views need no reference counting in the ports that follow
    th_new, deep_perc, flux_out = drainage(th, th_fc_adj, prof.th_fc, prof.th_s, prof.tau,
                                           prof.dz, prof.dzsum, prof.Ksat, rz_row.th_new[:],
                                           rz_row.flux_out[:])
    _copy_into(th, th_new)
    # 5. surface runoff (may cap dzsum in place, as the fork does)
    runoff, infl, day_submerged = rainfall_partition(
        precipitation, th, s.day_submerged, sr_inhb, bunds, z_bund, cn, cn_bot, cn_top, adj_cn,
        z_cn, n_comp, dzsum, site.cn_weights[:], prof.th_wp, prof.th_fc)
    s.day_submerged = day_submerged
    # the root zone of the day: every later step reads it with the same root depth and profile
    rzs = root_zone_static_cached(prof, s.z_root, z_top, c.Zmin, c.Aer, rz_row.row[:])
    # 6. irrigation
    depletion, taw, irr_cum, irr_today = irrigation(
        irr_method, site.SMT[:], app_eff, max_irr, irr_interval, site.Schedule[:], depth,
        max_irr_season, s.growth_stage, s.irr_cum, s.e_pot, s.t_pot, s.z_root, th, s.dap,
        s.time_step_counter, c.Zmin, c.Aer, prof, z_top, growing_season, precipitation, runoff,
        rzs)
    s.depletion = depletion
    s.taw = taw
    s.irr_cum = irr_cum
    # 7. infiltration
    th_new, surface_storage, deep_perc, runoff, infl, flux_out = infiltration(
        prof.Ksat, prof.tau, prof.th_s, prof.th_fc, prof.dz, s.surface_storage, th_fc_adj, th,
        infl, irr_today, app_eff, bunds, z_bund, flux_out, deep_perc, runoff, growing_season,
        th_new)
    _copy_into(th, th_new)
    s.surface_storage = surface_storage
    cap_rise = 0.0  # 8. capillary rise: no water table
    # 9. germination
    germinated, protected_seed, delayed_cds, delayed_gdds = germination(
        s.germination, s.protected_seed, s.delayed_cds, s.delayed_gdds, th, z_germ, prof.dz,
        prof.dzsum, prof.th_fc, prof.th_wp, c.GermThr, c.PlantMethod, gdd, growing_season)
    s.germination = germinated
    s.protected_seed = protected_seed
    s.delayed_cds = int(delayed_cds)
    s.delayed_gdds = delayed_gdds
    # 10. growth stage
    s.growth_stage = growth_stage(s.growth_stage, c.CalendarType, s.dap, s.delayed_cds,
                                  s.gdd_cum, s.delayed_gdds, c.Canopy10Pct, c.MaxCanopy,
                                  c.Senescence, growing_season)
    # 11. canopy cover
    cc = canopy_cover(
        c.CalendarType, c.Emergence, c.Maturity, c.CanopyDevEnd, c.Senescence, c.CC0, c.CCx,
        c.CGC, c.CDC, c.p_up, c.p_lo, c.ETadj, c.beta, c.fshape_w, c.Zmin, c.Aer, c.log_p_up,
        c.log_p_lo, c.exp_fshape_w, prof, z_top,
        s.canopy_cover_ns, s.canopy_cover, s.protected_seed, s.ccx_act, s.crop_dead,
        s.t_early_sen, s.ccx_w, s.z_root, th, s.dap, s.delayed_cds, s.gdd_cum, s.delayed_gdds,
        s.cc0_adj, s.ccx_act_ns, s.ccx_w_ns, s.ccx_early_sen, s.premat_senes,
        s.exp, s.sto, s.sen, s.pol, s.sto_lin, gdd, et0, growing_season, rzs)
    s.cc_prev = cc[0]
    s.canopy_cover = cc[1]
    s.canopy_cover_ns = cc[2]
    s.ccx_act = cc[3]
    s.ccx_act_ns = cc[4]
    s.ccx_w = cc[5]
    s.ccx_w_ns = cc[6]
    s.cc0_adj = cc[7]
    s.protected_seed = cc[8]
    s.crop_dead = cc[9]
    s.premat_senes = cc[10]
    s.ccx_early_sen = cc[11]
    s.t_early_sen = cc[12]
    s.canopy_cover_adj = cc[13]
    s.canopy_cover_adj_ns = cc[14]
    s.exp = cc[15]
    s.sto = cc[16]
    s.sen = cc[17]
    s.pol = cc[18]
    s.sto_lin = cc[19]
    # 12. soil evaporation
    stage2_in = 1.0 if s.stage2 else 0.0
    e_pot, th, stage2, w_stage_2, w_surf, surface_storage, evap_z, es_act, es_pot = \
        soil_evaporation(
            evap_time_steps, 0, s.time_step_counter, prof.dz, prof.dzsum, prof.th_s, prof.th_fc,
            prof.th_wp, prof.th_dry, evap_z_min, evap_z_max, rew, kex, fwcc, f_wrel_exp, f_evap,
            c.CalendarType, c.Senescence, irr_method, wet_surf, mulches, f_mulch, mulch_pct,
            s.dap, s.w_surf, s.evap_z, stage2_in, th, s.delayed_cds, s.gdd_cum,
            s.delayed_gdds, s.ccx_w, s.canopy_cover_adj, s.ccx_act, s.canopy_cover,
            s.premat_senes, s.surface_storage, s.w_stage_2, s.e_pot, et0, infl, precipitation,
            irr_today, growing_season)
    s.e_pot = e_pot
    s.stage2 = stage2 != 0.0
    s.w_stage_2 = w_stage_2
    s.w_surf = w_surf
    s.surface_storage = surface_storage
    s.evap_z = evap_z
    # 13. transpiration (changes th and the aeration days per compartment in place)
    aer_days_comp = s.aer_days_comp[:]
    tr = transpiration(
        prof, n_comp, z_top, c.MaxCanopyCD, c.Kcb, c.fage, c.a_Tr, c.TrColdStress, c.GDD_up,
        c.GDD_lo, c.LagAer, c.Zmin, c.Aer, c.p_up, c.p_lo, c.ETadj, c.beta, c.fshape_w, c.SxTop,
        c.SxBot, c.log_p_up, c.log_p_lo, c.exp_fshape_w, irr_method, net_irr_smt, s.dap, s.delayed_cds, s.age_days_ns, s.ccx_w_ns,
        s.canopy_cover_adj_ns, s.canopy_cover_ns, s.age_days, s.ccx_w, s.canopy_cover_adj,
        s.canopy_cover, s.surface_storage, s.day_submerged, aer_days_comp, s.z_root, th,
        s.t_early_sen, s.aer_days, s.r_cor, s.depletion, s.taw, s.irr_net_cum, s.cc_prev,
        s.tr_ratio, et0, co2_current, co2_ref, growing_season, gdd, rzs)
    tr_act = tr[0]
    tr_pot_ns = tr[1]
    tr_pot = tr[2]
    irr_net = tr[3]
    s.age_days_ns = tr[4]
    s.age_days = tr[5]
    s.day_submerged = tr[6]
    s.surface_storage = tr[7]
    s.aer_days = tr[8]
    s.depletion = tr[9]
    s.taw = tr[10]
    s.irr_net_cum = tr[11]
    s.canopy_cover = tr[12]
    s.tr_ratio = tr[13]
    s.t_pot = tr_pot
    gw_in = 0.0  # 14. groundwater inflow: no water table
    # 15. reference harvest index
    hi_ref, yield_form, pct_lag_phase = HIref_current_day(
        s.hi_ref, s.HIfinal, s.dap, s.delayed_cds, s.yield_form, s.pct_lag_phase, s.canopy_cover,
        s.ccx_w, c.HIstartCD, c.CropType, c.HIini, c.HI0, c.HIGC, c.tLinSwitch, c.dHILinear,
        c.YldFormCD, growing_season)
    s.hi_ref = hi_ref
    s.yield_form = yield_form
    s.pct_lag_phase = pct_lag_phase
    # 16. biomass
    biomass, biomass_ns = biomass_accumulation(
        c.HIstartCD, c.CropType, c.Determinant, c.YldFormCD, c.WP, c.WPy, c.fCO2, s.dap,
        s.delayed_cds, s.hi_ref, s.pct_lag_phase, s.biomass, s.biomass_ns, tr_act, tr_pot_ns, et0,
        growing_season)
    s.biomass = biomass
    s.biomass_ns = biomass_ns
    # 17. harvest index
    hi = harvest_index(
        prof, z_top, c.Zmin, c.Aer, c.p_up, c.p_lo, c.ETadj, c.beta, c.fshape_w, c.log_p_up,
        c.log_p_lo, c.exp_fshape_w, c.PolHeatStress,
        c.Tmax_lo, c.Tmax_up, c.fshape_b, c.PolColdStress, c.Tmin_up, c.Tmin_lo, c.HIstartCD,
        c.CropType, c.dHI_pre, c.FloweringCD, c.CCmin, c.exc, c.HI0, c.dHI0, c.CanopyDevEndCD,
        c.a_HI, c.b_HI, c.YldFormCD, c.HIendCD, s.z_root, th, s.t_early_sen, s.hi_ref, s.dap,
        s.delayed_cds, s.yield_form, s.biomass, s.biomass_ns, s.canopy_cover, s.harvest_index,
        s.harvest_index_adj, s.pre_adj, s.f_pre, s.f_pol, s.s_cor1, s.s_cor2, s.fpost_upp,
        s.fpost_dwn, s.f_post, et0, temp_max, temp_min, growing_season, rzs)
    s.pre_adj = hi[0]
    s.f_pre = hi[1]
    s.f_pol = hi[2]
    s.s_cor1 = hi[3]
    s.s_cor2 = hi[4]
    s.fpost_upp = hi[5]
    s.fpost_dwn = hi[6]
    s.f_post = hi[7]
    s.harvest_index = hi[8]
    s.harvest_index_adj = hi[9]
    # 18. yield potential, 19. crop yield and maturity
    s.YieldPot = (s.biomass_ns / 100) * s.harvest_index
    if growing_season:
        s.DryYield = (s.biomass / 100) * s.harvest_index_adj
        s.FreshYield = s.DryYield / (c.YldWC / 100)
        if ((c.CalendarType == 1) and (s.dap >= c.Maturity)) or (
                (c.CalendarType == 2) and (s.gdd_cum >= c.Maturity)):
            s.crop_mature = True
    else:
        s.DryYield = 0.0
        s.FreshYield = 0.0
    # 20. root zone water
    rz = root_zone_dynamic(rzs, prof, th)
    # 21. net irrigation plus pre-irrigation
    irr_net = irr_net + pre_irr
    s.irr_net_cum = s.irr_net_cum + pre_irr

    if growing_season:
        irr_day = irr_today
        irr_total = s.irr_cum
    else:
        irr_day = 0.0
        irr_total = 0.0
        s.depletion = rz[2]
        s.taw = rz[4]

    # outputs of the day
    ws_row[0] = t
    ws_row[1] = growing_season
    ws_row[2] = s.dap
    ws_row[3:] = th
    wf_row[0] = t
    wf_row[1] = 0
    wf_row[2] = s.dap
    wf_row[3] = rz[0]
    wf_row[4] = s.z_gw
    wf_row[5] = s.surface_storage
    wf_row[6] = irr_day
    wf_row[7] = infl
    wf_row[8] = runoff
    wf_row[9] = deep_perc
    wf_row[10] = cap_rise
    wf_row[11] = gw_in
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

    # harvest: final values once, then the season is finished
    if (s.crop_mature or s.crop_dead or harvest_today) and not s.harvest_flag:
        final[0] = s.DryYield
        final[1] = s.FreshYield
        final[2] = s.YieldPot
        final[3] = irr_total
        final[4] = t
        s.harvest_flag = True
    return last_day or s.harvest_flag


@njit(cache=True)
def advance_season(b, state, crop, weather, in_window, harvest_today, last_day, t_now, finished,
                   depth_first, n_days, prof0, soil, field_season, field_fallow, irr, co2,
                   evap_time_steps, record_outputs, water_storage, water_flux, crop_growth,
                   water_stress, final, rz_cache):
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
        done = _day(state[b], crop[b], t, weather[b, t], in_window[b, t], harvest_today[b, t],
                    last_day[b, t], depth, prof0, soil, field_season, field_fallow, irr,
                    co2[b, 0], co2[b, 1], evap_time_steps, water_storage[b, row],
                    water_flux[b, row], crop_growth[b, row], water_stress[b, row], final[b],
                    rz_cache[b])
        finished[b] = done
        if not done:
            t_now[b] = t + 1


@njit(parallel=True, cache=True)
def _advance(state, crop, weather, in_window, harvest_today, last_day, t_now, finished, depths,
             n_days, prof0, soil, field_season, field_fallow, irr, co2, evap_time_steps,
             record_outputs, water_storage, water_flux, crop_growth, water_stress, final,
             rz_cache):
    """`advance_season` for every season of the batch, in parallel."""
    for b in prange(state.shape[0]):
        advance_season(b, state, crop, weather, in_window, harvest_today, last_day, t_now,
                       finished, depths[b], n_days, prof0, soil, field_season, field_fallow, irr,
                       co2, evap_time_steps, record_outputs, water_storage, water_flux,
                       crop_growth, water_stress, final, rz_cache)


@njit(parallel=True, cache=True)
def _run_schedules(state, crop, weather, in_window, harvest_today, last_day, t_now, finished,
                   schedules, prof0, soil, field_season, field_fallow, irr, co2, evap_time_steps,
                   water_storage, water_flux, crop_growth, water_stress, final, rz_cache):
    """Every season to its end, with schedules[b, t] mm on day t (0 mm after the schedule)."""
    for b in prange(state.shape[0]):
        while not finished[b]:
            t = t_now[b]
            depth = 0.0
            if t < schedules.shape[1]:
                depth = schedules[b, t]
            done = _day(state[b], crop[b], t, weather[b, t], in_window[b, t], harvest_today[b, t],
                        last_day[b, t], depth, prof0, soil, field_season, field_fallow, irr,
                        co2[b, 0], co2[b, 1], evap_time_steps, water_storage[b, 0],
                        water_flux[b, 0], crop_growth[b, 0], water_stress[b, 0], final[b],
                        rz_cache[b])
            finished[b] = done
            if not done:
                t_now[b] = t + 1


# --- batch setup -------------------------------------------------------------------------------
def _state_dtype(cond) -> np.dtype:
    fields = []
    for key, value in vars(cond).items():
        if value is None:
            continue
        if isinstance(value, np.ndarray):
            fields.append((key, np.float64, value.shape))
        elif key in BOOL_FIELDS:
            fields.append((key, np.bool_))
        elif key in INT_FIELDS:
            fields.append((key, np.int64))
        else:
            fields.append((key, np.float64))
    return fields


def _crop_tuple(model) -> CropStructNT:
    """The crop parameters as the fork's daily step builds them."""
    crop = model._param_struct.Seasonal_Crop_List[model._clock_struct.season_counter]
    args = {k: v for k, v in crop.__dict__.items() if not k.startswith("__") and not callable(k)}
    return CropStructNT(**args)


def _crop_constants(crop: CropStructNT, prof) -> dict:
    """Values that depend on crop and profile parameters only, which the daily step would
    otherwise compute every day (water_stress.stress_constants, root_development.root_constants).
    They are fields of the crop record that the fork's crop does not have."""
    log_p_up, log_p_lo, exp_fshape_w = stress_constants(
        np.asarray(crop.p_up, np.float64), np.asarray(crop.p_lo, np.float64),
        np.asarray(crop.fshape_w, np.float64))
    (z_ini, t0, exponent, exp_fshape_ex, n_layer, layer, z_soil, comp) = root_constants(
        float(crop.Zmin), float(crop.PctZmin), float(crop.Emergence), float(crop.fshape_r),
        float(crop.fshape_ex), prof.Layer, prof.dz)
    return {"log_p_up": log_p_up, "log_p_lo": log_p_lo, "exp_fshape_w": exp_fshape_w,
            "root_z_ini": z_ini, "root_t0": t0, "root_exponent": exponent,
            "root_exp_fshape_ex": exp_fshape_ex, "root_n_layer": n_layer, "root_layer": layer,
            "root_z_soil": z_soil, "root_comp": comp}


def _crop_dtype(crop: CropStructNT, prof) -> list:
    fields = []
    values = [(key, getattr(crop, key)) for key in CropStructNT._fields]
    for key, value in values + list(_crop_constants(crop, prof).items()):
        if value is None or isinstance(value, str):
            continue
        arr = np.asarray(value)
        if arr.dtype.kind == "b":
            fields.append((key, np.bool_, arr.shape))
        elif arr.dtype.kind in "iu":
            fields.append((key, np.int64, arr.shape))
        elif arr.dtype.kind == "f":
            fields.append((key, np.float64, arr.shape))
    return [(name, dtype) if shape == () else (name, dtype, shape) for name, dtype, shape in fields]


def _exact_copy(record, key, value) -> None:
    """Store `value` in the record field and refuse a value the field type would change."""
    record[key] = value
    if not np.array_equal(np.asarray(record[key], np.float64), np.asarray(value, np.float64)):
        raise ValueError(f"field {key}: {value!r} does not fit its type {record[key].dtype}")


def _check(model, first) -> None:
    """Refuse a model outside the supported setup, or one that cannot share a batch with `first`."""
    p, clock = model._param_struct, model._clock_struct
    if p.water_table != NO_WATER_TABLE:
        raise ValueError("a water table is not supported")
    if p.IrrMngt.irrigation_method != DEPTH_SET_BY_CALLER:
        raise ValueError("only irrigation method 5 (depth set by the caller) is supported")
    if clock.n_seasons != 1 or clock.sim_off_season or clock.season_counter != 0:
        raise ValueError("only one season that starts at planting is supported")
    prof, ref = p.Soil.Profile, first._param_struct.Soil.Profile
    for name in SoilProfileNT._fields:
        if name != "dzsum" and not np.array_equal(getattr(prof, name), getattr(ref, name)):
            raise ValueError(f"all seasons of a batch need the same soil ({name} differs)")
    if len(clock.time_span) != len(first._clock_struct.time_span):
        raise ValueError("all seasons of a batch need simulation periods of equal length")


def _field(fm, soil) -> tuple:
    """Field management, with the curve number of the field and its bounds in place of the change
    of the soil's curve number."""
    return (bool(fm.sr_inhb), bool(fm.bunds), float(fm.z_bund),
            *curve_number(float(soil.cn), float(fm.curve_number_adj_pct)),
            bool(fm.mulches), float(fm.f_mulch), float(fm.mulch_pct))


def _site_setup(model) -> dict:
    """Soil and management, shared by every season of a site, with the values the daily step
    would otherwise compute every day from them."""
    p = model._param_struct
    soil, im = p.Soil, p.IrrMngt
    return {
        # SeasonBatch.prof: the profile and every other array of the site, as one record
        "prof": site_record(soil.Profile,
                            cn_weights=compartment_weights(soil.Profile.dzsum, float(soil.z_cn)),
                            SMT=np.asarray(im.SMT, float), Schedule=np.asarray(im.Schedule, float)),
        "soil": (float(soil.z_top), int(soil.nComp), float(soil.cn), float(soil.adj_cn),
                 float(soil.z_cn), float(soil.z_germ), float(soil.evap_z_min),
                 float(soil.evap_z_max), float(soil.rew), float(soil.kex), float(soil.fwcc),
                 float(soil.f_wrel_exp), float(soil.f_evap)),
        "field_season": _field(p.FieldMngt, soil),
        "field_fallow": _field(p.FallowFieldMngt, soil),
        "irr": (int(im.irrigation_method), float(im.AppEff), float(im.MaxIrr),
                int(im.IrrInterval), float(im.MaxIrrSeason), float(im.WetSurf),
                float(im.NetIrrSMT)),
        "evap_time_steps": int(model._clock_struct.evap_time_steps),
    }


def _season_arrays(model, state_dtype, crop_dtype) -> dict[str, np.ndarray]:
    """Everything that differs between seasons, for one started model, each array with a leading
    dimension of 1: state, crop, weather, the calendar of the season and the output rows so far."""
    clock = model._clock_struct
    span = clock.time_span
    steps = len(span) - 1
    planting, harvest = clock.planting_dates[0], clock.harvest_dates[0]
    state = np.zeros(1, state_dtype)
    for key, value in vars(model._init_cond).items():
        if value is not None:
            _exact_copy(state[0], key, value)
    state[0]["dzsum"] = model._param_struct.Soil.Profile.dzsum
    crop_nt = _crop_tuple(model)
    constants = _crop_constants(crop_nt, model._param_struct.Soil.Profile)
    crop = np.zeros(1, crop_dtype)
    for key in crop.dtype.names:
        _exact_copy(crop[0], key, constants[key] if key in constants else getattr(crop_nt, key))
    arrays = {
        "state": state,
        "crop": crop,
        # all days of the simulation period, so that a forecast may look past the last step
        "weather": np.ascontiguousarray(model._weather[:len(span), :4], dtype=np.float64)[None],
        "day_of_month": np.asarray(span.day[:steps], np.float64)[None],
        "month": np.asarray(span.month[:steps], np.float64)[None],
        "in_window": np.asarray((planting <= span[:-1]) & (span[:-1] <= harvest))[None],
        "harvest_today": np.asarray(span[1:] == harvest)[None],
        "last_day": np.asarray(span[1:] >= clock.simulation_end_date)[None],
        "t_now": np.array([clock.time_step_counter], np.int64),
        "finished": np.array([clock.model_is_finished]),
        "co2": np.array([[model._param_struct.CO2.current_concentration,
                          model._param_struct.CO2.ref_concentration]]),
        "final": np.full((1, len(FINAL_COLUMNS)), np.nan),
    }
    for name in OUTPUT_TABLES:
        arrays[name] = np.asarray(getattr(model._outputs, name), float)[None, :steps]
    # the water fluxes of the last simulated day, which observations and rewards read
    t = clock.time_step_counter
    arrays["last_flux"] = (arrays["water_flux"][:, t - 1].copy() if t > 0
                           else np.zeros_like(arrays["water_flux"][:, 0]))
    return arrays


class StartStates:
    """Start states of the seasons of one site. A season's start is built once per year from a
    started model of the fork (`ditrl.crop.fork.SeasonStarts`, which also runs the first day); after
    that, starting a season means copying arrays."""

    def __init__(self, site, models=None):
        """`models(year)` gives the started model of a year; by default the site's
        `SeasonStarts`, whose first day has already run without irrigation."""
        self.site = site
        self._models = models or SeasonStarts(site)
        self._first = None
        self._setup: dict | None = None
        self._dtypes: tuple | None = None
        self._seasons: dict[int, dict[str, np.ndarray]] = {}

    def season(self, year: int) -> dict[str, np.ndarray]:
        """The start of the season of `year` (built on first use, then kept)."""
        if year not in self._seasons:
            model = self._models(year)
            if self._first is None:
                self._first = model
                self._setup = _site_setup(model)
                dzsum = model._param_struct.Soil.Profile.dzsum
                self._dtypes = (_state_dtype(model._init_cond)
                                + [("dzsum", np.float64, dzsum.shape)],
                                _crop_dtype(_crop_tuple(model), model._param_struct.Soil.Profile))
            _check(model, self._first)
            self._seasons[year] = _season_arrays(model, *self._dtypes)
        return self._seasons[year]

    def batch(self, years, record_outputs: bool = False) -> SeasonBatch:
        """A batch with one season per entry of `years`, each at its start. With `record_outputs`
        the daily output tables of every season are kept (memory grows with the batch); without,
        only the state and the final values are."""
        parts = [self.season(int(y)) for y in years]
        arrays = {key: np.concatenate([p[key] for p in parts])
                  for key in parts[0] if record_outputs or key not in OUTPUT_TABLES}
        return SeasonBatch(self._setup, arrays, record_outputs)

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
    """Seasons that run together through the compiled daily step, made by `StartStates.batch`."""

    def __init__(self, setup: dict, arrays: dict[str, np.ndarray], record_outputs: bool):
        self.prof = setup["prof"]
        self.soil = setup["soil"]
        self.field_season = setup["field_season"]
        self.field_fallow = setup["field_fallow"]
        self.irr = setup["irr"]
        self.evap_time_steps = setup["evap_time_steps"]
        self.record_outputs = record_outputs
        for key, value in arrays.items():
            setattr(self, key, value)
        # each season's static root zone (row), kept between days; its key makes a stale row
        # harmless, so a restarted season needs no reset. Next to it the buffers that drainage
        # and infiltration fill every day. One record per season, as the site's arrays: views of
        # a record's fields need no reference counting (site_record)
        n_comp = self.prof.dtype["dz"].shape[0]
        self.rz_cache = np.zeros(len(self.state), [("row", np.float64, (cache_width(n_comp),)),
                                                   ("th_new", np.float64, (n_comp,)),
                                                   ("flux_out", np.float64, (n_comp,))])
        self.rz_cache["row"] = -1.0
        if not record_outputs:  # one row per season and table, overwritten every day
            n = len(self.state)
            for name, columns in zip(OUTPUT_TABLES, OUTPUT_COLUMNS):
                setattr(self, name, np.zeros((n, 1, columns)))
            self.water_flux[:, 0] = arrays["last_flux"]

    @property
    def outputs(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in OUTPUT_TABLES}

    def advance(self, depths, days: int = 1) -> None:
        """Run `days` days of every unfinished season, with depth[b] mm on the first day."""
        _advance(self.state, self.crop, self.weather, self.in_window, self.harvest_today,
                 self.last_day, self.t_now, self.finished, np.asarray(depths, np.float64),
                 int(days), self.prof, self.soil, self.field_season, self.field_fallow, self.irr,
                 self.co2, self.evap_time_steps, self.record_outputs, self.water_storage,
                 self.water_flux, self.crop_growth, self.water_stress, self.final, self.rz_cache)

    def run_schedules(self, schedules: np.ndarray) -> None:
        """Run every season to its end, with schedules[b, t] mm on day t of the simulation (the
        fork's irrigation method 3 gives the same depths through method 5). Only without
        recorded outputs."""
        if self.record_outputs:
            raise ValueError("run_schedules keeps no daily outputs")
        _run_schedules(self.state, self.crop, self.weather, self.in_window, self.harvest_today,
                       self.last_day, self.t_now, self.finished,
                       np.ascontiguousarray(schedules, np.float64), self.prof, self.soil,
                       self.field_season, self.field_fallow, self.irr, self.co2,
                       self.evap_time_steps, self.water_storage, self.water_flux, self.crop_growth,
                       self.water_stress, self.final, self.rz_cache)

    def state_of(self, b: int) -> dict[str, np.ndarray]:
        """Every number of the state of season b, as the fork's state fields."""
        names = [n for n in self.state.dtype.names if n not in EXTRA_FIELDS]
        return {n: np.array(self.state[b][n], np.float64) for n in names}  # copies, not views
