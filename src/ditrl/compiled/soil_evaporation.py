"""Daily soil evaporation, compiled: a line-by-line port of `aquacrop.solution.soil_evaporation`
(fork 818b781) and of the helper `evap_layer_water_content` it calls.

The soil profile comes as six plain arrays per compartment instead of the fork's named tuple, so
that the function can later run inside one compiled daily step over many seasons. Every
arithmetic operation keeps the order of the fork, because the results must match it bit for bit.
"""

import numpy as np
from numba import b1, f8, i8, njit

from ditrl.compiled.fastpow import pow64  # CPython's ** (see fastpow)
from ditrl.compiled.pyfloat import round_digits  # CPython's round (see pyfloat)

PROFILE = f8[:]  # one value per soil compartment

EVAP_LAYER_SIGNATURE = (f8[:], f8, PROFILE, PROFILE, PROFILE, PROFILE, PROFILE, PROFILE)


@njit(EVAP_LAYER_SIGNATURE, cache=True)
def evap_layer_water_content(th, evap_z, dz, dzsum, th_s, th_fc, th_wp, th_dry):
    """Water storage (mm) of the evaporation layer at saturation, field capacity, wilting point,
    air dry and at the current water content `th`."""
    comp_sto = 1
    for ii in range(dzsum.shape[0]):
        if dzsum[ii] < evap_z:
            comp_sto += 1
    w_sat = 0.0
    w_fc = 0.0
    w_wp = 0.0
    w_dry = 0.0
    w_act = 0.0
    for ii in range(comp_sto):
        if dzsum[ii] > evap_z:
            factor = 1 - ((dzsum[ii] - evap_z) / dz[ii])
        else:
            factor = 1.0
        w_act += factor * 1000 * th[ii] * dz[ii]
        w_sat += factor * 1000 * th_s[ii] * dz[ii]
        w_fc += factor * 1000 * th_fc[ii] * dz[ii]
        w_wp += factor * 1000 * th_wp[ii] * dz[ii]
        w_dry += factor * 1000 * th_dry[ii] * dz[ii]
    if w_act < 0:
        w_act = 0.0
    return w_sat, w_fc, w_wp, w_dry, w_act


@njit(cache=True, inline="always")
def _evap_layer(th, evap_z, dz, dzsum, th_s, th_fc, th_wp, th_dry, n_full,
                w_sat_full, w_fc_full, w_wp_full, w_dry_full, w_act_full):
    """evap_layer_water_content, from the sums over the first `n_full` compartments, which lie
    above `evap_z` and so enter with the factor 1. Returns the count and the sums advanced to
    `evap_z`, then the five water storages.

    The sums run over the compartments in the order of evap_layer_water_content and the last,
    partly filled compartment is added last, so the results are the same bits. `dzsum` grows with
    depth, so the compartments above `evap_z` are the first ones, and a deeper `evap_z` only adds
    compartments to the sums."""
    while n_full < dzsum.shape[0] and dzsum[n_full] < evap_z:
        w_act_full += 1.0 * 1000 * th[n_full] * dz[n_full]
        w_sat_full += 1.0 * 1000 * th_s[n_full] * dz[n_full]
        w_fc_full += 1.0 * 1000 * th_fc[n_full] * dz[n_full]
        w_wp_full += 1.0 * 1000 * th_wp[n_full] * dz[n_full]
        w_dry_full += 1.0 * 1000 * th_dry[n_full] * dz[n_full]
        n_full += 1
    ii = n_full
    if dzsum[ii] > evap_z:
        factor = 1 - ((dzsum[ii] - evap_z) / dz[ii])
    else:
        factor = 1.0
    w_act = w_act_full + factor * 1000 * th[ii] * dz[ii]
    w_sat = w_sat_full + factor * 1000 * th_s[ii] * dz[ii]
    w_fc = w_fc_full + factor * 1000 * th_fc[ii] * dz[ii]
    w_wp = w_wp_full + factor * 1000 * th_wp[ii] * dz[ii]
    w_dry = w_dry_full + factor * 1000 * th_dry[ii] * dz[ii]
    if w_act < 0:
        w_act = 0.0
    return (n_full, w_sat_full, w_fc_full, w_wp_full, w_dry_full, w_act_full,
            w_sat, w_fc, w_wp, w_dry, w_act)


# Argument types in the order of the fork's function, with the profile replaced by six arrays.
SIGNATURE = (
    i8, i8, i8,                                          # clock: evap time steps, off season, counter
    PROFILE, PROFILE, PROFILE, PROFILE, PROFILE, PROFILE,  # dz, dzsum, th_s, th_fc, th_wp, th_dry
    f8, f8, f8, f8, f8, f8, f8,                          # soil: EvapZmin .. fevap
    i8, f8,                                              # crop: calendar type, senescence
    i8, f8,                                              # irrigation: method, wetted surface
    b1, f8, f8,                                          # field: mulches, fMulch, MulchPct
    i8, f8, f8, f8, f8[:],                               # state: DAP, Wsurf, EvapZ, Stage2, th
    f8, f8, f8, f8, f8, f8, f8,                          # state: DelayedCDs .. CC
    b1, f8, f8, f8,                                      # state: PrematSenes .. Epot
    f8, f8, f8, f8, b1,                                  # et0, infiltration, rain, irrigation, season
)


@njit(SIGNATURE, cache=True)
def soil_evaporation(
    evap_time_steps, sim_off_season, time_step_counter,
    dz, dzsum, th_s, th_fc, th_wp, th_dry,
    evap_z_min, evap_z_max, rew, kex, fwcc, fwrel_exp, fevap,
    calendar_type, senescence,
    irr_method, wet_surf,
    mulches, f_mulch, mulch_pct,
    dap, w_surf, evap_z, stage2, th,
    delayed_cds, gdd_cum, delayed_gdds, ccx_w, cc_adj, ccx_act, cc,
    premat_senes, surface_storage, w_stage2, e_pot,
    et0, infl, rain, irr, growing_season,
):
    """Soil evaporation of one day. Updates `th` in place and returns the same values as the fork:
    Epot, th, Stage2, Wstage2, Wsurf, SurfaceStorage, EvapZ, EsAct, EsPot."""
    # Prepare stage 2 evaporation on the first day of the simulation or of the season
    if (time_step_counter == 0) or ((dap == 1) and (sim_off_season == False)):  # noqa: E712
        w_surf = 0.0
        evap_z = evap_z_min
        stage2 = 1.0
        w_sat, w_fc, w_wp, w_dry, w_act = evap_layer_water_content(
            th, evap_z, dz, dzsum, th_s, th_fc, th_wp, th_dry)
        w_stage2 = round_digits((w_act - (w_fc - rew)) / (w_sat - (w_fc - rew)), 2)
        if w_stage2 < 0:
            w_stage2 = 0.0

    # Stage 1: infiltration refills the surface evaporation layer
    if (rain > 0) or ((irr > 0) and (irr_method != 4)):
        if infl > 0:
            w_surf = infl
            if w_surf > rew:
                w_surf = rew
            w_stage2 = 0.0
            evap_z = evap_z_min
            stage2 = 0.0

    # Potential soil evaporation (mm/day)
    if growing_season == True:  # noqa: E712
        if calendar_type == 1:
            t_adj = dap - delayed_cds
        else:
            t_adj = gdd_cum - delayed_gdds
        es_pot_max = kex * et0 * (1 - ccx_w * (fwcc / 100))
        es_pot = kex * (1 - cc_adj) * et0
        # withered canopy
        if (t_adj > senescence) and (ccx_act > 0):
            if cc > (ccx_act / 2):
                if cc > ccx_act:
                    mult = 0.0
                else:
                    mult = (ccx_act - cc) / (ccx_act / 2)
            else:
                mult = 1.0
            es_pot = es_pot * (1 - ccx_act * (fwcc / 100) * mult)
            ccx_act_adj = (1.72 * ccx_act) - pow64(ccx_act, 2.0) + 0.3 * pow64(ccx_act, 3.0)
            es_pot_min = kex * (1 - ccx_act_adj) * et0
            if es_pot_min < 0:
                es_pot_min = 0.0
            if es_pot < es_pot_min:
                es_pot = es_pot_min
            elif es_pot > es_pot_max:
                es_pot = es_pot_max
        if premat_senes == True:  # noqa: E712
            if es_pot > es_pot_max:
                es_pot = es_pot_max
    else:
        es_pot = kex * et0

    # Mulches, unless the surface is flooded
    if surface_storage < 0.000001:
        if not mulches:
            es_pot_mul = es_pot
        else:
            es_pot_mul = es_pot * (1 - f_mulch * (mulch_pct / 100))
    else:
        es_pot_mul = es_pot

    # Partial surface wetting by irrigation
    if (irr > 0) and (irr_method != 4):
        if (rain > 1) or (surface_storage > 0):
            es_pot_irr = es_pot
        else:
            es_pot_irr = es_pot * (wet_surf / 100)
    else:
        es_pot_irr = es_pot

    es_pot = min(es_pot_irr, es_pot_mul)

    # Surface storage evaporates first
    es_act = 0.0
    if surface_storage > 0:
        if surface_storage > es_pot:
            es_act = es_pot
            surface_storage = surface_storage - es_act
        else:
            es_act = surface_storage
            surface_storage = 0.0
            w_surf = rew
            w_stage2 = 0.0
            evap_z = evap_z_min
            stage2 = 0.0

    # Stage 1 evaporation, limited by the water in the surface layer
    to_extract = es_pot - es_act
    extract_pot_stg1 = min(to_extract, w_surf)
    if extract_pot_stg1 > 0:
        comp_sto = 1
        for ii in range(dzsum.shape[0]):
            if dzsum[ii] < evap_z_min:
                comp_sto += 1
        comp = -1
        while (extract_pot_stg1 > 0) and (comp < comp_sto):
            comp = comp + 1
            if dzsum[comp] > evap_z_min:
                factor = 1 - ((dzsum[comp] - evap_z_min) / dz[comp])
            else:
                factor = 1.0
            w_dry_comp = 1000 * th_dry[comp] * dz[comp]
            w = 1000 * th[comp] * dz[comp]
            av_w = (w - w_dry_comp) * factor
            if av_w < 0:
                av_w = 0.0
            if av_w >= extract_pot_stg1:
                es_act = es_act + extract_pot_stg1
                w = w - extract_pot_stg1
                to_extract = to_extract - extract_pot_stg1
                extract_pot_stg1 = 0.0
            else:
                es_act = es_act + av_w
                extract_pot_stg1 = extract_pot_stg1 - av_w
                to_extract = to_extract - av_w
                w = w - av_w
            th[comp] = w / (1000 * dz[comp])

        w_surf = w_surf - es_act
        if (w_surf < 0) or (extract_pot_stg1 > 0.0001):
            w_surf = 0.0

        # surface layer depleted: prepare stage 2
        if w_surf < 0.0001:
            w_sat, w_fc, w_wp, w_dry, w_act = evap_layer_water_content(
                th, evap_z, dz, dzsum, th_s, th_fc, th_wp, th_dry)
            w_stage2 = round_digits((w_act - (w_fc - rew)) / (w_sat - (w_fc - rew)), 2)
            if w_stage2 < 0:
                w_stage2 = 0.0

    # Stage 2 evaporation in sub-daily steps, with an evaporation layer that may deepen. The
    # layer only deepens here, so its sums over full compartments carry over (see _evap_layer).
    if to_extract > 0:
        stage2 = 1.0
        edt = to_extract / evap_time_steps
        exp_fevap = np.exp(fevap) - 1  # the same in every sub-step
        n_full = 0
        w_sat_full = 0.0
        w_fc_full = 0.0
        w_wp_full = 0.0
        w_dry_full = 0.0
        for _ in range(evap_time_steps):
            w_act_full = 0.0  # th changed in the previous sub-step
            for ii in range(n_full):
                w_act_full += 1.0 * 1000 * th[ii] * dz[ii]
            (n_full, w_sat_full, w_fc_full, w_wp_full, w_dry_full, w_act_full,
             w_sat, w_fc, w_wp, w_dry, w_act) = _evap_layer(
                th, evap_z, dz, dzsum, th_s, th_fc, th_wp, th_dry, n_full,
                w_sat_full, w_fc_full, w_wp_full, w_dry_full, w_act_full)
            w_upper = w_stage2 * (w_sat - (w_fc - rew)) + (w_fc - rew)
            w_lower = w_dry
            w_rel = (w_act - w_lower) / (w_upper - w_lower)
            if evap_z_max > evap_z_min:
                w_check = fwrel_exp * ((evap_z_max - evap_z) / (evap_z_max - evap_z_min))
                while (w_rel < w_check) and (evap_z < evap_z_max):
                    evap_z = evap_z + 0.001  # deepen by 1 mm
                    (n_full, w_sat_full, w_fc_full, w_wp_full, w_dry_full, w_act_full,
                     w_sat, w_fc, w_wp, w_dry, w_act) = _evap_layer(
                        th, evap_z, dz, dzsum, th_s, th_fc, th_wp, th_dry, n_full,
                        w_sat_full, w_fc_full, w_wp_full, w_dry_full, w_act_full)
                    w_upper = w_stage2 * (w_sat - (w_fc - rew)) + (w_fc - rew)
                    w_lower = w_dry
                    w_rel = (w_act - w_lower) / (w_upper - w_lower)
                    w_check = fwrel_exp * ((evap_z_max - evap_z) / (evap_z_max - evap_z_min))

            kr = (np.exp(fevap * w_rel) - 1) / exp_fevap
            if kr > 1:
                kr = 1.0
            to_extract_stg2 = kr * edt

            comp_sto = n_full + 1  # compartments with dzsum < evap_z, plus one
            comp = -1
            while (to_extract_stg2 > 0) and (comp < comp_sto):
                comp = comp + 1
                if dzsum[comp] > evap_z:
                    factor = 1 - ((dzsum[comp] - evap_z) / dz[comp])
                else:
                    factor = 1.0
                w_dry_comp = 1000 * th_dry[comp] * dz[comp]
                w = 1000 * th[comp] * dz[comp]
                av_w = (w - w_dry_comp) * factor
                if av_w >= to_extract_stg2:
                    es_act = es_act + to_extract_stg2
                    w = w - to_extract_stg2
                    to_extract = to_extract - to_extract_stg2
                    to_extract_stg2 = 0.0
                else:
                    es_act = es_act + av_w
                    w = w - av_w
                    to_extract_stg2 = to_extract_stg2 - av_w
                    to_extract = to_extract - av_w
                th[comp] = w / (1000 * dz[comp])

    # potential evaporation, kept for the irrigation calculations of the next day
    e_pot = es_pot
    return e_pot, th, stage2, w_stage2, w_surf, surface_storage, evap_z, es_act, es_pot


def call_from_fork(evap_time_steps, sim_off_season, time_step_counter, prof, *rest):
    """Drop-in replacement with the fork's arguments: unpacks the profile, calls the port and
    returns the stage-2 flag as a bool, as the fork does."""
    out = soil_evaporation(evap_time_steps, sim_off_season, time_step_counter,
                           prof.dz, prof.dzsum, prof.th_s, prof.th_fc, prof.th_wp, prof.th_dry,
                           *rest)
    return out[0], out[1], bool(out[2]), *out[3:]
