"""Soil evaporation: stage 1 from the wet surface layer, then stage 2 in sub-daily steps from an
evaporation layer that may deepen as it dries. A port of `aquacrop.solution.soil_evaporation` and
of its helper `evap_layer_water_content`, for a crop calendar in days, a field without mulches and
without water on the surface.
"""

import numpy as np
from numba import njit

from ditrl.crop.pyfloat import c_pow, round_digits  # CPython's round and ** (see pyfloat)


@njit(cache=True)
def _stage2_wetness(th, evap_z, dz, dzsum, th_s, th_fc, th_dry, rew):
    """Relative water content of the evaporation layer down to `evap_z` at the start of stage 2,
    from the fork's evap_layer_water_content (the water at the wilting point is not needed)."""
    n = 1
    for ii in range(dzsum.shape[0]):
        if dzsum[ii] < evap_z:
            n += 1
    w_sat = 0.0
    w_fc = 0.0
    w_dry = 0.0
    w_act = 0.0
    for ii in range(n):
        if dzsum[ii] > evap_z:
            factor = 1 - ((dzsum[ii] - evap_z) / dz[ii])
        else:
            factor = 1.0
        w_act += factor * 1000 * th[ii] * dz[ii]
        w_sat += factor * 1000 * th_s[ii] * dz[ii]
        w_fc += factor * 1000 * th_fc[ii] * dz[ii]
        w_dry += factor * 1000 * th_dry[ii] * dz[ii]
    if w_act < 0:
        w_act = 0.0
    w_stage2 = round_digits((w_act - (w_fc - rew)) / (w_sat - (w_fc - rew)), 2)
    if w_stage2 < 0:
        w_stage2 = 0.0
    return w_stage2


@njit(cache=True, inline="always")
def _evap_layer(th, evap_z, dz, dzsum, th_s, th_fc, th_dry, n_full,
                w_sat_full, w_fc_full, w_dry_full, w_act_full):
    """evap_layer_water_content without the water at the wilting point, which stage 2 does not
    use, from the sums over the first `n_full` compartments, which lie above `evap_z` and so enter
    with the factor 1. Returns the count and the sums advanced to `evap_z`, then the four water
    storages.

    The sums run over the compartments in the order of evap_layer_water_content and the last,
    partly filled compartment is added last, so the results are the same bits. `dzsum` grows with
    depth, so the compartments above `evap_z` are the first ones, and a deeper `evap_z` only adds
    compartments to the sums."""
    while n_full < dzsum.shape[0] and dzsum[n_full] < evap_z:
        w_act_full += 1.0 * 1000 * th[n_full] * dz[n_full]
        w_sat_full += 1.0 * 1000 * th_s[n_full] * dz[n_full]
        w_fc_full += 1.0 * 1000 * th_fc[n_full] * dz[n_full]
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
    w_dry = w_dry_full + factor * 1000 * th_dry[ii] * dz[ii]
    if w_act < 0:
        w_act = 0.0
    return (n_full, w_sat_full, w_fc_full, w_dry_full, w_act_full, w_sat, w_fc, w_dry, w_act)


@njit(cache=True)
def soil_evaporation(s, c, soil, et0, infl, rain, irr, growing_season):
    """Soil evaporation of one day. Changes the water contents and the evaporation stage of the
    state and returns the actual and the potential evaporation (mm)."""
    th, dzsum = s.th, s.dzsum
    dz, th_s, th_fc, th_dry = soil.dz, soil.th_s, soil.th_fc, soil.th_dry
    rew, kex, fwcc = soil.rew, soil.kex, soil.fwcc
    evap_z_min, evap_z_max = soil.evap_z_min, soil.evap_z_max
    w_surf = s.w_surf
    evap_z = s.evap_z
    stage2 = s.stage2
    w_stage2 = s.w_stage_2

    # stage 2 prepared on the first day of the simulation or of the season
    if (s.time_step_counter == 0) or (s.dap == 1):
        w_surf = 0.0
        evap_z = evap_z_min
        stage2 = True
        w_stage2 = _stage2_wetness(th, evap_z, dz, dzsum, th_s, th_fc, th_dry, rew)

    # stage 1: infiltration refills the surface evaporation layer
    if (rain > 0) or (irr > 0):
        if infl > 0:
            w_surf = infl
            if w_surf > rew:
                w_surf = rew
            w_stage2 = 0.0
            evap_z = evap_z_min
            stage2 = False

    # potential soil evaporation (mm/day)
    if growing_season:
        t_adj = s.dap - s.delayed_cds
        ccx_act = s.ccx_act
        es_pot_max = kex * et0 * (1 - s.ccx_w * (fwcc / 100))
        es_pot = kex * (1 - s.canopy_cover_adj) * et0
        # withered canopy
        if (t_adj > c.Senescence) and (ccx_act > 0):
            cc = s.canopy_cover
            if cc > (ccx_act / 2):
                if cc > ccx_act:
                    mult = 0.0
                else:
                    mult = (ccx_act - cc) / (ccx_act / 2)
            else:
                mult = 1.0
            es_pot = es_pot * (1 - ccx_act * (fwcc / 100) * mult)
            ccx_act_adj = (1.72 * ccx_act) - c_pow(ccx_act, 2.0) + 0.3 * c_pow(ccx_act, 3.0)
            es_pot_min = kex * (1 - ccx_act_adj) * et0
            if es_pot_min < 0:
                es_pot_min = 0.0
            if es_pot < es_pot_min:
                es_pot = es_pot_min
            elif es_pot > es_pot_max:
                es_pot = es_pot_max
        if s.premat_senes:
            if es_pot > es_pot_max:
                es_pot = es_pot_max
    else:
        es_pot = kex * et0

    # irrigation wets only part of the surface, unless it rains
    if (irr > 0) and not (rain > 1):
        es_pot = min(es_pot * (soil.wet_surf / 100), es_pot)

    # stage 1 evaporation, limited by the water in the surface layer
    es_act = 0.0
    to_extract = es_pot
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
            w_stage2 = _stage2_wetness(th, evap_z, dz, dzsum, th_s, th_fc, th_dry, rew)

    # Stage 2 evaporation in sub-daily steps, with an evaporation layer that may deepen. The
    # layer only deepens here, so its sums over full compartments carry over (see _evap_layer).
    if to_extract > 0:
        stage2 = True
        evap_time_steps = soil.evap_time_steps
        edt = to_extract / evap_time_steps
        f_evap = soil.f_evap
        exp_fevap = np.exp(f_evap) - 1  # the same in every sub-step
        f_wrel_exp = soil.f_wrel_exp
        n_full = 0
        w_sat_full = 0.0
        w_fc_full = 0.0
        w_dry_full = 0.0
        for _ in range(evap_time_steps):
            w_act_full = 0.0  # th changed in the previous sub-step
            for ii in range(n_full):
                w_act_full += 1.0 * 1000 * th[ii] * dz[ii]
            (n_full, w_sat_full, w_fc_full, w_dry_full, w_act_full,
             w_sat, w_fc, w_dry, w_act) = _evap_layer(
                th, evap_z, dz, dzsum, th_s, th_fc, th_dry, n_full,
                w_sat_full, w_fc_full, w_dry_full, w_act_full)
            w_upper = w_stage2 * (w_sat - (w_fc - rew)) + (w_fc - rew)
            w_lower = w_dry
            w_rel = (w_act - w_lower) / (w_upper - w_lower)
            if evap_z_max > evap_z_min:
                w_check = f_wrel_exp * ((evap_z_max - evap_z) / (evap_z_max - evap_z_min))
                while (w_rel < w_check) and (evap_z < evap_z_max):
                    evap_z = evap_z + 0.001  # deepen by 1 mm
                    (n_full, w_sat_full, w_fc_full, w_dry_full, w_act_full,
                     w_sat, w_fc, w_dry, w_act) = _evap_layer(
                        th, evap_z, dz, dzsum, th_s, th_fc, th_dry, n_full,
                        w_sat_full, w_fc_full, w_dry_full, w_act_full)
                    w_upper = w_stage2 * (w_sat - (w_fc - rew)) + (w_fc - rew)
                    w_lower = w_dry
                    w_rel = (w_act - w_lower) / (w_upper - w_lower)
                    w_check = f_wrel_exp * ((evap_z_max - evap_z) / (evap_z_max - evap_z_min))

            kr = (np.exp(f_evap * w_rel) - 1) / exp_fevap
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

    # the potential evaporation is kept for the irrigation of the next day
    s.e_pot = es_pot
    s.stage2 = stage2
    s.w_stage_2 = w_stage2
    s.w_surf = w_surf
    s.evap_z = evap_z
    return es_act, es_pot
