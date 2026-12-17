"""Canopy cover: growth, decline and early senescence of the green canopy, with and without
water stress. A port of `aquacrop.solution.canopy_cover` for a crop calendar in days, and of its
helpers `adjust_CCx`, `cc_development`, `cc_required_time` and `update_CCx_CDC`.

The fork's helpers take the growth or decline mode as a string; here it is a flag. Every
arithmetic operation keeps the order of the fork, and powers go through the C library's pow, as
CPython's `**` does.
"""

import numpy as np
from numba import njit

from ditrl.crop.processes.root_zone import root_zone_water, stress_depletion
from ditrl.crop.processes.water_stress import water_stress
from ditrl.crop.pyfloat import c_pow


@njit(cache=True, error_model="numpy")
def cc_development(cc0, ccx, cgc, cdc, dt, growth, ccx0):
    """Canopy cover at the end of the day, in growth (`growth` true) or in decline."""
    if growth:
        canopy_cover = cc0 * np.exp(cgc * dt)
        if canopy_cover > (ccx / 2):
            canopy_cover = ccx - 0.25 * (ccx / cc0) * ccx * np.exp(-cgc * dt)
        if canopy_cover > ccx:
            canopy_cover = ccx
    else:
        if ccx < 0.001:
            canopy_cover = 0.0
        else:
            canopy_cover = ccx * (
                1
                - 0.05
                * (np.exp(dt * cdc * 3.33 * ((ccx + 2.29) / (ccx0 + 2.29)) / (ccx + 2.29)) - 1)
            )
    if canopy_cover > 1:
        canopy_cover = 1.0
    elif canopy_cover < 0:
        canopy_cover = 0.0
    return canopy_cover


@njit(cache=True, error_model="numpy")
def cc_required_time(cc_prev, cc0, ccx, cgc, cdc, by_cgc):
    """Time needed to reach the canopy cover of the previous day with the growth coefficient
    (`by_cgc` true) or with the decline coefficient."""
    if by_cgc:
        if cc_prev <= (ccx / 2):
            cgcx = np.log(cc_prev / cc0)
        else:
            cgcx = np.log((0.25 * ccx * ccx / cc0) / (ccx - cc_prev))
        t_req = cgcx / cgc
    else:
        t_req = (np.log(1 + (1 - cc_prev / ccx) / 0.05)) / (cdc / ccx)
    return t_req


@njit(cache=True, error_model="numpy")
def adjust_ccx(cc_prev, cc0, ccx, cgc, cdc, dt, t_sum, canopy_dev_end, crop_ccx):
    """Maximum canopy cover after the growth coefficient changed under water stress."""
    t_cc_tmp = cc_required_time(cc_prev, cc0, ccx, cgc, cdc, True)
    if t_cc_tmp > 0:
        t_cc_tmp = t_cc_tmp + (canopy_dev_end - t_sum) + dt
        ccx_adj = cc_development(cc0, ccx, cgc, cdc, t_cc_tmp, True, crop_ccx)
    else:
        ccx_adj = 0.0
    return ccx_adj


@njit(cache=True, error_model="numpy")
def update_ccx_cdc(cc_prev, cdc, ccx, dt):
    """Maximum canopy cover and decline coefficient after rewatering an early declining canopy."""
    ccx_adj = cc_prev / (1 - 0.05 * (np.exp(dt * ((cdc * 3.33) / (ccx + 2.29))) - 1))
    cdc_adj = cdc * ((ccx_adj + 2.29) / (ccx + 2.29))
    return ccx_adj, cdc_adj


@njit(cache=True, error_model="numpy")
def canopy_cover(s, c, soil, rz, et0, growing_season):
    """Canopy growth or decline of one day, into the state: the canopy cover with and without
    water stress and the values that follow them, the flags of seed protection, crop death and
    premature senescence, and the water stress coefficients."""
    # the state at the start of the day; the fork updates a copy of it
    init_cc_ns = s.canopy_cover_ns
    init_cc = s.canopy_cover
    init_protected_seed = s.protected_seed
    init_ccx_act = s.ccx_act
    init_crop_dead = s.crop_dead
    init_t_early_sen = s.t_early_sen
    init_ccx_w = s.ccx_w
    cc_ns = init_cc_ns
    cc = init_cc
    protected_seed = init_protected_seed
    ccx_act = init_ccx_act
    crop_dead = init_crop_dead
    t_early_sen = init_t_early_sen
    ccx_w = init_ccx_w
    cc0_adj = s.cc0_adj
    ccx_act_ns = s.ccx_act_ns
    ccx_w_ns = s.ccx_w_ns
    ccx_early_sen = s.ccx_early_sen
    premat_senes = s.premat_senes
    s.cc_prev = init_cc

    if not growing_season:
        s.canopy_cover = 0.0
        s.canopy_cover_adj = 0.0
        s.canopy_cover_ns = 0.0
        s.canopy_cover_adj_ns = 0.0
        s.ccx_w = 0.0
        s.ccx_act = 0.0
        s.ccx_w_ns = 0.0
        s.ccx_act_ns = 0.0
        return

    crop_cc0 = c.CC0
    crop_ccx = c.CCx
    crop_cgc = c.CGC
    crop_cdc = c.CDC
    emergence = c.Emergence
    canopy_dev_end = c.CanopyDevEnd
    senescence = c.Senescence

    # water stress coefficients
    _, _, dr, dr_top = root_zone_water(rz, soil.dz, s.th)
    root_zone_depletion, taw = stress_depletion(rz, dr, dr_top)
    ksw_exp, ksw_sto, ksw_sen, ksw_pol, ksw_sto_lin = water_stress(
        c, t_early_sen, root_zone_depletion, taw, et0, True)
    stress_exp = ksw_exp
    stress_sen = ksw_sen

    # time since planting without delays in development, in days of one day each
    dt_cc = 1.0
    t_cc_adj = float(s.dap - s.delayed_cds)

    # canopy cover without water stress
    if (t_cc_adj < emergence) or (np.rint(t_cc_adj) > c.Maturity):
        cc_ns = 0.0
    elif t_cc_adj < canopy_dev_end:
        if init_cc_ns <= crop_cc0:
            cc_ns = crop_cc0 * np.exp(crop_cgc * dt_cc)
        else:
            tmp_t_cc = t_cc_adj - emergence
            cc_ns = cc_development(crop_cc0, 0.98 * crop_ccx, crop_cgc, crop_cdc, tmp_t_cc,
                                   True, crop_ccx)
        ccx_act_ns = cc_ns
    elif t_cc_adj > canopy_dev_end:
        ccx_w_ns = ccx_act_ns
        if t_cc_adj < senescence:
            cc_ns = init_cc_ns
            ccx_act_ns = cc_ns
        else:
            tmp_t_cc = t_cc_adj - senescence
            cc_ns = cc_development(crop_cc0, ccx_act_ns, crop_cgc, crop_cdc, tmp_t_cc,
                                   False, ccx_act_ns)

    # canopy cover with water stress
    if (t_cc_adj < emergence) or (np.rint(t_cc_adj) > c.Maturity):
        cc = 0.0
        cc0_adj = crop_cc0
    elif t_cc_adj < canopy_dev_end:
        if init_cc <= cc0_adj or (init_protected_seed and (init_cc <= (1.25 * cc0_adj))):
            # the canopy is not yet bigger than at emergence
            if init_protected_seed:
                tmp_t_cc = t_cc_adj - emergence
                cc = cc_development(crop_cc0, crop_ccx, crop_cgc, crop_cdc, tmp_t_cc, True,
                                    crop_ccx)
                if cc > (1.25 * cc0_adj):
                    protected_seed = False
            else:
                cc = cc0_adj * np.exp(crop_cgc * dt_cc)
        else:
            if init_cc < (0.9799 * crop_ccx):
                cgc_adj = crop_cgc * stress_exp
                if cgc_adj > 0:
                    ccx_adj = adjust_ccx(init_cc, cc0_adj, crop_ccx, cgc_adj, crop_cdc,
                                         dt_cc, t_cc_adj, canopy_dev_end, crop_ccx)
                    if ccx_adj < 0:
                        cc = init_cc
                    elif abs(init_cc - (0.9799 * crop_ccx)) < 0.001:
                        tmp_t_cc = t_cc_adj - emergence
                        cc = cc_development(crop_cc0, crop_ccx, crop_cgc, crop_cdc, tmp_t_cc,
                                            True, crop_ccx)
                    else:
                        t_req = cc_required_time(init_cc, cc0_adj, ccx_adj, cgc_adj,
                                                 crop_cdc, True)
                        if t_req > 0:
                            tmp_t_cc = t_req + dt_cc
                            cc = cc_development(cc0_adj, ccx_adj, cgc_adj, crop_cdc,
                                                tmp_t_cc, True, crop_ccx)
                        else:
                            cc = init_cc
                else:
                    # no growth under severe water stress
                    cc = init_cc
                    if cc > cc0_adj:
                        cc0_adj = crop_cc0
                    else:
                        cc0_adj = cc
            else:
                # near the maximum, the canopy follows the curve without stress
                tmp_t_cc = t_cc_adj - emergence
                cc = cc_development(crop_cc0, crop_ccx, crop_cgc, crop_cdc, tmp_t_cc, True,
                                    crop_ccx)
                cc0_adj = crop_cc0
        if cc > init_ccx_act:
            ccx_act = cc
    elif t_cc_adj > canopy_dev_end:
        if t_cc_adj < senescence:
            cc = init_cc
            if cc > init_ccx_act:
                ccx_act = cc
        else:
            cdc_adj = crop_cdc * ((ccx_act + 2.29) / (crop_ccx + 2.29))
            tmp_t_cc = t_cc_adj - senescence
            cc = cc_development(cc0_adj, ccx_act, crop_cgc, cdc_adj, tmp_t_cc, False, ccx_act)
        if (cc < 0.001) and not init_crop_dead:
            cc = 0.0
            crop_dead = True

    # early senescence under water stress
    if t_cc_adj >= emergence:
        if (t_cc_adj < senescence) or (init_t_early_sen > 0):
            if (stress_sen < 1) and not init_protected_seed:
                premat_senes = True
                if init_t_early_sen == 0:
                    ccx_early_sen = init_cc
                t_early_sen = init_t_early_sen + dt_cc
                stress_sen = water_stress(c, t_early_sen, root_zone_depletion, taw, et0,
                                          False)[2]
                if stress_sen > 0.99999:
                    cdc_adj = 0.0001
                else:
                    cdc_adj = (1 - c_pow(stress_sen, 8.0)) * crop_cdc
                if ccx_early_sen < 0.001:
                    cc_sen = 0.0
                else:
                    t_req = (np.log(1 + (1 - init_cc / ccx_early_sen) / 0.05)) / (
                        (cdc_adj * 3.33) / (ccx_early_sen + 2.29)
                    )
                    tmp_t_cc = t_req + dt_cc
                    cc_sen = ccx_early_sen * (
                        1
                        - 0.05
                        * (np.exp(tmp_t_cc * ((cdc_adj * 3.33) / (ccx_early_sen + 2.29))) - 1)
                    )
                    if cc_sen < 0:
                        cc_sen = 0.0
                if t_cc_adj < senescence:
                    if cc_sen > crop_ccx:
                        cc_sen = crop_ccx
                    cc = cc_sen
                    if cc > init_cc:
                        cc = init_cc
                    ccx_act = cc
                    if cc < crop_cc0:
                        cc0_adj = cc
                    else:
                        cc0_adj = crop_cc0
                else:
                    if cc_sen < cc:
                        cc = cc_sen
                if (cc < 0.001) and not init_crop_dead:
                    cc = 0.0
                    crop_dead = True
            else:
                premat_senes = False
                # rewatering late in the season after early senescence
                if (t_cc_adj > senescence) and (init_t_early_sen > 0):
                    tmp_t_cc = t_cc_adj - dt_cc - senescence
                    ccx_adj, cdc_adj = update_ccx_cdc(init_cc, crop_cdc, crop_ccx, tmp_t_cc)
                    ccx_act = ccx_adj
                    tmp_t_cc = t_cc_adj - senescence
                    cc = cc_development(cc0_adj, ccx_adj, crop_cgc, cdc_adj, tmp_t_cc, False,
                                        ccx_adj)
                    if (cc < 0.001) and not init_crop_dead:
                        cc = 0.0
                        crop_dead = True
                t_early_sen = 0.0
            if cc > init_ccx_w:
                ccx_w = cc

    # the canopy without stress is never smaller than the one with stress
    if cc_ns < cc:
        cc_ns = cc
        if t_cc_adj < canopy_dev_end:
            ccx_act_ns = cc_ns

    # canopy cover adjusted for micro-advective effects
    cc_adj = (1.72 * cc) - c_pow(cc, 2.0) + (0.3 * c_pow(cc, 3.0))
    if cc_ns == cc and cc != 0.0:  # the same bits (a zero may carry either sign)
        cc_adj_ns = cc_adj
    else:
        cc_adj_ns = (1.72 * cc_ns) - c_pow(cc_ns, 2.0) + (0.3 * c_pow(cc_ns, 3.0))

    s.canopy_cover = cc
    s.canopy_cover_ns = cc_ns
    s.ccx_act = ccx_act
    s.ccx_act_ns = ccx_act_ns
    s.ccx_w = ccx_w
    s.ccx_w_ns = ccx_w_ns
    s.cc0_adj = cc0_adj
    s.protected_seed = protected_seed
    s.crop_dead = crop_dead
    s.premat_senes = premat_senes
    s.ccx_early_sen = ccx_early_sen
    s.t_early_sen = t_early_sen
    s.canopy_cover_adj = cc_adj
    s.canopy_cover_adj_ns = cc_adj_ns
    s.exp = ksw_exp
    s.sto = ksw_sto
    s.sen = ksw_sen
    s.pol = ksw_pol
    s.sto_lin = ksw_sto_lin
