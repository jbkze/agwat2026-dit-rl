"""Canopy cover development, compiled: a line-by-line port of `aquacrop.solution.canopy_cover`
(fork 818b781) and of its helpers `adjust_CCx`, `cc_development`, `cc_required_time` and
`update_CCx_CDC`.

The fork's helpers take the growth or decline mode as a string; here it is a flag. The soil
profile enters as the fork's named tuple, and the water stress comes from the port of the fork's
`water_stress` (ditrl.crop.processes.water_stress). Every arithmetic
operation keeps the order of the fork, and powers go through the C library's pow, as CPython's
`**` does.
"""

import numpy as np
from aquacrop.entities.soilProfile import SoilProfileNT, SoilProfileNT_spec
from ditrl.crop.processes.root_zone_water import STATIC, root_zone_dynamic, root_zone_static
from ditrl.crop.processes.water_stress import stress_constants, water_stress
from numba import b1, f8, i8, njit, types

from ditrl.crop.pyfloat import c_pow  # CPython's ** (see pyfloat)

# The fork's soil profile as numba types it at run time: contiguous arrays.
PROFILE_NT = types.NamedTuple([types.Array(t.dtype, 1, "C") for _, t in SoilProfileNT_spec],
                              SoilProfileNT)


@njit(f8(f8, f8, f8, f8, f8, b1, f8), cache=True, error_model="numpy")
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


@njit(f8(f8, f8, f8, f8, f8, b1), cache=True, error_model="numpy")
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


@njit(f8(f8, f8, f8, f8, f8, f8, f8, f8, f8), cache=True, error_model="numpy")
def adjust_ccx(cc_prev, cc0, ccx, cgc, cdc, dt, t_sum, canopy_dev_end, crop_ccx):
    """Maximum canopy cover after the growth coefficient changed under water stress."""
    t_cc_tmp = cc_required_time(cc_prev, cc0, ccx, cgc, cdc, True)
    if t_cc_tmp > 0:
        t_cc_tmp = t_cc_tmp + (canopy_dev_end - t_sum) + dt
        ccx_adj = cc_development(cc0, ccx, cgc, cdc, t_cc_tmp, True, crop_ccx)
    else:
        ccx_adj = 0.0
    return ccx_adj


@njit(types.UniTuple(f8, 2)(f8, f8, f8, f8), cache=True, error_model="numpy")
def update_ccx_cdc(cc_prev, cdc, ccx, dt):
    """Maximum canopy cover and decline coefficient after rewatering an early declining canopy."""
    ccx_adj = cc_prev / (1 - 0.05 * (np.exp(dt * ((cdc * 3.33) / (ccx + 2.29))) - 1))
    cdc_adj = cdc * ((ccx_adj + 2.29) / (ccx + 2.29))
    return ccx_adj, cdc_adj


# Argument types: the crop's parameters, the soil, the state that the fork reads, the day.
SIGNATURE = (
    i8, f8, f8, f8, f8,                     # crop: CalendarType, Emergence, Maturity, CanopyDevEnd, Senescence
    f8, f8, f8, f8,                         # crop: CC0, CCx, CGC, CDC
    f8[:], f8[:], f8, f8, f8[:], f8, f8,    # crop: p_up, p_lo, ETadj, beta, fshape_w, Zmin, Aer
    f8[:], f8[:], f8[:],                    # crop: their stress_constants
    PROFILE_NT, f8,                         # soil: profile, zTop
    f8, f8, b1, f8, b1, f8, f8,             # state: CC_NS, CC, ProtectedSeed, CCxAct, CropDead, tEarlySen, CCxW
    f8, f8[:], f8, f8, f8, f8,              # state: Zroot, th, DAP, DelayedCDs, GDDcum, DelayedGDDs
    f8, f8, f8, f8, b1,                     # state: CC0adj, CCxAct_NS, CCxW_NS, CCxEarlySen, PrematSenes
    f8, f8, f8, f8, f8,                     # state: Ksw exp, sto, sen, pol, sto_lin
    f8, f8, b1,                             # gdd, et0, growing season
    STATIC,                                 # root zone of the day (root_zone_static)
)


@njit(types.Tuple((f8, f8, f8, f8, f8, f8, f8, f8, b1, b1, b1, f8, f8, f8, f8,
                   f8, f8, f8, f8, f8))(*SIGNATURE), cache=True, error_model="numpy")
def canopy_cover(
    calendar_type, emergence, maturity, canopy_dev_end, senescence,
    crop_cc0, crop_ccx, crop_cgc, crop_cdc,
    p_up, p_lo, et_adj, crop_beta, fshape_w, crop_zmin, crop_aer,
    log_p_up, log_p_lo, exp_fshape_w,
    prof, soil_ztop,
    init_cc_ns, init_cc, init_protected_seed, init_ccx_act, init_crop_dead, init_t_early_sen,
    init_ccx_w,
    z_root, th, dap, delayed_cds, gdd_cum, delayed_gdds,
    cc0_adj, ccx_act_ns, ccx_w_ns, ccx_early_sen, premat_senes,
    ksw_exp, ksw_sto, ksw_sen, ksw_pol, ksw_sto_lin,
    gdd, et0, growing_season, rzs,
):
    """Canopy growth or decline of one day. Returns, as the fork sets them on the state:
    cc_prev, canopy_cover, canopy_cover_ns, ccx_act, ccx_act_ns, ccx_w, ccx_w_ns, cc0_adj,
    protected_seed, crop_dead, premat_senes, ccx_early_sen, t_early_sen, canopy_cover_adj,
    canopy_cover_adj_ns and the water stress coefficients exp, sto, sen, pol, sto_lin."""
    # values of the state that the fork updates in place
    cc_ns = init_cc_ns
    cc = init_cc
    protected_seed = init_protected_seed
    ccx_act = init_ccx_act
    crop_dead = init_crop_dead
    t_early_sen = init_t_early_sen
    ccx_w = init_ccx_w
    cc_adj = 0.0
    cc_adj_ns = 0.0

    cc_prev = init_cc

    if growing_season == True:  # noqa: E712
        # root zone depletion and total available water, of the root zone or of the top soil
        rzw = root_zone_dynamic(rzs, prof, th)
        dr_zt = rzw[1]
        dr_rz = rzw[2]
        taw_zt = rzw[3]
        taw_rz = rzw[4]
        if (dr_rz / taw_rz) <= (dr_zt / taw_zt):
            root_zone_depletion = dr_rz
            taw = taw_rz
        else:
            root_zone_depletion = dr_zt
            taw = taw_zt

        # water stress coefficients
        beta = True
        ksw = water_stress(p_up, p_lo, et_adj, crop_beta, fshape_w, log_p_up, log_p_lo,
                           exp_fshape_w, t_early_sen, root_zone_depletion, taw, et0, beta)
        ksw_exp = ksw[0]
        ksw_sto = ksw[1]
        ksw_sen = ksw[2]
        ksw_pol = ksw[3]
        ksw_sto_lin = ksw[4]
        stress_exp = ksw_exp
        stress_sen = ksw_sen

        # time since planting, without delays in development
        if calendar_type == 1:
            dt_cc = 1.0
            t_cc_adj = dap - delayed_cds
        else:  # calendar type 2; the fork fails on any other type
            dt_cc = gdd
            t_cc_adj = gdd_cum - delayed_gdds

        # canopy cover without water stress
        if (t_cc_adj < emergence) or (np.rint(t_cc_adj) > maturity):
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
        if (t_cc_adj < emergence) or (np.rint(t_cc_adj) > maturity):
            cc = 0.0
            cc0_adj = crop_cc0
        elif t_cc_adj < canopy_dev_end:
            if init_cc <= cc0_adj or (
                (init_protected_seed == True) and (init_cc <= (1.25 * cc0_adj))  # noqa: E712
            ):
                # the canopy is not yet bigger than at emergence
                if init_protected_seed == True:  # noqa: E712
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
            if (cc < 0.001) and (init_crop_dead == False):  # noqa: E712
                cc = 0.0
                crop_dead = True

        # early senescence under water stress
        if t_cc_adj >= emergence:
            if (t_cc_adj < senescence) or (init_t_early_sen > 0):
                if (stress_sen < 1) and (init_protected_seed == False):  # noqa: E712
                    premat_senes = True
                    if init_t_early_sen == 0:
                        ccx_early_sen = init_cc
                    t_early_sen = init_t_early_sen + dt_cc
                    beta = False
                    ksw2 = water_stress(p_up, p_lo, et_adj, crop_beta, fshape_w, log_p_up,
                                        log_p_lo, exp_fshape_w, t_early_sen, root_zone_depletion,
                                        taw, et0, beta)
                    stress_sen = ksw2[2]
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
                            * (
                                np.exp(tmp_t_cc * ((cdc_adj * 3.33) / (ccx_early_sen + 2.29)))
                                - 1
                            )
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
                    if (cc < 0.001) and (init_crop_dead == False):  # noqa: E712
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
                        if (cc < 0.001) and (init_crop_dead == False):  # noqa: E712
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
    else:
        cc = 0.0
        cc_adj = 0.0
        cc_ns = 0.0
        cc_adj_ns = 0.0
        ccx_w = 0.0
        ccx_act = 0.0
        ccx_w_ns = 0.0
        ccx_act_ns = 0.0

    return (cc_prev, cc, cc_ns, ccx_act, ccx_act_ns, ccx_w, ccx_w_ns, cc0_adj,
            protected_seed, crop_dead, premat_senes, ccx_early_sen, t_early_sen, cc_adj,
            cc_adj_ns, ksw_exp, ksw_sto, ksw_sen, ksw_pol, ksw_sto_lin)


def call_from_fork(Crop, prof, Soil_zTop, InitCond, gdd, et0, growing_season):
    """Drop-in replacement with the fork's arguments: unpacks the crop, calls the port, writes the
    results to the state and returns it. Canopy values become numpy floats and flags bools, as
    in the fork."""
    c = InitCond
    out = canopy_cover(
        Crop.CalendarType, Crop.Emergence, Crop.Maturity, Crop.CanopyDevEnd, Crop.Senescence,
        Crop.CC0, Crop.CCx, Crop.CGC, Crop.CDC,
        Crop.p_up, Crop.p_lo, Crop.ETadj, Crop.beta, Crop.fshape_w, Crop.Zmin, Crop.Aer,
        *stress_constants(Crop.p_up, Crop.p_lo, Crop.fshape_w),
        prof, Soil_zTop,
        c.canopy_cover_ns, c.canopy_cover, bool(c.protected_seed), c.ccx_act, c.crop_dead,
        c.t_early_sen, c.ccx_w,
        c.z_root, c.th, c.dap, c.delayed_cds, c.gdd_cum, c.delayed_gdds,
        c.cc0_adj, c.ccx_act_ns, c.ccx_w_ns, c.ccx_early_sen, c.premat_senes,
        c.exp, c.sto, c.sen, c.pol, c.sto_lin,
        gdd, et0, growing_season,
        root_zone_static(prof, float(c.z_root), float(Soil_zTop), float(Crop.Zmin),
                         float(Crop.Aer)))
    f = np.float64
    c.cc_prev = f(out[0])
    c.canopy_cover = f(out[1])
    c.canopy_cover_ns = f(out[2])
    c.ccx_act = f(out[3])
    c.ccx_act_ns = f(out[4])
    c.ccx_w = f(out[5])
    c.ccx_w_ns = f(out[6])
    c.cc0_adj = f(out[7])
    c.protected_seed = out[8]
    c.crop_dead = out[9]
    c.premat_senes = out[10]
    c.ccx_early_sen = f(out[11])
    c.t_early_sen = f(out[12])
    c.canopy_cover_adj = f(out[13])
    c.canopy_cover_adj_ns = f(out[14])
    c.exp, c.sto, c.sen, c.pol, c.sto_lin = out[15:]
    return c
