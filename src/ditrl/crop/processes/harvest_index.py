"""Daily build-up of the harvest index, compiled: a line-by-line port of
`aquacrop.solution.harvest_index` (fork 818b781) and of the helpers it calls,
`temperature_stress`, `HIadj_pre_anthesis`, `HIadj_pollination` and `HIadj_post_anthesis`.

The soil profile enters as the fork's named tuple, because the fork's compiled `root_zone_water`
takes it that way. Crop parameters and the model state enter as plain numbers, and the stress
coefficients that the fork passes around as named tuples are passed as single numbers. Division
follows numpy's rules, because the fork divides numpy floats here. Every arithmetic operation keeps
the order of the fork, because the results must match it bit for bit.

The fork computes the water and temperature stress every day of the season. The port computes
them only on the days that use them, the days after the start of yield formation, which gives the
same results, because computing them changes no other value. On all other days the port skips the
root zone water and the stress coefficients.
"""

import numpy as np
from ditrl.crop.processes.root_zone_water import STATIC, root_zone_dynamic, root_zone_static
from numba import b1, f8, i8, njit

from ditrl.crop.processes.transpiration import PROFILE_TUPLE
from ditrl.crop.processes.water_stress import stress_constants, water_stress


@njit((i8, f8, f8, f8, i8, f8, f8, f8, f8), cache=True, error_model="numpy")
def _temperature_stress(pol_heat_stress, tmax_lo, tmax_up, fshape_b, pol_cold_stress, tmin_up,
                        tmin_lo, temp_max, temp_min):
    """Heat and cold stress coefficients for pollination on the day."""
    ks_pol_up = 1
    ks_pol_lo = 0.001
    if pol_heat_stress == 0:
        kst_pol_h = 1.0
    elif pol_heat_stress == 1:
        if temp_max <= tmax_lo:
            kst_pol_h = 1.0
        elif temp_max >= tmax_up:
            kst_pol_h = 0.0
        else:
            t_rel = (temp_max - tmax_lo) / (tmax_up - tmax_lo)
            kst_pol_h = (ks_pol_up * ks_pol_lo) / (
                ks_pol_lo + (ks_pol_up - ks_pol_lo) * np.exp(-fshape_b * (1 - t_rel))
            )
    else:
        raise ValueError("PolHeatStress must be 0 or 1")
    if pol_cold_stress == 0:
        kst_pol_c = 1.0
    elif pol_cold_stress == 1:
        if temp_min >= tmin_up:
            kst_pol_c = 1.0
        elif temp_min <= tmin_lo:
            kst_pol_c = 0.0
        else:
            t_rel = (tmin_up - temp_min) / (tmin_up - tmin_lo)
            kst_pol_c = (ks_pol_up * ks_pol_lo) / (
                ks_pol_lo + (ks_pol_up - ks_pol_lo) * np.exp(-fshape_b * (1 - t_rel))
            )
    else:
        raise ValueError("PolColdStress must be 0 or 1")
    return kst_pol_h, kst_pol_c


@njit((f8, f8, f8, f8), cache=True, error_model="numpy")
def _hi_adj_pre_anthesis(biomass, biomass_ns, cc, dhi_pre):
    """Adjustment of the harvest index for water stress before anthesis."""
    if dhi_pre > 0:
        br = biomass / biomass_ns
        br_range = np.log(dhi_pre) / 5.62
        br_upp = 1
        br_low = 1 - br_range
        br_top = br_upp - (br_range / 3)
        ratio_low = (br - br_low) / (br_top - br_low)
        ratio_upp = (br - br_top) / (br_upp - br_top)
        if (br >= br_low) and (br < br_top):
            f_pre = 1 + (
                ((1 + np.sin((1.5 - ratio_low) * np.pi)) / 2) * (dhi_pre / 100)
            )
        elif (br > br_top) and (br <= br_upp):
            f_pre = 1 + (
                ((1 + np.sin((0.5 + ratio_upp) * np.pi)) / 2) * (dhi_pre / 100)
            )
        else:
            f_pre = 1.0
    else:
        f_pre = 1.0
    if cc <= 0.01:
        f_pre = 0.0
    return f_pre


@njit((f8, f8, f8, f8, f8, f8, f8, f8, f8), cache=True, error_model="numpy")
def _hi_adj_pollination(cc, f_pol, flowering_cd, cc_min, exc, ksw_pol, kst_pol_c, kst_pol_h, hit):
    """Adjustment of the harvest index for failed pollination under water or temperature stress."""
    frac_flow = 0.0
    if hit == 0:
        frac_flow = 0.0
    elif hit > 0:
        t1 = hit - 1
        if t1 == 0:
            f1 = 0.0
        else:
            t1_pct = 100 * (t1 / flowering_cd)
            if t1_pct > 100:
                t1_pct = 100.0
            f1 = 0.00558 * np.exp(0.63 * np.log(t1_pct)) - (0.000969 * t1_pct) - 0.00383
        if f1 < 0:
            f1 = 0.0
        t2 = hit
        if t2 == 0:
            f2 = 0.0
        else:
            t2_pct = 100 * (t2 / flowering_cd)
            if t2_pct > 100:
                t2_pct = 100.0
            f2 = 0.00558 * np.exp(0.63 * np.log(t2_pct)) - (0.000969 * t2_pct) - 0.00383
        if f2 < 0:
            f2 = 0.0
        if abs(f1 - f2) < 0.0000001:
            f = 0.0
        else:
            f = 100 * ((f1 + f2) / 2) / flowering_cd
        frac_flow = f
    else:
        raise ValueError("HIadj_pollination needs HIt >= 0")
    if cc < cc_min:
        d_f_pol = 0.0
    else:
        ks = min(ksw_pol, kst_pol_c, kst_pol_h)
        d_f_pol = ks * frac_flow * (1 + (exc / 100))
    f_pol = f_pol + d_f_pol
    if f_pol > 1:
        f_pol = 1.0
    return f_pol


@njit((i8, f8, f8, i8, f8, f8, f8, f8, i8, f8, f8, f8, f8, f8, f8, f8),
      cache=True, error_model="numpy")
def _hi_adj_post_anthesis(delayed_cds, s_cor1, s_cor2, dap_in, f_pre, cc, fpost_upp, fpost_dwn,
                          canopy_dev_end_cd, hi_start_cd, a_hi, b_hi, yld_form_cd, hi_end_cd,
                          ksw_exp, ksw_sto):
    """Adjustment of the harvest index for water stress after anthesis: returns sCor1, sCor2,
    fpost_upp, fpost_dwn and Fpost."""
    init_s_cor1 = s_cor1 * 1
    init_s_cor2 = s_cor2 * 1

    # stress that restricts canopy expansion (upward adjustment)
    tmax1 = canopy_dev_end_cd - hi_start_cd
    dap = dap_in - delayed_cds
    if (
        (dap <= (canopy_dev_end_cd + 1))
        and (tmax1 > 0)
        and (f_pre > 0.99)
        and (cc > 0.001)
        and (a_hi > 0)
    ):
        d_cor = 1 + (1 - ksw_exp) / a_hi
        s_cor1 = init_s_cor1 + (d_cor / tmax1)
        day_cor = dap - 1 - hi_start_cd
        fpost_upp = (tmax1 / day_cor) * s_cor1

    # stress that closes stomata (downward adjustment)
    tmax2 = yld_form_cd
    dap = dap_in - delayed_cds
    if (
        (dap <= (hi_end_cd + 1))
        and (tmax2 > 0)
        and (f_pre > 0.99)
        and (cc > 0.001)
        and (b_hi > 0)
    ):
        d_cor = np.power(ksw_sto, 0.1) * (1 - (1 - ksw_sto) / b_hi)
        s_cor2 = init_s_cor2 + (d_cor / tmax2)
        day_cor = dap - 1 - hi_start_cd
        fpost_dwn = (tmax2 / day_cor) * s_cor2

    # combined adjustment
    if (tmax1 == 0) and (tmax2 == 0):
        f_post = 1.0
    else:
        if tmax2 == 0:
            f_post = fpost_upp
        else:
            if tmax1 == 0:
                f_post = fpost_dwn
            elif tmax1 <= tmax2:
                f_post = fpost_dwn * (
                    ((tmax1 * fpost_upp) + (tmax2 - tmax1)) / tmax2
                )
            else:
                f_post = fpost_upp * (
                    ((tmax2 * fpost_dwn) + (tmax1 - tmax2)) / tmax1
                )
    return s_cor1, s_cor2, fpost_upp, fpost_dwn, f_post


SIGNATURE = (
    PROFILE_TUPLE, f8,                              # soil: profile, topsoil depth
    f8, f8, f8[:], f8[:], f8, f8, f8[:],            # crop: Zmin, Aer, p_up, p_lo, ETadj, beta,
                                                    #   fshape_w
    f8[:], f8[:], f8[:],                            # crop: their stress_constants
    i8, f8, f8, f8, i8, f8, f8,                     # crop: PolHeatStress, Tmax_lo, Tmax_up,
                                                    #   fshape_b, PolColdStress, Tmin_up, Tmin_lo
    f8, i8, f8, f8, f8, f8, f8, f8,                 # crop: HIstartCD, CropType, dHI_pre,
                                                    #   FloweringCD, CCmin, exc, HI0, dHI0
    i8, f8, f8, f8, f8,                             # crop: CanopyDevEndCD, a_HI, b_HI, YldFormCD,
                                                    #   HIendCD
    f8, f8[:], f8, f8, i8, i8, b1, f8, f8, f8,      # state: z_root, th, t_early_sen, hi_ref, dap,
                                                    #   delayed_cds, yield_form, biomass,
                                                    #   biomass_ns, canopy_cover
    f8, f8, b1, f8, f8, f8, f8, f8, f8, f8,         # state: harvest_index, harvest_index_adj,
                                                    #   pre_adj, f_pre, f_pol, s_cor1, s_cor2,
                                                    #   fpost_upp, fpost_dwn, f_post
    f8, f8, f8, b1,                                 # et0, temp_max, temp_min, growing season
    STATIC,                                         # root zone of the day (root_zone_static)
)


@njit(SIGNATURE, cache=True, error_model="numpy")
def harvest_index(
    prof, z_top,
    zmin, aer, p_up, p_lo, et_adj, beta_crop, fshape_w,
    log_p_up, log_p_lo, exp_fshape_w,
    pol_heat_stress, tmax_lo, tmax_up, fshape_b, pol_cold_stress, tmin_up, tmin_lo,
    hi_start_cd, crop_type, dhi_pre, flowering_cd, cc_min, exc, hi0, dhi0,
    canopy_dev_end_cd, a_hi, b_hi, yld_form_cd, hi_end_cd,
    z_root, th, t_early_sen, hi_ref, dap, delayed_cds, yield_form, biomass, biomass_ns, cc,
    hi, hi_adj, pre_adj, f_pre, f_pol, s_cor1, s_cor2, fpost_upp, fpost_dwn, f_post,
    et0, temp_max, temp_min, growing_season, rzs,
):
    """Harvest index of the day. Returns pre_adj, f_pre, f_pol, s_cor1, s_cor2, fpost_upp,
    fpost_dwn, f_post, harvest_index and harvest_index_adj, as the fork leaves them in the state."""
    init_hi = hi
    init_hi_adj = hi_adj
    init_pre_adj = pre_adj

    if growing_season == True:  # noqa: E712
        hi_i = hi_ref
        hit = dap - delayed_cds - hi_start_cd - 1
        if (yield_form == True) and (hit >= 0):  # noqa: E712
            if (crop_type == 2) or (crop_type == 3):
                # root/tuber or fruit/grain crops
                if init_pre_adj == False:  # noqa: E712
                    pre_adj = True
                    f_pre = _hi_adj_pre_anthesis(biomass, biomass_ns, cc, dhi_pre)
                if hit > 0:
                    # water stress in the root zone or in the top soil, whichever is wetter
                    _, dr_zt, dr_rz, taw_zt, taw_rz, _, _, _, _, _, _ = root_zone_dynamic(
                        rzs, prof, th)
                    if (dr_rz / taw_rz) <= (dr_zt / taw_zt):
                        water_root_depletion = dr_rz
                        taw = taw_rz
                    else:
                        water_root_depletion = dr_zt
                        taw = taw_zt
                    ksw_exp, ksw_sto, _, ksw_pol, _ = water_stress(
                        p_up, p_lo, et_adj, beta_crop, fshape_w, log_p_up, log_p_lo,
                        exp_fshape_w, t_early_sen, water_root_depletion, taw, et0, True)
                if crop_type == 3:
                    # pollination failure, only for fruit/grain crops
                    if (hit > 0) and (hit <= flowering_cd):
                        kst_pol_h, kst_pol_c = _temperature_stress(
                            pol_heat_stress, tmax_lo, tmax_up, fshape_b, pol_cold_stress, tmin_up,
                            tmin_lo, temp_max, temp_min)
                        f_pol = _hi_adj_pollination(cc, f_pol, flowering_cd, cc_min, exc,
                                                    ksw_pol, kst_pol_c, kst_pol_h, hit)
                    hi_max = f_pol * hi0
                else:
                    hi_max = hi0
                if hit > 0:
                    s_cor1, s_cor2, fpost_upp, fpost_dwn, f_post = _hi_adj_post_anthesis(
                        delayed_cds, s_cor1, s_cor2, dap, f_pre, cc, fpost_upp, fpost_dwn,
                        canopy_dev_end_cd, hi_start_cd, a_hi, b_hi, yld_form_cd, hi_end_cd,
                        ksw_exp, ksw_sto)
                # limit the increase from combined pre- and post-anthesis stress
                hi_mult = f_pre * f_post
                if hi_mult > 1 + (dhi0 / 100):
                    hi_mult = 1 + (dhi0 / 100)
                if hi_max >= hi_i:
                    harvest_index_adj = hi_mult * hi_i
                else:
                    harvest_index_adj = hi_mult * hi_max
            elif crop_type == 1:
                # leafy vegetables: no adjustment
                harvest_index_adj = hi_i
            else:
                raise ValueError("CropType must be 1, 2 or 3")
        else:
            # no build-up outside the yield formation period
            hi_i = init_hi
            harvest_index_adj = init_hi_adj
        hi = hi_i
        hi_adj = harvest_index_adj
    else:
        hi = 0.0
        hi_adj = 0.0
    return pre_adj, f_pre, f_pol, s_cor1, s_cor2, fpost_upp, fpost_dwn, f_post, hi, hi_adj


def call_from_fork(prof, Soil_zTop, Crop, InitCond, et0, temp_max, temp_min, growing_season):
    """Drop-in replacement with the fork's arguments: unpacks the crop and the state, calls the
    port, writes the state back and returns the same state object, as the fork does."""
    c = InitCond
    (c.pre_adj, c.f_pre, c.f_pol, c.s_cor1, c.s_cor2, c.fpost_upp, c.fpost_dwn, c.f_post,
     c.harvest_index, c.harvest_index_adj) = harvest_index(
        prof, Soil_zTop,
        Crop.Zmin, Crop.Aer, Crop.p_up, Crop.p_lo, Crop.ETadj, Crop.beta, Crop.fshape_w,
        *stress_constants(Crop.p_up, Crop.p_lo, Crop.fshape_w),
        Crop.PolHeatStress, Crop.Tmax_lo, Crop.Tmax_up, Crop.fshape_b, Crop.PolColdStress,
        Crop.Tmin_up, Crop.Tmin_lo,
        Crop.HIstartCD, Crop.CropType, Crop.dHI_pre, Crop.FloweringCD, Crop.CCmin, Crop.exc,
        Crop.HI0, Crop.dHI0,
        Crop.CanopyDevEndCD, Crop.a_HI, Crop.b_HI, Crop.YldFormCD, Crop.HIendCD,
        c.z_root, c.th, c.t_early_sen, c.hi_ref, c.dap, c.delayed_cds, c.yield_form, c.biomass,
        c.biomass_ns, c.canopy_cover,
        c.harvest_index, c.harvest_index_adj, c.pre_adj, c.f_pre, c.f_pol, c.s_cor1, c.s_cor2,
        c.fpost_upp, c.fpost_dwn, c.f_post,
        et0, temp_max, temp_min, growing_season,
        root_zone_static(prof, float(c.z_root), float(Soil_zTop), float(Crop.Zmin),
                         float(Crop.Aer)))
    return c
