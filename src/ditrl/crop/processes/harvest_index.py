"""Harvest index: the reference harvest index of the day, and its adjustment for water stress
before and after anthesis and for failed pollination under water or temperature stress. Ports of
`aquacrop.solution.HIref_current_day` and `aquacrop.solution.harvest_index`, with the helpers
`temperature_stress`, `HIadj_pre_anthesis`, `HIadj_pollination` and `HIadj_post_anthesis`, for a
fruit or grain crop.

The stress coefficients that the fork passes around as named tuples are passed as single numbers.
Division follows numpy's rules, because the fork divides numpy floats here. The fork computes the
water and temperature stress every day of the season; the port computes them only on the days
that use them, which gives the same results, because computing them changes no other value.
"""

import numpy as np
from numba import njit

from ditrl.crop.processes.root_zone import stress_depletion
from ditrl.crop.processes.water_stress import water_stress


@njit(cache=True)
def reference_harvest_index(s, c, growing_season):
    """The reference harvest index (without stress), whether yield formation has started and the
    share of the lag phase that has passed (%), into the state."""
    if not growing_season:
        s.hi_ref = 0.0
        return
    hi0 = c.HI0
    hi_ini = c.HIini
    t_lin_switch = c.tLinSwitch
    s.yield_form = s.dap - s.delayed_cds > c.HIstartCD
    hit = s.dap - s.delayed_cds - c.HIstartCD - 1
    if hit <= 0:
        s.hi_ref = 0.0
        s.pct_lag_phase = 0.0
        return
    # logistic build-up until the switch to linear growth
    if hit < t_lin_switch:
        s.pct_lag_phase = 100 * (hit / t_lin_switch)
        hi_ref = (hi_ini * hi0) / (hi_ini + (hi0 - hi_ini) * np.exp(-c.HIGC * hit))
    else:
        s.pct_lag_phase = 100.0
        hi_ref = (hi_ini * hi0) / (hi_ini + (hi0 - hi_ini) * np.exp(-c.HIGC * t_lin_switch))
        hi_ref = hi_ref + (c.dHILinear * (hit - t_lin_switch))
    # limit and round off
    if hi_ref > hi0:
        hi_ref = hi0
    elif hi_ref <= (hi_ini + 0.004):
        hi_ref = 0.0
    elif (hi0 - hi_ref) < 0.004:
        hi_ref = hi0
    # inadequate photosynthesis; the changed HIfinal is not kept, as in the fork
    hi_final = s.HIfinal
    cc = s.canopy_cover
    if ((hi_final == hi0) and (hit <= c.YldFormCD) and (cc <= 0.05) and (s.ccx_w > 0)
            and (cc < s.ccx_w)):
        hi_final = hi_ref
    if hi_ref > hi_final:
        hi_ref = hi_final
    s.hi_ref = hi_ref


@njit(cache=True, error_model="numpy")
def _temperature_stress(c, temp_max, temp_min):
    """Heat and cold stress coefficients of pollination on the day."""
    ks_pol_up = 1
    ks_pol_lo = 0.001
    kst_pol_h = 1.0
    if c.PolHeatStress == 1:
        if temp_max <= c.Tmax_lo:
            kst_pol_h = 1.0
        elif temp_max >= c.Tmax_up:
            kst_pol_h = 0.0
        else:
            t_rel = (temp_max - c.Tmax_lo) / (c.Tmax_up - c.Tmax_lo)
            kst_pol_h = (ks_pol_up * ks_pol_lo) / (
                ks_pol_lo + (ks_pol_up - ks_pol_lo) * np.exp(-c.fshape_b * (1 - t_rel))
            )
    kst_pol_c = 1.0
    if c.PolColdStress == 1:
        if temp_min >= c.Tmin_up:
            kst_pol_c = 1.0
        elif temp_min <= c.Tmin_lo:
            kst_pol_c = 0.0
        else:
            t_rel = (c.Tmin_up - temp_min) / (c.Tmin_up - c.Tmin_lo)
            kst_pol_c = (ks_pol_up * ks_pol_lo) / (
                ks_pol_lo + (ks_pol_up - ks_pol_lo) * np.exp(-c.fshape_b * (1 - t_rel))
            )
    return kst_pol_h, kst_pol_c


@njit(cache=True, error_model="numpy")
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


@njit(cache=True, error_model="numpy")
def _flowered(t, flowering_cd):
    """Share of the flowers open after t days of flowering, as AquaCrop's flowering curve."""
    if t == 0:
        return 0.0
    t_pct = 100 * (t / flowering_cd)
    if t_pct > 100:
        t_pct = 100.0
    f = 0.00558 * np.exp(0.63 * np.log(t_pct)) - (0.000969 * t_pct) - 0.00383
    if f < 0:
        f = 0.0
    return f


@njit(cache=True, error_model="numpy")
def _hi_adj_pollination(cc, f_pol, flowering_cd, cc_min, exc, ksw_pol, kst_pol_c, kst_pol_h, hit):
    """Adjustment of the harvest index for failed pollination under water or temperature stress,
    on day `hit` > 0 of yield formation."""
    f1 = _flowered(hit - 1, flowering_cd)
    f2 = _flowered(hit, flowering_cd)
    if abs(f1 - f2) < 0.0000001:
        frac_flow = 0.0
    else:
        frac_flow = 100 * ((f1 + f2) / 2) / flowering_cd
    if cc < cc_min:
        d_f_pol = 0.0
    else:
        ks = min(ksw_pol, kst_pol_c, kst_pol_h)
        d_f_pol = ks * frac_flow * (1 + (exc / 100))
    f_pol = f_pol + d_f_pol
    if f_pol > 1:
        f_pol = 1.0
    return f_pol


@njit(cache=True, error_model="numpy")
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


@njit(cache=True, error_model="numpy")
def harvest_index(s, c, rz, dr, dr_top, et0, temp_max, temp_min, growing_season):
    """The harvest index of the day with and without its adjustment for stress, into the state,
    with the factors of the adjustment. `dr` and `dr_top` are the depletions of the root zone and
    the top soil at the end of the day (root_zone_water)."""
    if not growing_season:
        s.harvest_index = 0.0
        s.harvest_index_adj = 0.0
        return
    hit = s.dap - s.delayed_cds - c.HIstartCD - 1
    if not (s.yield_form and (hit >= 0)):
        return  # no build-up outside the yield formation period
    hi_i = s.hi_ref
    cc = s.canopy_cover
    f_pre = s.f_pre
    f_pol = s.f_pol
    if not s.pre_adj:
        s.pre_adj = True
        f_pre = _hi_adj_pre_anthesis(s.biomass, s.biomass_ns, cc, c.dHI_pre)
    f_post = s.f_post
    if hit > 0:
        # water stress in the root zone or in the top soil, whichever is wetter
        water_root_depletion, taw = stress_depletion(rz, dr, dr_top)
        ksw_exp, ksw_sto, _, ksw_pol, _ = water_stress(
            c, s.t_early_sen, water_root_depletion, taw, et0, True)
        # pollination failure
        if hit <= c.FloweringCD:
            kst_pol_h, kst_pol_c = _temperature_stress(c, temp_max, temp_min)
            f_pol = _hi_adj_pollination(cc, f_pol, c.FloweringCD, c.CCmin, c.exc, ksw_pol,
                                        kst_pol_c, kst_pol_h, hit)
        s.s_cor1, s.s_cor2, s.fpost_upp, s.fpost_dwn, f_post = _hi_adj_post_anthesis(
            s.delayed_cds, s.s_cor1, s.s_cor2, s.dap, f_pre, cc, s.fpost_upp, s.fpost_dwn,
            c.CanopyDevEndCD, c.HIstartCD, c.a_HI, c.b_HI, c.YldFormCD, c.HIendCD, ksw_exp,
            ksw_sto)
    hi_max = f_pol * c.HI0
    # limit the increase from combined pre- and post-anthesis stress
    hi_mult = f_pre * f_post
    if hi_mult > 1 + (c.dHI0 / 100):
        hi_mult = 1 + (c.dHI0 / 100)
    if hi_max >= hi_i:
        s.harvest_index_adj = hi_mult * hi_i
    else:
        s.harvest_index_adj = hi_mult * hi_max
    s.harvest_index = hi_i
    s.f_pre = f_pre
    s.f_pol = f_pol
    s.f_post = f_post
