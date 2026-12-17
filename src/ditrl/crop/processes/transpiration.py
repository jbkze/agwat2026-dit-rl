"""Transpiration: the potential transpiration of the canopy with and without prior water stress,
reduced by cold, water and aeration stress, and the water the roots take up, compartment by
compartment. A port of `aquacrop.solution.transpiration` and of its helper `aeration_stress`, for
a field without water on the surface and without net irrigation.

The water contents and the aeration days per compartment are changed in place, as in the fork.
Every arithmetic operation keeps the order of the fork, because the results must match it bit for
bit.
"""

import numpy as np
from numba import njit

from ditrl.crop.processes.root_zone import root_zone_water, stress_depletion
from ditrl.crop.processes.water_stress import adjusted_threshold, water_stress_sto_lin
from ditrl.crop.pyfloat import c_pow, round_digits  # CPython's round and ** (see pyfloat)


@njit(cache=True)
def aeration_stress(aer_days, lag_aer, th_rz_act, th_rz_s, th_rz_aer):
    """Aeration stress coefficient of the root zone and the updated count of aeration days."""
    if th_rz_act > th_rz_aer:
        if aer_days < lag_aer:
            stress = 1 - ((th_rz_s - th_rz_act) / (th_rz_s - th_rz_aer))
            ksa_aer = 1 - ((aer_days / 3) * stress)
        else:
            ksa_aer = (th_rz_s - th_rz_act) / (th_rz_s - th_rz_aer)
        aer_days = aer_days + 1
        if aer_days > lag_aer:
            aer_days = lag_aer
    else:
        ksa_aer = 1.0
        aer_days = 0
    return ksa_aer, aer_days


@njit(cache=True, error_model="numpy")
def _root_fraction(dzsum, dz, rootdepth):
    """Fraction of a compartment (bottom depth `dzsum`, thickness `dz`) inside the root zone, for
    a compartment the root zone reaches."""
    if dzsum > rootdepth:
        return 1 - ((dzsum - rootdepth) / dz)
    return 1.0


@njit(cache=True, error_model="numpy")
def _potential(kcb, age_days, fage, ccx_w, cc_adj, cc, et0, co2_current, co2_ref, a_tr):
    """Potential transpiration (mm) of a canopy of `age_days` days past its maximum: crop
    coefficient reduced by ageing and by CO2 above the reference, times the canopy cover adjusted
    for micro-advection, reduced again for a dying canopy."""
    if age_days > 5:
        kcb_adj = kcb - ((age_days - 5) * (fage / 100)) * ccx_w
    else:
        kcb_adj = kcb
    if co2_current > co2_ref:
        kcb_adj = kcb_adj * (1 - 0.05 * ((co2_current - co2_ref) / (550 - co2_ref)))
    tr_pot = kcb_adj * (cc_adj) * et0
    if cc < ccx_w:
        if (ccx_w > 0.001) and (cc > 0.001):
            tr_pot = tr_pot * c_pow(cc / ccx_w, a_tr)
    return tr_pot


@njit(cache=True, error_model="numpy")
def _cold_stress(c, gdd):
    """Cold stress coefficient of transpiration for the day's growing degree days."""
    if c.TrColdStress == 0 or gdd >= c.GDD_up:
        return 1.0
    if gdd <= c.GDD_lo:
        return 0.0
    ks_tr_up = 1
    ks_tr_lo = 0.02
    fshapeb = (-1) * (
        np.log(((ks_tr_lo * ks_tr_up) - 0.98 * ks_tr_lo) / (0.98 * (ks_tr_up - ks_tr_lo)))
    )
    gdd_rel = (gdd - c.GDD_lo) / (c.GDD_up - c.GDD_lo)
    ks_cold = (ks_tr_up * ks_tr_lo) / (
        ks_tr_lo + (ks_tr_up - ks_tr_lo) * np.exp(-fshapeb * gdd_rel)
    )
    return ks_cold - ks_tr_lo * (1 - gdd_rel)


@njit(cache=True, error_model="numpy")
def transpiration(s, c, soil, rz, et0, co2_current, co2_ref, gdd, growing_season):
    """Transpiration of one day. Changes the water contents, the aeration days, the canopy age, the
    canopy cover (no growth without transpiration) and the ratio of actual to potential
    transpiration of the state, and returns the actual transpiration, the potential one without
    water stress and the potential one (mm)."""
    if not growing_season:
        return 0.0, 0.0, 0.0
    th = s.th
    dz, dzsum, th_fc, th_wp, th_s = soil.dz, s.dzsum, soil.th_fc, soil.th_wp, soil.th_s
    lag_aer = c.LagAer
    aer = c.Aer

    # potential transpiration without and with prior water stress and delayed development, from
    # the days since the canopy reached its maximum
    dap_adj = s.dap - s.delayed_cds
    if dap_adj > c.MaxCanopyCD:
        s.age_days_ns = dap_adj - c.MaxCanopyCD
        s.age_days = dap_adj - c.MaxCanopyCD
    tr_pot_ns = _potential(c.Kcb, s.age_days_ns, c.fage, s.ccx_w_ns, s.canopy_cover_adj_ns,
                           s.canopy_cover_ns, et0, co2_current, co2_ref, c.a_Tr)
    tr_pot0 = _potential(c.Kcb, s.age_days, c.fage, s.ccx_w, s.canopy_cover_adj, s.canopy_cover,
                         et0, co2_current, co2_ref, c.a_Tr)
    ks_cold = _cold_stress(c, gdd)
    tr_pot0 = tr_pot0 * ks_cold
    tr_pot_ns = tr_pot_ns * ks_cold

    # water stress in the root zone or in the top soil, whichever is wetter, and aeration stress
    _, th_act, dr, dr_top = root_zone_water(rz, dz, th)
    water_root_depletion, taw = stress_depletion(rz, dr, dr_top)
    ksw_sto_lin = water_stress_sto_lin(c, water_root_depletion, taw, et0)
    ksa_aer, s.aer_days = aeration_stress(s.aer_days, lag_aer, th_act, rz.rz_th_s, rz.rz_th_aer)
    tr_pot = tr_pot0 * min(ksw_sto_lin, ksa_aer)

    # compartments covered by the root zone. The fork first stores the root fraction and the
    # maximum sink term of each compartment in two arrays; the port computes both where they are
    # used, with the same operations.
    rootdepth = round_digits(max(s.z_root, c.Zmin), 2)
    comp_sto = 1
    for ii in range(dzsum.shape[0]):  # np.sum(dzsum < rootdepth) + 1
        if dzsum[ii] < rootdepth:
            comp_sto += 1
    comp_sto = min(comp_sto, soil.n_comp)

    # extract water, compartment by compartment
    aer_days_comp = s.aer_days_comp
    sx_top = c.SxTop
    sx_bot = c.SxBot * s.r_cor
    p_up_sto = adjusted_threshold(c.p_up[1], c.log_p_up[1], et0)  # the same in every compartment
    to_extract = tr_pot
    comp = -1
    tr_act = 0.0
    sx_comp_bot = sx_top
    while (to_extract > 0) and (comp < comp_sto - 1):
        comp = comp + 1
        # maximum sink term of the compartment
        sx_comp_top = sx_comp_bot
        if dzsum[comp] <= rootdepth:
            sx_comp_bot = sx_bot + ((sx_top - sx_bot) * ((rootdepth - dzsum[comp]) / rootdepth))
        else:
            sx_comp_bot = sx_bot
        sx_comp = (sx_comp_top + sx_comp_bot) / 2
        root_fact = _root_fraction(dzsum[comp], dz[comp], rootdepth)

        # soil water stress of the compartment
        th_crit = th_fc[comp] - ((th_fc[comp] - th_wp[comp]) * p_up_sto)
        if th[comp] >= th_crit:
            ks_comp = 1.0
        elif th[comp] > th_wp[comp]:
            w_rel = (th_fc[comp] - th[comp]) / (th_fc[comp] - th_wp[comp])
            p_rel = (w_rel - c.p_up[1]) / (c.p_lo[1] - c.p_up[1])
            if p_rel <= 0:
                ks_comp = 1.0
            elif p_rel >= 1:
                ks_comp = 0.0
            else:
                ks_comp = 1 - ((np.exp(p_rel * c.fshape_w[1]) - 1) / c.exp_fshape_w[1])
            if ks_comp > 1:
                ks_comp = 1.0
            elif ks_comp < 0:
                ks_comp = 0.0
        else:
            ks_comp = 0.0

        # aeration stress of the compartment
        if s.day_submerged >= lag_aer:
            aer_comp = 0.0
        elif th[comp] > (th_s[comp] - (aer / 100)):
            aer_days_comp[comp] = aer_days_comp[comp] + 1
            if aer_days_comp[comp] >= lag_aer:
                aer_days_comp[comp] = lag_aer
                f_aer = 0
            else:
                f_aer = 1
            aer_comp = (th_s[comp] - th[comp]) / (th_s[comp] - (th_s[comp] - (aer / 100)))
            if aer_comp < 0:
                aer_comp = 0.0
            aer_comp = (f_aer + (aer_days_comp[comp] - 1) * aer_comp) / (
                f_aer + aer_days_comp[comp] - 1
            )
        else:
            aer_comp = 1.0
            aer_days_comp[comp] = 0

        # the sink, at most what is left to extract and never below air dry
        th_to_extract = (to_extract / 1000) / dz[comp]
        if ks_comp == aer_comp:
            sink = ks_comp * sx_comp * root_fact
        else:
            sink = min(ks_comp, aer_comp) * sx_comp * root_fact
        if th_to_extract < sink:
            sink = th_to_extract
        if (th[comp] - sink) < soil.th_dry[comp]:
            sink = th[comp] - soil.th_dry[comp]
            if sink < 0:
                sink = 0.0
        th[comp] = th[comp] - sink
        to_extract = to_extract - (sink * 1000 * dz[comp])
        tr_act = tr_act + (sink * 1000 * dz[comp])

    # no canopy growth without transpiration
    if ((s.canopy_cover - s.cc_prev) > 0.005) and (tr_act == 0):
        s.canopy_cover = s.cc_prev

    if tr_pot0 > 0:
        if tr_act < tr_pot0:
            tr_ratio = tr_act / tr_pot0
        else:
            tr_ratio = 1.0
    else:
        tr_ratio = 1.0
    if tr_ratio < 0:
        tr_ratio = 0.0
    elif tr_ratio > 1:
        tr_ratio = 1.0
    s.tr_ratio = tr_ratio
    return tr_act, tr_pot_ns, tr_pot0
