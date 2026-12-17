"""Daily crop transpiration, compiled: a line-by-line port of `aquacrop.solution.transpiration`
(fork 818b781) and of the helper `aeration_stress` it calls.

The soil profile enters as the fork's named tuple, because the fork's compiled `root_zone_water`
takes it that way. The crop parameters and the model state enter as plain numbers and arrays. The
water content `th` and the aeration day counters per compartment are changed in place, as in the
fork. Every arithmetic operation keeps the order of the fork, because the results must match it
bit for bit.
"""

import numpy as np
from aquacrop.entities.soilProfile import SoilProfileNT, SoilProfileNT_spec
from ditrl.crop.processes.root_zone_water import STATIC, root_zone_dynamic, root_zone_static
from numba import b1, f8, i8, njit, types

from ditrl.crop.pyfloat import c_pow, round_digits  # CPython's round and ** (see pyfloat)
from ditrl.crop.processes.water_stress import stress_constants, water_stress_sto_lin

# The fork's soil profile as numba sees it: a named tuple of contiguous arrays.
PROFILE_TUPLE = types.NamedTuple(
    tuple(array_type.copy(layout="C") for _, array_type in SoilProfileNT_spec), SoilProfileNT)


@njit((i8, i8, f8, f8, f8), cache=True)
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


SIGNATURE = (
    PROFILE_TUPLE, i8, f8,                       # soil: profile, compartments, topsoil depth
    i8, f8, f8, f8, i8, f8, f8, i8,              # crop: MaxCanopyCD, Kcb, fage, a_Tr, TrColdStress,
                                                 #   GDD_up, GDD_lo, LagAer
    f8, f8, f8[:], f8[:], f8, f8, f8[:], f8, f8,  # crop: Zmin, Aer, p_up, p_lo, ETadj, beta,
                                                 #   fshape_w, SxTop, SxBot
    f8[:], f8[:], f8[:],                         # crop: stress_constants of p_up, p_lo, fshape_w
    i8, f8,                                      # irrigation: method, net irrigation target
    i8, i8, i8, f8, f8, f8, i8, f8, f8, f8,      # state: dap, delayed_cds, age_days_ns,
                                                 #   ccx_w_ns, canopy_cover_adj_ns,
                                                 #   canopy_cover_ns, age_days, ccx_w,
                                                 #   canopy_cover_adj, canopy_cover
    f8, i8, f8[:], f8, f8[:], f8, i8, f8,        # state: surface_storage, day_submerged,
                                                 #   aer_days_comp, z_root, th, t_early_sen,
                                                 #   aer_days, r_cor
    f8, f8, f8, f8,                              # state: depletion, taw, irr_net_cum, cc_prev
    f8, f8, f8, f8, b1, f8,                      # tr_ratio, et0, CO2 now, CO2 reference, season, gdd
    STATIC,                                      # root zone of the day (root_zone_static)
)


@njit(SIGNATURE, cache=True, error_model="numpy")
def transpiration(
    prof, n_comp, z_top,
    max_canopy_cd, kcb, fage, a_tr, tr_cold_stress, gdd_up, gdd_lo, lag_aer,
    zmin, aer, p_up, p_lo, et_adj, beta_crop, fshape_w, sx_top, sx_bot,
    log_p_up, log_p_lo, exp_fshape_w,
    irr_method, net_irr_smt,
    dap, delayed_cds, age_days_ns, ccx_w_ns, cc_adj_ns, cc_ns, age_days, ccx_w, cc_adj, cc,
    surface_storage, day_submerged, aer_days_comp, z_root, th, t_early_sen, aer_days, r_cor,
    depletion, taw_state, irr_net_cum, cc_prev,
    tr_ratio, et0, co2_current, co2_ref, growing_season, gdd, rzs,
):
    """Transpiration of one day. Changes `th` and `aer_days_comp` in place and returns TrAct,
    TrPot_NS, TrPot0, IrrNet and the updated state values age_days_ns, age_days, day_submerged,
    surface_storage, aer_days, depletion, taw, irr_net_cum, canopy_cover, tr_ratio."""
    if growing_season == True:  # noqa: E712
        # 1. Potential transpiration without prior water stress, with canopy ageing
        dap_adj = dap - delayed_cds
        if dap_adj > max_canopy_cd:
            age_days_ns = dap_adj - max_canopy_cd
        if age_days_ns > 5:
            kcb_ns = kcb - ((age_days_ns - 5) * (fage / 100)) * ccx_w_ns
        else:
            kcb_ns = kcb
        if co2_current > co2_ref:
            kcb_ns = kcb_ns * (1 - 0.05 * ((co2_current - co2_ref) / (550 - co2_ref)))
        tr_pot_ns = kcb_ns * (cc_adj_ns) * et0
        # dying green canopy
        if cc_ns < ccx_w_ns:
            if (ccx_w_ns > 0.001) and (cc_ns > 0.001):
                tr_pot_ns = tr_pot_ns * c_pow(cc_ns / ccx_w_ns, a_tr)

        # 2. Potential transpiration with prior water stress and delayed development
        dap_adj = dap - delayed_cds
        if dap_adj > max_canopy_cd:
            age_days = dap_adj - max_canopy_cd
        if age_days > 5:
            kcb_adj = kcb - ((age_days - 5) * (fage / 100)) * ccx_w
        else:
            kcb_adj = kcb
        if co2_current > co2_ref:
            kcb_adj = kcb_adj * (1 - 0.05 * ((co2_current - co2_ref) / (550 - co2_ref)))
        tr_pot0 = kcb_adj * (cc_adj) * et0
        if cc < ccx_w:
            if (ccx_w > 0.001) and (cc > 0.001):
                tr_pot0 = tr_pot0 * c_pow(cc / ccx_w, a_tr)

        # 3. Cold stress
        if tr_cold_stress == 0:
            ks_cold = 1.0
        elif tr_cold_stress == 1:
            if gdd >= gdd_up:
                ks_cold = 1.0
            elif gdd <= gdd_lo:
                ks_cold = 0.0
            else:
                ks_tr_up = 1
                ks_tr_lo = 0.02
                fshapeb = (-1) * (
                    np.log(((ks_tr_lo * ks_tr_up) - 0.98 * ks_tr_lo) / (0.98 * (ks_tr_up - ks_tr_lo)))
                )
                gdd_rel = (gdd - gdd_lo) / (gdd_up - gdd_lo)
                ks_cold = (ks_tr_up * ks_tr_lo) / (
                    ks_tr_lo + (ks_tr_up - ks_tr_lo) * np.exp(-fshapeb * gdd_rel)
                )
                ks_cold = ks_cold - ks_tr_lo * (1 - gdd_rel)
        else:
            raise ValueError("TrColdStress must be 0 or 1")
        tr_pot0 = tr_pot0 * ks_cold
        tr_pot_ns = tr_pot_ns * ks_cold

        # Transpiration from water standing on the surface
        if (surface_storage > 0) and (day_submerged < lag_aer):
            day_submerged = day_submerged + 1
            for ii in range(n_comp):
                aer_days_comp[ii] = aer_days_comp[ii] + 1
                if aer_days_comp[ii] > lag_aer:
                    aer_days_comp[ii] = lag_aer
            f_sub = 1 - (day_submerged / lag_aer)
            if surface_storage > (f_sub * tr_pot0):
                surface_storage = surface_storage - (f_sub * tr_pot0)
                tr_act0 = f_sub * tr_pot0
            else:
                tr_act0 = 0.0
            if tr_act0 < (f_sub * tr_pot0):
                tr_pot = (f_sub * tr_pot0) - tr_act0
            else:
                tr_pot = 0.0
        else:
            tr_pot = tr_pot0
            tr_act0 = 0.0

        # Water stress in the root zone or in the top soil, whichever is wetter
        (_, dr_zt, dr_rz, taw_zt, taw_rz, th_rz_act, th_rz_s, th_rz_fc, th_rz_wp, th_rz_dry,
         th_rz_aer) = root_zone_dynamic(rzs, prof, th)
        if (dr_rz / taw_rz) <= (dr_zt / taw_zt):
            water_root_depletion = dr_rz
            taw = taw_rz
        else:
            water_root_depletion = dr_zt
            taw = taw_zt
        ksw_sto_lin = water_stress_sto_lin(p_up, p_lo, et_adj, log_p_up, log_p_lo,
                                           water_root_depletion, taw, et0)
        ksa_aer, aer_days = aeration_stress(aer_days, lag_aer, th_rz_act, th_rz_s, th_rz_aer)
        ks = min(ksw_sto_lin, ksa_aer)
        if irr_method != 4:
            tr_pot = tr_pot * ks

        # Compartments covered by the root zone. The fork first stores the root fraction and the
        # maximum sink term of each compartment in two arrays. The port computes both where they
        # are used, with the same operations, and needs no arrays.
        rootdepth = round_digits(max(z_root, zmin), 2)
        comp_sto = 1
        for ii in range(prof.dzsum.shape[0]):  # np.sum(dzsum < rootdepth) + 1
            if prof.dzsum[ii] < rootdepth:
                comp_sto += 1
        comp_sto = min(comp_sto, n_comp)

        # Extract water, compartment by compartment
        to_extract = tr_pot
        comp = -1
        tr_act = 0.0
        p_up_sto = 0.0
        if et_adj == 1:  # the same in every compartment
            p_up_sto = p_up[1] + (0.04 * (5 - et0)) * log_p_up[1]
        sx_comp_bot = sx_top
        while (to_extract > 0) and (comp < comp_sto - 1):
            comp = comp + 1
            # maximum sink term of the compartment
            if irr_method == 4:
                sx_comp = (sx_top + sx_bot) / 2
            else:
                sx_comp_top = sx_comp_bot
                if prof.dzsum[comp] <= rootdepth:
                    sx_comp_bot = sx_bot * r_cor + (
                        (sx_top - sx_bot * r_cor)
                        * ((rootdepth - prof.dzsum[comp]) / rootdepth)
                    )
                else:
                    sx_comp_bot = sx_bot * r_cor
                sx_comp = (sx_comp_top + sx_comp_bot) / 2
            root_fact = _root_fraction(prof.dzsum[comp], prof.dz[comp], rootdepth)

            th_taw = prof.th_fc[comp] - prof.th_wp[comp]
            if et_adj != 1:
                raise ValueError("ETadj other than 1 is undefined in the fork's transpiration")
            th_crit = prof.th_fc[comp] - (th_taw * p_up_sto)

            # soil water stress of the compartment
            if th[comp] >= th_crit:
                ks_comp = 1.0
            elif th[comp] > prof.th_wp[comp]:
                w_rel = (prof.th_fc[comp] - th[comp]) / (prof.th_fc[comp] - prof.th_wp[comp])
                p_rel = (w_rel - p_up[1]) / (p_lo[1] - p_up[1])
                if p_rel <= 0:
                    ks_comp = 1.0
                elif p_rel >= 1:
                    ks_comp = 0.0
                else:
                    ks_comp = 1 - ((np.exp(p_rel * fshape_w[1]) - 1) / exp_fshape_w[1])
                if ks_comp > 1:
                    ks_comp = 1.0
                elif ks_comp < 0:
                    ks_comp = 0.0
            else:
                ks_comp = 0.0

            # aeration stress of the compartment
            if day_submerged >= lag_aer:
                aer_comp = 0.0
            elif th[comp] > (prof.th_s[comp] - (aer / 100)):
                aer_days_comp[comp] = aer_days_comp[comp] + 1
                if aer_days_comp[comp] >= lag_aer:
                    aer_days_comp[comp] = lag_aer
                    f_aer = 0
                else:
                    f_aer = 1
                aer_comp = (prof.th_s[comp] - th[comp]) / (
                    prof.th_s[comp] - (prof.th_s[comp] - (aer / 100))
                )
                if aer_comp < 0:
                    aer_comp = 0.0
                aer_comp = (f_aer + (aer_days_comp[comp] - 1) * aer_comp) / (
                    f_aer + aer_days_comp[comp] - 1
                )
            else:
                aer_comp = 1.0
                aer_days_comp[comp] = 0

            th_to_extract = (to_extract / 1000) / prof.dz[comp]
            if irr_method == 4:
                sink = aer_comp * sx_comp * root_fact
            else:
                if ks_comp == aer_comp:
                    sink = ks_comp * sx_comp * root_fact
                else:
                    sink = min(ks_comp, aer_comp) * sx_comp * root_fact
            if th_to_extract < sink:
                sink = th_to_extract
            # not below air dry
            if (th[comp] - sink) < prof.th_dry[comp]:
                sink = th[comp] - prof.th_dry[comp]
                if sink < 0:
                    sink = 0.0
            th[comp] = th[comp] - sink
            to_extract = to_extract - (sink * 1000 * prof.dz[comp])
            tr_act = tr_act + (sink * 1000 * prof.dz[comp])

        # Net irrigation that refills the root zone to the target (irrigation method 4)
        if (irr_method == 4) and (tr_pot > 0):
            irr_net = 0.0
            (_, dr_zt, dr_rz, taw_zt, taw_rz, th_rz_act, th_rz_s, th_rz_fc, th_rz_wp, th_rz_dry,
             th_rz_aer) = root_zone_dynamic(rzs, prof, th)
            depletion = dr_rz
            taw_state = taw_rz
            th_crit = th_rz_wp + ((net_irr_smt / 100) * (th_rz_fc - th_rz_wp))
            if th_rz_act < th_crit:
                prelayer = 0
                for ii in range(comp_sto):
                    layeri = prof.Layer[ii]
                    if layeri > prelayer:
                        th_crit = prof.th_wp[ii] + (
                            (net_irr_smt / 100) * (prof.th_fc[ii] - prof.th_wp[ii])
                        )
                        prelayer = layeri
                    root_fact = _root_fraction(prof.dzsum[ii], prof.dz[ii], rootdepth)
                    d_wc = root_fact * (th_crit - th[ii]) * 1000 * prof.dz[ii]
                    th[ii] = th[ii] + (d_wc / (1000 * prof.dz[ii]))
                    irr_net = irr_net + d_wc
            irr_net_cum = irr_net_cum + irr_net
        elif (irr_method == 4) and (tr_pot <= 0):
            irr_net = 0.0
        else:
            irr_net = 0.0
            irr_net_cum = 0.0

        tr_act = tr_act + tr_act0

        # No canopy growth without transpiration
        if ((cc - cc_prev) > 0.005) and (tr_act == 0):
            cc = cc_prev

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
    else:
        tr_act = 0.0
        tr_pot0 = 0.0
        tr_pot_ns = 0.0
        irr_net = 0.0
        irr_net_cum = 0.0

    return (tr_act, tr_pot_ns, tr_pot0, irr_net,
            age_days_ns, age_days, day_submerged, surface_storage, aer_days,
            depletion, taw_state, irr_net_cum, cc, tr_ratio)


def call_from_fork(Soil_Profile, Soil_nComp, Soil_zTop, Crop, IrrMngt_IrrMethod, IrrMngt_NetIrrSMT,
                   InitCond, et0, CO2, growing_season, gdd):
    """Drop-in replacement with the fork's arguments: unpacks the crop and the state, calls the
    port, writes the state back and returns what the fork returns."""
    c = InitCond
    (tr_act, tr_pot_ns, tr_pot0, irr_net,
     c.age_days_ns, c.age_days, c.day_submerged, c.surface_storage, c.aer_days,
     c.depletion, c.taw, c.irr_net_cum, c.canopy_cover, c.tr_ratio) = transpiration(
        Soil_Profile, Soil_nComp, Soil_zTop,
        Crop.MaxCanopyCD, Crop.Kcb, Crop.fage, Crop.a_Tr, Crop.TrColdStress, Crop.GDD_up,
        Crop.GDD_lo, Crop.LagAer,
        Crop.Zmin, Crop.Aer, Crop.p_up, Crop.p_lo, Crop.ETadj, Crop.beta, Crop.fshape_w,
        Crop.SxTop, Crop.SxBot,
        *stress_constants(Crop.p_up, Crop.p_lo, Crop.fshape_w),
        IrrMngt_IrrMethod, IrrMngt_NetIrrSMT,
        c.dap, c.delayed_cds, c.age_days_ns, c.ccx_w_ns, c.canopy_cover_adj_ns, c.canopy_cover_ns,
        c.age_days, c.ccx_w, c.canopy_cover_adj, c.canopy_cover,
        c.surface_storage, c.day_submerged, c.aer_days_comp, c.z_root, c.th, c.t_early_sen,
        c.aer_days, c.r_cor,
        c.depletion, c.taw, c.irr_net_cum, c.cc_prev,
        c.tr_ratio, et0, CO2.current_concentration, CO2.ref_concentration, growing_season, gdd,
        root_zone_static(Soil_Profile, float(c.z_root), float(Soil_zTop), float(Crop.Zmin),
                         float(Crop.Aer)))
    c.t_pot = tr_pot0
    return tr_act, tr_pot_ns, tr_pot0, c, irr_net
