"""Daily capillary rise from a shallow groundwater table, compiled: a line-by-line port of
`aquacrop.solution.capillary_rise` (fork 818b781).

Without a water table the fork returns zero rise without computing anything, and so does the
adapter. With a water table, water rises from the bottom compartment upwards until the maximum
rise is used up, the surface is reached, or a compartment has drained or taken up infiltration
on the same day. Every arithmetic operation keeps the order of the fork, because the results must
match it bit for bit.

The fork also adds up the thickness of every soil layer and walks the layers below the modelled
profile, but that walk never runs (it starts at the last layer, which the fork asserts), so its
sum is never used and the port leaves it out.
"""

import numpy as np
from numba import f8, i8, njit

from ditrl.compiled.fastpow import pow64  # CPython's ** (see fastpow)

PROFILE = f8[:]  # one value per soil compartment

SIGNATURE = (
    PROFILE, PROFILE, PROFILE, PROFILE, PROFILE,  # dz, dzsum, zMid, ksat, aCR
    PROFILE, PROFILE, PROFILE,                    # bCR, th_wp, th_fc
    f8,                                           # shape factor of capillary rise
    f8[:], f8[:], f8[:], f8,                      # th (changed in place), th_fc_adj, flux out, z_gw
)


@njit(f8(f8, f8, f8, f8, f8), cache=True)
def _limit(z_gw, z_bot_mid, ksat, a_cr, b_cr):
    """Maximum capillary rise (mm/day) into a compartment whose middle lies at `z_bot_mid`."""
    if (ksat > 0) and (z_gw > 0) and ((z_gw - z_bot_mid) < 4):
        if z_bot_mid >= z_gw:
            lim = 99.0
        else:
            lim = np.exp((np.log(z_gw - z_bot_mid) - b_cr) / a_cr)
            if lim > 99:
                lim = 99.0
    else:
        lim = 0.0
    return lim


@njit(SIGNATURE, cache=True)
def capillary_rise(dz, dzsum, z_mid, ksat, a_cr, b_cr, th_wp, th_fc, fshape_cr,
                   th, th_fc_adj, flux_out, z_gw):
    """Capillary rise (mm) of one day with a water table at depth `z_gw`. Changes `th` in place,
    as the fork changes the water contents of the model state."""
    n = dz.shape[0]
    z_bot = dzsum[n - 1]
    z_bot_mid = z_mid[n - 1]
    max_cr = _limit(z_gw, z_bot_mid, ksat[n - 1], a_cr[n - 1], b_cr[n - 1])

    compi = n - 1  # start at the bottom compartment
    wcr = 0.0
    # round: half to even, as CPython's round does for numpy scalars and ints
    while (round(max_cr * 1000) > 0) and (compi > -1) and (round(flux_out[compi] * 1000) == 0):
        # driving force
        if (th[compi] >= th_wp[compi]) and (fshape_cr > 0):
            df = 1 - pow64((th[compi] - th_wp[compi]) / (th_fc_adj[compi] - th_wp[compi]),
                           fshape_cr)
            if df > 1:
                df = 1.0
            elif df < 0:
                df = 0.0
        else:
            df = 1.0

        # relative hydraulic conductivity
        th_thr = (th_wp[compi] + th_fc[compi]) / 2
        if th[compi] < th_thr:
            if (th[compi] <= th_wp[compi]) or (th_thr <= th_wp[compi]):
                krel = 0.0
            else:
                krel = (th[compi] - th_wp[compi]) / (th_thr - th_wp[compi])
        else:
            krel = 1.0

        # room for water from capillary rise (numba's round(x, 4) is numpy's, as in the fork)
        dth = round(th_fc_adj[compi] - th[compi], 4)
        if (dth > 0) and ((z_bot - dz[compi] / 2) < z_gw):
            dth_max = krel * df * max_cr / (1000 * dz[compi])
            if dth >= dth_max:
                th[compi] = th[compi] + dth_max
                cr_comp = dth_max * 1000 * dz[compi]
                max_cr = 0.0
            else:
                th[compi] = th_fc_adj[compi]
                cr_comp = dth * 1000 * dz[compi]
                max_cr = (krel * max_cr) - cr_comp
            wcr = wcr + cr_comp

        z_bot = z_bot - dz[compi]
        compi = compi - 1
        if compi > -1:
            z_bot_mid = z_bot - (dz[compi] / 2)
            lim_cr = _limit(z_gw, z_bot_mid, ksat[compi], a_cr[compi], b_cr[compi])
            if max_cr > lim_cr:
                max_cr = lim_cr

    return wcr


def call_from_fork(prof, soil_n_layer, soil_fshape_cr, new_cond, flux_out, water_table_presence):
    """Drop-in replacement with the fork's arguments: zero without a water table, otherwise the
    port on the profile arrays and the model state's water contents."""
    if water_table_presence == 0:
        return new_cond, 0
    if water_table_presence != 1:
        raise UnboundLocalError("local variable 'CrTot' referenced before assignment")
    assert prof.Layer[-1] == soil_n_layer
    cr_tot = capillary_rise(prof.dz, prof.dzsum, prof.zMid, prof.Ksat, prof.aCR, prof.bCR,
                            prof.th_wp, prof.th_fc, soil_fshape_cr,
                            new_cond.th, new_cond.th_fc_Adj, flux_out, new_cond.z_gw)
    return new_cond, cr_tot
