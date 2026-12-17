"""Drainage: water above field capacity drains downwards, compartment by compartment, limited by
the drainage ability of each compartment and by its saturated hydraulic conductivity. A port of
`aquacrop.solution.drainage`.

The fork writes the new water contents into a new array; here they replace the old ones in place,
which gives the same values, because compartment ii reads its old water content before any new
value is written to it.
"""

import numpy as np
from numba import njit


@njit(cache=True, error_model="numpy")
def _drainage_ability(th, th_fc_adj, th_s, th_fc, tau):
    """Drainage ability (m3/m3 per day) of a compartment at water content `th`: the block that the
    fork repeats five times, kept in the same order of operations."""
    if th <= th_fc_adj:
        dthdt = 0.0
    elif th >= th_s:
        dthdt = tau * (th_s - th_fc)
        if (th - dthdt) < th_fc_adj:
            dthdt = th - th_fc_adj
    else:
        dthdt = tau * (th_s - th_fc) * ((np.exp(th - th_fc) - 1) / (np.exp(th_s - th_fc) - 1))
        if (th - dthdt) < th_fc_adj:
            dthdt = th - th_fc_adj
    return dthdt


@njit(cache=True, error_model="numpy")
def drainage(s, soil, flux_out):
    """Drainage of one day: changes the water contents of the state `s`, fills `flux_out` with the
    flux out of each compartment (mm) and returns the deep percolation (mm)."""
    th = s.th
    th_fc_adj = s.th_fc_Adj
    dzsum = s.dzsum
    for ii in range(th.shape[0]):
        flux_out[ii] = 0.0
    drainsum = 0.0

    for ii in range(th.shape[0]):
        th_old = th[ii]
        th_fc = soil.th_fc[ii]
        th_s = soil.th_s[ii]
        tau = soil.tau[ii]
        dz = soil.dz[ii]
        ksat = soil.ksat[ii]

        # drainage ability of compartment ii, and what drains from it (mm)
        dthdt = _drainage_ability(th_old, th_fc_adj[ii], th_s, th_fc, tau)
        draincomp = dthdt * dz * 1000

        # can compartment ii pass on what drains from the compartments above?
        excess = 0.0
        prethick = dzsum[ii] - dz
        drainmax = dthdt * 1000 * prethick
        if drainsum <= drainmax:
            # no storage needed
            th[ii] = th_old - dthdt
            drainsum = drainsum + draincomp
            if drainsum > ksat:
                excess = excess + drainsum - ksat
                drainsum = ksat
        else:
            # storage needed: water content thx whose drainage ability equals the inflow
            dthdt = drainsum / (1000 * prethick)
            if dthdt <= 0:
                thx = th_fc_adj[ii]
            elif tau > 0:
                a = 1 + ((dthdt * (np.exp(th_s - th_fc) - 1)) / (tau * (th_s - th_fc)))
                thx = th_fc + np.log(a)
                if thx < th_fc_adj[ii]:
                    thx = th_fc_adj[ii]
            else:
                thx = th_s + 0.01

            if thx <= th_s:
                th[ii] = th_old + (drainsum / (1000 * dz))
                if th[ii] > thx:
                    drainsum = (th[ii] - thx) * 1000 * dz
                    dthdt = _drainage_ability(thx, th_fc_adj[ii], th_s, th_fc, tau)
                    drainsum = drainsum + (dthdt * 1000 * dz)
                    if drainsum > ksat:
                        excess = excess + drainsum - ksat
                        drainsum = ksat
                    th[ii] = thx - dthdt
                elif th[ii] > th_fc_adj[ii]:
                    dthdt = _drainage_ability(th[ii], th_fc_adj[ii], th_s, th_fc, tau)
                    th[ii] = th[ii] - dthdt
                    drainsum = dthdt * 1000 * dz
                    if drainsum > ksat:
                        excess = excess + drainsum - ksat
                        drainsum = ksat
                else:
                    drainsum = 0.0
            elif thx > th_s:
                th[ii] = th_old + (drainsum / (1000 * dz))
                if th[ii] <= th_s:
                    if th[ii] > th_fc_adj[ii]:
                        dthdt = _drainage_ability(th[ii], th_fc_adj[ii], th_s, th_fc, tau)
                        th[ii] = th[ii] - dthdt
                        drainsum = dthdt * 1000 * dz
                        if drainsum > ksat:
                            excess = excess + drainsum - ksat
                            drainsum = ksat
                    else:
                        drainsum = 0.0
                elif th[ii] > th_s:
                    # excess above saturation
                    excess = (th[ii] - th_s) * 1000 * dz
                    dthdt = _drainage_ability(th[ii], th_fc_adj[ii], th_s, th_fc, tau)
                    th[ii] = th_s - dthdt
                    draincomp = dthdt * 1000 * dz
                    drainmax = dthdt * 1000 * prethick
                    if drainmax > excess:
                        drainmax = excess
                    excess = excess - drainmax
                    drainsum = draincomp + drainmax
                    if drainsum > ksat:
                        excess = excess + drainsum - ksat
                        drainsum = ksat

        flux_out[ii] = drainsum

        # store the excess in the compartments above
        if excess > 0:
            precomp = ii + 1
            while (excess > 0) and (precomp != 0):
                precomp = precomp - 1
                if precomp < ii:
                    flux_out[precomp] = flux_out[precomp] - excess
                th[precomp] = th[precomp] + (excess / (1000 * soil.dz[precomp]))
                if th[precomp] > soil.th_s[precomp]:
                    excess = (th[precomp] - soil.th_s[precomp]) * 1000 * soil.dz[precomp]
                    th[precomp] = soil.th_s[precomp]
                else:
                    excess = 0.0

    return drainsum
