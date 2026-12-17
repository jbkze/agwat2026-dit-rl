"""Daily drainage, compiled: a line-by-line port of `aquacrop.solution.drainage` (fork 818b781).

Water above field capacity drains downwards, compartment by compartment, limited by the drainage
ability of each compartment and by its saturated hydraulic conductivity. The soil profile comes as
plain arrays per compartment. Every arithmetic operation keeps the order of the fork, because the
results must match it bit for bit.

The fork returns the new water contents and the fluxes in two new arrays of zeros. The port fills
two arrays that the caller passes in, after setting them to zero, so that the daily step needs no
allocation.
"""

import numpy as np
from numba import f8, njit

PROFILE = f8[:]  # one value per soil compartment

SIGNATURE = (
    f8[:], f8[:],                                         # th, th_fc_adj
    PROFILE, PROFILE, PROFILE, PROFILE, PROFILE, PROFILE,  # th_fc, th_s, tau, dz, dzsum, ksat
    f8[:], f8[:],                                         # new th and flux out (filled here)
)


@njit(f8(f8, f8, f8, f8, f8), cache=True, error_model="numpy")
def _drainage_ability(th, th_fc_adj, cth_s, cth_fc, ctau):
    """Drainage ability (m3/m3 per day) of a compartment at water content `th`: the block that the
    fork repeats five times, kept in the same order of operations."""
    if th <= th_fc_adj:
        dthdt = 0.0
    elif th >= cth_s:
        dthdt = ctau * (cth_s - cth_fc)
        if (th - dthdt) < th_fc_adj:
            dthdt = th - th_fc_adj
    else:
        dthdt = (
            ctau
            * (cth_s - cth_fc)
            * ((np.exp(th - cth_fc) - 1) / (np.exp(cth_s - cth_fc) - 1))
        )
        if (th - dthdt) < th_fc_adj:
            dthdt = th - th_fc_adj
    return dthdt


@njit(SIGNATURE, cache=True, error_model="numpy")
def drainage(th_init, th_fc_adj, th_fc, th_s, tau, dz, dzsum, ksat, thnew, flux_out):
    """Drainage of one day. Returns the same values as the fork: the new water contents (in
    `thnew`), the deep percolation (mm) and the flux out of each compartment (mm, in `flux_out`).
    Neither array may be `th_init`."""
    n = th_init.shape[0]
    for ii in range(n):  # np.zeros(n) in the fork
        thnew[ii] = 0.0
        flux_out[ii] = 0.0
    drainsum = 0.0

    for ii in range(n):
        cth_fc = th_fc[ii]
        cth_s = th_s[ii]
        ctau = tau[ii]
        cdz = dz[ii]
        cdzsum = dzsum[ii]
        cksat = ksat[ii]

        # drainage ability of compartment ii
        dthdt = _drainage_ability(th_init[ii], th_fc_adj[ii], cth_s, cth_fc, ctau)

        # drainage from compartment ii (mm)
        draincomp = dthdt * cdz * 1000

        # can compartment ii pass on what drains from the compartments above?
        excess = 0.0
        prethick = cdzsum - cdz
        drainmax = dthdt * 1000 * prethick
        drainability = drainsum <= drainmax

        if drainability:
            # no storage needed
            thnew[ii] = th_init[ii] - dthdt
            drainsum = drainsum + draincomp
            if drainsum > cksat:
                excess = excess + drainsum - cksat
                drainsum = cksat
        else:
            # storage needed: water content thX whose drainage ability equals the inflow
            dthdt = drainsum / (1000 * prethick)
            if dthdt <= 0:
                thx = th_fc_adj[ii]
            elif ctau > 0:
                a = 1 + ((dthdt * (np.exp(cth_s - cth_fc) - 1)) / (ctau * (cth_s - cth_fc)))
                thx = cth_fc + np.log(a)
                if thx < th_fc_adj[ii]:
                    thx = th_fc_adj[ii]
            else:
                thx = cth_s + 0.01

            if thx <= cth_s:
                thnew[ii] = th_init[ii] + (drainsum / (1000 * cdz))
                if thnew[ii] > thx:
                    drainsum = (thnew[ii] - thx) * 1000 * cdz
                    dthdt = _drainage_ability(thx, th_fc_adj[ii], cth_s, cth_fc, ctau)
                    drainsum = drainsum + (dthdt * 1000 * cdz)
                    if drainsum > cksat:
                        excess = excess + drainsum - cksat
                        drainsum = cksat
                    thnew[ii] = thx - dthdt
                elif thnew[ii] > th_fc_adj[ii]:
                    dthdt = _drainage_ability(thnew[ii], th_fc_adj[ii], cth_s, cth_fc, ctau)
                    thnew[ii] = thnew[ii] - dthdt
                    drainsum = dthdt * 1000 * cdz
                    if drainsum > cksat:
                        excess = excess + drainsum - cksat
                        drainsum = cksat
                else:
                    drainsum = 0.0

            elif thx > cth_s:
                thnew[ii] = th_init[ii] + (drainsum / (1000 * cdz))
                if thnew[ii] <= cth_s:
                    if thnew[ii] > th_fc_adj[ii]:
                        dthdt = _drainage_ability(thnew[ii], th_fc_adj[ii], cth_s, cth_fc, ctau)
                        thnew[ii] = thnew[ii] - dthdt
                        drainsum = dthdt * 1000 * cdz
                        if drainsum > cksat:
                            excess = excess + drainsum - cksat
                            drainsum = cksat
                    else:
                        drainsum = 0.0
                elif thnew[ii] > cth_s:
                    # excess above saturation
                    excess = (thnew[ii] - cth_s) * 1000 * cdz
                    dthdt = _drainage_ability(thnew[ii], th_fc_adj[ii], cth_s, cth_fc, ctau)
                    thnew[ii] = cth_s - dthdt
                    draincomp = dthdt * 1000 * cdz
                    drainmax = dthdt * 1000 * prethick
                    if drainmax > excess:
                        drainmax = excess
                    excess = excess - drainmax
                    drainsum = draincomp + drainmax
                    if drainsum > cksat:
                        excess = excess + drainsum - cksat
                        drainsum = cksat

        flux_out[ii] = drainsum

        # store the excess in the compartments above
        if excess > 0:
            precomp = ii + 1
            while (excess > 0) and (precomp != 0):
                precomp = precomp - 1
                if precomp < ii:
                    flux_out[precomp] = flux_out[precomp] - excess
                thnew[precomp] = thnew[precomp] + (excess / (1000 * dz[precomp]))
                if thnew[precomp] > th_s[precomp]:
                    excess = (thnew[precomp] - th_s[precomp]) * 1000 * dz[precomp]
                    thnew[precomp] = th_s[precomp]
                else:
                    excess = 0.0

    deep_perc = drainsum
    return thnew, deep_perc, flux_out


def call_from_fork(prof, th_init, th_fc_adj_init):
    """Drop-in replacement with the fork's arguments: unpacks the profile and calls the port with
    two new arrays for its results."""
    n = len(th_init)
    return drainage(th_init, th_fc_adj_init,
                    prof.th_fc, prof.th_s, prof.tau, prof.dz, prof.dzsum, prof.Ksat,
                    np.zeros(n), np.zeros(n))
