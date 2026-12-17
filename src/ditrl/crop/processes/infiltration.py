"""Infiltration: rain and irrigation enter the soil from the top, compartment by compartment,
limited by the drainage ability and the saturated hydraulic conductivity of each compartment; what
cannot be stored backs up into the compartments above or runs off. A port of
`aquacrop.solution.infiltration` for a field without bunds, where no water stays on the surface.

The fork computes with numpy scalars, which give inf or nan on a division by zero instead of an
error, so the port uses numpy's error model. The fork writes the new water contents into a copy;
here they replace the old ones in place, which gives the same values, because compartment ii
reads its old water content before any new value is written to it.
"""

import numpy as np
from numba import njit


@njit(cache=True, error_model="numpy")
def infiltration(s, soil, flux_out, infl, irr, deep_perc0, runoff0, growing_season):
    """Infiltration of the day's rain `infl` (after runoff) and irrigation `irr` (mm). Changes the
    water contents of the state and `flux_out` (drainage's flux out of each compartment) in place.
    Returns the deep percolation and the runoff of the day, `deep_perc0` and `runoff0` of drainage
    and runoff included, and what infiltrated (mm)."""
    th = s.th
    th_fc_adj = s.th_fc_Adj
    ksat, tau, th_s, th_fc, dz = soil.ksat, soil.tau, soil.th_s, soil.th_fc, soil.dz
    n_comp = th.shape[0]
    infl = max(infl, 0.0)

    # irrigation, reduced by the application efficiency
    if growing_season:
        infl = infl + (irr * (soil.app_eff / 100))

    # the top compartment takes at most its conductivity, the rest runs off
    if infl > ksat[0]:
        to_store = ksat[0]
        runoff_ini = infl - ksat[0]
    else:
        to_store = infl
        runoff_ini = 0.0

    ii = -1
    runoff = 0.0
    if to_store > 0:
        while (to_store > 0) and (ii < n_comp - 1):
            ii = ii + 1
            # saturated drainage ability and drainage factor
            dthdt_s = tau[ii] * (th_s[ii] - th_fc[ii])
            factor = ksat[ii] / (dthdt_s * 1000 * dz[ii])
            # drainage ability required
            dthdt0 = to_store / (1000 * dz[ii])
            if dthdt0 < dthdt_s:
                # water content theta0 that drains at dthdt0
                if dthdt0 <= 0:
                    theta0 = th_fc_adj[ii]
                else:
                    a = 1 + (
                        (dthdt0 * (np.exp(th_s[ii] - th_fc[ii]) - 1))
                        / (tau[ii] * (th_s[ii] - th_fc[ii]))
                    )
                    theta0 = th_fc[ii] + np.log(a)
                # keep theta0 between field capacity and saturation
                if theta0 > th_s[ii]:
                    theta0 = th_s[ii]
                elif theta0 <= th_fc_adj[ii]:
                    theta0 = th_fc_adj[ii]
                    dthdt0 = 0.0
            else:
                theta0 = th_s[ii]
                dthdt0 = dthdt_s

            # maximum flow through compartment ii, limited by its conductivity
            drainmax = factor * dthdt0 * 1000 * dz[ii]
            drainage = drainmax + flux_out[ii]
            if drainage > ksat[ii]:
                drainmax = ksat[ii] - flux_out[ii]

            if theta0 - th[ii] > 0:
                th[ii] = th[ii] + (to_store / (1000 * dz[ii]))
                if th[ii] > theta0:
                    to_store = (th[ii] - theta0) * 1000 * dz[ii]
                    th[ii] = theta0
                else:
                    to_store = 0.0

            flux_out[ii] = flux_out[ii] + to_store

            # water that backs up into the compartments above
            excess = to_store - drainmax
            if excess < 0:
                excess = 0.0
            to_store = to_store - excess

            if excess > 0:
                precomp = ii + 1
                while (excess > 0) and (precomp != 0):
                    precomp = precomp - 1
                    flux_out[precomp] = flux_out[precomp] - excess
                    th[precomp] = th[precomp] + (excess / (dz[precomp] * 1000))
                    if th[precomp] > th_s[precomp]:
                        excess = (th[precomp] - th_s[precomp]) * 1000 * dz[precomp]
                        th[precomp] = th_s[precomp]
                    else:
                        excess = 0.0
                if excess > 0:
                    runoff = runoff + excess

        # what is left below the bottom compartment percolates
        deep_perc = to_store
    else:
        deep_perc = 0.0
        runoff = 0.0

    runoff = runoff + runoff_ini
    deep_perc = deep_perc + deep_perc0
    infl = infl - runoff
    return deep_perc, runoff + runoff0, infl
