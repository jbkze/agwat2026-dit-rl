"""Daily infiltration, compiled: a line-by-line port of `aquacrop.solution.infiltration` (fork
818b781).

Rain and irrigation enter the soil from the top, compartment by compartment, limited by the
drainage ability and the saturated hydraulic conductivity of each compartment; what cannot be
stored backs up into the compartments above or runs off. The soil profile comes as plain arrays
per compartment. Every arithmetic operation keeps the order of the fork, because the results must
match it bit for bit. The fork computes with numpy scalars, which give inf or nan on a division by
zero instead of an error, so the port uses numpy's error model.

The fork returns the new water contents in a new array, a copy of the old ones. The port fills an
array that the caller passes in, so that the daily step needs no allocation.
"""

import numpy as np
from numba import b1, f8, njit

PROFILE = f8[:]  # one value per soil compartment

SIGNATURE = (
    PROFILE, PROFILE, PROFILE, PROFILE, PROFILE,  # ksat, tau, th_s, th_fc, dz
    f8, f8[:], f8[:],                             # surface storage, th_fc_adj, th
    f8, f8, f8,                                   # infiltration so far, irrigation, efficiency
    b1, f8,                                       # bunds, bund height
    f8[:], f8, f8,                                # flux out (changed in place), deep perc, runoff
    b1,                                           # growing season
    f8[:],                                        # new th (filled here)
)


@njit(SIGNATURE, cache=True, error_model="numpy")
def infiltration(ksat, tau, th_s, th_fc, dz,
                 surface_storage, th_fc_adj, th, infl, irr, app_eff, bunds, z_bund,
                 flux_out, deep_perc0, runoff0, growing_season, thnew):
    """Infiltration of one day. Changes `flux_out` in place and returns the same values as the
    fork: the new water contents (in `thnew`, which may not be `th`), surface storage, deep
    percolation, total runoff, infiltration and `flux_out`."""
    init_surface_storage = surface_storage
    init_th_fc_adj = th_fc_adj
    init_th = th
    for ii in range(th.shape[0]):  # th * 1.0 in the fork
        thnew[ii] = th[ii] * 1.0
    n_comp = thnew.shape[0]
    infl = max(infl, 0.0)

    # irrigation, reduced by the application efficiency
    if growing_season == True:  # noqa: E712
        infl = infl + (irr * (app_eff / 100))

    assert infl >= 0

    # surface storage behind bunds
    if bunds:
        if z_bund > 0.001:
            infl_tot = infl + surface_storage
            if infl_tot > 0:
                if infl_tot > ksat[0]:
                    # infiltration limited by the conductivity of the top compartment
                    to_store = ksat[0]
                    surface_storage = infl_tot - ksat[0]
                else:
                    to_store = infl_tot
                    surface_storage = 0.0
                if surface_storage > (z_bund * 1000):
                    # water overtops the bunds and runs off
                    runoff_ini = surface_storage - (z_bund * 1000)
                    surface_storage = z_bund * 1000
                else:
                    runoff_ini = 0.0
            else:
                to_store = 0.0
                runoff_ini = 0.0
        else:
            # the fork leaves the water to store undefined here and stops with this error
            raise UnboundLocalError("local variable 'ToStore' referenced before assignment")
    else:
        if infl > ksat[0]:
            to_store = ksat[0]
            runoff_ini = infl - ksat[0]
        else:
            to_store = infl
            runoff_ini = 0.0
        surface_storage = 0.0
        # water left behind bunds removed today runs off
        runoff_ini = runoff_ini + init_surface_storage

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
                    theta0 = init_th_fc_adj[ii]
                else:
                    a = 1 + (
                        (dthdt0 * (np.exp(th_s[ii] - th_fc[ii]) - 1))
                        / (tau[ii] * (th_s[ii] - th_fc[ii]))
                    )
                    theta0 = th_fc[ii] + np.log(a)
                # keep theta0 between field capacity and saturation
                if theta0 > th_s[ii]:
                    theta0 = th_s[ii]
                elif theta0 <= init_th_fc_adj[ii]:
                    theta0 = init_th_fc_adj[ii]
                    dthdt0 = 0.0
            else:
                theta0 = th_s[ii]
                dthdt0 = dthdt_s

            # maximum flow through compartment ii, limited by its conductivity
            drainmax = factor * dthdt0 * 1000 * dz[ii]
            drainage = drainmax + flux_out[ii]
            if drainage > ksat[ii]:
                drainmax = ksat[ii] - flux_out[ii]

            diff = theta0 - init_th[ii]
            if diff > 0:
                thnew[ii] = thnew[ii] + (to_store / (1000 * dz[ii]))
                if thnew[ii] > theta0:
                    to_store = (thnew[ii] - theta0) * 1000 * dz[ii]
                    thnew[ii] = theta0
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
                    thnew[precomp] = thnew[precomp] + (excess / (dz[precomp] * 1000))
                    if thnew[precomp] > th_s[precomp]:
                        excess = (thnew[precomp] - th_s[precomp]) * 1000 * dz[precomp]
                        thnew[precomp] = th_s[precomp]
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

    # surface storage behind bunds
    if runoff > runoff_ini:
        if bunds:
            if z_bund > 0.001:
                surface_storage = surface_storage + (runoff - runoff_ini)
                if surface_storage > (z_bund * 1000):
                    runoff = runoff_ini + (surface_storage - (z_bund * 1000))
                    surface_storage = z_bund * 1000
                else:
                    runoff = runoff_ini

    deep_perc = deep_perc + deep_perc0
    infl = infl - runoff
    runoff_tot = runoff + runoff0
    return thnew, surface_storage, deep_perc, runoff_tot, infl, flux_out


def call_from_fork(prof, surface_storage, th_fc_adj, th, infl, irr, app_eff, bunds, z_bund,
                   flux_out, deep_perc0, runoff0, growing_season):
    """Drop-in replacement with the fork's arguments: unpacks the profile and calls the port with
    a new array for the new water contents."""
    return infiltration(prof.Ksat, prof.tau, prof.th_s, prof.th_fc, prof.dz,
                        surface_storage, th_fc_adj, th, infl, irr, app_eff, bunds, z_bund,
                        flux_out, deep_perc0, runoff0, growing_season, np.empty(len(th)))
