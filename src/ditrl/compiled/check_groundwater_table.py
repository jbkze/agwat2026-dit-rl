"""Daily groundwater table check, compiled: a line-by-line port of
`aquacrop.solution.check_groundwater_table` (fork 818b781).

Without a water table the fork returns the field capacities unchanged and no flag, and so does the
adapter. With a water table, field capacity rises towards saturation in the compartments close to
it. Every arithmetic operation keeps the order of the fork, because the results must match it bit
for bit.
"""

import numpy as np
from numba import f8, njit

from ditrl.compiled.fastpow import pow64  # CPython's ** (see fastpow)

PROFILE = f8[:]  # one value per soil compartment

SIGNATURE = (PROFILE, PROFILE, PROFILE, f8)  # zMid, th_fc, th_s, z_gw


@njit(SIGNATURE, cache=True)
def check_groundwater_table(z_mid, th_fc, th_s, z_gw):
    """Adjusted field capacity of every compartment for a water table at depth `z_gw`, and whether
    the water table lies within the profile: 1 or 0, or -1 where the fork leaves it undefined."""
    wt_in_soil = -1
    if z_gw >= 0:
        wt_in_soil = 0
        for ii in range(z_mid.shape[0]):
            if z_mid[ii] >= z_gw:
                wt_in_soil = 1

    compi = z_mid.shape[0] - 1
    thfc_adj = np.zeros(compi + 1)
    while compi >= 0:
        if th_fc[compi] <= 0.1:
            xmax = 1.0
        else:
            if th_fc[compi] >= 0.3:
                xmax = 2.0
            else:
                pf = 2 + 0.3 * (th_fc[compi] - 0.1) / 0.2
                xmax = (np.exp(pf * np.log(10))) / 100

        if (z_gw < 0) or ((z_gw - z_mid[compi]) >= xmax):
            for ii in range(compi + 1):
                thfc_adj[ii] = th_fc[ii]
            compi = -1
        else:
            if th_fc[compi] >= th_s[compi]:
                thfc_adj[compi] = th_fc[compi]
            else:
                if z_mid[compi] >= z_gw:
                    thfc_adj[compi] = th_s[compi]
                else:
                    dv = th_s[compi] - th_fc[compi]
                    dfc = (dv / (xmax * xmax)) * pow64(z_mid[compi] - (z_gw - xmax), 2.0)
                    thfc_adj[compi] = th_fc[compi] + dfc
            compi = compi - 1

    return thfc_adj, wt_in_soil


def call_from_fork(prof, new_cond_z_gw, new_cond_th, new_cond_th_fc_adj, water_table_presence,
                   z_gw):
    """Drop-in replacement with the fork's arguments: the field capacities unchanged and no flag
    without a water table, otherwise the port."""
    if water_table_presence != 1:
        return new_cond_th_fc_adj, None
    assert len(prof.Comp) == len(prof.zMid)
    thfc_adj, wt_in_soil = check_groundwater_table(prof.zMid, prof.th_fc, prof.th_s, z_gw)
    if wt_in_soil < 0:
        raise UnboundLocalError("local variable 'NewCond_WTinSoil' referenced before assignment")
    return thfc_adj, bool(wt_in_soil)
