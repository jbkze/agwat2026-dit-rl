"""Surface runoff: the day's rain is split into runoff and infiltration with the curve number
method, the curve number adjusted for the wetness of the top soil. A port of
`aquacrop.solution.rainfall_partition` for a field without bunds whose runoff is not inhibited.

The fork caps the cumulative compartment depths of the soil profile at the curve number depth in
place, so the change persists into every later call and every other process that reads them. The
port changes the state's cumulative depths in the same way.

The curve number of the field, its bounds for dry and wet soil and the weighting factor of each
compartment depend on soil and field parameters only, so `curve_number` and `compartment_weights`
compute them once per site, with the fork's operations.
"""

import numpy as np
from numba import njit

from ditrl.crop.pyfloat import c_pow


@njit(cache=True)
def curve_number(soil_cn, cn_adj_pct):
    """The curve number of the field and its bounds for dry and wet soil."""
    cn = soil_cn * (1 + (cn_adj_pct / 100))
    # round: half to even, as CPython; the fork computes each power and the constant 1e-14 twice,
    # with the same result
    e_14 = np.exp(-14 * np.log(10))
    cn_2 = c_pow(cn, 2.0)
    cn_3 = c_pow(cn, 3.0)
    cn_bot = round(1.4 * e_14 + (0.507 * cn) - (0.00374 * cn_2) + (0.0000867 * cn_3))
    cn_top = round(5.6 * e_14 + (2.33 * cn) - (0.0209 * cn_2) + (0.000076 * cn_3))
    return cn, cn_bot, cn_top


@njit(cache=True)
def compartment_weights(dzsum, z_cn):
    """Weighting factor of each compartment for the wetness of the top soil, from its cumulative
    depth capped at the curve number depth, as `runoff` caps it."""
    weights = np.empty(dzsum.shape[0])
    for ii in range(dzsum.shape[0]):
        depth = dzsum[ii]
        if depth > z_cn:
            depth = z_cn
        weights[ii] = 1.016 * (1 - np.exp(-4.16 * (depth / z_cn)))
    return weights


@njit(cache=True)
def runoff(s, soil, precipitation, growing_season):
    """Runoff and infiltration (mm) of the day's rain, with the field management of the season or
    of the fallow period."""
    if growing_season:
        cn = soil.cn
        cn_bot = soil.cn_bot
        cn_top = soil.cn_top
    else:
        cn = soil.fallow_cn
        cn_bot = soil.fallow_cn_bot
        cn_top = soil.fallow_cn_top
    if soil.adj_cn:
        # compartments that cover the depth of top soil used to adjust the curve number
        dzsum = s.dzsum
        n_deeper = 0
        for ii in range(dzsum.shape[0]):
            if dzsum[ii] >= soil.z_cn:
                n_deeper += 1
        if n_deeper == 0:
            n = soil.n_comp
        else:
            n = soil.n_comp - n_deeper
        n += 1

        # relative wetness of the top soil, from the weighting factor of each compartment
        xx = 0.0
        wet_top = 0.0
        for ii in range(n):
            if dzsum[ii] > soil.z_cn:
                dzsum[ii] = soil.z_cn
            wx = soil.cn_weights[ii]
            wrel = wx - xx
            if wrel < 0:
                wrel = 0.0
            elif wrel > 1:
                wrel = 1.0
            xx = wx
            th = s.th[ii] if s.th[ii] > soil.th_wp[ii] else soil.th_wp[ii]  # max(th_wp, th)
            wet_top = wet_top + (wrel * ((th - soil.th_wp[ii]) / (soil.th_fc[ii] - soil.th_wp[ii])))
        if wet_top > 1:
            wet_top = 1.0
        elif wet_top < 0:
            wet_top = 0.0
        cn = float(round(cn_bot + (cn_top - cn_bot) * wet_top))

    # runoff and infiltration (mm)
    storage = (25400 / cn) - 254
    term = precipitation - ((5 / 100) * storage)
    if term <= 0:
        return 0.0, precipitation
    runoff = c_pow(term, 2.0) / (precipitation + (1 - (5 / 100)) * storage)
    return runoff, precipitation - runoff
