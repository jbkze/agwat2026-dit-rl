"""Daily rainfall partition, compiled: a line-by-line port of
`aquacrop.solution.rainfall_partition` (fork 818b781).

Rain is split into surface runoff and infiltration with the curve number method, the curve number
adjusted for the wetness of the top soil. Every arithmetic operation keeps the order of the fork,
because the results must match it bit for bit.

The fork caps the cumulative compartment depths `dzsum` of the soil profile at the curve number
depth in place, so the change persists into every later call and every other function that reads
the profile. The port changes the same array in the same way.

The fork computes the curve number of the field, its bounds for dry and wet soil and the weighting
factor of each compartment every day, although they depend on soil and field parameters only. The
port takes them from `curve_number` and `compartment_weights`, computed once with the same
operations, so they are the same bits.
"""

import numpy as np
from numba import b1, f8, i8, njit

from ditrl.compiled.pyfloat import c_pow  # CPython's ** (see pyfloat)

PROFILE = f8[:]  # one value per soil compartment


@njit(cache=True)
def curve_number(soil_cn, cn_adj_pct):
    """The curve number of the field and its bounds for dry and wet soil."""
    cn = soil_cn * (1 + (cn_adj_pct / 100))
    # round: half to even, as CPython; the fork computes each power and the constant 1e-14 twice,
    # with the same result
    e_14 = np.exp(-14 * np.log(10))
    cn_2 = c_pow(cn, 2.0)
    cn_3 = c_pow(cn, 3.0)
    cn_bot = round(
        1.4 * e_14
        + (0.507 * cn)
        - (0.00374 * cn_2)
        + (0.0000867 * cn_3)
    )
    cn_top = round(
        5.6 * e_14
        + (2.33 * cn)
        - (0.0209 * cn_2)
        + (0.000076 * cn_3)
    )
    return cn, cn_bot, cn_top


@njit(cache=True)
def compartment_weights(dzsum, z_cn):
    """Weighting factor of each compartment for the wetness of the top soil, from its cumulative
    depth capped at the curve number depth, as rainfall_partition caps it."""
    weights = np.empty(dzsum.shape[0])
    for ii in range(dzsum.shape[0]):
        depth = dzsum[ii]
        if depth > z_cn:
            depth = z_cn
        weights[ii] = 1.016 * (1 - np.exp(-4.16 * (depth / z_cn)))
    return weights


SIGNATURE = (
    f8, f8[:], i8,               # precipitation, th, days submerged
    b1, b1, f8,                  # field: runoff inhibited, bunds, bund height
    f8, i8, i8,                  # curve number of the field, its bounds (curve_number)
    f8, f8, i8,                  # soil: adjust the curve number?, its depth, number of compartments
    PROFILE, PROFILE,            # dzsum (changed in place, as in the fork), compartment_weights
    PROFILE, PROFILE,            # th_wp, th_fc
)


@njit(SIGNATURE, cache=True)
def rainfall_partition(precipitation, th, day_submerged, sr_inhb, bunds, z_bund, cn, cn_bot,
                       cn_top, adj_cn, z_cn, n_comp, dzsum, weights, th_wp, th_fc):
    """Runoff and infiltration (mm) of one day, and the number of days the field is submerged,
    as the fork returns them."""
    if (sr_inhb == False) and ((bunds == False) or (z_bund < 0.001)):  # noqa: E712
        # surface runoff is not inhibited and no bunds are on the field
        day_submerged = 0
        if adj_cn == 1:
            # compartments that cover the depth of top soil used to adjust the curve number
            n_deeper = 0
            for ii in range(dzsum.shape[0]):
                if dzsum[ii] >= z_cn:
                    n_deeper += 1
            if n_deeper == 0:
                comp_sto = n_comp
            else:
                comp_sto = n_comp - n_deeper
            comp_sto += 1

            # relative wetness of the top soil, from the weighting factor of each compartment
            xx = 0.0
            wet_top = 0.0
            for ii in range(comp_sto):
                if dzsum[ii] > z_cn:
                    dzsum[ii] = z_cn
                wx = weights[ii]
                wrel = wx - xx
                if wrel < 0:
                    wrel = 0.0
                elif wrel > 1:
                    wrel = 1.0
                xx = wx
                th_ii = th[ii] if th[ii] > th_wp[ii] else th_wp[ii]  # Python's max(th_wp, th)
                wet_top = wet_top + (wrel * ((th_ii - th_wp[ii]) / (th_fc[ii] - th_wp[ii])))
            if wet_top > 1:
                wet_top = 1.0
            elif wet_top < 0:
                wet_top = 0.0

            cn = float(round(cn_bot + (cn_top - cn_bot) * wet_top))

        # runoff and infiltration (mm)
        s = (25400 / cn) - 254
        term = precipitation - ((5 / 100) * s)
        if term <= 0:
            runoff = 0.0
            infl = precipitation
        else:
            runoff = c_pow(term, 2.0) / (precipitation + (1 - (5 / 100)) * s)
            infl = precipitation - runoff
    else:
        # bunds on the field, so no surface runoff
        runoff = 0.0
        infl = precipitation

    return runoff, infl, day_submerged


def call_from_fork(precipitation, th, day_submerged, sr_inhb, bunds, z_bund, cn_adj_pct,
                   soil_cn, adj_cn, z_cn, n_comp, prof):
    """Drop-in replacement with the fork's arguments: computes the curve numbers and the weights,
    unpacks the profile and calls the port."""
    cn, cn_bot, cn_top = curve_number(float(soil_cn), float(cn_adj_pct))
    return rainfall_partition(precipitation, th, day_submerged, sr_inhb, bunds, z_bund,
                              cn, cn_bot, cn_top, adj_cn, z_cn, n_comp, prof.dzsum,
                              compartment_weights(prof.dzsum, float(z_cn)), prof.th_wp,
                              prof.th_fc)
