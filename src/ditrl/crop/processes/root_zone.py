"""Water in the root zone: the fork's `root_zone_water`, in two parts, and helpers over the
compartments.

The fork computes the root zone water up to six times a day with the same root depth and profile,
and every call rounds about a hundred products. Most of them do not involve the water content, so
`update_root_zone` computes that part (the root zone) once and keeps it in the season's scratch
record from one day to the next, and `root_zone_water` adds the part that reads the water content.
The arithmetic is the fork's, operation by operation and in the same order (numba's `round`, as in
the fork's compiled function), so the results are the same bits.
"""

import numpy as np
from numba import njit


def root_zone_fields(n_comp: int) -> list:
    """Fields of the root zone in a season's scratch record, for n_comp compartments: the root
    depth, Zmin, Aer and cumulative depths it was computed for, then the root zone itself."""
    return [
        ("rz_depth", np.float64), ("rz_zmin", np.float64), ("rz_aer", np.float64),
        ("rz_dzsum", np.float64, (n_comp,)),
        ("rz_n", np.int64),                       # compartments in the root zone
        ("rz_factors", np.float64, (n_comp,)),    # their fraction inside it
        ("rz_wr_fc", np.float64), ("rz_taw", np.float64), ("rz_th_s", np.float64),
        ("rz_th_fc", np.float64), ("rz_th_wp", np.float64), ("rz_th_dry", np.float64),
        ("rz_th_aer", np.float64),
        ("rz_top", np.bool_),                     # the root zone reaches below the top soil
        ("rz_n_top", np.int64),                   # compartments of the top soil
        ("rz_factors_top", np.float64, (n_comp,)),
        ("rz_wr_fc_top", np.float64), ("rz_taw_top", np.float64),
    ]


@njit(cache=True)
def update_root_zone(rz, soil, dzsum, z_root, zmin, aer):
    """The root zone of the day in the record `rz` (root_zone_fields): computed again only when the
    root depth rounded to centimetres, Zmin, Aer or the cumulative depths changed, which gives the
    same bits as computing it every day."""
    depth = round(np.maximum(z_root, zmin), 2)
    if rz.rz_depth == depth and rz.rz_zmin == zmin and rz.rz_aer == aer:
        same = True
        for i in range(dzsum.shape[0]):
            if rz.rz_dzsum[i] != dzsum[i]:
                same = False
                break
        if same:
            return
    rz.rz_depth = depth
    rz.rz_zmin = zmin
    rz.rz_aer = aer
    for i in range(dzsum.shape[0]):
        rz.rz_dzsum[i] = dzsum[i]
    dz = soil.dz
    n = 0
    while dzsum[n] < depth:   # np.argwhere(dzsum >= rootdepth)[0]
        n += 1
    n += 1
    wr_s = 0.0
    wr_fc = 0.0
    wr_wp = 0.0
    wr_dry = 0.0
    wr_aer = 0.0
    for ii in range(n):
        if dzsum[ii] > depth:
            factor = 1 - ((dzsum[ii] - depth) / dz[ii])
        else:
            factor = 1.0
        rz.rz_factors[ii] = factor
        wr_s = wr_s + round(factor * 1000 * soil.th_s[ii] * dz[ii], 2)
        wr_fc = wr_fc + round(factor * 1000 * soil.th_fc[ii] * dz[ii], 2)
        wr_wp = wr_wp + round(factor * 1000 * soil.th_wp[ii] * dz[ii], 2)
        wr_dry = wr_dry + round(factor * 1000 * soil.th_dry[ii] * dz[ii], 2)
        wr_aer = wr_aer + round(factor * 1000 * (soil.th_s[ii] - (aer / 100)) * dz[ii], 2)
    rz.rz_n = n
    rz.rz_wr_fc = wr_fc
    rz.rz_taw = max(wr_fc - wr_wp, 0.0)
    rz.rz_th_s = wr_s / (depth * 1000)
    rz.rz_th_fc = wr_fc / (depth * 1000)
    rz.rz_th_wp = wr_wp / (depth * 1000)
    rz.rz_th_dry = wr_dry / (depth * 1000)
    rz.rz_th_aer = wr_aer / (depth * 1000)
    # the top soil, if the root zone reaches below it
    top = depth > soil.z_top
    rz.rz_top = top
    n_top = 0
    wr_fc_top = 0.0
    wr_wp_top = 0.0
    taw_top = 0.0
    if top:
        top_depth = round(soil.z_top, 2)
        for ii in range(dzsum.shape[0]):   # np.sum(dzsum <= ztopdepth)
            if dzsum[ii] <= top_depth:
                n_top += 1
        assert n_top > 0
        for ii in range(n_top):
            if dzsum[ii] > top_depth:
                factor = 1 - ((dzsum[ii] - top_depth) / dz[ii])
            else:
                factor = 1.0
            rz.rz_factors_top[ii] = factor
            wr_fc_top = wr_fc_top + (factor * 1000 * soil.th_fc[ii] * dz[ii])
            wr_wp_top = wr_wp_top + (factor * 1000 * soil.th_wp[ii] * dz[ii])
        taw_top = max(wr_fc_top - wr_wp_top, 0.0)
    rz.rz_n_top = n_top
    rz.rz_wr_fc_top = wr_fc_top
    rz.rz_taw_top = taw_top


@njit(cache=True)
def root_zone_water(rz, dz, th):
    """Water in the root zone `rz` at the water contents th: the water stored (mm), its share of
    the root zone's volume, the depletion of the root zone and the depletion of the top soil (the
    root zone's own if it does not reach below the top soil)."""
    wr_act = 0.0
    for ii in range(rz.rz_n):
        wr_act = wr_act + round(rz.rz_factors[ii] * 1000 * th[ii] * dz[ii], 2)
    if wr_act < 0:
        wr_act = 0.0
    dr = min(rz.rz_wr_fc - wr_act, rz.rz_taw)
    th_act = wr_act / (rz.rz_depth * 1000)
    dr_top = dr
    if rz.rz_top:
        wr_act_top = 0.0
        for ii in range(rz.rz_n_top):
            wr_act_top = wr_act_top + (rz.rz_factors_top[ii] * 1000 * th[ii] * dz[ii])
        if wr_act_top < 0:
            wr_act_top = 0.0
        dr_top = min(rz.rz_wr_fc_top - wr_act_top, rz.rz_taw_top)
    return wr_act, th_act, dr, dr_top


@njit(cache=True)
def stress_depletion(rz, dr, dr_top):
    """Depletion and total available water (mm) that the water stress follows, from the
    depletions of root_zone_water: of the root zone or of the top soil, whichever is relatively
    wetter."""
    taw_top = rz.rz_taw_top if rz.rz_top else rz.rz_taw
    if (dr / rz.rz_taw) <= (dr_top / taw_top):
        return dr, rz.rz_taw
    return dr_top, taw_top


@njit(cache=True)
def first_at_least(values, bound):
    """Index of the first value >= bound, as np.argwhere(values >= bound)[0] in the fork."""
    for i in range(values.shape[0]):
        if values[i] >= bound:
            return i
    raise IndexError("no value reaches the bound")
