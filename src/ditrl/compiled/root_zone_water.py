"""The fork's `root_zone_water`, split into the part that depends only on the root depth and the
profile (`root_zone_static`) and the part that reads the water content (`root_zone_dynamic`).

The fork's daily step computes the root zone water up to six times a day with the same root depth
and profile, and every call rounds about a hundred products. Most of them do not involve the
water content, so `_day` computes the static part once per day and passes it on. The arithmetic
is the fork's, operation by operation and in the same order (numba's `round`, as in the fork's
compiled function), so the results are the same bits; `ditrl golden compare --season compiled`
checks it, and `root_zone_water` below composes the two parts for every other caller.
"""

from __future__ import annotations

import numpy as np
from numba import njit, types

# the type of root_zone_static's result, for the ports' signatures
_F = types.float64
_A = types.Array(types.float64, 1, "C")
STATIC = types.Tuple((_F, _A, _F, _F, _F, _F, _F, _F, _F, types.boolean, types.int64, _A, _F, _F))


@njit(cache=True)
def root_zone_static(prof, z_root, z_top, zmin, aer):
    """Everything of root_zone_water that does not depend on the water content th: the root
    depth, the compartments it covers with their fractions, the stored water at saturation, field
    capacity, wilting point, air dry and aeration threshold, and the same for the top soil."""
    rootdepth = round(np.maximum(z_root, zmin), 2)
    comp_sto = 0
    while prof.dzsum[comp_sto] < rootdepth:   # np.argwhere(dzsum >= rootdepth)[0]
        comp_sto += 1
    factors = np.empty(comp_sto + 1)
    wr_s = 0.0
    wr_fc = 0.0
    wr_wp = 0.0
    wr_dry = 0.0
    wr_aer = 0.0
    for ii in range(comp_sto + 1):
        if prof.dzsum[ii] > rootdepth:
            factor = 1 - ((prof.dzsum[ii] - rootdepth) / prof.dz[ii])
        else:
            factor = 1.0
        factors[ii] = factor
        wr_s = wr_s + round(factor * 1000 * prof.th_s[ii] * prof.dz[ii], 2)
        wr_fc = wr_fc + round(factor * 1000 * prof.th_fc[ii] * prof.dz[ii], 2)
        wr_wp = wr_wp + round(factor * 1000 * prof.th_wp[ii] * prof.dz[ii], 2)
        wr_dry = wr_dry + round(factor * 1000 * prof.th_dry[ii] * prof.dz[ii], 2)
        wr_aer = wr_aer + round(factor * 1000 * (prof.th_s[ii] - (aer / 100)) * prof.dz[ii], 2)
    taw_rz = max(wr_fc - wr_wp, 0.0)
    th_rz_s = wr_s / (rootdepth * 1000)
    th_rz_fc = wr_fc / (rootdepth * 1000)
    th_rz_wp = wr_wp / (rootdepth * 1000)
    th_rz_dry = wr_dry / (rootdepth * 1000)
    th_rz_aer = wr_aer / (rootdepth * 1000)
    top = rootdepth > z_top
    comp_top = 0
    factors_top = np.empty(prof.dzsum.shape[0])
    wr_fc_zt = 0.0
    wr_wp_zt = 0.0
    taw_zt = 0.0
    if top:
        ztopdepth = round(z_top, 2)
        for ii in range(prof.dzsum.shape[0]):   # np.sum(dzsum <= ztopdepth)
            if prof.dzsum[ii] <= ztopdepth:
                comp_top += 1
        assert comp_top > 0
        for ii in range(comp_top):
            if prof.dzsum[ii] > ztopdepth:
                factor = 1 - ((prof.dzsum[ii] - ztopdepth) / prof.dz[ii])
            else:
                factor = 1.0
            factors_top[ii] = factor
            wr_fc_zt = wr_fc_zt + (factor * 1000 * prof.th_fc[ii] * prof.dz[ii])
            wr_wp_zt = wr_wp_zt + (factor * 1000 * prof.th_wp[ii] * prof.dz[ii])
        taw_zt = max(wr_fc_zt - wr_wp_zt, 0.0)
    return (rootdepth, factors, wr_fc, taw_rz, th_rz_s, th_rz_fc, th_rz_wp, th_rz_dry, th_rz_aer,
            top, comp_top, factors_top, wr_fc_zt, taw_zt)


@njit(cache=True)
def root_zone_dynamic(static, prof, th):
    """root_zone_water for the water content th, from the static part of the same day."""
    (rootdepth, factors, wr_fc, taw_rz, th_rz_s, th_rz_fc, th_rz_wp, th_rz_dry, th_rz_aer,
     top, comp_top, factors_top, wr_fc_zt, taw_zt) = static
    wr_act = 0.0
    for ii in range(factors.shape[0]):
        wr_act = wr_act + round(factors[ii] * 1000 * th[ii] * prof.dz[ii], 2)
    if wr_act < 0:
        wr_act = 0.0
    dr_rz = min(wr_fc - wr_act, taw_rz)
    th_rz_act = wr_act / (rootdepth * 1000)
    if top:
        wr_act_zt = 0.0
        for ii in range(comp_top):
            wr_act_zt = wr_act_zt + (factors_top[ii] * 1000 * th[ii] * prof.dz[ii])
        if wr_act_zt < 0:
            wr_act_zt = 0.0
        dr_zt = min(wr_fc_zt - wr_act_zt, taw_zt)
        taw_zt_out = taw_zt
    else:
        dr_zt = dr_rz
        taw_zt_out = taw_rz
    return (wr_act, dr_zt, dr_rz, taw_zt_out, taw_rz, th_rz_act, th_rz_s, th_rz_fc, th_rz_wp,
            th_rz_dry, th_rz_aer)


@njit(cache=True)
def root_zone_water(prof, z_root, th, z_top, zmin, aer):
    """The fork's root_zone_water, from the two parts."""
    return root_zone_dynamic(root_zone_static(prof, z_root, z_top, zmin, aer), prof, th)


# Layout of a season's row in SeasonBatch.rz_cache: the key (root depth, Zmin, Aer, top soil
# depth), then the static part, then the cumulative depths it was computed for.
_TOP, _N, _COMP_TOP, _VALUES = 4, 5, 6, 7
_N_VALUES = 9


def cache_width(n_comp: int) -> int:
    """Length of a row of SeasonBatch.rz_cache for a profile of n_comp compartments."""
    return _VALUES + _N_VALUES + 3 * n_comp


@njit(cache=True)
def root_zone_static_cached(prof, z_root, z_top, zmin, aer, row):
    """root_zone_static, kept in `row` from one day to the next. The static part depends only on
    the root depth rounded to centimetres, the profile (whose cumulative depths the runoff may
    cap once) and three crop and soil constants, so it is computed again only when one of them
    changed; the values it returns are the same bits either way."""
    n_comp = prof.dzsum.shape[0]
    at_dzsum = _VALUES + _N_VALUES
    at_f = at_dzsum + n_comp
    at_ft = at_f + n_comp
    rootdepth = round(np.maximum(z_root, zmin), 2)
    same = row[0] == rootdepth and row[1] == zmin and row[2] == aer and row[3] == z_top
    if same:
        for i in range(n_comp):
            if row[at_dzsum + i] != prof.dzsum[i]:
                same = False
                break
    if not same:
        (depth, factors, wr_fc, taw_rz, th_rz_s, th_rz_fc, th_rz_wp, th_rz_dry, th_rz_aer, top,
         comp_top, factors_top, wr_fc_zt, taw_zt) = root_zone_static(prof, z_root, z_top, zmin,
                                                                     aer)
        row[0] = depth
        row[1] = zmin
        row[2] = aer
        row[3] = z_top
        row[_TOP] = 1.0 if top else 0.0
        row[_N] = factors.shape[0]
        row[_COMP_TOP] = comp_top
        values = (wr_fc, taw_rz, th_rz_s, th_rz_fc, th_rz_wp, th_rz_dry, th_rz_aer, wr_fc_zt,
                  taw_zt)
        for i in range(_N_VALUES):
            row[_VALUES + i] = values[i]
        for i in range(n_comp):
            row[at_dzsum + i] = prof.dzsum[i]
            row[at_ft + i] = factors_top[i]
        for i in range(factors.shape[0]):
            row[at_f + i] = factors[i]
    v = _VALUES
    return (row[0], row[at_f:at_f + int(row[_N])], row[v], row[v + 1], row[v + 2], row[v + 3],
            row[v + 4], row[v + 5], row[v + 6], row[_TOP] == 1.0, int(row[_COMP_TOP]),
            row[at_ft:at_ft + n_comp], row[v + 7], row[v + 8])
