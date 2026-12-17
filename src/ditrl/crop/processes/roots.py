"""Root development: the rooting depth at the end of the day. A port of
`aquacrop.solution.root_development` for a crop calendar in days.

The fork runs this function as plain Python on numpy values, so the port repeats numpy's
arithmetic where it differs from CPython's: the thickness of a soil layer is numpy's pairwise sum
over its compartments, and round(depth, 2) on that sum is numpy's rounding. Powers go through the
C library's pow, as np.power does.

The fork also computes a root density factor (rCor) but does not return it, so the port leaves it
out.

The fork computes the starting depth, the start and the exponent of the growth curve, the shape
term of the stress on expansion and the soil layer that the roots reach first every day, although
they depend on crop and profile parameters only. `root_constants` computes them once per season,
with the same operations, so they are the same bits.
"""

import numpy as np
from numba import njit

from ditrl.crop.processes.root_zone import first_at_least
from ditrl.crop.pyfloat import c_pow, numpy_round, numpy_sum


@njit(cache=True)
def _layer_thickness(layer, dz, layeri):
    """Thickness of soil layer `layeri`: prof.dz[prof.Layer == layeri].sum() in the fork. A layer
    whose compartments follow each other, as in every profile the fork builds, is summed in place
    as a view of `dz`; any other layer is gathered into an array first."""
    n = 0
    first = -1
    last = -1
    for i in range(layer.shape[0]):
        if layer[i] == layeri:
            if n == 0:
                first = i
            last = i
            n += 1
    if last - first + 1 == n:
        return numpy_sum(dz[first:last + 1])
    parts = np.empty(n)
    n = 0
    for i in range(layer.shape[0]):
        if layer[i] == layeri:
            parts[n] = dz[i]
            n += 1
    return numpy_sum(parts)


@njit(cache=True)
def _number_of_layers(layer):
    """Number of distinct soil layers: np.unique(prof.Layer).shape[0] in the fork."""
    n = 0
    for i in range(layer.shape[0]):
        seen = False
        for j in range(i):
            if layer[j] == layer[i]:
                seen = True
                break
        if not seen:
            n += 1
    return n


@njit(cache=True)
def _first_compartment(layer, layeri):
    """First compartment of soil layer `layeri`."""
    for i in range(layer.shape[0]):
        if layer[i] == layeri:
            return i
    raise IndexError("soil layer without compartments")


@njit(cache=True, error_model="numpy")
def root_constants(zmin, pct_zmin, emergence, fshape_r, fshape_ex, layer, dz):
    """The values of root_development that depend on crop and profile parameters only: the root
    depth at the start (m), the start of the growth curve, its exponent, exp(fshape_ex) - 1, the
    number of soil layers, and the first layer whose bottom lies below the minimum root depth,
    with the depth of that bottom (m) and the layer's first compartment."""
    z_ini = zmin * (pct_zmin / 100)
    t0 = np.rint(emergence / 2)  # CPython's round(x) without digits, halfway cases to even
    exponent = 1 / fshape_r
    exp_fshape_ex = np.exp(fshape_ex) - 1
    n_layer = _number_of_layers(layer)
    layeri = 1
    z_soil = _layer_thickness(layer, dz, layeri)
    while (numpy_round(z_soil, 2) <= zmin) and (layeri < n_layer):
        layeri = layeri + 1
        z_soil = z_soil + _layer_thickness(layer, dz, layeri)
    return (z_ini, t0, exponent, exp_fshape_ex, n_layer, layeri, z_soil,
            _first_compartment(layer, layeri))


@njit(cache=True, error_model="numpy")
def root_development(s, c, soil, growing_season):
    """The rooting depth (m) at the end of the day, into the state."""
    if not growing_season:
        s.z_root = 0.0
        return
    zmin = c.Zmin
    zmax = c.Zmax
    z_ini = c.root_z_ini
    t0 = c.root_t0
    tmax = c.MaxRooting
    exponent = c.root_exponent
    z_root_init = s.z_root * 1.0
    # on the first day of the season the roots start at the minimum depth
    if s.dap == 1:
        z_root_init = zmin * 1.0

    # time since planting without delays in development, today and the day before
    t_adj = s.dap - s.delayed_cds
    t_old = t_adj - 1

    # potential root depth on the previous day
    if t_old >= tmax:
        zr_old = zmax
    elif t_old <= t0:
        zr_old = z_ini
    else:
        x = (t_old - t0) / (tmax - t0)
        zr_old = z_ini + (zmax - z_ini) * c_pow(x, exponent)
    if zr_old < zmin:
        zr_old = zmin

    # potential root depth on the current day
    if t_adj >= tmax:
        zr = zmax
    elif t_adj <= t0:
        zr = z_ini
    else:
        x = (t_adj - t0) / (tmax - t0)
        zr = z_ini + (zmax - z_ini) * c_pow(x, exponent)
    if zr < zmin:
        zr = zmin
    d_zr = zr - zr_old

    # restrictive soil layers slow the expansion, from the first layer below Zmin on
    if zr > zmin:
        penetrability = soil.penetrability
        layeri = c.root_layer
        z_soil = c.root_z_soil
        layer_comp = c.root_comp
        zr_adj = zmin
        zr_remain = zr - zmin
        delta_z = z_soil - zmin
        while True:
            zr_test = zr_adj + (zr_remain * (penetrability[layer_comp] / 100))
            if ((layeri == c.root_n_layer) or (penetrability[layer_comp] == 0)
                    or (zr_test <= z_soil)):
                break
            zr_adj = z_soil
            zr_remain = zr_remain - (delta_z / (penetrability[layer_comp] / 100))
            layeri = layeri + 1
            layer_comp = _first_compartment(soil.layer, layeri)
            soil_layer_dz = _layer_thickness(soil.layer, soil.dz, layeri)
            z_soil = z_soil + soil_layer_dz
            delta_z = soil_layer_dz
        zr = zr_test
        d_zr = zr - zr_old

    # stomatal water stress slows the expansion
    tr_ratio = s.tr_ratio
    if tr_ratio < 0.9999:
        if c.fshape_ex >= 0:
            d_zr = d_zr * tr_ratio
        else:
            f_adj = (np.exp(tr_ratio * c.fshape_ex) - 1) / c.root_exp_fshape_ex
            d_zr = d_zr * f_adj

    # dry soil at the expansion front slows or stops the expansion
    if d_zr > 0.001:
        p_zexp = c.p_up[1] + ((1 - c.p_up[1]) / 2)
        zi_tmp = z_root_init + d_zr
        idx = first_at_least(s.dzsum, zi_tmp)
        th = s.th[idx]
        th_fc = soil.th_fc[idx]
        th_wp = soil.th_wp[idx]
        taw_prof = th_fc - th_wp
        th_thr = th_fc - (p_zexp * taw_prof)
        if th < th_thr:
            if th <= th_wp:
                d_zr = 0.0
            else:
                w_rel = (th_fc - th) / taw_prof
                d_rel = 1 - ((1 - w_rel) / (1 - p_zexp))
                ks = 1 - ((np.exp(d_rel * c.fshape_w[1]) - 1) / c.exp_fshape_w[1])
                d_zr = d_zr * ks

    # no expansion after early senescence or before germination
    if (s.canopy_cover <= 0) and (s.canopy_cover_ns > 0.5):
        d_zr = 0.0
    if not s.germination:
        d_zr = 0.0
    s.z_root = z_root_init + d_zr
