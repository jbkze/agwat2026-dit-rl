"""Root zone expansion, compiled: a line-by-line port of `aquacrop.solution.root_development`
(fork 818b781).

The fork runs this function as plain Python on numpy values, so the port repeats numpy's
arithmetic where it differs from CPython's: the thickness of a soil layer is numpy's pairwise sum
over its compartments, and round(depth, 2) on that sum is numpy's rounding. Powers go through the
C library's pow, as np.power does.

The fork also computes a root density factor (rCor) but does not return it, so the port leaves it
out, together with the arguments only that factor needs (SxTop, SxBot, Tpot).

The fork computes the starting depth, the start and the exponent of the growth curve, the shape
term of the stress on expansion and the soil layer that the roots reach first every day, although
they depend on crop and profile parameters only. The port takes them from `root_constants`,
computed once with the same operations, so they are the same bits.
"""

import numpy as np
from numba import b1, f8, i8, njit

from ditrl.crop.processes.germination import first_at_least
from ditrl.crop.pyfloat import c_pow, numpy_round, numpy_sum
from ditrl.crop.processes.water_stress import stress_constants

PROFILE = f8[:]  # one value per soil compartment
LAYERS = i8[:]   # soil layer of each compartment, numbered from 1


@njit(f8(LAYERS, PROFILE, i8), cache=True)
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


@njit(i8(LAYERS), cache=True)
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


@njit(i8(LAYERS, i8), cache=True)
def _first_compartment(layer, layeri):
    """First compartment of soil layer `layeri`."""
    for i in range(layer.shape[0]):
        if layer[i] == layeri:
            return i
    raise IndexError("soil layer without compartments")


@njit((f8, f8, f8, f8, f8, LAYERS, PROFILE), cache=True, error_model="numpy")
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


# Argument types in the order of the fork's function, with the crop and the profile unpacked and
# the values of root_constants in place of PctZmin, Emergence and fshape_r.
SIGNATURE = (
    f8, i8, f8, f8, f8, f8, f8, f8, f8,                   # crop: Zmin, CalendarType, z_ini, t0,
                                                          #   MaxRooting, Zmax, exponent,
                                                          #   fshape_ex, exp(fshape_ex) - 1
    f8[:], f8[:], f8[:],                                  # crop: p_up, fshape_w, exp(fshape_w) - 1
    LAYERS, PROFILE, PROFILE, PROFILE, PROFILE, PROFILE,  # profile: Layer, dz, dzsum, Penetrability, th_fc, th_wp
    i8, i8, f8, i8,                                       # layers: number, first one below Zmin,
                                                          #   its bottom, its first compartment
    f8, f8, f8, f8, f8, f8, f8[:], f8, f8, b1, f8,        # state: DAP .. Germination, zGW
    f8, b1, i8,                                           # gdd, growing season, water table
)


@njit(f8(*SIGNATURE), cache=True, error_model="numpy")
def root_development(
    zmin, calendar_type, z_ini, t0, max_rooting, zmax, exponent, fshape_ex, exp_fshape_ex,
    p_up, fshape_w, exp_fshape_w,
    layer, dz, dzsum, penetrability, th_fc, th_wp,
    n_layer, layer_zmin, z_soil_zmin, comp_zmin,
    dap, z_root, delayed_cds, gdd_cum, delayed_gdds, tr_ratio, th, cc, cc_ns, germinated, z_gw,
    gdd, growing_season, water_table_presence,
):
    """Rooting depth (m) at the end of the day."""
    z_root_init = z_root * 1.0

    if growing_season == True:  # noqa: E712
        # on the first day of the season the roots start at the minimum depth
        if dap == 1:
            z_root = zmin * 1.0
            z_root_init = zmin * 1.0

        # time since planting, without delays in development
        if calendar_type == 1:
            t_adj = dap - delayed_cds
        else:  # calendar type 2; the fork fails on any other type
            t_adj = gdd_cum - delayed_gdds

        tmax = max_rooting
        if calendar_type == 1:
            t_old = t_adj - 1
        else:
            t_old = t_adj - gdd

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
            layeri = layer_zmin
            z_soil = z_soil_zmin
            layer_comp = comp_zmin
            zr_adj = zmin
            zr_remain = zr - zmin
            delta_z = z_soil - zmin
            end_prof = False
            zr_out = 0.0
            while end_prof == False:  # noqa: E712
                zr_test = zr_adj + (zr_remain * (penetrability[layer_comp] / 100))
                if ((layeri == n_layer) or (penetrability[layer_comp] == 0)
                        or (zr_test <= z_soil)):
                    zr_out = zr_test
                    end_prof = True
                else:
                    zr_adj = z_soil
                    zr_remain = zr_remain - (delta_z / (penetrability[layer_comp] / 100))
                    layeri = layeri + 1
                    layer_comp = _first_compartment(layer, layeri)
                    soil_layer_dz = _layer_thickness(layer, dz, layeri)
                    z_soil = z_soil + soil_layer_dz
                    delta_z = soil_layer_dz
            zr = zr_out
            d_zr = zr - zr_old

        # stomatal water stress slows the expansion
        if tr_ratio < 0.9999:
            if fshape_ex >= 0:
                d_zr = d_zr * tr_ratio
            else:
                f_adj = (np.exp(tr_ratio * fshape_ex) - 1) / exp_fshape_ex
                d_zr = d_zr * f_adj

        # dry soil at the expansion front slows or stops the expansion
        if d_zr > 0.001:
            p_zexp = p_up[1] + ((1 - p_up[1]) / 2)
            zi_tmp = z_root_init + d_zr
            idx = first_at_least(dzsum, zi_tmp)
            taw_prof = th_fc[idx] - th_wp[idx]
            th_thr = th_fc[idx] - (p_zexp * taw_prof)
            if th[idx] < th_thr:
                if th[idx] <= th_wp[idx]:
                    d_zr = 0.0
                else:
                    w_rel = (th_fc[idx] - th[idx]) / taw_prof
                    d_rel = 1 - ((1 - w_rel) / (1 - p_zexp))
                    ks = 1 - ((np.exp(d_rel * fshape_w[1]) - 1) / exp_fshape_w[1])
                    d_zr = d_zr * ks

        # no expansion after early senescence or before germination
        if (cc <= 0) and (cc_ns > 0.5):
            d_zr = 0.0
        if germinated == False:  # noqa: E712
            d_zr = 0.0

        z_root = z_root_init + d_zr

        # roots cannot grow below the water table
        if (water_table_presence == 1) and (z_gw > 0):
            if z_root > z_gw:
                z_root = z_gw
                if z_root < zmin:
                    z_root = zmin
    else:
        z_root = 0.0
    return z_root


def call_from_fork(Crop, prof, NewCond_DAP, NewCond_Zroot, NewCond_DelayedCDs, NewCond_GDDcum,
                   NewCond_DelayedGDDs, NewCond_TrRatio, NewCond_th, NewCond_CC, NewCond_CC_NS,
                   NewCond_Germination, NewCond_rCor, NewCond_Tpot, NewCond_zGW, gdd,
                   growing_season, water_table_presence):
    """Drop-in replacement with the fork's arguments: computes the root_constants, unpacks the
    crop and the profile and returns the depth as a float in the season and as the integer 0
    outside it, as the fork does."""
    (z_ini, t0, exponent, exp_fshape_ex, n_layer, layer_zmin, z_soil_zmin,
     comp_zmin) = root_constants(Crop.Zmin, Crop.PctZmin, Crop.Emergence, Crop.fshape_r,
                                 Crop.fshape_ex, prof.Layer, prof.dz)
    z_root = root_development(
        Crop.Zmin, Crop.CalendarType, z_ini, t0, Crop.MaxRooting, Crop.Zmax, exponent,
        Crop.fshape_ex, exp_fshape_ex, Crop.p_up, Crop.fshape_w,
        stress_constants(Crop.p_up, Crop.p_lo, Crop.fshape_w)[2],
        prof.Layer, prof.dz, prof.dzsum, prof.Penetrability, prof.th_fc, prof.th_wp,
        n_layer, layer_zmin, z_soil_zmin, comp_zmin,
        NewCond_DAP, NewCond_Zroot, NewCond_DelayedCDs, NewCond_GDDcum, NewCond_DelayedGDDs,
        NewCond_TrRatio, NewCond_th, NewCond_CC, NewCond_CC_NS, NewCond_Germination, NewCond_zGW,
        gdd, growing_season, water_table_presence)
    return z_root if growing_season else 0
