"""Germination check, compiled: a line-by-line port of `aquacrop.solution.germination`
(fork 818b781).

The fork rounds products of numpy scalars, and `round` on a numpy scalar is numpy's rounding
(scale, round to the nearest integer, scale back), not CPython's, so the port does the same.
"""

from numba import b1, f8, i8, njit

from ditrl.compiled.pyfloat import numpy_round  # numpy's round on numpy scalars (see pyfloat)

PROFILE = f8[:]  # one value per soil compartment


@njit(i8(f8[:], f8), cache=True)
def first_at_least(values, bound):
    """Index of the first value >= bound, as np.argwhere(values >= bound)[0] in the fork."""
    for i in range(values.shape[0]):
        if values[i] >= bound:
            return i
    raise IndexError("no value reaches the bound")


@njit((b1, b1, f8, f8, f8[:], f8, PROFILE, PROFILE, PROFILE, PROFILE, f8, f8, f8, b1),
      cache=True)
def germination(germinated, protected_seed, delayed_cds, delayed_gdds, th, z_germ,
                dz, dzsum, th_fc, th_wp, germ_thr, plant_method, gdd, growing_season):
    """Whether the crop has germinated. Returns the germination flag, the seed protection flag
    and the delays in calendar days and degree days, as the fork sets them on the state."""
    if growing_season == True:  # noqa: E712
        if germinated == False:  # noqa: E712
            # first compartment that reaches the depth affecting germination
            comp_sto = first_at_least(dzsum, z_germ)
            wr = 0.0
            wr_fc = 0.0
            wr_wp = 0.0
            for ii in range(comp_sto + 1):
                if dzsum[ii] > z_germ:
                    factor = 1 - ((dzsum[ii] - z_germ) / dz[ii])
                else:
                    factor = 1.0
                wr = wr + numpy_round(factor * 1000 * th[ii] * dz[ii], 3)
                wr_fc = wr_fc + numpy_round(factor * 1000 * th_fc[ii] * dz[ii], 3)
                wr_wp = wr_wp + numpy_round(factor * 1000 * th_wp[ii] * dz[ii], 3)
            if wr < 0:
                wr = 0.0
            wc_prop = 1 - ((wr_fc - wr) / (wr_fc - wr_wp))
            if wc_prop >= germ_thr:
                germinated = True
                # seed protection only for a crop sown as seed
                if plant_method == True:  # noqa: E712
                    protected_seed = True
                else:
                    protected_seed = False
            else:
                delayed_cds = delayed_cds + 1
                delayed_gdds = delayed_gdds + gdd
                protected_seed = False
    else:
        germinated = False
        protected_seed = False
        delayed_cds = 0.0
        delayed_gdds = 0.0
    return germinated, protected_seed, delayed_cds, delayed_gdds


def call_from_fork(InitCond, Soil_zGerm, prof, Crop_GermThr, Crop_PlantMethod, gdd,
                   growing_season):
    """Drop-in replacement with the fork's arguments: writes the results to the state and returns
    it. The delay in calendar days stays an integer, as in the fork."""
    germinated, protected_seed, delayed_cds, delayed_gdds = germination(
        InitCond.germination, bool(InitCond.protected_seed), InitCond.delayed_cds,
        InitCond.delayed_gdds, InitCond.th, Soil_zGerm, prof.dz, prof.dzsum, prof.th_fc,
        prof.th_wp, Crop_GermThr, Crop_PlantMethod, gdd, growing_season)
    InitCond.germination = germinated
    InitCond.protected_seed = protected_seed
    InitCond.delayed_cds = int(delayed_cds)
    InitCond.delayed_gdds = delayed_gdds
    return InitCond
