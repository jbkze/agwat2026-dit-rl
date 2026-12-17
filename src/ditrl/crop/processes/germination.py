"""Germination: the crop germinates once the top soil is wet enough; until then its development
is delayed. A port of `aquacrop.solution.germination`.

The fork rounds products of numpy scalars, and `round` on a numpy scalar is numpy's rounding
(scale, round to the nearest integer, scale back), not CPython's, so the port does the same.
"""

from numba import njit

from ditrl.crop.processes.root_zone import first_at_least
from ditrl.crop.pyfloat import numpy_round


@njit(cache=True)
def germination(s, c, soil, gdd, growing_season):
    """Whether the crop has germinated, the protection of the seed and the delays in calendar days
    and degree days, into the state."""
    if not growing_season:
        s.germination = False
        s.protected_seed = False
        s.delayed_cds = 0
        s.delayed_gdds = 0.0
        return
    if s.germination:
        return
    # water in the compartments down to the depth that affects germination
    z_germ = soil.z_germ
    dzsum, dz, th = s.dzsum, soil.dz, s.th
    wr = 0.0
    wr_fc = 0.0
    wr_wp = 0.0
    for ii in range(first_at_least(dzsum, z_germ) + 1):
        if dzsum[ii] > z_germ:
            factor = 1 - ((dzsum[ii] - z_germ) / dz[ii])
        else:
            factor = 1.0
        wr = wr + numpy_round(factor * 1000 * th[ii] * dz[ii], 3)
        wr_fc = wr_fc + numpy_round(factor * 1000 * soil.th_fc[ii] * dz[ii], 3)
        wr_wp = wr_wp + numpy_round(factor * 1000 * soil.th_wp[ii] * dz[ii], 3)
    if wr < 0:
        wr = 0.0
    wc_prop = 1 - ((wr_fc - wr) / (wr_fc - wr_wp))
    if wc_prop >= c.GermThr:
        s.germination = True
        # seed protection only for a crop sown as seed
        s.protected_seed = c.PlantMethod == 1
    else:
        s.delayed_cds = s.delayed_cds + 1
        s.delayed_gdds = s.delayed_gdds + gdd
        s.protected_seed = False
