"""Biomass: the day's transpiration times the water productivity, lowered in the reproductive
stage. A port of `aquacrop.solution.biomass_accumulation` for a fruit or grain crop.

Division follows numpy's rules (no exception on division by zero), because the fork divides numpy
floats here and then replaces a NaN gain by zero.
"""

import numpy as np
from numba import njit


@njit(cache=True, error_model="numpy")
def biomass_accumulation(s, c, tr, tr_pot, et0, growing_season):
    """The biomass with and without water stress after the day, into the state, from the actual
    and the potential transpiration (mm)."""
    if not growing_season:
        s.biomass = 0.0
        s.biomass_ns = 0.0
        return
    if s.hi_ref > 0:
        # water productivity in the reproductive stage
        if c.Determinant == 1:
            fswitch = s.pct_lag_phase / 100
        else:
            hit = s.dap - s.delayed_cds - c.HIstartCD - 1
            if hit < (c.YldFormCD / 3):
                fswitch = hit / (c.YldFormCD / 3)
            else:
                fswitch = 1.0
        wp_adj = c.WP * (1 - (1 - c.WPy / 100) * fswitch)
    else:
        wp_adj = c.WP
    wp_adj = wp_adj * c.fCO2
    d_b_ns = wp_adj * (tr_pot / et0)
    d_b = wp_adj * (tr / et0)
    if np.isnan(d_b):
        d_b = 0.0
    s.biomass = s.biomass + d_b
    s.biomass_ns = s.biomass_ns + d_b_ns
