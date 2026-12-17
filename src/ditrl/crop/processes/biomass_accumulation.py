"""Daily biomass accumulation, compiled: a line-by-line port of
`aquacrop.solution.biomass_accumulation` (fork 818b781).

Crop parameters enter as plain numbers. Division follows numpy's rules (no exception on division
by zero), because the fork divides numpy floats here and then replaces a NaN gain by zero. Every
arithmetic operation keeps the order of the fork, because the results must match it bit for bit.
"""

import numpy as np
from numba import b1, f8, i8, njit

SIGNATURE = (
    f8, i8, f8, f8, f8, f8, f8,   # crop: HIstartCD, CropType, Determinant, YldFormCD, WP, WPy, fCO2
    i8, i8, f8, f8, f8, f8,       # state: DAP, DelayedCDs, HIref, PctLagPhase, B, B_NS
    f8, f8, f8, b1,               # Tr, TrPot, et0, growing season
)


@njit(SIGNATURE, cache=True, error_model="numpy")
def biomass_accumulation(
    hi_start_cd, crop_type, determinant, yld_form_cd, wp, wpy, f_co2,
    dap, delayed_cds, hi_ref, pct_lag_phase, biomass, biomass_ns,
    tr, tr_pot, et0, growing_season,
):
    """Biomass and biomass without stress after the day, as the fork."""
    if growing_season == True:  # noqa: E712
        hit = dap - delayed_cds - hi_start_cd - 1
        if ((crop_type == 2) or (crop_type == 3)) and (hi_ref > 0):
            # water productivity in the reproductive stage
            if determinant == 1:
                fswitch = pct_lag_phase / 100
            else:
                if hit < (yld_form_cd / 3):
                    fswitch = hit / (yld_form_cd / 3)
                else:
                    fswitch = 1.0
            wp_adj = wp * (1 - (1 - wpy / 100) * fswitch)
        else:
            wp_adj = wp
        wp_adj = wp_adj * f_co2
        d_b_ns = wp_adj * (tr_pot / et0)
        d_b = wp_adj * (tr / et0)
        if np.isnan(d_b) == True:  # noqa: E712
            d_b = 0.0
        biomass = biomass + d_b
        biomass_ns = biomass_ns + d_b_ns
    else:
        biomass = 0.0
        biomass_ns = 0.0
    return biomass, biomass_ns


def call_from_fork(Crop, NewCond_DAP, NewCond_DelayedCDs, NewCond_HIref, NewCond_PctLagPhase,
                   NewCond_B, NewCond_B_NS, Tr, TrPot, et0, growing_season):
    """Drop-in replacement with the fork's arguments: unpacks the crop and calls the port."""
    return biomass_accumulation(
        Crop.HIstartCD, Crop.CropType, Crop.Determinant, Crop.YldFormCD, Crop.WP, Crop.WPy,
        Crop.fCO2,
        NewCond_DAP, NewCond_DelayedCDs, NewCond_HIref, NewCond_PctLagPhase, NewCond_B,
        NewCond_B_NS, Tr, TrPot, et0, growing_season)
