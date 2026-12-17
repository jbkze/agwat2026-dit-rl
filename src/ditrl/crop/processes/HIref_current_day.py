"""Reference harvest index of the day, compiled: a line-by-line port of
`aquacrop.solution.HIref_current_day` (fork 818b781).

The reference harvest index has no adjustment for stress. Crop parameters enter as plain numbers.
Every arithmetic operation keeps the order of the fork, because the results must match it bit for
bit.
"""

import numpy as np
from numba import b1, f8, i8, njit

SIGNATURE = (
    f8, f8, i8, i8, b1, f8, f8, f8,   # state: HIref, HIfinal, DAP, DelayedCDs, YieldForm,
                                      #   PctLagPhase, CC, CCxW
    f8, i8, f8, f8, f8, i8, f8, f8,   # crop: HIstartCD, CropType, HIini, HI0, HIGC, tLinSwitch,
                                      #   dHILinear, YldFormCD
    b1,                               # growing season
)


@njit(SIGNATURE, cache=True)
def HIref_current_day(
    hi_ref, hi_final, dap, delayed_cds, yield_form, pct_lag_phase, cc, ccx_w,
    hi_start_cd, crop_type, hi_ini, hi0, higc, t_lin_switch, dhi_linear, yld_form_cd,
    growing_season,
):
    """Reference harvest index, yield formation flag and percent of the lag phase, as the fork."""
    if growing_season == True:  # noqa: E712
        # yield formation period
        t_adj = dap - delayed_cds
        if t_adj > hi_start_cd:
            yield_form = True
        else:
            yield_form = False

        hit = dap - delayed_cds - hi_start_cd - 1
        if hit <= 0:
            hi_ref = 0.0
            pct_lag_phase = 0.0
        else:
            if (crop_type == 1) or (crop_type == 2):
                # leafy vegetable or root/tuber: logistic growth without linear switch
                pct_lag_phase = 100.0
                hi_ref = (hi_ini * hi0) / (
                    hi_ini + (hi0 - hi_ini) * np.exp(-higc * hit))
                if hi_ref >= (0.9799 * hi0):
                    hi_ref = hi0
            elif crop_type == 3:
                # fruit or grain: logistic build-up until the linear switch
                if hit < t_lin_switch:
                    pct_lag_phase = 100 * (hit / t_lin_switch)
                    hi_ref = (hi_ini * hi0) / (
                        hi_ini + (hi0 - hi_ini) * np.exp(-higc * hit))
                else:
                    pct_lag_phase = 100.0
                    hi_ref = (hi_ini * hi0) / (hi_ini
                        + (hi0 - hi_ini) * np.exp(-higc * t_lin_switch))
                    hi_ref = hi_ref + (dhi_linear * (hit - t_lin_switch))
            # limit and round off
            if hi_ref > hi0:
                hi_ref = hi0
            elif hi_ref <= (hi_ini + 0.004):
                hi_ref = 0.0
            elif (hi0 - hi_ref) < 0.004:
                hi_ref = hi0
            # inadequate photosynthesis; the changed HIfinal is not returned, as in the fork
            if (hi_final == hi0) and (hit <= yld_form_cd) and (cc <= 0.05) and (
                ccx_w > 0) and (cc < ccx_w) and (crop_type == 2 or crop_type == 3):
                hi_final = hi_ref
            if hi_ref > hi_final:
                hi_ref = hi_final
    else:
        hi_ref = 0.0
    return hi_ref, yield_form, pct_lag_phase


def call_from_fork(NewCond_HIref, NewCond_HIfinal, NewCond_DAP, NewCond_DelayedCDs,
                   NewCond_YieldForm, NewCond_PctLagPhase, NewCond_CC, NewCond_CCxW, Crop,
                   growing_season):
    """Drop-in replacement with the fork's arguments: unpacks the crop and calls the port."""
    return HIref_current_day(
        NewCond_HIref, NewCond_HIfinal, NewCond_DAP, NewCond_DelayedCDs, NewCond_YieldForm,
        NewCond_PctLagPhase, NewCond_CC, NewCond_CCxW,
        Crop.HIstartCD, Crop.CropType, Crop.HIini, Crop.HI0, Crop.HIGC, Crop.tLinSwitch,
        Crop.dHILinear, Crop.YldFormCD, growing_season)
