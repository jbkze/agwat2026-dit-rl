"""Growth stage of the crop, compiled: a line-by-line port of `aquacrop.solution.growth_stage`
(fork 818b781). The stage is used only for the soil moisture thresholds of irrigation."""

from numba import b1, f8, i8, njit


@njit(i8(i8, i8, f8, f8, f8, f8, f8, f8, f8, b1), cache=True)
def growth_stage(stage, calendar_type, dap, delayed_cds, gdd_cum, delayed_gdds,
                 canopy_10pct, max_canopy, senescence, growing_season):
    """Growth stage 1 to 4 in the season, 0 outside it. `stage` is the current stage, kept if the
    time since planting compares with no threshold (not a number)."""
    if growing_season == True:  # noqa: E712
        if calendar_type == 1:
            t_adj = dap - delayed_cds
        else:  # calendar type 2; the fork fails on any other type
            t_adj = gdd_cum - delayed_gdds
        if t_adj <= canopy_10pct:
            stage = 1
        elif t_adj <= max_canopy:
            stage = 2
        elif t_adj <= senescence:
            stage = 3
        elif t_adj > senescence:
            stage = 4
    else:
        stage = 0
    return stage


def call_from_fork(Crop, InitCond, growing_season):
    """Drop-in replacement with the fork's arguments: sets the stage on the state and returns it."""
    InitCond.growth_stage = growth_stage(
        InitCond.growth_stage, Crop.CalendarType, InitCond.dap, InitCond.delayed_cds,
        InitCond.gdd_cum, InitCond.delayed_gdds, Crop.Canopy10Pct, Crop.MaxCanopy, Crop.Senescence,
        growing_season)
    return InitCond
