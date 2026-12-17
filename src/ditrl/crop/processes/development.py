"""Crop development: the growing degree days of a day and the growth stage. Ports of
`aquacrop.solution.growing_degree_day` and `aquacrop.solution.growth_stage`."""

from numba import njit


@njit(cache=True)
def growing_degree_day(c, temp_max, temp_min):
    """Growing degree days of the day by the crop's method (1, 2 or 3 of AquaCrop)."""
    t_upp = c.Tupp
    t_base = c.Tbase
    if c.GDDmethod == 1:
        t_mean = (temp_max + temp_min) / 2
        t_mean = min(t_mean, t_upp)
        t_mean = max(t_mean, t_base)
        gdd = t_mean - t_base
    elif c.GDDmethod == 2:
        temp_max = min(temp_max, t_upp)
        temp_max = max(temp_max, t_base)
        temp_min = min(temp_min, t_upp)
        temp_min = max(temp_min, t_base)
        t_mean = (temp_max + temp_min) / 2
        gdd = t_mean - t_base
    else:  # method 3; the fork fails on any other method
        temp_max = min(temp_max, t_upp)
        temp_max = max(temp_max, t_base)
        temp_min = min(temp_min, t_upp)
        t_mean = (temp_max + temp_min) / 2
        t_mean = max(t_mean, t_base)
        gdd = t_mean - t_base
    return gdd


@njit(cache=True)
def growth_stage(s, c, growing_season):
    """The growth stage 1 to 4 in the season, 0 outside it, into the state. A time since planting
    that compares with no threshold (not a number) keeps the stage."""
    if not growing_season:
        s.growth_stage = 0
        return
    t_adj = s.dap - s.delayed_cds
    if t_adj <= c.Canopy10Pct:
        s.growth_stage = 1
    elif t_adj <= c.MaxCanopy:
        s.growth_stage = 2
    elif t_adj <= c.Senescence:
        s.growth_stage = 3
    elif t_adj > c.Senescence:
        s.growth_stage = 4
