"""Growing degree days of one day, compiled: a line-by-line port of
`aquacrop.solution.growing_degree_day` (fork 818b781)."""

from numba import f8, i8, njit


@njit(f8(i8, f8, f8, f8, f8), cache=True)
def growing_degree_day(gdd_method, t_upp, t_base, temp_max, temp_min):
    """Growing degree days of the day by one of AquaCrop's three methods."""
    if gdd_method == 1:
        t_mean = (temp_max + temp_min) / 2
        t_mean = min(t_mean, t_upp)
        t_mean = max(t_mean, t_base)
        gdd = t_mean - t_base
    elif gdd_method == 2:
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


call_from_fork = growing_degree_day  # same arguments and a float result, as in the fork
