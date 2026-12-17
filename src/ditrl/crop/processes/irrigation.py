"""Irrigation: the depth the caller sets for the day (AquaCrop's irrigation method 5), capped by
the largest single and the seasonal amount. A port of `aquacrop.solution.irrigation` for that
method.

The fork also updates the depletion and the total available water of the root zone here, which
other methods use to decide on irrigation; they are part of the state and of the observations.
"""

from numba import njit

from ditrl.crop.processes.root_zone import root_zone_water


@njit(cache=True)
def irrigation(s, c, soil, rz, depth, rain, runoff, growing_season):
    """Irrigation of the day (mm). Updates the depletion (with today's inflows and outflows so
    far), the total available water and the cumulative irrigation of the state."""
    if growing_season:
        _, th_act, dr, _ = root_zone_water(rz, soil.dz, s.th)
        if th_act > rz.rz_th_fc:
            rootdepth = c.Zmin if c.Zmin > s.z_root else s.z_root  # Python's max(z_root, Zmin)
            abv_fc = (th_act - rz.rz_th_fc) * 1000 * rootdepth
        else:
            abv_fc = 0.0
        wc_adj = s.t_pot + s.e_pot - rain + runoff - abv_fc
        s.depletion = dr + wc_adj
        s.taw = rz.rz_taw
        irr = depth if depth < soil.max_irr else soil.max_irr  # Python's min(max_irr, depth)
        irr = irr if irr > 0 else 0.0  # Python's max(0, irr)
        irr_cum = s.irr_cum
    else:
        irr = 0.0
        irr_cum = 0.0
        s.depletion = 0.0
        s.taw = 0.0
    if irr_cum + irr > soil.max_irr_season:
        rest = soil.max_irr_season - irr_cum
        irr = rest if rest > 0 else 0.0
    s.irr_cum = irr_cum + irr
    return irr
