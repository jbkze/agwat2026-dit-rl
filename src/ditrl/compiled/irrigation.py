"""Daily irrigation decision, compiled: a line-by-line port of `aquacrop.solution.irrigation`
(fork 818b781).

The depth applied today follows the irrigation method: none, a soil moisture threshold, a fixed
interval, a schedule, net irrigation (applied later in the day step) or a depth set from outside.
The fork's own compiled `root_zone_water` gives the depletion of the root zone. Every arithmetic
operation keeps the order of the fork, because the results must match it bit for bit.
"""

from numba import b1, f8, i8, njit, types

import ditrl.sites  # noqa: F401  (sets the fork's DEVELOPMENT mode before aquacrop is imported)
from aquacrop.entities.soilProfile import SoilProfileNT, SoilProfileNT_spec
from ditrl.compiled.root_zone_water import STATIC, root_zone_dynamic, root_zone_static

# the fork's soil profile tuple as it arrives: contiguous arrays (the fork's own signature for it
# allows any layout, which a contiguous argument does not match)
PROFILE_TUPLE = types.NamedTuple(
    tuple(types.Array(kind.dtype, 1, "C") for _, kind in SoilProfileNT_spec), SoilProfileNT)

SIGNATURE = (
    i8, f8[:], f8, f8, i8, f8[:], f8, f8,  # management: method, SMT .. depth, seasonal maximum
    f8, f8, f8, f8, f8, f8[:], i8, i8,     # state: growth stage .. th, DAP, time step counter
    f8, f8,                                # crop: Zmin, Aer
    PROFILE_TUPLE, f8, b1,                 # profile, top soil depth, growing season
    f8, f8,                                # rain, runoff
    STATIC,                                # root zone of the day (root_zone_static)
)


@njit(SIGNATURE, cache=True)
def irrigation(irr_method, smt, app_eff, max_irr, irr_interval, schedule, depth, max_irr_season,
               growth_stage, irr_cum, e_pot, t_pot, z_root, th, dap, time_step_counter,
               crop_zmin, crop_aer, prof, z_top, growing_season, rain, runoff, rzs):
    """Irrigation of one day. Returns the same values as the fork: depletion, total available
    water, cumulative irrigation and today's irrigation (mm)."""
    if growing_season == True:  # noqa: E712
        (wr_act, dr_zt, dr_rz, taw_zt, taw_rz, th_rz_act, th_rz_s, th_rz_fc, th_rz_wp, th_rz_dry,
         th_rz_aer) = root_zone_dynamic(rzs, prof, th)
        # depletion and available water of the root zone trigger irrigation
        dr = dr_rz
        taw = taw_rz
        # adjustment for inflows and outflows on the current day
        if th_rz_act > th_rz_fc:
            rootdepth = crop_zmin if crop_zmin > z_root else z_root  # Python's max(z_root, Zmin)
            abv_fc = (th_rz_act - th_rz_fc) * 1000 * rootdepth
        else:
            abv_fc = 0.0
        wc_adj = t_pot + e_pot - rain + runoff - abv_fc
        depletion = dr + wc_adj
        taw_out = taw

        if dap == 1:
            growth_stage = 1.0

        if irr_method == 0:
            irr = 0.0
        elif irr_method == 1:
            dr = depletion / taw_out
            index = int(growth_stage) - 1
            if dr > 1 - smt[index] / 100:
                # the fork computes the requirement but applies a fixed 15 mm
                irr = 15.0
            else:
                irr = 0.0
        elif irr_method == 2:  # fixed interval
            dr = depletion
            n_days = dap - 1
            if n_days % irr_interval == 0:
                irr_req = dr if dr > 0 else 0.0  # Python's max(0, dr)
                eff_adj = ((100 - app_eff) + 100) / 100
                irr_req = irr_req * eff_adj
                irr = irr_req if irr_req < max_irr else max_irr  # Python's min(max_irr, req)
            else:
                irr = 0.0
        elif irr_method == 3:  # schedule
            irr = schedule[time_step_counter]
            assert irr >= 0
            irr = irr if irr < max_irr else max_irr
        elif irr_method == 4:  # net irrigation, applied after transpiration
            irr = 0.0
        elif irr_method == 5:  # depth set from outside
            irr = depth if depth < max_irr else max_irr
        else:
            raise UnboundLocalError("local variable 'Irr' referenced before assignment")
        irr = irr if irr > 0 else 0.0  # Python's max(0, irr)
    else:
        irr = 0.0
        irr_cum = 0.0
        depletion = 0.0
        taw_out = 0.0

    if irr_cum + irr > max_irr_season:
        rest = max_irr_season - irr_cum
        irr = rest if rest > 0 else 0.0
    irr_cum = irr_cum + irr
    return depletion, taw_out, irr_cum, irr


def call_from_fork(irr_method, smt, app_eff, max_irr, irr_interval, schedule, depth,
                   max_irr_season, growth_stage, irr_cum, e_pot, t_pot, z_root, th, dap,
                   time_step_counter, crop, prof, z_top, growing_season, rain, runoff):
    """Drop-in replacement with the fork's arguments: passes the two crop parameters it needs."""
    return irrigation(irr_method, smt, app_eff, max_irr, irr_interval, schedule, depth,
                      max_irr_season, growth_stage, irr_cum, e_pot, t_pot, float(z_root), th, dap,
                      time_step_counter, float(crop.Zmin), crop.Aer, prof, z_top, growing_season,
                      rain, runoff, root_zone_static(prof, float(z_root), float(z_top),
                                                     float(crop.Zmin), float(crop.Aer)))
