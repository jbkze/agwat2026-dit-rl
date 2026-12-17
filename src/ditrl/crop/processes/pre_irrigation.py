"""Pre-irrigation on the first day of a season in net irrigation mode, compiled: a line-by-line
port of `aquacrop.solution.pre_irrigation` (fork 818b781).

Every compartment of the root zone below the critical water content is filled up to it. In any
other mode, or on any other day, the fork returns zero without computing anything, and so does
the adapter. Every arithmetic operation keeps the order of the fork, because the results must
match it bit for bit.
"""

from numba import f8, njit

PROFILE = f8[:]  # one value per soil compartment

SIGNATURE = (PROFILE, PROFILE, PROFILE, PROFILE, f8[:], f8, f8)
# th_wp, th_fc, dz, dzsum, th (changed in place), root depth, net irrigation threshold (%)


@njit(SIGNATURE, cache=True)
def pre_irrigation(th_wp, th_fc, dz, dzsum, th, root_depth, net_irr_smt):
    """Pre-irrigation (mm) that fills the root zone up to the threshold. Changes `th` in place, as
    the fork changes the water contents of the model state."""
    comp_rz = -1
    for ii in range(dzsum.shape[0]):
        if dzsum[ii] >= root_depth:
            comp_rz = ii
            break
    if comp_rz < 0:
        raise IndexError("index 0 is out of bounds for axis 0 with size 0")
    pre_irr = 0.0
    for ii in range(comp_rz):
        th_crit = th_wp[ii] + ((net_irr_smt / 100) * (th_fc[ii] - th_wp[ii]))
        if th[ii] < th_crit:
            pre_irr = pre_irr + ((th_crit - th[ii]) * 1000 * dz[ii])
            th[ii] = th_crit
    return pre_irr


def call_from_fork(prof, crop, init_cond, growing_season, irr_mngt):
    """Drop-in replacement with the fork's arguments. The root depth is rounded here, with
    Python's round on the fork's own number type, because CPython rounds a float and a numpy
    float differently."""
    new_cond = init_cond
    if growing_season == True:  # noqa: E712
        if (irr_mngt.irrigation_method != 4) or (new_cond.dap != 1):
            return new_cond, 0
        root_depth = round(max(new_cond.z_root, crop.Zmin), 2)
        return new_cond, pre_irrigation(prof.th_wp, prof.th_fc, prof.dz, prof.dzsum,
                                        new_cond.th, root_depth, irr_mngt.NetIrrSMT)
    return new_cond, 0
