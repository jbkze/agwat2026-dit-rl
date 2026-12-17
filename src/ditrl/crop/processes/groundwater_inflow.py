"""Daily groundwater inflow, compiled: a line-by-line port of
`aquacrop.solution.groundwater_inflow` (fork 818b781).

When the water table lies within the soil profile, every compartment from the water table down is
filled to saturation, and the water this takes is the inflow. Every arithmetic operation keeps the
order of the fork, because the results must match it bit for bit.
"""

from numba import f8, njit

PROFILE = f8[:]  # one value per soil compartment

SIGNATURE = (PROFILE, PROFILE, PROFILE, f8[:], f8)  # zMid, th_s, dz, th (changed in place), z_gw


@njit(SIGNATURE, cache=True)
def groundwater_inflow(z_mid, th_s, dz, th, z_gw):
    """Inflow (mm) of one day from a water table at depth `z_gw` inside the profile. Changes `th`
    in place, as the fork changes the water contents of the model state."""
    idx = -1
    for ii in range(z_mid.shape[0]):
        if z_mid[ii] >= z_gw:
            idx = ii
            break
    if idx < 0:
        raise IndexError("index 0 is out of bounds for axis 0 with size 0")
    gw_in = 0.0
    for ii in range(idx, z_mid.shape[0]):
        if th[ii] < th_s[ii]:
            dth = th_s[ii] - th[ii]
            th[ii] = th_s[ii]
            gw_in = gw_in + (dth * 1000 * dz[ii])
    return gw_in


def call_from_fork(prof, new_cond):
    """Drop-in replacement with the fork's arguments: zero unless the water table lies within the
    profile, otherwise the port on the model state's water contents."""
    if new_cond.wt_in_soil == True:  # noqa: E712
        return new_cond, groundwater_inflow(prof.zMid, prof.th_s, prof.dz, new_cond.th,
                                            new_cond.z_gw)
    return new_cond, 0
