"""Water stress coefficients, compiled: a port of `aquacrop.solution.water_stress` (fork 818b781)
that keeps the four stress thresholds in plain numbers instead of the fork's ten small arrays.

The fork compiles its function with numba as well, so the port uses the same numba operations
(np.log10, np.exp, and np.maximum and np.minimum with their handling of -0.0 and NaN) in the same
order, and the results are the same bits. Leaving out the arrays saves the allocations, which are
most of the fork's cost. The fork's `np.ones(4) * p` multiplies by one, which changes no value, and
is left out.

The logarithm of each threshold's adjustment and exp(fshape) - 1 of each shape factor depend on
crop parameters only, so `stress_constants` computes them once per season, with the same
operations, and every call takes them from there.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def stress_constants(p_up, p_lo, fshape_w):
    """log10(10 - 9 p) of each upper and lower threshold, for its adjustment to the day's et0, and
    exp(fshape) - 1 of each shape factor."""
    n = p_up.shape[0]
    log_p_up = np.empty(n)
    log_p_lo = np.empty(n)
    exp_fshape_w = np.empty(n)
    for i in range(n):
        log_p_up[i] = np.log10(10 - 9 * p_up[i])
        log_p_lo[i] = np.log10(10 - 9 * p_lo[i])
        exp_fshape_w[i] = np.exp(fshape_w[i]) - 1
    return log_p_up, log_p_lo, exp_fshape_w


@njit(cache=True)
def _threshold(p, log_p, adjust, et0):
    """One stress threshold, adjusted for the day's et0 if `adjust`, not yet limited to [0, 1];
    `log_p` is its log10(10 - 9 p)."""
    if adjust:
        p = p + (0.04 * (5 - et0)) * log_p
    return p


@njit(cache=True)
def _relative_depletion(dr, p_up, p_lo, taw):
    """Relative root zone depletion between the limited thresholds p_up and p_lo."""
    p_up = np.minimum(np.maximum(p_up, 0.0), 1.0)
    p_lo = np.minimum(np.maximum(p_lo, 0.0), 1.0)
    drel = 0.0
    if dr <= (p_up * taw):
        drel = 0.0
    elif (dr > (p_up * taw)) and (dr < (p_lo * taw)):
        drel = 1 - ((p_lo - (dr / taw)) / (p_lo - p_up))
    elif dr >= (p_lo * taw):
        drel = 1.0
    return drel


@njit(cache=True)
def _coefficient(drel, fshape, exp_fshape):
    """Stress coefficient for the relative depletion `drel` and the shape factor `fshape`, whose
    exp(fshape) - 1 is `exp_fshape`."""
    return 1 - ((np.exp(drel * fshape) - 1) / exp_fshape)


@njit(cache=True)
def water_stress(crop_p_up, crop_p_lo, et_adj, crop_beta, fshape_w, log_p_up, log_p_lo,
                 exp_fshape_w, t_early_sen, dr, taw, et0, beta):
    """The fork's water_stress: Ksw_Exp, Ksw_Sto, Ksw_Sen, Ksw_Pol and Ksw_StoLin for the root
    zone depletion `dr` and the total available water `taw`. The thresholds have four entries
    (expansion, stomata, senescence, pollination), as the fork requires; `log_p_up`, `log_p_lo`
    and `exp_fshape_w` are their stress_constants."""
    adjust = et_adj == 1  # not for the pollination threshold
    p_up2 = _threshold(crop_p_up[2], log_p_up[2], adjust, et0)
    p_lo2 = _threshold(crop_p_lo[2], log_p_lo[2], adjust, et0)
    if (beta == True) and (t_early_sen > 0):  # noqa: E712
        p_up2 = p_up2 * (1 - crop_beta / 100)
    drel0 = _relative_depletion(dr, _threshold(crop_p_up[0], log_p_up[0], adjust, et0),
                                _threshold(crop_p_lo[0], log_p_lo[0], adjust, et0), taw)
    drel1 = _relative_depletion(dr, _threshold(crop_p_up[1], log_p_up[1], adjust, et0),
                                _threshold(crop_p_lo[1], log_p_lo[1], adjust, et0), taw)
    drel2 = _relative_depletion(dr, p_up2, p_lo2, taw)
    drel3 = _relative_depletion(dr, crop_p_up[3], crop_p_lo[3], taw)
    return (_coefficient(drel0, fshape_w[0], exp_fshape_w[0]),
            _coefficient(drel1, fshape_w[1], exp_fshape_w[1]),
            _coefficient(drel2, fshape_w[2], exp_fshape_w[2]), 1 - drel3, 1 - drel1)


@njit(cache=True)
def water_stress_sto_lin(crop_p_up, crop_p_lo, et_adj, log_p_up, log_p_lo, dr, taw, et0):
    """Ksw_StoLin of water_stress alone, with the same operations: transpiration uses no other
    coefficient, and the compiler does not drop the unused ones by itself, because it treats the
    calls of exp as having side effects."""
    adjust = et_adj == 1
    drel1 = _relative_depletion(dr, _threshold(crop_p_up[1], log_p_up[1], adjust, et0),
                                _threshold(crop_p_lo[1], log_p_lo[1], adjust, et0), taw)
    return 1 - drel1
