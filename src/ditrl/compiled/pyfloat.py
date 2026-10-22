"""CPython's float arithmetic inside numba-compiled code, where numba's own versions differ.

Measured on 500,000 values (scratch/2026-10-22_numba_round_pow.py): numba's round(x, 2) differs
from CPython's in 3,925 cases, because CPython rounds the exact binary value correctly to decimal
digits, and numba computes x ** 2.0 as x * x, while CPython calls the C library's pow, which
differs from x * x in 234 cases. np.exp and x ** 3.0 matched in every case.
"""

import ctypes
import ctypes.util
import math
import sys

import llvmlite.binding as llvm
from numba import njit, types

# The C library's pow, under a name the compiler does not recognize as the builtin pow, so that it
# cannot replace pow(x, 2.0) by x * x. CPython calls the same function for x ** y.
_LIBM = ctypes.CDLL("ucrtbase" if sys.platform == "win32" else ctypes.util.find_library("m"))
_POW_SYMBOL = "ditrl_c_pow"
llvm.add_symbol(_POW_SYMBOL, ctypes.cast(_LIBM.pow, ctypes.c_void_p).value)
c_pow = types.ExternalFunction(_POW_SYMBOL, types.float64(types.float64, types.float64))

_SPLITTER = 134217729.0  # 2**27 + 1, splits a double into two halves of 26 bits


@njit(cache=True)
def _split(a):
    c = _SPLITTER * a
    high = c - (c - a)
    return high, a - high


@njit(cache=True)
def _two_product(a, b):
    """a * b = p + e exactly (Dekker), for values far from overflow."""
    p = a * b
    a_high, a_low = _split(a)
    b_high, b_low = _split(b)
    e = ((a_high * b_high - p) + a_high * b_low + a_low * b_high) + a_low * b_low
    return p, e


@njit(cache=True)
def _compare_exact(a, x, n):
    """Sign of a * x - n, computed exactly (n an integer-valued double)."""
    p, e = _two_product(a, x)
    if p > n or (p == n and e > 0):
        return 1
    if p < n or (p == n and e < 0):
        return -1
    return 0


@njit(cache=True)
def round_digits(x, ndigits):
    """CPython's round(x, ndigits) for a finite float and 0 <= ndigits <= 15: the nearest double to
    x rounded correctly to ndigits decimals, halfway cases to the even digit."""
    if not math.isfinite(x):
        return x
    scale = 1.0
    for _ in range(ndigits):
        scale *= 10.0
    k = math.floor(x * scale)
    if _compare_exact(scale, x, k) < 0:  # x * scale rounded up to the integer k
        k -= 1.0
    side = _compare_exact(2.0 * scale, x, 2.0 * k + 1.0)  # x against the midpoint (k + 1/2) / scale
    if side > 0 or (side == 0 and k % 2.0 != 0.0):
        k += 1.0
    if k == 0.0:
        return math.copysign(0.0, x)
    return k / scale
