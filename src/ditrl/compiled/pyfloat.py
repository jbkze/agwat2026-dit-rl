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


# numpy's own arithmetic on numpy scalars and arrays, where the fork applies it in Python code.
# round(x, n) on a numpy float64 is numpy's rounding, not CPython's: it differs from CPython's in
# 37,264 of 500,000 values (scratch/check_math.py in the canopy and roots worktree).

import numpy as np  # noqa: E402


@njit(cache=True)
def numpy_round(x, ndigits):
    """round(x, ndigits) for a numpy float64 and ndigits >= 0, as numpy computes it: scale by a
    power of ten, round to the nearest integer (halfway cases to even), scale back."""
    scale = 1.0
    for _ in range(ndigits):
        scale *= 10.0
    return np.rint(x * scale) / scale


@njit(cache=True)
def _block_sum(a, start, n):
    """numpy's sum of a[start:start + n] for n <= 128, without further splitting."""
    if n < 8:
        res = 0.0
        for i in range(start, start + n):
            res += a[i]
        return res
    # the eight running sums as plain variables, so that no array is allocated
    r0 = a[start]
    r1 = a[start + 1]
    r2 = a[start + 2]
    r3 = a[start + 3]
    r4 = a[start + 4]
    r5 = a[start + 5]
    r6 = a[start + 6]
    r7 = a[start + 7]
    i = 8
    while i < n - (n % 8):
        k = start + i
        r0 += a[k]
        r1 += a[k + 1]
        r2 += a[k + 2]
        r3 += a[k + 3]
        r4 += a[k + 4]
        r5 += a[k + 5]
        r6 += a[k + 6]
        r7 += a[k + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[start + i]
        i += 1
    return res


@njit(cache=True)
def numpy_sum(a):
    """a.sum() of a contiguous float64 array as numpy computes it: pairwise summation with eight
    running sums, started from 0.0. Matched ndarray.sum() on 20,000 random arrays.

    numpy halves a block longer than 128 values recursively (at a multiple of 8) and adds the two
    halves. The halving runs here on an explicit stack, because numba cannot cache a recursive
    function. An array of at most 128 values is one block, summed without the stack."""
    if a.shape[0] <= 128:
        return 0.0 + _block_sum(a, 0, a.shape[0])
    starts = np.empty(128, np.int64)
    lengths = np.empty(128, np.int64)
    split = np.zeros(128, np.bool_)
    partial = np.empty(128)
    top = 0
    starts[0] = 0
    lengths[0] = a.shape[0]
    n_partial = 0
    while top >= 0:
        start = starts[top]
        n = lengths[top]
        if n <= 128:
            partial[n_partial] = _block_sum(a, start, n)
            n_partial += 1
            top -= 1
        elif split[top]:  # both halves are summed: add them
            n_partial -= 1
            partial[n_partial - 1] = partial[n_partial - 1] + partial[n_partial]
            split[top] = False
            top -= 1
        else:
            split[top] = True
            n2 = n // 2
            n2 -= n2 % 8
            starts[top + 1] = start + n2
            lengths[top + 1] = n - n2
            starts[top + 2] = start
            lengths[top + 2] = n2
            split[top + 1] = False
            split[top + 2] = False
            top += 2
    return 0.0 + partial[0]
