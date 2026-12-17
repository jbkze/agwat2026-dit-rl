"""tanh of a float32, as the C library of macOS on Apple silicon computes it, in a form the
compiler can vectorize.

numba's np.tanh calls the C library's tanhf once per value (about 2.6 ns on the M3), and the
networks of the trainer take hundreds of tanh per sample. On macOS arm64 `tanh32` instead repeats
the operations of libsystem_m's tanhf one for one, with its constants and its table of 2^(j/128),
without branches, so that a loop over an array runs on vector registers: the same bits for every
float32 (`check` compares all 2^32 of them). On every other system `tanh32` is np.tanh, the C
library's tanhf of that system.

libsystem_m's tanhf by |x|:
    NaN                  x + x
    >= 9.0109 (0x41102cb4)   +-1
    [0.75, 9.0109)       e = exp(-2|x|) in double, as 2^(k/128) from the table times a
                         polynomial of degree 2 in the remainder, then (1 - e) / (1 + e) in
                         double, rounded to float, with the sign of x
    [0.125, 0.75)        x + x * x^2 * p(x^2), p of degree 4 in float32 fused multiply-adds, with
                         one set of coefficients below 0.5 and one above
    [2^-27, 0.125)       x + x * x^2 * (c0 * x^2 + c1)
    < 2^-27              fma(x, 2^27, x) * 2^-27
"""

from __future__ import annotations

import platform
import sys

import numpy as np
from llvmlite import ir
from numba import njit, prange, types
from numba.core import cgutils
from numba.extending import intrinsic

from ditrl.training.kernels.blas import fma as _fma

APPLE = sys.platform == "darwin" and platform.machine() == "arm64"


@intrinsic
def _round(typingctx, x):
    """x rounded to an integer, halves away from zero (llvm.round, frinta), for a float64."""
    if x != types.float64:
        return None

    def codegen(context, builder, signature, args):
        ty = ir.DoubleType()
        fn = cgutils.get_or_insert_function(builder.module, ir.FunctionType(ty, [ty]),
                                            "llvm.round.f64")
        return builder.call(fn, args)
    return types.float64(x), codegen


@intrinsic
def _as_float64(typingctx, bits):
    """The float64 with the bits of an int64."""
    if bits != types.int64:
        return None

    def codegen(context, builder, signature, args):
        return builder.bitcast(args[0], ir.DoubleType())
    return types.float64(bits), codegen


@intrinsic
def _float32_bits(typingctx, bits):
    """The float32 with the bits of a uint32 constant."""
    if not isinstance(bits, types.Integer):
        return None

    def codegen(context, builder, signature, args):
        v = context.cast(builder, args[0], signature.args[0], types.uint32)
        return builder.bitcast(v, ir.FloatType())
    return types.float32(bits), codegen


# 2^(j/128) as bits, minus j << 45, so that adding k << 45 gives 2^(k/128) (libsystem_m's table)
_TABLE = np.array([
    0x3ff0000000000000, 0x3feff63da9fb3335, 0x3fefec9a3e778061, 0x3fefe315e86e7f85,
    0x3fefd9b0d3158574, 0x3fefd06b29ddf6de, 0x3fefc74518759bc8, 0x3fefbe3ecac6f383,
    0x3fefb5586cf9890f, 0x3fefac922b7247f7, 0x3fefa3ec32d3d1a2, 0x3fef9b66affed31b,
    0x3fef9301d0125b51, 0x3fef8abdc06c31cc, 0x3fef829aaea92de0, 0x3fef7a98c8a58e51,
    0x3fef72b83c7d517b, 0x3fef6af9388c8dea, 0x3fef635beb6fcb75, 0x3fef5be084045cd4,
    0x3fef54873168b9aa, 0x3fef4d5022fcd91d, 0x3fef463b88628cd6, 0x3fef3f49917ddc96,
    0x3fef387a6e756238, 0x3fef31ce4fb2a63f, 0x3fef2b4565e27cdd, 0x3fef24dfe1f56381,
    0x3fef1e9df51fdee1, 0x3fef187fd0dad990, 0x3fef1285a6e4030b, 0x3fef0cafa93e2f56,
    0x3fef06fe0a31b715, 0x3fef0170fc4cd831, 0x3feefc08b26416ff, 0x3feef6c55f929ff1,
    0x3feef1a7373aa9cb, 0x3feeecae6d05d866, 0x3feee7db34e59ff7, 0x3feee32dc313a8e5,
    0x3feedea64c123422, 0x3feeda4504ac801c, 0x3feed60a21f72e2a, 0x3feed1f5d950a897,
    0x3feece086061892d, 0x3feeca41ed1d0057, 0x3feec6a2b5c13cd0, 0x3feec32af0d7d3de,
    0x3feebfdad5362a27, 0x3feebcb299fddd0d, 0x3feeb9b2769d2ca7, 0x3feeb6daa2cf6642,
    0x3feeb42b569d4f82, 0x3feeb1a4ca5d920f, 0x3feeaf4736b527da, 0x3feead12d497c7fd,
    0x3feeab07dd485429, 0x3feea9268a5946b7, 0x3feea76f15ad2148, 0x3feea5e1b976dc09,
    0x3feea47eb03a5585, 0x3feea34634ccc320, 0x3feea23882552225, 0x3feea155d44ca973,
    0x3feea09e667f3bcd, 0x3feea012750bdabf, 0x3fee9fb23c651a2f, 0x3fee9f7df9519484,
    0x3fee9f75e8ec5f74, 0x3fee9f9a48a58174, 0x3fee9feb564267c9, 0x3feea0694fde5d3f,
    0x3feea11473eb0187, 0x3feea1ed0130c132, 0x3feea2f336cf4e62, 0x3feea427543e1a12,
    0x3feea589994cce13, 0x3feea71a4623c7ad, 0x3feea8d99b4492ed, 0x3feeaac7d98a6699,
    0x3feeace5422aa0db, 0x3feeaf3216b5448c, 0x3feeb1ae99157736, 0x3feeb45b0b91ffc6,
    0x3feeb737b0cdc5e5, 0x3feeba44cbc8520f, 0x3feebd829fde4e50, 0x3feec0f170ca07ba,
    0x3feec49182a3f090, 0x3feec86319e32323, 0x3feecc667b5de565, 0x3feed09bec4a2d33,
    0x3feed503b23e255d, 0x3feed99e1330b358, 0x3feede6b5579fdbf, 0x3feee36bbfd3f37a,
    0x3feee89f995ad3ad, 0x3feeee07298db666, 0x3feef3a2b84f15fb, 0x3feef9728de5593a,
    0x3feeff76f2fb5e47, 0x3fef05b030a1064a, 0x3fef0c1e904bc1d2, 0x3fef12c25bd71e09,
    0x3fef199bdd85529c, 0x3fef20ab5fffd07a, 0x3fef27f12e57d14b, 0x3fef2f6d9406e7b5,
    0x3fef3720dcef9069, 0x3fef3f0b555dc3fa, 0x3fef472d4a07897c, 0x3fef4f87080d89f2,
    0x3fef5818dcfba487, 0x3fef60e316c98398, 0x3fef69e603db3285, 0x3fef7321f301b460,
    0x3fef7c97337b9b5f, 0x3fef864614f5a129, 0x3fef902ee78b3ff6, 0x3fef9a51fbc74c83,
    0x3fefa4afa2a490da, 0x3fefaf482d8e67f1, 0x3fefba1bee615a27, 0x3fefc52b376bba97,
    0x3fefd0765b6e4540, 0x3fefdbfdad9cbe14, 0x3fefe7c1819e90d8, 0x3feff3c22b8f71f1,
], np.uint64).view(np.int64)
_C1 = float.fromhex("0x1.62e4453e10daep-8")    # e^f - 1 ~ f * (C1 + C2 * f), f in 128 / ln 2 units
_C2 = float.fromhex("0x1.ebfbdff30d656p-17")
_SCALE = float.fromhex("0x1.71547652b82fep+7")   # 128 / ln 2


@njit(cache=True, inline="always")
def _tanh_apple(x):
    """libsystem_m's tanhf(x) for a float32 x, every case computed and the right one selected."""
    ax = abs(x)
    # [0.75, 9.0109): in double; other values go through it as 0.75, so that the table index
    # stays in range
    big = ax >= np.float32(0.75) and ax < _float32_bits(0x41102cb4)
    a = ax if big else np.float32(0.75)
    d = np.float64(-(a + a)) * _SCALE
    kd = _round(d)
    k = np.int64(kd)
    f = d - kd
    scale = _as_float64(_TABLE[k & 127] + (k << 45))
    e = _fma(_fma(_C2, f, _C1) * f, scale, scale)
    r_big = np.float32((1.0 - e) / (1.0 + e))
    # [0.125, 0.75): float32 polynomial, coefficients by |x| < 0.5
    s = x * x
    hi = ax >= np.float32(0.5)
    p = _fma(s, _float32_bits(0xbb883ecc) if hi else _float32_bits(0xbbd621d2),
             _float32_bits(0x3c991673) if hi else _float32_bits(0x3cadd2b4))
    p = _fma(s, p, _float32_bits(0xbd585d60) if hi else _float32_bits(0xbd5cb058))
    p = _fma(s, p, _float32_bits(0x3e0851d2) if hi else _float32_bits(0x3e088701))
    p = _fma(s, p, _float32_bits(0xbeaaa8ae) if hi else _float32_bits(0xbeaaaaa6))
    r_mid = _fma(x, s * p, x)
    # [2^-27, 0.125)
    r_small = _fma(x, s * _fma(s, _float32_bits(0x3e075604), _float32_bits(0xbeaaa9ed)), x)
    # below 2^-27
    r_tiny = _fma(x, _float32_bits(0x4d000000), x) * _float32_bits(0x32000000)
    r = r_tiny
    if ax >= _float32_bits(0x32000000):
        r = r_small
    if ax >= np.float32(0.125):
        r = np.copysign(r_mid, x)
    if big:
        r = np.copysign(r_big, x)
    if ax >= _float32_bits(0x41102cb4):
        r = np.copysign(np.float32(1.0), x)
    if x != x:
        r = x + x
    return r


def _bits32(v):
    return float(np.uint32(v).view(np.float32))


@intrinsic
def _tanh4_into(typingctx, src, dst):
    """dst[i] = _tanh_apple(src[i]) for the first n - n % 4 values of 1-D float32 arrays, four at a
    time: the operations of _tanh_apple on <4 x float> (the double part as two <2 x double>),
    written out in LLVM IR, since numba's loop vectorizes with two lanes only."""
    if not all(isinstance(t, types.Array) and t.ndim == 1 and t.dtype == types.float32
               for t in (src, dst)):
        return None
    sig = types.void(src, dst)

    def codegen(context, builder, signature, args):
        i1, i32, i64 = ir.IntType(1), ir.IntType(32), ir.IntType(64)
        f32, f64 = ir.FloatType(), ir.DoubleType()
        v4f, v2d, v2i = ir.VectorType(f32, 4), ir.VectorType(f64, 2), ir.VectorType(i64, 2)
        mod = builder.module

        def fn(name, ret, *params):
            return cgutils.get_or_insert_function(mod, ir.FunctionType(ret, list(params)), name)

        fabs = fn("llvm.fabs.v4f32", v4f, v4f)
        fma4 = fn("llvm.fma.v4f32", v4f, v4f, v4f, v4f)
        fma2 = fn("llvm.fma.v2f64", v2d, v2d, v2d, v2d)
        rnd = fn("llvm.round.v2f64", v2d, v2d)
        csign = fn("llvm.copysign.v4f32", v4f, v4f, v4f)
        table_ty = ir.ArrayType(i64, 128)
        table = cgutils.global_constant(mod, "ditrl_tanhf_table",
                                        ir.Constant(table_ty, [int(t) for t in _TABLE]))

        def c4(v):
            return ir.Constant(v4f, [v] * 4)

        def c2(v):
            return ir.Constant(v2d, [v] * 2)

        ss = context.make_array(signature.args[0])(context, builder, args[0])
        dd = context.make_array(signature.args[1])(context, builder, args[1])
        n = cgutils.unpack_tuple(builder, ss.shape)[0]
        src_p = builder.bitcast(ss.data, v4f.as_pointer())
        dst_p = builder.bitcast(dd.data, v4f.as_pointer())
        large = c4(_bits32(0x41102cb4))
        with cgutils.for_range(builder, builder.lshr(n, ir.Constant(i64, 2))) as loop:
            x = builder.load(builder.gep(src_p, [loop.index]), align=4)
            ax = builder.call(fabs, [x])
            big = builder.and_(builder.fcmp_ordered(">=", ax, c4(0.75)),
                               builder.fcmp_ordered("<", ax, large))
            a = builder.select(big, ax, c4(0.75))
            a2 = builder.fneg(builder.fadd(a, a))
            halves = []
            for lanes in ([0, 1], [2, 3]):
                h = builder.shuffle_vector(a2, a2, ir.Constant(ir.VectorType(i32, 2), lanes))
                d = builder.fmul(builder.fpext(h, v2d), c2(_SCALE))
                kd = builder.call(rnd, [d])
                k = builder.fptosi(kd, v2i)
                f = builder.fsub(d, kd)
                idx = builder.and_(k, ir.Constant(v2i, [127, 127]))
                t = ir.Constant(v2i, ir.Undefined)
                for lane in range(2):
                    j = builder.extract_element(idx, ir.Constant(i32, lane))
                    v = builder.load(builder.gep(table, [ir.Constant(i32, 0), j]))
                    t = builder.insert_element(t, v, ir.Constant(i32, lane))
                scale = builder.bitcast(builder.add(t, builder.shl(k, ir.Constant(v2i, [45, 45]))),
                                        v2d)
                p = builder.fmul(builder.call(fma2, [c2(_C2), f, c2(_C1)]), f)
                e = builder.call(fma2, [p, scale, scale])
                q = builder.fdiv(builder.fsub(c2(1.0), e), builder.fadd(c2(1.0), e))
                halves.append(builder.fptrunc(q, ir.VectorType(f32, 2)))
            r_big = builder.shuffle_vector(halves[0], halves[1],
                                           ir.Constant(ir.VectorType(i32, 4), [0, 1, 2, 3]))
            s = builder.fmul(x, x)
            hi = builder.fcmp_ordered(">=", ax, c4(0.5))

            def coef(high, low):
                return builder.select(hi, c4(_bits32(high)), c4(_bits32(low)))

            p = builder.call(fma4, [s, coef(0xbb883ecc, 0xbbd621d2), coef(0x3c991673, 0x3cadd2b4)])
            p = builder.call(fma4, [s, p, coef(0xbd585d60, 0xbd5cb058)])
            p = builder.call(fma4, [s, p, coef(0x3e0851d2, 0x3e088701)])
            p = builder.call(fma4, [s, p, coef(0xbeaaa8ae, 0xbeaaaaa6)])
            r_mid = builder.call(fma4, [x, builder.fmul(s, p), x])
            p = builder.call(fma4, [s, c4(_bits32(0x3e075604)), c4(_bits32(0xbeaaa9ed))])
            r_small = builder.call(fma4, [x, builder.fmul(s, p), x])
            r_tiny = builder.fmul(builder.call(fma4, [x, c4(_bits32(0x4d000000)), x]),
                                  c4(_bits32(0x32000000)))
            r = builder.select(builder.fcmp_ordered(">=", ax, c4(_bits32(0x32000000))),
                               r_small, r_tiny)
            r = builder.select(builder.fcmp_ordered(">=", ax, c4(0.125)),
                               builder.call(csign, [r_mid, x]), r)
            r = builder.select(big, builder.call(csign, [r_big, x]), r)
            r = builder.select(builder.fcmp_ordered(">=", ax, large),
                               builder.call(csign, [c4(1.0), x]), r)
            r = builder.select(builder.fcmp_unordered("uno", x, x), builder.fadd(x, x), r)
            builder.store(r, builder.gep(dst_p, [loop.index]), align=4)
        return context.get_dummy_value()
    return sig, codegen


@njit(cache=True, inline="always")
def tanh32(x):
    """tanh of a float32: the C library's tanhf (on macOS arm64 the vectorizable copy)."""
    if APPLE:
        return _tanh_apple(x)
    return np.tanh(x)


@njit(cache=True)
def tanh_into(src, dst):
    """dst[i] = tanh32(src[i]) for 1-D float32 arrays of one length; on macOS arm64 four at a time
    (dst may be src)."""
    n = src.size
    start = 0
    if APPLE:
        _tanh4_into(src, dst)
        start = n - n % 4
    for i in range(start, n):
        dst[i] = tanh32(src[i])


@njit(parallel=True, cache=True)
def _differ(n_blocks, stride, length):
    """Differences from np.tanh of _tanh_apple and of tanh_into, over the float32 bit patterns
    b * stride + i (b < n_blocks, i < length; NaN equal to NaN)."""
    bad = np.zeros(n_blocks, np.int64)
    for b in prange(n_blocks):
        xs = np.empty(length, np.uint32)
        for i in range(length):
            xs[i] = np.uint32(b * stride + i)
        v = xs.view(np.float32)
        out = np.empty(length, np.float32)
        tanh_into(v, out)   # four at a time
        for i in range(length):
            y0 = np.tanh(v[i])
            for y1 in (_tanh_apple(v[i]), out[i]):
                if y0 != y1 and not (y0 != y0 and y1 != y1):
                    bad[b] += 1
    return bad.sum()


def check(every: bool = False) -> int:
    """Float32 values where the copy differs from this C library's tanhf: all 2^32 bit patterns
    (every) or 2^24 of them, in runs of 256 spread evenly over all; 0 on a macOS whose
    libsystem_m computes tanhf as the copy. Elsewhere the copy is not used, and this returns 0
    without checking."""
    if not APPLE:
        return 0
    if every:
        return int(_differ(2**20, 2**12, 2**12))
    return int(_differ(2**16, 2**16, 2**8))
