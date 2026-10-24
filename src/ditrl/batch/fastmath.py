"""Bit-exact, inlinable float32 tanh and exp for numba.

Inside numba, np.tanh and np.exp on a float32 call the C library's tanhf and expf. On Windows that
is ucrtbase.dll, an opaque call of about 7 ns that LLVM can neither inline nor vectorize. Training must
stay bit for bit the same, so a faster version has to return the same bits as the library for every
one of the 2^32 inputs.

Neither library function is correctly rounded, so computing an accurate value and rounding it does
not reproduce them: tanhf rounds the wrong way for about 4.3 million inputs (errors up to 1.24 ulp,
because it computes in float32), and expf for about 23 thousand (it computes in float64 with a
cubic, so only results very close to a rounding midpoint go wrong). Instead this module repeats, operation by operation, the code
path that ucrtbase 10.0.26100 takes on a CPU with FMA, read from its machine code:

- tanhf works in float32 throughout. Below 2^-13 it returns x. Up to 1 it returns
  x + x^3 P(x^2) / Q(x^2), with one rational for |x| < 0.9 and another for 0.9 <= |x| <= 1. Up to 10 it
  returns 1 - 2 / (exp(2|x|) + 1), with exp(2|x|) from a 32-entry table of 2^(j/32), split in a high and a
  low part, and a cubic. Above 10 it returns +-1.
- expf works in float64: x * 64/ln2 rounded to an integer n, a remainder r, a cubic for exp(r) - 1, a
  64-entry table of 2^(j/64), and one rounding to float32 at the end. Results beyond the float32 range
  are inf or 0.

The same float32 or float64 operations in the same order, with fused multiply-adds where the library
uses them, give the same bits. All the branches of the library are computed and selected instead of
jumped to, so a loop over an array can be vectorized (tanh32_into, exp32_into and tanh32_array are
such loops, and tanh32 or exp32 inside a simple loop of the caller's vectorize too). Another C library (glibc on Linux, a ucrtbase
of another version, a CPU without FMA, where ucrtbase takes a different path) can round differently;
`verify()` compares both functions with the library over all 2^32 inputs and must report 0 mismatches
before the functions replace np.tanh and np.exp on that machine.
"""
import numpy as np
from llvmlite import binding as llvm_binding
from llvmlite import ir
from numba import njit, prange, types
from numba.core import cgutils
from numba.extending import intrinsic


@intrinsic
def _fma(typingctx, a, b, c):
    """a * b + c with a single rounding (llvm.fma), for float32 or float64."""
    if not (isinstance(a, types.Float) and a == b == c):
        return None

    def codegen(context, builder, sig, args):
        return builder.fma(*args)
    return a(a, b, c), codegen


@intrinsic
def _div(typingctx, a, b):
    """a / b as a plain IEEE division, without numba's check for division by zero, which would
    raise inside the loop and keep LLVM from vectorizing it. Division by zero gives inf or NaN."""
    if not (isinstance(a, types.Float) and a == b):
        return None

    def codegen(context, builder, sig, args):
        return builder.fdiv(*args)
    return a(a, b), codegen


@intrinsic
def _f32_bits(typingctx, x):
    """The bit pattern of a float32 as uint32."""
    if x != types.float32:
        return None

    def codegen(context, builder, sig, args):
        return builder.bitcast(args[0], ir.IntType(32))
    return types.uint32(x), codegen


@intrinsic
def _bits_f32(typingctx, u):
    """The float32 with the bit pattern u (uint32)."""
    if u != types.uint32:
        return None

    def codegen(context, builder, sig, args):
        return builder.bitcast(args[0], ir.FloatType())
    return types.float32(u), codegen


@intrinsic
def _bits_f64(typingctx, u):
    """The float64 with the bit pattern u (uint64)."""
    if u != types.uint64:
        return None

    def codegen(context, builder, sig, args):
        return builder.bitcast(args[0], ir.DoubleType())
    return types.float64(u), codegen


def _f32(h):
    return np.uint32(h).view(np.float32)


def _f64(h):
    return np.uint64(h).view(np.float64)


# tanhf constants, by bit pattern as stored in ucrtbase.
_ONE, _TWO, _HALF = _f32(0x3F800000), _f32(0x40000000), _f32(0x3F000000)
_TEN, _NINE_TENTHS = _f32(0x41200000), _f32(0x3F666666)
# |x| < 0.9: x + x^3 (x^2 (x^2 P0 - P1) - P2) / (x^2 Q0 + Q1)
_P0, _P1, _P2 = _f32(0x384D2B7D), _f32(0x3ABFBC9E), _f32(0x3E9058E0)
_Q0, _Q1 = _f32(0x3EAF769C), _f32(0x3F588550)
# 0.9 <= |x| <= 1: the same form with R and S
_R0, _R1, _R2 = _f32(0x382089D8), _f32(0x3AA18E00), _f32(0x3E7679B1)
_S0, _S1 = _f32(0x3E95C65F), _f32(0x3F38DB60)
# exp(2|x|) for 1 < |x| <= 10: 32/ln2, ln2/32 in a high and a low part, 1/6
_INV_LN2_32 = _f32(0x4238AA3B)
_LN2_32_HI, _LN2_32_LO = _f32(0x3CB17000), _f32(0x3585FDF4)
_SIXTH = _f32(0x3E2AAAAB)
_EXP2_32_HI = np.array([
    0x3F800000, 0x3F82C000, 0x3F858000, 0x3F888000, 0x3F8B8000, 0x3F8E8000, 0x3F91C000, 0x3F94C000,
    0x3F980000, 0x3F9B8000, 0x3F9EC000, 0x3FA24000, 0x3FA5C000, 0x3FA98000, 0x3FAD4000, 0x3FB10000,
    0x3FB50000, 0x3FB8C000, 0x3FBD0000, 0x3FC10000, 0x3FC54000, 0x3FC98000, 0x3FCE0000, 0x3FD28000,
    0x3FD74000, 0x3FDBC000, 0x3FE0C000, 0x3FE58000, 0x3FEAC000, 0x3FEFC000, 0x3FF50000, 0x3FFA8000,
], np.uint32).view(np.float32)
_EXP2_32_LO = np.array([
    0x00000000, 0x39D86988, 0x3AAB0D9F, 0x3A407404, 0x3A2E0F1E, 0x3A90E62D, 0x38F4DCE0, 0x3AD3BEA3,
    0x3ADFC146, 0x39D39B9C, 0x3AD4C982, 0x3AC10C0C, 0x3AFB5AA6, 0x3A856AD3, 0x3A41F752, 0x3A8FD607,
    0x391E6678, 0x3AEEBD1D, 0x398A39F4, 0x3AB13329, 0x3A9CA845, 0x3AE6F619, 0x3A923054, 0x3AA07647,
    0x391F9958, 0x3AEEDE5F, 0x39CDEEC0, 0x3AE41B9D, 0x37C6E7C0, 0x3A92E66F, 0x3A95F454, 0x38ECB6D0,
], np.uint32).view(np.float32)

# expf constants: 64/ln2, ln2/64, the cubic's coefficients 1/2 and 1/6, the overflow and underflow
# limits of x * 64/ln2, and 1.5 * 2^52, which rounds a float64 to an integer when added and subtracted.
_INV_LN2_64 = _f64(0x40571547652B82FE)
_LN2_64 = _f64(0x3F862E42FEFA39EF)
_C2 = _f64(0x3FC5555555555555)
_C1 = _f64(0x3FE0000000000000)
_OVER, _UNDER = 8192.0, -9600.0
_ROUND = 6755399441055744.0
_EXP2_64 = np.array([
    0x3FF0000000000000, 0x3FF02C9A3E778061, 0x3FF059B0D3158574, 0x3FF0874518759BC8,
    0x3FF0B5586CF9890F, 0x3FF0E3EC32D3D1A2, 0x3FF11301D0125B51, 0x3FF1429AAEA92DE0,
    0x3FF172B83C7D517B, 0x3FF1A35BEB6FCB75, 0x3FF1D4873168B9AA, 0x3FF2063B88628CD6,
    0x3FF2387A6E756238, 0x3FF26B4565E27CDD, 0x3FF29E9DF51FDEE1, 0x3FF2D285A6E4030B,
    0x3FF306FE0A31B715, 0x3FF33C08B26416FF, 0x3FF371A7373AA9CB, 0x3FF3A7DB34E59FF7,
    0x3FF3DEA64C123422, 0x3FF4160A21F72E2A, 0x3FF44E086061892D, 0x3FF486A2B5C13CD0,
    0x3FF4BFDAD5362A27, 0x3FF4F9B2769D2CA7, 0x3FF5342B569D4F82, 0x3FF56F4736B527DA,
    0x3FF5AB07DD485429, 0x3FF5E76F15AD2148, 0x3FF6247EB03A5585, 0x3FF6623882552225,
    0x3FF6A09E667F3BCD, 0x3FF6DFB23C651A2F, 0x3FF71F75E8EC5F74, 0x3FF75FEB564267C9,
    0x3FF7A11473EB0187, 0x3FF7E2F336CF4E62, 0x3FF82589994CCE13, 0x3FF868D99B4492ED,
    0x3FF8ACE5422AA0DB, 0x3FF8F1AE99157736, 0x3FF93737B0CDC5E5, 0x3FF97D829FDE4E50,
    0x3FF9C49182A3F090, 0x3FFA0C667B5DE565, 0x3FFA5503B23E255D, 0x3FFA9E6B5579FDBF,
    0x3FFAE89F995AD3AD, 0x3FFB33A2B84F15FB, 0x3FFB7F76F2FB5E47, 0x3FFBCC1E904BC1D2,
    0x3FFC199BDD85529C, 0x3FFC67F12E57D14B, 0x3FFCB720DCEF9069, 0x3FFD072D4A07897C,
    0x3FFD5818DCFBA487, 0x3FFDA9E603DB3285, 0x3FFDFC97337B9B5F, 0x3FFE502EE78B3FF6,
    0x3FFEA4AFA2A490DA, 0x3FFEFA1BEE615A27, 0x3FFF50765B6E4540, 0x3FFFA7C1819E90D8,
], np.uint64).view(np.float64)


@njit(cache=True, inline="always")
def tanh32(x):
    """np.tanh of a float32, bit for bit as ucrtbase's tanhf computes it."""
    bits = _f32_bits(x)
    abits = np.uint32(bits & np.uint32(0x7FFFFFFF))
    a = _bits_f32(abits)
    s = _ONE if bits == abits else -_ONE
    a2 = a * a
    a3 = a2 * a

    # |x| <= 1: rational function, coefficients chosen by |x| < 0.9
    near = a < _NINE_TENTHS
    c0 = _P0 if near else _R0
    c1 = _P1 if near else _R1
    c2 = _P2 if near else _R2
    d0 = _Q0 if near else _S0
    d1 = _Q1 if near else _S1
    num = _fma(a2, _fma(a2, c0, -c1), -c2) * a3
    y_rat = a + _div(num, _fma(a2, d0, d1))

    # 1 < |x| <= 10: 1 - 2 / (exp(2|x|) + 1). Clamped so that the integer part stays in range
    # (and NaN becomes a number) for inputs whose result is taken from another branch.
    ae = a
    if not ae <= _TEN:
        ae = _TEN
    if ae < _ONE:
        ae = _ONE
    a2x = ae + ae
    n = np.int32(a2x * _INV_LN2_32 + _HALF)
    nf = np.float32(n)
    mnf = np.float32(-n)
    hi = _fma(-nf, _LN2_32_HI, a2x)
    r = _fma(mnf, _LN2_32_LO, hi)
    q = _fma(r * r, _fma(r, _SIXTH, _HALF), mnf * _LN2_32_LO) + hi
    j = n & 31
    m = n >> 5
    m1 = m >> 1
    t1 = _EXP2_32_HI[j]
    t2 = _EXP2_32_LO[j]
    e = (_fma(t2 + t1, q, t2) + t1) * _bits_f32(np.uint32((m1 + 127) << 23))
    big = _fma(_bits_f32(np.uint32((m - m1 + 127) << 23)), e, _ONE)
    y_exp = _ONE - _div(_TWO, big)

    y = y_rat if a <= _ONE else y_exp
    if a > _TEN:
        y = _ONE
    res = s * y
    if abits < np.uint32(0x39000000):  # |x| < 2^-13, also 0 and denormals
        res = x
    if abits > np.uint32(0x7F800000):  # NaN: the input, made quiet
        res = _bits_f32(np.uint32(bits | np.uint32(0x00400000)))
    return res


@njit(cache=True, inline="always")
def exp32(x):
    """np.exp of a float32, bit for bit as ucrtbase's expf computes it."""
    xd = np.float64(x)
    y = xd * _INV_LN2_64
    yc = y  # clamped like ae in tanh32
    if not yc >= _UNDER - 1.0:
        yc = _UNDER - 1.0
    if yc > _OVER + 1.0:
        yc = _OVER + 1.0
    k = (yc + _ROUND) - _ROUND
    n = np.int64(k)
    r = _fma(-k, _LN2_64, xd)
    j = n & 63
    m = (n - j) >> 6
    t = _EXP2_64[j]
    e = _fma(t, _fma(_fma(r, _C2, _C1), r * r, r), t)
    res = np.float32(e * _bits_f64(np.uint64((m + 1023) << 52)))
    if y >= _OVER:
        res = np.float32(np.inf)
    if y < _UNDER:
        res = np.float32(0.0)
    bits = _f32_bits(x)
    if bits & np.uint32(0x7FFFFFFF) > np.uint32(0x7F800000):  # NaN: the input, made quiet
        res = _bits_f32(np.uint32(bits | np.uint32(0x00400000)))
    return res


# The loops live in functions of their own: numba optimizes each function before it is inlined
# into a caller, and only on its own does this loop come out vectorized.
@njit(cache=True)
def tanh32_into(src, dst):
    """dst[i] = tanh32(src[i]) for 1-D float32 arrays, in one loop that LLVM vectorizes."""
    for i in range(src.size):
        dst[i] = tanh32(src[i])


@njit(cache=True)
def exp32_into(src, dst):
    """dst[i] = exp32(src[i]) for 1-D float32 arrays, in one loop that LLVM vectorizes."""
    for i in range(src.size):
        dst[i] = exp32(src[i])


@njit(cache=True)
def tanh32_array(z):
    """np.tanh(z) for a C-contiguous float32 array of any shape."""
    out = np.empty_like(z)
    tanh32_into(z.reshape(z.size), out.reshape(out.size))
    return out


# --- tanh on 16 floats at once ----------------------------------------------------------------
LANES = 16   # floats per AVX-512 register


def _vec_tanh_codegen(context, builder, signature, args):
    """IR of tanh32_vec_into: tanh32's operations on <16 x float>, the 32-entry tables looked up
    with a two-register permute (vpermi2ps) instead of a gather, one division per lane (the one
    its branch needs), the last lanes masked."""
    i1, i32, i64 = ir.IntType(1), ir.IntType(32), ir.IntType(64)
    f32 = ir.FloatType()
    vf = ir.VectorType(f32, LANES)
    vi = ir.VectorType(i32, LANES)
    vb = ir.VectorType(i1, LANES)
    vptr = vf.as_pointer()
    mod = builder.module
    fn = cgutils.get_or_insert_function
    fma = fn(mod, ir.FunctionType(vf, [vf] * 3), "llvm.fma.v16f32")
    load = fn(mod, ir.FunctionType(vf, [vptr, i32, vb, vf]), "llvm.masked.load.v16f32.p0v16f32")
    store = fn(mod, ir.FunctionType(ir.VoidType(), [vf, vptr, i32, vb]),
               "llvm.masked.store.v16f32.p0v16f32")
    perm = fn(mod, ir.FunctionType(vf, [vf, vi, vf]), "llvm.x86.avx512.vpermi2var.ps.512")
    src = context.make_array(signature.args[0])(context, builder, args[0])
    dst = context.make_array(signature.args[1])(context, builder, args[1])
    n = cgutils.unpack_tuple(builder, src.shape)[0]

    def cf(v):
        return ir.Constant(vf, [float(np.float32(v))] * LANES)

    def ci(v):
        return ir.Constant(vi, [int(v)] * LANES)

    def table(values):
        vals = [float(v) for v in values]
        return ir.Constant(vf, vals[:LANES]), ir.Constant(vf, vals[LANES:])

    hi_tab, lo_tab = table(_EXP2_32_HI), table(_EXP2_32_LO)
    lane = ir.Constant(ir.VectorType(i64, LANES), list(range(LANES)))
    align = ir.Constant(i32, 4)
    zero = cf(0.0)
    one, two, half, ten = cf(_ONE), cf(_TWO), cf(_HALF), cf(_TEN)
    n_vec = builder.udiv(builder.add(n, ir.Constant(i64, LANES - 1)), ir.Constant(i64, LANES))
    with cgutils.for_range(builder, n_vec) as loop:
        at = builder.mul(loop.index, ir.Constant(i64, LANES))
        left = builder.sub(n, at)
        splat = builder.insert_element(ir.Constant(ir.VectorType(i64, LANES), ir.Undefined), left,
                                       ir.Constant(i32, 0))
        splat = builder.shuffle_vector(splat, splat, ir.Constant(vi, [0] * LANES))
        mask = builder.icmp_unsigned("<", lane, splat)
        sp = builder.bitcast(builder.gep(src.data, [at]), vptr)
        dp = builder.bitcast(builder.gep(dst.data, [at]), vptr)
        x = builder.call(load, [sp, align, mask, zero])
        bits = builder.bitcast(x, vi)
        abits = builder.and_(bits, ci(0x7FFFFFFF))
        a = builder.bitcast(abits, vf)
        s = builder.select(builder.icmp_unsigned("==", bits, abits), one, cf(-1.0))
        a2 = builder.fmul(a, a)
        a3 = builder.fmul(a2, a)
        near = builder.fcmp_ordered("<", a, cf(_NINE_TENTHS))
        c0 = builder.select(near, cf(_P0), cf(_R0))
        c1 = builder.select(near, cf(_P1), cf(_R1))
        c2 = builder.select(near, cf(_P2), cf(_R2))
        d0 = builder.select(near, cf(_Q0), cf(_S0))
        d1 = builder.select(near, cf(_Q1), cf(_S1))
        inner = builder.call(fma, [a2, c0, builder.fneg(c1)])
        num = builder.fmul(builder.call(fma, [a2, inner, builder.fneg(c2)]), a3)
        den = builder.call(fma, [a2, d0, d1])
        ae = builder.select(builder.fcmp_ordered("<=", a, ten), a, ten)
        ae = builder.select(builder.fcmp_ordered("<", ae, one), one, ae)
        a2x = builder.fadd(ae, ae)
        nn = builder.fptosi(builder.fadd(builder.fmul(a2x, cf(_INV_LN2_32)), half), vi)
        nf = builder.sitofp(nn, vf)
        mnf = builder.sitofp(builder.sub(ci(0), nn), vf)
        hi = builder.call(fma, [builder.fneg(nf), cf(_LN2_32_HI), a2x])
        r = builder.call(fma, [mnf, cf(_LN2_32_LO), hi])
        q = builder.fadd(builder.call(fma, [builder.fmul(r, r),
                                            builder.call(fma, [r, cf(_SIXTH), half]),
                                            builder.fmul(mnf, cf(_LN2_32_LO))]), hi)
        j = builder.and_(nn, ci(31))
        m = builder.ashr(nn, ci(5))
        m1 = builder.ashr(m, ci(1))
        t1 = builder.call(perm, [hi_tab[0], j, hi_tab[1]])
        t2 = builder.call(perm, [lo_tab[0], j, lo_tab[1]])
        scale1 = builder.bitcast(builder.shl(builder.add(m1, ci(127)), ci(23)), vf)
        scale2 = builder.bitcast(builder.shl(builder.add(builder.sub(m, m1), ci(127)), ci(23)), vf)
        e = builder.fmul(builder.fadd(builder.call(fma, [builder.fadd(t2, t1), q, t2]), t1), scale1)
        big = builder.call(fma, [scale2, e, one])
        # one division per lane: num / den for |x| <= 1, 2 / big above (the same quotients)
        rational = builder.fcmp_ordered("<=", a, one)
        quotient = builder.fdiv(builder.select(rational, num, two),
                                builder.select(rational, den, big))
        y = builder.select(rational, builder.fadd(a, quotient), builder.fsub(one, quotient))
        y = builder.select(builder.fcmp_ordered(">", a, ten), one, y)
        res = builder.fmul(s, y)
        res = builder.select(builder.icmp_unsigned("<", abits, ci(0x39000000)), x, res)
        quiet = builder.bitcast(builder.or_(bits, ci(0x00400000)), vf)
        res = builder.select(builder.icmp_unsigned(">", abits, ci(0x7F800000)), quiet, res)
        builder.call(store, [res, dp, align, mask])
    return context.get_dummy_value()


@intrinsic
def _tanh32_vec(typingctx, src, dst):
    ok = all(isinstance(t, types.Array) and t.ndim == 1 and t.dtype == types.float32
             and t.layout == "C" for t in (src, dst))
    return (types.void(src, dst), _vec_tanh_codegen) if ok else None


@njit(cache=True)
def tanh32_vec_into(src, dst):
    """dst[i] = tanh32(src[i]) for contiguous 1-D float32 arrays, 16 values per AVX-512 register.
    The same operations as tanh32 in the same order, so the same bits; needs AVX-512 (HAS_AVX512)."""
    _tanh32_vec(src, dst)


HAS_AVX512 = bool(llvm_binding.get_host_cpu_features().get("avx512f"))


_CHUNK = 1 << 22


@njit(inline="always")
def _differ(got, want):
    return _f32_bits(got) != _f32_bits(want) and not (np.isnan(got) and np.isnan(want))


@njit(parallel=True, cache=True)
def _mismatches():
    """Mismatches per function over all 2^32 inputs, counting an input once if either the array
    form (vectorized) or the scalar form (as inlined into this loop) differs from the library."""
    n_chunks = (1 << 32) // _CHUNK
    bad = np.zeros((n_chunks, 2), np.int64)
    for c in prange(n_chunks):
        x = (np.arange(_CHUNK, dtype=np.uint32) + np.uint32(c * _CHUNK)).view(np.float32)
        t = np.empty_like(x)
        e = np.empty_like(x)
        tanh32_into(x, t)
        exp32_into(x, e)
        for i in range(_CHUNK):
            want = np.tanh(x[i])
            if _differ(t[i], want) or _differ(tanh32(x[i]), want):
                bad[c, 0] += 1
            want = np.exp(x[i])
            if _differ(e[i], want) or _differ(exp32(x[i]), want):
                bad[c, 1] += 1
    return bad.sum(axis=0)


def verify():
    """Compare tanh32 and exp32 with numba's np.tanh and np.exp on all 2^32 float32 bit patterns,
    in parallel. Returns (tanh mismatches, exp mismatches); a NaN counts as equal to any NaN."""
    bad = _mismatches()
    return int(bad[0]), int(bad[1])


if __name__ == "__main__":
    print("mismatches (tanh, exp):", verify())
