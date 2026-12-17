"""Bit-exact, inlinable float32 tanh, exp and log for numba.

Inside numba, np.tanh, np.exp and np.log on a float32 call the C library's tanhf, expf and logf. On
Windows that is ucrtbase.dll, an opaque call of about 7 ns that LLVM can neither inline nor
vectorize. Training must stay bit for bit the same, so a faster version has to return the same bits
as the library for every one of the 2^32 inputs.

None of the library functions is correctly rounded, so computing an accurate value and rounding it
does not reproduce them: tanhf rounds the wrong way for about 4.3 million inputs (errors up to 1.24
ulp, because it computes in float32), expf for about 23 thousand (it computes in float64 with a
cubic, so only results very close to a rounding midpoint go wrong), and logf for about 211 thousand
(it computes in float32, with the leading terms split in a high and a low part). Instead this module
repeats, operation by operation, the code path that ucrtbase 10.0.26100 takes on a CPU with FMA,
read from its machine code:

- tanhf works in float32 throughout. Below 2^-13 it returns x. Up to 1 it returns
  x + x^3 P(x^2) / Q(x^2), with one rational for |x| < 0.9 and another for 0.9 <= |x| <= 1. Up to
  10 it returns 1 - 2 / (exp(2|x|) + 1), with exp(2|x|) from a 32-entry table of 2^(j/32), split in
  a high and a low part, and a cubic. Above 10 it returns +-1.
- expf works in float64: x * 64/ln2 rounded to an integer n, a remainder r, a cubic for exp(r) - 1,
  a 64-entry table of 2^(j/64), and one rounding to float32 at the end. Results beyond the float32
  range are inf or 0.
- logf works in float32. Denormal inputs are first scaled to normal numbers. For |x - 1| < 1/16 it
  returns 2 atanh(u / (2 + u)), u = x - 1, as v + v^3 (1/12 + v^2/80) with v = 2u / (2 + u).
  Otherwise it writes x = 2^e * 2f with f in [1/2, 1), rounds f to the nearest point c of the grid
  1/2 + j/256 (j = 0..128), and adds e ln2 and log(2c), both split in a high and a low part (the
  latter from a 129-entry table), to log(1 - r) ~ -(r + r^2/2 + r^3/3) with r = (c - f) / c, 1/c
  coming from a second table. 0 gives -inf, a negative input or -inf the NaN 0xFFC00000, a NaN input
  itself made quiet, with its sign and payload.

The same float32 or float64 operations in the same order, with fused multiply-adds where the library
uses them, give the same bits. All the branches of the library are computed and selected instead of
jumped to, so a loop over an array can be vectorized (tanh32_into, exp32_into, log32_into and
tanh32_array are such loops, and tanh32, exp32 or log32 inside a simple loop of the caller's
vectorize too). Another C library (glibc on Linux, a ucrtbase of another version, a CPU without FMA,
where ucrtbase takes a different path) can round differently; `verify()` and `verify_log()` compare
the functions with the library over all 2^32 inputs and must report 0 mismatches before the
functions replace np.tanh, np.exp and np.log on that machine.

fastmath.cl holds the same three functions in OpenCL C, operation by operation, for the GPU.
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


@intrinsic
def _take(typingctx, arr, j):
    """arr[j] for a 1-D float32 array and a uint32 index, addressed with the 32-bit index itself.
    numba widens an index to 64 bits, and a vectorized loop then gathers 8 lanes per instruction
    instead of 16; no bounds check."""
    if not (isinstance(arr, types.Array) and arr.ndim == 1 and arr.layout == "C"
            and arr.dtype == types.float32 and j == types.uint32):
        return None

    def codegen(context, builder, sig, args):
        a = context.make_array(sig.args[0])(context, builder, args[0])
        return builder.load(builder.gep(a.data, [args[1]], inbounds=True))
    return types.float32(arr, j), codegen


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
# limits of x * 64/ln2, and 1.5 * 2^52, which rounds a float64 to an integer when added and
# subtracted.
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


# logf constants, by bit pattern as stored in ucrtbase: ln2 in a high part (its last 12 bits zero)
# and a low part, the series coefficients 1/3 and 1/2, and for |x - 1| < 1/16 the coefficients 1/12
# and 1/80.
_LN2_HI, _LN2_LO = _f32(0x3F317000), _f32(0x3805FDF4)
_THIRD = _f32(0x3EAAAAAB)
_TWELFTH, _EIGHTIETH = _f32(0x3DAAAAAB), _f32(0x3C4CCCCD)
_SIXTEENTH = _f32(0x3D800000)
# For c = 1/2 + j/256, j = 0..128: 1/c, and log(2c) in a high part (last 12 bits zero) and a low
# part.
_LOG_INV = np.array([
    0x40000000, 0x3FFE03F8, 0x3FFC0FC1, 0x3FFA232D, 0x3FF83E10, 0x3FF6603E, 0x3FF4898D, 0x3FF2B9D6,
    0x3FF0F0F1, 0x3FEF2EB7, 0x3FED7304, 0x3FEBBDB3, 0x3FEA0EA1, 0x3FE865AC, 0x3FE6C2B4, 0x3FE52598,
    0x3FE38E39, 0x3FE1FC78, 0x3FE07038, 0x3FDEE95C, 0x3FDD67C9, 0x3FDBEB62, 0x3FDA740E, 0x3FD901B2,
    0x3FD79436, 0x3FD62B81, 0x3FD4C77B, 0x3FD3680D, 0x3FD20D21, 0x3FD0B6A0, 0x3FCF6475, 0x3FCE168A,
    0x3FCCCCCD, 0x3FCB8728, 0x3FCA4588, 0x3FC907DA, 0x3FC7CE0C, 0x3FC6980C, 0x3FC565C8, 0x3FC43730,
    0x3FC30C31, 0x3FC1E4BC, 0x3FC0C0C1, 0x3FBFA030, 0x3FBE82FA, 0x3FBD6910, 0x3FBC5264, 0x3FBB3EE7,
    0x3FBA2E8C, 0x3FB92144, 0x3FB81703, 0x3FB70FBB, 0x3FB60B61, 0x3FB509E7, 0x3FB40B41, 0x3FB30F63,
    0x3FB21643, 0x3FB11FD4, 0x3FB02C0B, 0x3FAF3ADE, 0x3FAE4C41, 0x3FAD602B, 0x3FAC7692, 0x3FAB8F6A,
    0x3FAAAAAB, 0x3FA9C84A, 0x3FA8E83F, 0x3FA80A81, 0x3FA72F05, 0x3FA655C4, 0x3FA57EB5, 0x3FA4A9CF,
    0x3FA3D70A, 0x3FA3065E, 0x3FA237C3, 0x3FA16B31, 0x3FA0A0A1, 0x3F9FD80A, 0x3F9F1166, 0x3F9E4CAD,
    0x3F9D89D9, 0x3F9CC8E1, 0x3F9C09C1, 0x3F9B4C70, 0x3F9A90E8, 0x3F99D723, 0x3F991F1A, 0x3F9868C8,
    0x3F97B426, 0x3F97012E, 0x3F964FDA, 0x3F95A025, 0x3F94F209, 0x3F944581, 0x3F939A86, 0x3F92F114,
    0x3F924925, 0x3F91A2B4, 0x3F90FDBC, 0x3F905A38, 0x3F8FB824, 0x3F8F177A, 0x3F8E7835, 0x3F8DDA52,
    0x3F8D3DCB, 0x3F8CA29C, 0x3F8C08C1, 0x3F8B7034, 0x3F8AD8F3, 0x3F8A42F8, 0x3F89AE41, 0x3F891AC7,
    0x3F888889, 0x3F87F781, 0x3F8767AB, 0x3F86D905, 0x3F864B8A, 0x3F85BF37, 0x3F853408, 0x3F84A9FA,
    0x3F842108, 0x3F839930, 0x3F83126F, 0x3F828CC0, 0x3F820821, 0x3F81848E, 0x3F810204, 0x3F808081,
    0x3F800000,
], np.uint32).view(np.float32)
_LOG_HI = np.array([
    0x00000000, 0x3BFF0000, 0x3C7E0000, 0x3CBDC000, 0x3CFC1000, 0x3D1CF000, 0x3D3BA000, 0x3D5A1000,
    0x3D785000, 0x3D8B2000, 0x3D9A0000, 0x3DA8D000, 0x3DB78000, 0x3DC61000, 0x3DD49000, 0x3DE2F000,
    0x3DF13000, 0x3DFF6000, 0x3E06B000, 0x3E0DB000, 0x3E14A000, 0x3E1B8000, 0x3E226000, 0x3E293000,
    0x3E2FF000, 0x3E36B000, 0x3E3D5000, 0x3E43F000, 0x3E4A9000, 0x3E511000, 0x3E579000, 0x3E5E1000,
    0x3E647000, 0x3E6AE000, 0x3E713000, 0x3E778000, 0x3E7DC000, 0x3E820000, 0x3E851000, 0x3E882000,
    0x3E8B3000, 0x3E8E4000, 0x3E914000, 0x3E944000, 0x3E974000, 0x3E9A3000, 0x3E9D3000, 0x3EA02000,
    0x3EA30000, 0x3EA5F000, 0x3EA8D000, 0x3EABB000, 0x3EAE8000, 0x3EB16000, 0x3EB43000, 0x3EB70000,
    0x3EB9C000, 0x3EBC9000, 0x3EBF5000, 0x3EC21000, 0x3EC4D000, 0x3EC78000, 0x3ECA3000, 0x3ECCE000,
    0x3ECF9000, 0x3ED24000, 0x3ED4E000, 0x3ED78000, 0x3EDA2000, 0x3EDCC000, 0x3EDF5000, 0x3EE1E000,
    0x3EE47000, 0x3EE70000, 0x3EE99000, 0x3EEC1000, 0x3EEEA000, 0x3EF12000, 0x3EF3A000, 0x3EF61000,
    0x3EF89000, 0x3EFB0000, 0x3EFD7000, 0x3EFFE000, 0x3F012000, 0x3F025000, 0x3F039000, 0x3F04C000,
    0x3F05F000, 0x3F072000, 0x3F084000, 0x3F097000, 0x3F0AA000, 0x3F0BC000, 0x3F0CF000, 0x3F0E1000,
    0x3F0F4000, 0x3F106000, 0x3F118000, 0x3F12A000, 0x3F13C000, 0x3F14E000, 0x3F160000, 0x3F172000,
    0x3F183000, 0x3F195000, 0x3F1A7000, 0x3F1B8000, 0x3F1C9000, 0x3F1DB000, 0x3F1EC000, 0x3F1FD000,
    0x3F20E000, 0x3F21F000, 0x3F230000, 0x3F241000, 0x3F252000, 0x3F263000, 0x3F273000, 0x3F284000,
    0x3F295000, 0x3F2A5000, 0x3F2B5000, 0x3F2C6000, 0x3F2D6000, 0x3F2E6000, 0x3F2F7000, 0x3F307000,
    0x3F317000,
], np.uint32).view(np.float32)
_LOG_LO = np.array([
    0x00000000, 0x3429AC41, 0x35A8B0FC, 0x368D83EA, 0x361B0E78, 0x3687B9FE, 0x3631EC65, 0x36DD7119,
    0x35C30045, 0x379B7751, 0x37EBCB0D, 0x37839F83, 0x37528AE5, 0x37A2EB18, 0x36DA7495, 0x36A91EB7,
    0x3783B715, 0x371131DB, 0x383F3E68, 0x38156A97, 0x38297C0F, 0x387E100F, 0x3815B665, 0x37E5E3A1,
    0x38183853, 0x35FE719D, 0x38448108, 0x38503290, 0x373539E8, 0x385E0FF1, 0x3864A740, 0x3786742D,
    0x387BE3CD, 0x3685AD3E, 0x3803B715, 0x37ADCBDC, 0x380C36AF, 0x371652D3, 0x38927139, 0x38C5FCD7,
    0x38AE55D5, 0x3818C169, 0x38A0FDE7, 0x38AD09EF, 0x3862BAE1, 0x38EECD4C, 0x3798AAD2, 0x37421A1A,
    0x38C5E10E, 0x37BF2AEE, 0x382D872D, 0x37EE2E8A, 0x38DEDFAC, 0x3802F2B9, 0x38481E9B, 0x380EAA2B,
    0x38EBFB5D, 0x38255FDD, 0x38783B82, 0x3851DA1E, 0x374E1B05, 0x388F439B, 0x38CA0E10, 0x38CAC08B,
    0x3891F65F, 0x378121CB, 0x386C9A9A, 0x38949923, 0x38777BCC, 0x37B12D26, 0x38A6CED3, 0x38EBD3E6,
    0x38FBE3CD, 0x38D785C2, 0x387E7E00, 0x38F392C5, 0x37D40983, 0x38081A7C, 0x3784C3AD, 0x38CCE923,
    0x380F5FAF, 0x3891FD38, 0x38AC47BC, 0x3897042B, 0x392952D2, 0x396FCED4, 0x37F97073, 0x385E9EAE,
    0x3865C84A, 0x38130BA3, 0x3979CF16, 0x3938CAC9, 0x38C3D2F4, 0x39755DEC, 0x38E6B467, 0x395C0FB8,
    0x383EBCE0, 0x38DCD192, 0x39186BDF, 0x392DE74C, 0x392F0944, 0x391BFF61, 0x38E9ED44, 0x38686DC8,
    0x396B99A7, 0x39099C89, 0x37A27673, 0x390BDAA3, 0x397069AB, 0x388449FF, 0x39013538, 0x392DC268,
    0x3947F423, 0x394FF17C, 0x3945E10E, 0x3929E8F5, 0x38F85DB0, 0x38735F99, 0x396C08DB, 0x3909E600,
    0x37B4996F, 0x391233CC, 0x397CEAD9, 0x38ADB5CD, 0x3920261A, 0x3958EE36, 0x35AA4905, 0x37CBD11E,
    0x3805FDF4,
], np.uint32).view(np.float32)


@njit(cache=True, inline="always")
def log32(x):
    """np.log of a float32, bit for bit as ucrtbase's logf computes it."""
    bits = _f32_bits(x)
    abits = np.uint32(bits & np.uint32(0x7FFFFFFF))
    mant = np.uint32(abits & np.uint32(0x007FFFFF))
    e = np.float32(np.int32(abits >> np.uint32(23)) - np.int32(127))
    # denormals: 1.m - 1 is x * 2^126 exactly, a normal number, whose exponent is 126 too large
    norm = _f32_bits(_bits_f32(np.uint32(mant | np.uint32(0x3F800000))) - _ONE)
    if abits < np.uint32(0x00800000):
        mant = np.uint32(norm & np.uint32(0x007FFFFF))
        e = np.float32(np.int32(norm >> np.uint32(23)) - np.int32(253))

    # x = 2^e * 2f with f in [1/2, 1), c the nearest point of the grid 1/2 + j/256 and
    # r = (c - f) / c: log x = e ln2 + log(2c) + log(1 - r), log(1 - r) = -(r + r^2/2 + r^3/3)
    j = np.uint32((mant >> np.uint32(16)) + ((mant >> np.uint32(15)) & np.uint32(1)))
    f = _bits_f32(np.uint32(mant | np.uint32(0x3F000000)))
    c = _bits_f32(np.uint32((j << np.uint32(16)) | np.uint32(0x3F000000)))
    r = (c - f) * _take(_LOG_INV, j)
    q = _fma(_fma(r, _THIRD, _HALF), r * r, r)
    y_far = _fma(e, _LN2_HI, _take(_LOG_HI, j)) + (_fma(e, _LN2_LO, -q) + _take(_LOG_LO, j))

    # |x - 1| < 1/16: log x = 2 atanh(u / (2 + u)) = v + v^3 (1/12 + v^2/80), with u = x - 1,
    # s = u / (2 + u), v = 2s, and v written as u - u s
    u = x - _ONE
    s = _div(u, _TWO + u)
    v = s + s
    w = v * v
    y_near = u + _fma(v * w, _fma(_EIGHTIETH, w, _TWELFTH), -(u * s))

    y = y_near if abs(u) < _SIXTEENTH else y_far
    if x == np.float32(0.0):  # also -0
        y = np.float32(-np.inf)
    if x < np.float32(0.0):  # also -inf: the negative quiet NaN
        y = _bits_f32(np.uint32(0xFFC00000))
    if bits == np.uint32(0x7F800000):
        y = x
    if abits > np.uint32(0x7F800000):  # NaN: the input, made quiet
        y = _bits_f32(np.uint32(bits | np.uint32(0x00400000)))
    return y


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
def log32_into(src, dst):
    """dst[i] = log32(src[i]) for 1-D float32 arrays, in one loop that LLVM vectorizes."""
    for i in range(src.size):
        dst[i] = log32(src[i])


@njit(cache=True)
def tanh32_array(z):
    """np.tanh(z) for a C-contiguous float32 array of any shape."""
    out = np.empty_like(z)
    tanh32_into(z.reshape(z.size), out.reshape(out.size))
    return out


# --- tanh on 16 floats at once ----------------------------------------------------------------
LANES = 16   # floats per AVX-512 register


UNROLL = 4   # vectors per pass of the loop, their operations interleaved


def _vec_tanh_codegen(context, builder, signature, args):
    """IR of tanh32_vec_into: tanh32's operations on <16 x float>, the 32-entry tables looked up
    with a two-register permute (vpermi2ps) instead of a gather, one division per lane (the one
    its branch needs). The loop takes UNROLL vectors per pass and emits each step for all of them
    before the next step: a single vector is one long chain of dependent operations, and the
    processor overlaps far more of them when the independent ones stand side by side. The last
    vectors go one at a time, the last lanes masked."""
    i1, i32, i64 = ir.IntType(1), ir.IntType(32), ir.IntType(64)
    f32 = ir.FloatType()
    vf = ir.VectorType(f32, LANES)
    vi = ir.VectorType(i32, LANES)
    vb = ir.VectorType(i1, LANES)
    vptr = vf.as_pointer()
    mod = builder.module
    fn = cgutils.get_or_insert_function
    fma_fn = fn(mod, ir.FunctionType(vf, [vf] * 3), "llvm.fma.v16f32")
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

    def each(f, *columns):   # one step for every vector of the pass
        return [f(*values) for values in zip(*columns)]

    def fma(a, b, c):
        return builder.call(fma_fn, [a, b, c])

    hi_tab, lo_tab = table(_EXP2_32_HI), table(_EXP2_32_LO)
    lane = ir.Constant(ir.VectorType(i64, LANES), list(range(LANES)))
    align = ir.Constant(i32, 4)
    zero = cf(0.0)
    one, two, half, ten = cf(_ONE), cf(_TWO), cf(_HALF), cf(_TEN)
    all_lanes = ir.Constant(vb, [1] * LANES)

    def tanh_at(starts, masks):
        """tanh of the vectors at the given element offsets."""
        sps = [builder.bitcast(builder.gep(src.data, [at]), vptr) for at in starts]
        dps = [builder.bitcast(builder.gep(dst.data, [at]), vptr) for at in starts]
        x = each(lambda p, mk: builder.call(load, [p, align, mk, zero]), sps, masks)
        bits = each(lambda v: builder.bitcast(v, vi), x)
        abits = each(lambda v: builder.and_(v, ci(0x7FFFFFFF)), bits)
        a = each(lambda v: builder.bitcast(v, vf), abits)
        s = each(lambda b, ab: builder.select(builder.icmp_unsigned("==", b, ab), one, cf(-1.0)),
                 bits, abits)
        a2 = each(lambda v: builder.fmul(v, v), a)
        a3 = each(lambda v2, v: builder.fmul(v2, v), a2, a)
        near = each(lambda v: builder.fcmp_ordered("<", v, cf(_NINE_TENTHS)), a)
        c0 = each(lambda c: builder.select(c, cf(_P0), cf(_R0)), near)
        c1 = each(lambda c: builder.select(c, cf(_P1), cf(_R1)), near)
        c2 = each(lambda c: builder.select(c, cf(_P2), cf(_R2)), near)
        d0 = each(lambda c: builder.select(c, cf(_Q0), cf(_S0)), near)
        d1 = each(lambda c: builder.select(c, cf(_Q1), cf(_S1)), near)
        inner = each(lambda v2, k0, k1: fma(v2, k0, builder.fneg(k1)), a2, c0, c1)
        num = each(lambda v2, k, k2, v3: builder.fmul(fma(v2, k, builder.fneg(k2)), v3),
                   a2, inner, c2, a3)
        den = each(lambda v2, k0, k1: fma(v2, k0, k1), a2, d0, d1)
        ae = each(lambda v: builder.select(builder.fcmp_ordered("<=", v, ten), v, ten), a)
        ae = each(lambda v: builder.select(builder.fcmp_ordered("<", v, one), one, v), ae)
        a2x = each(lambda v: builder.fadd(v, v), ae)
        nn = each(lambda v: builder.fptosi(builder.fadd(builder.fmul(v, cf(_INV_LN2_32)), half),
                                           vi), a2x)
        nf = each(lambda v: builder.sitofp(v, vf), nn)
        mnf = each(lambda v: builder.sitofp(builder.sub(ci(0), v), vf), nn)
        hi = each(lambda f, v: fma(builder.fneg(f), cf(_LN2_32_HI), v), nf, a2x)
        r = each(lambda mf, h: fma(mf, cf(_LN2_32_LO), h), mnf, hi)
        q = each(lambda rr, mf, h: builder.fadd(fma(builder.fmul(rr, rr),
                                                    fma(rr, cf(_SIXTH), half),
                                                    builder.fmul(mf, cf(_LN2_32_LO))), h),
                 r, mnf, hi)
        j = each(lambda v: builder.and_(v, ci(31)), nn)
        m = each(lambda v: builder.ashr(v, ci(5)), nn)
        m1 = each(lambda v: builder.ashr(v, ci(1)), m)
        t1 = each(lambda jj: builder.call(perm, [hi_tab[0], jj, hi_tab[1]]), j)
        t2 = each(lambda jj: builder.call(perm, [lo_tab[0], jj, lo_tab[1]]), j)
        scale1 = each(lambda v: builder.bitcast(builder.shl(builder.add(v, ci(127)), ci(23)), vf),
                      m1)
        scale2 = each(lambda v, v1: builder.bitcast(
            builder.shl(builder.add(builder.sub(v, v1), ci(127)), ci(23)), vf), m, m1)
        e = each(lambda b1, b2, qq, sc: builder.fmul(builder.fadd(fma(builder.fadd(b2, b1), qq, b2),
                                                                  b1), sc),
                 t1, t2, q, scale1)
        big = each(lambda sc, ee: fma(sc, ee, one), scale2, e)
        # one division per lane: num / den for |x| <= 1, 2 / big above (the same quotients)
        rational = each(lambda v: builder.fcmp_ordered("<=", v, one), a)
        quotient = each(lambda rt, nm, dn, bg: builder.fdiv(builder.select(rt, nm, two),
                                                            builder.select(rt, dn, bg)),
                        rational, num, den, big)
        y = each(lambda rt, v, qq: builder.select(rt, builder.fadd(v, qq), builder.fsub(one, qq)),
                 rational, a, quotient)
        y = each(lambda v, yy: builder.select(builder.fcmp_ordered(">", v, ten), one, yy), a, y)
        res = each(lambda ss, yy: builder.fmul(ss, yy), s, y)
        res = each(lambda ab, xx, rr: builder.select(builder.icmp_unsigned("<", ab, ci(0x39000000)),
                                                     xx, rr), abits, x, res)
        quiet = each(lambda b: builder.bitcast(builder.or_(b, ci(0x00400000)), vf), bits)
        res = each(lambda ab, qq, rr: builder.select(builder.icmp_unsigned(">", ab, ci(0x7F800000)),
                                                     qq, rr), abits, quiet, res)
        each(lambda rr, p, mk: builder.call(store, [rr, p, align, mk]), res, dps, masks)

    step = ir.Constant(i64, UNROLL * LANES)
    passes = builder.udiv(n, step)
    with cgutils.for_range(builder, passes) as loop:
        at = builder.mul(loop.index, step)
        tanh_at([builder.add(at, ir.Constant(i64, u * LANES)) for u in range(UNROLL)],
                [all_lanes] * UNROLL)
    done = builder.mul(passes, step)
    rest = builder.udiv(builder.add(builder.sub(n, done), ir.Constant(i64, LANES - 1)),
                        ir.Constant(i64, LANES))
    with cgutils.for_range(builder, rest) as loop:
        at = builder.add(done, builder.mul(loop.index, ir.Constant(i64, LANES)))
        splat = builder.insert_element(ir.Constant(ir.VectorType(i64, LANES), ir.Undefined),
                                       builder.sub(n, at), ir.Constant(i32, 0))
        splat = builder.shuffle_vector(splat, splat, ir.Constant(vi, [0] * LANES))
        tanh_at([at], [builder.icmp_unsigned("<", lane, splat)])
    return context.get_dummy_value()


@intrinsic
def _tanh32_vec(typingctx, src, dst):
    ok = all(isinstance(t, types.Array) and t.ndim == 1 and t.dtype == types.float32
             and t.layout == "C" for t in (src, dst))
    return (types.void(src, dst), _vec_tanh_codegen) if ok else None


@njit(cache=True)
def tanh32_vec_into(src, dst):
    """dst[i] = tanh32(src[i]) for contiguous 1-D float32 arrays, 16 values per AVX-512 register.
    The same operations as tanh32 in the same order, so the same bits; needs AVX-512
    (HAS_AVX512)."""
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


@njit(parallel=True, cache=True)
def _vec_mismatches():
    """Inputs among all 2^32 for which tanh32_vec_into differs from the library."""
    n_chunks = (1 << 32) // _CHUNK
    bad = np.zeros(n_chunks, np.int64)
    for c in prange(n_chunks):
        x = (np.arange(_CHUNK, dtype=np.uint32) + np.uint32(c * _CHUNK)).view(np.float32)
        t = np.empty_like(x)
        tanh32_vec_into(x, t)
        for i in range(_CHUNK):
            if _differ(t[i], np.tanh(x[i])):
                bad[c] += 1
    return bad.sum()


def verify():
    """Compare tanh32 (with AVX-512 also its 16-wide form) and exp32 with numba's np.tanh and
    np.exp on all 2^32 float32 bit patterns, in parallel. Returns (tanh mismatches, exp
    mismatches); a NaN counts as equal to any NaN."""
    bad = _mismatches()
    vec = int(_vec_mismatches()) if HAS_AVX512 else 0
    return int(bad[0]) + vec, int(bad[1])


@njit(parallel=True, cache=True)
def _log_mismatches():
    """Inputs among all 2^32 for which log32, as array form or as scalar, differs from the library
    in any bit, NaN results included."""
    n_chunks = (1 << 32) // _CHUNK
    bad = np.zeros(n_chunks, np.int64)
    for c in prange(n_chunks):
        x = (np.arange(_CHUNK, dtype=np.uint32) + np.uint32(c * _CHUNK)).view(np.float32)
        y = np.empty_like(x)
        log32_into(x, y)
        for i in range(_CHUNK):
            want = _f32_bits(np.log(x[i]))
            if _f32_bits(y[i]) != want or _f32_bits(log32(x[i])) != want:
                bad[c] += 1
    return bad.sum()


def verify_log():
    """Compare log32 with numba's np.log on all 2^32 float32 bit patterns, in parallel and bit for
    bit, so a NaN must carry the library's sign and payload. Returns the number of mismatches."""
    return int(_log_mismatches())


if __name__ == "__main__":
    print("mismatches (tanh, exp):", verify())
    print("mismatches (log):", verify_log())
