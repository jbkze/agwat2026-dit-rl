"""Matrix products of the PPO networks in a fixed summation order, without calling BLAS.

For the small matrices of the networks a BLAS call costs more in packing, dispatch and the
allocated result than in arithmetic. The functions here write into a given array and sum in the
order of the kernel that numba's np.dot on float32 runs in OpenBLAS with its SkylakeX kernels
(scipy's build on an x86 processor with AVX-512, where the trainer was written): sgemm when both
dimensions of the result exceed 1, sgemv for a matrix times a vector given as an (n, 1) or (1, k)
matrix, and sdot when both are 1.

- sgemm (both result dimensions > 1): every element is one fused multiply-add chain over k from
  zero, `acc = fma(a[i, p], b[p, j], acc)` (`matmul`, `matmul_tn`). This holds for the shapes of the
  networks but not for all: with 32 or more terms, x @ w differs when the columns of the result
  leave a remainder of 1 to 8 modulo 16 (the 8-wide tail of the small-matrix kernel), and d @ w.T
  differs for results of at most 1,200 elements (the small-matrix kernel for a transposed left
  operand). Those shapes go to np.dot.
- sgemv "n" (y[m] = x[k] @ w[k, m], `gemv_n`): with at most 48 terms (and not 4) one chain per
  element; otherwise blocks of 8 terms (then 4, 2, 1), each summed from zero and then added to y,
  with the first rows (m & 4, m & 8) summing even and odd terms apart, and the last m & 3 rows one
  chain each.
- sgemv "t" (y[n] = h[n, k] @ w[k], `gemv_t`): per output an 8-lane (4-lane for the last n & 3
  outputs) accumulator over the terms, reduced pairwise at the end.
- sdot (`sdot`): four 16-lane accumulators for 64 terms, reduced in a fixed tree.

These orders define the trainer's numbers on every machine. `dot`, `dot_tn` and `dot_nt` choose the
kernel as numba's np.dot does and call np.dot itself (into the given array, still without
allocating) for the shapes whose order is not reproduced, so for those the machine's BLAS decides
the bits. Another BLAS (the Apple M3, other x86 kernels) sums in other orders, so there many shapes
differ from np.dot in the last bits, which is expected; `ditrl batch regress compare` checks the
trainer's bits per machine. `python -m ditrl.training.kernels.blas` compares every function with
np.dot on random data, which agrees only with OpenBLAS's SkylakeX kernels.
"""

from __future__ import annotations

import platform

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.core.imputils import impl_ret_borrowed
from numba.extending import intrinsic
from numba.np.arrayobj import populate_array

LANES = 16   # floats per vector of OpenBLAS's SkylakeX kernels (one AVX-512 register)

# Tiles of the sums (`_sum_tiles`): rows per tile for each width of a tile in columns, for the
# products with one weight matrix (True) and for those with a matrix per agent (False). Every
# element is summed in the same order whatever the tile, so the tiles choose only the speed. On x86
# a tile of 16 columns is one AVX-512 register and the columns left over take one masked tile.
# Elsewhere (ARM's NEON has 4-float registers and no masked loads, which LLVM would emulate lane by
# lane) the accumulators of a tile fit into the 32 vector registers, and the columns left over go
# in tiles of 8, 4 and 1 with more rows, so that enough chains run side by side.
MASKED_TAIL = platform.machine().lower() in ("x86_64", "amd64")
if MASKED_TAIL:
    TILE = {True: {LANES: 8}, False: {LANES: 8}}
else:
    TILE = {True: {16: 4, 8: 8, 4: 16, 1: 16}, False: {16: 2}}


@intrinsic
def fma(typingctx, a, b, c):
    """a * b + c with one rounding (llvm.fma), for three float32 or three float64."""
    if not (a == b == c and a in (types.float32, types.float64)):
        return None

    def codegen(context, builder, signature, args):
        ty = context.get_value_type(a)
        name = "llvm.fma.f32" if a == types.float32 else "llvm.fma.f64"
        fn = cgutils.get_or_insert_function(builder.module, ir.FunctionType(ty, [ty] * 3), name)
        return builder.call(fn, args)
    return a(a, b, c), codegen


@intrinsic
def view2d(typingctx, buf, at, rows, cols):
    """buf.reshape(-1)[at:at + rows * cols].reshape(rows, cols) for a C-contiguous array, without
    bounds checks. numba's reshape calls a C helper (about 20 ns), which matters for the many
    small views of the update and of act_agent; this view only fills in the array structure."""
    if not (isinstance(buf, types.Array) and buf.layout == "C"
            and all(isinstance(t, types.Integer) for t in (at, rows, cols))):
        return None
    retty = types.Array(buf.dtype, 2, "C")
    sig = retty(buf, at, rows, cols)

    def codegen(context, builder, signature, args):
        src = context.make_array(signature.args[0])(context, builder, args[0])
        dst = context.make_array(retty)(context, builder)
        intp = context.get_value_type(types.intp)
        at_, rows_, cols_ = (context.cast(builder, v, t, types.intp)
                             for v, t in zip(args[1:], signature.args[1:]))
        itemsize = context.get_constant(types.intp, context.get_abi_sizeof(
            context.get_data_type(buf.dtype)))
        populate_array(dst, data=builder.gep(src.data, [at_]),
                       shape=cgutils.pack_array(builder, [rows_, cols_], intp),
                       strides=cgutils.pack_array(builder, [builder.mul(cols_, itemsize), itemsize],
                                                  intp),
                       itemsize=itemsize, meminfo=src.meminfo, parent=src.parent)
        return impl_ret_borrowed(context, builder, retty, dst._getvalue())
    return sig, codegen


def _sum_tiles(context, builder, mode, n, k, c0, c1, a_ptr, w_ptr, o_ptr, shared_w):
    """The sums of `_chains_codegen` for the rows 0 .. n-1 and the columns c0 .. c1-1 of out, in
    tiles of the sizes TILE[shared_w] gives: k terms per element, a_ptr(i, p) the address (i8*) of
    term p of row i, w_ptr(i, p, col) that of w[p, col] for row i (the same for every row if
    shared_w) and o_ptr(i, col) that of out[i, col], col in bytes. The accumulators of a tile stay
    in vector registers for the whole sum. The order of the sums of an element does not depend on
    the tile, so neither do the bits."""
    i64, i32, i1 = ir.IntType(64), ir.IntType(32), ir.IntType(1)
    f32 = ir.FloatType()
    mod = builder.module
    rows_of = TILE[shared_w]   # rows per tile of each width
    width = max(rows_of)
    rows_max = max(rows_of.values())
    align = ir.Constant(i32, 4)

    def const(v):
        return ir.Constant(i64, v)

    def vtype(w):
        return f32 if w == 1 else ir.VectorType(f32, w)

    def fma_of(w):
        ty = vtype(w)
        name = "llvm.fma.f32" if w == 1 else f"llvm.fma.v{w}f32"
        return cgutils.get_or_insert_function(mod, ir.FunctionType(ty, [ty] * 3), name)

    def zero(w):
        return ir.Constant(f32, 0.0) if w == 1 else ir.Constant(vtype(w), [0.0] * w)

    slots = {}   # accumulators per vector width: (accs, sums, odds), rows_max each

    def accumulators(w):
        if w not in slots:
            slots[w] = tuple([cgutils.alloca_once(builder, vtype(w)) for _ in range(rows_max)]
                             for _ in range(3))
        return slots[w]

    def splat(x, w):
        if w == 1:
            return x
        v = builder.insert_element(ir.Constant(vtype(w), ir.Undefined), x, ir.Constant(i32, 0))
        return builder.shuffle_vector(v, v, ir.Constant(ir.VectorType(i32, w), [0] * w))

    def tile(i0, r, col, w, mask):
        """Rows i0 .. i0+r-1 and columns col .. col+w-1 (col in elements); with a mask, only
        its lanes are loaded and stored."""
        accs, sums, odds = accumulators(w)
        fma_w = fma_of(w)
        vptr = vtype(w).as_pointer()
        col_b = builder.mul(col, const(4))
        if mask is not None:
            load_m = cgutils.get_or_insert_function(
                mod, ir.FunctionType(vtype(w), [vptr, i32, ir.VectorType(i1, w), vtype(w)]),
                f"llvm.masked.load.v{w}f32.p0v{w}f32")
            store_m = cgutils.get_or_insert_function(
                mod, ir.FunctionType(ir.VoidType(), [vtype(w), vptr, i32, ir.VectorType(i1, w)]),
                f"llvm.masked.store.v{w}f32.p0v{w}f32")

        def load_w(i, p):
            ptr = builder.bitcast(w_ptr(i, p, col_b), vptr)
            if mask is None:
                return builder.load(ptr, align=4)
            return builder.call(load_m, [ptr, align, mask, zero(w)])

        def chain(p0, count, into, step=1):
            """into[q] = terms p0, p0 + step, ... (count of them) of row i0 + q, one fused
            chain from zero."""
            for acc in into[:r]:
                builder.store(zero(w), acc)
            with cgutils.for_range(builder, count) as loop:
                p = builder.add(p0, builder.mul(loop.index, const(step)))
                shared = load_w(i0, p) if shared_w else None
                for q in range(r):
                    i = builder.add(i0, const(q))
                    wv = shared if shared_w else load_w(i, p)
                    x = builder.load(builder.bitcast(a_ptr(i, p), f32.as_pointer()))
                    builder.store(builder.call(fma_w, [splat(x, w), wv, builder.load(into[q])]),
                                  into[q])

        def add_block(p0, size):
            if mode == "parity" and size >= 4:   # even and odd terms summed apart
                chain(p0, const(size // 2), accs, 2)
                chain(builder.add(p0, const(1)), const(size // 2), odds, 2)
                for q in range(r):
                    builder.store(builder.fadd(builder.load(accs[q]), builder.load(odds[q])),
                                  accs[q])
            else:
                chain(p0, const(size), accs)
            for q in range(r):
                builder.store(builder.fadd(builder.load(sums[q]), builder.load(accs[q])), sums[q])

        if mode != "chain":   # blocks of 8 terms while 8 are left, then 4, 2 and 1
            for total in sums[:r]:
                builder.store(zero(w), total)
            n8 = builder.lshr(k, const(3))
            with cgutils.for_range(builder, n8) as blk:
                add_block(builder.mul(blk.index, const(8)), 8)
            p = builder.mul(n8, const(8))
            for size in (4, 2, 1):
                has = builder.icmp_unsigned("!=", builder.and_(k, const(size)), const(0))
                with builder.if_then(has):
                    add_block(p, size)
                p = builder.select(has, builder.add(p, const(size)), p)
            result = sums
        else:
            chain(const(0), k, accs)
            result = accs
        for q in range(r):
            ptr = builder.bitcast(o_ptr(builder.add(i0, const(q)), col_b), vptr)
            if mask is None:
                builder.store(builder.load(result[q]), ptr, align=4)
            else:
                builder.call(store_m, [builder.load(result[q]), ptr, align, mask])

    def columns(each):
        """each(col, w, mask) for the tiles of columns c0 .. c1-1: whole tiles of `width`
        columns, then the columns left, in one masked tile where masked loads are native (x86),
        else in tiles of 8, 4 and 1 columns."""
        full = builder.udiv(builder.sub(c1, c0), const(width))
        with cgutils.for_range(builder, full) as jb:
            each(builder.add(c0, builder.mul(jb.index, const(width))), width, None)
        start = builder.add(c0, builder.mul(full, const(width)))
        if MASKED_TAIL:
            left = builder.sub(c1, start)
            lanes = ir.Constant(ir.VectorType(i64, width), list(range(width)))
            with builder.if_then(builder.icmp_unsigned(">", left, const(0))):
                v = builder.insert_element(ir.Constant(ir.VectorType(i64, width), ir.Undefined),
                                           left, ir.Constant(i32, 0))
                v = builder.shuffle_vector(v, v, ir.Constant(ir.VectorType(i32, width),
                                                             [0] * width))
                each(start, width, builder.icmp_unsigned("<", lanes, v))
            return
        for w in (8, 4):
            if w < width:
                has = builder.icmp_unsigned(">=", builder.sub(c1, start), const(w))
                with builder.if_then(has):
                    each(start, w, None)
                start = builder.select(has, builder.add(start, const(w)), start)
        with cgutils.for_range(builder, builder.sub(c1, start)) as js:
            each(builder.add(start, js.index), 1, None)

    def rows(top, each):
        """each(i0, r) for the rows in blocks of `top` rows, then of top/2, top/4, .. 1."""
        full_rows = builder.udiv(n, const(top))
        with cgutils.for_range(builder, full_rows) as ib:
            each(builder.mul(ib.index, const(top)), top)
        done = builder.mul(full_rows, const(top))
        r = top // 2
        while r >= 1:
            has = builder.icmp_unsigned(">=", builder.sub(n, done), const(r))
            with builder.if_then(has):
                each(done, r)
            done = builder.select(has, builder.add(done, const(r)), done)
            r //= 2

    if shared_w:   # one w: a column tile of it serves every row; rows per tile by its width
        columns(lambda col, w, mask: rows(rows_of[w], lambda i0, r: tile(i0, r, col, w, mask)))
    else:   # a w per row: the rows of a tile go through all their columns while w is in cache
        rows(rows_of[width], lambda i0, r: columns(lambda col, w, mask: tile(i0, r, col, w, mask)))


def _chains_codegen(mode):
    """Code of `_chains` (mode "chain"), `_block_chains` ("blocks") and `_parity_chains`
    ("parity")."""

    def codegen(context, builder, signature, args):
        i8p = ir.IntType(8).as_pointer()
        aa = context.make_array(signature.args[0])(context, builder, args[0])
        bb = context.make_array(signature.args[2])(context, builder, args[2])
        oo = context.make_array(signature.args[3])(context, builder, args[3])
        a_shape = cgutils.unpack_tuple(builder, aa.shape)
        a_strides = cgutils.unpack_tuple(builder, aa.strides)
        b_strides = cgutils.unpack_tuple(builder, bb.strides)
        o_shape = cgutils.unpack_tuple(builder, oo.shape)
        o_strides = cgutils.unpack_tuple(builder, oo.strides)
        t = args[1]
        k = builder.select(t, a_shape[0], a_shape[1])
        sa_i = builder.select(t, a_strides[1], a_strides[0])   # bytes between rows of A
        sa_p = builder.select(t, a_strides[0], a_strides[1])   # bytes between terms
        n, m = o_shape
        a_data = builder.bitcast(aa.data, i8p)
        b_data = builder.bitcast(bb.data, i8p)
        o_data = builder.bitcast(oo.data, i8p)
        _sum_tiles(context, builder, mode, n, k, ir.Constant(ir.IntType(64), 0), m,
                   lambda i, p: builder.gep(a_data, [builder.add(builder.mul(i, sa_i),
                                                                 builder.mul(p, sa_p))]),
                   lambda i, p, col: builder.gep(b_data, [builder.add(builder.mul(p, b_strides[0]),
                                                                      col)]),
                   lambda i, col: builder.gep(o_data, [builder.add(builder.mul(i, o_strides[0]),
                                                                   col)]),
                   True)
        return context.get_dummy_value()
    return codegen


def _chains_signature(a, trans, b, out):
    f32 = types.float32
    if not (isinstance(a, types.Array) and a.ndim == 2 and a.dtype == f32
            and isinstance(b, types.Array) and b.ndim == 2 and b.dtype == f32
            and b.layout in "CA" and isinstance(out, types.Array) and out.ndim == 2
            and out.dtype == f32 and out.layout in "CA" and isinstance(trans, types.Boolean)):
        return None
    return types.void(a, trans, b, out)


@intrinsic
def _chains(typingctx, a, trans, b, out):
    """out[i, j] = sum over p of A[i, p] * b[p, j] as one fused chain over p from zero per
    element, with A = a, or a.T if trans. The rows of b and out must be contiguous (a C array or
    a slice of its columns).

    numba's loops keep a running sum in memory, so each step of a chain waits for the store of
    the step before; this kernel keeps a tile of the result (TILE) in vector registers for the
    whole chain. The order of every chain is the same, so the bits are those of a scalar loop."""
    sig = _chains_signature(a, trans, b, out)
    return None if sig is None else (sig, _chains_codegen("chain"))


@intrinsic
def _block_chains(typingctx, a, trans, b, out):
    """As `_chains`, but the terms are summed in blocks as sgemv_kernel_4x8 does: 8 terms at a
    time while 8 are left, then 4, 2 and 1, each block one fused chain from zero, and the block
    sums added in order to a total that starts at zero."""
    sig = _chains_signature(a, trans, b, out)
    return None if sig is None else (sig, _chains_codegen("blocks"))


@intrinsic
def _parity_chains(typingctx, a, trans, b, out):
    """As `_block_chains`, but a block of 8 or 4 terms is the sum of two chains, over its even and
    over its odd terms, as in the 4- and 8-row tails of sgemv_kernel_4x8 and _4x4."""
    sig = _chains_signature(a, trans, b, out)
    return None if sig is None else (sig, _chains_codegen("parity"))


@njit(cache=True)
def matmul(x, w, out):
    """out[n, m] = x[n, k] @ w[k, m] in sgemm's order: one fused chain over k per element."""
    _chains(x, False, w, out)


@njit(cache=True)
def matmul_tn(a, d, out):
    """out[k, m] = a[n, k].T @ d[n, m] in sgemm's order (one chain over n per element)."""
    _chains(a, True, d, out)


@njit(cache=True)
def gemv_n(a, trans, w, y):
    """y[0, :] = A @ w[k, m] as sgemv "n" (w is the column-major m x k matrix), with the 1 x k
    row A = a, or a.T if trans. Returns False, without writing y, for shapes whose order is not
    reproduced (k = 4, or k > 48 with fewer than 4 or more than 4,096 rows of y)."""
    k, m = w.shape
    if k <= 48 and k != 4 and m <= 16384:   # sgemv_kernel_n_128: one chain per element
        _chains(a, trans, w, y)
        return True
    if k == 4 or m < 4 or m > 4096:
        return False
    _block_chains(a, trans, w, y)   # sgemv_kernel_4x8, _4x4 and the AVX-512 kernel_n_64
    rows = m - (m & 3)
    head = (rows & 4) + (rows & 8)   # the 4- and 8-row tails of sgemv_kernel_4x8 come first
    if head:   # there the blocks of 8 and 4 sum even and odd terms apart
        _parity_chains(a, trans, w[:, :head], y[:, :head])
    if rows < m:   # the last m & 3 rows: one chain over all terms
        _chains(a, trans, w[:, rows:], y[:, rows:])
    return True


def _agent_chains_codegen(mode):
    """Code of `_agent_chains` ("chain"), `_agent_block_chains` ("blocks") and
    `_agent_parity_chains` ("parity"): the sums of `_chains_codegen` for one row per agent, each
    row with the weights of its own agent."""

    def codegen(context, builder, signature, args):
        i64 = ir.IntType(64)
        i8p = ir.IntType(8).as_pointer()
        xx = context.make_array(signature.args[0])(context, builder, args[0])
        ff = context.make_array(signature.args[1])(context, builder, args[1])
        gg = context.make_array(signature.args[2])(context, builder, args[2])
        oo = context.make_array(signature.args[7])(context, builder, args[7])
        w0, m, j0, j1 = (context.cast(builder, v, t, types.int64)
                         for v, t in zip(args[3:7], signature.args[3:7]))
        n, k = cgutils.unpack_tuple(builder, xx.shape)
        x_row = cgutils.unpack_tuple(builder, xx.strides)[0]
        f_row = cgutils.unpack_tuple(builder, ff.strides)[0]
        o_row = cgutils.unpack_tuple(builder, oo.strides)[0]
        x_data = builder.bitcast(xx.data, i8p)
        f_data = builder.bitcast(ff.data, i8p)
        o_data = builder.bitcast(oo.data, i8p)
        four = ir.Constant(i64, 4)
        row_bytes = builder.mul(m, four)

        def w_ptr(i, p, col):   # W[p, col] of the agent of row i
            a = builder.load(builder.gep(gg.data, [i]))
            base = builder.add(builder.mul(a, f_row), builder.mul(w0, four))
            return builder.gep(f_data, [builder.add(base, builder.add(builder.mul(p, row_bytes),
                                                                      col))])

        _sum_tiles(context, builder, mode, n, k, j0, j1,
                   lambda i, p: builder.gep(x_data, [builder.add(builder.mul(i, x_row),
                                                                 builder.mul(p, four))]),
                   w_ptr,
                   lambda i, col: builder.gep(o_data, [builder.add(builder.mul(i, o_row), col)]),
                   False)
        return context.get_dummy_value()
    return codegen



def _agent_chains_signature(x, flat, agents, w0, m, j0, j1, out):
    f32 = types.float32
    if not (all(isinstance(t, types.Array) and t.ndim == 2 and t.dtype == f32 and t.layout == "C"
                for t in (x, flat, out))
            and isinstance(agents, types.Array) and agents.ndim == 1
            and agents.dtype == types.int64 and agents.layout == "C"
            and all(isinstance(t, types.Integer) for t in (w0, m, j0, j1))):
        return None
    return types.void(x, flat, agents, w0, m, j0, j1, out)


@intrinsic
def _agent_chains(typingctx, x, flat, agents, w0, m, j0, j1, out):
    """out[g, j] = x[g, :] @ W_g[:, j] for j0 <= j < j1 as one fused chain over the terms per
    element, W_g the k x m matrix at flat[agents[g], w0:] (k = x.shape[1]). Several agents
    at a time (TILE): their chains are independent and run side by side."""
    sig = _agent_chains_signature(x, flat, agents, w0, m, j0, j1, out)
    return None if sig is None else (sig, _agent_chains_codegen("chain"))


@intrinsic
def _agent_block_chains(typingctx, x, flat, agents, w0, m, j0, j1, out):
    """As `_agent_chains` with the blocks of `_block_chains`."""
    sig = _agent_chains_signature(x, flat, agents, w0, m, j0, j1, out)
    return None if sig is None else (sig, _agent_chains_codegen("blocks"))


@intrinsic
def _agent_parity_chains(typingctx, x, flat, agents, w0, m, j0, j1, out):
    """As `_agent_chains` with the blocks of `_parity_chains`."""
    sig = _agent_chains_signature(x, flat, agents, w0, m, j0, j1, out)
    return None if sig is None else (sig, _agent_chains_codegen("parity"))


@njit(cache=True)
def gemv_agents(x, flat, agents, w0, m, out, xs, ys):
    """out[g, :m] = x[g:g + 1] @ W_g for every row g of x[G, k], with the bits of `dot` on that row
    alone, W_g the k x m matrix at flat[agents[g], w0:]. The agents run side by side where gemv_n's
    order is reproduced, else one at a time through `dot` (xs and ys, of at least k and m floats,
    are space for that)."""
    G, k = x.shape
    if m > 1 and k <= 48 and k != 4 and m <= 16384:
        _agent_chains(x, flat, agents, w0, m, 0, m, out)
    elif m > 1 and k > 48 and m >= 4 and m <= 4096:
        rows = m - (m & 3)
        head = (rows & 4) + (rows & 8)
        if head:
            _agent_parity_chains(x, flat, agents, w0, m, 0, head, out)
        if rows > head:
            _agent_block_chains(x, flat, agents, w0, m, head, rows, out)
        if rows < m:
            _agent_chains(x, flat, agents, w0, m, rows, m, out)
    else:
        xg = view2d(xs, 0, 1, k)
        yg = view2d(ys, 0, 1, m)
        for g in range(G):
            for p in range(k):
                xg[0, p] = x[g, p]
            dot(xg, view2d(flat[agents[g]], w0, k, m), yg)
            for j in range(m):
                out[g, j] = yg[0, j]


@intrinsic
def _lane_dots(typingctx, h, w, y):
    """y[i, 0] = h[i, :] @ w[:, 0] for the first n - n % 4 rows as sgemv_kernel_4x4 (sgemv "t")
    does: an 8-lane accumulator, lane l a fused chain over the terms p = l (mod 8), reduced as
    ((c0+c4)+(c1+c5))+((c2+c6)+(c3+c7)). h, w[k, 1] and y[n, 1] are C-contiguous, k % 8 == 0."""
    f32 = types.float32
    if not all(isinstance(t, types.Array) and t.ndim == 2 and t.dtype == f32 and t.layout == "C"
               for t in (h, w, y)):
        return None
    sig = types.void(h, w, y)

    def codegen(context, builder, signature, args):
        i64, i32 = ir.IntType(64), ir.IntType(32)
        fl = ir.FloatType()
        vec = ir.VectorType(fl, 8)
        hh, ww, yy = (context.make_array(t)(context, builder, v)
                      for t, v in zip(signature.args, args))
        n, k = cgutils.unpack_tuple(builder, hh.shape)
        h_row = cgutils.unpack_tuple(builder, hh.strides)[0]
        i8p = ir.IntType(8).as_pointer()
        h_data = builder.bitcast(hh.data, i8p)
        w_data = builder.bitcast(ww.data, vec.as_pointer())
        y_data = yy.data
        fma_v = cgutils.get_or_insert_function(builder.module, ir.FunctionType(vec, [vec] * 3),
                                               "llvm.fma.v8f32")
        acc = cgutils.alloca_once(builder, vec)
        n4 = builder.sub(n, builder.and_(n, ir.Constant(i64, 3)))
        with cgutils.for_range(builder, n4) as row:
            builder.store(ir.Constant(vec, [0.0] * 8), acc)
            base = builder.gep(h_data, [builder.mul(row.index, h_row)])
            hv_ptr = builder.bitcast(base, vec.as_pointer())
            with cgutils.for_range(builder, builder.lshr(k, ir.Constant(i64, 3))) as q:
                hv = builder.load(builder.gep(hv_ptr, [q.index]), align=4)
                wv = builder.load(builder.gep(w_data, [q.index]), align=4)
                builder.store(builder.call(fma_v, [hv, wv, builder.load(acc)]), acc)
            c = builder.load(acc)
            lane = [builder.extract_element(c, ir.Constant(i32, l)) for l in range(8)]
            s = [builder.fadd(lane[l], lane[l + 4]) for l in range(4)]
            total = builder.fadd(builder.fadd(s[0], s[1]), builder.fadd(s[2], s[3]))
            builder.store(total, builder.gep(y_data, [row.index]))
        return context.get_dummy_value()
    return sig, codegen


@njit(cache=True)
def gemv_t(h, w, y):
    """y[:, 0] = h[n, k] @ w[k, 1] as sgemv "t": groups of 4 outputs as `_lane_dots`; the last
    n & 3 outputs (SSE kernels 4x2, 4x1) use 4 lanes with separate multiply and add. Returns False
    for shapes not reproduced (k not a multiple of 16, or more than 4,096 terms)."""
    n, k = h.shape
    if k & 15 or k > 4096 or k == 0:
        return False
    _lane_dots(h, w, y)
    if (n & 3) == 0:
        return True
    n4 = n - (n & 3)
    lanes = np.empty(8, np.float32)
    if n & 2:   # sgemv_kernel_4x2: one 4-lane accumulator per output
        for i in range(n4, n4 + 2):
            for l in range(4):
                lanes[l] = np.float32(0.0)
            for p0 in range(0, k, 4):
                for l in range(4):
                    lanes[l] = lanes[l] + h[i, p0 + l] * w[p0 + l, 0]
            y[i, 0] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
    if n & 1:   # sgemv_kernel_4x1: two 4-lane accumulators, alternating every 4 terms
        i = n - 1
        for l in range(8):
            lanes[l] = np.float32(0.0)
        for p0 in range(0, k, 8):
            for l in range(8):
                lanes[l] = lanes[l] + h[i, p0 + l] * w[p0 + l, 0]
        s0 = lanes[0] + lanes[4]
        s1 = lanes[1] + lanes[5]
        s2 = lanes[2] + lanes[6]
        s3 = lanes[3] + lanes[7]
        y[i, 0] = (s0 + s1) + (s2 + s3)
    return True


@njit(cache=True)
def _sdot_lane(x, w, l):
    """Lane l of sdot's 8 lanes after the first two folds."""
    a0 = x[l] * w[l] + x[l + 8] * w[l + 8]
    a1 = x[16 + l] * w[16 + l] + x[24 + l] * w[24 + l]
    a2 = x[32 + l] * w[32 + l] + x[40 + l] * w[40 + l]
    a3 = x[48 + l] * w[48 + l] + x[56 + l] * w[56 + l]
    return ((a0 + a1) + a2) + a3


@njit(cache=True)
def sdot(x, w):
    """x[64] @ w[64] as OpenBLAS's sdot: 16-lane accumulators q = 0..3 over x[16 q:][:16] (one
    product each), folded 16 -> 8 lanes, summed ((q0+q1)+q2)+q3, folded 8 -> 4 and reduced
    pairwise."""
    return (((_sdot_lane(x, w, 0) + _sdot_lane(x, w, 4))
             + (_sdot_lane(x, w, 1) + _sdot_lane(x, w, 5)))
            + ((_sdot_lane(x, w, 2) + _sdot_lane(x, w, 6))
               + (_sdot_lane(x, w, 3) + _sdot_lane(x, w, 7))))


@njit(cache=True)
def dot(x, w, out):
    """out[n, m] = x[n, k] @ w[k, m] in the order of OpenBLAS's kernel for the shape."""
    n, k = x.shape
    m = w.shape[1]
    if n > 1 and m > 1:
        if n * k * m <= 1_000_000 and (k < 32 or m % 16 == 0 or m % 16 > 8):
            matmul(x, w, out)
        else:
            np.dot(x, w, out)
    elif n > 1:
        if not gemv_t(x, w, out):
            np.dot(x, w, out)
    elif m > 1:
        if not gemv_n(x, False, w, out):
            np.dot(x, w, out)
    elif k == 64:
        out[0, 0] = sdot(x[0], w[:, 0])
    else:
        np.dot(x, w, out)


@njit(cache=True)
def dot_tn(a, d, out):
    """out[k, m] = a[n, k].T @ d[n, m] in the order of OpenBLAS's kernel for the shape."""
    n, k = a.shape
    m = d.shape[1]
    if k > 1 and m > 1 and n * k * m <= 1_000_000:
        matmul_tn(a, d, out)
    elif k > 1 and m == 1:   # a.T is F-ordered: sgemv "n" over the rows of a
        if not gemv_n(d, True, a, view2d(out, 0, 1, k)):
            np.dot(a.T, d, out)
    else:
        np.dot(a.T, d, out)


def _transpose_masks(bit):
    """Shuffle masks of one round of a 16 x 16 transpose: rows i (bit clear) and i + bit (set)
    exchange the elements whose row and column differ in that bit of their index."""
    low = [c if not c & bit else LANES + c - bit for c in range(LANES)]
    high = [c + bit if not c & bit else LANES + c for c in range(LANES)]
    return low, high


@intrinsic
def _transpose(typingctx, w, wt):
    """wt[:k, :m] = w[:m, :k].T for C-contiguous float32 matrices, in 16 x 16 tiles: 16 rows
    loaded (masked at the edges), four rounds of two-register shuffles, 16 rows stored."""
    f32 = types.float32
    if not all(isinstance(t, types.Array) and t.ndim == 2 and t.dtype == f32 and t.layout == "C"
               for t in (w, wt)):
        return None
    sig = types.void(w, wt)

    def codegen(context, builder, signature, args):
        i1, i32, i64 = ir.IntType(1), ir.IntType(32), ir.IntType(64)
        vec = ir.VectorType(ir.FloatType(), LANES)
        vmask = ir.VectorType(i1, LANES)
        vptr = vec.as_pointer()
        mod = builder.module
        load_m = cgutils.get_or_insert_function(
            mod, ir.FunctionType(vec, [vptr, i32, vmask, vec]), "llvm.masked.load.v16f32.p0v16f32")
        store_m = cgutils.get_or_insert_function(
            mod, ir.FunctionType(ir.VoidType(), [vec, vptr, i32, vmask]),
            "llvm.masked.store.v16f32.p0v16f32")
        src = context.make_array(signature.args[0])(context, builder, args[0])
        dst = context.make_array(signature.args[1])(context, builder, args[1])
        m, k = cgutils.unpack_tuple(builder, src.shape)
        ld_dst = cgutils.unpack_tuple(builder, dst.shape)[1]
        zero = ir.Constant(vec, [0.0] * LANES)
        lanes = ir.Constant(ir.VectorType(i64, LANES), list(range(LANES)))
        align = ir.Constant(i32, 4)
        rounds = [(bit, _transpose_masks(bit)) for bit in (8, 4, 2, 1)]
        vidx = ir.VectorType(i32, LANES)

        def const(v):
            return ir.Constant(i64, v)

        def splat(x):
            v = builder.insert_element(ir.Constant(ir.VectorType(i64, LANES), ir.Undefined), x,
                                       ir.Constant(i32, 0))
            return builder.shuffle_vector(v, v, ir.Constant(ir.VectorType(i32, LANES), [0] * LANES))

        def tiles(size):
            return builder.udiv(builder.add(size, const(LANES - 1)), const(LANES))

        none = ir.Constant(vmask, [0] * LANES)

        def tile(r0, c0, cols_in_src, cols_in_dst):
            """The tile at row r0, column c0 of w; masks None: a full tile."""
            rows = []
            for q in range(LANES):   # row r0 + q of w, columns c0 ..
                r = builder.add(r0, const(q))
                p = builder.bitcast(builder.gep(src.data, [builder.add(builder.mul(r, k), c0)]),
                                    vptr)
                if cols_in_src is None:
                    rows.append(builder.load(p, align=4))
                else:
                    mask = builder.select(builder.icmp_unsigned("<", r, m), cols_in_src, none)
                    rows.append(builder.call(load_m, [p, align, mask, zero]))
            for bit, (low, high) in rounds:
                out = list(rows)
                for i in range(LANES):
                    if not i & bit:
                        a, b = rows[i], rows[i + bit]
                        out[i] = builder.shuffle_vector(a, b, ir.Constant(vidx, low))
                        out[i + bit] = builder.shuffle_vector(a, b, ir.Constant(vidx, high))
                rows = out
            for q in range(LANES):   # row c0 + q of wt, columns r0 ..
                c = builder.add(c0, const(q))
                at = builder.add(builder.mul(c, ld_dst), r0)
                p = builder.bitcast(builder.gep(dst.data, [at]), vptr)
                if cols_in_dst is None:
                    builder.store(rows[q], p, align=4)
                else:
                    mask = builder.select(builder.icmp_unsigned("<", c, k), cols_in_dst, none)
                    builder.call(store_m, [rows[q], p, align, mask])

        with cgutils.for_range(builder, tiles(m)) as tr:
            r0 = builder.mul(tr.index, const(LANES))
            cols_in_dst = builder.icmp_unsigned("<", lanes, splat(builder.sub(m, r0)))
            with cgutils.for_range(builder, tiles(k)) as tc:
                c0 = builder.mul(tc.index, const(LANES))
                inside = builder.and_(
                    builder.icmp_unsigned(">=", builder.sub(m, r0), const(LANES)),
                    builder.icmp_unsigned(">=", builder.sub(k, c0), const(LANES)))
                with builder.if_else(inside) as (whole, edge):
                    with whole:   # plain loads and stores, which a later load can forward from
                        tile(r0, c0, None, None)
                    with edge:
                        tile(r0, c0, builder.icmp_unsigned("<", lanes, splat(builder.sub(k, c0))),
                             cols_in_dst)
        return context.get_dummy_value()
    return sig, codegen


@njit(cache=True)
def dot_nt(d, w, wt, out):
    """out[n, m] = d[n, k] @ w[m, k].T in the order of OpenBLAS's kernel for the shape; wt[k, m]
    is space for w.T."""
    n, k = d.shape
    m = w.shape[0]
    if n > 1 and m > 1 and k <= 256 and (k < 32 or n * m > 1200):
        _transpose(w, wt)
        matmul(d, wt, out)
    else:
        np.dot(d, w.T, out)


@njit(cache=True)
def _reference_sum(a, i, w, j, p0, count, step):
    """Terms p0, p0 + step, .. (count of them) of a[i, :] @ w[:, j], one fused chain from zero,
    one element at a time."""
    acc = np.float32(0.0)
    for c in range(count):
        p = p0 + c * step
        acc = fma(a[i, p], w[p, j], acc)
    return acc


@njit(cache=True)
def _reference(a, w, mode):
    """The sums of `_chains` (mode 0), `_block_chains` (1) and `_parity_chains` (2) for a @ w, one
    element at a time."""
    n, k = a.shape
    out = np.empty((n, w.shape[1]), np.float32)
    for i in range(n):
        for j in range(w.shape[1]):
            if mode == 0:
                out[i, j] = _reference_sum(a, i, w, j, 0, k, 1)
                continue
            total = np.float32(0.0)
            p = 0
            for size in (8, 4, 2, 1):
                while k - p >= size:
                    if mode == 2 and size >= 4:
                        block = (_reference_sum(a, i, w, j, p, size // 2, 2)
                                 + _reference_sum(a, i, w, j, p + 1, size // 2, 2))
                    else:
                        block = _reference_sum(a, i, w, j, p, size, 1)
                    total += block
                    p += size
                    if size < 8:
                        break
            out[i, j] = total
    return out


@njit(cache=True)
def _tiled(a, w, mode, out):
    if mode == 0:
        _chains(a, False, w, out)
    elif mode == 1:
        _block_chains(a, False, w, out)
    else:
        _parity_chains(a, False, w, out)


@njit(cache=True)
def _tiled_agents(x, flat, agents, w0, m, j0, j1, mode, out):
    if mode == 0:
        _agent_chains(x, flat, agents, w0, m, j0, j1, out)
    elif mode == 1:
        _agent_block_chains(x, flat, agents, w0, m, j0, j1, out)
    else:
        _agent_parity_chains(x, flat, agents, w0, m, j0, j1, out)


def check_tiles(seed: int = 0) -> tuple[int, int]:
    """The tiled sums (`_sum_tiles`, with one weight matrix and with one per agent) against the
    same sums one element at a time, on random data for many shapes and every mode; returns the
    numbers of shapes tried and of shapes that differ. The order of the sums is the same, so
    nothing may differ on any machine."""
    rng = np.random.default_rng(seed)

    def rand(*shape):
        return (rng.standard_normal(shape) * rng.choice([0.01, 1.0, 30.0])).astype(np.float32)

    tried = bad = 0
    for n in (1, 2, 3, 5, 8, 9, 17, 33, 64):
        for k in (1, 3, 4, 7, 8, 13, 16, 31, 64, 65):
            for m in (1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 31, 33, 64):
                a, w = rand(n, k), rand(k, m)
                for mode in (0, 1, 2):
                    out = np.full((n, m), np.nan, np.float32)
                    _tiled(a, w, mode, out)
                    tried += 1
                    bad += not np.array_equal(out, _reference(a, w, mode))
                agents = rng.permutation(n + 2)[:n].astype(np.int64)
                flat = rand(n + 2, 3 + k * m)
                j0 = int(rng.integers(0, m))
                for mode in (0, 1, 2):
                    out = np.full((n, m), np.nan, np.float32)
                    _tiled_agents(a, flat, agents, 3, m, j0, m, mode, out)
                    ref = np.stack([_reference(a[g:g + 1], flat[agents[g], 3:].reshape(k, m),
                                               mode)[0] for g in range(n)])
                    tried += 1
                    bad += not (np.array_equal(out[:, j0:], ref[:, j0:])
                                and np.isnan(out[:, :j0]).all())
    return tried, bad


def _check(seed: int = 0, rounds: int = 3) -> bool:
    """Every function against np.dot on random data, for the shapes of the PPO networks and many
    others; prints the shapes that differ. None differ only where numba's BLAS is OpenBLAS with
    the SkylakeX kernels."""
    rng = np.random.default_rng(seed)

    @njit
    def blas(x, w):
        return np.dot(x, w)

    @njit
    def blas_tn(a, d):
        return np.dot(a.T, d)

    @njit
    def blas_nt(d, w):   # the backward pass: delta @ W.T
        return np.dot(d, w.T)

    def rand(*shape):
        return (rng.standard_normal(shape) * rng.choice([0.01, 1.0, 30.0])).astype(np.float32)

    bad = []
    rows = [1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 31, 32, 33, 63, 64, 65, 100, 128]
    inner = [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 72,
             100, 128]
    tried = 0
    for _ in range(rounds):
        for n in rows:
            for k in inner:
                for m in rows:
                    x, w = rand(n, k), rand(k, m)
                    out = np.full((n, m), np.nan, np.float32)
                    dot(x, w, out)
                    tried += 1
                    if not np.array_equal(out, blas(x, w)):
                        bad.append(f"dot {n}x{k} @ {k}x{m}")
                    a, d = rand(k, n), rand(k, m)   # a[k, n].T @ d[k, m]: n x m
                    out = np.full((n, m), np.nan, np.float32)
                    dot_tn(a, d, out)
                    if not np.array_equal(out, blas_tn(a, d)):
                        bad.append(f"dot_tn {k}x{n}.T @ {k}x{m}")
                    d2, w2 = rand(n, k), rand(m, k)
                    out = np.full((n, m), np.nan, np.float32)
                    dot_nt(d2, w2, np.empty((k, m), np.float32), out)
                    if not np.array_equal(out, blas_nt(d2, w2)):
                        bad.append(f"dot_nt {n}x{k} @ ({m}x{k}).T")
    for line in sorted(set(bad)):
        print("  differs:", line)
    print(f"{tried * 3} products, {len(set(bad))} shapes differ")
    return not bad


if __name__ == "__main__":
    _check()
