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

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.core.imputils import impl_ret_borrowed
from numba.extending import intrinsic
from numba.np.arrayobj import populate_array

LANES = 16   # floats per vector of OpenBLAS's SkylakeX kernels (one AVX-512 register)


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


def _chains_codegen(mode):
    """Code of `_chains` (mode "chain"), `_block_chains` ("blocks") and `_parity_chains`
    ("parity")."""

    def codegen(context, builder, signature, args):
        i64, i32, i1 = ir.IntType(64), ir.IntType(32), ir.IntType(1)
        f32 = ir.FloatType()
        vec = ir.VectorType(f32, LANES)
        vmask = ir.VectorType(i1, LANES)
        vptr = vec.as_pointer()
        i8p = ir.IntType(8).as_pointer()
        mod = builder.module
        fma_v = cgutils.get_or_insert_function(mod, ir.FunctionType(vec, [vec] * 3),
                                               "llvm.fma.v16f32")
        load_m = cgutils.get_or_insert_function(
            mod, ir.FunctionType(vec, [vptr, i32, vmask, vec]), "llvm.masked.load.v16f32.p0v16f32")
        store_m = cgutils.get_or_insert_function(
            mod, ir.FunctionType(ir.VoidType(), [vec, vptr, i32, vmask]),
            "llvm.masked.store.v16f32.p0v16f32")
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
        zero = ir.Constant(vec, [0.0] * LANES)
        lanes = ir.Constant(ir.VectorType(i64, LANES), list(range(LANES)))
        align = ir.Constant(i32, 4)
        accs = [cgutils.alloca_once(builder, vec) for _ in range(8)]
        sums = [cgutils.alloca_once(builder, vec) for _ in range(8)]
        odds = [cgutils.alloca_once(builder, vec) for _ in range(8)]

        def const(v):
            return ir.Constant(i64, v)

        n_cols = builder.udiv(builder.add(m, const(LANES - 1)), const(LANES))

        def splat(x, ty):
            v = builder.insert_element(ir.Constant(ir.VectorType(ty, LANES), ir.Undefined), x,
                                       ir.Constant(i32, 0))
            return builder.shuffle_vector(v, v, ir.Constant(ir.VectorType(i32, LANES), [0] * LANES))

        def chain(i0, r, col, mask, p0, count, into=accs, step=1):
            """into[q] = terms p0, p0 + step, ... (count of them) of row i0 + q, one fused chain
            from zero."""
            for acc in into[:r]:
                builder.store(zero, acc)
            with cgutils.for_range(builder, count) as loop:
                p = builder.add(p0, builder.mul(loop.index, const(step)))
                bp = builder.gep(b_data, [builder.add(builder.mul(p, b_strides[0]), col)])
                w = builder.call(load_m, [builder.bitcast(bp, vptr), align, mask, zero])
                for q in range(r):
                    ap = builder.gep(a_data, [builder.add(builder.mul(builder.add(i0, const(q)), sa_i),
                                                          builder.mul(p, sa_p))])
                    x = builder.load(builder.bitcast(ap, f32.as_pointer()))
                    builder.store(builder.call(fma_v, [splat(x, f32), w, builder.load(into[q])]),
                                  into[q])

        def add_block(i0, r, col, mask, p0, size):
            if mode == "parity" and size >= 4:   # even and odd terms summed apart
                chain(i0, r, col, mask, p0, const(size // 2), accs, 2)
                chain(i0, r, col, mask, builder.add(p0, const(1)), const(size // 2), odds, 2)
                for q in range(r):
                    builder.store(builder.fadd(builder.load(accs[q]), builder.load(odds[q])),
                                  accs[q])
            else:
                chain(i0, r, col, mask, p0, const(size))
            for q in range(r):
                builder.store(builder.fadd(builder.load(sums[q]), builder.load(accs[q])), sums[q])

        def rows(i0, r):
            """Rows i0 .. i0 + r - 1 of out."""
            with cgutils.for_range(builder, n_cols) as jb:
                j0 = builder.mul(jb.index, const(LANES))
                mask = builder.icmp_unsigned("<", lanes, splat(builder.sub(m, j0), i64))
                col = builder.mul(j0, const(4))
                if mode != "chain":   # blocks of 8 terms while 8 are left, then 4, 2 and 1
                    for total in sums[:r]:
                        builder.store(zero, total)
                    n8 = builder.lshr(k, const(3))
                    with cgutils.for_range(builder, n8) as blk:
                        add_block(i0, r, col, mask, builder.mul(blk.index, const(8)), 8)
                    p = builder.mul(n8, const(8))
                    for size in (4, 2, 1):
                        has = builder.icmp_unsigned("!=", builder.and_(k, const(size)), const(0))
                        with builder.if_then(has):
                            add_block(i0, r, col, mask, p, size)
                        p = builder.select(has, builder.add(p, const(size)), p)
                    result = sums
                else:
                    chain(i0, r, col, mask, const(0), k)
                    result = accs
                for q in range(r):
                    op = builder.gep(o_data, [builder.add(builder.mul(builder.add(i0, const(q)),
                                                                      o_strides[0]), col)])
                    builder.call(store_m, [builder.load(result[q]), builder.bitcast(op, vptr),
                                           align, mask])

        n8 = builder.udiv(n, const(8))
        with cgutils.for_range(builder, n8) as ib:
            rows(builder.mul(ib.index, const(8)), 8)
        done = builder.mul(n8, const(8))
        for r in (4, 2, 1):
            left = builder.sub(n, done)
            with builder.if_then(builder.icmp_unsigned(">=", left, const(r))):
                rows(done, r)
            done = builder.select(builder.icmp_unsigned(">=", left, const(r)),
                                  builder.add(done, const(r)), done)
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
    the step before; this kernel keeps 16 columns of up to 8 rows in vector registers for the
    whole chain (llvm.fma.v16f32, the last columns masked). The order of every chain is the
    same, so the bits are those of a scalar loop."""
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
        i64, i32, i1 = ir.IntType(64), ir.IntType(32), ir.IntType(1)
        f32 = ir.FloatType()
        vec = ir.VectorType(f32, LANES)
        vmask = ir.VectorType(i1, LANES)
        vptr = vec.as_pointer()
        i8p = ir.IntType(8).as_pointer()
        mod = builder.module
        fma_v = cgutils.get_or_insert_function(mod, ir.FunctionType(vec, [vec] * 3),
                                               "llvm.fma.v16f32")
        load_m = cgutils.get_or_insert_function(
            mod, ir.FunctionType(vec, [vptr, i32, vmask, vec]), "llvm.masked.load.v16f32.p0v16f32")
        store_m = cgutils.get_or_insert_function(
            mod, ir.FunctionType(ir.VoidType(), [vec, vptr, i32, vmask]),
            "llvm.masked.store.v16f32.p0v16f32")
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
        zero = ir.Constant(vec, [0.0] * LANES)
        lanes = ir.Constant(ir.VectorType(i64, LANES), list(range(LANES)))
        align = ir.Constant(i32, 4)
        accs = [cgutils.alloca_once(builder, vec) for _ in range(8)]
        sums = [cgutils.alloca_once(builder, vec) for _ in range(8)]
        odds = [cgutils.alloca_once(builder, vec) for _ in range(8)]

        def const(v):
            return ir.Constant(i64, v)

        four = const(4)
        n_cols = builder.udiv(builder.add(builder.sub(j1, j0), const(LANES - 1)), const(LANES))

        def splat(x, ty):
            v = builder.insert_element(ir.Constant(ir.VectorType(ty, LANES), ir.Undefined), x,
                                       ir.Constant(i32, 0))
            return builder.shuffle_vector(v, v, ir.Constant(ir.VectorType(i32, LANES), [0] * LANES))

        def rows(i0, r):
            """Rows i0 .. i0 + r - 1 of out, each with the weights of its agent."""
            bases = []   # the agent's W[0, 0]
            for q in range(r):
                a = builder.load(builder.gep(gg.data, [builder.add(i0, const(q))]))
                bases.append(builder.gep(f_data, [builder.add(builder.mul(a, f_row),
                                                              builder.mul(w0, four))]))

            def chain(col, mask, p0, count, into=accs, step=1):
                for acc in into[:r]:
                    builder.store(zero, acc)
                with cgutils.for_range(builder, count) as loop:
                    p = builder.add(p0, builder.mul(loop.index, const(step)))
                    at = builder.add(builder.mul(builder.mul(p, m), four), col)
                    for q in range(r):
                        w = builder.call(load_m, [builder.bitcast(builder.gep(bases[q], [at]), vptr),
                                                  align, mask, zero])
                        xp = builder.gep(x_data, [builder.add(builder.mul(builder.add(i0, const(q)),
                                                                          x_row),
                                                              builder.mul(p, four))])
                        x = builder.load(builder.bitcast(xp, f32.as_pointer()))
                        builder.store(builder.call(fma_v, [splat(x, f32), w,
                                                           builder.load(into[q])]), into[q])

            def add_block(col, mask, p0, size):
                if mode == "parity" and size >= 4:   # even and odd terms summed apart
                    chain(col, mask, p0, const(size // 2), accs, 2)
                    chain(col, mask, builder.add(p0, const(1)), const(size // 2), odds, 2)
                    for q in range(r):
                        builder.store(builder.fadd(builder.load(accs[q]), builder.load(odds[q])),
                                      accs[q])
                else:
                    chain(col, mask, p0, const(size))
                for q in range(r):
                    builder.store(builder.fadd(builder.load(sums[q]), builder.load(accs[q])),
                                  sums[q])

            with cgutils.for_range(builder, n_cols) as jb:
                j = builder.add(j0, builder.mul(jb.index, const(LANES)))
                mask = builder.icmp_unsigned("<", lanes, splat(builder.sub(j1, j), i64))
                col = builder.mul(j, four)
                if mode != "chain":   # blocks of 8 terms while 8 are left, then 4, 2 and 1
                    for total in sums[:r]:
                        builder.store(zero, total)
                    n8 = builder.lshr(k, const(3))
                    with cgutils.for_range(builder, n8) as blk:
                        add_block(col, mask, builder.mul(blk.index, const(8)), 8)
                    p = builder.mul(n8, const(8))
                    for size in (4, 2, 1):
                        has = builder.icmp_unsigned("!=", builder.and_(k, const(size)), const(0))
                        with builder.if_then(has):
                            add_block(col, mask, p, size)
                        p = builder.select(has, builder.add(p, const(size)), p)
                    result = sums
                else:
                    chain(col, mask, const(0), k)
                    result = accs
                for q in range(r):
                    op = builder.gep(o_data, [builder.add(builder.mul(builder.add(i0, const(q)),
                                                                      o_row), col)])
                    builder.call(store_m, [builder.load(result[q]), builder.bitcast(op, vptr),
                                           align, mask])

        n8 = builder.udiv(n, const(8))
        with cgutils.for_range(builder, n8) as ib:
            rows(builder.mul(ib.index, const(8)), 8)
        done = builder.mul(n8, const(8))
        for r in (4, 2, 1):
            left = builder.sub(n, done)
            with builder.if_then(builder.icmp_unsigned(">=", left, const(r))):
                rows(done, r)
            done = builder.select(builder.icmp_unsigned(">=", left, const(r)),
                                  builder.add(done, const(r)), done)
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
    element, W_g the k x m matrix at flat[agents[g], w0:] (k = x.shape[1]). Up to 8 agents at a
    time: their chains are independent and run side by side."""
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
                p = builder.bitcast(builder.gep(dst.data, [builder.add(builder.mul(c, ld_dst), r0)]),
                                    vptr)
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
