// The PPO update of ditrl.training.kernels.fused.update on an OpenCL device, with the same bits.
//
// One work group of 256 work items per agent runs the minibatches of a range of epochs one after
// another. Every floating-point operation is the CPU's: matrix products are one fused
// multiply-add chain from zero per element (sgemm's order), the products of a layer with a single
// output use the orders of OpenBLAS's sgemv kernels as ditrl.training.kernels.blas reproduces them, sums over
// samples run in sample order, float64 appears where numba computes in float64, and tanh, exp and
// log are the C library's (fastmath.cl, prepended by ditrl.training.kernels.gpu). Contraction of a * b + c
// into one fused operation is off, so only the explicit fma() calls are fused.
//
// The operands of each layer are staged in local memory, and every work item computes a 4 x 4
// block of a 64 x 64 result, each element still one chain in the CPU's order. Bias and tanh are
// applied by the work item that computes the element, and the output gradient of a layer stays in
// local memory for the next one.
//
// Hidden layers have HIDDEN = 64 units; the minibatch has BS = 64 samples.

#define HIDDEN 64
#define BS 64
#define WG 256
#define TILE (BS * HIDDEN)

// y = h[0:64] . w[0:64] as sgemv "t" (_lane_dots): 8 lanes, lane l a chain over the terms
// p = l (mod 8), reduced ((c0+c4)+(c1+c5))+((c2+c6)+(c3+c7)).
static float lane_dot(__local const float *h, __local const float *w) {
    float c[8];
    for (int l = 0; l < 8; l++) c[l] = 0.0f;
    for (int q = 0; q < HIDDEN / 8; q++)
        for (int l = 0; l < 8; l++)
            c[l] = fma(h[8 * q + l], w[8 * q + l], c[l]);
    return ((c[0] + c[4]) + (c[1] + c[5])) + ((c[2] + c[6]) + (c[3] + c[7]));
}

// sum over the BS samples of d[i] * a[i * width + p] as sgemv "n" with 64 terms
// (_block_chains): blocks of 8 samples, each a chain from zero, added in order to a total.
static float block_dot(__local const float *d, __local const float *a, int p, int width) {
    float total = 0.0f;
    for (int blk = 0; blk < BS / 8; blk++) {
        float acc = 0.0f;
        for (int i = 8 * blk; i < 8 * blk + 8; i++) acc = fma(d[i], a[i * width + p], acc);
        total = total + acc;
    }
    return total;
}

// s + v[0] + v[1] + ... + v[n-1], added one after the other. The values are read 16 at a time
// before they are added, so that the reads do not wait for the additions.
static float sum_in_order(float s, __local const float *v, int n) {
    __local const float4 *v4 = (__local const float4 *)v;
    int e = 0;
    for (; e + 16 <= n; e += 16) {
        float4 a = v4[e / 4], b = v4[e / 4 + 1], c = v4[e / 4 + 2], d = v4[e / 4 + 3];
        s = s + a.x; s = s + a.y; s = s + a.z; s = s + a.w;
        s = s + b.x; s = s + b.y; s = s + b.z; s = s + b.w;
        s = s + c.x; s = s + c.y; s = s + c.z; s = s + c.w;
        s = s + d.x; s = s + d.y; s = s + d.z; s = s + d.w;
    }
    for (; e < n; e++) s = s + v[e];
    return s;
}

static void load(__local float *dst, __global const float *src, int n, int tid) {
    for (int e = tid; e < n; e += WG) dst[e] = src[e];
}

// A hidden layer: out = tanh(A @ W + b) for A[BS, n_in] and W[n_in, HIDDEN] in local memory;
// written over A (as a [BS, HIDDEN] tile, once every work item has read A) and to global `keep`.
static void hidden(__local float *A, int n_in, __local const float *Wl,
                   __global const float *b, __global float *keep, int tid) {
    int i0 = (tid / 16) * 4, j0 = (tid % 16) * 4;
    float acc[4][4];
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = 0.0f;
    for (int p = 0; p < n_in; p++) {
        float av[4], wv[4];
        for (int r = 0; r < 4; r++) av[r] = A[(i0 + r) * n_in + p];
        for (int c = 0; c < 4; c++) wv[c] = Wl[p * HIDDEN + j0 + c];
        for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = fma(av[r], wv[c], acc[r][c]);
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) acc[r][c] = tanh32(acc[r][c] + b[j0 + c]);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) {
            int e = (i0 + r) * HIDDEN + j0 + c;
            A[e] = acc[r][c];
            keep[e] = acc[r][c];
        }
}

// Forward pass of a 3-layer net for the BS rows of x (global): hidden outputs into h1, h2
// (global), the last layer's output into out (global). L0, L1 are local tiles.
static void forward(__global const float *params, int n_in, int n_out, __global const float *x,
                    __global float *h1, __global float *h2, __global float *out,
                    __local float *L0, __local float *L1, int tid) {
    int w0 = 0, b0 = n_in * HIDDEN;
    int w1 = b0 + HIDDEN, b1 = w1 + HIDDEN * HIDDEN;
    int w2 = b1 + HIDDEN, b2 = w2 + HIDDEN * n_out;
    load(L0, x, BS * n_in, tid);
    load(L1, params + w0, n_in * HIDDEN, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    hidden(L0, n_in, L1, params + b0, h1, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    load(L1, params + w1, HIDDEN * HIDDEN, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    hidden(L0, HIDDEN, L1, params + b1, h2, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    load(L1, params + w2, HIDDEN * n_out, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n_out == 1) {
        for (int i = tid; i < BS; i += WG) out[i] = lane_dot(L0 + i * HIDDEN, L1) + params[b2];
    } else {
        for (int e = tid; e < BS * n_out; e += WG) {
            int i = e / n_out, j = e % n_out;
            float acc = 0.0f;
            for (int p = 0; p < HIDDEN; p++) acc = fma(L0[i * HIDDEN + p], L1[p * n_out + j], acc);
            out[e] = acc + params[b2 + j];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}

// Weight gradient a.T @ dl (a[BS, ni] in A, dl[BS, no] in D, both local) added to grad[w0:],
// and the bias gradient added to grad[b0:].
static void weight_grads(__local const float *A, int ni, __local const float *D, int no,
                         __global float *grad, int w0, int b0, int tid) {
    if (no == 1) {
        for (int p = tid; p < ni; p += WG) grad[w0 + p] = grad[w0 + p] + block_dot(D, A, p, ni);
    } else if (ni == HIDDEN && no == HIDDEN) {
        int p0 = (tid / 16) * 4, j0 = (tid % 16) * 4;
        float acc[4][4];
        for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = 0.0f;
        for (int i = 0; i < BS; i++) {
            float av[4], dv[4];
            for (int r = 0; r < 4; r++) av[r] = A[i * HIDDEN + p0 + r];
            for (int c = 0; c < 4; c++) dv[c] = D[i * HIDDEN + j0 + c];
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = fma(av[r], dv[c], acc[r][c]);
        }
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) {
                int e = w0 + (p0 + r) * HIDDEN + j0 + c;
                grad[e] = grad[e] + acc[r][c];
            }
    } else {
        for (int e = tid; e < ni * no; e += WG) {
            int p = e / no, j = e % no;
            float acc = 0.0f;
            for (int i = 0; i < BS; i++) acc = fma(A[i * ni + p], D[i * no + j], acc);
            grad[w0 + e] = grad[w0 + e] + acc;
        }
    }
    for (int j = tid; j < no; j += WG) {   // bias: one sum over the samples per output
        float s = 0.0f;
        for (int i = 0; i < BS; i++) s = s + D[i * no + j];
        grad[b0 + j] = grad[b0 + j] + s;
    }
}

// The gradient for the layer's input, dl @ W.T times tanh's derivative 1 - a^2, written over D
// as a [BS, HIDDEN] tile (a in A and dl in D local, W[HIDDEN, no] global; staging W in local
// memory over A was slower, because of the extra barriers).
static void back(__local const float *A, __local float *D, int no, __global const float *Wl, int tid) {
    int i0 = (tid / 16) * 4, p0 = (tid % 16) * 4;
    float acc[4][4];
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = 0.0f;
    for (int j = 0; j < no; j++) {
        float dv[4], wv[4];
        for (int r = 0; r < 4; r++) dv[r] = D[(i0 + r) * no + j];
        for (int c = 0; c < 4; c++) wv[c] = Wl[(p0 + c) * no + j];
        for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = fma(dv[r], wv[c], acc[r][c]);
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) {
            float av = A[(i0 + r) * HIDDEN + p0 + c];
            acc[r][c] = acc[r][c] * (1.0f - av * av);
        }
    barrier(CLK_LOCAL_MEM_FENCE);   // every work item has read D
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) D[(i0 + r) * HIDDEN + p0 + c] = acc[r][c];
}

// Gradients of the net's parameters for the output gradient delta[BS, n_out] (global), added to
// grad. x, h1, h2 are the layer inputs (global).
static void backward(__global const float *params, __global float *grad, int n_in, int n_out,
                     __global const float *x, __global const float *h1, __global const float *h2,
                     __global const float *delta, __local float *L0, __local float *L1,
                     int tid) {
    int w0 = 0, b0 = n_in * HIDDEN;
    int w1 = b0 + HIDDEN, b1 = w1 + HIDDEN * HIDDEN;
    int w2 = b1 + HIDDEN, b2 = w2 + HIDDEN * n_out;
    load(L0, h2, BS * HIDDEN, tid);
    load(L1, delta, BS * n_out, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    weight_grads(L0, HIDDEN, L1, n_out, grad, w2, b2, tid);
    back(L0, L1, n_out, params + w2, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    load(L0, h1, BS * HIDDEN, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    weight_grads(L0, HIDDEN, L1, HIDDEN, grad, w1, b1, tid);
    back(L0, L1, HIDDEN, params + w1, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    load(L0, x, BS * n_in, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    weight_grads(L0, n_in, L1, HIDDEN, grad, w0, b0, tid);
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}

static void adam(__global float *p, __global const float *g, __global float *m, __global float *v,
                 int n, float coef, float b1, float c1, float b2, float c2, float step,
                 float root2, float eps, int tid) {
    for (int j = tid; j < n; j += WG) {
        float gj = g[j] * coef;
        m[j] = b1 * m[j] + c1 * gj;
        v[j] = b2 * v[j] + c2 * gj * gj;
        p[j] = p[j] - step * m[j] / (sqrt(v[j]) / root2 + eps);
    }
}

#define WORK (12 * TILE)

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void ppo_update(__global float *pi, __global float *vf, __global float *log_std,
                __global float *m_pi, __global float *v_pi, __global float *m_vf,
                __global float *v_vf, __global float *m_ls, __global float *v_ls,
                __global const float *obs, __global const int *act_d, __global const float *act_c,
                __global const float *old_logp, __global const float *adv_all,
                __global const float *ret_all, __global const uchar *masks,
                __global const int *orders, __global const float *steps,
                __global const float *roots, __global const uchar *active,
                __global float *work, __global float *grads,
                const int N, const int n_obs, const int n_act, const int P_pi, const int P_vf,
                const int continuous, const int has_masks, const int epoch0, const int epoch1,
                const int n_epochs, const int mb0, const int n_mb,
                const float clip_lo, const float clip_hi, const float vf_scale,
                const float max_grad_norm, const float eps, const float b1, const float c1,
                const float b2, const float c2) {
    int a = get_group_id(0), tid = get_local_id(0);
    if (!active[a]) return;
    __local float L0[TILE], L1[TILE];
    __global float *W = work + (long)a * WORK;
    __global float *advs = W + 9 * TILE, *stdv = W + 9 * TILE + BS, *coef_l = W + 9 * TILE + 2 * BS;
    __global float *x = W, *h1p = W + TILE, *h2p = W + 2 * TILE, *outp = W + 3 * TILE;
    __global float *h1v = W + 4 * TILE, *h2v = W + 5 * TILE, *outv = W + 6 * TILE;
    __global float *delta = W + 7 * TILE;
    __global double *gls_parts = (__global double *)(W + 8 * TILE);
    __global float *g_pi = grads + (long)a * (P_pi + P_vf + n_act);
    __global float *g_vf = g_pi + P_pi, *g_ls = g_vf + P_vf;
    __global float *pa = pi + (long)a * P_pi, *va = vf + (long)a * P_vf;
    __global float *ls = log_std + (long)a * n_act;
    int n_grad = P_pi + P_vf + (continuous ? n_act : 0);
    int mb = mb0;
    for (int epoch = epoch0; epoch < epoch1; epoch++) {
        for (int start = 0; start < N; start += BS, mb++) {
            __global const int *idx = orders + ((long)a * n_epochs + epoch) * N + start;
            for (int e = tid; e < BS * n_obs; e += WG)
                x[e] = obs[((long)a * N + idx[e / n_obs]) * n_obs + e % n_obs];
            for (int j = tid; j < P_pi + P_vf + n_act; j += WG) g_pi[j] = 0.0f;
            if (tid == 0) {   // advantages normalized over the minibatch, as numba computes it
                // inside a parallel function numba turns advs.mean() into a reduction with a
                // float64 sum (in sample order with one thread)
                double c = 0.0;
                for (int i = 0; i < BS; i++) { advs[i] = adv_all[(long)a * N + idx[i]]; c = c + (double)advs[i]; }
                double mean = c / (double)BS;
                double var = 0.0;
                for (int i = 0; i < BS; i++) { double d = (double)advs[i] - mean; var = var + d * d; }
                double sd = sqrt(var / (double)(BS - 1));
                for (int i = 0; i < BS; i++)
                    advs[i] = (float)(((double)advs[i] - mean) / (sd + (double)1e-8f));
            }
            if (tid < n_act) stdv[tid] = exp32(ls[tid]);
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            forward(pa, n_obs, n_act, x, h1p, h2p, outp, L0, L1, tid);
            for (int i = tid; i < BS; i += WG) {   // policy head: delta of the output row i
                int k = idx[i];
                __global float *o = outp + i * n_act;
                __global float *dr = delta + i * n_act;
                float lp;
                float lse = 0.0f;
                if (continuous) {
                    lp = 0.0f;
                    for (int j = 0; j < n_act; j++) {
                        float z = (act_c[((long)a * N + k) * n_act + j] - o[j]) / stdv[j];
                        lp = lp + (((-0.5f * z) * z - ls[j]) - (float)(0.5 * 1.8378770664093453));
                    }
                } else {
                    float mx = -3.0e38f;
                    for (int j = 0; j < n_act; j++) {
                        if (has_masks && !masks[((long)a * N + k) * n_act + j]) o[j] = -1e8f;
                        mx = o[j] > mx ? o[j] : mx;   // numba's max(mx, o): select(o > mx, o, mx)
                    }
                    float s = 0.0f;
                    for (int j = 0; j < n_act; j++) s = s + exp32(o[j] - mx);
                    lse = mx + log32(s);
                    lp = o[act_d[(long)a * N + k]] - lse;
                }
                float ratio = exp32(lp - old_logp[(long)a * N + k]);
                float s1 = advs[i] * ratio;
                // numba's max(a, b) and min(a, b) are select(b > a, b, a) and select(b < a, b, a)
                float clipped = clip_lo > ratio ? clip_lo : ratio;
                clipped = clip_hi < clipped ? clip_hi : clipped;
                float s2 = advs[i] * clipped;
                double g = s1 <= s2 ? (double)(-advs[i] * ratio) / (double)BS : 0.0;
                if (continuous) {
                    for (int j = 0; j < n_act; j++) {
                        float diff = act_c[((long)a * N + k) * n_act + j] - o[j];
                        float sd2 = stdv[j] * stdv[j];
                        dr[j] = (float)(g * (double)diff / (double)sd2);
                        gls_parts[i * n_act + j] = g * (double)(diff * diff / sd2 - 1.0f);
                    }
                } else {
                    int ak = act_d[(long)a * N + k];
                    for (int j = 0; j < n_act; j++) {
                        float p = exp32(o[j] - lse);
                        float onehot = j == ak ? 1.0f : 0.0f;
                        dr[j] = (float)(g * (double)(onehot - p));
                    }
                }
            }
            barrier(CLK_GLOBAL_MEM_FENCE);
            if (continuous && tid == 0)   // g_ls summed in sample order, as the CPU's loop does
                for (int i = 0; i < BS; i++)
                    for (int j = 0; j < n_act; j++)
                        g_ls[j] = (float)((double)g_ls[j] + gls_parts[i * n_act + j]);
            backward(pa, g_pi, n_obs, n_act, x, h1p, h2p, delta, L0, L1, tid);
            forward(va, n_obs, 1, x, h1v, h2v, outv, L0, L1, tid);
            for (int i = tid; i < BS; i += WG)
                delta[i] = vf_scale * (outv[i] - ret_all[(long)a * N + idx[i]]);
            barrier(CLK_GLOBAL_MEM_FENCE);
            backward(va, g_vf, n_obs, 1, x, h1v, h2v, delta, L0, L1, tid);
            // one gradient norm over all parameters, in their order: the squares in parallel,
            // then one work item adds them up, a local tile at a time
            float sq = 0.0f;
            for (int c0 = 0; c0 < n_grad; c0 += 2 * TILE) {
                int len = min(2 * TILE, n_grad - c0);
                for (int e = tid; e < len; e += WG) {
                    float gv = g_pi[c0 + e];
                    float s2 = gv * gv;
                    if (e < TILE) L0[e] = s2; else L1[e - TILE] = s2;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (tid == 0) {   // in order; 16 values are loaded ahead of their additions
                    sq = sum_in_order(sq, L0, min(len, TILE));
                    if (len > TILE) sq = sum_in_order(sq, L1, len - TILE);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (tid == 0) {
                float r = max_grad_norm / (sqrt(sq) + 1e-6f);
                coef_l[0] = 1.0f < r ? 1.0f : r;   // numba's min(r, 1): select(1 < r, 1, r)
            }
            barrier(CLK_GLOBAL_MEM_FENCE);
            float coef = coef_l[0];
            float step = steps[(long)a * n_mb + mb], root2 = roots[(long)a * n_mb + mb];
            adam(pa, g_pi, m_pi + (long)a * P_pi, v_pi + (long)a * P_pi, P_pi, coef, b1, c1, b2,
                 c2, step, root2, eps, tid);
            adam(va, g_vf, m_vf + (long)a * P_vf, v_vf + (long)a * P_vf, P_vf, coef, b1, c1, b2,
                 c2, step, root2, eps, tid);
            if (continuous)
                adam(ls, g_ls, m_ls + (long)a * n_act, v_ls + (long)a * n_act, n_act, coef, b1,
                     c1, b2, c2, step, root2, eps, tid);
            barrier(CLK_GLOBAL_MEM_FENCE);
        }
    }
}
