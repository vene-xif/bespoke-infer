// GGUF weights in the VENE core (WORKPLAN Phase G): per-type dequantization of 8 consecutive values, GEMVs over 1..8
// rows for dense tensors, routed-expert gate/up + down GEMVs that read each expert from its cache slot or the pinned
// host store, an input-permutation gather (GDN out_proj, V heads tiled by the converter) and a dequantizing embedding
// gather. Semantics of each type follow ggml's dequantize_row_* (CPU reference: sdk/weights/src/gguf_dequant.rs).
// Correctness first: one warp per output row, lanes stride over 8-value chunks; x read from global memory.
#include <cuda_fp16.h>
#include "gguf_tables.cuh"

// ggml type ids
#define GT_Q8_0 8
#define GT_Q4_K 12
#define GT_Q5_K 13
#define GT_Q6_K 14
#define GT_IQ3_XXS 18
#define GT_IQ4_NL 20
#define GT_IQ3_S 21
#define GT_IQ2_S 22
#define GT_IQ4_XS 23
#define GT_BF16 30
#define GT_Q2_0 42

__device__ __forceinline__ float gh(const unsigned char* p) { return __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8)))); }
__device__ __forceinline__ float gsign(unsigned char m, int j) { return (m & G_KMASK_IQ2XS[j]) ? -1.f : 1.f; }

// Values i .. i+7 of a row (i a multiple of 8) into v.
template <int T> __device__ __forceinline__ void deq8(const unsigned char* __restrict__ row, int i, float* v);

template <> __device__ __forceinline__ void deq8<GT_BF16>(const unsigned char* __restrict__ row, int i, float* v)
{
    const unsigned short* p = (const unsigned short*) row + i;
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __uint_as_float((unsigned) p[j] << 16);
}

template <> __device__ __forceinline__ void deq8<GT_Q8_0>(const unsigned char* __restrict__ row, int i, float* v)
{
    const unsigned char* b = row + (i / 32) * 34;
    const float d = gh(b);
    const signed char* q = (const signed char*) b + 2 + (i % 32);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * (float) q[j];
}

template <> __device__ __forceinline__ void deq8<GT_Q2_0>(const unsigned char* __restrict__ row, int i, float* v)
{
    const unsigned char* b = row + (i / 64) * 18;
    const float d = gh(b);
    const int o = i % 64;
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const int q = (b[2 + (o + j) / 4] >> (((o + j) % 4) * 2)) & 3;
        v[j] = (float) (q - 1) * d;
    }
}

template <> __device__ __forceinline__ void deq8<GT_IQ4_NL>(const unsigned char* __restrict__ row, int i, float* v)
{
    const unsigned char* b = row + (i / 32) * 18;
    const float d = gh(b);
    const int o = i % 32;
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const int q = o < 16 ? (b[2 + o + j] & 15) : (b[2 + o - 16 + j] >> 4);
        v[j] = d * (float) G_KVALUES_IQ4NL[q];
    }
}

template <> __device__ __forceinline__ void deq8<GT_IQ4_XS>(const unsigned char* __restrict__ row, int i, float* v)
{
    const unsigned char* b = row + (i / 256) * 136;
    const float d = gh(b);
    const int sh = b[2] | (b[3] << 8);
    const int o = i % 256, ib = o / 32, w = o % 32;
    const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * (float) (ls - 32);
    const unsigned char* qs = b + 8 + 16 * ib;
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const int q = w < 16 ? (qs[w + j] & 15) : (qs[w - 16 + j] >> 4);
        v[j] = dl * (float) G_KVALUES_IQ4NL[q];
    }
}

template <> __device__ __forceinline__ void deq8<GT_Q6_K>(const unsigned char* __restrict__ row, int i, float* v)
{
    const unsigned char* b = row + (i / 256) * 210;
    const float d = gh(b + 208);
    const int o = i % 256, half = o / 128, r = o % 128, quarter = r / 32, l = r % 32, is = l / 16;
    const unsigned char* ql = b + 64 * half;
    const unsigned char* qh = b + 128 + 32 * half;
    const signed char* sc = (const signed char*) b + 192 + 8 * half;
    const float ds = d * (float) sc[is + 2 * quarter];
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const int lj = l + j;
        int q;
        if (quarter == 0) q = (ql[lj] & 15) | (((qh[lj] >> 0) & 3) << 4);
        else if (quarter == 1) q = (ql[lj + 32] & 15) | (((qh[lj] >> 2) & 3) << 4);
        else if (quarter == 2) q = (ql[lj] >> 4) | (((qh[lj] >> 4) & 3) << 4);
        else q = (ql[lj + 32] >> 4) | (((qh[lj] >> 6) & 3) << 4);
        v[j] = ds * (float) (q - 32);
    }
}

__device__ __forceinline__ void kscale(const unsigned char* q, int j, int& s, int& m)
{
    if (j < 4) { s = q[j] & 63; m = q[j + 4] & 63; }
    else { s = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <bool Q5> __device__ __forceinline__ void deq8_k45(const unsigned char* __restrict__ row, int i, float* v)
{
    const unsigned char* b = row + (i / 256) * (Q5 ? 176 : 144);
    const float d = gh(b), dmin = gh(b + 2);
    const int o = i % 256, n = o / 64, sub = (o % 64) / 32, l = o % 32;
    int s, m;
    kscale(b + 4, 2 * n + sub, s, m);
    const float d1 = d * (float) s, m1 = dmin * (float) m;
    const unsigned char* qs = b + (Q5 ? 48 : 16) + 32 * n;
    const unsigned char u = (unsigned char) (1 << (2 * n + sub));
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        int q = sub ? (qs[l + j] >> 4) : (qs[l + j] & 15);
        if (Q5 && (b[16 + l + j] & u)) q += 16;
        v[j] = d1 * (float) q - m1;
    }
}
template <> __device__ __forceinline__ void deq8<GT_Q4_K>(const unsigned char* __restrict__ row, int i, float* v) { deq8_k45<false>(row, i, v); }
template <> __device__ __forceinline__ void deq8<GT_Q5_K>(const unsigned char* __restrict__ row, int i, float* v) { deq8_k45<true>(row, i, v); }

template <> __device__ __forceinline__ void deq8<GT_IQ2_S>(const unsigned char* __restrict__ row, int i, float* v)
{
    const unsigned char* b = row + (i / 256) * 82;
    const float d = gh(b);
    const int o = i % 256, ib32 = o / 32, l = (o % 32) / 8;
    const int sc = b[74 + ib32];
    const float dl = d * (0.5f + (float) (l < 2 ? (sc & 15) : (sc >> 4))) * 0.25f;
    const int idx = b[2 + 4 * ib32 + l] | ((b[66 + ib32] << (8 - 2 * l)) & 0x300);
    const unsigned long long g = G_IQ2S_GRID[idx];
    const unsigned char sg = b[2 + 32 + 4 * ib32 + l];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = dl * (float) ((g >> (8 * j)) & 255) * gsign(sg, j);
}

template <> __device__ __forceinline__ void deq8<GT_IQ3_XXS>(const unsigned char* __restrict__ row, int i, float* v)
{
    const unsigned char* b = row + (i / 256) * 98;
    const float d = gh(b);
    const int o = i % 256, ib32 = o / 32, l = (o % 32) / 8;
    const unsigned char* a = b + 2 + 64 + 4 * ib32;
    const unsigned aux = a[0] | (a[1] << 8) | (a[2] << 16) | ((unsigned) a[3] << 24);
    const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
    const unsigned char sg = G_KSIGNS_IQ2XS[(aux >> (7 * l)) & 127];
    const unsigned g1 = G_IQ3XXS_GRID[b[2 + 8 * ib32 + 2 * l]], g2 = G_IQ3XXS_GRID[b[2 + 8 * ib32 + 2 * l + 1]];
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        v[j] = db * (float) ((g1 >> (8 * j)) & 255) * gsign(sg, j);
        v[j + 4] = db * (float) ((g2 >> (8 * j)) & 255) * gsign(sg, j + 4);
    }
}

template <> __device__ __forceinline__ void deq8<GT_IQ3_S>(const unsigned char* __restrict__ row, int i, float* v)
{
    const unsigned char* b = row + (i / 256) * 110;
    const float d = gh(b);
    const int o = i % 256, ib32 = o / 32, l = (o % 32) / 8;
    const int sc = b[106 + ib32 / 2];
    const float db = d * (float) (1 + 2 * ((ib32 & 1) ? (sc >> 4) : (sc & 15)));
    const int qh = b[66 + ib32];
    const int q1 = b[2 + 8 * ib32 + 2 * l] | ((qh << (8 - 2 * l)) & 256);
    const int q2 = b[2 + 8 * ib32 + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256);
    const unsigned g1 = G_IQ3S_GRID[q1], g2 = G_IQ3S_GRID[q2];
    const unsigned char sg = b[74 + 4 * ib32 + l];
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        v[j] = db * (float) ((g1 >> (8 * j)) & 255) * gsign(sg, j);
        v[j + 4] = db * (float) ((g2 >> (8 * j)) & 255) * gsign(sg, j + 4);
    }
}

__device__ __forceinline__ float warp_sum(float s)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    return s;
}

// acc[r] += row · x_r over the row's K values (lanes stride over 8-value chunks), r < t <= 8.
template <int T> __device__ __forceinline__ void row_dot(const unsigned char* __restrict__ row, int K, const float* __restrict__ x,
                                                         long xs, int t, float* acc)
{
    const int lane = threadIdx.x & 31;
    for (int c = lane; c < K / 8; c += 32)
    {
        float v[8];
        deq8<T>(row, 8 * c, v);
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            if (r >= t) break;
            const float4* xp = (const float4*) (x + r * xs + 8 * c);
            const float4 a = xp[0], bq = xp[1];
            acc[r] += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * bq.x + v[5] * bq.y + v[6] * bq.z + v[7] * bq.w;
        }
    }
}

// y[r * ys + n] = W[n] · x[r * xs ..] for t <= 8 rows; one warp per output row n, 8 warps a block.
template <int T> __device__ void gemv_t(const unsigned char* __restrict__ W, long row_bytes, int K, int N, const float* __restrict__ x,
                                        long xs, float* __restrict__ y, long ys, int t)
{
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (n >= N) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    row_dot<T>(W + (size_t) n * row_bytes, K, x, xs, t, acc);
#pragma unroll
    for (int r = 0; r < 8; ++r)
    {
        if (r >= t) break;
        const float s = warp_sum(acc[r]);
        if ((threadIdx.x & 31) == 0) y[r * ys + n] = s;
    }
}

// Routed experts. The expert's bytes: [gate rows][up rows][down rows] from its VRAM cache slot (resid >= 0) or the
// pinned, device-mapped host store (zero-copy). q = blockIdx.y indexes (row r, rank k) as r * nr + k.
__device__ __forceinline__ const unsigned char* expert_base(const int* __restrict__ idx, const int* __restrict__ resid,
                                                            const unsigned long long* __restrict__ slot_tab, unsigned long long store,
                                                            const unsigned long long* __restrict__ range_off, int l, int n_exp, int q)
{
    const int key = l * n_exp + idx[q];
    const int slot = resid[key];
    return (const unsigned char*) (slot >= 0 ? slot_tab[slot] : store + range_off[key]);
}

// hbuf[q][n] = silu(gate_n · x_r) * (up_n · x_r).
template <int T> __device__ void moe_gu(const float* __restrict__ x, long xs, const int* __restrict__ idx, const int* __restrict__ resid,
                                        const unsigned long long* __restrict__ slot_tab, unsigned long long store,
                                        const unsigned long long* __restrict__ range_off, int l, int n_exp, int nr, long gate_bytes,
                                        long row_bytes, int K, int N, float* __restrict__ hbuf)
{
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), q = blockIdx.y;
    if (n >= N) return;
    const unsigned char* base = expert_base(idx, resid, slot_tab, store, range_off, l, n_exp, q);
    const float* xr = x + (q / nr) * xs;
    float g[8] = {0.f}, u[8] = {0.f};
    row_dot<T>(base + (size_t) n * row_bytes, K, xr, 0, 1, g);
    row_dot<T>(base + gate_bytes + (size_t) n * row_bytes, K, xr, 0, 1, u);
    const float gs = warp_sum(g[0]), us = warp_sum(u[0]);
    if ((threadIdx.x & 31) == 0) hbuf[(size_t) q * N + n] = gs / (1.f + __expf(-gs)) * us;
}

// yd[q][n] = down_n · hbuf[q].
template <int T> __device__ void moe_dn(const float* __restrict__ hbuf, const int* __restrict__ idx, const int* __restrict__ resid,
                                        const unsigned long long* __restrict__ slot_tab, unsigned long long store,
                                        const unsigned long long* __restrict__ range_off, int l, int n_exp, long down_off,
                                        long row_bytes, int K, int N, float* __restrict__ yd)
{
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), q = blockIdx.y;
    if (n >= N) return;
    const unsigned char* base = expert_base(idx, resid, slot_tab, store, range_off, l, n_exp, q);
    float a[8] = {0.f};
    row_dot<T>(base + down_off + (size_t) n * row_bytes, K, hbuf + (size_t) q * K, 0, 1, a);
    const float s = warp_sum(a[0]);
    if ((threadIdx.x & 31) == 0) yd[(size_t) q * N + n] = s;
}

#define GG_KERNELS(NAME, T)                                                                                                       \
    extern "C" __global__ void gg_gemv_##NAME(const unsigned char* W, long row_bytes, int K, int N, const float* x, long xs,     \
                                              float* y, long ys, int t)                                                           \
    { gemv_t<T>(W, row_bytes, K, N, x, xs, y, ys, t); }                                                                           \
    extern "C" __global__ void gg_moe_gu_##NAME(const float* x, long xs, const int* idx, const int* resid,                       \
                                                const unsigned long long* slot_tab, unsigned long long store,                   \
                                                const unsigned long long* range_off, int l, int n_exp, int nr, long gate_bytes, \
                                                long row_bytes, int K, int N, float* hbuf)                                        \
    { moe_gu<T>(x, xs, idx, resid, slot_tab, store, range_off, l, n_exp, nr, gate_bytes, row_bytes, K, N, hbuf); }              \
    extern "C" __global__ void gg_moe_dn_##NAME(const float* hbuf, const int* idx, const int* resid,                             \
                                                const unsigned long long* slot_tab, unsigned long long store,                   \
                                                const unsigned long long* range_off, int l, int n_exp, long down_off,           \
                                                long row_bytes, int K, int N, float* yd)                                          \
    { moe_dn<T>(hbuf, idx, resid, slot_tab, store, range_off, l, n_exp, down_off, row_bytes, K, N, yd); }                       \
    extern "C" __global__ void gg_deq_rows_##NAME(const unsigned char* W, long row_bytes, int K, float* out)                     \
    {                                                                                                                             \
        const unsigned char* row = W + (size_t) blockIdx.x * row_bytes;                                                         \
        for (int c = threadIdx.x; c < K / 8; c += blockDim.x)                                                                    \
        {                                                                                                                         \
            float v[8];                                                                                                           \
            deq8<T>(row, 8 * c, v);                                                                                               \
            for (int j = 0; j < 8; ++j) out[(size_t) blockIdx.x * K + 8 * c + j] = v[j];                                         \
        }                                                                                                                         \
    }                                                                                                                             \
    extern "C" __global__ void gg_deq_f16_##NAME(const unsigned char* W, long row_bytes, int K, unsigned short* out)              \
    {                                                                                                                             \
        const unsigned char* row = W + (size_t) blockIdx.x * row_bytes;                                                         \
        for (int c = threadIdx.x; c < K / 8; c += blockDim.x)                                                                    \
        {                                                                                                                         \
            float v[8];                                                                                                           \
            deq8<T>(row, 8 * c, v);                                                                                               \
            for (int j = 0; j < 8; ++j) out[(size_t) blockIdx.x * K + 8 * c + j] = __half_as_ushort(__float2half_rn(v[j]));     \
        }                                                                                                                         \
    }                                                                                                                             \
    extern "C" __global__ void gg_emb_##NAME(const unsigned char* table, long row_bytes, const int* prm, int h, int hc,          \
                                             float* out)                                                                          \
    {                                                                                                                             \
        const int r = blockIdx.x;                                                                                                 \
        const unsigned char* row = table + (size_t) prm[8 * r + 7] * row_bytes;                                                  \
        for (int c = threadIdx.x; c < h / 8; c += blockDim.x)                                                                    \
        {                                                                                                                         \
            float v[8];                                                                                                           \
            deq8<T>(row, 8 * c, v);                                                                                               \
            for (int st = 0; st < hc; ++st)                                                                                       \
                for (int j = 0; j < 8; ++j) out[((size_t) r * hc + st) * h + 8 * c + j] = v[j];                                  \
        }                                                                                                                         \
    }

GG_KERNELS(bf16, GT_BF16)
GG_KERNELS(q8_0, GT_Q8_0)
GG_KERNELS(q2_0, GT_Q2_0)
GG_KERNELS(q4_k, GT_Q4_K)
GG_KERNELS(q5_k, GT_Q5_K)
GG_KERNELS(q6_k, GT_Q6_K)
GG_KERNELS(iq2_s, GT_IQ2_S)
GG_KERNELS(iq3_xxs, GT_IQ3_XXS)
GG_KERNELS(iq3_s, GT_IQ3_S)
GG_KERNELS(iq4_nl, GT_IQ4_NL)
GG_KERNELS(iq4_xs, GT_IQ4_XS)

// y[r][i] = x[r][perm[i]] (n values per row, t rows): GDN out_proj's input in the converter's tiled V-head order.
extern "C" __global__ void gg_perm(const float* __restrict__ x, const int* __restrict__ perm, int n, int t, float* __restrict__ y)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * t) return;
    const int r = i / n, c = i % n;
    y[i] = x[r * n + perm[c]];
}

// out[i] = silu(g[i]) * u[i] (shared expert).
extern "C" __global__ void gg_swiglu(const float* __restrict__ g, const float* __restrict__ u, int n, float* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = g[i] / (1.f + __expf(-g[i])) * u[i];
}

// Multi-row MoE combine: out[r][i] = Σ_k w[r nr + k] · yd[r nr + k][i] + σ(sg[r]) · sh[r][i].
extern "C" __global__ void gg_combine_rows(const float* __restrict__ yd, const float* __restrict__ w, const float* __restrict__ sg,
                                           const float* __restrict__ sh, int nr, int n, int t, float* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * t) return;
    const int r = i / n, c = i % n;
    float acc = 0.f;
    for (int k = 0; k < nr; ++k) acc += w[r * nr + k] * yd[(size_t) (r * nr + k) * n + c];
    out[i] = acc + 1.f / (1.f + __expf(-sg[r])) * sh[i];
}

// Prefill MoE (moe_rows_gg): rows of x gathered per expert, swiglu over [gate | up] rows, weighted scatter-add.
extern "C" __global__ void gg_gather_rows(const float* __restrict__ x, const int* __restrict__ rows, int n, int h, float* __restrict__ out)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) n * h) return;
    out[i] = x[(long) rows[i / h] * h + i % h];
}
extern "C" __global__ void gg_swiglu_gu(const float* __restrict__ gu, int n, int inter, float* __restrict__ out)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) n * inter) return;
    const long r = i / inter, c = i % inter;
    const float g = gu[r * 2 * inter + c], u = gu[r * 2 * inter + inter + c];
    out[i] = g / (1.f + __expf(-g)) * u;
}
// out[rows[i]][j] += w[widx[i]] · y[i][j]; a token appears at most once per launch (one expert), launches in order.
extern "C" __global__ void gg_scatter_add(const float* __restrict__ y, const int* __restrict__ rows, const int* __restrict__ widx,
                                          const float* __restrict__ w, int n, int h, float* __restrict__ out)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) n * h) return;
    const long r = i / h;
    out[(long) rows[r] * h + i % h] += w[widx[r]] * y[i];
}

// dst[r][n0 + c] = src[r][c] (t rows, nc columns of a row stride-n destination): a column slab's GEMM result.
extern "C" __global__ void gg_copy_cols(const float* __restrict__ src, int t, int nc, float* __restrict__ dst, int n, int n0)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) t * nc) return;
    dst[(i / nc) * n + n0 + i % nc] = src[i];
}
