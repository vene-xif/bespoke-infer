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

// ------------------------------------------------------------------------------------------------ gq: int8 activations
// G.S (Strata's design, llama.cpp MMVQ method, our code): activations quantized once per call to int8 with one f32
// scale per 32 values (xq [t][K] int8 as ints, xd [t][K/32]); weights unpacked 16 values at a time into 4 packed int8
// words + a weight scale; dot by dp4a, applied to every row of the call (weights read once per call).

// x [t][K] f32 → xq [t][K/4] (int8 x4) + xd [t][K/32]. One warp per 32-value block.
extern "C" __global__ void gq_quant(const float* __restrict__ x, int K, int t, int* __restrict__ xq, float* __restrict__ xd)
{
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int nb = K / 32;
    if (blk >= nb * t) return;
    const float v = x[(size_t) blk * 32 + lane];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float d = a / 127.f;
    const int q = d > 0.f ? __float2int_rn(v / d) : 0;
    // pack 4 lanes' bytes into one int (lanes 4i .. 4i+3 → int i of the block)
    const unsigned b = (unsigned) (q & 0xff);
    unsigned w = b << (8 * (lane & 3));
    w |= __shfl_xor_sync(0xffffffff, w, 1);
    w |= __shfl_xor_sync(0xffffffff, w, 2);
    if ((lane & 3) == 0) xq[(size_t) blk * 8 + lane / 4] = (int) w;
    if (lane == 0) xd[blk] = d;
}

__device__ __forceinline__ int pack4(int a, int b, int c, int d) { return (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | ((unsigned) (d & 0xff) << 24); }

// Values 16u .. 16u+15 of a row as 4 packed int8 words + their scale.
template <int T> __device__ __forceinline__ float wunit(const unsigned char* __restrict__ row, int u, int* w);

// SIMD-within-a-register helpers (the MMVQ method): 32-bit loads from 2-byte aligned blocks, sign bits spread into
// byte masks and applied as (g ^ m) - m per byte, 16-entry codebooks mapped by __byte_perm.
__device__ __forceinline__ unsigned ld32(const unsigned char* p)
{
    const unsigned short* q = (const unsigned short*) p;
    return q[0] | ((unsigned) q[1] << 16);
}
// 4 sign bits → byte masks 0x00 / 0xFF.
__device__ __forceinline__ unsigned smask4(unsigned b) { return (((b & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu; }
__device__ __forceinline__ int sapply(unsigned g, unsigned m) { return (int) __vsub4(g ^ m, m); }
// Bytes of q each hold a nibble n (0..15): the four codebook bytes table[n] (t0..t3 = table bytes 0-3 … 12-15).
__device__ __forceinline__ int nib_table(unsigned q, unsigned t0, unsigned t1, unsigned t2, unsigned t3)
{
    const unsigned x = q & 0x07070707u;
    const unsigned sel = (x & 7u) | ((x >> 4) & 0x70u) | ((x >> 8) & 0x700u) | ((x >> 12) & 0x7000u);
    const unsigned lo = __byte_perm(t0, t1, sel), hi = __byte_perm(t2, t3, sel);
    const unsigned m = (q >> 3) & 0x01010101u;
    const unsigned k = (m & 1u) | ((m >> 4) & 0x10u) | ((m >> 8) & 0x100u) | ((m >> 12) & 0x1000u);
    return (int) __byte_perm(lo, hi, 0x3210u + 4u * k);
}
__device__ __forceinline__ void iq4_tab(unsigned& t0, unsigned& t1, unsigned& t2, unsigned& t3)
{
    const unsigned* t = (const unsigned*) G_KVALUES_IQ4NL;
    t0 = t[0]; t1 = t[1]; t2 = t[2]; t3 = t[3];
}

template <> __device__ __forceinline__ float wunit<GT_Q8_0>(const unsigned char* __restrict__ row, int u, int* w)
{
    const unsigned char* b = row + (u >> 1) * 34;
    const unsigned char* q = b + 2 + (u & 1) * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = (int) ld32(q + 4 * i);
    return gh(b);
}

template <> __device__ __forceinline__ float wunit<GT_IQ4_NL>(const unsigned char* __restrict__ row, int u, int* w)
{
    const unsigned char* b = row + (u >> 1) * 18;
    const int sh = (u & 1) * 4;
    unsigned t0, t1, t2, t3;
    iq4_tab(t0, t1, t2, t3);
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = nib_table((ld32(b + 2 + 4 * i) >> sh) & 0x0F0F0F0Fu, t0, t1, t2, t3);
    return gh(b);
}

template <> __device__ __forceinline__ float wunit<GT_IQ4_XS>(const unsigned char* __restrict__ row, int u, int* w)
{
    const unsigned char* b = row + (u >> 4) * 136;
    const int ib = (u & 15) >> 1, sh = (u & 1) * 4;
    const int shv = b[2] | (b[3] << 8);
    const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((shv >> (2 * ib)) & 3) << 4);
    const uint2 q0 = *(const uint2*) (b + 8 + 16 * ib), q1 = *(const uint2*) (b + 16 + 16 * ib);   // 8-aligned (136-byte blocks)
    const unsigned qv[4] = {q0.x, q0.y, q1.x, q1.y};
    unsigned t0, t1, t2, t3;
    iq4_tab(t0, t1, t2, t3);
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = nib_table((qv[i] >> sh) & 0x0F0F0F0Fu, t0, t1, t2, t3);
    return gh(b) * (float) (ls - 32);
}

template <> __device__ __forceinline__ float wunit<GT_Q6_K>(const unsigned char* __restrict__ row, int u, int* w)
{
    const unsigned char* b = row + (u >> 4) * 210;
    const int sb = (u & 15) >> 1, h = u & 1, half = sb >> 2, quarter = sb & 3;
    const unsigned char* ql = b + 64 * half + ((quarter & 1) ? 32 : 0) + 16 * h;
    const unsigned char* qh = b + 128 + 32 * half + 16 * h;
    const int qs = (quarter >> 1) * 4, hs = 2 * quarter;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const unsigned v = ((ld32(ql + 4 * i) >> qs) & 0x0F0F0F0Fu) | (((ld32(qh + 4 * i) >> hs) & 0x03030303u) << 4);
        w[i] = (int) __vsub4(v, 0x20202020u);
    }
    return gh(b + 208) * (float) ((const signed char*) b)[192 + 8 * half + h + 2 * quarter];
}

template <> __device__ __forceinline__ float wunit<GT_IQ2_S>(const unsigned char* __restrict__ row, int u, int* w)
{
    const unsigned char* b = row + (u >> 4) * 82;
    const int ib32 = (u & 15) >> 1, h = u & 1;
    const int sc = b[74 + ib32];
    const int qh = b[66 + ib32];
#pragma unroll
    for (int gi = 0; gi < 2; ++gi)
    {
        const int l = 2 * h + gi;
        const int idx = b[2 + 4 * ib32 + l] | ((qh << (8 - 2 * l)) & 0x300);
        const unsigned long long g = G_IQ2S_GRID[idx];
        const unsigned sg = b[2 + 32 + 4 * ib32 + l];
        w[2 * gi] = sapply((unsigned) g, smask4(sg));
        w[2 * gi + 1] = sapply((unsigned) (g >> 32), smask4(sg >> 4));
    }
    return gh(b) * (0.5f + (float) (h ? (sc >> 4) : (sc & 15))) * 0.25f;
}

template <> __device__ __forceinline__ float wunit<GT_IQ3_XXS>(const unsigned char* __restrict__ row, int u, int* w)
{
    const unsigned char* b = row + (u >> 4) * 98;
    const int ib32 = (u & 15) >> 1, h = u & 1;
    const unsigned aux = ld32(b + 2 + 64 + 4 * ib32);
    const unsigned gi4 = ld32(b + 2 + 8 * ib32 + 4 * h);   // the 4 grid indices of this half
#pragma unroll
    for (int gi = 0; gi < 2; ++gi)
    {
        const int l = 2 * h + gi;
        const unsigned sg = G_KSIGNS_IQ2XS[(aux >> (7 * l)) & 127];
        const unsigned g1 = G_IQ3XXS_GRID[(gi4 >> (16 * gi)) & 255], g2 = G_IQ3XXS_GRID[(gi4 >> (16 * gi + 8)) & 255];
        w[2 * gi] = sapply(g1, smask4(sg));
        w[2 * gi + 1] = sapply(g2, smask4(sg >> 4));
    }
    return gh(b) * (0.5f + (float) (aux >> 28)) * 0.5f;
}

template <> __device__ __forceinline__ float wunit<GT_Q2_0>(const unsigned char* __restrict__ row, int u, int* w)
{
    const unsigned char* b = row + (u >> 2) * 18;
    const unsigned q4 = ld32(b + 2 + (u & 3) * 4);   // 16 values = 4 bytes of 2-bit codes
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const unsigned c = (q4 >> (8 * i)) & 255u;
        const unsigned v = (c | (c << 6) | (c << 12) | (c << 18)) & 0x03030303u;
        w[i] = (int) __vsub4(v, 0x01010101u);
    }
    return gh(b);
}

// acc[r] += Σ_units wscale · xd[r] · dp4a(w, xq[r]) over a row of K values; lanes stride over 16-value units.
template <int T> __device__ __forceinline__ void gq_row(const unsigned char* __restrict__ row, int K, const int* __restrict__ xq,
                                                        const float* __restrict__ xd, long xqs, long xds, int t, float* acc)
{
    const int lane = threadIdx.x & 31;
    for (int u = lane; u < K / 16; u += 32)
    {
        int w[4];
        const float ws = wunit<T>(row, u, w);
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            if (r >= t) break;
            const int4 xv = *(const int4*) (xq + r * xqs + 4 * u);
            int s = __dp4a(w[0], xv.x, 0);
            s = __dp4a(w[1], xv.y, s);
            s = __dp4a(w[2], xv.z, s);
            s = __dp4a(w[3], xv.w, s);
            acc[r] += ws * xd[r * xds + (u >> 1)] * (float) s;
        }
    }
}

template <int T> __device__ void gq_gemv_t(const unsigned char* __restrict__ W, long row_bytes, int K, int N, const int* __restrict__ xq,
                                           const float* __restrict__ xd, float* __restrict__ y, long ys, int t)
{
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (n >= N) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    gq_row<T>(W + (size_t) n * row_bytes, K, xq, xd, K / 4, K / 32, t, acc);
#pragma unroll
    for (int r = 0; r < 8; ++r)
    {
        if (r >= t) break;
        const float s = warp_sum(acc[r]);
        if ((threadIdx.x & 31) == 0) y[r * ys + n] = s;
    }
}

#define GQ_KERNELS(NAME, T)                                                                                                       \
    extern "C" __global__ void gq_gemv_##NAME(const unsigned char* W, long row_bytes, int K, int N, const int* xq,              \
                                              const float* xd, float* y, long ys, int t)                                          \
    { gq_gemv_t<T>(W, row_bytes, K, N, xq, xd, y, ys, t); }

GQ_KERNELS(q8_0, GT_Q8_0)
GQ_KERNELS(q2_0, GT_Q2_0)
GQ_KERNELS(q6_k, GT_Q6_K)
GQ_KERNELS(iq2_s, GT_IQ2_S)
GQ_KERNELS(iq3_xxs, GT_IQ3_XXS)
GQ_KERNELS(iq4_nl, GT_IQ4_NL)
GQ_KERNELS(iq4_xs, GT_IQ4_XS)

// ------------------------------------------------------------------------------------------------ gq experts (G.S)
// Strata's structure: the window's (row, rank) routes deduplicated into unique experts (each computed once for all
// its rows), misses staged into VRAM slots (records for relabel admission), int8-activation expert GEMVs.
#define GQ_MAXQ 8   // rows per unique expert (verify windows hold <= 8 rows; an expert appears once per row)

// One thread: idx [nq] → ue [U] expert ids, uq [U][8] the q's routed to it, un [U] their count, *U. Unused entries -1.
extern "C" __global__ void gq_uniq(const int* __restrict__ idx, int nq, int* __restrict__ ue, int* __restrict__ uq,
                                   int* __restrict__ un, int* __restrict__ ucount)
{
    if (threadIdx.x != 0) return;
    int U = 0;
    for (int q = 0; q < nq; ++q)
    {
        const int e = idx[q];
        int u = 0;
        while (u < U && ue[u] != e) ++u;
        if (u == U) { ue[U] = e; un[U] = 0; ++U; }
        if (un[u] < GQ_MAXQ) uq[u * GQ_MAXQ + un[u]++] = q;
    }
    for (int u = U; u < nq; ++u) { ue[u] = -1; un[u] = 0; }
    *ucount = U;
}

// Per unique expert (serially, in order: deterministic): its address — cache slot; else, while `cpu_cap` allows, the
// CPU tier (rec_u = -2, computed on the host); else a claimed staging slot (rec_u = staging index, rec[q] for the
// cache's relabel admission); else zero-copy from the store.
extern "C" __global__ void gq_plan(const int* __restrict__ ue, const int* __restrict__ uq, const int* __restrict__ un, int nq,
                                   const int* __restrict__ resid, const unsigned long long* __restrict__ slot_tab,
                                   const unsigned long long* __restrict__ stage_tab, int* __restrict__ stage_ctr, int n_stage,
                                   unsigned long long store, const unsigned long long* __restrict__ range_off, int l, int n_exp,
                                   unsigned long long* __restrict__ addr, int* __restrict__ rec_u, int* __restrict__ rec, int cpu_cap)
{
    if (threadIdx.x != 0) return;
    for (int q = 0; q < nq; ++q) rec[q] = -1;
    int ncpu = 0;
    for (int u = 0; u < nq; ++u)
    {
        const int e = ue[u];
        rec_u[u] = -1;
        addr[u] = 0;
        if (e < 0) continue;
        const int key = l * n_exp + e;
        const int slot = resid[key];
        if (slot >= 0) { addr[u] = slot_tab[slot]; continue; }
        if (ncpu < cpu_cap) { ++ncpu; rec_u[u] = -2; continue; }
        const int st = *stage_ctr;
        if (st < n_stage)
        {
            *stage_ctr = st + 1;
            addr[u] = stage_tab[st];
            rec_u[u] = st;
            for (int j = 0; j < un[u]; ++j) rec[uq[u * GQ_MAXQ + j]] = st;
        }
        else addr[u] = store + range_off[key];
    }
}

// CPU tier block (ints / floats): [0] post sequence, [16] done sequence, [31] rows t, [32] job count n, [64 + 10 j]
// job j: [key, count, q0 .. q7]; x at float offset 1024 (t × h), outputs at 1024 + 8 h (row q at q · h).
#define GQC_X 1024
extern "C" __global__ void gq_cpu_post(const int* __restrict__ ue, const int* __restrict__ uq, const int* __restrict__ un,
                                       const int* __restrict__ rec_u, int nq, const float* __restrict__ x, int t, int h, int l,
                                       int n_exp, volatile int* host, unsigned* __restrict__ seq)
{
    __shared__ int ns;
    if (threadIdx.x == 0)
    {
        int n = 0;
        for (int u = 0; u < nq; ++u)
            if (rec_u[u] == -2)
            {
                host[64 + 10 * n] = l * n_exp + ue[u];
                host[65 + 10 * n] = un[u];
                for (int j = 0; j < un[u]; ++j) host[66 + 10 * n + j] = uq[u * GQ_MAXQ + j];
                ++n;
            }
        host[32] = n;
        host[31] = t;
        ns = n;
    }
    __syncthreads();
    if (ns == 0) { __threadfence_system(); return; }
    float4* hx = (float4*) (host + GQC_X);
    for (int i = threadIdx.x; i < t * h / 4; i += blockDim.x) hx[i] = ((const float4*) x)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { const unsigned s2 = *seq + 1; *seq = s2; __threadfence_system(); host[0] = (int) s2; }
}

// Wait for the CPU's answer to this layer's post, then copy its output rows into yd (row q of each job).
extern "C" __global__ void gq_cpu_gather(volatile int* host, const unsigned* __restrict__ seq, float* __restrict__ yd, int h)
{
    __shared__ int n;
    if (threadIdx.x == 0)
    {
        n = host[32];
        if (n > 0)
        {
            const unsigned s2 = *seq;
            while ((unsigned) host[16] != s2) { __nanosleep(200); }
            __threadfence_system();
        }
    }
    __syncthreads();
    const float4* hy = (const float4*) ((const float*) host + GQC_X + 8 * h);
    const int h4 = h / 4;
    for (int jb = 0; jb < n; ++jb)
    {
        const int cnt = host[65 + 10 * jb];
        for (int c = 0; c < cnt; ++c)
        {
            const int q = host[66 + 10 * jb + c];
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < h4; i += gridDim.x * blockDim.x)
                ((float4*) yd)[(size_t) q * h4 + i] = hy[(size_t) q * h4 + i];
        }
    }
}


// hbuf[q][n] = silu(gate_n · x_r) · (up_n · x_r) for every q = r·nr + k routed to unique expert u = blockIdx.y.
// phase: 0 = experts not being staged (resident or zero-copy), 1 = staged ones (after the copy), 2 = all.
template <int T> __device__ void gq_moe_gu_t(const int* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ uq,
                                             const int* __restrict__ un, const unsigned long long* __restrict__ addr, int nr,
                                             long gate_bytes, long row_bytes, int K, int N, float* __restrict__ hbuf,
                                             const int* __restrict__ rec_u, int phase)
{
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), u = blockIdx.y;
    const int cnt = un[u];
    if (n >= N || cnt == 0) return;
    if (rec_u[u] == -2) return;   // the CPU tier computes it
    if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
    const unsigned char* base = (const unsigned char*) addr[u];
    const unsigned char* grow = base + (size_t) n * row_bytes;
    const unsigned char* urow = base + gate_bytes + (size_t) n * row_bytes;
    int qs[GQ_MAXQ];
#pragma unroll
    for (int j = 0; j < GQ_MAXQ; ++j) qs[j] = j < cnt ? uq[u * GQ_MAXQ + j] : 0;
    float g[GQ_MAXQ] = {0.f}, up[GQ_MAXQ] = {0.f};
    const int lane = threadIdx.x & 31;
    for (int v = lane; v < K / 16; v += 32)
    {
        int wg[4], wu[4];
        const float sg = wunit<T>(grow, v, wg), su = wunit<T>(urow, v, wu);
#pragma unroll
        for (int j = 0; j < GQ_MAXQ; ++j)
        {
            if (j >= cnt) break;
            const int r = qs[j] / nr;
            const int4 xv = *(const int4*) (xq + (size_t) r * (K / 4) + 4 * v);
            const float dx = xd[(size_t) r * (K / 32) + (v >> 1)];
            int a = __dp4a(wg[0], xv.x, 0); a = __dp4a(wg[1], xv.y, a); a = __dp4a(wg[2], xv.z, a); a = __dp4a(wg[3], xv.w, a);
            int b = __dp4a(wu[0], xv.x, 0); b = __dp4a(wu[1], xv.y, b); b = __dp4a(wu[2], xv.z, b); b = __dp4a(wu[3], xv.w, b);
            g[j] += sg * dx * (float) a;
            up[j] += su * dx * (float) b;
        }
    }
#pragma unroll
    for (int j = 0; j < GQ_MAXQ; ++j)
    {
        if (j >= cnt) break;
        const float gs = warp_sum(g[j]), us = warp_sum(up[j]);
        if (lane == 0) hbuf[(size_t) qs[j] * N + n] = gs / (1.f + __expf(-gs)) * us;
    }
}

// yd[q][n] = down_n · h_q (h quantized per q row: hq [nq][K/4], hd [nq][K/32]).
template <int T> __device__ void gq_moe_dn_t(const int* __restrict__ hq, const float* __restrict__ hd, const int* __restrict__ uq,
                                             const int* __restrict__ un, const unsigned long long* __restrict__ addr,
                                             long down_off, long row_bytes, int K, int N, float* __restrict__ yd)
{
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), u = blockIdx.y;
    const int cnt = un[u];
    if (n >= N || cnt == 0 || addr[u] == 0) return;   // addr 0: the CPU tier's
    const unsigned char* row = (const unsigned char*) addr[u] + down_off + (size_t) n * row_bytes;
    int qs[GQ_MAXQ];
#pragma unroll
    for (int j = 0; j < GQ_MAXQ; ++j) qs[j] = j < cnt ? uq[u * GQ_MAXQ + j] : 0;
    float acc[GQ_MAXQ] = {0.f};
    const int lane = threadIdx.x & 31;
    for (int v = lane; v < K / 16; v += 32)
    {
        int w[4];
        const float sw = wunit<T>(row, v, w);
#pragma unroll
        for (int j = 0; j < GQ_MAXQ; ++j)
        {
            if (j >= cnt) break;
            const int4 xv = *(const int4*) (hq + (size_t) qs[j] * (K / 4) + 4 * v);
            int a = __dp4a(w[0], xv.x, 0); a = __dp4a(w[1], xv.y, a); a = __dp4a(w[2], xv.z, a); a = __dp4a(w[3], xv.w, a);
            acc[j] += sw * hd[(size_t) qs[j] * (K / 32) + (v >> 1)] * (float) a;
        }
    }
#pragma unroll
    for (int j = 0; j < GQ_MAXQ; ++j)
    {
        if (j >= cnt) break;
        const float s = warp_sum(acc[j]);
        if (lane == 0) yd[(size_t) qs[j] * N + n] = s;
    }
}

#define GQ_MOE_KERNELS(NAME, T)                                                                                                   \
    extern "C" __global__ void gq_moe_gu_##NAME(const int* xq, const float* xd, const int* uq, const int* un,                    \
                                                const unsigned long long* addr, int nr, long gate_bytes, long row_bytes, int K,  \
                                                int N, float* hbuf, const int* rec_u, int phase)                                  \
    { gq_moe_gu_t<T>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hbuf, rec_u, phase); }                               \
    extern "C" __global__ void gq_moe_dn_##NAME(const int* hq, const float* hd, const int* uq, const int* un,                    \
                                                const unsigned long long* addr, long down_off, long row_bytes, int K, int N,     \
                                                float* yd)                                                                        \
    { gq_moe_dn_t<T>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd); }

GQ_MOE_KERNELS(q8_0, GT_Q8_0)
GQ_MOE_KERNELS(q2_0, GT_Q2_0)
GQ_MOE_KERNELS(q6_k, GT_Q6_K)
GQ_MOE_KERNELS(iq2_s, GT_IQ2_S)
GQ_MOE_KERNELS(iq3_xxs, GT_IQ3_XXS)
GQ_MOE_KERNELS(iq4_nl, GT_IQ4_NL)
GQ_MOE_KERNELS(iq4_xs, GT_IQ4_XS)
