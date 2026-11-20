// GGUF weights in the VENE core (WORKPLAN Phase G): per-type dequantization of 8 consecutive values, GEMVs over 1..8
// rows for dense tensors, routed-expert gate/up + down GEMVs that read each expert from its cache slot or the pinned
// host store, an input-permutation gather (GDN out_proj, V heads tiled by the converter) and a dequantizing embedding
// gather. Semantics of each type follow ggml's dequantize_row_* (CPU reference: sdk/weights/src/gguf_dequant.rs).
// Correctness first: one warp per output row, lanes stride over 8-value chunks; x read from global memory.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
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
    const uint4 q = *(const uint4*) ((const unsigned short*) row + i);
    v[0] = __uint_as_float((q.x & 0xffffu) << 16);
    v[1] = __uint_as_float(q.x & 0xffff0000u);
    v[2] = __uint_as_float((q.y & 0xffffu) << 16);
    v[3] = __uint_as_float(q.y & 0xffff0000u);
    v[4] = __uint_as_float((q.z & 0xffffu) << 16);
    v[5] = __uint_as_float(q.z & 0xffff0000u);
    v[6] = __uint_as_float((q.w & 0xffffu) << 16);
    v[7] = __uint_as_float(q.w & 0xffff0000u);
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
    const unsigned char sg = (unsigned char) ((((aux >> (7 * l)) & 127u) | ((unsigned) (__popc((aux >> (7 * l)) & 127u) & 1) << 7)));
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
                                           const float* __restrict__ sh, int nr, int n, int t, float* __restrict__ out,
                                           int sg_stride, int sg_off)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * t) return;
    const int r = i / n, c = i % n;
    float acc = 0.f;
    for (int k = 0; k < nr; ++k) acc += w[r * nr + k] * yd[(size_t) (r * nr + k) * n + c];
    out[i] = acc + 1.f / (1.f + __expf(-sg[(size_t) r * sg_stride + sg_off])) * sh[i];
}

// Split merged [t, ne + 1] gate_sg output into [t, ne] router logits and [t] shared_expert_gate (prefill t < 256).
extern "C" __global__ void gg_split_gate_sg(const float* __restrict__ src, int ne, int t,
                                            float* __restrict__ logits, float* __restrict__ sg)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int ld = ne + 1;
    if (i >= t * ld) return;
    const int r = i / ld, c = i % ld;
    if (c < ne) logits[(size_t) r * ne + c] = src[i];
    else sg[r] = src[i];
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
// 4 sign bits → byte masks 0x00 / 0xFF, and zero-borrow sign negation for positive grid bytes [1..62] (no __vsub4).
__device__ __forceinline__ unsigned smask4(unsigned b) { return (((b & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu; }
__device__ __forceinline__ int sapply(unsigned g, unsigned m) { return (int) ((g ^ m) + (m & 0x01010101u)); }
__device__ __forceinline__ int sapply_b(unsigned g, unsigned b)
{
    const unsigned s1 = ((b & 15u) * 0x00204081u) & 0x01010101u;
    return (int) ((g ^ (s1 * 0xFFu)) + s1);
}
__device__ __forceinline__ unsigned ksign_iq2xs(unsigned idx) { return idx | ((unsigned) (__popc(idx) & 1) << 7); }
__device__ __forceinline__ int sub4_noborrow(unsigned v, unsigned c) { return (int) (((v | 0x80808080u) - c) ^ 0x80808080u); }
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
    // Compile-time packed G_KVALUES_IQ4NL (proved identical in neon_prove.cpp: eliminates 4 global LDGs per unit)
    t0 = 0xbfad9881u; t1 = 0xf6eaddcfu; t2 = 0x26190d01u; t3 = 0x71594535u;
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
        w[i] = sub4_noborrow(v, 0x20202020u);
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
        w[2 * gi] = sapply_b((unsigned) g, sg);
        w[2 * gi + 1] = sapply_b((unsigned) (g >> 32), sg >> 4);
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
        const unsigned sg = ksign_iq2xs((aux >> (7 * l)) & 127u);
        const unsigned g1 = G_IQ3XXS_GRID[(gi4 >> (16 * gi)) & 255], g2 = G_IQ3XXS_GRID[(gi4 >> (16 * gi + 8)) & 255];
        w[2 * gi] = sapply_b(g1, sg);
        w[2 * gi + 1] = sapply_b(g2, sg >> 4);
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
        w[i] = sub4_noborrow(v, 0x01010101u);
    }
    return gh(b);
}

// ---- 32-value units (G.S round 2): one sub-block per call — pointer math, scales and f16 once per 32 values — as
// 8 packed int8 words + the scales of values 0-15 (s0) and 16-31 (s1).
// 8 nibbles of q (bytes b0..b3: low nibbles = values j, high nibbles = values j + 16) through a 16-entry codebook:
// x = codes of the 4 low nibbles, y = of the 4 high nibbles (selectors use 3 bits; bit 3 picks the table half).
__device__ __forceinline__ int2 nib8(unsigned q, unsigned t0, unsigned t1, unsigned t2, unsigned t3)
{
    const unsigned half = 0x32103210u | ((q & 0x88888888u) >> 1);
    const unsigned q7 = q & 0x77777777u;
    const unsigned a = __byte_perm(__byte_perm(t0, t1, q7), __byte_perm(t2, t3, q7), half);
    const unsigned b = __byte_perm(__byte_perm(t0, t1, q7 >> 16), __byte_perm(t2, t3, q7 >> 16), half >> 16);
    return make_int2((int) __byte_perm(a, b, 0x6420u), (int) __byte_perm(a, b, 0x7531u));
}

template <int T> __device__ __forceinline__ void wunit32(const unsigned char* __restrict__ row, int sb, int* w, float& s0, float& s1);

template <> __device__ __forceinline__ void wunit32<GT_Q8_0>(const unsigned char* __restrict__ row, int sb, int* w, float& s0, float& s1)
{
    const unsigned char* b = row + sb * 34;
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = (int) ld32(b + 2 + 4 * i);
    s0 = s1 = gh(b);
}
template <> __device__ __forceinline__ void wunit32<GT_IQ4_NL>(const unsigned char* __restrict__ row, int sb, int* w, float& s0, float& s1)
{
    const unsigned char* b = row + sb * 18;
    unsigned t0, t1, t2, t3;
    iq4_tab(t0, t1, t2, t3);
#pragma unroll
    for (int i = 0; i < 4; ++i) { const int2 v = nib8(ld32(b + 2 + 4 * i), t0, t1, t2, t3); w[i] = v.x; w[i + 4] = v.y; }
    s0 = s1 = gh(b);
}
template <> __device__ __forceinline__ void wunit32<GT_IQ4_XS>(const unsigned char* __restrict__ row, int sb, int* w, float& s0, float& s1)
{
    const unsigned char* b = row + (sb >> 3) * 136;
    const int ib = sb & 7;
    const int shv = b[2] | (b[3] << 8);
    const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((shv >> (2 * ib)) & 3) << 4);
    const uint2 q0 = *(const uint2*) (b + 8 + 16 * ib), q1 = *(const uint2*) (b + 16 + 16 * ib);
    const unsigned qv[4] = {q0.x, q0.y, q1.x, q1.y};
    unsigned t0, t1, t2, t3;
    iq4_tab(t0, t1, t2, t3);
#pragma unroll
    for (int i = 0; i < 4; ++i) { const int2 v = nib8(qv[i], t0, t1, t2, t3); w[i] = v.x; w[i + 4] = v.y; }
    s0 = s1 = gh(b) * (float) (ls - 32);
}
template <> __device__ __forceinline__ void wunit32<GT_Q6_K>(const unsigned char* __restrict__ row, int sb, int* w, float& s0, float& s1)
{
    const unsigned char* b = row + (sb >> 3) * 210;
    const int s = sb & 7, half = s >> 2, quarter = s & 3;
    const unsigned char* ql = b + 64 * half + ((quarter & 1) ? 32 : 0);
    const unsigned char* qh = b + 128 + 32 * half;
    const int qs = (quarter >> 1) * 4, hs = 2 * quarter;
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const unsigned v = ((ld32(ql + 4 * i) >> qs) & 0x0F0F0F0Fu) | (((ld32(qh + 4 * i) >> hs) & 0x03030303u) << 4);
        w[i] = sub4_noborrow(v, 0x20202020u);
    }
    const float d = gh(b + 208);
    const signed char* sc = (const signed char*) b + 192 + 8 * half + 2 * quarter;
    s0 = d * (float) sc[0];
    s1 = d * (float) sc[1];
}
template <> __device__ __forceinline__ void wunit32<GT_IQ2_S>(const unsigned char* __restrict__ row, int sb, int* w, float& s0, float& s1)
{
    const unsigned char* b = row + (sb >> 3) * 82;
    const int ib32 = sb & 7;
    const int qh = b[66 + ib32];
    const unsigned qs4 = ld32(b + 2 + 4 * ib32), sg4 = ld32(b + 2 + 32 + 4 * ib32);
#pragma unroll
    for (int l = 0; l < 4; ++l)
    {
        const unsigned long long g = G_IQ2S_GRID[((qs4 >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
        const unsigned sg = sg4 >> (8 * l);
        w[2 * l] = sapply_b((unsigned) g, sg);
        w[2 * l + 1] = sapply_b((unsigned) (g >> 32), sg >> 4);
    }
    const float d = gh(b) * 0.25f;
    const int sc = b[74 + ib32];
    s0 = d * (0.5f + (float) (sc & 15));
    s1 = d * (0.5f + (float) (sc >> 4));
}
template <> __device__ __forceinline__ void wunit32<GT_IQ3_XXS>(const unsigned char* __restrict__ row, int sb, int* w, float& s0, float& s1)
{
    const unsigned char* b = row + (sb >> 3) * 98;
    const int ib32 = sb & 7;
    const unsigned aux = ld32(b + 2 + 64 + 4 * ib32);
    const unsigned i0 = ld32(b + 2 + 8 * ib32), i1 = ld32(b + 6 + 8 * ib32);
#pragma unroll
    for (int l = 0; l < 4; ++l)
    {
        const unsigned iw = l < 2 ? i0 : i1;
        const int sh = 16 * (l & 1);
        const unsigned sg = ksign_iq2xs((aux >> (7 * l)) & 127u);
        w[2 * l] = sapply_b(G_IQ3XXS_GRID[(iw >> sh) & 255], sg);
        w[2 * l + 1] = sapply_b(G_IQ3XXS_GRID[(iw >> (sh + 8)) & 255], sg >> 4);
    }
    s0 = s1 = gh(b) * (0.5f + (float) (aux >> 28)) * 0.5f;
}
template <> __device__ __forceinline__ void wunit32<GT_Q2_0>(const unsigned char* __restrict__ row, int sb, int* w, float& s0, float& s1)
{
    const unsigned char* b = row + (sb >> 1) * 18;
    const unsigned qa = ld32(b + 2 + (sb & 1) * 8), qb = ld32(b + 6 + (sb & 1) * 8);
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const unsigned c = ((i < 4 ? qa : qb) >> (8 * (i & 3))) & 255u;
        w[i] = sub4_noborrow((c | (c << 6) | (c << 12) | (c << 18)) & 0x03030303u, 0x01010101u);
    }
    s0 = s1 = gh(b);
}

// G.S: the MoE kernels' codebooks in shared memory. A warp's divergent lookups into an L1-cached global table cost one
// wavefront per distinct line (~25 for 32 random IQ2_S entries); in shared memory, a few bank conflicts.
template <int T> struct GqTab { static constexpr int words = 1; };
template <> struct GqTab<GT_IQ2_S> { static constexpr int words = 1024; };     // grid u64 [1024]
template <> struct GqTab<GT_IQ3_XXS> { static constexpr int words = 128; };    // grid u32 [256] (signs computed via __popc)
template <int T> __device__ __forceinline__ void gq_tab_load(unsigned long long* tab)
{
    if constexpr (T == GT_IQ2_S)
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) tab[i] = G_IQ2S_GRID[i];
    else if constexpr (T == GT_IQ3_XXS)
    {
        unsigned* g = (unsigned*) tab;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) g[i] = G_IQ3XXS_GRID[i];
    }
}
template <int T, bool G = false> __device__ __forceinline__ void wunit32m(const unsigned char* __restrict__ row, int sb, int* w, float& s0, float& s1,
                                                          const unsigned long long* tab)
{
    if constexpr (T == GT_IQ2_S)
    {
        const unsigned char* b = row + (sb >> 3) * 82;
        const int ib32 = sb & 7;
        const int qh = b[66 + ib32];
        const unsigned qs4 = ld32(b + 2 + 4 * ib32), sg4 = ld32(b + 2 + 32 + 4 * ib32);
#pragma unroll
        for (int l = 0; l < 4; ++l)
        {
            const unsigned long long g = tab[((qs4 >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
            const unsigned sg = sg4 >> (8 * l);
            w[2 * l] = sapply_b((unsigned) g, sg);
            w[2 * l + 1] = sapply_b((unsigned) (g >> 32), sg >> 4);
        }
        const float d = gh(b) * 0.25f;
        const int sc = b[74 + ib32];
        s0 = d * (0.5f + (float) (sc & 15));
        s1 = d * (0.5f + (float) (sc >> 4));
    }
    else if constexpr (T == GT_IQ3_XXS)
    {
        // G: the codebook read through L1 from global memory (signs always algebraic __popc)
        const unsigned* grid = G ? G_IQ3XXS_GRID : (const unsigned*) tab;
        const unsigned char* b = row + (sb >> 3) * 98;
        const int ib32 = sb & 7;
        const unsigned aux = ld32(b + 2 + 64 + 4 * ib32);
        const unsigned i0 = ld32(b + 2 + 8 * ib32), i1 = ld32(b + 6 + 8 * ib32);
#pragma unroll
        for (int l = 0; l < 4; ++l)
        {
            const unsigned iw = l < 2 ? i0 : i1;
            const int sh = 16 * (l & 1);
            const unsigned sg = ksign_iq2xs((aux >> (7 * l)) & 127u);
            w[2 * l] = sapply_b(grid[(iw >> sh) & 255], sg);
            w[2 * l + 1] = sapply_b(grid[(iw >> (sh + 8)) & 255], sg >> 4);
        }
        s0 = s1 = gh(b) * (0.5f + (float) (aux >> 28)) * 0.5f;
    }
    else
        wunit32<T>(row, sb, w, s0, s1);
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

// L lanes per output row (16 for K >= 2048, else 8): 256 / L rows per block; sums reduced within the lane group.
__device__ __forceinline__ int gq_lanes(int K) { return K >= 2048 ? 16 : 8; }
template <int L> __device__ __forceinline__ float group_sum(float v)
{
#pragma unroll
    for (int o = L / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ void dot32(const int* w, const int* __restrict__ xr, float s0, float s1, float dx, float& acc)
{
    const int4 x0 = *(const int4*) xr, x1 = *(const int4*) (xr + 4);
    int a = __dp4a(w[0], x0.x, 0); a = __dp4a(w[1], x0.y, a); a = __dp4a(w[2], x0.z, a); a = __dp4a(w[3], x0.w, a);
    int c = __dp4a(w[4], x1.x, 0); c = __dp4a(w[5], x1.y, c); c = __dp4a(w[6], x1.z, c); c = __dp4a(w[7], x1.w, c);
    acc += dx * (s0 * (float) a + s1 * (float) c);
}

template <int T, int L> __device__ void gq_gemv_body(const unsigned char* __restrict__ W, long row_bytes, int K, int N, const int* __restrict__ xq,
                                                     const float* __restrict__ xd, float* __restrict__ y, long ys, int t)
{
    const int n = blockIdx.x * (256 / L) + threadIdx.x / L, sl = threadIdx.x % L;
    const bool live = n < N;
    const unsigned char* row = W + (size_t) (live ? n : 0) * row_bytes;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (live)
        for (int sb = sl; sb < K / 32; sb += L)
        {
            int w[8];
            float s0, s1;
            wunit32<T>(row, sb, w, s0, s1);
#pragma unroll
            for (int r = 0; r < 8; ++r)
            {
                if (r >= t) break;
                dot32(w, xq + (size_t) r * (K / 4) + 8 * sb, s0, s1, xd[(size_t) r * (K / 32) + sb], acc[r]);
            }
        }
#pragma unroll
    for (int r = 0; r < 8; ++r)
    {
        if (r >= t) break;
        const float v = group_sum<L>(acc[r]);
        if (live && sl == 0) y[r * ys + n] = v;
    }
}
template <int T> __device__ void gq_gemv_t(const unsigned char* __restrict__ W, long row_bytes, int K, int N, const int* __restrict__ xq,
                                           const float* __restrict__ xd, float* __restrict__ y, long ys, int t)
{
    if (gq_lanes(K) == 16) gq_gemv_body<T, 16>(W, row_bytes, K, N, xq, xd, y, ys, t);
    else gq_gemv_body<T, 8>(W, row_bytes, K, N, xq, xd, y, ys, t);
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
// GPU-side back-off between polls of the CPU tier's mapped flags (each poll is a PCIe read of host memory)
#ifndef GQ_POLL_NS
#define GQ_POLL_NS 64
#endif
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
        host[33] = 0;   // jobs planned here (not by the worker: gq_cpu_doorbell)
        ns = n;
    }
    __syncthreads();
    if (ns == 0) { __threadfence_system(); return; }
    float4* hx = (float4*) (host + GQC_X);
    for (int i = threadIdx.x; i < t * h / 4; i += blockDim.x) hx[i] = ((const float4*) x)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { const unsigned s2 = *seq + 1; *seq = s2; host[0] = (int) s2; }
}

// BESPOKE_CPU_EARLY (Strata's doorbell_publish): right after routing — before the plan — the layer's raw routing and x
// go to the mapped block and the sequence is bumped; the worker plans its own jobs (the first cpu_cap misses in leader
// order: gq_uplan2's rule) and writes the job table for gq_cpu_gather. Each word at GQC_RAW is the expert id with bit 16
// set when it is not resident, read from the same device residency table gq_uplan2 reads in this graph (the host copy
// can be mid-update while a step runs: a deferred cache update, measured as a nondeterministic plan). The CPU starts
// ~13 µs earlier per layer (the plan + post kernels and their gaps).
#define GQC_RAW 900
__device__ __forceinline__ void gq_cpu_doorbell_body(const int* __restrict__ idx, int nq, const float* __restrict__ x, int t, int h, int l,
                                           const int* __restrict__ resid, int n_exp, volatile int* host, unsigned* __restrict__ seq)
{
    for (int i = threadIdx.x; i < nq; i += blockDim.x)
    {
        const int e = idx[i];
        host[GQC_RAW + i] = e | (resid[l * n_exp + e] < 0 ? 1 << 16 : 0);
    }
    if (threadIdx.x == 0) { host[31] = t; host[33] = 1; host[34] = l; host[35] = nq; }
    float4* hx = (float4*) (host + GQC_X);
    if (x)   // x == null: gq_x_to_host copied the rows already (cuda L-185, beside the router GEMV)
        for (int i = threadIdx.x; i < t * h / 4; i += blockDim.x) hx[i] = ((const float4*) x)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { const unsigned s2 = *seq + 1; *seq = s2; host[0] = (int) s2; }
}
// cuda L-185 (WORKPLAN P4): the doorbell's input rows to the mapped host block, many blocks, on a side stream beside the
// router GEMV (the rows exist before routing); the fused head then rings the doorbell without copying them.
extern "C" __global__ void gq_x_to_host(const float* __restrict__ x, int n4, volatile int* host)
{
    float4* hx = (float4*) (host + GQC_X);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) hx[i] = ((const float4*) x)[i];
    __threadfence_system();
}
extern "C" __global__ void gq_cpu_doorbell(const int* __restrict__ idx, int nq, const float* __restrict__ x, int t, int h, int l,
                                           const int* __restrict__ resid, int n_exp, volatile int* host, unsigned* __restrict__ seq)
{ gq_cpu_doorbell_body(idx, nq, x, t, h, l, resid, n_exp, host, seq); }

// Wait for the CPU's answer to this layer's post, then copy its output rows into yd (row q of each job). The done flag is
// polled with system-scope acquire loads (a volatile poll of mapped host memory could sit on a stale line: ~100 µs per
// layer even with instant answers, cuda L-135); the job table is read from host memory once, into shared memory.
__device__ __forceinline__ int ld_acquire_sys(const volatile int* p)
{
    int v;
    asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// Strata's wait (wait_flag_ge_kernel <<<1, 1>>>, then a copy): ONE thread polls the worker's answer in mapped host
// memory (gq_cpu_gather polled from each of its 8 blocks), then the block copies the job table into device memory dm
// (dm[0] = n, dm[1 ..] = the table) for gq_cpu_gather. BESPOKE_CPU_WAIT1; `ab` (BESPOKE_CPU_WAIT1=ab, the in-run A/B
// arm): arm 0 leaves dm[0] = -1 and the gather waits itself.
extern "C" __global__ void gq_cpu_wait(volatile int* host, const unsigned* __restrict__ seq, int* __restrict__ dm,
                                       const volatile unsigned* ab)
{
    __shared__ int n;
    if (ab && *ab == 0)
    {
        if (threadIdx.x == 0) dm[0] = -1;
        return;
    }
    if (threadIdx.x == 0)
    {
        const unsigned s2 = *seq;
        while ((unsigned) ld_acquire_sys(host + 16) != s2) __nanosleep(GQ_POLL_NS);
        n = ld_acquire_sys(host + 32);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 10 * n; i += blockDim.x) dm[1 + i] = ld_acquire_sys(host + 64 + i);
    if (threadIdx.x == 0) dm[0] = n;
}

extern "C" __global__ void gq_cpu_gather(volatile int* host, const unsigned* __restrict__ seq, float* __restrict__ yd, int h,
                                         int wait_always, const int* __restrict__ ue, const int* __restrict__ rec_u, int nq, int l,
                                         int n_exp, unsigned* __restrict__ check_err, const int* __restrict__ dm)
{
    __shared__ int n, meta[80 * 10];   // up to 80 CPU jobs (Strata's split has no CPU cap)
    const int dn = dm ? dm[0] : -1;
    if (dn >= 0)
    {
        // gq_cpu_wait waited and copied the table
        if (threadIdx.x == 0) n = dn;
        __syncthreads();
        for (int i = threadIdx.x; i < 10 * n; i += blockDim.x) meta[i] = dm[1 + i];
    }
    else if (threadIdx.x == 0)
    {
        if (wait_always)
        {
            // doorbell posts: the worker writes the job count with its answer, so wait first, then read it
            const unsigned s2 = *seq;
            while ((unsigned) ld_acquire_sys(host + 16) != s2) __nanosleep(GQ_POLL_NS);
            n = ld_acquire_sys(host + 32);
        }
        else
        {
            n = ld_acquire_sys(host + 32);
            if (n > 0)
            {
                const unsigned s2 = *seq;
                while ((unsigned) ld_acquire_sys(host + 16) != s2) __nanosleep(GQ_POLL_NS);
            }
        }
    }
    __syncthreads();
    if (dn < 0)
        for (int i = threadIdx.x; i < 10 * n; i += blockDim.x) meta[i] = ld_acquire_sys(host + 64 + i);
    __syncthreads();
    if (check_err && blockIdx.x == 0 && threadIdx.x == 0)
    {
        // BESPOKE_CPU_EARLY_CHECK: the worker's own plan (job table) = this graph's gq_uplan2 CPU set (rec_u == -2)?
        int ng = 0, bad = 0;
        for (int u = 0; u < nq; ++u)
            if (rec_u[u] == -2)
            {
                ++ng;
                int f = 0;
                for (int j = 0; j < n; ++j) f |= meta[10 * j] == l * n_exp + ue[u];
                bad |= !f;
            }
        if (bad || ng != n) atomicAdd(check_err, 1u);
        atomicAdd(check_err + 1, 1u);
    }
    const float4* hy = (const float4*) ((const float*) host + GQC_X + 8 * h);
    const int h4 = h / 4;
    __shared__ int qs[80], ntot;
    if (threadIdx.x == 0)
    {
        int tot = 0;
        for (int jb = 0; jb < n; ++jb)
        {
            const int cnt = meta[10 * jb + 1];
            for (int c = 0; c < cnt; ++c) qs[tot++] = meta[10 * jb + 2 + c];
        }
        ntot = tot;
    }
    __syncthreads();
    const int total4 = ntot * h4;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total4; idx += gridDim.x * blockDim.x)
    {
        const int q = qs[idx / h4], i = idx % h4;
        // system-scope loads: the same host addresses are rewritten by the CPU every layer
        float4 v;
        asm volatile("ld.relaxed.sys.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(hy + (size_t) q * h4 + i) : "memory");
        ((float4*) yd)[(size_t) q * h4 + i] = v;
    }
}


// hbuf[q][n] = silu(gate_n · x_r) · (up_n · x_r) for every q = r·nr + k routed to unique expert u = blockIdx.y.
// phase: 0 = experts not being staged (resident or zero-copy), 1 = staged ones (after the copy), 2 = all.
// hbuf[q][n] = silu(gate_n · x_r) · (up_n · x_r) for every q = r·nr + k routed to unique expert u = blockIdx.y.
template <int T, int L, int MQ, int KK> __device__ __forceinline__ void gq_moe_gu_body_u(const int* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ uq,
                                                       const int* __restrict__ un, const unsigned long long* __restrict__ addr, int nr,
                                                       long gate_bytes, long row_bytes, int K, int N, float* __restrict__ hbuf,
                                                       const int* __restrict__ rec_u, int phase, int u, const unsigned long long* tab)
{
    const int cnt = un[u];
    if (cnt == 0 || rec_u[u] == -2) return;
    if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
    const int n = blockIdx.x * (256 / L) + threadIdx.x / L, sl = threadIdx.x % L;
    const bool live = n < N;
    const unsigned char* base = (const unsigned char*) addr[u];
    const unsigned char* grow = base + (size_t) (live ? n : 0) * row_bytes;
    const unsigned char* urow = grow + gate_bytes;
    int qs[MQ];
#pragma unroll
    for (int j = 0; j < MQ; ++j) qs[j] = j < cnt ? uq[u * GQ_MAXQ + j] / nr : 0;   // x row of each q
    float g[MQ] = {0.f}, up[MQ] = {0.f};
    constexpr int NI = KK > 0 ? KK / 32 / L : 1;
    if (live)
#pragma unroll
        for (int it = 0; it < (KK > 0 ? NI : (K / 32 + L - 1) / L); ++it)
        {
            const int sb = sl + it * L;
            if (KK == 0 && sb >= K / 32) break;
            if constexpr (T == GT_IQ2_S)
            {
                // IQ2_S: gate and up decoded back to back (more 8-byte codebook loads in flight; reusing one weight array
                // was 9 % slower here, ncu clock-locked, cuda L-232); the other types reuse it (fewer registers)
                int wg[8], wu[8];
                float g0, g1, u0, u1;
                wunit32m<T>(grow, sb, wg, g0, g1, tab);
                wunit32m<T>(urow, sb, wu, u0, u1, tab);
#pragma unroll
                for (int j = 0; j < MQ; ++j)
                {
                    if (j >= cnt) break;
                    const int* xr = xq + (size_t) qs[j] * (K / 4) + 8 * sb;
                    const float dx = xd[(size_t) qs[j] * (K / 32) + sb];
                    dot32(wg, xr, g0, g1, dx, g[j]);
                    dot32(wu, xr, u0, u1, dx, up[j]);
                }
            }
            else
            {
                int w[8];
                float s0, s1;
                wunit32m<T>(grow, sb, w, s0, s1, tab);
#pragma unroll
                for (int j = 0; j < MQ; ++j)
                {
                    if (j >= cnt) break;
                    dot32(w, xq + (size_t) qs[j] * (K / 4) + 8 * sb, s0, s1, xd[(size_t) qs[j] * (K / 32) + sb], g[j]);
                }
                wunit32m<T>(urow, sb, w, s0, s1, tab);
#pragma unroll
                for (int j = 0; j < MQ; ++j)
                {
                    if (j >= cnt) break;
                    dot32(w, xq + (size_t) qs[j] * (K / 4) + 8 * sb, s0, s1, xd[(size_t) qs[j] * (K / 32) + sb], up[j]);
                }
            }
        }
#pragma unroll
    for (int j = 0; j < MQ; ++j)
    {
        if (j >= cnt) break;
        const float gs = group_sum<L>(g[j]), us = group_sum<L>(up[j]);
        if (live && sl == 0) hbuf[(size_t) uq[u * GQ_MAXQ + j] * N + n] = gs / (1.f + __expf(-gs)) * us;
    }
}
template <int T, int L, int MQ, int KK> __device__ __forceinline__ void gq_moe_gu_body(const int* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ uq,
                                                       const int* __restrict__ un, const unsigned long long* __restrict__ addr, int nr,
                                                       long gate_bytes, long row_bytes, int K, int N, float* __restrict__ hbuf,
                                                       const int* __restrict__ rec_u, int phase)
{
    __shared__ unsigned long long tab[GqTab<T>::words];
    if (phase >= 16)
    {
        if constexpr (GqTab<T>::words > 1) { gq_tab_load<T>(tab); __syncthreads(); }
        for (int u_ = blockIdx.y; u_ < (phase >> 4); u_ += gridDim.y)
            gq_moe_gu_body_u<T, L, MQ, KK>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hbuf, rec_u, 1, u_, tab);
    }
    else
    {
        const int u = blockIdx.y;
        const int cnt = un[u];
        if (cnt == 0 || rec_u[u] == -2) return;
        if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
        if constexpr (GqTab<T>::words > 1) { gq_tab_load<T>(tab); __syncthreads(); }
        gq_moe_gu_body_u<T, L, MQ, KK>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hbuf, rec_u, phase, u, tab);
    }
}
template <int T, int MQ> __device__ void gq_moe_gu_t(const int* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ uq,
                                             const int* __restrict__ un, const unsigned long long* __restrict__ addr, int nr,
                                             long gate_bytes, long row_bytes, int K, int N, float* __restrict__ hbuf,
                                             const int* __restrict__ rec_u, int phase)
{
    // Flash Next's hidden size (2,560) specialized: the loop unrolls and every lane issues all its loads early.
    if (K == 2560) gq_moe_gu_body<T, 16, MQ, 2560>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hbuf, rec_u, phase);
    else if (gq_lanes(K) == 16) gq_moe_gu_body<T, 16, MQ, 0>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hbuf, rec_u, phase);
    else gq_moe_gu_body<T, 8, MQ, 0>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hbuf, rec_u, phase);
}

// yd[q][n] = down_n · h_q (h quantized per q row: hq [nq][K/4], hd [nq][K/32]).
template <int T, int L, int MQ, int KK> __device__ __forceinline__ void gq_moe_dn_body_u(const int* __restrict__ hq, const float* __restrict__ hd, const int* __restrict__ uq,
                                                       const int* __restrict__ un, const unsigned long long* __restrict__ addr,
                                                       long down_off, long row_bytes, int K, int N, float* __restrict__ yd,
                                                       const int* __restrict__ rec_u, int phase, int u, const unsigned long long* tab)
{
    const int cnt = un[u];
    if (cnt == 0 || addr[u] == 0) return;   // addr 0: the CPU tier's
    if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
    const int n = blockIdx.x * (256 / L) + threadIdx.x / L, sl = threadIdx.x % L;
    const bool live = n < N;
    const unsigned char* row = (const unsigned char*) addr[u] + down_off + (size_t) (live ? n : 0) * row_bytes;
    int qs[MQ];
#pragma unroll
    for (int j = 0; j < MQ; ++j) qs[j] = j < cnt ? uq[u * GQ_MAXQ + j] : 0;
    float acc[MQ] = {0.f};
    constexpr int NI = KK > 0 ? (KK / 32 + L - 1) / L : 1;
    if (live)
#pragma unroll
        for (int it = 0; it < (KK > 0 ? NI : (K / 32 + L - 1) / L); ++it)
        {
            const int sb = sl + it * L;
            if (sb >= K / 32) break;
            int w[8];
            float s0, s1;
            wunit32m<T>(row, sb, w, s0, s1, tab);
#pragma unroll
            for (int j = 0; j < MQ; ++j)
            {
                if (j >= cnt) break;
                dot32(w, hq + (size_t) qs[j] * (K / 4) + 8 * sb, s0, s1, hd[(size_t) qs[j] * (K / 32) + sb], acc[j]);
            }
        }
#pragma unroll
    for (int j = 0; j < MQ; ++j)
    {
        if (j >= cnt) break;
        const float v = group_sum<L>(acc[j]);
        if (live && sl == 0) yd[(size_t) qs[j] * N + n] = v;
    }
}
template <int T, int L, int MQ, int KK> __device__ __forceinline__ void gq_moe_dn_body(const int* __restrict__ hq, const float* __restrict__ hd, const int* __restrict__ uq,
                                                       const int* __restrict__ un, const unsigned long long* __restrict__ addr,
                                                       long down_off, long row_bytes, int K, int N, float* __restrict__ yd,
                                                       const int* __restrict__ rec_u, int phase)
{
    __shared__ unsigned long long tab[GqTab<T>::words];
    if (phase >= 16)
    {
        if constexpr (GqTab<T>::words > 1) { gq_tab_load<T>(tab); __syncthreads(); }
        for (int u_ = blockIdx.y; u_ < (phase >> 4); u_ += gridDim.y)
            gq_moe_dn_body_u<T, L, MQ, KK>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, 1, u_, tab);
    }
    else
    {
        const int u = blockIdx.y;
        const int cnt = un[u];
        if (cnt == 0 || addr[u] == 0) return;
        if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
        if constexpr (GqTab<T>::words > 1) { gq_tab_load<T>(tab); __syncthreads(); }
        gq_moe_dn_body_u<T, L, MQ, KK>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, phase, u, tab);
    }
}
template <int T, int MQ> __device__ void gq_moe_dn_t(const int* __restrict__ hq, const float* __restrict__ hd, const int* __restrict__ uq,
                                             const int* __restrict__ un, const unsigned long long* __restrict__ addr,
                                             long down_off, long row_bytes, int K, int N, float* __restrict__ yd,
                                             const int* __restrict__ rec_u, int phase)
{
    // the expert intermediate size (640) specialized (4 lanes per row measured ~3 % faster but changed engine KL while
    // matching the reference in isolation — unexplained, cuda L-133; 8 lanes kept)
    if (K == 640) gq_moe_dn_body<T, 8, MQ, 640>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, phase);
    else if (gq_lanes(K) == 16) gq_moe_dn_body<T, 16, MQ, 0>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, phase);
    else gq_moe_dn_body<T, 8, MQ, 0>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, phase);
}

// G.S (Strata's native_gu_swiglu design): gate / up, SwiGLU and the int8 quantization of h in one launch. 512 threads
// = 32 row groups of 16 lanes = 32 consecutive hidden columns of one unique expert: exactly one 32-value quantization
// block of each of its rows q, so the block quantizes h itself (gq_quant's arithmetic) and writes hq [q][N/4] /
// hd [q][N/32] for the down kernel — no f32 h round trip, no separate quantize launch per phase.
template <int T, int MQ, bool G = false> __device__ __forceinline__ void gq_moe_guq_body_u(const int* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ uq,
                                                         const int* __restrict__ un, const unsigned long long* __restrict__ addr, int nr,
                                                         long gate_bytes, long row_bytes, int K, int N, int* __restrict__ hq,
                                                         float* __restrict__ hd, const int* __restrict__ rec_u, int phase, int u,
                                                         const unsigned long long* tab, float (*sh)[32])
{
    constexpr int L = 16, KK = 2560;
    const int cnt = un[u];
    if (cnt == 0 || rec_u[u] == -2) return;
    if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
    const int g = threadIdx.x / L, sl = threadIdx.x % L;
    const int n = blockIdx.x * 32 + g;
    const unsigned char* base = (const unsigned char*) addr[u];
    const unsigned char* grow = base + (size_t) n * row_bytes;
    const unsigned char* urow = grow + gate_bytes;
    int qs[MQ];
#pragma unroll
    for (int j = 0; j < MQ; ++j) qs[j] = j < cnt ? uq[u * GQ_MAXQ + j] / nr : 0;
    float gs[MQ] = {0.f}, us[MQ] = {0.f};
    constexpr int NI = KK / 32 / L;
#pragma unroll
    for (int it = 0; it < NI; ++it)
    {
        const int sb = sl + it * L;
        if constexpr (T == GT_IQ2_S)
        {
            // IQ2_S: gate and up decoded back to back (more 8-byte codebook loads in flight; reusing one weight array
            // was 9 % slower here, ncu clock-locked, cuda L-232); the other types reuse it (fewer registers)
            int wg[8], wu[8];
            float g0, g1, u0, u1;
            wunit32m<T, G>(grow, sb, wg, g0, g1, tab);
            wunit32m<T, G>(urow, sb, wu, u0, u1, tab);
#pragma unroll
            for (int j = 0; j < MQ; ++j)
            {
                if (j >= cnt) break;
                const int* xr = xq + (size_t) qs[j] * (KK / 4) + 8 * sb;
                const float dx = xd[(size_t) qs[j] * (KK / 32) + sb];
                dot32(wg, xr, g0, g1, dx, gs[j]);
                dot32(wu, xr, u0, u1, dx, us[j]);
            }
        }
        else
        {
            int w[8];
            float s0, s1;
            wunit32m<T, G>(grow, sb, w, s0, s1, tab);
#pragma unroll
            for (int j = 0; j < MQ; ++j)
            {
                if (j >= cnt) break;
                dot32(w, xq + (size_t) qs[j] * (KK / 4) + 8 * sb, s0, s1, xd[(size_t) qs[j] * (KK / 32) + sb], gs[j]);
            }
            wunit32m<T, G>(urow, sb, w, s0, s1, tab);
#pragma unroll
            for (int j = 0; j < MQ; ++j)
            {
                if (j >= cnt) break;
                dot32(w, xq + (size_t) qs[j] * (KK / 4) + 8 * sb, s0, s1, xd[(size_t) qs[j] * (KK / 32) + sb], us[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < MQ; ++j)
    {
        if (j >= cnt) break;
        const float a = group_sum<L>(gs[j]), b = group_sum<L>(us[j]);
        if (sl == 0) sh[j][g] = a / (1.f + __expf(-a)) * b;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < cnt && warp < MQ)
    {
        const float v = sh[warp][lane];
        float m = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        const float d = m / 127.f;
        const int q = d > 0.f ? __float2int_rn(v / d) : 0;
        unsigned w = (unsigned) (q & 0xff) << (8 * (lane & 3));
        w |= __shfl_xor_sync(0xffffffff, w, 1);
        w |= __shfl_xor_sync(0xffffffff, w, 2);
        const size_t row = (size_t) uq[u * GQ_MAXQ + warp];
        if ((lane & 3) == 0) hq[row * (N / 4) + blockIdx.x * 8 + lane / 4] = (int) w;
        if (lane == 0) hd[row * (N / 32) + blockIdx.x] = d;
    }
}
template <int T, int MQ, bool G = false> __device__ __forceinline__ void gq_moe_guq_body(const int* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ uq,
                                                         const int* __restrict__ un, const unsigned long long* __restrict__ addr, int nr,
                                                         long gate_bytes, long row_bytes, int K, int N, int* __restrict__ hq,
                                                         float* __restrict__ hd, const int* __restrict__ rec_u, int phase)
{
    __shared__ unsigned long long tab[GqTab<T>::words];
    __shared__ float sh[MQ][32];
    if (phase >= 16)
    {
        if constexpr (!G && GqTab<T>::words > 1) { gq_tab_load<T>(tab); __syncthreads(); }
        for (int u_ = blockIdx.y; u_ < (phase >> 4); u_ += gridDim.y)
        {
            gq_moe_guq_body_u<T, MQ, G>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hq, hd, rec_u, 1, u_, tab, sh);
            __syncthreads();
        }
    }
    else
    {
        const int u = blockIdx.y;
        const int cnt = un[u];
        if (cnt == 0 || rec_u[u] == -2) return;
        if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
        if constexpr (!G && GqTab<T>::words > 1) { gq_tab_load<T>(tab); __syncthreads(); }
        gq_moe_guq_body_u<T, MQ, G>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hq, hd, rec_u, phase, u, tab, sh);
    }
}
#define GQ_GUQ_KERNEL(NAME, T, MQ)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(512) gq_moe_guq_##NAME##_##MQ(const int* xq, const float* xd, const int* uq,     \
                                                const int* un, const unsigned long long* addr, int nr, long gate_bytes,         \
                                                long row_bytes, int K, int N, int* hq, float* hd, const int* rec_u, int phase)  \
    { gq_moe_guq_body<T, MQ>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hq, hd, rec_u, phase); }
// ncu 2026-11-16: 52 registers x 512 threads = 2 blocks per SM (67 % occupancy), 1.22 waves, 21-53 % of DRAM bandwidth.
// The _lb3 twins cap registers so 3 blocks fit per SM (BESPOKE_GQ_LB3=1).
#define GQ_GUQ_KERNEL3(NAME, T, MQ)                                                                                                 \
    extern "C" __global__ void __launch_bounds__(512, 3) gq_moe_guq_##NAME##_##MQ##_lb3(const int* xq, const float* xd, const int* uq, \
                                                const int* un, const unsigned long long* addr, int nr, long gate_bytes,         \
                                                long row_bytes, int K, int N, int* hq, float* hd, const int* rec_u, int phase)  \
    { gq_moe_guq_body<T, MQ>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hq, hd, rec_u, phase); }
#define GQ_GUQ_KERNELS(NAME, T) GQ_GUQ_KERNEL(NAME, T, 1) GQ_GUQ_KERNEL(NAME, T, 2) GQ_GUQ_KERNEL(NAME, T, 4) GQ_GUQ_KERNEL(NAME, T, 8) \
    GQ_GUQ_KERNEL3(NAME, T, 1) GQ_GUQ_KERNEL3(NAME, T, 2) GQ_GUQ_KERNEL3(NAME, T, 4) GQ_GUQ_KERNEL3(NAME, T, 8)
GQ_GUQ_KERNELS(iq2_s, GT_IQ2_S)
GQ_GUQ_KERNELS(iq3_xxs, GT_IQ3_XXS)
// IQ3_XXS gate / up with the tables in global memory (BESPOKE_GQ_IQ3_GLOBAL=1), plain and register-capped
#define GQ_GUQ_KERNEL_G(MQ, LB, SFX)                                                                                                \
    extern "C" __global__ void __launch_bounds__(512, LB) gq_moe_guq_iq3_xxs_##MQ##SFX(const int* xq, const float* xd, const int* uq, \
                                                const int* un, const unsigned long long* addr, int nr, long gate_bytes,         \
                                                long row_bytes, int K, int N, int* hq, float* hd, const int* rec_u, int phase)  \
    { gq_moe_guq_body<GT_IQ3_XXS, MQ, true>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hq, hd, rec_u, phase); }
GQ_GUQ_KERNEL_G(1, 1, _g) GQ_GUQ_KERNEL_G(2, 1, _g) GQ_GUQ_KERNEL_G(4, 1, _g) GQ_GUQ_KERNEL_G(8, 1, _g)
GQ_GUQ_KERNEL_G(1, 3, _lb3_g) GQ_GUQ_KERNEL_G(2, 3, _lb3_g)
GQ_GUQ_KERNELS(iq4_xs, GT_IQ4_XS)
GQ_GUQ_KERNELS(iq4_nl, GT_IQ4_NL)
GQ_GUQ_KERNELS(q2_0, GT_Q2_0)

#define GQ_MOE_KERNELS_MQ(NAME, T, MQ)                                                                                            \
    extern "C" __global__ void __launch_bounds__(256) gq_moe_gu_##NAME##_##MQ(const int* xq, const float* xd, const int* uq,     \
                                                const int* un, const unsigned long long* addr, int nr, long gate_bytes,         \
                                                long row_bytes, int K, int N, float* hbuf, const int* rec_u, int phase)         \
    { gq_moe_gu_t<T, MQ>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hbuf, rec_u, phase); }                          \
    extern "C" __global__ void __launch_bounds__(256) gq_moe_dn_##NAME##_##MQ(const int* hq, const float* hd, const int* uq,     \
                                                const int* un, const unsigned long long* addr, long down_off, long row_bytes,   \
                                                int K, int N, float* yd, const int* rec_u, int phase)                             \
    { gq_moe_dn_t<T, MQ>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, phase); }
#define GQ_MOE_KERNELS(NAME, T) GQ_MOE_KERNELS_MQ(NAME, T, 1) GQ_MOE_KERNELS_MQ(NAME, T, 2) GQ_MOE_KERNELS_MQ(NAME, T, 4) GQ_MOE_KERNELS_MQ(NAME, T, 8)

GQ_MOE_KERNELS(q8_0, GT_Q8_0)
GQ_MOE_KERNELS(q2_0, GT_Q2_0)
GQ_MOE_KERNELS(q6_k, GT_Q6_K)
GQ_MOE_KERNELS(iq2_s, GT_IQ2_S)
GQ_MOE_KERNELS(iq3_xxs, GT_IQ3_XXS)
GQ_MOE_KERNELS(iq4_nl, GT_IQ4_NL)
GQ_MOE_KERNELS(iq4_xs, GT_IQ4_XS)
// G.S1: down addresses of an oversized layer's experts, static in VRAM (expert e at base + e · bytes); 0 where the
// expert is the CPU tier's (addr 0) or the slot is unused.
extern "C" __global__ void gq_dn_static(const int* __restrict__ ue, const unsigned long long* __restrict__ addr, int nq,
                                        unsigned long long base, long bytes, unsigned long long* __restrict__ out)
{
    for (int u = threadIdx.x; u < nq; u += blockDim.x)
        out[u] = (ue[u] >= 0 && addr[u] != 0) ? base + (unsigned long long) ue[u] * bytes : 0ull;
}


// G.S: gq_uniq + gq_plan in one launch. Parallel: each q loads its expert id and residency; serial (thread 0, shared
// memory only): dedup into unique experts and assign each (cache / CPU / staging / zero-copy) in order (deterministic);
// parallel: addresses and records. nq <= 80.
extern "C" __global__ void gq_uplan(const int* __restrict__ idx, int nq, const int* __restrict__ resid,
                                    const unsigned long long* __restrict__ slot_tab, const unsigned long long* __restrict__ stage_tab,
                                    int* __restrict__ stage_ctr, int n_stage, unsigned long long store,
                                    const unsigned long long* __restrict__ range_off, int l, int n_exp, int* __restrict__ ue,
                                    int* __restrict__ uq, int* __restrict__ un, unsigned long long* __restrict__ addr,
                                    int* __restrict__ rec_u, int* __restrict__ rec, int cpu_cap, int pcie_num, const volatile unsigned* ab, int pcie_num_b)
{
    // in-run A/B (BESPOKE_PCIE_FRAC_B): arm 1 plans with the other PCIe share
    if (ab && *ab == 1u) pcie_num = pcie_num_b;
    __shared__ int se[80], sres[80], su[80], sn[80], sq[80 * GQ_MAXQ], smode[80];
    __shared__ int U;
    const int tid = threadIdx.x;
    if (tid < nq) { const int e = idx[tid]; se[tid] = e; sres[tid] = resid[l * n_exp + e]; }
    __syncthreads();
    if (tid == 0)
    {
        int nu = 0;
        for (int q = 0; q < nq; ++q)
        {
            int u = 0;
            while (u < nu && su[u] != se[q]) ++u;
            if (u == nu) { su[nu] = se[q]; sn[nu] = 0; smode[nu] = sres[q]; ++nu; }   // smode: slot (>= 0) or -1
            if (sn[u] < GQ_MAXQ) sq[u * GQ_MAXQ + sn[u]++] = q;
        }
        int ncpu = 0, st = *stage_ctr;
        for (int u = 0; u < nu; ++u)
        {
            if (smode[u] >= 0) continue;                                   // cache slot
            if (ncpu < cpu_cap) { ++ncpu; smode[u] = -2; continue; }       // CPU tier
            if (st < n_stage) { smode[u] = -1000 - st; ++st; continue; }   // staging slot st
            smode[u] = -1;                                                 // zero-copy
        }
        *stage_ctr = st;
        U = nu;
    }
    __syncthreads();
    if (tid < nq)
    {
        rec[tid] = -1;
        const int u = tid;
        if (u >= U) { ue[u] = -1; un[u] = 0; rec_u[u] = -1; addr[u] = 0; }
        else
        {
            const int m = smode[u], e = su[u];
            ue[u] = e;
            un[u] = sn[u];
            for (int j = 0; j < sn[u]; ++j) uq[u * GQ_MAXQ + j] = sq[u * GQ_MAXQ + j];
            if (m >= 0) { addr[u] = slot_tab[m]; rec_u[u] = -1; }
            else if (m == -2) { addr[u] = 0; rec_u[u] = -2; }
            else if (m <= -1000) { addr[u] = stage_tab[-1000 - m]; rec_u[u] = -1000 - m; }
            else { addr[u] = store + range_off[(size_t) l * n_exp + e]; rec_u[u] = -1; }
        }
    }
    __syncthreads();
    // staging records per q (for the cache's relabel admission)
    if (tid < nq)
    {
        const int u = tid;
        if (u < U && smode[u] <= -1000)
            for (int j = 0; j < sn[u]; ++j) rec[sq[u * GQ_MAXQ + j]] = -1000 - smode[u];
    }
}

// ------------------------------------------------------------------------------------------------ grouped expert GEMM
// G.S3 P1 (Strata's grouped expert GEMM design): one launch per layer and projection over every used expert's rows.
// Work item = (expert weight matrix base, first gathered row, rows <= 64). Block: 64 output rows × 64 tokens, 128
// threads; per 64-wide K step the 64 × 64 weight tile is decoded from the quantized blob into shared memory as f16 (one
// 32-value unit per thread, the gq unpackers: int8 × scale), x rows staged as f16, mma.m16n8k16 with f32 accumulation.
// y[(row0 + t) · N + n] for t < rows; N % 64 == 0, K % 64 == 0.
struct GgWork
{
    unsigned long long w;
    int row0, rows;
};
__device__ __forceinline__ void gg_mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// bf16 operands (WORKPLAN Q2: the exact router / gate weights on the fast GEMM path).
__device__ __forceinline__ void gg_mma16816_bf(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int T, typename XT = float> __device__ void gg_moe_gemm_body(const GgWork* __restrict__ work, const XT* __restrict__ x, float* __restrict__ y,
                                                  int N, int K, long row_bytes, const int* __restrict__ gidx = nullptr)
{
    __shared__ __align__(16) half sX[64][64 + 8];
    __shared__ __align__(16) half sW[64][64 + 8];
    __shared__ unsigned long long tab[GqTab<T>::words];
    gq_tab_load<T>(tab);
    const GgWork wk = work[blockIdx.y];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane & 3, gid = lane >> 2;
    const int n0 = blockIdx.x * 64;
    const unsigned char* W = (const unsigned char*) wk.w;
    __shared__ int srow[64];
    if (threadIdx.x < 64) srow[threadIdx.x] = threadIdx.x < wk.rows ? (gidx ? gidx[wk.row0 + threadIdx.x] : wk.row0 + threadIdx.x) : 0;
    const int rr = threadIdx.x >> 1, hh = threadIdx.x & 1;   // this thread's weight unit: row rr, half hh of the K step
    const unsigned char* wrow = W + (size_t) (n0 + rr) * row_bytes;
    float c[8][4];
#pragma unroll
    for (int g = 0; g < 8; ++g) c[g][0] = c[g][1] = c[g][2] = c[g][3] = 0.f;
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += 64)
    {
        {
            int w8[8];
            float s0, s1;
            wunit32m<T>(wrow, (k0 >> 5) + hh, w8, s0, s1, tab);
            half2* dst = (half2*) &sW[rr][hh * 32];
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const float s = i < 4 ? s0 : s1;
                dst[2 * i] = __floats2half2_rn(s * (float) (signed char) (w8[i]), s * (float) (signed char) (w8[i] >> 8));
                dst[2 * i + 1] = __floats2half2_rn(s * (float) (signed char) (w8[i] >> 16), s * (float) (signed char) (w8[i] >> 24));
            }
        }
        for (int i = threadIdx.x; i < 64 * 16; i += blockDim.x)
        {
            const int r = i / 16, cc = (i % 16) * 4;
            if constexpr (sizeof(XT) == 2)
                *(uint2*) &sX[r][cc] = r < wk.rows ? *(const uint2*) (x + (size_t) srow[r] * K + k0 + cc) : make_uint2(0u, 0u);
            else
            {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < wk.rows) v = *(const float4*) (x + (size_t) srow[r] * K + k0 + cc);
                *(half2*) &sX[r][cc] = __floats2half2_rn(v.x, v.y);
                *(half2*) &sX[r][cc + 2] = __floats2half2_rn(v.z, v.w);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            const half* wa = &sW[warp * 16 + gid][kk * 16];
            const half* wb = &sW[warp * 16 + gid + 8][kk * 16];
            const uint32_t a0 = *(const uint32_t*) (wa + 2 * q), a1 = *(const uint32_t*) (wb + 2 * q);
            const uint32_t a2 = *(const uint32_t*) (wa + 8 + 2 * q), a3 = *(const uint32_t*) (wb + 8 + 2 * q);
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const half* xs = &sX[g * 8 + gid][kk * 16];
                gg_mma16816(c[g], a0, a1, a2, a3, *(const uint32_t*) (xs + 2 * q), *(const uint32_t*) (xs + 8 + 2 * q));
            }
        }
        __syncthreads();
    }
    const int r0 = n0 + warp * 16 + gid, r1 = r0 + 8;
    float* yw = y + (size_t) wk.row0 * N;
#pragma unroll
    for (int g = 0; g < 8; ++g)
    {
        const int t0 = g * 8 + 2 * q;
        if (t0 < wk.rows) { yw[(size_t) t0 * N + r0] = c[g][0]; yw[(size_t) t0 * N + r1] = c[g][2]; }
        if (t0 + 1 < wk.rows) { yw[(size_t) (t0 + 1) * N + r0] = c[g][1]; yw[(size_t) (t0 + 1) * N + r1] = c[g][3]; }
    }
}
#define GG_MOE_GEMM(NAME, T)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(128) gg_moe_gemm_##NAME(const GgWork* work, const float* x, float* y, int N,   \
                                                                          int K, long row_bytes)                                  \
    { gg_moe_gemm_body<T>(work, x, y, N, K, row_bytes); }
GG_MOE_GEMM(iq2_s, GT_IQ2_S)
GG_MOE_GEMM(iq3_xxs, GT_IQ3_XXS)
GG_MOE_GEMM(iq4_xs, GT_IQ4_XS)
GG_MOE_GEMM(iq4_nl, GT_IQ4_NL)
GG_MOE_GEMM(q2_0, GT_Q2_0)
GG_MOE_GEMM(q6_k, GT_Q6_K)
GG_MOE_GEMM(q8_0, GT_Q8_0)

// gg_moe_gemm v2 (cuda L-139): 256 threads, tile 64 outputs × 128 tokens, K step 32 double-buffered (the next step's
// weight unit decoded in registers and its x values loaded before this step's mma); work items of up to 128 rows.
// Same products and summation order as gg_moe_gemm (bit-identical); for experts with many rows (prefill chunks).
template <int T> __device__ void gg_moe_gemm2_body(const GgWork* __restrict__ work, const float* __restrict__ x, float* __restrict__ y,
                                                  int N, int K, long row_bytes)
{
    __shared__ __align__(16) half sW[2][64][32 + 8];
    __shared__ __align__(16) half sX[2][128][32 + 8];
    __shared__ unsigned long long tab[GqTab<T>::words];
    gq_tab_load<T>(tab);
    const GgWork wk = work[blockIdx.y];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane & 3, gid = lane >> 2;
    const int n0 = blockIdx.x * 64;
    const int wn = (warp & 3) * 16, wm = (warp >> 2) * 64;
    const unsigned char* W = (const unsigned char*) wk.w;
    const float* xw = x + (size_t) wk.row0 * K;
    const bool dec = threadIdx.x < 64;
    const int rr = threadIdx.x & 63, hh = 0;
    const unsigned char* wrow = W + (size_t) (n0 + rr) * row_bytes;
    float c[8][4];
#pragma unroll
    for (int g = 0; g < 8; ++g) c[g][0] = c[g][1] = c[g][2] = c[g][3] = 0.f;
    int w8[8];
    float s0 = 0.f, s1 = 0.f;
    float4 xv[4];
    __syncthreads();
    auto fetch = [&](int k0) {
        if (dec) wunit32m<T>(wrow, k0 >> 5, w8, s0, s1, tab);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int i = threadIdx.x + j * 256, r = i / 8, cc = (i % 8) * 4;
            xv[j] = r < wk.rows ? *(const float4*) (xw + (size_t) r * K + k0 + cc) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int b) {
        if (dec)
        {
            half2* dst = (half2*) &sW[b][rr][0];
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const float s = i < 4 ? s0 : s1;
                dst[2 * i] = __floats2half2_rn(s * (float) (signed char) (w8[i]), s * (float) (signed char) (w8[i] >> 8));
                dst[2 * i + 1] = __floats2half2_rn(s * (float) (signed char) (w8[i] >> 16), s * (float) (signed char) (w8[i] >> 24));
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int i = threadIdx.x + j * 256, r = i / 8, cc = (i % 8) * 4;
            *(half2*) &sX[b][r][cc] = __floats2half2_rn(xv[j].x, xv[j].y);
            *(half2*) &sX[b][r][cc + 2] = __floats2half2_rn(xv[j].z, xv[j].w);
        }
    };
    fetch(0);
    store(0);
    __syncthreads();
    int b = 0;
    for (int k0 = 0; k0 < K; k0 += 32)
    {
        const bool more = k0 + 32 < K;
        if (more) fetch(k0 + 32);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
        {
            const half* wa = &sW[b][wn + gid][kk * 16];
            const half* wb = &sW[b][wn + gid + 8][kk * 16];
            const uint32_t a0 = *(const uint32_t*) (wa + 2 * q), a1 = *(const uint32_t*) (wb + 2 * q);
            const uint32_t a2 = *(const uint32_t*) (wa + 8 + 2 * q), a3 = *(const uint32_t*) (wb + 8 + 2 * q);
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const half* xs = &sX[b][wm + g * 8 + gid][kk * 16];
                gg_mma16816(c[g], a0, a1, a2, a3, *(const uint32_t*) (xs + 2 * q), *(const uint32_t*) (xs + 8 + 2 * q));
            }
        }
        if (more) store(b ^ 1);
        __syncthreads();
        b ^= 1;
    }
    const int r0 = n0 + wn + gid, r1 = r0 + 8;
    float* yw = y + (size_t) wk.row0 * N;
#pragma unroll
    for (int g = 0; g < 8; ++g)
    {
        const int t0 = wm + g * 8 + 2 * q;
        if (t0 < wk.rows) { yw[(size_t) t0 * N + r0] = c[g][0]; yw[(size_t) t0 * N + r1] = c[g][2]; }
        if (t0 + 1 < wk.rows) { yw[(size_t) (t0 + 1) * N + r0] = c[g][1]; yw[(size_t) (t0 + 1) * N + r1] = c[g][3]; }
    }
}
#define GG_MOE_GEMM2(NAME, T)                                                                                                    \
    extern "C" __global__ void __launch_bounds__(256) gg_moe_gemm2_##NAME(const GgWork* work, const float* x, float* y, int N,  \
                                                                           int K, long row_bytes)                                 \
    { gg_moe_gemm2_body<T>(work, x, y, N, K, row_bytes); }
GG_MOE_GEMM2(iq2_s, GT_IQ2_S)
GG_MOE_GEMM2(iq3_xxs, GT_IQ3_XXS)
GG_MOE_GEMM2(iq4_xs, GT_IQ4_XS)
GG_MOE_GEMM2(iq4_nl, GT_IQ4_NL)
GG_MOE_GEMM2(q2_0, GT_Q2_0)
GG_MOE_GEMM2(q6_k, GT_Q6_K)
GG_MOE_GEMM2(q8_0, GT_Q8_0)

// out[t] += Σ_j w[widx[j]] · y[row j] over token t's rows in ascending expert order (tok_rows[t * k + j], -1 = none):
// the order of the per-expert scatter-adds (deterministic, independent of the work split).
extern "C" __global__ void gg_combine_tok(const float* __restrict__ y, const int* __restrict__ tok_rows, const int* __restrict__ widx,
                                          const float* __restrict__ w, int t, int k, int h, float* __restrict__ out)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) t * h) return;
    const long tt = i / h, c = i % h;
    float a = out[i];   // earlier chunks' experts (ascending), zeros at first
    for (int j = 0; j < k; ++j)
    {
        const int r = tok_rows[tt * k + j];
        if (r < 0) break;
        a += w[widx[r]] * y[(long) r * h + c];
    }
    out[i] = a;
}

// ------------------------------------------------------------------------------------------------ f16 GEMM (prefill)
// G.S3 P1: y[m][n] = Σ_k x[m][k] · w[n][k] (x tokens f16 [M, K], w weights f16 [N, K], y f32 [M, N] row stride ldy, columns
// from n_off). Tile 128 tokens × 128 outputs × 32 k, 256 threads (warps 2 × 4, warp tile 64 × 32), cp.async double
// buffering, ldmatrix fragments, mma.m16n8k16 f32 accumulation. K % 32 == 0; M, N any (guarded).
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred)
{
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    const int n = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p)
{
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}
extern "C" __global__ void __launch_bounds__(256) gg_hgemm(const half* __restrict__ x, const half* __restrict__ w, float* __restrict__ y,
                                                           int M, int N, int K, int ldy, int n_off)
{
    constexpr int BM = 128, BN = 128, BK = 32, PAD = 8;
    __shared__ __align__(16) half sA[2][BM][BK + PAD];
    __shared__ __align__(16) half sB[2][BN][BK + PAD];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    float c[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    auto load = [&](int b, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 2, cc = (ch & 3) * 8;
            const bool pa = m0 + r < M, pb = n0 + r < N;
            cp_async16(&sA[b][r][cc], x + (size_t) (pa ? m0 + r : 0) * K + k0 + cc, pa);
            cp_async16(&sB[b][r][cc], w + (size_t) (pb ? n0 + r : 0) * K + k0 + cc, pb);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    load(0, 0);
    int b = 0;
    for (int k0 = 0; k0 < K; k0 += BK)
    {
        if (k0 + BK < K) { load(b ^ 1, k0 + BK); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16)
        {
            uint32_t a[4][4], bb[2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &sA[b][wm + i * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                ldm_x4(bb[j][0], bb[j][1], bb[j][2], bb[j][3], &sB[b][wn + j * 16 + (lane & 7) + ((lane >> 4) << 3)][kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    gg_mma16816(c[i][j], a[i][0], a[i][1], a[i][2], a[i][3], bb[j >> 1][(j & 1) * 2], bb[j >> 1][(j & 1) * 2 + 1]);
        }
        __syncthreads();
        b ^= 1;
    }
    const int gid = lane >> 2, q = lane & 3;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int r = m0 + wm + i * 16 + gid, cn = n0 + wn + j * 8 + 2 * q;
            if (cn < N)
            {
                if (r < M) { y[(size_t) r * ldy + n_off + cn] = c[i][j][0]; if (cn + 1 < N) y[(size_t) r * ldy + n_off + cn + 1] = c[i][j][1]; }
                if (r + 8 < M) { y[(size_t) (r + 8) * ldy + n_off + cn] = c[i][j][2]; if (cn + 1 < N) y[(size_t) (r + 8) * ldy + n_off + cn + 1] = c[i][j][3]; }
            }
        }
}
// x f32 → f16 (n values)
extern "C" __global__ void gg_f32_to_f16(const float* __restrict__ x, long n, half* __restrict__ y)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

// gg_moe_gemm3 (G.S3 P1, cuda L-140): the grouped expert GEMM on gg_hgemm's structure — tile 128 tokens × 128 outputs × 32
// k, 256 threads (warps 2 × 4, warp tile 64 × 32), ldmatrix fragments; x rows already gathered as f16 and staged by
// cp.async, the weight tile decoded from the quantized blob (threads 0-127: one 32-value unit each) one K step ahead.
// Work items of up to 128 rows; N % 128 == 0, K % 32 == 0. y f32 [row0 + t][N].
template <int T> __device__ void gg_moe_gemm3_body(const GgWork* __restrict__ work, const half* __restrict__ x, float* __restrict__ y,
                                                   int N, int K, long row_bytes, const int* __restrict__ gidx = nullptr)
{
    constexpr int BM = 128, BN = 128, BK = 32, PAD = 8;
    __shared__ __align__(16) half sA[2][BM][BK + PAD];
    __shared__ __align__(16) half sB[2][BN][BK + PAD];
    __shared__ unsigned long long tab[GqTab<T>::words];
    gq_tab_load<T>(tab);
    const GgWork wk = work[blockIdx.y];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * BN;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    // gidx (cuda L-142): x row r of the item is x[gidx[row0 + r]] (rows gathered on the fly from the layer input)
    const unsigned char* wrow = (const unsigned char*) wk.w + (size_t) (n0 + (tid & 127)) * row_bytes;
    const bool dec = tid < 128;
    float c[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    int w8[8];
    float s0 = 0.f, s1 = 0.f;
    auto load_x = [&](int b, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 2, cc = (ch & 3) * 8;
            const bool p = r < wk.rows;
            const int xr = p ? (gidx ? gidx[wk.row0 + r] : wk.row0 + r) : 0;   // L1-cached
            cp_async16(&sA[b][r][cc], x + (size_t) xr * K + k0 + cc, p);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto store_w = [&](int b) {
        if (!dec) return;
        half2* dst = (half2*) &sB[b][tid][0];
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const float s = i < 4 ? s0 : s1;
            dst[2 * i] = __floats2half2_rn(s * (float) (signed char) (w8[i]), s * (float) (signed char) (w8[i] >> 8));
            dst[2 * i + 1] = __floats2half2_rn(s * (float) (signed char) (w8[i] >> 16), s * (float) (signed char) (w8[i] >> 24));
        }
    };
    __syncthreads();   // tab
    load_x(0, 0);
    if (dec) wunit32m<T>(wrow, 0, w8, s0, s1, tab);
    store_w(0);
    int b = 0;
    for (int k0 = 0; k0 < K; k0 += BK)
    {
        const bool more = k0 + BK < K;
        if (more)
        {
            load_x(b ^ 1, k0 + BK);
            if (dec) wunit32m<T>(wrow, (k0 + BK) >> 5, w8, s0, s1, tab);
            asm volatile("cp.async.wait_group 1;\n" ::);
        }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16)
        {
            uint32_t a[4][4], bb[2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &sA[b][wm + i * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                ldm_x4(bb[j][0], bb[j][1], bb[j][2], bb[j][3], &sB[b][wn + j * 16 + (lane & 7) + ((lane >> 4) << 3)][kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    gg_mma16816(c[i][j], a[i][0], a[i][1], a[i][2], a[i][3], bb[j >> 1][(j & 1) * 2], bb[j >> 1][(j & 1) * 2 + 1]);
        }
        if (more) store_w(b ^ 1);
        __syncthreads();
        b ^= 1;
    }
    const int gid = lane >> 2, q = lane & 3;
    float* yw = y + (size_t) wk.row0 * N;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int r = wm + i * 16 + gid, cn = n0 + wn + j * 8 + 2 * q;
            if (r < wk.rows) { yw[(size_t) r * N + cn] = c[i][j][0]; yw[(size_t) r * N + cn + 1] = c[i][j][1]; }
            if (r + 8 < wk.rows) { yw[(size_t) (r + 8) * N + cn] = c[i][j][2]; yw[(size_t) (r + 8) * N + cn + 1] = c[i][j][3]; }
        }
}
#define GG_MOE_GEMMH(NAME, T)                                                                                                    \
    extern "C" __global__ void __launch_bounds__(128) gg_moe_gemmh_##NAME(const GgWork* work, const half* x, float* y, int N,   \
                                                                           int K, long row_bytes)                                 \
    { gg_moe_gemm_body<T, half>(work, x, y, N, K, row_bytes); }
GG_MOE_GEMMH(iq2_s, GT_IQ2_S)
GG_MOE_GEMMH(iq3_xxs, GT_IQ3_XXS)
GG_MOE_GEMMH(iq4_xs, GT_IQ4_XS)
GG_MOE_GEMMH(iq4_nl, GT_IQ4_NL)
GG_MOE_GEMMH(q2_0, GT_Q2_0)
GG_MOE_GEMMH(q6_k, GT_Q6_K)
GG_MOE_GEMMH(q8_0, GT_Q8_0)

#define GG_MOE_GEMMG(NAME, T)                                                                                                    \
    extern "C" __global__ void __launch_bounds__(256) gg_moe_gemm3g_##NAME(const GgWork* work, const half* x, float* y, int N,  \
                                                                            int K, long row_bytes, const int* gidx)               \
    { gg_moe_gemm3_body<T>(work, x, y, N, K, row_bytes, gidx); }                                                                \
    extern "C" __global__ void __launch_bounds__(128) gg_moe_gemmhg_##NAME(const GgWork* work, const half* x, float* y, int N,  \
                                                                            int K, long row_bytes, const int* gidx)               \
    { gg_moe_gemm_body<T, half>(work, x, y, N, K, row_bytes, gidx); }
#define GG_MOE_GEMM3(NAME, T)                                                                                                    \
    extern "C" __global__ void __launch_bounds__(256) gg_moe_gemm3_##NAME(const GgWork* work, const half* x, float* y, int N,   \
                                                                           int K, long row_bytes)                                 \
    { gg_moe_gemm3_body<T>(work, x, y, N, K, row_bytes); }
GG_MOE_GEMM3(iq2_s, GT_IQ2_S)
GG_MOE_GEMM3(iq3_xxs, GT_IQ3_XXS)
GG_MOE_GEMM3(iq4_xs, GT_IQ4_XS)
GG_MOE_GEMM3(iq4_nl, GT_IQ4_NL)
GG_MOE_GEMM3(q2_0, GT_Q2_0)
GG_MOE_GEMM3(q6_k, GT_Q6_K)
GG_MOE_GEMM3(q8_0, GT_Q8_0)

// gathered rows as f16 (gg_gather_rows' f16 twin), and SwiGLU of [gate | up] rows into f16
extern "C" __global__ void gg_gather_rows_h(const float* __restrict__ x, const int* __restrict__ rows, int n, int h, half* __restrict__ out)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) n * h) return;
    out[i] = __float2half_rn(x[(long) rows[i / h] * h + i % h]);
}
// gg_swiglu_gu_h over the rows of a list of work items only (the gate / up items hg8's fused epilogue did not cover):
// block i = item i, the same expression
// (wc: the same items with their rows in the compact f32 gate/up buffer)
extern "C" __global__ void gg_swiglu_items(const GgWork* __restrict__ wc, const GgWork* __restrict__ work, const float* __restrict__ gu,
                                           int inter, half* __restrict__ out)
{
    const GgWork wk = work[blockIdx.x];
    const int rc0 = wc[blockIdx.x].row0;
    for (int rr = threadIdx.y; rr < wk.rows; rr += blockDim.y)
    {
        const long r = wk.row0 + rr;
        const float* gr = gu + (long) (rc0 + rr) * 2 * inter;
        for (int c = threadIdx.x; c < inter; c += blockDim.x)
        {
            const float g = gr[c], u = gr[inter + c];
            out[r * inter + c] = __float2half_rn(g / (1.f + __expf(-g)) * u);
        }
    }
}
extern "C" __global__ void gg_swiglu_gu_h(const float* __restrict__ gu, int n, int inter, half* __restrict__ out)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) n * inter) return;
    const long r = i / inter, c = i % inter;
    const float g = gu[r * 2 * inter + c], u = gu[r * 2 * inter + inter + c];
    out[i] = __float2half_rn(g / (1.f + __expf(-g)) * u);
}

// gg_combine_tok, one 256-thread block per token: its row list and weights read once into shared memory, columns by
// float4; the same additions in the same order (bit-identical). h % 4 == 0.
extern "C" __global__ void __launch_bounds__(256) gg_combine_tok4(const float* __restrict__ y, const int* __restrict__ tok_rows,
                                                                  const int* __restrict__ widx, const float* __restrict__ w, int k, int h,
                                                                  float* __restrict__ out)
{
    __shared__ int sr[16];
    __shared__ float sw[16];
    __shared__ int sn;
    const int t = blockIdx.x;
    if (threadIdx.x == 0)
    {
        int n = 0;
        for (int j = 0; j < k; ++j)
        {
            const int r = tok_rows[(size_t) t * k + j];
            if (r < 0) break;
            sr[n] = r;
            sw[n] = w[widx[r]];
            ++n;
        }
        sn = n;
    }
    __syncthreads();
    const int n = sn;
    for (int c = threadIdx.x * 4; c < h; c += blockDim.x * 4)
    {
        float4 a = *(float4*) (out + (size_t) t * h + c);
        for (int j = 0; j < n; ++j)
        {
            const float4 v = *(const float4*) (y + (size_t) sr[j] * h + c);
            const float ww = sw[j];
            a.x += ww * v.x; a.y += ww * v.y; a.z += ww * v.z; a.w += ww * v.w;
        }
        *(float4*) (out + (size_t) t * h + c) = a;
    }
}

// gg_combine_tok4l (cuda L-147): gg_combine_tok4 over a chunk's touched tokens only — block i adds the rows
// tok_rows[i * k ..] (-1 ends) into token toks[i]. Same additions in the same order (bit-identical); a chunk of the
// grouped MoE touches ~40 % of the pass's tokens, and the full t × k table was built and copied per chunk.
extern "C" __global__ void __launch_bounds__(256) gg_combine_tok4l(const float* __restrict__ y, const int* __restrict__ toks,
                                                                   const int* __restrict__ tok_rows, const int* __restrict__ widx,
                                                                   const float* __restrict__ w, int k, int h, float* __restrict__ out)
{
    __shared__ int sr[16];
    __shared__ float sw[16];
    __shared__ int sn;
    const int t = toks[blockIdx.x];
    if (threadIdx.x == 0)
    {
        int n = 0;
        for (int j = 0; j < k; ++j)
        {
            const int r = tok_rows[(size_t) blockIdx.x * k + j];
            if (r < 0) break;
            sr[n] = r;
            sw[n] = w[widx[r]];
            ++n;
        }
        sn = n;
    }
    __syncthreads();
    const int n = sn;
    for (int c = threadIdx.x * 4; c < h; c += blockDim.x * 4)
    {
        float4 a = *(float4*) (out + (size_t) t * h + c);
        for (int j = 0; j < n; ++j)
        {
            const float4 v = *(const float4*) (y + (size_t) sr[j] * h + c);
            const float ww = sw[j];
            a.x += ww * v.x; a.y += ww * v.y; a.z += ww * v.z; a.w += ww * v.w;
        }
        *(float4*) (out + (size_t) t * h + c) = a;
    }
}

// gg_hgemm2 (cuda L-140): as gg_hgemm with 128 tokens × 256 outputs × 32 k tiles, 3-stage cp.async pipeline in dynamic
// shared memory (3 × (128 + 256) × 40 halves = 92,160 bytes), 8 warps of 64 × 64. Same arguments.
extern "C" __global__ void __launch_bounds__(256) gg_hgemm2(const half* __restrict__ x, const half* __restrict__ w, float* __restrict__ y,
                                                            int M, int N, int K, int ldy, int n_off)
{
    constexpr int BM = 128, BN = 256, BK = 32, LD = BK + 8, ST = 3;
    extern __shared__ __align__(16) half smem[];
    half* sA = smem;                       // [ST][BM][LD]
    half* sB = smem + ST * BM * LD;        // [ST][BN][LD]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 64;
    float c[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    auto load = [&](int st, int k0) {
        half* a = sA + st * BM * LD;
        half* b = sB + st * BN * LD;
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 2, cc = (ch & 3) * 8;
            const bool p = m0 + r < M && k0 < K;
            cp_async16(a + r * LD + cc, x + (size_t) (p ? m0 + r : 0) * K + (k0 < K ? k0 : 0) + cc, p);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 2, cc = (ch & 3) * 8;
            const bool p = n0 + r < N && k0 < K;
            cp_async16(b + r * LD + cc, w + (size_t) (p ? n0 + r : 0) * K + (k0 < K ? k0 : 0) + cc, p);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int nk = K / BK;
    load(0, 0);
    load(1, BK);
    for (int kt = 0; kt < nk; ++kt)
    {
        load((kt + 2) % ST, (kt + 2) * BK);   // past the end: an empty (predicated-off) group keeps the count
        asm volatile("cp.async.wait_group 2;\n" ::);
        __syncthreads();
        const half* a = sA + (kt % ST) * BM * LD;
        const half* b = sB + (kt % ST) * BN * LD;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16)
        {
            uint32_t af[4][4], bf[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldm_x4(af[i][0], af[i][1], af[i][2], af[i][3], a + (wm + i * 16 + (lane & 15)) * LD + kk + (lane >> 4) * 8);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                ldm_x4(bf[j][0], bf[j][1], bf[j][2], bf[j][3], b + (wn + j * 16 + (lane & 7) + ((lane >> 4) << 3)) * LD + kk + ((lane >> 3) & 1) * 8);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    gg_mma16816(c[i][j], af[i][0], af[i][1], af[i][2], af[i][3], bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
        }
        __syncthreads();
    }
    const int gid = lane >> 2, q = lane & 3;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int r = m0 + wm + i * 16 + gid, cn = n0 + wn + j * 8 + 2 * q;
            if (cn < N)
            {
                if (r < M) { y[(size_t) r * ldy + n_off + cn] = c[i][j][0]; if (cn + 1 < N) y[(size_t) r * ldy + n_off + cn + 1] = c[i][j][1]; }
                if (r + 8 < M) { y[(size_t) (r + 8) * ldy + n_off + cn] = c[i][j][2]; if (cn + 1 < N) y[(size_t) (r + 8) * ldy + n_off + cn + 1] = c[i][j][3]; }
            }
        }
}

// gg_hgemm2f: gg_hgemm2 with f32 activations — the x tile is read as float4 into registers one stage ahead, converted
// and stored to shared memory (no separate f32 → f16 pass); weights keep the cp.async pipeline. Same arithmetic.
__device__ __forceinline__ void hgemm2f_body(const float* __restrict__ x, const half* __restrict__ w, float* __restrict__ y,
                                             int M, int N, int K, int ldy, int n_off, int m0, int n0)
{
    constexpr int BM = 128, BN = 256, BK = 32, LD = BK + 8, ST = 3;
    extern __shared__ __align__(16) half smem[];
    half* sA = smem;
    half* sB = smem + ST * BM * LD;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 64;
    float c[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    float4 xr[4];
    auto fetch_x = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 3, cc = (ch & 7) * 4;
            xr[i] = (m0 + r < M && k0 < K) ? *(const float4*) (x + (size_t) (m0 + r) * K + k0 + cc) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store_x = [&](int st) {
        half* a = sA + st * BM * LD;
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 3, cc = (ch & 7) * 4;
            *(half2*) (a + r * LD + cc) = __floats2half2_rn(xr[i].x, xr[i].y);
            *(half2*) (a + r * LD + cc + 2) = __floats2half2_rn(xr[i].z, xr[i].w);
        }
    };
    auto load_w = [&](int st, int k0) {
        half* b = sB + st * BN * LD;
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 2, cc = (ch & 3) * 8;
            const bool p = n0 + r < N && k0 < K;
            cp_async16(b + r * LD + cc, w + (size_t) (p ? n0 + r : 0) * K + (k0 < K ? k0 : 0) + cc, p);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int nk = K / BK;
    fetch_x(0); store_x(0);
    load_w(0, 0);
    load_w(1, BK);
    fetch_x(BK);
    for (int kt = 0; kt < nk; ++kt)
    {
        store_x((kt + 1) % ST);               // x of step kt + 1 (fetched last iteration)
        load_w((kt + 2) % ST, (kt + 2) * BK);
        fetch_x((kt + 2) * BK);               // in flight during this step's mma
        asm volatile("cp.async.wait_group 2;\n" ::);
        __syncthreads();
        const half* a = sA + (kt % ST) * BM * LD;
        const half* b = sB + (kt % ST) * BN * LD;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16)
        {
            uint32_t af[4][4], bf[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldm_x4(af[i][0], af[i][1], af[i][2], af[i][3], a + (wm + i * 16 + (lane & 15)) * LD + kk + (lane >> 4) * 8);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                ldm_x4(bf[j][0], bf[j][1], bf[j][2], bf[j][3], b + (wn + j * 16 + (lane & 7) + ((lane >> 4) << 3)) * LD + kk + ((lane >> 3) & 1) * 8);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    gg_mma16816(c[i][j], af[i][0], af[i][1], af[i][2], af[i][3], bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
        }
        __syncthreads();
    }
    const int gid = lane >> 2, q = lane & 3;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int r = m0 + wm + i * 16 + gid, cn = n0 + wn + j * 8 + 2 * q;
            if (cn < N)
            {
                if (r < M) { y[(size_t) r * ldy + n_off + cn] = c[i][j][0]; if (cn + 1 < N) y[(size_t) r * ldy + n_off + cn + 1] = c[i][j][1]; }
                if (r + 8 < M) { y[(size_t) (r + 8) * ldy + n_off + cn] = c[i][j][2]; if (cn + 1 < N) y[(size_t) (r + 8) * ldy + n_off + cn + 1] = c[i][j][3]; }
            }
        }
}

extern "C" __global__ void __launch_bounds__(256) gg_hgemm2f(const float* __restrict__ x, const half* __restrict__ w, float* __restrict__ y,
                                                             int M, int N, int K, int ldy, int n_off)
{
    hgemm2f_body(x, w, y, M, N, K, ldy, n_off, blockIdx.y * 128, blockIdx.x * 256);
}

// gg_hgemm2fm (cuda L-144): gg_hgemm2f over up to 4 weights that share x (e.g. q / k / v / indexer projections): one
// launch, blockIdx.x walks the weights' 256-column tiles in order; each weight writes its own [M, n] output. Per-output
// arithmetic as gg_hgemm2f (bit-identical); narrow weights (k / v: 2 tiles) no longer run alone on a few SMs.
struct HgSeg { const half* w; float* y; int n, tile0; };
struct HgSegs { HgSeg s[4]; int ns; };
extern "C" __global__ void __launch_bounds__(256) gg_hgemm2fm(const float* __restrict__ x, HgSegs sg, int M, int K)
{
    int i = 0;
#pragma unroll
    for (int j = 1; j < 4; ++j) if (j < sg.ns && (int) blockIdx.x >= sg.s[j].tile0) i = j;
    const HgSeg g = sg.s[i];
    hgemm2f_body(x, g.w, g.y, M, g.n, K, g.n, 0, blockIdx.y * 128, ((int) blockIdx.x - g.tile0) * 256);
}

// gg_hgemm4 (cuda L-146): the dense f16 GEMM on cutlass's sm80 256x128_32x3 mainloop (what Strata's prefill runs through
// cuBLAS): tile 128 tokens × 256 weight rows × 32 k, 4 stages, both operands by cp.async (f16 x), shared rows of 64 B
// XOR-swizzled per 16-B chunk (no padding; conflict-free cp.async and ldmatrix), warp fragments double-buffered across
// the k step and the stage barrier, one barrier per k tile, blocks rastered in panels of P weight tiles (L2 reuse: the
// N-fastest grid read every weight tile from DRAM once per wave, 5× cutlass's DRAM bytes). Up to 4 weights sharing x
// (segments; the panel raster runs over their tiles in order). Per output: k ascending in 16s with mma.m16n8k16 —
// gg_hgemm2f's arithmetic (bit-identical). Sustained at the 280 W cap: 84-91 TF (gg_hgemm2f 56-72, cuBLAS 92-97).
// Dynamic smem 98,304 bytes; K % 32 == 0.
struct Hg4Seg { const half* w; float* y; int n, tile0, ldy, n_off; };
struct Hg4Segs { Hg4Seg s[4]; int ns; };
__device__ __forceinline__ int hg4_sw(int r, int c) { return r * 32 + ((c ^ ((r >> 1) & 3)) << 3); }
// hg5 (cuda L-162): CUTLASS's iterator features on this mainloop — per-thread precomputed smem / global offsets (the
// k = 16 fragment offset is the k = 0 one XOR 16), the next stage's cp.async issued in two halves across the two warp
// MMA steps (copy_tiles_and_advance), float2 epilogue stores. Same per-output arithmetic as before (bit-identical).
extern "C" __global__ void __launch_bounds__(256) gg_hgemm4(const half* __restrict__ x, Hg4Segs sg, int M, int K, int TN, int P)
{
    constexpr int BM = 128, BN = 256, BK = 32, ST = 4;
    extern __shared__ __align__(128) half smem[];
    half* sA = smem;
    half* sB = smem + ST * BM * BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tm = (M + BM - 1) / BM;
    const int b = blockIdx.x, per = P * tm, panel = b / per, rr = b % per, pw = min(P, TN - panel * P);
    const int m0 = (rr / pw) * BM, ntg = panel * P + rr % pw;
    int si = 0;
#pragma unroll
    for (int j = 1; j < 4; ++j) if (j < sg.ns && ntg >= sg.s[j].tile0) si = j;
    const half* __restrict__ w = sg.s[0].w;
    float* __restrict__ y = sg.s[0].y;
    int N = sg.s[0].n, tile0 = 0, ldy = sg.s[0].ldy, n_off = sg.s[0].n_off;
#pragma unroll
    for (int j = 1; j < 4; ++j)
        if (j == si) { w = sg.s[j].w; y = sg.s[j].y; N = sg.s[j].n; tile0 = sg.s[j].tile0; ldy = sg.s[j].ldy; n_off = sg.s[j].n_off; }
    const int n0 = (ntg - tile0) * BN;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 64;
    // copy iterators: A 2 chunks, B 4 chunks per thread; fixed smem offsets, global pointers advanced by BK
    const half* ga[2]; int da[2]; bool pa[2];
    const half* gb[4]; int db[4]; bool pb[4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        const int ch = tid + i * 256, r = ch >> 2, cc = ch & 3;
        pa[i] = m0 + r < M; da[i] = hg4_sw(r, cc); ga[i] = x + (size_t) (pa[i] ? m0 + r : 0) * K + cc * 8;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const int ch = tid + i * 256, r = ch >> 2, cc = ch & 3;
        pb[i] = n0 + r < N; db[i] = hg4_sw(r, cc); gb[i] = w + (size_t) (pb[i] ? n0 + r : 0) * K + cc * 8;
    }
    // fragment iterators: k = 0 offsets; k = 16 is offset ^ 16
    int fa[4], fb[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) fa[i] = hg4_sw(wm + i * 16 + (lane & 15), lane >> 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) fb[j] = hg4_sw(wn + j * 16 + (lane & 7) + ((lane >> 4) << 3), (lane >> 3) & 1);
    float c[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    auto copy_a = [&](int st, int kt) { half* a = sA + st * BM * BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) cp_async16(a + da[i], ga[i] + kt * BK, pa[i]); };
    auto copy_b = [&](int st, int kt, int i0, int i1) { half* bb = sB + st * BN * BK;
#pragma unroll
        for (int i = 0; i < 4; ++i) if (i >= i0 && i < i1) cp_async16(bb + db[i], gb[i] + kt * BK, pb[i]); };
    uint32_t af[2][4][4], bf[2][4][4];
    auto ldfrag = [&](int buf, int st, int kx) {
        const half* a = sA + st * BM * BK;
        const half* bb = sB + st * BN * BK;
#pragma unroll
        for (int i = 0; i < 4; ++i) ldm_x4(af[buf][i][0], af[buf][i][1], af[buf][i][2], af[buf][i][3], a + (fa[i] ^ kx));
#pragma unroll
        for (int j = 0; j < 4; ++j) ldm_x4(bf[buf][j][0], bf[buf][j][1], bf[buf][j][2], bf[buf][j][3], bb + (fb[j] ^ kx));
    };
    auto mma = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                gg_mma16816(c[i][j], af[buf][i][0], af[buf][i][1], af[buf][i][2], af[buf][i][3], bf[buf][j >> 1][(j & 1) * 2], bf[buf][j >> 1][(j & 1) * 2 + 1]);
    };
    const int nk = K / BK;
#pragma unroll
    for (int s = 0; s < ST - 1; ++s)
    {
        if (s < nk) { copy_a(s, s); copy_b(s, s, 0, 4); }
        asm volatile("cp.async.commit_group;\n" ::);
    }
    asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2));
    __syncthreads();
    ldfrag(0, 0, 0);
    for (int kt = 0; kt < nk; ++kt)
    {
        const int st = kt % ST, kn = kt + ST - 1, sn = kn % ST;
        const bool more = kn < nk;
        ldfrag(1, st, 16);
        if (more) { copy_a(sn, kn); copy_b(sn, kn, 0, 2); }      // first half of the next stage's copies
        mma(0);
        if (more) copy_b(sn, kn, 2, 4);                        // second half
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2));
        __syncthreads();
        if (kt + 1 < nk) ldfrag(0, (kt + 1) % ST, 0);
        mma(1);
    }
    const int gid = lane >> 2, q = lane & 3;
    const bool vec = ((ldy | n_off) & 1) == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int r = m0 + wm + i * 16 + gid, cn = n0 + wn + j * 8 + 2 * q;
            if (cn >= N) continue;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
            {
                const int rw = r + hh * 8;
                if (rw >= M) continue;
                float* yp = y + (size_t) rw * ldy + n_off + cn;
                if (vec && cn + 1 < N) *(float2*) yp = make_float2(c[i][j][hh * 2], c[i][j][hh * 2 + 1]);
                else { yp[0] = c[i][j][hh * 2]; if (cn + 1 < N) yp[1] = c[i][j][hh * 2 + 1]; }
            }
        }
}

// hc_upmix2 (G.S3 P1, cuda L-140): flashnext.cu's hc_upmix on the gg_hgemm structure — tile 128 tokens × 128 W rows
// (4 streams × 32 hidden columns i0..i0+31; warp w's 32 rows are stream w & 3), K step 32, 2-stage pipeline (W by
// cp.async, x through registers), ldmatrix, the same mma sequence per output (k ascending in 16s) and the same epilogue
// (sigmoid of 0 + up, mean over the streams in order): bit-identical. W f16 [4h, in]; dynamic smem 67,584 bytes.
__device__ __forceinline__ float gg_sigm(float x) { return 1.f / (1.f + expf(-x)); }
extern "C" __global__ void __launch_bounds__(256) hc_upmix2(const half* __restrict__ w, const float* __restrict__ x,
    const float* __restrict__ normed, float* __restrict__ mixed, int T, int h, int in)
{
    constexpr int HC = 4, BM = 128, BN = 128, BK = 32, LD = BK + 8;
    extern __shared__ __align__(16) unsigned char gsm[];
    half* sA = (half*) gsm;                    // [2][BM][LD]
    half* sB = sA + 2 * BM * LD;               // [2][BN][LD]
    float* sU = (float*) gsm;                  // [HC][32][33] after the loop (one 32-row slice at a time)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int i0 = blockIdx.x * 32, m0 = blockIdx.y * BM;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    float c[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    float4 xr[4];
    auto fetch_x = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 3, cc = (ch & 7) * 4;
            xr[i] = (m0 + r < T && k0 < in) ? *(const float4*) (x + (size_t) (m0 + r) * in + k0 + cc) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store_x = [&](int st) {
        half* a = sA + st * BM * LD;
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 3, cc = (ch & 7) * 4;
            *(half2*) (a + r * LD + cc) = __floats2half2_rn(xr[i].x, xr[i].y);
            *(half2*) (a + r * LD + cc + 2) = __floats2half2_rn(xr[i].z, xr[i].w);
        }
    };
    auto load_w = [&](int st, int k0) {
        half* b = sB + st * BN * LD;
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 2, cc = (ch & 3) * 8;
            const int grow = (r >> 5) * h + i0 + (r & 31);
            cp_async16(b + r * LD + cc, w + (size_t) grow * in + k0 + cc, k0 < in);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int nk = in / BK;
    fetch_x(0); store_x(0); load_w(0, 0);
    int b = 0;
    for (int kt = 0; kt < nk; ++kt)
    {
        const bool more = kt + 1 < nk;
        if (more) { fetch_x((kt + 1) * BK); load_w(b ^ 1, (kt + 1) * BK); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        const half* a = sA + b * BM * LD;
        const half* bw = sB + b * BN * LD;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16)
        {
            uint32_t af[4][4], bf[2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldm_x4(af[i][0], af[i][1], af[i][2], af[i][3], a + (wm + i * 16 + (lane & 15)) * LD + kk + (lane >> 4) * 8);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                ldm_x4(bf[j][0], bf[j][1], bf[j][2], bf[j][3], bw + (wn + j * 16 + (lane & 7) + ((lane >> 4) << 3)) * LD + kk + ((lane >> 3) & 1) * 8);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    gg_mma16816(c[i][j], af[i][0], af[i][1], af[i][2], af[i][3], bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
        }
        if (more) store_x(b ^ 1);
        __syncthreads();
        b ^= 1;
    }
    // epilogue: sU[s][t][j] = sigmoid(0 + up), then mixed = Σ_s sU · normed / HC (s ascending)
    const int gid = lane >> 2, q = lane & 3, s = warp & 3;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int r = wm + i * 16 + gid, jj = j * 8 + 2 * q;
            sU[(s * BM + r) * 33 + jj] = gg_sigm(0.f + c[i][j][0]);
            sU[(s * BM + r) * 33 + jj + 1] = gg_sigm(0.f + c[i][j][1]);
            sU[(s * BM + r + 8) * 33 + jj] = gg_sigm(0.f + c[i][j][2]);
            sU[(s * BM + r + 8) * 33 + jj + 1] = gg_sigm(0.f + c[i][j][3]);
        }
    __syncthreads();
    const int out = HC * h;
    for (int idx = tid; idx < BM * 32; idx += 256)
    {
        const int tl = idx >> 5, jl = idx & 31, t = m0 + tl, i = i0 + jl;
        if (t >= T) continue;
        const float* nr = normed + (size_t) t * out + i;
        float acc = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < HC; ++s2) acc += sU[(s2 * BM + tl) * 33 + jl] * nr[(size_t) s2 * h];
        mixed[(size_t) t * h + i] = acc / HC;
    }
}

// hc_upmix2r (cuda L-148, Strata's gr_mix_r): hc_upmix2 with the normalized rows recomputed from the residual hs, the
// norm's row scales rs and weight wn — hs · rs · (1 + w), hc_norm16_rows' expression — instead of read from f32 rows.
__device__ __forceinline__ float gg_ldw(const void* w, int wtype, size_t i)
{
    return wtype == 0 ? __half2float(((const half*) w)[i]) : __bfloat162float(((const __nv_bfloat16*) w)[i]);
}
template <bool TF> __device__ __forceinline__ void hc_upmix2r_b(const half* __restrict__ w, const float* __restrict__ x,
    const float* __restrict__ hs, const float* __restrict__ rs, const void* __restrict__ wnorm, int wtype, float* __restrict__ mixed,
    int T, int h, int in, half* __restrict__ mixed_h, __nv_bfloat16* __restrict__ mixed_bf)
{
    constexpr bool tfirst = TF;
    // HC1 (cuda L-206): tfirst = the token tile is blockIdx.x (grid (ceil(T / 128), h / 32)) so a column block's token
    // tiles run back to back and its w_up rows (80 KB) are read from DRAM about once, not once per token tile (with the
    // column block first, 8 x 6.6 MB of w_up streamed past L2 next to 42 MB of hs). Same arithmetic.
    // SD3a: mixed_h / mixed_bf (optional): the f16 / bf16 copies the projections read, rounded as gg_f32_to_f16 /
    // gg_f32_to_bf16 do (Strata's gr_mix_r writes mixed, mixed_bf and mixed_h at once)
    constexpr int HC = 4, BM = 128, BN = 128, BK = 32, LD = BK + 8;
    extern __shared__ __align__(16) unsigned char gsm[];
    half* sA = (half*) gsm;                    // [2][BM][LD]
    half* sB = sA + 2 * BM * LD;               // [2][BN][LD]
    float* sU = (float*) gsm;                  // [HC][BM][33] after the loop
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int i0 = (tfirst ? blockIdx.y : blockIdx.x) * 32, m0 = (tfirst ? blockIdx.x : blockIdx.y) * BM;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    float c[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    float4 xr[4];
    // HC1b (cuda L-206): chunk ch -> (row, column): a warp's 32 chunks cover rows {b, b+1, b+4, b+5} (b = 8 (g >> 1) +
    // 2 (g & 1), g = ch >> 5) with 8 lanes per 128 B row segment (coalesced loads); each half-warp stores rows r and
    // r + 4, whose 16-word ranges are disjoint mod 32 banks at the 20-word row stride (one 8-byte store per lane: the
    // two 4-byte half2 stores of rows r .. r+3 were 4-way bank conflicts, ncu 66 % of store wavefronts). Same values.
    auto rcx = [&](int ch, int& r, int& cc) {
        const int g = ch >> 5, l = ch & 31;
        r = tfirst ? 8 * (g >> 1) + 2 * (g & 1) + (l >> 4) + 4 * ((l >> 3) & 1) : ch >> 3;
        cc = tfirst ? (l & 7) * 4 : (ch & 7) * 4;
    };
    auto fetch_x = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int r, cc;
            rcx(tid + i * 256, r, cc);
            xr[i] = (m0 + r < T && k0 < in) ? *(const float4*) (x + (size_t) (m0 + r) * in + k0 + cc) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store_x = [&](int st) {
        half* a = sA + st * BM * LD;
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int r, cc;
            rcx(tid + i * 256, r, cc);
            const half2 lo = __floats2half2_rn(xr[i].x, xr[i].y), hi = __floats2half2_rn(xr[i].z, xr[i].w);
            if (tfirst) *(uint2*) (a + r * LD + cc) = make_uint2(*(const uint32_t*) &lo, *(const uint32_t*) &hi);
            else { *(half2*) (a + r * LD + cc) = lo; *(half2*) (a + r * LD + cc + 2) = hi; }
        }
    };
    auto load_w = [&](int st, int k0) {
        half* b = sB + st * BN * LD;
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 2, cc = (ch & 3) * 8;
            const int grow = (r >> 5) * h + i0 + (r & 31);
            cp_async16(b + r * LD + cc, w + (size_t) grow * in + k0 + cc, k0 < in);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int nk = in / BK;
    fetch_x(0); store_x(0); load_w(0, 0);
    int b = 0;
    for (int kt = 0; kt < nk; ++kt)
    {
        const bool more = kt + 1 < nk;
        if (more) { fetch_x((kt + 1) * BK); load_w(b ^ 1, (kt + 1) * BK); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        const half* a = sA + b * BM * LD;
        const half* bw = sB + b * BN * LD;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16)
        {
            uint32_t af[4][4], bf[2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldm_x4(af[i][0], af[i][1], af[i][2], af[i][3], a + (wm + i * 16 + (lane & 15)) * LD + kk + (lane >> 4) * 8);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                ldm_x4(bf[j][0], bf[j][1], bf[j][2], bf[j][3], bw + (wn + j * 16 + (lane & 7) + ((lane >> 4) << 3)) * LD + kk + ((lane >> 3) & 1) * 8);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    gg_mma16816(c[i][j], af[i][0], af[i][1], af[i][2], af[i][3], bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
        }
        if (more) store_x(b ^ 1);
        __syncthreads();
        b ^= 1;
    }
    // epilogue: sU[s][t][j] = sigmoid(0 + up), then mixed = Σ_s sU · normed / HC (s ascending). SD6 (cuda L-196): in four
    // 32-row slices through a [HC][32][33] buffer (16.9 KB instead of 67.6 KB: two blocks per SM); same values, same order.
    const int gid = lane >> 2, q = lane & 3, s = warp & 3;
    const int out = HC * h;
    for (int part = 0; part < BM / 32; ++part)
    {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int r = wm + i * 16 + gid, jj = j * 8 + 2 * q;
                if ((r >> 5) == part)
                {
                    sU[(s * 32 + (r & 31)) * 33 + jj] = gg_sigm(0.f + c[i][j][0]);
                    sU[(s * 32 + (r & 31)) * 33 + jj + 1] = gg_sigm(0.f + c[i][j][1]);
                }
                if (((r + 8) >> 5) == part)
                {
                    sU[(s * 32 + ((r + 8) & 31)) * 33 + jj] = gg_sigm(0.f + c[i][j][2]);
                    sU[(s * 32 + ((r + 8) & 31)) * 33 + jj + 1] = gg_sigm(0.f + c[i][j][3]);
                }
            }
        __syncthreads();
        if constexpr (TF)
        {
            // HC1c (cuda L-206): the slice's 16 residual loads per thread (4 positions x 4 streams) issued before any is
            // used (the loop with `continue` kept ~4 in flight: long-scoreboard stalls); same expressions and order
            float hv[4][HC], rv[4][HC];
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const int idx = tid + k * 256, tl = part * 32 + (idx >> 5), jl = idx & 31, t = min(m0 + tl, T - 1), i = i0 + jl;
                const float* nr = hs + (size_t) t * out + i;
#pragma unroll
                for (int s2 = 0; s2 < HC; ++s2) { hv[k][s2] = __ldcs(nr + (size_t) s2 * h); rv[k][s2] = rs[t * HC + s2]; }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const int idx = tid + k * 256, tl = part * 32 + (idx >> 5), jl = idx & 31, t = m0 + tl, i = i0 + jl;
                if (t >= T) continue;
                float acc = 0.f;
#pragma unroll
                for (int s2 = 0; s2 < HC; ++s2)
                {
                    const float nv = hv[k][s2] * rv[k][s2] * (1.f + gg_ldw(wnorm, wtype, (size_t) s2 * h + i));
                    acc += sU[(s2 * 32 + (tl & 31)) * 33 + jl] * nv;
                }
                const float v = acc / HC;
                mixed[(size_t) t * h + i] = v;
                if (mixed_h) mixed_h[(size_t) t * h + i] = __float2half_rn(v);
                if (mixed_bf) mixed_bf[(size_t) t * h + i] = __float2bfloat16(v);
            }
        }
        else
        for (int idx = tid; idx < 32 * 32; idx += 256)
        {
            const int tl = part * 32 + (idx >> 5), jl = idx & 31, t = m0 + tl, i = i0 + jl;
            if (t >= T) continue;
            const float* nr = hs + (size_t) t * out + i;
            float acc = 0.f;
#pragma unroll
            for (int s2 = 0; s2 < HC; ++s2)
            {
                const float nv = nr[(size_t) s2 * h] * rs[t * HC + s2] * (1.f + gg_ldw(wnorm, wtype, (size_t) s2 * h + i));
                acc += sU[(s2 * 32 + (tl & 31)) * 33 + jl] * nv;
            }
            const float v = acc / HC;
            mixed[(size_t) t * h + i] = v;
            if (mixed_h) mixed_h[(size_t) t * h + i] = __float2half_rn(v);
            if (mixed_bf) mixed_bf[(size_t) t * h + i] = __float2bfloat16(v);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) hc_upmix2r(const half* __restrict__ w, const float* __restrict__ x,
    const float* __restrict__ hs, const float* __restrict__ rs, const void* __restrict__ wnorm, int wtype, float* __restrict__ mixed,
    int T, int h, int in, half* __restrict__ mixed_h, __nv_bfloat16* __restrict__ mixed_bf)
{ hc_upmix2r_b<false>(w, x, hs, rs, wnorm, wtype, mixed, T, h, in, mixed_h, mixed_bf); }
// HC1 (cuda L-206): token tiles fastest (grid (ceil(T / 128), h / 32)) + the conflict-free A-tile stores
extern "C" __global__ void __launch_bounds__(256) hc_upmix2rt(const half* __restrict__ w, const float* __restrict__ x,
    const float* __restrict__ hs, const float* __restrict__ rs, const void* __restrict__ wnorm, int wtype, float* __restrict__ mixed,
    int T, int h, int in, half* __restrict__ mixed_h, __nv_bfloat16* __restrict__ mixed_bf)
{ hc_upmix2r_b<true>(w, x, hs, rs, wnorm, wtype, mixed, T, h, in, mixed_h, mixed_bf); }

// gq_gemv2 (G.S3 D1, cuda L-141): the gq GEMV with R = 2 output rows per lane group (the _1L variants: R = 1, twice
// the blocks — faster at the decode shapes where R = 2 starved the SMs, cuda L-150; same per-row arithmetic) (rows n0 + j · G): x is loaded once
// per sub-block and row and used for both weight rows (halves the x traffic that bounds the multi-row GEMV). L lanes per
// row (16: same partition and order as gq_gemv for K >= 2,048 — bit-identical; 32 for the long-K projections).
template <int T, int L, int R> __device__ void gq_gemv2_body(const unsigned char* __restrict__ W, long row_bytes, int K, int N,
    const int* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, long ys, int t)
{
    constexpr int G = 256 / L;
    const int g = threadIdx.x / L, sl = threadIdx.x % L;
    const int n0 = blockIdx.x * G * R + g;
    float acc[R][8];
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[j][r] = 0.f;
    const unsigned char* row[R];
#pragma unroll
    for (int j = 0; j < R; ++j) row[j] = W + (size_t) min(n0 + j * G, N - 1) * row_bytes;
    for (int sb = sl; sb < K / 32; sb += L)
    {
        int w[R][8];
        float s0[R], s1[R];
#pragma unroll
        for (int j = 0; j < R; ++j) wunit32<T>(row[j], sb, w[j], s0[j], s1[j]);
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            if (r >= t) break;
            const int* xr = xq + (size_t) r * (K / 4) + 8 * sb;
            const float dx = xd[(size_t) r * (K / 32) + sb];
#pragma unroll
            for (int j = 0; j < R; ++j) dot32(w[j], xr, s0[j], s1[j], dx, acc[j][r]);
        }
    }
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            if (r >= t) break;
            const float v = group_sum<L>(acc[j][r]);
            if (sl == 0 && n0 + j * G < N) y[r * ys + n0 + j * G] = v;
        }
}
#define GQ_GEMV2(NAME, T)                                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) gq_gemv2_##NAME##_16(const unsigned char* W, long row_bytes, int K, int N, \
                                                   const int* xq, const float* xd, float* y, long ys, int t)                   \
    { gq_gemv2_body<T, 16, 2>(W, row_bytes, K, N, xq, xd, y, ys, t); }                                                         \
    extern "C" __global__ void __launch_bounds__(256) gq_gemv2_##NAME##_32(const unsigned char* W, long row_bytes, int K, int N, \
                                                   const int* xq, const float* xd, float* y, long ys, int t)                   \
    { gq_gemv2_body<T, 32, 2>(W, row_bytes, K, N, xq, xd, y, ys, t); } \
    extern "C" __global__ void __launch_bounds__(256) gq_gemv2_##NAME##_116(const unsigned char* W, long row_bytes, int K, int N, \
                                                   const int* xq, const float* xd, float* y, long ys, int t)                   \
    { gq_gemv2_body<T, 16, 1>(W, row_bytes, K, N, xq, xd, y, ys, t); }                                                         \
    extern "C" __global__ void __launch_bounds__(256) gq_gemv2_##NAME##_132(const unsigned char* W, long row_bytes, int K, int N, \
                                                   const int* xq, const float* xd, float* y, long ys, int t)                   \
    { gq_gemv2_body<T, 32, 1>(W, row_bytes, K, N, xq, xd, y, ys, t); }
GQ_GEMV2(q6_k, GT_Q6_K)
GQ_GEMV2(q8_0, GT_Q8_0)

// gq_uplan2 (G.S3 D1): gq_uplan with the dedup in parallel — each q finds its expert's first occurrence and its rank
// among that expert's rows; thread 0 only walks the (<= 80) leaders for the unique order and the cache / CPU / staging /
// zero-copy assignment (the same order and counters as gq_uplan: identical outputs).
__device__ __forceinline__ void gq_uplan2_body(const int* __restrict__ idx, int nq, const int* __restrict__ resid,
                                     const unsigned long long* __restrict__ slot_tab, const unsigned long long* __restrict__ stage_tab,
                                     int* __restrict__ stage_ctr, int n_stage, unsigned long long store,
                                     const unsigned long long* __restrict__ range_off, int l, int n_exp, int* __restrict__ ue,
                                     int* __restrict__ uq, int* __restrict__ un, unsigned long long* __restrict__ addr,
                                     int* __restrict__ rec_u, int* __restrict__ rec, int cpu_cap, int pcie_num, const volatile unsigned* ab, int pcie_num_b)
{
    // in-run A/B (BESPOKE_PCIE_FRAC_B): arm 1 plans with the other PCIe share
    if (ab && *ab == 1u) pcie_num = pcie_num_b;
    __shared__ int se[128], lead[128], rank[128], uof[128], su[128], sn[128], smode[128], sres[128];
    __shared__ int U;
    const int tid = threadIdx.x;
    if (tid < nq) { const int e = idx[tid]; se[tid] = e; sres[tid] = resid[l * n_exp + e]; }
    __syncthreads();
    if (tid < nq)
    {
        const int e = se[tid];
        int f = tid, r = 0;
        for (int q = 0; q < tid; ++q)
            if (se[q] == e) { if (r == 0) f = q; ++r; }
        lead[tid] = f;
        rank[tid] = r;
    }
    __syncthreads();
    if (tid == 0)
    {
        int nu = 0, ncpu = 0, st = *stage_ctr;
        // pcie_num >= 0 (Strata's split, expert_source.cpp): of the layer's nmiss missing experts (routing order), the
        // last (nmiss * pcie_num) >> 8 are staged over PCIe and every other one goes to the CPU (no cap) when the layer
        // has a CPU tier (cpu_cap > 0); a staged one without a slot is read in place (Strata keeps it on the CPU — the CPU
        // planner cannot see the slot counter). pcie_num < 0: the first cpu_cap misses to the CPU, the rest staged.
        int nmiss = 0;
        if (pcie_num >= 0)
            for (int q = 0; q < nq; ++q)
                if (lead[q] == q && sres[q] < 0) ++nmiss;
        const int ncpu_max = pcie_num < 0 ? cpu_cap : (cpu_cap > 0 ? nmiss - ((nmiss * pcie_num) >> 8) : 0);
        for (int q = 0; q < nq; ++q)
        {
            if (lead[q] != q) continue;
            const int e = se[q];
            uof[q] = nu;
            su[nu] = e;
            const int m = sres[q];
            int mode;
            if (m >= 0) mode = m;
            else if (ncpu < ncpu_max) { ++ncpu; mode = -2; }
            else if (st < n_stage) { mode = -1000 - st; ++st; }
            else mode = -1;
            smode[nu] = mode;
            sn[nu] = 0;
            ++nu;
        }
        *stage_ctr = st;
        U = nu;
    }
    __syncthreads();
    // row lists: q goes to its leader's unique slot at its rank (capped as gq_uplan: GQ_MAXQ)
    if (tid < nq)
    {
        const int u = uof[lead[tid]];
        if (rank[tid] < GQ_MAXQ) { uq[u * GQ_MAXQ + rank[tid]] = tid; atomicAdd(&sn[u], 1); }
    }
    __syncthreads();
    if (tid < nq)
    {
        rec[tid] = -1;
        const int u = tid;
        if (u >= U) { ue[u] = -1; un[u] = 0; rec_u[u] = -1; addr[u] = 0; }
        else
        {
            const int m = smode[u], e = su[u];
            ue[u] = e;
            un[u] = sn[u];
            if (m >= 0) { addr[u] = slot_tab[m]; rec_u[u] = -1; }
            else if (m == -2) { addr[u] = 0; rec_u[u] = -2; }
            else if (m <= -1000) { addr[u] = stage_tab[-1000 - m]; rec_u[u] = -1000 - m; }
            else { addr[u] = store + range_off[(size_t) l * n_exp + e]; rec_u[u] = -1; }
        }
    }
    __syncthreads();
    if (tid < nq)
    {
        const int u = uof[lead[tid]];
        if (smode[u] <= -1000) rec[tid] = -1000 - smode[u];
    }
    (void) sres;
}
extern "C" __global__ void gq_uplan2(const int* __restrict__ idx, int nq, const int* __restrict__ resid,
                                     const unsigned long long* __restrict__ slot_tab, const unsigned long long* __restrict__ stage_tab,
                                     int* __restrict__ stage_ctr, int n_stage, unsigned long long store,
                                     const unsigned long long* __restrict__ range_off, int l, int n_exp, int* __restrict__ ue,
                                     int* __restrict__ uq, int* __restrict__ un, unsigned long long* __restrict__ addr,
                                     int* __restrict__ rec_u, int* __restrict__ rec, int cpu_cap, int pcie_num, const volatile unsigned* ab, int pcie_num_b)
{
    gq_uplan2_body(idx, nq, resid, slot_tab, stage_tab, stage_ctr, n_stage, store, range_off, l, n_exp, ue, uq, un, addr, rec_u, rec,
                   cpu_cap, pcie_num, ab, pcie_num_b);
}

// BESPOKE_MOE_PIPE=strata (Strata's fetch_blobs, verify.cpp pcie_mode 2): the layer's staged experts copied from the
// device-mapped pinned store into their staging slots by the whole grid (Strata: 48 x 8 blocks of 256 threads, 16-byte
// copies), one expert after another, on the main stream after the resident experts.
extern "C" __global__ void gq_fetch_full(const int* __restrict__ ue, const int* __restrict__ rec_u, int nq,
                                         const unsigned long long* __restrict__ range_off, const unsigned long long* __restrict__ range_len,
                                         const unsigned char* __restrict__ store, const unsigned long long* __restrict__ stage_tab,
                                         int l, int n_exp)
{
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (int u = 0; u < nq; ++u)
    {
        const int ss = rec_u[u];
        if (ss < 0 || ue[u] < 0) continue;
        const size_t key = (size_t) l * n_exp + ue[u];
        const uint4* src = (const uint4*) (store + range_off[key]);
        uint4* dst = (uint4*) stage_tab[ss];
        const size_t n = range_len[key] / 16;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[i] = src[i];
    }
}

// BESPOKE_GQ_MAPPED (Strata's mapped PCIe share): staged experts (rec_u >= 0) computed straight from the pinned,
// device-mapped store — the expert kernels read their bytes over PCIe while they compute, no wait for a staging copy.
extern "C" __global__ void gq_addr_mapped(const int* __restrict__ ue, const int* __restrict__ rec_u, unsigned long long* __restrict__ addr,
                                          const unsigned long long* __restrict__ range_off, unsigned long long store, int l, int n_exp, int nq)
{
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < nq && rec_u[u] >= 0 && ue[u] >= 0) addr[u] = store + range_off[(size_t) l * n_exp + ue[u]];
}

// gq_stage_part (G.S3 D1): moe_stage for bytes [lo, min(hi, len)) of each staged expert (gate + up first, then down,
// so phase 1's gate / up starts while the down rows still cross PCIe). Grid (blocks per expert, nq), 256 threads.
extern "C" __global__ void gq_stage_part(const int* __restrict__ idx, const int* __restrict__ stage_rec,
                                         const unsigned long long* __restrict__ range_off, const unsigned long long* __restrict__ range_len,
                                         const unsigned char* __restrict__ store, const unsigned long long* __restrict__ stage_tab,
                                         int l, int n_exp, unsigned long long lo, unsigned long long hi)
{
    const int t = blockIdx.y;
    const int ss = stage_rec[t];
    if (ss < 0) return;
    const size_t key = (size_t) l * n_exp + idx[t];
    const unsigned long long len = range_len[key];
    const unsigned long long e = hi < len ? hi : len;
    if (lo >= e) return;
    const uint4* src = (const uint4*) (store + range_off[key] + lo);
    uint4* dst = (uint4*) ((unsigned char*) stage_tab[ss] + lo);
    const size_t n = (e - lo) / 16;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride)
    {
        const uint4 a = __ldcs(src + i), b = __ldcs(src + i + stride), c = __ldcs(src + i + 2 * stride), d = __ldcs(src + i + 3 * stride);
        dst[i] = a; dst[i + stride] = b; dst[i + 2 * stride] = c; dst[i + 3 * stride] = d;
    }
    for (; i < n; i += stride) dst[i] = __ldcs(src + i);
}
GG_MOE_GEMMG(iq2_s, GT_IQ2_S)
GG_MOE_GEMMG(iq3_xxs, GT_IQ3_XXS)
GG_MOE_GEMMG(iq4_xs, GT_IQ4_XS)
GG_MOE_GEMMG(iq4_nl, GT_IQ4_NL)
GG_MOE_GEMMG(q2_0, GT_Q2_0)
GG_MOE_GEMMG(q6_k, GT_Q6_K)
GG_MOE_GEMMG(q8_0, GT_Q8_0)

// ---- Strata's decode MMVQ for Q6_K (cuda L-156; its native_mmvq.cu b6_mmvq_rows_kernel + q8_1 activations, ggml's
// layout): 128 threads (4 warps) per block of ROWS = 2 weight rows; thread tid takes 8 values (iqs = tid % 32) of every
// fourth super-block; each activation column's fragment is loaded once per super-block and reused for both rows; the
// cross-warp and warp sums as Strata's. NCOLS = the verify window's rows (1..8).
struct MmQ81 { __half2 ds; int8_t qs[32]; };
__device__ __forceinline__ float mm_warp_sum(float x) { for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o); return x; }
__device__ __forceinline__ float mm_warp_max(float x) { for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o)); return x; }
__device__ __forceinline__ float mm_finite(float v) { return fabsf(v) > 65504.f ? copysignf(65504.f, v) : v; }
// q8_1 image of n values (n % 32 == 0): d = amax / 127 and the block's raw sum as fp16 (clamped finite), q = round(x / d).
extern "C" __global__ void __launch_bounds__(256) mm_q81_quant(const float* __restrict__ x, int n, MmQ81* __restrict__ y)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    const float amax = mm_warp_max(fabsf(xi));
    const float sum = mm_warp_sum(xi);
    const float d = mm_finite(amax / 127.0f);
    int8_t q = 0;
    if (amax != 0.f) { const float qq = roundf(__fdividef(xi, d)); q = (int8_t) (qq > 127.f ? 127.f : qq < -127.f ? -127.f : qq); }
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = __halves2half2(__float2half(mm_finite(d)), __float2half(mm_finite(sum)));
}
__device__ __forceinline__ int mm_ld2(const void* p, int i32) { const uint16_t* x = (const uint16_t*) p; return x[2 * i32] | (x[2 * i32 + 1] << 16); }
template <int NCOLS> __device__ __forceinline__ void mmvq_q6k_body(const unsigned char* __restrict__ w, long row_bytes,
    const MmQ81* __restrict__ x, float* __restrict__ y, long ys, int n_in, int n_out)
{
    constexpr int ROWS = 2, WARPS = 4, BPI = WARPS;
    const int tid = 32 * threadIdx.y + threadIdx.x, row0 = ROWS * blockIdx.x, bpr = n_in / 256, xstr = n_in / 32;
    const int iqs = tid % 32;
    const int off = 4 * (iqs / 16) + (iqs % 16) / 8, so = 8 * (iqs / 16) + (iqs % 16) / 4, vsh = 2 * ((iqs % 16) / 8);
    float tmp[NCOLS][ROWS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < ROWS; ++i) tmp[j][i] = 0.f;
    for (int kbx = tid / 32; kbx < bpr; kbx += BPI)
    {
        int u[NCOLS][2]; float d8[NCOLS][2];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
        {
            const MmQ81* xb = x + (size_t) j * xstr + kbx * 8;
#pragma unroll
            for (int q = 0; q < 2; ++q) { u[j][q] = ((const int*) xb[off + 2 * q].qs)[iqs % 8]; d8[j][q] = __low2float(xb[off + 2 * q].ds); }
        }
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
        {
            if (row0 + i >= n_out) continue;
            const unsigned char* blk = w + (size_t) (row0 + i) * row_bytes + (size_t) kbx * 210;   // ql 128, qh 64, scales 16, d
            const int vl = mm_ld2(blk, iqs);
            const int vh = mm_ld2(blk + 128, 8 * (iqs / 16) + iqs % 8) >> vsh;
            const int8_t* sc = (const int8_t*) (blk + 192) + so;
            const int sc0 = sc[0], sc1 = sc[4];
            const float d = __half2float(*(const __half*) (blk + 208));
            int vi[2];
#pragma unroll
            for (int q = 0; q < 2; ++q)
            {
                const int vil = (vl >> (4 * q)) & 0x0f0f0f0f;
                const int vih = ((vh >> (4 * q)) << 4) & 0x30303030;
                vi[q] = sub4_noborrow((unsigned) (vil | vih), 0x20202020u);
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j)
            {
                float sumf = 0.f;
                sumf += d8[j][0] * (__dp4a(vi[0], u[j][0], 0) * sc0);
                sumf += d8[j][1] * (__dp4a(vi[1], u[j][1], 0) * sc1);
                tmp[j][i] += d * sumf;
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][32];
    if (threadIdx.y > 0)
    {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
        {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = mm_warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[(size_t) j * ys + row0 + i] = tmp[j][i];
        }
}
#define MMVQ_Q6K(N) extern "C" __global__ void __launch_bounds__(128, 1) mmvq_q6k_c##N(const unsigned char* w, long rb, const MmQ81* x, \
    float* y, long ys, int n_in, int n_out) { mmvq_q6k_body<N>(w, rb, x, y, ys, n_in, n_out); }
MMVQ_Q6K(1) MMVQ_Q6K(2) MMVQ_Q6K(3) MMVQ_Q6K(4) MMVQ_Q6K(5) MMVQ_Q6K(6) MMVQ_Q6K(7) MMVQ_Q6K(8)

// hg7 (cuda L-164): the gg_hgemm4 mainloop as a tile family (BM x BN of 64 x 64 warp tiles, ST stages) with CUTLASS's
// address discipline — every LDSM / LDGSTS address one base register plus an immediate (the swizzle is invariant under
// the fragment / copy row steps), no zfill predicates (clamped rows only feed outputs that are never stored). Fewer
// instructions and lower power than hgemm4 (which throttles harder under the 280 W cap); bit-identical outputs.
// prefill.rs runs 128x256x4 (one block per SM); 128x128x3 (two per SM) opt-in (BESPOKE_PF_HG7=rule).
__device__ __forceinline__ void cp16u(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(g)); }
__device__ __forceinline__ void ldm4u(uint32_t* r, uint32_t s)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
template <int BM, int BN, int ST, bool SERP = true, bool UNR = true, bool BF = false>
__device__ __forceinline__ void hg7_body(const half* __restrict__ x, Hg4Segs sg, int M, int K, int TN, int P, int KS = 1, long zs = 0)
{
    constexpr int BK = 32, WN = BN / 64, T = (BM / 64) * (BN / 64) * 32, NA = BM * 4 / T, NB = BN * 4 / T;
    constexpr int SA = BM * BK * 2, SB = BN * BK * 2, RS = (T / 4) * 64;   // stage bytes, copy row-step bytes
    extern __shared__ __align__(128) half smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tm = (M + BM - 1) / BM;
    const int b = blockIdx.x, per = P * tm, panel = b / per, rr = b % per, pw = min(P, TN - panel * P);
    const int m0 = (rr / pw) * BM, ntg = panel * P + rr % pw;
    int si = 0;
#pragma unroll
    for (int j = 1; j < 4; ++j) if (j < sg.ns && ntg >= sg.s[j].tile0) si = j;
    const half* __restrict__ w = sg.s[0].w;
    float* __restrict__ y = sg.s[0].y;
    int N = sg.s[0].n, tile0 = 0, ldy = sg.s[0].ldy, n_off = sg.s[0].n_off;
#pragma unroll
    for (int j = 1; j < 4; ++j)
        if (j == si) { w = sg.s[j].w; y = sg.s[j].y; N = sg.s[j].n; tile0 = sg.s[j].tile0; ldy = sg.s[j].ldy; n_off = sg.s[j].n_off; }
    const int n0 = (ntg - tile0) * BN;
    // split-K (cuda L-205, CUTLASS's GemmKernel partition: gemm_k_size = ceil(ceil(K / BK) / KS) * BK): blockIdx.y is
    // the split; its partial goes to y + split * zs (summed in split order by dense_reduce: CUTLASS's serial order)
    const int gks = ((K / BK + KS - 1) / KS) * BK, kb = min(K, (int) blockIdx.y * gks), kend = min(K, kb + gks);
    y += (size_t) blockIdx.y * zs;
    const int wm = (warp / WN) * 64, wn = (warp % WN) * 64;
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(smem), sb = sa + ST * SA;
    const int r0 = tid >> 2, cc = tid & 3;
    const uint32_t dA = sa + hg4_sw(r0, cc) * 2, dB = sb + hg4_sw(r0, cc) * 2;
    const char* gA[NA];
    const char* gB[NB];
#pragma unroll
    for (int i = 0; i < NA; ++i) gA[i] = (const char*) (x + (size_t) min(m0 + r0 + i * (T / 4), M - 1) * K + kb + cc * 8);
#pragma unroll
    for (int i = 0; i < NB; ++i) gB[i] = (const char*) (w + (size_t) min(n0 + r0 + i * (T / 4), N - 1) * K + kb + cc * 8);
    const int ra = wm + (lane & 15), ca = lane >> 4, rb = wn + (lane & 7) + ((lane >> 4) << 3), cb = (lane >> 3) & 1;
    const uint32_t fA0 = sa + hg4_sw(ra, ca) * 2, fA1 = sa + hg4_sw(ra, ca + 2) * 2;
    const uint32_t fB0 = sb + hg4_sw(rb, cb) * 2, fB1 = sb + hg4_sw(rb, cb + 2) * 2;
    float c[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    uint32_t af[2][4][4], bf[2][4][4];
#define HG7_LD(buf, st, kh) { \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) ldm4u(af[buf][i], ((kh) ? fA1 : fA0) + (st) * SA + i * 1024); \
        _Pragma("unroll") for (int j = 0; j < 4; ++j) ldm4u(bf[buf][j], ((kh) ? fB1 : fB0) + (st) * SB + j * 1024); }
#define HG7_CA(st, ko) { _Pragma("unroll") for (int i = 0; i < NA; ++i) cp16u(dA + (st) * SA + i * RS, gA[i] + (ko)); }
#define HG7_CB(st, ko, i0, i1) { _Pragma("unroll") for (int i = (i0); i < (i1); ++i) cp16u(dB + (st) * SB + i * RS, gB[i] + (ko)); }
#define HG7_MMA(buf) { \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) \
        _Pragma("unroll") for (int jj = 0; jj < 8; ++jj) { const int j = (SERP && (i & 1)) ? 7 - jj : jj; \
            if constexpr (BF) gg_mma16816_bf(c[i][j], af[buf][i][0], af[buf][i][1], af[buf][i][2], af[buf][i][3], bf[buf][j >> 1][(j & 1) * 2], bf[buf][j >> 1][(j & 1) * 2 + 1]); else gg_mma16816(c[i][j], af[buf][i][0], af[buf][i][1], af[buf][i][2], af[buf][i][3], bf[buf][j >> 1][(j & 1) * 2], bf[buf][j >> 1][(j & 1) * 2 + 1]); } }
    const int nk = (kend - kb) / BK;
#pragma unroll
    for (int s = 0; s < ST - 1; ++s)
    {
        if (s < nk) { HG7_CA(s, (size_t) s * BK * 2); HG7_CB(s, (size_t) s * BK * 2, 0, NB); }
        asm volatile("cp.async.commit_group;\n" ::);
    }
    asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2));
    __syncthreads();
    HG7_LD(0, 0, 0);
    size_t ko = (size_t) (ST - 1) * BK * 2;   // byte offset of the next k tile to copy
    if constexpr (UNR)
    {
        for (int kt0 = 0; kt0 < nk; kt0 += ST)
        {
#pragma unroll
            for (int s = 0; s < ST; ++s)
            {
                const int kt = kt0 + s;
                if (kt >= nk) break;
                const int sn = (s + ST - 1) % ST;
                const bool more = kt + ST - 1 < nk;
                HG7_LD(1, s, 1);
                if (more) { HG7_CA(sn, ko); HG7_CB(sn, ko, 0, NB / 2); }
                HG7_MMA(0);
                if (more) HG7_CB(sn, ko, NB / 2, NB);
                ko += BK * 2;
                asm volatile("cp.async.commit_group;\n" ::);
                asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2));
                __syncthreads();
                if (kt + 1 < nk) HG7_LD(0, (s + 1) % ST, 0);
                HG7_MMA(1);
            }
        }
    }
    else
    {
        for (int kt = 0; kt < nk; ++kt)
        {
            const int s = kt % ST, sn = (kt + ST - 1) % ST, s1 = (kt + 1) % ST;
            const bool more = kt + ST - 1 < nk;
            HG7_LD(1, s, 1);
            if (more) { HG7_CA(sn, ko); HG7_CB(sn, ko, 0, NB / 2); }
            HG7_MMA(0);
            if (more) HG7_CB(sn, ko, NB / 2, NB);
            ko += BK * 2;
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2));
            __syncthreads();
            if (kt + 1 < nk) HG7_LD(0, s1, 0);
            HG7_MMA(1);
        }
    }
#undef HG7_LD
#undef HG7_CA
#undef HG7_CB
#undef HG7_MMA
    const int gid = lane >> 2, q = lane & 3;
    const bool vec = ((ldy | n_off) & 1) == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int r = m0 + wm + i * 16 + gid, cn = n0 + wn + j * 8 + 2 * q;
            if (cn >= N) continue;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
            {
                const int rw = r + hh * 8;
                if (rw >= M) continue;
                float* yp = y + (size_t) rw * ldy + n_off + cn;
                if (vec && cn + 1 < N) *(float2*) yp = make_float2(c[i][j][hh * 2], c[i][j][hh * 2 + 1]);
                else { yp[0] = c[i][j][hh * 2]; if (cn + 1 < N) yp[1] = c[i][j][hh * 2 + 1]; }
            }
        }
}
#define HG7K(NAME, BM, BN, ST) \
    extern "C" __global__ void __launch_bounds__((BM / 64) * (BN / 64) * 32) NAME(const half* __restrict__ x, Hg4Segs sg, int M, int K, int TN, int P) \
    { hg7_body<BM, BN, ST, false, false>(x, sg, M, K, TN, P); }
HG7K(gg_hg7_256, 128, 256, 4)
HG7K(gg_hg7_128, 128, 128, 3)
// bf16 x and W (the bit patterns travel as half through the same tiles; only the MMA differs)
#define HG7KB(NAME, BM, BN, ST) \
    extern "C" __global__ void __launch_bounds__((BM / 64) * (BN / 64) * 32) NAME(const half* __restrict__ x, Hg4Segs sg, int M, int K, int TN, int P) \
    { hg7_body<BM, BN, ST, false, false, true>(x, sg, M, K, TN, P); }
HG7KB(gg_hg7bf_256, 128, 256, 4)
HG7KB(gg_hg7bf_128, 128, 128, 3)
// split-K (cuda L-205; grid (tiles, KS)): the HC down + inject GEMM (prefill.rs hc_g7_rows). CUTLASS's / cuBLAS's
// 128x256_32x3 tile and its serial split-K epilogue were measured at 1,024 rows and lost (LOG L-205)
#define HG7KS(NAME, BM, BN, ST) \
    extern "C" __global__ void __launch_bounds__((BM / 64) * (BN / 64) * 32) NAME(const half* __restrict__ x, Hg4Segs sg, int M, int K, int TN, int P, int KS, long zs) \
    { hg7_body<BM, BN, ST, false, false>(x, sg, M, K, TN, P, KS, zs); }
HG7KS(gg_hg7s_128_3, 128, 128, 3)
extern "C" __global__ void gg_f32_to_bf16(const float* __restrict__ x, long n, __nv_bfloat16* __restrict__ y)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}

// BESPOKE_GQ_CHUNK (cuda L-170): the fused gate / up and down bodies walking an expert's rows MQ at a time, for wide
// windows on a small-MQ kernel (decode experts hold ~1.5 rows; the 8-row kernel's registers cost occupancy). Separate
// copies: the loop in the original bodies made the capped 2-row kernel spill (396 B) and the 8-row one (72 B).
template <int T, int MQ, bool G = false> __device__ __forceinline__ void gq_moe_guq_body_c_u(const int* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ uq,
                                                         const int* __restrict__ un, const unsigned long long* __restrict__ addr, int nr,
                                                         long gate_bytes, long row_bytes, int K, int N, int* __restrict__ hq,
                                                         float* __restrict__ hd, const int* __restrict__ rec_u, int phase, int u,
                                                         const unsigned long long* tab, float (*sh)[32])
{
    constexpr int L = 16, KK = 2560;
    const int cnt = un[u];
    if (cnt == 0 || rec_u[u] == -2) return;
    if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
    const int g = threadIdx.x / L, sl = threadIdx.x % L;
    const int n = blockIdx.x * 32 + g;
    const unsigned char* base = (const unsigned char*) addr[u];
    const unsigned char* grow = base + (size_t) n * row_bytes;
    const unsigned char* urow = grow + gate_bytes;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int j0 = 0; j0 < cnt; j0 += MQ)
    {
        const int cc = cnt - j0 < MQ ? cnt - j0 : MQ;
        int qs[MQ];
#pragma unroll
        for (int j = 0; j < MQ; ++j) qs[j] = j < cc ? uq[u * GQ_MAXQ + j0 + j] / nr : 0;
        float gs[MQ] = {0.f}, us[MQ] = {0.f};
        constexpr int NI = KK / 32 / L;
#pragma unroll
        for (int it = 0; it < NI; ++it)
        {
            const int sb = sl + it * L;
            if constexpr (T == GT_IQ2_S)
            {
                // IQ2_S: gate and up decoded back to back (more 8-byte codebook loads in flight; reusing one weight array
                // was 9 % slower here, ncu clock-locked, cuda L-232); the other types reuse it (fewer registers)
                int wg[8], wu[8];
                float g0, g1, u0, u1;
                wunit32m<T, G>(grow, sb, wg, g0, g1, tab);
                wunit32m<T, G>(urow, sb, wu, u0, u1, tab);
#pragma unroll
                for (int j = 0; j < MQ; ++j)
                {
                    if (j >= cc) break;
                    const int* xr = xq + (size_t) qs[j] * (KK / 4) + 8 * sb;
                    const float dx = xd[(size_t) qs[j] * (KK / 32) + sb];
                    dot32(wg, xr, g0, g1, dx, gs[j]);
                    dot32(wu, xr, u0, u1, dx, us[j]);
                }
            }
            else
            {
                int w[8];
                float s0, s1;
                wunit32m<T, G>(grow, sb, w, s0, s1, tab);
#pragma unroll
                for (int j = 0; j < MQ; ++j)
                {
                    if (j >= cc) break;
                    dot32(w, xq + (size_t) qs[j] * (KK / 4) + 8 * sb, s0, s1, xd[(size_t) qs[j] * (KK / 32) + sb], gs[j]);
                }
                wunit32m<T, G>(urow, sb, w, s0, s1, tab);
#pragma unroll
                for (int j = 0; j < MQ; ++j)
                {
                    if (j >= cc) break;
                    dot32(w, xq + (size_t) qs[j] * (KK / 4) + 8 * sb, s0, s1, xd[(size_t) qs[j] * (KK / 32) + sb], us[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < MQ; ++j)
        {
            if (j >= cc) break;
            const float a = group_sum<L>(gs[j]), b = group_sum<L>(us[j]);
            if (sl == 0) sh[j][g] = a / (1.f + __expf(-a)) * b;
        }
        __syncthreads();
        if (warp < cc && warp < MQ)
        {
            const float v = sh[warp][lane];
            float m = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
            const float d = m / 127.f;
            const int q = d > 0.f ? __float2int_rn(v / d) : 0;
            unsigned w = (unsigned) (q & 0xff) << (8 * (lane & 3));
            w |= __shfl_xor_sync(0xffffffff, w, 1);
            w |= __shfl_xor_sync(0xffffffff, w, 2);
            const size_t row = (size_t) uq[u * GQ_MAXQ + j0 + warp];
            if ((lane & 3) == 0) hq[row * (N / 4) + blockIdx.x * 8 + lane / 4] = (int) w;
            if (lane == 0) hd[row * (N / 32) + blockIdx.x] = d;
        }
        if (j0 + MQ < cnt) __syncthreads();   // sh is rewritten only when another chunk follows
    }
}
template <int T, int MQ, bool G = false> __device__ __forceinline__ void gq_moe_guq_body_c(const int* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ uq,
                                                         const int* __restrict__ un, const unsigned long long* __restrict__ addr, int nr,
                                                         long gate_bytes, long row_bytes, int K, int N, int* __restrict__ hq,
                                                         float* __restrict__ hd, const int* __restrict__ rec_u, int phase)
{
    __shared__ unsigned long long tab[GqTab<T>::words];
    __shared__ float sh[MQ][32];
    if (phase >= 16)
    {
        if constexpr (!G && GqTab<T>::words > 1) { gq_tab_load<T>(tab); __syncthreads(); }
        for (int u_ = blockIdx.y; u_ < (phase >> 4); u_ += gridDim.y)
        {
            gq_moe_guq_body_c_u<T, MQ, G>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hq, hd, rec_u, 1, u_, tab, sh);
            __syncthreads();
        }
    }
    else
    {
        const int u = blockIdx.y;
        const int cnt = un[u];
        if (cnt == 0 || rec_u[u] == -2) return;
        if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
        if constexpr (!G && GqTab<T>::words > 1) { gq_tab_load<T>(tab); __syncthreads(); }
        gq_moe_guq_body_c_u<T, MQ, G>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hq, hd, rec_u, phase, u, tab, sh);
    }
}
template <int T, int L, int MQ, int KK> __device__ __forceinline__ void gq_moe_dn_body_c_u(const int* __restrict__ hq, const float* __restrict__ hd, const int* __restrict__ uq,
                                                       const int* __restrict__ un, const unsigned long long* __restrict__ addr,
                                                       long down_off, long row_bytes, int K, int N, float* __restrict__ yd,
                                                       const int* __restrict__ rec_u, int phase, int u, const unsigned long long* tab)
{
    const int cnt = un[u];
    if (cnt == 0 || addr[u] == 0) return;   // addr 0: the CPU tier's
    if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
    const int n = blockIdx.x * (256 / L) + threadIdx.x / L, sl = threadIdx.x % L;
    const bool live = n < N;
    const unsigned char* row = (const unsigned char*) addr[u] + down_off + (size_t) (live ? n : 0) * row_bytes;
    // the expert's rows MQ at a time (BESPOKE_GQ_CHUNK, as gq_moe_guq_body)
    for (int j0 = 0; j0 < cnt; j0 += MQ)
    {
        const int cc = cnt - j0 < MQ ? cnt - j0 : MQ;
        int qs[MQ];
#pragma unroll
        for (int j = 0; j < MQ; ++j) qs[j] = j < cc ? uq[u * GQ_MAXQ + j0 + j] : 0;
        float acc[MQ] = {0.f};
        constexpr int NI = KK > 0 ? (KK / 32 + L - 1) / L : 1;
        if (live)
#pragma unroll
            for (int it = 0; it < (KK > 0 ? NI : (K / 32 + L - 1) / L); ++it)
            {
                const int sb = sl + it * L;
                if (sb >= K / 32) break;
                int w[8];
                float s0, s1;
                wunit32m<T>(row, sb, w, s0, s1, tab);
#pragma unroll
                for (int j = 0; j < MQ; ++j)
                {
                    if (j >= cc) break;
                    dot32(w, hq + (size_t) qs[j] * (K / 4) + 8 * sb, s0, s1, hd[(size_t) qs[j] * (K / 32) + sb], acc[j]);
                }
            }
#pragma unroll
        for (int j = 0; j < MQ; ++j)
        {
            if (j >= cc) break;
            const float v = group_sum<L>(acc[j]);
            if (live && sl == 0) yd[(size_t) qs[j] * N + n] = v;
        }
    }
}
template <int T, int L, int MQ, int KK> __device__ __forceinline__ void gq_moe_dn_body_c(const int* __restrict__ hq, const float* __restrict__ hd, const int* __restrict__ uq,
                                                       const int* __restrict__ un, const unsigned long long* __restrict__ addr,
                                                       long down_off, long row_bytes, int K, int N, float* __restrict__ yd,
                                                       const int* __restrict__ rec_u, int phase)
{
    __shared__ unsigned long long tab[GqTab<T>::words];
    if (phase >= 16)
    {
        if constexpr (GqTab<T>::words > 1) { gq_tab_load<T>(tab); __syncthreads(); }
        for (int u_ = blockIdx.y; u_ < (phase >> 4); u_ += gridDim.y)
            gq_moe_dn_body_c_u<T, L, MQ, KK>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, 1, u_, tab);
    }
    else
    {
        const int u = blockIdx.y;
        const int cnt = un[u];
        if (cnt == 0 || addr[u] == 0) return;
        if (phase != 2 && ((rec_u[u] >= 0) != (phase == 1))) return;
        if constexpr (GqTab<T>::words > 1) { gq_tab_load<T>(tab); __syncthreads(); }
        gq_moe_dn_body_c_u<T, L, MQ, KK>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, phase, u, tab);
    }
}
template <int T, int MQ> __device__ void gq_moe_dn_t_c(const int* __restrict__ hq, const float* __restrict__ hd, const int* __restrict__ uq,
                                               const int* __restrict__ un, const unsigned long long* __restrict__ addr,
                                               long down_off, long row_bytes, int K, int N, float* __restrict__ yd,
                                               const int* __restrict__ rec_u, int phase)
{
    if (K == 640) gq_moe_dn_body_c<T, 8, MQ, 640>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, phase);
    else if (gq_lanes(K) == 16) gq_moe_dn_body_c<T, 16, MQ, 0>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, phase);
    else gq_moe_dn_body_c<T, 8, MQ, 0>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, phase);
}
#define GQ_CHUNK_KERNELS_MQ(NAME, T, MQ)                                                                                          \
    extern "C" __global__ void __launch_bounds__(512) gq_moe_guq_##NAME##_##MQ##_c(const int* xq, const float* xd, const int* uq, \
                                                const int* un, const unsigned long long* addr, int nr, long gate_bytes,         \
                                                long row_bytes, int K, int N, int* hq, float* hd, const int* rec_u, int phase)  \
    { gq_moe_guq_body_c<T, MQ>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, hq, hd, rec_u, phase); }                  \
    extern "C" __global__ void __launch_bounds__(256) gq_moe_dn_##NAME##_##MQ##_c(const int* hq, const float* hd, const int* uq,  \
                                                const int* un, const unsigned long long* addr, long down_off, long row_bytes,   \
                                                int K, int N, float* yd, const int* rec_u, int phase)                             \
    { gq_moe_dn_t_c<T, MQ>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd, rec_u, phase); }
#define GQ_CHUNK_KERNELS(NAME, T) GQ_CHUNK_KERNELS_MQ(NAME, T, 2) GQ_CHUNK_KERNELS_MQ(NAME, T, 4)
GQ_CHUNK_KERNELS(iq2_s, GT_IQ2_S)
GQ_CHUNK_KERNELS(iq3_xxs, GT_IQ3_XXS)
GQ_CHUNK_KERNELS(iq4_xs, GT_IQ4_XS)
GQ_CHUNK_KERNELS(iq4_nl, GT_IQ4_NL)
GQ_CHUNK_KERNELS(q2_0, GT_Q2_0)

// route_warp (flashnext.cu) bit for bit, as a device body for gq_route_plan: one warp per row, n == 512, k <= 16.
__device__ __forceinline__ void gq_route_warp_body(const float* __restrict__ logits, int n, int k, int* __restrict__ idx,
                                                         float* __restrict__ wts, int ld, int rows)
{
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    logits += (size_t) r * (ld > 0 ? ld : n);
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = logits[lane + 32 * i];
    float m = v[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) m = fmaxf(m, v[i]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    float e[16], z = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        e[i] = expf(v[i] - m);
        float w = e[i];
        for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffff, w, o);
        z += w;
    }
    float p[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) p[i] = e[i] / z;
    float sel = 0.f, tot = 0.f;
    int myi = 0;
    for (int j = 0; j < k; ++j)
    {
        float bv = p[0];
        int bi = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i)
            if (p[i] > bv) { bv = p[i]; bi = lane + 32 * i; }
        for (int o = 16; o > 0; o >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == lane)
        {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (i == (bi >> 5)) p[i] = -1.f;
        }
        tot += bv;
        if (j == lane) { sel = bv; myi = bi; }
    }
    if (lane < k)
    {
        idx[(size_t) r * k + lane] = myi;
        wts[(size_t) r * k + lane] = sel / tot;
    }
}

// cuda L-182: a verify window's MoE head in ONE launch (one 256-thread block, rows <= 8): route_warp -> the last row's
// routing record -> the CPU doorbell (host != null) -> gq_uplan2 -> the last row's staging record. The same bodies in
// the same order as the five separate graph nodes (route_warp, memcpy, gq_cpu_doorbell, gq_uplan2, memcpy): every output
// bit-identical, four dependent nodes (~2 us each) fewer per layer, and the CPU tier's doorbell rings earlier.
extern "C" __global__ void __launch_bounds__(256) gq_route_plan(
    const float* __restrict__ logits, int n, int k, int* __restrict__ idx, float* __restrict__ wts, int ld, int rows, int* __restrict__ last_idx,
    const float* __restrict__ x, int h, int l, const int* __restrict__ resid, volatile int* host, unsigned* __restrict__ seq,
    const unsigned long long* __restrict__ slot_tab, const unsigned long long* __restrict__ stage_tab, int* __restrict__ stage_ctr,
    int n_stage, unsigned long long store, const unsigned long long* __restrict__ range_off, int n_exp, int* __restrict__ ue,
    int* __restrict__ uq, int* __restrict__ un, unsigned long long* __restrict__ addr, int* __restrict__ rec_u, int* __restrict__ rec,
    int cpu_cap, int pcie_num, const volatile unsigned* ab, int pcie_num_b, int* __restrict__ last_rec)
{
    const int nq = rows * k;
    gq_route_warp_body(logits, n, k, idx, wts, ld, rows);
    __syncthreads();
    if (last_idx && threadIdx.x < k) last_idx[threadIdx.x] = idx[(rows - 1) * k + threadIdx.x];
    if (host) gq_cpu_doorbell_body(idx, nq, x, rows, h, l, resid, n_exp, host, seq);
    __syncthreads();
    gq_uplan2_body(idx, nq, resid, slot_tab, stage_tab, stage_ctr, n_stage, store, range_off, l, n_exp, ue, uq, un, addr, rec_u, rec,
                   cpu_cap, pcie_num, ab, pcie_num_b);
    __syncthreads();
    if (last_rec && threadIdx.x < k) last_rec[threadIdx.x] = rec[(rows - 1) * k + threadIdx.x];
}

// gg_moe_hg8 (docs/plans/expert-gemm.md step 1): the grouped expert GEMM on hg7's mainloop with warp-specialized weight
// decode (the structure of Strata's native_ws_kernel, moe_fused_iq.cu, sized for sm_86's shared memory). 256 threads:
// warps 0-3 consume (warp tile 64 × 64 of the 128 routed rows × 128 weight rows tile, hg7_128's fragments and MMA
// order), warps 4-7 produce — producer p copies x row p of the item by cp.async and decodes weight row n0 + p (one
// 32-value unit per k step, gemm3's wunit32m and f16 rounding) into a ring of ST slots ({x, w} 128 × 32 f16 each,
// hg4_sw-swizzled). Per slot a "full" barrier (ids 1..ST: producers arrive, consumers wait) and an "empty" one (ids
// ST+1..2ST: the reverse). Persistent grid: block b takes work units b, b + grid, ... (unit = work item × 128-column
// block, item-major), the ring running across units so the next unit's decode overlaps the epilogue. Every
// accumulator sees the same f16 operands in the same k order as gemm3: identical output.
__device__ __forceinline__ void hg8_bar_sync(int id) { asm volatile("bar.sync %0, 256;\n" ::"r"(id) : "memory"); }
__device__ __forceinline__ void hg8_bar_arrive(int id) { asm volatile("bar.arrive %0, 256;\n" ::"r"(id) : "memory"); }
// hg8's weight units in two halves (Strata's issue / take split, moe_fused_iq.cu load_unit_l): hg8_raw loads a 32-value
// unit's bytes into registers (no use of them), hg8_dec turns them into wunit32m's int8 words and scales — the same
// values as wunit32m (same bytes, same arithmetic). IQ2_S, IQ3_XXS, IQ4_XS, IQ4_NL, Q2_0.
template <int T> struct Hg8Fmt { static constexpr bool on = false; };
template <> struct Hg8Fmt<GT_IQ2_S> { static constexpr bool on = true; };
template <> struct Hg8Fmt<GT_IQ3_XXS> { static constexpr bool on = true; };
template <> struct Hg8Fmt<GT_IQ4_XS> { static constexpr bool on = true; };
template <> struct Hg8Fmt<GT_IQ4_NL> { static constexpr bool on = true; };
template <> struct Hg8Fmt<GT_Q2_0> { static constexpr bool on = true; };
// hg8's raw-byte staging (coalesced): per producer warp, the next block group of its 32 rows is copied into shared
// memory by 4-byte cp.async (a warp copies one row's contiguous bytes per instruction; per-thread loads from rows
// 360-820 B apart touched 32 lines per warp load), double-buffered; GB bytes per group = SG k stages, STR words per
// staged row (odd: conflict-free reads across rows). IQ4_XS (136 B groups) does not fit beside the ring: per-thread loads.
template <int T> struct Hg8Grp { static constexpr bool on = false; static constexpr int GB = 0, SG = 1, STR = 1; };
template <> struct Hg8Grp<GT_IQ2_S> { static constexpr bool on = true; static constexpr int GB = 82, SG = 8, STR = 23; };
template <> struct Hg8Grp<GT_IQ3_XXS> { static constexpr bool on = true; static constexpr int GB = 98, SG = 8, STR = 27; };
template <> struct Hg8Grp<GT_IQ4_NL> { static constexpr bool on = true; static constexpr int GB = 72, SG = 4, STR = 22; };   // even: 8-byte copies
template <> struct Hg8Grp<GT_Q2_0> { static constexpr bool on = true; static constexpr int GB = 36, SG = 4, STR = 11; };
template <int T> __device__ __forceinline__ void hg8_raw(const unsigned char* __restrict__ row, int sb, uint32_t* r)
{
    if constexpr (T == GT_IQ2_S)
    {
        const unsigned char* b = row + (sb >> 3) * 82;
        const int ib = sb & 7;
        r[0] = (uint32_t) (b[0] | (b[1] << 8)) | ((uint32_t) b[66 + ib] << 16) | ((uint32_t) b[74 + ib] << 24);
        r[1] = ld32(b + 2 + 4 * ib);
        r[2] = ld32(b + 34 + 4 * ib);
    }
    else if constexpr (T == GT_IQ3_XXS)
    {
        const unsigned char* b = row + (sb >> 3) * 98;
        const int ib = sb & 7;
        r[0] = (uint32_t) (b[0] | (b[1] << 8));
        r[1] = ld32(b + 2 + 8 * ib);
        r[2] = ld32(b + 6 + 8 * ib);
        r[3] = ld32(b + 66 + 4 * ib);
    }
    else if constexpr (T == GT_IQ4_NL)
    {
        const unsigned char* b = row + sb * 18;
        r[0] = (uint32_t) (b[0] | (b[1] << 8));
#pragma unroll
        for (int i = 0; i < 4; ++i) r[1 + i] = ld32(b + 2 + 4 * i);
    }
    else if constexpr (T == GT_IQ4_XS)
    {
        const unsigned char* b = row + (sb >> 3) * 136;
        const int ib = sb & 7;
        const int shv = b[2] | (b[3] << 8);
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((shv >> (2 * ib)) & 3) << 4);
        r[0] = (uint32_t) (b[0] | (b[1] << 8)) | ((uint32_t) ls << 16);
        const uint2 q0 = *(const uint2*) (b + 8 + 16 * ib), q1 = *(const uint2*) (b + 16 + 16 * ib);
        r[1] = q0.x; r[2] = q0.y; r[3] = q1.x; r[4] = q1.y;
    }
    else if constexpr (T == GT_Q2_0)
    {
        const unsigned char* b = row + (sb >> 1) * 18;
        r[0] = (uint32_t) (b[0] | (b[1] << 8));
        r[1] = ld32(b + 2 + (sb & 1) * 8);
        r[2] = ld32(b + 6 + (sb & 1) * 8);
    }
}
template <int T> __device__ __forceinline__ void hg8_dec(const uint32_t* r, int* w, float& s0, float& s1, const unsigned long long* tab)
{
    const float dh = __half2float(__ushort_as_half((unsigned short) (r[0] & 0xffffu)));
    if constexpr (T == GT_IQ2_S)
    {
        const unsigned qh = (r[0] >> 16) & 255u, sc = r[0] >> 24;
#pragma unroll
        for (int l = 0; l < 4; ++l)
        {
            const unsigned long long g = tab[((r[1] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
            const unsigned sg = r[2] >> (8 * l);
            w[2 * l] = sapply((unsigned) g, smask4(sg));
            w[2 * l + 1] = sapply((unsigned) (g >> 32), smask4(sg >> 4));
        }
        const float d = dh * 0.25f;
        s0 = d * (0.5f + (float) (sc & 15));
        s1 = d * (0.5f + (float) (sc >> 4));
    }
    else if constexpr (T == GT_IQ3_XXS)
    {
        const unsigned* grid = (const unsigned*) tab;
        const unsigned aux = r[3];
#pragma unroll
        for (int l = 0; l < 4; ++l)
        {
            const unsigned iw = l < 2 ? r[1] : r[2];
            const int sh = 16 * (l & 1);
            const unsigned sg = ksign_iq2xs((aux >> (7 * l)) & 127u);
            w[2 * l] = sapply_b(grid[(iw >> sh) & 255], sg);
            w[2 * l + 1] = sapply_b(grid[(iw >> (sh + 8)) & 255], sg >> 4);
        }
        s0 = s1 = dh * (0.5f + (float) (aux >> 28)) * 0.5f;
    }
    else if constexpr (T == GT_IQ4_NL || T == GT_IQ4_XS)
    {
        unsigned t0, t1, t2, t3;
        iq4_tab(t0, t1, t2, t3);
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int2 v = nib8(r[1 + i], t0, t1, t2, t3); w[i] = v.x; w[i + 4] = v.y; }
        s0 = s1 = T == GT_IQ4_XS ? dh * (float) ((int) (r[0] >> 16) - 32) : dh;
    }
    else if constexpr (T == GT_Q2_0)
    {
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const unsigned c = ((i < 4 ? r[1] : r[2]) >> (8 * (i & 3))) & 255u;
            w[i] = (int) __vsub4((c | (c << 6) | (c << 12) | (c << 18)) & 0x03030303u, 0x01010101u);
        }
        s0 = s1 = dh;
    }
}
// signed byte k of w as a float, exactly, on the full-rate pipes (sign-extended by a shift pair, added to the bits of
// 1.5 · 2^23, which is then subtracted) instead of I2F.S8 (the quarter-rate conversion pipe: 32 a unit made hg8's
// producers the limit)
__device__ __forceinline__ float hg8_s8f(unsigned w, int k)
{
    const int e = ((int) (w << (24 - 8 * k))) >> 24;
    return __int_as_float(0x4B400000 + e) - 12582912.0f;
}
// hg8's per-unit metadata (shared memory, after the staged raw groups) and the producers' own barrier (id 15, 128)
struct Hg8Meta
{
    unsigned long long w;
    int rows, pad;
    int gi[128];
};
template <int T, int ST> __host__ __device__ constexpr int hg8_meta_off()
{
    return ((ST * 2 * 128 * 32 * 2 + GqTab<T>::words * 8 + (Hg8Grp<T>::on ? 2 * 128 * Hg8Grp<T>::STR * 4 : 0)) + 15) & ~15;
}
template <int N> struct Hg8C { static constexpr int value = N; };
// prmt.b32 without __byte_perm's selector masking (callers pass selector nibbles 0..7 only), and a byte blend
__device__ __forceinline__ unsigned hg8_prmt(unsigned a, unsigned b, unsigned s)
{
    unsigned d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
    return d;
}
__device__ __forceinline__ unsigned hg8_blend(unsigned a, unsigned b, unsigned m) { return (a & ~m) | (b & m); }
__device__ __forceinline__ void hg8_pbar() { asm volatile("bar.sync 15, 128;\n" ::: "memory"); }
// A unit's 32 weights as 16 f16 pairs (value order), from its raw bytes: hw[2i] = (4i, 4i + 1), hw[2i + 1] = (4i + 2,
// 4i + 3), each half(scale * code) as gemm3 rounds it.
// IQ4_NL (one scale d per 32 values, 16 fixed codes): the 16 possible weights half(d · kv[n]) once per unit (16 products
// instead of 32), split into low / high byte planes; each 4 nibbles then look both planes up with one shared
// byte-permute selector (nib_table's method) and interleave. The same products and rounding: the same bits.
template <int T> __device__ __forceinline__ void hg8_half(const uint32_t* r, const unsigned long long* tab, uint32_t* hw)
{
    if constexpr (T == GT_IQ4_NL)
    {
        const float d = __half2float(__ushort_as_half((unsigned short) (r[0] & 0xffffu)));
        const float kv[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};
        unsigned L[4], H[4];
#pragma unroll
        for (int g = 0; g < 4; ++g)
        {
            const half2 p0 = __floats2half2_rn(d * kv[4 * g], d * kv[4 * g + 1]), p1 = __floats2half2_rn(d * kv[4 * g + 2], d * kv[4 * g + 3]);
            const unsigned u0 = *(const unsigned*) &p0, u1 = *(const unsigned*) &p1;
            L[g] = __byte_perm(u0, u1, 0x6420u);
            H[g] = __byte_perm(u0, u1, 0x7531u);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            // nibble bits 0-2 pick within a codebook half (raw prmt: the selector nibbles are clean, so no masking),
            // bit 3 picks the half by a byte-mask blend shared by both planes
            const unsigned w = i < 4 ? r[1 + i] : (r[1 + i - 4] >> 4);
            const unsigned x = w & 0x07070707u, xs = x | (x >> 4);
            const unsigned sel = hg8_prmt(xs, 0u, 0x4420u);
            const unsigned msk = ((w >> 3) & 0x01010101u) * 0xFFu;
            const unsigned lo = hg8_blend(hg8_prmt(L[0], L[1], sel), hg8_prmt(L[2], L[3], sel), msk);
            const unsigned hi = hg8_blend(hg8_prmt(H[0], H[1], sel), hg8_prmt(H[2], H[3], sel), msk);
            hw[2 * i] = hg8_prmt(lo, hi, 0x5140u);
            hw[2 * i + 1] = hg8_prmt(lo, hi, 0x7362u);
        }
    }
    else if constexpr (T == GT_IQ2_S || T == GT_IQ3_XXS)
    {
        // Codebook formats with separate signs: the grid bytes are magnitudes (IQ2_S {8, 25, 43}: v >> 4 = 0..2;
        // IQ3_XXS {4, 12, ..., 62}: v >> 3 = 0..7). The positive products half(s · m) once per scale, as low / high byte
        // planes; 4 values = one byte permute per plane, the sign as an XOR of the f16 sign bit (rounding is symmetric:
        // half(s · (−m)) = −half(s · m), as gemm3's s · (float) (−m) rounds it).
        const float dh = __half2float(__ushort_as_half((unsigned short) (r[0] & 0xffffu)));
        float s0, s1;
        if constexpr (T == GT_IQ2_S)
        {
            const unsigned sc = r[0] >> 24;
            const float d = dh * 0.25f;
            s0 = d * (0.5f + (float) (sc & 15));
            s1 = d * (0.5f + (float) (sc >> 4));
        }
        else
            s0 = s1 = dh * (0.5f + (float) (r[3] >> 28)) * 0.5f;
        // planes: L[t] / H[t] = low / high bytes of entries 4t..4t+3 (IQ2_S: one word per scale, t = scale)
        constexpr int NP = T == GT_IQ2_S ? 1 : 2;
        unsigned L[2][NP], H[2][NP];
#pragma unroll
        for (int sci = 0; sci < (T == GT_IQ2_S ? 2 : 1); ++sci)
        {
            const float sv = sci ? s1 : s0;
#pragma unroll
            for (int t = 0; t < NP; ++t)
            {
                half2 pa, pb;
                if constexpr (T == GT_IQ2_S) { pa = __floats2half2_rn(sv * 8.f, sv * 25.f); pb = __floats2half2_rn(sv * 43.f, 0.f); }
                else
                {
                    const float m0 = (float) (4 + 32 * t), m1 = m0 + 8.f, m2 = m0 + 16.f, m3 = t ? 62.f : m0 + 24.f;
                    pa = __floats2half2_rn(sv * m0, sv * m1);
                    pb = __floats2half2_rn(sv * m2, sv * m3);
                }
                const unsigned ua = *(const unsigned*) &pa, ub = *(const unsigned*) &pb;
                L[sci][t] = __byte_perm(ua, ub, 0x6420u);
                H[sci][t] = __byte_perm(ua, ub, 0x7531u);
            }
        }
        if constexpr (T == GT_IQ3_XXS) { L[1][0] = L[0][0]; L[1][1] = L[0][1]; H[1][0] = H[0][0]; H[1][1] = H[0][1]; }
        const unsigned qh = (r[0] >> 16) & 255u;
#pragma unroll
        for (int l = 0; l < 4; ++l)
        {
            unsigned gw[2], sg;
            if constexpr (T == GT_IQ2_S)
            {
                const unsigned long long g = tab[((r[1] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
                gw[0] = (unsigned) g; gw[1] = (unsigned) (g >> 32);
                sg = r[2] >> (8 * l);
            }
            else
            {
                const unsigned* grid = (const unsigned*) tab;
                const unsigned iw = l < 2 ? r[1] : r[2];
                const int sh = 16 * (l & 1);
                gw[0] = grid[(iw >> sh) & 255]; gw[1] = grid[(iw >> (sh + 8)) & 255];
                sg = ksign_iq2xs((r[3] >> (7 * l)) & 127u);
            }
            const int sci = T == GT_IQ2_S ? (l >> 1) : 0;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
            {
                const unsigned x = T == GT_IQ2_S ? ((gw[hh] >> 4) & 0x03030303u) : ((gw[hh] >> 3) & 0x07070707u), xs = x | (x >> 4);
                const unsigned sel = hg8_prmt(xs, 0u, 0x4420u);
                const unsigned neg = smask4(sg >> (4 * hh)) & 0x80808080u;
                const unsigned lo = hg8_prmt(L[sci][0], NP > 1 ? L[sci][NP - 1] : 0u, sel);
                const unsigned hi = hg8_prmt(H[sci][0], NP > 1 ? H[sci][NP - 1] : 0u, sel) ^ neg;
                const int i = 2 * l + hh;
                hw[2 * i] = hg8_prmt(lo, hi, 0x5140u);
                hw[2 * i + 1] = hg8_prmt(lo, hi, 0x7362u);
            }
        }
    }
    else
    {
        int w8[8];
        float d0, d1;
        hg8_dec<T>(r, w8, d0, d1, tab);
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const float s = i < 4 ? d0 : d1;
            const unsigned wv = (unsigned) w8[i];
            const half2 a = __floats2half2_rn(s * hg8_s8f(wv, 0), s * hg8_s8f(wv, 1));
            const half2 b = __floats2half2_rn(s * hg8_s8f(wv, 2), s * hg8_s8f(wv, 3));
            hw[2 * i] = *(const uint32_t*) &a;
            hw[2 * i + 1] = *(const uint32_t*) &b;
        }
    }
}
template <int T, int ST>
__device__ __forceinline__ void hg8m_body(const GgWork* __restrict__ work, int n_items, const half* __restrict__ x, float* __restrict__ y,
                                          int N, int K, long row_bytes, const int* __restrict__ gidx, int fz = 0)
{
    constexpr int BM = 128, BN = 128, BK = 32, SA = BM * BK * 2, SS = 2 * SA;   // bytes: one tile, one slot
    extern __shared__ __align__(128) unsigned char hg8_smem[];
    unsigned long long* tab = (unsigned long long*) (hg8_smem + ST * SS);
    gq_tab_load<T>(tab);
    __syncthreads();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int NB = N / BN, total = n_items * NB, nk = K / BK;
    const int mine = (int) blockIdx.x < total ? (total - 1 - (int) blockIdx.x) / (int) gridDim.x + 1 : 0;
    const int qtotal = mine * nk;
    const uint32_t s0 = (uint32_t) __cvta_generic_to_shared(hg8_smem);
    if (warp >= 4)
    {
        // ---- producers: x row p and weight row n0 + p of each unit, over the block's flattened stage sequence q.
        // The x copies run D stages ahead (cp.async groups: one per stage, wait_group D before a slot is published);
        // the next stage's weight unit is decoded while those copies are in flight. Positions advance by counters (a
        // runtime division by nk cost ~20 instructions; the producers were issue-bound at ~535 instructions a stage).
        constexpr int D = 2;
        const int p = tid - 128, pw = p >> 5;
        // weight row p's 16-byte chunks in the tile (st.shared); x copies: lanes 4j..4j+3 take the four chunks of one
        // row (64 contiguous bytes), rows p / 4 + 32 i, i < 4 — a warp copy touches 8 rows, not 32
        uint32_t off[4], xoff[4];
        const int xc = p & 3;
#pragma unroll
        for (int c = 0; c < 4; ++c) off[c] = hg4_sw(p, c) * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) xoff[i] = hg4_sw((p >> 2) + 32 * i, xc) * 2;
        // Unit metadata in shared memory, a ring of 4: unit u's expert pointer and its 128 x row indices, written by the
        // producers two units ahead in phases (record at stage 0 of unit u - 2, row index at nk / 4, the shared-memory
        // write + a producer barrier at nk / 2), so no global load result is waited on at a unit change.
        Hg8Meta* meta = (Hg8Meta*) (hg8_smem + hg8_meta_off<T, ST>());
        auto unit_of = [&](int u) { return (int) blockIdx.x + u * (int) gridDim.x; };
        auto gi_of = [&](const GgWork& wk) { const int r = min(p, wk.rows - 1); return gidx ? gidx[wk.row0 + r] : wk.row0 + r; };
        auto mput = [&](int u, const GgWork& wk, int gi) {
            Hg8Meta& m = meta[u & 3];
            if (p == 0) { m.w = wk.w; m.rows = wk.rows; }
            m.gi[p] = gi;
        };
        // weight row of producer warp pw's first row in unit u — one division by NB per call. fz (fused SwiGLU, the gate /
        // up GEMM): a 128-column block is 64 features, warp pw's 32 rows gate (pw even) or up (pw odd) rows of features
        // 64 nb + 32 (pw >> 1) .. + 31, so a consumer warp's n-tiles j and j + 4 are gate and up of the same features
        auto wbase_of = [&](int u, int w) {
            const int nb = unit_of(u) % NB;
            const int r0 = fz ? (w & 1) * fz + 64 * nb + 32 * (w >> 1) : nb * BN + 32 * w;
            return (const unsigned char*) meta[u & 3].w + (size_t) r0 * row_bytes;
        };
        for (int u = 0; u < 2 && u < mine; ++u) { const GgWork wk = work[unit_of(u) / NB]; mput(u, wk, gi_of(wk)); }
        hg8_pbar();
        GgWork mw = {0, 0, 0};
        int mg = 0;
        const int nk4 = nk / 4, nk2 = nk / 2;
        constexpr bool GS = Hg8Grp<T>::on;
        constexpr int GB = Hg8Grp<T>::GB, SG = Hg8Grp<T>::SG, STR = Hg8Grp<T>::STR, NC = (GB + 2 + 3) / 4;
        static_assert(!GS || NC <= STR, "staged row stride");
        unsigned char* rawb = hg8_smem + ST * SS + GqTab<T>::words * 8;   // [2][128 rows][STR words]
        const uint32_t rawb_s = (uint32_t) __cvta_generic_to_shared(rawb);
        const int ngu = nk / SG;   // groups per unit
        // GS: group g of unit u (buffer buf) for this warp's 32 rows: (row, chunk) pairs flattened over the lanes (a warp
        // copy covers whole rows' contiguous bytes), positions stepped without divisions. Every row length is a
        // multiple of 4, so the group's misalignment is the rows' common one; 8-byte chunks when the group is 8-byte
        // aligned (IQ4_NL / Q2_0 down rows), else 4. At a unit's first group, the rows' slices into L2 as well.
        auto gcopy_cb = [&](const unsigned char* a0, uint32_t d0s, int nc, auto cbc) {
            constexpr int CB = decltype(cbc)::value;
            constexpr int W = CB / 4;                       // staged words per chunk
            int rr = lane / nc, c = lane - rr * nc;           // flat index lane, then + 32 a step
            const int drr = 32 / nc, dc = 32 - drr * nc;
            for (int f = lane; f < 32 * nc; f += 32)
            {
                asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(d0s + (rr * STR + c * W) * 4),
                             "l"(a0 + (size_t) rr * row_bytes + c * CB), "n"(CB));
                rr += drr; c += dc;
                if (c >= nc) { c -= nc; ++rr; }
            }
        };
        auto gcopy = [&](int u, int g, int buf) {
            const unsigned char* b0 = wbase_of(u, pw) + (size_t) g * GB;
            const uint32_t d0s = rawb_s + ((buf * 128 + pw * 32) * STR) * 4;
            if (g == 0)
                for (long o = 0; o < row_bytes; o += 128) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(b0 + (size_t) lane * row_bytes + o));
            const unsigned m = (unsigned) ((uintptr_t) b0 & 3);
            if (m == 0 && (((uintptr_t) b0 | (uintptr_t) row_bytes) & 7) == 0 && (GB & 7) == 0 && (STR & 1) == 0)
                gcopy_cb(b0, d0s, GB / 8, Hg8C<8>());
            else
                gcopy_cb(b0 - m, d0s, (int) (m + GB + 3) / 4, Hg8C<4>());
        };
        // copy position (stage cq = unit cu, step ck; ring slot cs)
        int cq = 0, cu = 0, ck = 0, cs = 0, xu = -1;
        const char* xr[4] = {nullptr, nullptr, nullptr, nullptr};
        auto copy = [&]() {
            if (cq < qtotal)
            {
                if (cu + 2 < mine)
                {
                    if (ck == 0) mw = work[unit_of(cu + 2) / NB];
                    if (ck == nk4) mg = gi_of(mw);
                    if (ck == nk2) { mput(cu + 2, mw, mg); hg8_pbar(); }
                }
                if (cq >= ST) hg8_bar_sync(1 + ST + cs);   // the consumers are done with the slot
                if (cu != xu)
                {
                    xu = cu;
                    const Hg8Meta& m = meta[cu & 3];
#pragma unroll
                    for (int i = 0; i < 4; ++i) xr[i] = (const char*) (x + (size_t) m.gi[(p >> 2) + 32 * i] * K) + xc * 16;
                }
                const uint32_t A = s0 + cs * SS;
                const size_t ko = (size_t) ck * BK * 2;
#pragma unroll
                for (int i = 0; i < 4; ++i) cp16u(A + xoff[i], xr[i] + ko);
            }
            // GS: a group's bytes travel with the x copy two stages before its first stage is decoded
            if constexpr (GS)
            {
                int k2 = ck + 2, u2 = cu;
                if (k2 >= nk) { k2 -= nk; ++u2; }
                if (cq + 2 < qtotal && k2 % SG == 0) gcopy(u2, k2 / SG, (u2 * ngu + k2 / SG) & 1);
            }
            asm volatile("cp.async.commit_group;\n" ::);
            ++cq;
            if (++ck == nk) { ck = 0; ++cu; }
            if (++cs == ST) cs = 0;
        };
        // decode position (stage dq = unit du, step dk); the decoding thread's weight row
        int du = -1, dk = 0;
        const unsigned char* wrow = nullptr;
        auto dpos = [&](int u, int k) {
            if (u != du)
            {
                du = u;
                wrow = wbase_of(u, pw) + (size_t) (p & 31) * row_bytes;
                // !GS: the unit's whole row slice into L2 at first touch (Strata's pf_l2 for the down rows)
                if constexpr (!GS)
                    for (long o = 0; o < row_bytes; o += 128) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(wrow + o));
            }
            dk = k;
        };
        // GS: stage (u, k)'s raw bytes from the staged group (the row's misalignment kept: the same bytes as from global)
        auto rawst = [&](int u, int k, uint32_t* r) {
            dpos(u, k);
            const int g = k / SG, buf = (u * ngu + g) & 1;
            const unsigned m = (unsigned) (((uintptr_t) wrow + (size_t) g * GB) & 3);
            const unsigned char* fake = rawb + ((size_t) (buf * 128 + p) * STR) * 4 + m - (size_t) g * GB;
            hg8_raw<T>(fake, k, r);
        };
        // !GS: raw bytes of stages q + 1 (ra), q + 2 (rb) and q + 3 (rc) in registers (position ru, rk). Stage q's f16
        // words in hn.
        uint32_t hn[16];
        uint32_t ra[5] = {0, 0, 0, 0, 0}, rb[5] = {0, 0, 0, 0, 0}, rc[5] = {0, 0, 0, 0, 0};
        int rq = 0, ru = 0, rk = 0;
        auto raw = [&](uint32_t* r) {
            if (rq < qtotal) { dpos(ru, rk); hg8_raw<T>(wrow, rk, r); }
            ++rq;
            if (++rk == nk) { rk = 0; ++ru; }
        };
        // next decode stage (q + 1) for GS
        int nu = 0, nkk = 0;
        if constexpr (GS)
        {
            if (qtotal > 0) gcopy(0, 0, 0);
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncwarp();
            if (qtotal > 0) { rawst(0, 0, ra); hg8_half<T>(ra, tab, hn); }
        }
        else
        {
            raw(ra);
            hg8_half<T>(ra, tab, hn);
            raw(ra);
            raw(rb);
            raw(rc);
        }
        if (++nkk == nk) { nkk = 0; ++nu; }
#pragma unroll
        for (int i = 0; i < D; ++i) copy();
        int qs = 0;   // q % ST
        for (int q = 0; q < qtotal; ++q)
        {
            copy();
            const uint32_t B = s0 + qs * SS + SA;
#pragma unroll
            for (int c = 0; c < 4; ++c)
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(B + off[c]), "r"(hn[4 * c]), "r"(hn[4 * c + 1]),
                             "r"(hn[4 * c + 2]), "r"(hn[4 * c + 3]) : "memory");
            if (q + 1 < qtotal)
            {
                if constexpr (GS)
                {
                    rawst(nu, nkk, ra);
                    hg8_half<T>(ra, tab, hn);
                    if (++nkk == nk) { nkk = 0; ++nu; }
                }
                else
                {
                    hg8_half<T>(ra, tab, hn);
#pragma unroll
                    for (int i = 0; i < 5; ++i) { ra[i] = rb[i]; rb[i] = rc[i]; }
                    raw(rc);
                }
            }
            asm volatile("cp.async.wait_group %0;\n" ::"n"(D) : "memory");   // stage q's x copy has landed
            if constexpr (GS) __syncwarp();   // the warp's staged groups are visible to every lane
            hg8_bar_arrive(1 + qs);   // the slot is full
            if (++qs == ST) qs = 0;
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        return;
    }
    // ---- consumers
    const int wm = (warp >> 1) * 64, wn = (warp & 1) * 64;
    const int ra = wm + (lane & 15), ca = lane >> 4, rb = wn + (lane & 7) + ((lane >> 4) << 3), cb = (lane >> 3) & 1;
    const uint32_t fA0 = hg4_sw(ra, ca) * 2, fA1 = hg4_sw(ra, ca + 2) * 2;
    const uint32_t fB0 = SA + hg4_sw(rb, cb) * 2, fB1 = SA + hg4_sw(rb, cb + 2) * 2;
    const int gid = lane >> 2, q4 = lane & 3;
    // hg7's fragment pipeline across the ring: the k-half 1 fragments of a stage load while its k-half 0 MMAs run, the
    // next stage's k-half 0 fragments (after its full barrier) while the k-half 1 MMAs run — across units too, so the
    // next unit's first barrier wait and fragment loads overlap this unit's last MMAs and epilogue
    uint32_t af[2][4][4], bf[2][4][4];
    auto ld = [&](int buf, uint32_t S, int kh) {
#pragma unroll
        for (int i = 0; i < 4; ++i) ldm4u(af[buf][i], S + (kh ? fA1 : fA0) + i * 1024);
#pragma unroll
        for (int j = 0; j < 4; ++j) ldm4u(bf[buf][j], S + (kh ? fB1 : fB0) + j * 1024);
    };
    int q = 0;
    if (qtotal > 0)
    {
        hg8_bar_sync(1);   // the first stage's slot is full
        ld(0, s0, 0);
    }
    for (int u = 0; u < mine; ++u)
    {
        const int wu = (int) blockIdx.x + u * (int) gridDim.x;
        const GgWork wk = work[wu / NB];
        const int n0 = (wu % NB) * BN;
        float c[4][8][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
        auto mma = [&](int buf) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    gg_mma16816(c[i][j], af[buf][i][0], af[buf][i][1], af[buf][i][2], af[buf][i][3], bf[buf][j >> 1][(j & 1) * 2],
                                bf[buf][j >> 1][(j & 1) * 2 + 1]);
        };
        int slot = q % ST;
        for (int kt = 0; kt < nk; ++kt, ++q)
        {
            const uint32_t S = s0 + slot * SS;
            ld(1, S, 1);
            mma(0);
            if (q + ST < qtotal) hg8_bar_arrive(1 + ST + slot);   // the slot is free (only when a producer waits for it)
            if (++slot == ST) slot = 0;
            if (q + 1 < qtotal)
            {
                hg8_bar_sync(1 + slot);
                ld(0, s0 + slot * SS, 0);
            }
            mma(1);
        }
        if (fz)
        {
            // fused SwiGLU: h = g / (1 + e^-g) · u (gg_swiglu_gu_h's expression on the same f32 values), f16 into the down
            // GEMM's input [rows][fz]; n-tile j < 4 holds gate and j + 4 up of features 64 nb + wn / 2 + 8 j + 2 q4, + 1
            half* act = (half*) y + (size_t) wk.row0 * fz;
            const int fb = (n0 >> 1) + (wn >> 1);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                    {
                        const int r = wm + i * 16 + gid + 8 * hh;
                        if (r >= wk.rows) continue;
                        const float g0 = c[i][j][2 * hh], g1 = c[i][j][2 * hh + 1], u0 = c[i][j + 4][2 * hh], u1 = c[i][j + 4][2 * hh + 1];
                        *(half2*) (act + (size_t) r * fz + fb + 8 * j + 2 * q4) =
                            __floats2half2_rn(g0 / (1.f + __expf(-g0)) * u0, g1 / (1.f + __expf(-g1)) * u1);
                    }
            continue;
        }
        // epilogue as float4 stores: for n-tile pair (2p, 2p + 1) an even lane takes its partner's pair of tile 2p, an
        // odd lane its partner's pair of tile 2p + 1 (one xor shuffle), so lane q4 holds columns 16p + 8 (q4 & 1) +
        // 4 (q4 >> 1) .. + 3 — half the store instructions (and L1 wavefronts) of float2 stores, the same values
        float* yw = y + (size_t) wk.row0 * N;
        const bool odd = q4 & 1;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int pp = 0; pp < 4; ++pp)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh)
                {
                    const float* A = &c[i][2 * pp][2 * hh];
                    const float* Bv = &c[i][2 * pp + 1][2 * hh];
                    const float s0v = odd ? A[0] : Bv[0], s1v = odd ? A[1] : Bv[1];
                    const float r0v = __shfl_xor_sync(0xffffffffu, s0v, 1), r1v = __shfl_xor_sync(0xffffffffu, s1v, 1);
                    const float4 v = odd ? make_float4(r0v, r1v, Bv[0], Bv[1]) : make_float4(A[0], A[1], r0v, r1v);
                    const int r = wm + i * 16 + gid + 8 * hh, cn = n0 + wn + 16 * pp + 8 * (q4 & 1) + 4 * (q4 >> 1);
                    if (r < wk.rows) *(float4*) (yw + (size_t) r * N + cn) = v;
                }
    }
}
#define GG_MOE_HG8(NAME, T)                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256, 1) gg_moe_hg8_##NAME(const GgWork* work, int n_items, const half* x, float* y, \
                                                                          int N, int K, long row_bytes, const int* gidx, int fz)   \
    { hg8m_body<T, 4>(work, n_items, x, y, N, K, row_bytes, gidx, fz); }
GG_MOE_HG8(iq2_s, GT_IQ2_S)
GG_MOE_HG8(iq3_xxs, GT_IQ3_XXS)
GG_MOE_HG8(iq4_xs, GT_IQ4_XS)
GG_MOE_HG8(iq4_nl, GT_IQ4_NL)
GG_MOE_HG8(q2_0, GT_Q2_0)
