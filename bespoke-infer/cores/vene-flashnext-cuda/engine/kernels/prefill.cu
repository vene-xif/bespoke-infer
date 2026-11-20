// Prefill kernels for Flash Next: batched over a ubatch of T tokens. Tensor-core GEMMs (WMMA, f16 inputs, f32
// accumulate) for EXL3 and dense f16 weights, row-batched norms / hyper-connections, sequential Gated DeltaNet
// scan, batched attention. Checked against the decode kernels (same math) and the CPU reference.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>
#include <float.h>

// RoPE scaling (YaRN; ggml rope_yarn as in Strata's include/strata/kernels/rope_scaling.hpp): process constants set
// once at load, before any graph capture (Engine / PrefillKernels write g_rope). on == 0: the trained angles, exactly
// the code before scaling existed. `ang` = the site's trained angle (pos * inv_freq of pair i), rot = rotated dims.
struct RopeYarn { int on; float freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, orig_ctx; };
__constant__ RopeYarn g_rope;

// q8 KV cache (WORKPLAN Q.2, Strata's kv_q8.hpp format and arithmetic): int8 codes with one fp16 scale per 64 values
// of a cell's KV head; scale = fp16_rn(max|x| / 127), code = clamp(rint(x / float(scale)), -127, 127), stored value
// x' = fp16_rn(code * float(scale)), quantized from the f32 value. g_kvq8 = 1 (set once at load): every K / V write
// stores x' (attention kernels unchanged) and a streamed layer's host copy holds per-cell records
// [nkv * hd codes][nkv * hd / 64 fp16 scales]. 0: fp16 K / V, as before.
__constant__ int g_kvq8;
// D.S.W13 A7 / neon #2.1b: g_qsaf16 = 1 (BESPOKE_QSA_F16=1, set once at load) stores pooled block keys in fp16
// (half the VRAM and half the DRAM read bandwidth in qsa_score_*; 0 = f32 as before).
__constant__ int g_qsaf16;
__device__ __forceinline__ void qsa_bk_store(float* block_keys, size_t idx, float v)
{
    if (g_qsaf16) reinterpret_cast<half*>(block_keys)[idx] = __float2half_rn(v);
    else block_keys[idx] = v;
}
__device__ __forceinline__ float4 qsa_bk_load4(const float* block_keys, size_t b, int ihd, int lane)
{
    if (g_qsaf16)
    {
        uint2 h = ((const uint2*) (reinterpret_cast<const half*>(block_keys) + b * ihd))[lane];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return ((const float4*) (block_keys + b * ihd))[lane];
}
#define KVQ_G 64
__device__ __forceinline__ size_t kvq_rec(int nkv, int hd) { return (size_t) nkv * hd + (size_t) nkv * (hd / KVQ_G) * 2; }
// x: this thread's value of a 64-thread-aligned group (threads d .. d of a block, group = d / 64); red: 8+ floats of
// shared memory; every thread of the block must call it (it synchronizes). Returns the code; *sbits the scale bits.
__device__ __forceinline__ int kvq_quant(float x, int d, float* red, unsigned short* sbits)
{
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __syncthreads();
    if ((d & 31) == 0) red[d >> 5] = a;
    __syncthreads();
    const int w = (d >> 5) & ~1;
    const float amax = fmaxf(red[w], red[w + 1]);
    const half sh = __float2half_rn(amax / 127.0f);
    const float sf = __half2float(sh);
    int q = 0;
    if (sf > 0.0f)
    {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    *sbits = __half_as_ushort(sh);
    return q;
}
__device__ __forceinline__ half kvq_deq(int q, unsigned short sbits) { return __float2half_rn((float) q * __half2float(__ushort_as_half(sbits))); }
__device__ __forceinline__ void rope_sc(double ang, int i, int rot, float theta, float& sn, float& cs)
{
    if (!g_rope.on) { sn = (float) sin(ang); cs = (float) cos(ang); return; }
    double a = (double) g_rope.freq_scale * ang, m = g_rope.attn_factor;
    if (g_rope.ext_factor != 0.f)
    {
        // Correction window in pair indices (ggml_rope_yarn_corr_dims): pairs below lo keep the trained angle, above hi
        // interpolate, the ramp blends; the magnitude correction 1 + 0.1 ln(1 / freq_scale) rides on the correction.
        const double lb = 2.0 * log((double) theta), pi2 = 6.283185307179586;
        const double lo = fmax(floor(rot * log((double) g_rope.orig_ctx / ((double) g_rope.beta_fast * pi2)) / lb), 0.0);
        const double hi = fmin(ceil(rot * log((double) g_rope.orig_ctx / ((double) g_rope.beta_slow * pi2)) / lb), (double) (rot - 1));
        const double y = ((double) i - lo) / fmax(0.001, hi - lo);
        const double ramp = (1.0 - fmin(fmax(y, 0.0), 1.0)) * g_rope.ext_factor;
        a = a * (1.0 - ramp) + ang * ramp;
        m *= 1.0 + 0.1 * log(1.0 / (double) g_rope.freq_scale);
    }
    sn = (float) (sin(a) * m);
    cs = (float) (cos(a) * m);
}
using namespace nvcuda;

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu_(float x) { return x * sigm(x); }
__device__ __forceinline__ float softplus_(float x) { return x > 20.f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float ldw(const void* w, int wtype, size_t i)
{
    if (wtype == 5) __trap(); // packed 2-D weights only reach load_w8 (W0c / W0d)
    return wtype == 0 ? __half2float(((const half*) w)[i]) : __bfloat162float(((const __nv_bfloat16*) w)[i]);
}

struct Exl3Desc
{
    const uint16_t* trellis;
    const half* suh;
    const half* svh;
    int k, n, words, ka, half_k, cb;
    int phase;
    int pad_;
};

__device__ __forceinline__ half decode_state(uint32_t x, int cb)
{
    if (cb == 2)
    {
        x *= 0x83DCD12Du;
        uint32_t sum = __dp4a(x, 0x01010101u, 0x6400u);
        return __hfma(__ushort_as_half((unsigned short) sum), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
    }
    if (cb == 1) x *= 0xCBAC1FEDu;
    else { x *= 89226354u; x += 64248484u; }
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    return __hadd(__ushort_as_half((unsigned short) (x & 0xffff)), __ushort_as_half((unsigned short) (x >> 16)));
}

__device__ __forceinline__ int end_bit(int p, int ka, int half_k)
{
    if (!half_k) return (p + 1) * ka;
    int bits2 = 2 * ka + 1;
    return (p & 1) ? ((p + 1) >> 1) * bits2 : (p >> 1) * bits2 + ka;
}

__device__ __forceinline__ int perm_cell(int p)
{
    int t = p >> 3, j = p & 7;
    int r = (t & 3) * 2 + ((j & 1) ? 1 : 0) + ((j & 2) ? 8 : 0);
    int c = (t >> 2) + ((j & 4) ? 8 : 0);
    return r * 16 + c;
}

// ------------------------------------------------------------------------------------------------ rotations

// xr[t, :] = f16(H128(x[t, :] ∘ suh)) for a row-gather list (rows == null: rows 0..T-1). grid (K/128, T), 128 thr.

// KV cache in f16: 8 consecutive values -> two float4 (one 16-byte load).
__device__ __forceinline__ void kv8(const half* __restrict__ p, float4& a, float4& b)
{
    uint4 u = *(const uint4*) p;
    float2 f0 = __half22float2(*(const half2*) &u.x), f1 = __half22float2(*(const half2*) &u.y);
    float2 f2 = __half22float2(*(const half2*) &u.z), f3 = __half22float2(*(const half2*) &u.w);
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

extern "C" __global__ void rot_rows_in(const float* __restrict__ x, int x_stride, const int* __restrict__ rows,
                                       const half* __restrict__ suh, half* __restrict__ xr, int k)
{
    __shared__ float s[128];
    int t = blockIdx.y, i = threadIdx.x, off = blockIdx.x * 128;
    int r = rows ? rows[t] : t;
    s[i] = x[(size_t) r * x_stride + off + i] * __half2float(suh[off + i]);
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float a = s[i], b = s[i ^ h];
        __syncthreads();
        s[i] = (i & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    xr[(size_t) t * k + off + i] = __float2half(s[i] * 0.08838834764831845f);
}

// y[t, :] = H128(y[t, :]) ∘ svh, in place. grid (N/128, T), 128 threads.
extern "C" __global__ void rot_rows_out(float* __restrict__ y, int n, const half* __restrict__ svh)
{
    __shared__ float s[128];
    int t = blockIdx.y, i = threadIdx.x, off = blockIdx.x * 128;
    float* yr = y + (size_t) t * n + off;
    s[i] = yr[i];
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float a = s[i], b = s[i ^ h];
        __syncthreads();
        s[i] = (i & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    yr[i] = s[i] * 0.08838834764831845f * __half2float(svh[off + i]);
}

// ------------------------------------------------------------------------------------------------ EXL3 GEMM

#define GM 64   // rows (tokens) per block
#define GN 64   // columns per block (4 EXL3 tiles)
// y[T, N] (f32) = xr[T, K] (f16, rotated) · Ŵ[K, N]. Block: 4 warps, 2x2 warp grid of 32x32 (2x2 WMMA 16x16).
// Per k-tile (16 rows of Ŵ): the block decodes 4 EXL3 tiles (16 x 64 weights) into shared memory (each warp one
// tile, a lane 8 steps), loads the 64 x 16 activation slab, and runs the MMAs.
extern "C" __global__ void exl3_gemm(const Exl3Desc* __restrict__ desc, const half* __restrict__ xr, float* __restrict__ y, int T)
{
    __shared__ __align__(32) half sA[GM][16 + 8];
    __shared__ __align__(32) half sB[16][GN + 8];
    const Exl3Desc d = *desc;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int n0 = blockIdx.x * GN, m0 = blockIdx.y * GM;
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    int nwords = d.words >> 1, total = d.words * 16;
    // This lane's 8 steps of tile column (n0/16 + warp): window positions, identical for every k-tile.
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8], cells[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
        cells[i] = perm_cell(lane * 8 + i);
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[a][b], 0.f);
    int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    int nt = n0 / 16 + warp;
    for (int kt = 0; kt < tiles_k; ++kt)
    {
        // A slab: 64 x 16 halves = 1024; 128 threads x 8.
        for (int i = threadIdx.x; i < GM * 16; i += blockDim.x)
        {
            int r = i / 16, c = i % 16;
            sA[r][c] = (m0 + r < T) ? xr[(size_t) (m0 + r) * d.k + kt * 16 + c] : __float2half(0.f);
        }
        // B slab: warp decodes tile (kt, nt).
        if (nt < tiles_n)
        {
            const uint32_t* tp = (const uint32_t*) (d.trellis + ((size_t) kt * tiles_n + nt) * d.words);
            uint32_t w0 = lane < nwords ? tp[lane] : 0u, w1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
            uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
            uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
            uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
            uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                uint32_t win = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
                int cell = cells[i];
                sB[cell >> 4][warp * 16 + (cell & 15)] = decode_state(win, d.cb);
            }
        }
        __syncthreads();
#pragma unroll
        for (int a = 0; a < 2; ++a)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sA[wm + a * 16][0], 16 + 8);
#pragma unroll
            for (int b = 0; b < 2; ++b)
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fb, &sB[0][wn + b * 16], GN + 8);
                wmma::mma_sync(acc[a][b], fa, fb, acc[a][b]);
            }
        }
        __syncthreads();
    }
    // Store via shared staging to guard the T edge.
    __shared__ float sC[4][16][16];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
        {
            wmma::store_matrix_sync(&sC[warp][0][0], acc[a][b], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32)
            {
                int r = m0 + wm + a * 16 + i / 16, c = n0 + wn + b * 16 + i % 16;
                if (r < T && c < d.n) y[(size_t) r * d.n + c] = sC[warp][i / 16][i % 16];
            }
            __syncwarp();
        }
}

// ------------------------------------------------------------------------------------------------ dense f16 GEMM

// y[T, out] = x[T, in] (f32 -> f16) · W[out, in]^T (f16, torch layout). 64x64 block tile, 4 warps of 32x32.
extern "C" __global__ void dense_gemm(const half* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int T, int out, int in)
{
    __shared__ __align__(32) half sA[GM][16 + 8];
    __shared__ __align__(32) half sB[16][GN + 8];
    __shared__ float sC[4][16][16];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int n0 = blockIdx.x * GN, m0 = blockIdx.y * GM;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[a][b], 0.f);
    int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    for (int k0 = 0; k0 < in; k0 += 16)
    {
        for (int i = threadIdx.x; i < GM * 16; i += blockDim.x)
        {
            int r = i / 16, c = i % 16;
            sA[r][c] = (m0 + r < T && k0 + c < in) ? __float2half(x[(size_t) (m0 + r) * in + k0 + c]) : __float2half(0.f);
        }
        for (int i = threadIdx.x; i < 16 * GN; i += blockDim.x)
        {
            int r = i / GN, c = i % GN;  // r: k, c: output
            sB[r][c] = (n0 + c < out && k0 + r < in) ? w[(size_t) (n0 + c) * in + k0 + r] : __float2half(0.f);
        }
        __syncthreads();
#pragma unroll
        for (int a = 0; a < 2; ++a)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sA[wm + a * 16][0], 16 + 8);
#pragma unroll
            for (int b = 0; b < 2; ++b)
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fb, &sB[0][wn + b * 16], GN + 8);
                wmma::mma_sync(acc[a][b], fa, fb, acc[a][b]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
        {
            wmma::store_matrix_sync(&sC[warp][0][0], acc[a][b], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32)
            {
                int r = m0 + wm + a * 16 + i / 16, c = n0 + wn + b * 16 + i % 16;
                if (r < T && c < out) y[(size_t) r * out + c] = sC[warp][i / 16][i % 16];
            }
            __syncwarp();
        }
}

// ------------------------------------------------------------------------------------------------ row-batched HC

// mixed[t, i] = mean_s sigmoid(up[t, s*h+i]) * normed[t, s*h+i]
extern "C" __global__ void hc_mix_rows(const float* __restrict__ normed, const float* __restrict__ up, float* __restrict__ mixed, int h, int hc, int T)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) T * h) return;
    size_t t = idx / h, i = idx % h;
    float a = 0.f;
    for (int s = 0; s < hc; ++s) a += sigm(up[t * hc * h + s * h + i]) * normed[t * hc * h + s * h + i];
    mixed[idx] = a / hc;
}

// hs[t, s*h+i] += out[t, i] * 2 sigmoid(inj[t, s] / hc)
extern "C" __global__ void hc_inject_rows(float* __restrict__ hs, const float* __restrict__ out, const float* __restrict__ inj, int h, int hc, int T)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) T * hc * h) return;
    size_t t = idx / (hc * h), s = (idx / h) % hc, i = idx % h;
    hs[idx] += out[t * h + i] * 2.f * sigm(inj[t * hc + s] / hc);
}

// flashnext.cu's bsum (same reduction tree)
__device__ float pf_bsum(float v)
{
    __shared__ float part[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) s += part[i];
    __syncthreads();
    return s;
}

// hc_inject_rows fused with the next rmsnorm_1p_g (cuda L-143): per (row, stream) group of h values,
// hs += out · 2 sigmoid(inj / hc) and y = hs / rms · (1 + w) — the same values, sum order and reduction as the two
// kernels (bit-identical). Grid T · hc, 1,024 threads. `src` (when non-null) is the pre-inject residual read instead of
// hs (hs is then written fresh: the next layer's copy-in fused).
// hc_norm16_rows (cuda L-148, Strata's gr_write_norm_rs): the hyper-connection norm writing the row's rsqrt scale and
// the normalized row as f16 (what the down / inject GEMMs read; dense_gemm3 rounded the f32 rows the same way) instead
// of f32 rows; hc_upmix2r recomputes the f32 value from hs · rs · (1 + w). With `out`: the inject first (as
// hc_inject_norm_rows; `src`: residual read from there, hs written). Same reduction as rmsnorm_1p_g (bit-identical).
extern "C" __global__ void __launch_bounds__(1024) hc_norm16_rows(float* __restrict__ hs, const float* __restrict__ src,
    const float* __restrict__ out, const float* __restrict__ inj, int h, int hc, const void* __restrict__ w, int wtype,
    float eps, float* __restrict__ rs, half* __restrict__ xn)
{
    const int g = blockIdx.x, t = g / hc, s = g % hc;
    const float* xs = (src ? src : hs) + (size_t) g * h;
    float* hw = hs + (size_t) g * h;
    float ss = 0.f;
    if (out)
    {
        const float sg = sigm(inj[t * hc + s] / hc);
        for (int i = threadIdx.x; i < h; i += blockDim.x) { const float v = xs[i] + out[(size_t) t * h + i] * 2.f * sg; hw[i] = v; ss += v * v; }
    }
    else
        for (int i = threadIdx.x; i < h; i += blockDim.x) { const float v = xs[i]; ss += v * v; }
    ss = pf_bsum(ss);
    const float r = rsqrtf(ss / h + eps);
    if (threadIdx.x == 0) rs[g] = r;
    const float* rd = out ? hw : xs;
    for (int i = threadIdx.x; i < h; i += blockDim.x) xn[(size_t) g * h + i] = __float2half_rn(rd[i] * r * (1.f + ldw(w, wtype, (size_t) s * h + i)));
}

// hc_norm16_v (HC2, cuda L-207; FlashInfer's FusedAddRMSNormKernel design): hc_norm16_rows with one float4 of the row
// per thread held in registers (h / 4 threads per (row, stream)): one global read (+ the inject), the sum of squares by
// warp xor trees and one warp over the warp sums, the f16 row written from registers (no second read). Same per-element
// expressions; the sum order differs (KL-gated). h % 4 == 0, h / 4 <= 1024.
extern "C" __global__ void __launch_bounds__(1024) hc_norm16_v(float* __restrict__ hs, const float* __restrict__ src,
    const float* __restrict__ out, const float* __restrict__ inj, int h, int hc, const void* __restrict__ w, int wtype,
    float eps, float* __restrict__ rs, half* __restrict__ xn)
{
    __shared__ float red[32];
    const int g = blockIdx.x, t = g / hc, s = g % hc, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* xs = (src ? src : hs) + (size_t) g * h;
    float4 v = __ldcs((const float4*) xs + tid);
    if (out)
    {
        const float sg = sigm(inj[t * hc + s] / hc);
        const float4 o = ((const float4*) (out + (size_t) t * h))[tid];
        v.x = v.x + o.x * 2.f * sg; v.y = v.y + o.y * 2.f * sg; v.z = v.z + o.z * 2.f * sg; v.w = v.w + o.w * 2.f * sg;
        ((float4*) (hs + (size_t) g * h))[tid] = v;
    }
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0)
    {
        float x = lane < (int) (blockDim.x >> 5) ? red[lane] : 0.f;
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) x += __shfl_xor_sync(0xffffffff, x, o2);
        if (lane == 0) red[0] = x;
    }
    __syncthreads();
    const float r = rsqrtf(red[0] / h + eps);
    if (tid == 0) rs[g] = r;
    const size_t i = (size_t) s * h + tid * 4;
    const half2 a = __floats2half2_rn(v.x * r * (1.f + ldw(w, wtype, i)), v.y * r * (1.f + ldw(w, wtype, i + 1)));
    const half2 b = __floats2half2_rn(v.z * r * (1.f + ldw(w, wtype, i + 2)), v.w * r * (1.f + ldw(w, wtype, i + 3)));
    *(uint2*) (xn + (size_t) g * h + tid * 4) = make_uint2(*(const uint32_t*) &a, *(const uint32_t*) &b);
}

// HC3 range check (BESPOKE_PF_HS_RANGE, debug): max |x| over n floats into *out (float bits; |x| >= 0 orders as uint)
extern "C" __global__ void hs_absmax(const float* __restrict__ x, long n, unsigned* __restrict__ out)
{
    float m = 0.f;
    for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) m = fmaxf(m, fabsf(x[i]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}

extern "C" __global__ void __launch_bounds__(1024) hc_inject_norm_rows(float* __restrict__ hs, const float* __restrict__ src,
    const float* __restrict__ out, const float* __restrict__ inj, int h, int hc, const void* __restrict__ w, int wtype,
    float eps, float* __restrict__ y)
{
    const int g = blockIdx.x, t = g / hc, s = g % hc;
    const float sg = sigm(inj[t * hc + s] / hc);
    const float* xs = (src ? src : hs) + (size_t) g * h;
    float* hw = hs + (size_t) g * h;
    float ss = 0.f;
    for (int i = threadIdx.x; i < h; i += blockDim.x)
    {
        const float v = xs[i] + out[(size_t) t * h + i] * 2.f * sg;   // hc_inject_rows' order
        hw[i] = v;
        ss += v * v;
    }
    ss = pf_bsum(ss);
    const float r = rsqrtf(ss / h + eps);
    for (int i = threadIdx.x; i < h; i += blockDim.x)
        y[(size_t) g * h + i] = hw[i] * r * (1.f + ldw(w, wtype, (size_t) s * h + i));
}

// ------------------------------------------------------------------------------------------------ GDN prefill

// Causal depthwise conv (kernel 4) over T rows with rolling state [ch, 3], SiLU. One thread per channel, loop t.
// Mid-pass checkpoint (cuda LOG L-065): with shadow != null, the state as it is before row ck (0 <= ck <= T) is also
// written to shadow (same layout as state).
extern "C" __global__ void conv4_seq(const float* __restrict__ x, float* __restrict__ state, const void* __restrict__ w, int wtype,
                                     float* __restrict__ y, int ch, int T, int ck, float* __restrict__ shadow, int ck2,
                                     float* __restrict__ shadow2)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float s0 = state[c * 3], s1 = state[c * 3 + 1], s2 = state[c * 3 + 2];
    float w0 = ldw(w, wtype, c * 4), w1 = ldw(w, wtype, c * 4 + 1), w2 = ldw(w, wtype, c * 4 + 2), w3 = ldw(w, wtype, c * 4 + 3);
    for (int t = 0; t < T; ++t)
    {
        if (shadow && t == ck) { shadow[c * 3] = s0; shadow[c * 3 + 1] = s1; shadow[c * 3 + 2] = s2; }
        if (shadow2 && t == ck2) { shadow2[c * 3] = s0; shadow2[c * 3 + 1] = s1; shadow2[c * 3 + 2] = s2; }
        float v = x[(size_t) t * ch + c];
        y[(size_t) t * ch + c] = silu_(w0 * s0 + w1 * s1 + w2 * s2 + w3 * v);
        s0 = s1; s1 = s2; s2 = v;
    }
    state[c * 3] = s0; state[c * 3 + 1] = s1; state[c * 3 + 2] = s2;
    if (shadow && ck == T) { shadow[c * 3] = s0; shadow[c * 3 + 1] = s1; shadow[c * 3 + 2] = s2; }
    if (shadow2 && ck2 == T) { shadow2[c * 3] = s0; shadow2[c * 3 + 1] = s1; shadow2[c * 3 + 2] = s2; }
}

// conv4_par (cuda L-152): conv4_seq's outputs in parallel over (time chunk, channel) — output t needs only inputs
// t-3 .. t (the rolling state stands in for t < 3); the same expression per output (bit-identical). conv4_seq ran one
// thread per channel over all T rows (40 blocks for 10,240 channels: latency-bound). The state and the checkpoint
// shadows are written afterwards by conv4_state (the old state is read here). grid (ceil(ch / 256), ceil(T / 16)).
extern "C" __global__ void conv4_par(const float* __restrict__ x, const float* __restrict__ state, const void* __restrict__ w, int wtype,
                                     float* __restrict__ y, int ch, int T)
{
    constexpr int TT = 16;
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t0 = blockIdx.y * TT;
    if (c >= ch) return;
    const float w0 = ldw(w, wtype, c * 4), w1 = ldw(w, wtype, c * 4 + 1), w2 = ldw(w, wtype, c * 4 + 2), w3 = ldw(w, wtype, c * 4 + 3);
    auto in = [&](int t) -> float { return t >= 0 ? x[(size_t) t * ch + c] : state[c * 3 + 3 + t]; };
    float s0 = in(t0 - 3), s1 = in(t0 - 2), s2 = in(t0 - 1);
    const int te = min(T, t0 + TT);
    for (int t = t0; t < te; ++t)
    {
        const float v = x[(size_t) t * ch + c];
        y[(size_t) t * ch + c] = silu_(w0 * s0 + w1 * s1 + w2 * s2 + w3 * v);
        s0 = s1; s1 = s2; s2 = v;
    }
}
// conv4_state: the rolling state after T rows (and as it was before rows ck / ck2 into the shadows), from the inputs
// and the old state — what conv4_seq writes. One thread per channel; runs after conv4_par.
extern "C" __global__ void conv4_state(const float* __restrict__ x, float* __restrict__ state, int ch, int T, int ck,
                                       float* __restrict__ shadow, int ck2, float* __restrict__ shadow2)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const float o0 = state[c * 3], o1 = state[c * 3 + 1], o2 = state[c * 3 + 2];
    auto at = [&](int t) -> float { return t >= 0 ? x[(size_t) t * ch + c] : (t == -3 ? o0 : t == -2 ? o1 : o2); };
    if (shadow && ck >= 0 && ck <= T) { shadow[c * 3] = at(ck - 3); shadow[c * 3 + 1] = at(ck - 2); shadow[c * 3 + 2] = at(ck - 1); }
    if (shadow2 && ck2 >= 0 && ck2 <= T) { shadow2[c * 3] = at(ck2 - 3); shadow2[c * 3 + 1] = at(ck2 - 2); shadow2[c * 3 + 2] = at(ck2 - 1); }
    state[c * 3] = at(T - 3); state[c * 3 + 1] = at(T - 2); state[c * 3 + 2] = at(T - 1);
}

// Gated delta rule over T tokens for one value head per block (128 threads = value dims; thread j owns column j of
// the 128 x 128 state, kept in registers... in shared memory: 64 KB). Same per-step math as gdn_step.
extern "C" __global__ void gdn_seq(const float* __restrict__ conv, int conv_stride, const float* __restrict__ a, const float* __restrict__ b,
                                   const float* __restrict__ z, float* __restrict__ S, const void* __restrict__ a_log,
                                   const void* __restrict__ dt_bias, const void* __restrict__ norm_w, int pwtype,
                                   float* __restrict__ out, int nk, int nv, float eps, int T)
{
    const int dk = 128, dv = 128;
    extern __shared__ float sS[];  // [dk][dv]
    __shared__ float q[128], kk[128], red[4];
    int hv = blockIdx.x, j = threadIdx.x, lane = j & 31, warp = j >> 5;
    int hk = hv / (nv / nk), kd = nk * dk;
    float* Sh = S + (size_t) hv * dk * dv;
    for (int i = 0; i < dk; ++i) sS[i * dv + j] = Sh[i * dv + j];
    float alog = expf(ldw(a_log, pwtype, hv)), dtb = ldw(dt_bias, pwtype, hv), nw = ldw(norm_w, pwtype, j);
    for (int t = 0; t < T; ++t)
    {
        const float* cr = conv + (size_t) t * conv_stride;
        float qv = cr[hk * dk + j], kv = cr[kd + hk * dk + j];
        // l2 norms of q and k (block reductions over the 128 dims).
        float qs = qv * qv, ks = kv * kv;
        for (int o = 16; o > 0; o >>= 1) { qs += __shfl_xor_sync(0xffffffff, qs, o); ks += __shfl_xor_sync(0xffffffff, ks, o); }
        __syncthreads();
        if (lane == 0) red[warp] = qs;
        __syncthreads();
        float qn = red[0] + red[1] + red[2] + red[3];
        __syncthreads();
        if (lane == 0) red[warp] = ks;
        __syncthreads();
        float kn = red[0] + red[1] + red[2] + red[3];
        q[j] = qv * rsqrtf(qn + 1e-6f) * rsqrtf((float) dk);
        kk[j] = kv * rsqrtf(kn + 1e-6f);
        __syncthreads();
        float v = cr[2 * kd + hv * dv + j];
        float beta = sigm(b[(size_t) t * nv + hv]);
        float decay = expf(-alog * softplus_(a[(size_t) t * nv + hv] + dtb));
        float mem = 0.f;
        for (int i = 0; i < dk; ++i) { float sv = sS[i * dv + j] * decay; sS[i * dv + j] = sv; mem += sv * kk[i]; }
        float delta = (v - mem) * beta;
        float o = 0.f;
        for (int i = 0; i < dk; ++i) { float sv = sS[i * dv + j] + kk[i] * delta; sS[i * dv + j] = sv; o += sv * q[i]; }
        float ss = o * o;
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
        __syncthreads();
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = red[0] + red[1] + red[2] + red[3];
        out[(size_t) t * nv * dv + hv * dv + j] = o * rsqrtf(tot / dv + eps) * nw * sigm(z[(size_t) t * nv * dv + hv * dv + j]);
    }
    for (int i = 0; i < dk; ++i) Sh[i * dv + j] = sS[i * dv + j];
}

// ------------------------------------------------------------------------------------------------ attention prefill

// RoPE angles once per row instead of per (row, head) in double precision (cuda LOG L-056): cs[(t * rot/2 + i) * 2] =
// cos, + 1 = sin of pos / theta^(2i / rot), pos = p0 + t — the same double expression attn_prep_rows uses, so its
// outputs are bit-identical. grid ceil(T * rot/2 / 256), 256 threads.
extern "C" __global__ void rope_cs_rows(float* __restrict__ cs, int T, int p0, int rot, float theta)
{
    int half_r = rot / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * half_r) return;
    int t = idx / half_r, i = idx % half_r, pos = p0 + t;
    double ang = pos / pow((double) theta, (double) (2 * i) / rot);
    rope_sc(ang, i, rot, theta, cs[idx * 2 + 1], cs[idx * 2]);
}

// Per token row t (position p0 + t): q / gate / k / v prep exactly as attn_prep. grid (nh + nkv, T), hd threads.
// cs_tab: angles from rope_cs_rows (null: computed here, the original path).
extern "C" __global__ void attn_prep_rows(const float* __restrict__ q_raw, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                                          const void* __restrict__ qn_w, const void* __restrict__ kn_w, int wtype,
                                          float* __restrict__ q, float* __restrict__ gate, half* __restrict__ kcache, half* __restrict__ vcache,
                                          int nh, int nkv, int hd, int rot, int p0, float theta, float eps, const float* __restrict__ cs_tab,
                                          unsigned char* __restrict__ krec, unsigned char* __restrict__ vrec)
{
    __shared__ float s[256];
    __shared__ float red[8];
    int hblk = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = p0 + t;
    bool is_q = hblk < nh;
    int hh = is_q ? hblk : hblk - nh;
    float x = is_q ? q_raw[(size_t) t * nh * 2 * hd + hh * 2 * hd + d] : k_raw[(size_t) t * nkv * hd + hh * hd + d];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) tot += red[i];
    x = x * rsqrtf(tot / hd + eps) * (1.f + ldw(is_q ? qn_w : kn_w, wtype, d));
    s[d] = x;
    __syncthreads();
    int half_r = rot / 2;
    if (d < rot)
    {
        int i = d < half_r ? d : d - half_r;
        float sn, cs;
        if (cs_tab) { cs = cs_tab[((size_t) t * half_r + i) * 2]; sn = cs_tab[((size_t) t * half_r + i) * 2 + 1]; }
        else
        {
            double ang = pos / pow((double) theta, (double) (2 * i) / rot);
            rope_sc(ang, i, rot, theta, sn, cs);
        }
        x = d < half_r ? s[d] * cs - s[d + half_r] * sn : s[d] * cs + s[d - half_r] * sn;
    }
    if (is_q)
    {
        q[(size_t) t * nh * hd + hh * hd + d] = x;
        gate[(size_t) t * nh * hd + hh * hd + d] = q_raw[(size_t) t * nh * 2 * hd + hh * 2 * hd + hd + d];
    }
    else
    {
        const float vf = v_raw[(size_t) t * nkv * hd + hh * hd + d];
        if (g_kvq8)
        {
            // q8 KV (WORKPLAN Q.2): x' into the cache / staging copy; the codes into the records (krec / vrec: cell c at
            // c * rec; null = none, a resident layer) for the host copy.
            __shared__ float qred[16];
            unsigned short sk, sv;
            const int ck = kvq_quant(x, d, qred, &sk), cv = kvq_quant(vf, d, qred, &sv);
            if (kcache)   // L-211: null in a records-only pass (the int8 path reads only the records)
            {
                kcache[((size_t) pos * nkv + hh) * hd + d] = kvq_deq(ck, sk);
                vcache[((size_t) pos * nkv + hh) * hd + d] = kvq_deq(cv, sv);
            }
            if (krec)
            {
                const size_t rec = kvq_rec(nkv, hd);
                unsigned char* rk = krec + (size_t) pos * rec;
                unsigned char* rv = vrec + (size_t) pos * rec;
                rk[hh * hd + d] = (unsigned char) (signed char) ck;
                rv[hh * hd + d] = (unsigned char) (signed char) cv;
                if ((d & (KVQ_G - 1)) == 0)
                {
                    const size_t so = (size_t) nkv * hd + (size_t) (hh * (hd / KVQ_G) + d / KVQ_G) * 2;
                    *reinterpret_cast<unsigned short*>(rk + so) = sk;
                    *reinterpret_cast<unsigned short*>(rv + so) = sv;
                }
            }
        }
        else
        {
            kcache[((size_t) pos * nkv + hh) * hd + d] = __float2half(x);
            vcache[((size_t) pos * nkv + hh) * hd + d] = __float2half(vf);
        }
    }
}

// Attention of query row t (position p0 + t) over its key list: dense 0..p when sel == null, else sel[t, 0..n_sel[t]).
// At most 2048 + ratio keys (QSA bounds every query). One block per (head, t), hd = 256 threads: warps compute
// scores into shared memory, then softmax and one value dim per thread. Output gated by sigmoid(gate).
#define MAX_KEYS 2064
extern "C" __global__ void attn_rows(const float* __restrict__ q, const float* __restrict__ gate, const half* __restrict__ kcache,
                                     const half* __restrict__ vcache, const int* __restrict__ sel, int sel_stride, const int* __restrict__ n_sel,
                                     float* __restrict__ out, int nh, int nkv, int hd, int p0, float scale)
{
    __shared__ float sc[MAX_KEYS];
    __shared__ int ps[MAX_KEYS];
    __shared__ float red[8];
    int hh = blockIdx.x, t = blockIdx.y, kh = hh / (nh / nkv);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int n = sel ? n_sel[t] : p0 + t + 1;
    const float* qh = q + (size_t) t * nh * hd + hh * hd;
    float qv[8];
    for (int i = 0; i < 8; ++i) qv[i] = qh[lane * 8 + i];
    for (int i = warp; i < n; i += nw)
    {
        int j = sel ? sel[(size_t) t * sel_stride + i] : i;
        float4 a, b;
        kv8(kcache + ((size_t) j * nkv + kh) * hd + lane * 8, a, b);
        float s = qv[0] * a.x + qv[1] * a.y + qv[2] * a.z + qv[3] * a.w + qv[4] * b.x + qv[5] * b.y + qv[6] * b.z + qv[7] * b.w;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        if (lane == 0) { sc[i] = s * scale; ps[i] = j; }
    }
    __syncthreads();
    float m = -FLT_MAX;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, sc[i]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int i = 1; i < nw; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    int d = threadIdx.x;
    float l = 0.f, acc = 0.f;
    for (int i = 0; i < n; ++i)
    {
        float w = expf(sc[i] - m);
        l += w;
        acc += w * __half2float(vcache[((size_t) ps[i] * nkv + kh) * hd + d]);
    }
    size_t o = (size_t) t * nh * hd + hh * hd + d;
    out[o] = acc / l * sigm(gate[o]);
}

// ------------------------------------------------------------------------------------------------ QSA prefill

// Raw indexer keys for T rows, and indexer queries (normed + RoPE). grid (T), ihd threads; qk_raw [T, (ih+1)*ihd].
extern "C" __global__ void qsa_rows(const float* __restrict__ qk_raw, float* __restrict__ raw_keys, float* __restrict__ iq,
                                    const void* __restrict__ qn_w, int wtype, int ih, int ihd, int rot, int p0, float theta, float eps)
{
    __shared__ float tmp[128];
    __shared__ float red[4];
    int t = blockIdx.x, d = threadIdx.x, pos = p0 + t, half_r = rot / 2;
    const float* row = qk_raw + (size_t) t * (ih + 1) * ihd;
    raw_keys[(size_t) pos * ihd + d] = row[ih * ihd + d];
    for (int hh = 0; hh < ih; ++hh)
    {
        float x = row[hh * ihd + d];
        float ss = x * x;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        __syncthreads();
        if ((d & 31) == 0) red[d >> 5] = ss;
        __syncthreads();
        float tot = red[0] + red[1] + red[2] + red[3];
        tmp[d] = x * rsqrtf(tot / ihd + eps) * (1.f + ldw(qn_w, wtype, d));
        __syncthreads();
        float v = tmp[d];
        if (d < rot)
        {
            int i = d < half_r ? d : d - half_r;
            double ang = pos / pow((double) theta, (double) (2 * i) / rot);
            float sn, cs;
            rope_sc(ang, i, rot, theta, sn, cs);
            v = d < half_r ? tmp[d] * cs - tmp[d + half_r] * sn : tmp[d] * cs + tmp[d - half_r] * sn;
        }
        iq[(size_t) t * ih * ihd + hh * ihd + d] = v;
        __syncthreads();
    }
}

// Block keys b in [b0, b1): pooled raw keys of the block, RMSNorm (1 + w), RoPE at the block start. grid (b1 - b0).
extern "C" __global__ void qsa_blocks(const float* __restrict__ raw_keys, float* __restrict__ block_keys, const void* __restrict__ kn_w, int wtype,
                                      int ihd, int ratio, int rot, int b0, float theta, float eps)
{
    __shared__ float tmp[128];
    __shared__ float red[4];
    int b = b0 + blockIdx.x, d = threadIdx.x, half_r = rot / 2;
    float m = 0.f;
    for (int t = b * ratio; t < (b + 1) * ratio; ++t) m += raw_keys[(size_t) t * ihd + d];
    m /= ratio;
    float ss = m * m;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    float tot = red[0] + red[1] + red[2] + red[3];
    tmp[d] = m * rsqrtf(tot / ihd + eps) * (1.f + ldw(kn_w, wtype, d));
    __syncthreads();
    float v = tmp[d];
    if (d < rot)
    {
        int i = d < half_r ? d : d - half_r;
        double ang = (b * ratio) / pow((double) theta, (double) (2 * i) / rot);
        float sn, cs;
        rope_sc(ang, i, rot, theta, sn, cs);
        v = d < half_r ? tmp[d] * cs - tmp[d + half_r] * sn : tmp[d] * cs + tmp[d - half_r] * sn;
    }
    qsa_bk_store(block_keys, (size_t) b * ihd + d, v);
}

// Scores of query row t over its complete blocks (n_t = (p0 + t + 1) / ratio): one warp per block.
// grid (ceil(nb_max / 8), T), 256 threads. scores [T, nb_max].
extern "C" __global__ void qsa_score_rows(const float* __restrict__ iq, const float* __restrict__ block_keys, float* __restrict__ scores,
                                          int nb_max, int ih, int ihd, int ratio, int p0)
{
    int t = blockIdx.y, b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    int nb = (p0 + t + 1) / ratio;
    if (b >= nb) return;
    const float4 k = qsa_bk_load4(block_keys, (size_t) b, ihd, lane);
    float tot = 0.f;
    for (int hh = 0; hh < ih; ++hh)
    {
        const float4 qv = ((const float4*) (iq + (size_t) t * ih * ihd + hh * ihd))[lane];
        float s = qv.x * k.x + qv.y * k.y + qv.z * k.z + qv.w * k.w;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        tot += fmaxf(s, 0.f);
    }
    if (lane == 0) scores[(size_t) t * nb_max + b] = tot * rsqrtf((float) ihd);
}

// qsa_score_rows on tensor cores (BESPOKE_PF_QSA_TC=1, WORKPLAN N.3f; Strata's block_scores_tc): per tile of 64 query
// rows x 64 blocks, one f16 GEMM per indexer head (f32 accumulate), relu'd and summed over the heads in registers,
// stored where b < (p0 + t + 1) / ratio. ihd = 128. grid (ceil(nb_max / 64), ceil(T / 64)), 128 threads.
extern "C" __global__ void qsa_score_tc(const float* __restrict__ iq, const float* __restrict__ block_keys, float* __restrict__ scores,
                                        int nb_max, int ih, int ihd, int ratio, int p0, int T)
{
    __shared__ __align__(32) half sK[64][136];
    __shared__ __align__(32) unsigned char sbuf[64 * 136 * 2];   // sQ (half [64][136]) during the GEMMs, then sS (float [4][16][68])
    half (*sQ)[136] = reinterpret_cast<half (*)[136]>(sbuf);
    float (*sS)[16][68] = reinterpret_cast<float (*)[16][68]>(sbuf);
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int b0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    int t_last = min(T, t0 + 64) - 1;
    int nb_last = (p0 + t_last + 1) / ratio;
    if (b0 >= nb_last) return;
    if (g_qsaf16)
    {
        const half* bkh = reinterpret_cast<const half*>(block_keys);
        for (int i = tid; i < 64 * 16; i += 128)
        {
            int r = i >> 4, c = (i & 15) * 8, b = b0 + r;
            *reinterpret_cast<uint4*>(&sK[r][c]) =
                b < nb_last ? *reinterpret_cast<const uint4*>(bkh + (size_t) b * ihd + c) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    else
    {
        for (int i = tid; i < 64 * 128; i += 128)
        {
            int r = i >> 7, c = i & 127, b = b0 + r;
            sK[r][c] = b < nb_last ? __float2half(block_keys[(size_t) b * ihd + c]) : __float2half(0.f);
        }
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> tot[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(tot[j], 0.f);
    for (int h = 0; h < ih; ++h)
    {
        __syncthreads();
        for (int i = tid; i < 64 * 128; i += 128)
        {
            int r = i >> 7, c = i & 127, t = t0 + r;
            sQ[r][c] = t < T ? __float2half(iq[((size_t) t * ih + h) * ihd + c]) : __float2half(0.f);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.f);
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sQ[warp * 16][kk], 136);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sK[j * 16][kk], 136);
                wmma::mma_sync(acc[j], fa, fb, acc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            for (int e = 0; e < acc[j].num_elements; ++e) tot[j].x[e] += fmaxf(acc[j].x[e], 0.f);
    }
    __syncthreads();   // sQ is dead: its memory becomes sS
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::store_matrix_sync(&sS[warp][0][j * 16], tot[j], 68, wmma::mem_row_major);
    __syncwarp();
    const float rs = rsqrtf((float) ihd);
    for (int e = lane; e < 16 * 64; e += 32)
    {
        int r = e >> 6, c = e & 63, t = t0 + warp * 16 + r, b = b0 + c;
        if (t < T && b < (p0 + t + 1) / ratio) scores[(size_t) t * nb_max + b] = sS[warp][r][c] * rs;
    }
}

// Per query row t: top-k blocks of its scores (ties: lower index) -> token positions ascending + the tail.
// Rows with p + 1 <= budget get the dense list 0..p. grid (T), 1024 threads.
extern "C" __global__ void qsa_select_rows(const float* __restrict__ scores, int nb_max, int k, int ratio, int p0, int budget,
                                           int* __restrict__ sel, int sel_stride, int* __restrict__ n_sel)
{
    __shared__ int cnt;
    __shared__ unsigned lo_s, hi_s;
    int t = blockIdx.x, pos = p0 + t;
    int* out = sel + (size_t) t * sel_stride;
    if (pos + 1 <= budget)
    {
        for (int i = threadIdx.x; i <= pos; i += blockDim.x) out[i] = i;
        if (threadIdx.x == 0) n_sel[t] = pos + 1;
        return;
    }
    int n = (pos + 1) / ratio;
    const float* sc = scores + (size_t) t * nb_max;
    auto key = [](float f) { unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); };
    if (threadIdx.x == 0) { lo_s = 0; hi_s = 0xffffffffu; }
    __syncthreads();
    for (int it = 0; it < 33; ++it)
    {
        unsigned lo = lo_s, hi = hi_s;
        if (lo >= hi) break;
        unsigned mid = lo + (unsigned) (((unsigned long long) hi - lo + 1) / 2);  // 64-bit: hi - lo + 1 overflows at the start
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        int c = 0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) c += key(sc[i]) >= mid;
        atomicAdd(&cnt, c);
        __syncthreads();
        if (threadIdx.x == 0) { if (cnt >= k) lo_s = mid; else hi_s = mid - 1; }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        unsigned T_ = lo_s;
        int above = 0;
        for (int i = 0; i < n; ++i) above += key(sc[i]) > T_;
        int ties_left = k - above, m = 0;
        for (int b = 0; b < n; ++b)
        {
            unsigned kb = key(sc[b]);
            if (kb > T_ || (kb == T_ && ties_left-- > 0)) for (int x = b * ratio; x < (b + 1) * ratio; ++x) out[m++] = x;
        }
        for (int x = n * ratio; x <= pos; ++x) out[m++] = x;
        n_sel[t] = m;
    }
}

// ------------------------------------------------------------------------------------------------ MoE prefill

// Softmax top-k per token row (as route_topk): grid (T), 512 threads; idx/wts [T, k].
extern "C" __global__ void route_rows(const float* __restrict__ logits, int n, int k, int* __restrict__ idx, float* __restrict__ wts)
{
    __shared__ float rv[32];
    __shared__ int ri[32];
    __shared__ float sel_w[64];
    __shared__ int sel_i[64];
    __shared__ float red[32];
    int row = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5, nw = blockDim.x >> 5;
    float v = t < n ? logits[(size_t) row * n + t] : -FLT_MAX;
    float m = v;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) rv[w] = m;
    __syncthreads();
    float mx = -FLT_MAX;
    for (int i = 0; i < nw; ++i) mx = fmaxf(mx, rv[i]);
    __syncthreads();
    float e = t < n ? expf(v - mx) : 0.f;
    float s = e;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (lane == 0) red[w] = s;
    __syncthreads();
    float z = 0.f;
    for (int i = 0; i < nw; ++i) z += red[i];
    float p = t < n ? e / z : -1.f;
    for (int j = 0; j < k; ++j)
    {
        float bv = p;
        int bi = t;
        for (int o = 16; o > 0; o >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __syncthreads();
        if (lane == 0) { rv[w] = bv; ri[w] = bi; }
        __syncthreads();
        if (t == 0)
        {
            float b = rv[0];
            int bidx = ri[0];
            for (int i = 1; i < nw; ++i)
                if (rv[i] > b || (rv[i] == b && ri[i] < bidx)) { b = rv[i]; bidx = ri[i]; }
            sel_w[j] = b;
            sel_i[j] = bidx;
        }
        __syncthreads();
        if (t == sel_i[j]) p = -1.f;
    }
    __syncthreads();
    if (t == 0)
    {
        float tot = 0.f;
        for (int j = 0; j < k; ++j) tot += sel_w[j];
        for (int j = 0; j < k; ++j) { idx[row * k + j] = sel_i[j]; wts[row * k + j] = sel_w[j] / tot; }
    }
}

// route_rows for n = 512 with one warp per token (SD6/router, Strata's route_kernel layout): lane l holds elements
// l + 32 i. Same arithmetic as route_rows: max (exact in any order), e = expf(v - max), z = the per-32-element xor-tree
// sums added in element-block order, p = e / z, k rounds of argmax with ties to the lower index, weights / their serial
// sum in rank order — bit-identical. grid (T / 8), 256 threads.
extern "C" __global__ void route_rows_w(const float* __restrict__ logits, int T, int k, int* __restrict__ idx, float* __restrict__ wts)
{
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= T) return;
    const float* lg = logits + (size_t) row * 512;
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = lg[lane + 32 * i];
    float m = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < 16; ++i) m = fmaxf(m, v[i]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    float z = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        v[i] = expf(v[i] - m);
        float si = v[i];
        for (int o = 16; o > 0; o >>= 1) si += __shfl_xor_sync(0xffffffff, si, o);
        z += si;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = v[i] / z;
    float tot = 0.f, myw = 0.f;
    int myi = 0;
    for (int j = 0; j < k; ++j)
    {
        float bv = v[0];
        int bi = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i)
            if (v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
        for (int o = 16; o > 0; o >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == lane) v[bi >> 5] = -1.f;
        tot += bv;
        if (lane == j) { myw = bv; myi = bi; }
    }
    if (lane < k) { idx[(size_t) row * k + lane] = myi; wts[(size_t) row * k + lane] = myw / tot; }
}

// Rotate gathered rows for grouped GEMMs: row a uses token tok[a] of x and descriptor desc[dsel[a]].
// grid (K/128, A), 128 threads -> xr [A, K] f16.
extern "C" __global__ void rot_rows_in_g(const float* __restrict__ x, int x_stride, const int* __restrict__ tok,
                                         const Exl3Desc* __restrict__ desc, const int* __restrict__ dsel, half* __restrict__ xr, int k)
{
    __shared__ float s[128];
    int a = blockIdx.y, i = threadIdx.x, off = blockIdx.x * 128;
    const half* suh = desc[dsel[a]].suh;
    s[i] = x[(size_t) tok[a] * x_stride + off + i] * __half2float(suh[off + i]);
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float aa = s[i], b = s[i ^ h];
        __syncthreads();
        s[i] = (i & h) ? (b - aa) : (aa + b);
        __syncthreads();
    }
    xr[(size_t) a * k + off + i] = __float2half(s[i] * 0.08838834764831845f);
}

// y[a, :] = H(y[a, :]) ∘ svh of desc[dsel[a]], in place. grid (N/128, A).
extern "C" __global__ void rot_rows_out_g(float* __restrict__ y, int n, const Exl3Desc* __restrict__ desc, const int* __restrict__ dsel)
{
    __shared__ float s[128];
    int a = blockIdx.y, i = threadIdx.x, off = blockIdx.x * 128;
    const half* svh = desc[dsel[a]].svh;
    float* yr = y + (size_t) a * n + off;
    s[i] = yr[i];
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float aa = s[i], b = s[i ^ h];
        __syncthreads();
        s[i] = (i & h) ? (b - aa) : (aa + b);
        __syncthreads();
    }
    yr[i] = s[i] * 0.08838834764831845f * __half2float(svh[off + i]);
}

// Grouped EXL3 GEMM: work item w = (descriptor index, first row, row count <= 64) over gathered rows xr [A, K].
// grid (N/64, n_work), 128 threads. Same inner loop as exl3_gemm.
struct Work { int desc; int row0; int rows; int pad_; };
extern "C" __global__ void exl3_gemm_grouped(const Exl3Desc* __restrict__ descs, const Work* __restrict__ work,
                                             const half* __restrict__ xr, float* __restrict__ y)
{
    __shared__ __align__(32) half sA[GM][16 + 8];
    __shared__ __align__(32) half sB[16][GN + 8];
    __shared__ float sC[4][16][16];
    const Work wk = work[blockIdx.y];
    const Exl3Desc d = descs[wk.desc];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int n0 = blockIdx.x * GN;
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    int nwords = d.words >> 1, total = d.words * 16;
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8], cells[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
        cells[i] = perm_cell(lane * 8 + i);
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[a][b], 0.f);
    int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    int nt = n0 / 16 + warp;
    for (int kt = 0; kt < tiles_k; ++kt)
    {
        for (int i = threadIdx.x; i < GM * 16; i += blockDim.x)
        {
            int r = i / 16, c = i % 16;
            sA[r][c] = r < wk.rows ? xr[(size_t) (wk.row0 + r) * d.k + kt * 16 + c] : __float2half(0.f);
        }
        if (nt < tiles_n)
        {
            const uint32_t* tp = (const uint32_t*) (d.trellis + ((size_t) kt * tiles_n + nt) * d.words);
            uint32_t w0 = lane < nwords ? tp[lane] : 0u, w1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
            uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
            uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
            uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
            uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                uint32_t win = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
                int cell = cells[i];
                sB[cell >> 4][warp * 16 + (cell & 15)] = decode_state(win, d.cb);
            }
        }
        __syncthreads();
#pragma unroll
        for (int a = 0; a < 2; ++a)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sA[wm + a * 16][0], 16 + 8);
#pragma unroll
            for (int b = 0; b < 2; ++b)
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fb, &sB[0][wn + b * 16], GN + 8);
                wmma::mma_sync(acc[a][b], fa, fb, acc[a][b]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
        {
            wmma::store_matrix_sync(&sC[warp][0][0], acc[a][b], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32)
            {
                int r = wm + a * 16 + i / 16, c = n0 + wn + b * 16 + i % 16;
                if (r < wk.rows && c < d.n) y[(size_t) (wk.row0 + r) * d.n + c] = sC[warp][i / 16][i % 16];
            }
            __syncwarp();
        }
}

// a[r, i] = silu(g[r, i]) * u[r, i]
extern "C" __global__ void swiglu_flat(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ a, size_t n)
{
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = silu_(g[i]) * u[i];
}

// out[t, :] = sum_rank w[t, rank] * yd[slot[t, rank], :] + sigmoid(sg[t]) * ys[t, :]  (rank order: deterministic)
extern "C" __global__ void moe_combine_rows(const float* __restrict__ yd, const int* __restrict__ slot, const float* __restrict__ w,
                                            const float* __restrict__ ys, const float* __restrict__ sg, float* __restrict__ out, int k, int h, int T)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) T * h) return;
    int t = idx / h, i = idx % h;
    float acc = 0.f;
    for (int r = 0; r < k; ++r) acc += w[t * k + r] * yd[(size_t) slot[t * k + r] * h + i];
    out[idx] = acc + sigm(sg[t]) * ys[idx];
}

// ------------------------------------------------------------------------------------------------ PLE prefill

// gv[t, s*h+i] = sigmoid(sqrt|g| sign g) * value[t, i], g = keyn[t,s]·qn[t,s]/sqrt(h). grid (hc, T).
extern "C" __global__ void ple_gate_rows(const float* __restrict__ keyn, const float* __restrict__ qn, const float* __restrict__ value,
                                         float* __restrict__ gv, int h, int hc)
{
    __shared__ float red[8];
    int st = blockIdx.x, t = blockIdx.y;
    const float* kr = keyn + (size_t) t * hc * h + st * h;
    const float* qr = qn + (size_t) t * hc * h + st * h;
    float acc = 0.f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) acc += kr[i] * qr[i];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    float g = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) g += red[i];
    g /= sqrtf((float) h);
    g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f));
    float sg = sigm(g);
    for (int i = threadIdx.x; i < h; i += blockDim.x) gv[(size_t) t * hc * h + st * h + i] = sg * value[(size_t) t * h + i];
}

// Dilated causal conv over T rows with history [ch, 9] (oldest first), SiLU, added to gv. One thread per channel.
extern "C" __global__ void ple_conv_seq(const float* __restrict__ gvn, const float* __restrict__ gv, float* __restrict__ hist,
                                        const void* __restrict__ w, int wtype, float* __restrict__ out, int ch, int T, int ck,
                                        float* __restrict__ shadow, int ck2, float* __restrict__ shadow2)
{
    const int K = 4, DIL = 3, HL = (K - 1) * DIL;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float hs[HL];
    for (int i = 0; i < HL; ++i) hs[i] = hist[(size_t) c * HL + i];
    float w0 = ldw(w, wtype, c * K), w1 = ldw(w, wtype, c * K + 1), w2 = ldw(w, wtype, c * K + 2), w3 = ldw(w, wtype, c * K + 3);
    for (int t = 0; t < T; ++t)
    {
        if (shadow && t == ck)
            for (int i = 0; i < HL; ++i) shadow[(size_t) c * HL + i] = hs[i];
        if (shadow2 && t == ck2)
            for (int i = 0; i < HL; ++i) shadow2[(size_t) c * HL + i] = hs[i];
        float x = gvn[(size_t) t * ch + c];
        float acc = w3 * x + w0 * hs[0] + w1 * hs[3] + w2 * hs[6];
        for (int i = 0; i < HL - 1; ++i) hs[i] = hs[i + 1];
        hs[HL - 1] = x;
        out[(size_t) t * ch + c] = gv[(size_t) t * ch + c] + silu_(acc);
    }
    for (int i = 0; i < HL; ++i) hist[(size_t) c * HL + i] = hs[i];
    if (shadow && ck == T)
        for (int i = 0; i < HL; ++i) shadow[(size_t) c * HL + i] = hs[i];
    if (shadow2 && ck2 == T)
        for (int i = 0; i < HL; ++i) shadow2[(size_t) c * HL + i] = hs[i];
}
// Dense f16-weight GEMM with f32 activations on CUDA cores (precision for the hyper-connection mixes, whose
// activations lose too much when rounded to f16): y[T, out] = x[T, in] . W^T. Block 16x16 threads, 64x64 tile,
// 4x4 outputs per thread.
extern "C" __global__ void dense_gemm_f32(const half* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int T, int out, int in)
{
    __shared__ float sX[64][17];
    __shared__ float sW[64][17];
    int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < in; k0 += 16)
    {
        for (int i = threadIdx.x; i < 64 * 16; i += 256)
        {
            int r = i / 16, c = i % 16;
            sX[r][c] = (m0 + r < T && k0 + c < in) ? x[(size_t) (m0 + r) * in + k0 + c] : 0.f;
            sW[r][c] = (n0 + r < out && k0 + c < in) ? __half2float(w[(size_t) (n0 + r) * in + k0 + c]) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk)
        {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = sX[ty * 4 + i][kk]; b[i] = sW[tx * 4 + i][kk]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            int r = m0 + ty * 4 + i, c = n0 + tx * 4 + j;
            if (r < T && c < out) y[(size_t) r * out + c] = acc[i][j];
        }
}
// Dense f16-weight GEMM, tensor cores, v2: weights loaded coalesced (consecutive threads read consecutive k of one
// output row), 32-wide k steps, split-K over blockIdx.z into partials part[z][T][out] (summed by dense_reduce, so the
// result is deterministic). y = x . W^T, x [T, in] f32 (rounded to f16 for the MMA), W [out, in] f16.
// Template over the MMA element type E: half (f16 / int8 weights) or __nv_bfloat16 (bf16 weights, wtype 1, WORKPLAN Q2:
// the router / gates multiplied exactly as stored; x rounded to bf16 like the reference's bf16 activations).
#define DK 32
template <typename E> __device__ __forceinline__ E to_e(float v);
template <> __device__ __forceinline__ half to_e<half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __nv_bfloat16 to_e<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <typename E>
__device__ __forceinline__ void dense_gemm2_t(const E* __restrict__ w, const float* __restrict__ x, float* __restrict__ part, int T, int out, int in, int ksplit, int wtype)
{
    __shared__ __align__(32) E sA[GM][DK + 8];
    __shared__ __align__(32) E sB[DK][GN + 8];
    __shared__ float sC[4][16][16];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int n0 = blockIdx.x * GN, m0 = blockIdx.y * GM, z = blockIdx.z;
    int kchunk = ((in + ksplit - 1) / ksplit + DK - 1) / DK * DK;
    int kb = z * kchunk, ke = min(in, kb + kchunk);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[a][b], 0.f);
    int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    for (int k0 = kb; k0 < ke; k0 += DK)
    {
        for (int i = threadIdx.x; i < GM * DK; i += blockDim.x)
        {
            int r = i / DK, c = i % DK;
            sA[r][c] = (m0 + r < T && k0 + c < ke) ? to_e<E>(x[(size_t) (m0 + r) * in + k0 + c]) : to_e<E>(0.f);
        }
        for (int i = threadIdx.x; i < GN * DK; i += blockDim.x)
        {
            int o = i / DK, c = i % DK;  // o: output row of W, c: k (contiguous in memory)
            E wv = to_e<E>(0.f);
            if (n0 + o < out && k0 + c < ke)
            {
                if (wtype == 2)
                {
                    const int8_t* b = (const int8_t*) w;
                    wv = to_e<E>((float) b[(size_t) (n0 + o) * in + k0 + c] * ((const float*) (b + (size_t) out * in))[n0 + o]);
                }
                else if (wtype == 1) wv = to_e<E>(__bfloat162float(((const __nv_bfloat16*) w)[(size_t) (n0 + o) * in + k0 + c]));
                else wv = w[(size_t) (n0 + o) * in + k0 + c];
            }
            sB[c][o] = wv;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < DK; kk += 16)
#pragma unroll
            for (int a = 0; a < 2; ++a)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, E, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &sA[wm + a * 16][kk], DK + 8);
#pragma unroll
                for (int b = 0; b < 2; ++b)
                {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, E, wmma::row_major> fb;
                    wmma::load_matrix_sync(fb, &sB[kk][wn + b * 16], GN + 8);
                    wmma::mma_sync(acc[a][b], fa, fb, acc[a][b]);
                }
            }
        __syncthreads();
    }
    float* y = part + (size_t) z * T * out;
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
        {
            wmma::store_matrix_sync(&sC[warp][0][0], acc[a][b], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32)
            {
                int r = m0 + wm + a * 16 + i / 16, c = n0 + wn + b * 16 + i % 16;
                if (r < T && c < out) y[(size_t) r * out + c] = sC[warp][i / 16][i % 16];
            }
            __syncwarp();
        }
}
extern "C" __global__ void dense_gemm2(const half* __restrict__ w, const float* __restrict__ x, float* __restrict__ part, int T, int out, int in, int ksplit, int wtype)
{
    dense_gemm2_t<half>(w, x, part, T, out, in, ksplit, wtype);
}
extern "C" __global__ void dense_gemm2_bf(const __nv_bfloat16* __restrict__ w, const float* __restrict__ x, float* __restrict__ part, int T, int out, int in, int ksplit, int wtype)
{
    dense_gemm2_t<__nv_bfloat16>(w, x, part, T, out, in, ksplit, wtype);
}
// hc_reduce_dn (cuda L-205): the HC down + inject split-K partials [ks][T][ld] summed in split order (dense_reduce's
// order), the down columns (< nd) through silu(x / div) (silu_div) into down [T][nd], the rest into inj [T][ld - nd].
extern "C" __global__ void hc_reduce_dn(const float* __restrict__ part, int ks, int T, int nd, int ld, float div,
                                        float* __restrict__ down, float* __restrict__ inj)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x, n = (size_t) T * ld;
    if (i >= n) return;
    float s = 0.f;
    for (int z = 0; z < ks; ++z) s += part[(size_t) z * n + i];
    const int t = (int) (i / ld), c = (int) (i % ld);
    if (c < nd) down[(size_t) t * nd + c] = silu_(s / div);
    else inj[(size_t) t * (ld - nd) + c - nd] = s;
}
extern "C" __global__ void dense_reduce(const float* __restrict__ part, float* __restrict__ y, int n, int ksplit)
{
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n) return;
    float s = 0.f;
    for (int z = 0; z < ksplit; ++z) s += part[(size_t) z * n + i];
    y[i] = s;
}
// Prefill Gated DeltaNet scan, column-parallel: grid (nv heads, 4 column groups of 32), 128 threads. Lane =
// part * 8 + col within a warp; a thread holds rows part*32 .. part*32+31 of state column cg*32 + warp*8 + col in
// registers (columns are independent in the delta rule). Partial dot products reduce over the 4 parts with two
// shuffles. Writes the raw output o; gdn_norm_rows applies the gated RMSNorm afterwards.
extern "C" __global__ void gdn_seq2(const float* __restrict__ conv, int conv_stride, const float* __restrict__ a, const float* __restrict__ b,
                                    float* __restrict__ S, const void* __restrict__ a_log, const void* __restrict__ dt_bias, int pwtype,
                                    float* __restrict__ oraw, int nk, int nv, int T, int ck, float* __restrict__ shadow, int ck2,
                                    float* __restrict__ shadow2)
{
    const int dk = 128, dv = 128;
    __shared__ float q[128], kk[128], red[8];
    int hv = blockIdx.x, cg = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int part = lane >> 3, col = cg * 32 + warp * 8 + (lane & 7);
    int hk = hv / (nv / nk), kd = nk * dk;
    float* Sh = S + (size_t) hv * dk * dv;
    float st[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) st[i] = Sh[(part * 32 + i) * dv + col];
    float alog = expf(ldw(a_log, pwtype, hv)), dtb = ldw(dt_bias, pwtype, hv);
    float* Shd = shadow ? shadow + (size_t) hv * dk * dv : nullptr;
    float* Shd2 = shadow2 ? shadow2 + (size_t) hv * dk * dv : nullptr;
    for (int t = 0; t < T; ++t)
    {
        if (Shd && t == ck)
#pragma unroll
            for (int i = 0; i < 32; ++i) Shd[(part * 32 + i) * dv + col] = st[i];
        if (Shd2 && t == ck2)
#pragma unroll
            for (int i = 0; i < 32; ++i) Shd2[(part * 32 + i) * dv + col] = st[i];
        const float* cr = conv + (size_t) t * conv_stride;
        float qv = cr[hk * dk + tid], kv = cr[kd + hk * dk + tid];
        float qs = qv * qv, ks = kv * kv;
        for (int o = 16; o > 0; o >>= 1) { qs += __shfl_xor_sync(0xffffffff, qs, o); ks += __shfl_xor_sync(0xffffffff, ks, o); }
        if (lane == 0) { red[warp] = qs; red[4 + warp] = ks; }
        __syncthreads();
        float qn = red[0] + red[1] + red[2] + red[3], kn = red[4] + red[5] + red[6] + red[7];
        q[tid] = qv * rsqrtf(qn + 1e-6f) * rsqrtf((float) dk);
        kk[tid] = kv * rsqrtf(kn + 1e-6f);
        __syncthreads();
        float beta = sigm(b[(size_t) t * nv + hv]);
        float decay = expf(-alog * softplus_(a[(size_t) t * nv + hv] + dtb));
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) { st[i] *= decay; mem += st[i] * kk[part * 32 + i]; }
        mem += __shfl_xor_sync(0xffffffff, mem, 8);
        mem += __shfl_xor_sync(0xffffffff, mem, 16);
        float delta = (cr[2 * kd + hv * dv + col] - mem) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) { st[i] += kk[part * 32 + i] * delta; o += st[i] * q[part * 32 + i]; }
        o += __shfl_xor_sync(0xffffffff, o, 8);
        o += __shfl_xor_sync(0xffffffff, o, 16);
        if (part == 0) oraw[(size_t) t * nv * dv + hv * dv + col] = o;
        __syncthreads();  // q / kk / red are rewritten next step
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) Sh[(part * 32 + i) * dv + col] = st[i];
    if (Shd && ck == T)
#pragma unroll
        for (int i = 0; i < 32; ++i) Shd[(part * 32 + i) * dv + col] = st[i];
    if (Shd2 && ck2 == T)
#pragma unroll
        for (int i = 0; i < 32; ++i) Shd2[(part * 32 + i) * dv + col] = st[i];
}
// GDN scan v3 (BESPOKE_PF_GDN3=1, WORKPLAN N.3f): the per-token q / k normalization, beta and decay leave the sequential
// loop. gdn_prep (grid (T, nk + nv), 128 threads) computes them for all tokens at once with gdn_seq2's exact arithmetic
// (same reductions in the same order); gdn_seq3 runs only the recurrence, without block barriers (each thread reads its
// 32 q / k values straight from the prepared rows). Bit-identical to gdn_seq2, checkpoints included.
extern "C" __global__ void gdn_prep(const float* __restrict__ conv, int conv_stride, const float* __restrict__ a, const float* __restrict__ b,
                                    const void* __restrict__ a_log, const void* __restrict__ dt_bias, int pwtype,
                                    float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ beta_o, float* __restrict__ decay_o,
                                    int nk, int nv)
{
    const int dk = 128;
    __shared__ float red[8];
    int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (h < nk)
    {
        int kd = nk * dk;
        const float* cr = conv + (size_t) t * conv_stride;
        float qv = cr[h * dk + tid], kv = cr[kd + h * dk + tid];
        float qs = qv * qv, ks = kv * kv;
        for (int o = 16; o > 0; o >>= 1) { qs += __shfl_xor_sync(0xffffffff, qs, o); ks += __shfl_xor_sync(0xffffffff, ks, o); }
        if (lane == 0) { red[warp] = qs; red[4 + warp] = ks; }
        __syncthreads();
        float qnn = red[0] + red[1] + red[2] + red[3], knn = red[4] + red[5] + red[6] + red[7];
        qn[((size_t) t * nk + h) * dk + tid] = qv * rsqrtf(qnn + 1e-6f) * rsqrtf((float) dk);
        kn[((size_t) t * nk + h) * dk + tid] = kv * rsqrtf(knn + 1e-6f);
    }
    else if (tid == 0)
    {
        int hv = h - nk;
        float alog = expf(ldw(a_log, pwtype, hv)), dtb = ldw(dt_bias, pwtype, hv);
        beta_o[(size_t) t * nv + hv] = sigm(b[(size_t) t * nv + hv]);
        decay_o[(size_t) t * nv + hv] = expf(-alog * softplus_(a[(size_t) t * nv + hv] + dtb));
    }
}

extern "C" __global__ void gdn_seq3(const float* __restrict__ conv, int conv_stride, const float* __restrict__ qn, const float* __restrict__ kn,
                                    const float* __restrict__ beta_i, const float* __restrict__ decay_i, float* __restrict__ S,
                                    float* __restrict__ oraw, int nk, int nv, int T, int ck, float* __restrict__ shadow, int ck2,
                                    float* __restrict__ shadow2)
{
    const int dk = 128, dv = 128;
    int hv = blockIdx.x, cg = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int part = lane >> 3, col = cg * 32 + warp * 8 + (lane & 7);
    int hk = hv / (nv / nk), kd = nk * dk;
    float* Sh = S + (size_t) hv * dk * dv;
    float st[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) st[i] = Sh[(part * 32 + i) * dv + col];
    float* Shd = shadow ? shadow + (size_t) hv * dk * dv : nullptr;
    float* Shd2 = shadow2 ? shadow2 + (size_t) hv * dk * dv : nullptr;
    for (int t = 0; t < T; ++t)
    {
        if (Shd && t == ck)
#pragma unroll
            for (int i = 0; i < 32; ++i) Shd[(part * 32 + i) * dv + col] = st[i];
        if (Shd2 && t == ck2)
#pragma unroll
            for (int i = 0; i < 32; ++i) Shd2[(part * 32 + i) * dv + col] = st[i];
        const float* qr = qn + ((size_t) t * nk + hk) * dk + part * 32;
        const float* kr = kn + ((size_t) t * nk + hk) * dk + part * 32;
        float beta = beta_i[(size_t) t * nv + hv], decay = decay_i[(size_t) t * nv + hv];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) { st[i] *= decay; mem += st[i] * kr[i]; }
        mem += __shfl_xor_sync(0xffffffff, mem, 8);
        mem += __shfl_xor_sync(0xffffffff, mem, 16);
        float delta = (conv[(size_t) t * conv_stride + 2 * kd + hv * dv + col] - mem) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) { st[i] += kr[i] * delta; o += st[i] * qr[i]; }
        o += __shfl_xor_sync(0xffffffff, o, 8);
        o += __shfl_xor_sync(0xffffffff, o, 16);
        if (part == 0) oraw[(size_t) t * nv * dv + hv * dv + col] = o;
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) Sh[(part * 32 + i) * dv + col] = st[i];
    if (Shd && ck == T)
#pragma unroll
        for (int i = 0; i < 32; ++i) Shd[(part * 32 + i) * dv + col] = st[i];
    if (Shd2 && ck2 == T)
#pragma unroll
        for (int i = 0; i < 32; ++i) Shd2[(part * 32 + i) * dv + col] = st[i];
}

// Gated RMSNorm of the GDN output per (row, head): out = o / rms(o) * w * sigmoid(z). Grid (T * nv), 128 threads.
extern "C" __global__ void gdn_norm_rows(const float* __restrict__ oraw, const float* __restrict__ z, const void* __restrict__ norm_w, int pwtype,
                                         float* __restrict__ out, float eps, half* __restrict__ out_h, const int* __restrict__ inv, int ncol)
{
    // SD3a: out_h (optional) = the out projection's input as gg_perm + gg_f32_to_f16 would make it: column c of the row at
    // inv[c] (the inverse of the projection's input permutation), rounded to f16
    const int dv = 128;
    __shared__ float red[4];
    size_t base = (size_t) blockIdx.x * dv;
    int j = threadIdx.x, lane = j & 31, warp = j >> 5;
    float o = oraw[base + j];
    float ss = o * o;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = red[0] + red[1] + red[2] + red[3];
    const float v = o * rsqrtf(tot / dv + eps) * ldw(norm_w, pwtype, j) * sigm(z[base + j]);
    out[base + j] = v;
    if (out_h)
    {
        const size_t row = base / ncol, c = base % ncol + j;
        out_h[row * ncol + inv[c]] = __float2half_rn(v);
    }
}
// Prefill attention, GQA-shared: block = (query row t, kv head), 256 threads; the G = nh / nkv query heads of the kv
// head share every K and V row read. Keys in chunks of 64 with an online softmax: warp w scores keys w*8..w*8+7
// (lane l holds dims l*8..l*8+7 of all G queries), then thread d accumulates dim d for the G heads. Keys are
// 0 .. p0+t, or the selected list sel[t] (QSA) when sel != null. out = softmax V * sigmoid(gate). hd = 256, G <= 12.
#define AG 12
extern "C" __global__ void attn_rows2(const float* __restrict__ q, const float* __restrict__ gate, const half* __restrict__ kcache,
                                      const half* __restrict__ vcache, const int* __restrict__ sel, int sel_stride, const int* __restrict__ n_sel,
                                      float* __restrict__ out, int nh, int nkv, int hd, int p0, float scale)
{
    const int CH = 64;
    __shared__ float sc[AG][CH];
    __shared__ int keys[CH];
    __shared__ float mrun[AG], lrun[AG], fac[AG];
    int t = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int G = nh / nkv;
    int n = sel ? n_sel[t] : p0 + t + 1;
    float qa[AG][8];
#pragma unroll
    for (int g = 0; g < AG; ++g)
        if (g < G)
        {
            const float4* qp = (const float4*) (q + ((size_t) t * nh + kh * G + g) * hd + lane * 8);
            float4 x = qp[0], y = qp[1];
            qa[g][0] = x.x; qa[g][1] = x.y; qa[g][2] = x.z; qa[g][3] = x.w; qa[g][4] = y.x; qa[g][5] = y.y; qa[g][6] = y.z; qa[g][7] = y.w;
        }
    if (tid < AG) { mrun[tid] = -FLT_MAX; lrun[tid] = 0.f; }
    float acc[AG];
#pragma unroll
    for (int g = 0; g < AG; ++g) acc[g] = 0.f;
    __syncthreads();
    for (int k0 = 0; k0 < n; k0 += CH)
    {
        if (tid < CH) keys[tid] = k0 + tid < n ? (sel ? sel[(size_t) t * sel_stride + k0 + tid] : k0 + tid) : -1;
        __syncthreads();
        for (int i = 0; i < 8; ++i)
        {
            int kl = w * 8 + i, j = keys[kl];
            if (j >= 0)
            {
                float4 x, y;
                kv8(kcache + ((size_t) j * nkv + kh) * hd + lane * 8, x, y);
#pragma unroll
                for (int g = 0; g < AG; ++g)
                    if (g < G)
                    {
                        float s = qa[g][0] * x.x + qa[g][1] * x.y + qa[g][2] * x.z + qa[g][3] * x.w + qa[g][4] * y.x + qa[g][5] * y.y + qa[g][6] * y.z + qa[g][7] * y.w;
                        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
                        if (lane == 0) sc[g][kl] = s * scale;
                    }
            }
            else if (lane < AG) sc[lane][kl] = -FLT_MAX;
        }
        __syncthreads();
        // Online softmax per head: warp w handles heads w, w + 8 (2 keys per lane).
        for (int g = w; g < G; g += 8)
        {
            float a = sc[g][lane], b = sc[g][lane + 32];
            float mc = fmaxf(a, b);
            for (int o = 16; o > 0; o >>= 1) mc = fmaxf(mc, __shfl_xor_sync(0xffffffff, mc, o));
            float mo = mrun[g], M = fmaxf(mo, mc);
            float ea = keys[lane] >= 0 ? expf(a - M) : 0.f, eb = keys[lane + 32] >= 0 ? expf(b - M) : 0.f;
            float l = ea + eb;
            for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffff, l, o);
            sc[g][lane] = ea;
            sc[g][lane + 32] = eb;
            if (lane == 0)
            {
                float f = expf(mo - M);
                fac[g] = f;
                lrun[g] = lrun[g] * f + l;
                mrun[g] = M;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < AG; ++g)
            if (g < G) acc[g] *= fac[g];
        int nk = min(CH, n - k0);
        for (int i = 0; i < nk; ++i)
        {
            float v = __half2float(vcache[((size_t) keys[i] * nkv + kh) * hd + tid]);
#pragma unroll
            for (int g = 0; g < AG; ++g)
                if (g < G) acc[g] += sc[g][i] * v;
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < AG; ++g)
        if (g < G)
        {
            size_t o = ((size_t) t * nh + kh * G + g) * hd + tid;
            out[o] = acc[g] / lrun[g] * sigm(gate[o]);
        }
}

// attn_rows2 with the scores on tensor cores (Q as A fragments, K rows as B; f16 inputs, f32 accumulation).
extern "C" __global__ void attn_rows3(const float* __restrict__ q, const float* __restrict__ gate, const half* __restrict__ kcache,
                                      const half* __restrict__ vcache, const int* __restrict__ sel, int sel_stride, const int* __restrict__ n_sel,
                                      float* __restrict__ out, int nh, int nkv, int hd, int p0, float scale)
{
    const int CH = 64;
    __shared__ float sc[AG][CH];
    __shared__ int keys[CH];
    __shared__ float mrun[AG], lrun[AG], fac[AG];
    int t = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int G = nh / nkv;
    int n = sel ? n_sel[t] : p0 + t + 1;
    // Q (G <= 12 heads, padded to 16 rows) as mma A fragments over hd = 256 (16 k-steps), f16.
    int q4 = lane & 3, gid = lane >> 2;
    // Q = hi + lo, both f16, in shared memory (rows = heads, padded to 16): two mma per k-step give the scores ~f32
    // precision on Q (K is f16 in the cache anyway). Fragments are loaded per k-step (no Q registers held).
    __shared__ __align__(16) half qhi[16][256 + 8];
    __shared__ __align__(16) half qlo[16][256 + 8];
    for (int i = tid; i < 16 * 256; i += blockDim.x)
    {
        int g = i / 256, d = i % 256;
        float v = g < G ? q[((size_t) t * nh + kh * G + g) * hd + d] : 0.f;
        half hv = __float2half(v);
        qhi[g][d] = hv;
        qlo[g][d] = __float2half(v - __half2float(hv));
    }
    if (tid < AG) { mrun[tid] = -FLT_MAX; lrun[tid] = 0.f; }
    float acc[AG];
#pragma unroll
    for (int g = 0; g < AG; ++g) acc[g] = 0.f;
    __syncthreads();
    for (int k0 = 0; k0 < n; k0 += CH)
    {
        if (tid < CH) keys[tid] = k0 + tid < n ? (sel ? sel[(size_t) t * sel_stride + k0 + tid] : k0 + tid) : -1;
        __syncthreads();
        {
            // Scores of this warp's 8 keys for all heads: 16 mma over hd (B = K rows, key = column gid).
            int kl = w * 8 + gid, j = keys[kl];
            const half* kp = kcache + ((size_t) (j >= 0 ? j : 0) * nkv + kh) * hd;
            float cc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 16; ++kk)
            {
                uint32_t b0 = j >= 0 ? *(const uint32_t*) (kp + kk * 16 + 2 * q4) : 0u;
                uint32_t b1 = j >= 0 ? *(const uint32_t*) (kp + kk * 16 + 8 + 2 * q4) : 0u;
                int d0 = kk * 16 + 2 * q4;
                uint32_t h0 = *(const uint32_t*) &qhi[gid][d0], h1 = *(const uint32_t*) &qhi[gid + 8][d0];
                uint32_t h2 = *(const uint32_t*) &qhi[gid][d0 + 8], h3 = *(const uint32_t*) &qhi[gid + 8][d0 + 8];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(cc[0]), "+f"(cc[1]), "+f"(cc[2]), "+f"(cc[3])
                             : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(b0), "r"(b1));
                uint32_t l0 = *(const uint32_t*) &qlo[gid][d0], l1 = *(const uint32_t*) &qlo[gid + 8][d0];
                uint32_t l2 = *(const uint32_t*) &qlo[gid][d0 + 8], l3 = *(const uint32_t*) &qlo[gid + 8][d0 + 8];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(cc[0]), "+f"(cc[1]), "+f"(cc[2]), "+f"(cc[3])
                             : "r"(l0), "r"(l1), "r"(l2), "r"(l3), "r"(b0), "r"(b1));
            }
            // c: (head gid, key 2q4), (gid, 2q4+1), (gid+8, 2q4), (gid+8, 2q4+1) of this warp's 8 keys.
            int k0l = w * 8 + 2 * q4;
            bool v0 = keys[k0l] >= 0, v1 = keys[k0l + 1] >= 0;
            if (gid < G) { sc[gid][k0l] = v0 ? cc[0] * scale : -FLT_MAX; sc[gid][k0l + 1] = v1 ? cc[1] * scale : -FLT_MAX; }
            if (gid + 8 < G) { sc[gid + 8][k0l] = v0 ? cc[2] * scale : -FLT_MAX; sc[gid + 8][k0l + 1] = v1 ? cc[3] * scale : -FLT_MAX; }
        }
        __syncthreads();
        // Online softmax per head: warp w handles heads w, w + 8 (2 keys per lane).
        for (int g = w; g < G; g += 8)
        {
            float a = sc[g][lane], b = sc[g][lane + 32];
            float mc = fmaxf(a, b);
            for (int o = 16; o > 0; o >>= 1) mc = fmaxf(mc, __shfl_xor_sync(0xffffffff, mc, o));
            float mo = mrun[g], M = fmaxf(mo, mc);
            float ea = keys[lane] >= 0 ? expf(a - M) : 0.f, eb = keys[lane + 32] >= 0 ? expf(b - M) : 0.f;
            float l = ea + eb;
            for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffff, l, o);
            sc[g][lane] = ea;
            sc[g][lane + 32] = eb;
            if (lane == 0)
            {
                float f = expf(mo - M);
                fac[g] = f;
                lrun[g] = lrun[g] * f + l;
                mrun[g] = M;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < AG; ++g)
            if (g < G) acc[g] *= fac[g];
        int nk = min(CH, n - k0);
        for (int i = 0; i < nk; ++i)
        {
            float v = __half2float(vcache[((size_t) keys[i] * nkv + kh) * hd + tid]);
#pragma unroll
            for (int g = 0; g < AG; ++g)
                if (g < G) acc[g] += sc[g][i] * v;
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < AG; ++g)
        if (g < G)
        {
            size_t o = ((size_t) t * nh + kh * G + g) * hd + tid;
            out[o] = acc[g] / lrun[g] * sigm(gate[o]);
        }
}

// out[t, i] += sum over the token's ranks whose assignment row lies in [r0, r1) (rank order) of w * ydc[row - r0, i].
extern "C" __global__ void moe_combine_chunk(const float* __restrict__ ydc, const int* __restrict__ slot, const float* __restrict__ w,
                                             float* __restrict__ out, int k, int h, int T, int r0, int r1)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) T * h) return;
    int t = idx / h, i = idx % h;
    float acc = 0.f;
    bool any = false;
    for (int r = 0; r < k; ++r)
    {
        int s = slot[t * k + r];
        if (s >= r0 && s < r1) { acc += w[t * k + r] * ydc[(size_t) (s - r0) * h + i]; any = true; }
    }
    if (any) out[idx] += acc;
}

// One chunk's expert outputs into `out`, touching only the chunk's own rows (cuda LOG L-042): segment g is one token
// (seg_tok[g]) with its rows in ascending routing rank (ent[seg_off[g] .. seg_off[g+1]]: chunk-local row, index into
// w). Same summation order as moe_combine_chunk, so bit-identical, without scanning every token of the pass.
// grid (h / 128, nseg), block 128.
extern "C" __global__ void moe_combine_csr(const float* __restrict__ ydc, const int* __restrict__ ent_row,
                                           const int* __restrict__ ent_w, const int* __restrict__ seg_tok,
                                           const int* __restrict__ seg_off, const float* __restrict__ w,
                                           float* __restrict__ out, int h)
{
    int g = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h) return;
    // Sequential into out (L-064): continuing from the previous chunks' sum, so the grouping doesn't depend on how the
    // token's experts fall into chunks.
    float* o = out + (size_t) seg_tok[g] * h + i;
    float acc = *o;
    for (int e = seg_off[g]; e < seg_off[g + 1]; ++e)
        acc += w[ent_w[e]] * ydc[(size_t) ent_row[e] * h + i];
    *o = acc;
}

// out[t, i] += sigmoid(sg[t]) * ys[t, i] (shared expert, after the routed chunks).
extern "C" __global__ void moe_add_shared(const float* __restrict__ ys, const float* __restrict__ sg, float* __restrict__ out, int h, int T)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) T * h) return;
    out[idx] += sigm(sg[idx / h]) * ys[idx];
}

// Calibration statistics (WORKPLAN 3.4, cuda LOG L-045): per expert, the sum of squares of each input feature over the
// rows routed to it. acc[eid[dsel[j]] * n + i] += x[tok[j] * n + i]^2 for chunk-local row j (tok = nullptr: row j).
// grid (n / 128, na), block 128. Order-dependent float sums are fine for statistics.
extern "C" __global__ void moe_stats_sq(const float* __restrict__ x, const int* __restrict__ tok, const int* __restrict__ dsel,
                                        const int* __restrict__ eid, float* __restrict__ acc, int n)
{
    int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int src = tok ? tok[j] : j;
    float v = x[(size_t) src * n + i];
    atomicAdd(&acc[(size_t) eid[dsel[j]] * n + i], v * v);
}

// Pooled per-layer Hessian (WORKPLAN 3.4, cuda LOG L-047): H += X^T X over rows of x (n columns), H [n][n] f32.
// 32×32 output tiles, rows streamed through shared memory in steps of 32. grid (n/32, n/32), block (32, 8).
extern "C" __global__ void hess_accum(const float* __restrict__ x, int rows, int n, float* __restrict__ H)
{
    __shared__ float a[32][33], b[32][33];
    int bi = blockIdx.y * 32, bj = blockIdx.x * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int r0 = 0; r0 < rows; r0 += 32)
    {
        for (int k = ty; k < 32; k += 8)
        {
            int r = r0 + k;
            a[k][tx] = r < rows ? x[(size_t) r * n + bi + tx] : 0.f;
            b[k][tx] = r < rows ? x[(size_t) r * n + bj + tx] : 0.f;
        }
        __syncthreads();
        for (int k = 0; k < 32; ++k)
        {
            float bv = b[k][tx];
            for (int q = 0; q < 4; ++q) acc[q] += a[k][ty + 8 * q] * bv;
        }
        __syncthreads();
    }
    for (int q = 0; q < 4; ++q) H[(size_t) (bi + ty + 8 * q) * n + bj + tx] += acc[q];
}

// ------------------------------------------------------------------------------------------------ warp rotations (2.18)
// H128 by one warp: element i = lane * 4 + e. Stages h = 1, 2 inside a lane, h = 4 .. 64 across lanes by shfl_xor.
// Same butterflies, order and operands as the shared-memory versions (lower = a + b, upper = b - a with a = own,
// b = partner), so results are bit-identical; no block barriers. Blocks of 128 threads = 4 chunks of 128.
__device__ __forceinline__ void h128_warp(float v[4], int lane)
{
    float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    // __fadd_rn / __fsub_rn / __fmul_rn: no FMA contraction, so rounding matches the shared-memory versions exactly.
    v[0] = __fadd_rn(a0, a1); v[1] = __fsub_rn(a0, a1); v[2] = __fadd_rn(a2, a3); v[3] = __fsub_rn(a2, a3);   // h = 1
    a0 = v[0]; a1 = v[1]; a2 = v[2]; a3 = v[3];
    v[0] = __fadd_rn(a0, a2); v[1] = __fadd_rn(a1, a3); v[2] = __fsub_rn(a0, a2); v[3] = __fsub_rn(a1, a3);   // h = 2
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)                                         // h = 4 .. 64
    {
        bool up = lane & m;
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            float o = __shfl_xor_sync(0xffffffff, v[e], m);
            v[e] = up ? __fsub_rn(o, v[e]) : __fadd_rn(v[e], o);
        }
    }
}

__device__ __forceinline__ float4 h4f(const half* p)
{
    uint2 u = *reinterpret_cast<const uint2*>(p);
    float2 a = __half22float2(*reinterpret_cast<half2*>(&u.x)), b = __half22float2(*reinterpret_cast<half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void st4h(half* p, const float v[4])
{
    half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
    uint2 u = make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
    *reinterpret_cast<uint2*>(p) = u;
}

// As rot_rows_in: grid (ceil(K/512), T), 128 threads.
extern "C" __global__ void rot_rows_in_w(const float* __restrict__ x, int x_stride, const int* __restrict__ rows,
                                         const half* __restrict__ suh, half* __restrict__ xr, int k)
{
    int lane = threadIdx.x & 31, chunk = blockIdx.x * 4 + (threadIdx.x >> 5), t = blockIdx.y;
    if (chunk * 128 >= k) return;
    int off = chunk * 128 + lane * 4, r = rows ? rows[t] : t;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t) r * x_stride + off);
    float4 sv = h4f(suh + off);
    float v[4] = { __fmul_rn(xv.x, sv.x), __fmul_rn(xv.y, sv.y), __fmul_rn(xv.z, sv.z), __fmul_rn(xv.w, sv.w) };
    h128_warp(v, lane);
    for (int e = 0; e < 4; ++e) v[e] = __fmul_rn(v[e], 0.08838834764831845f);
    st4h(xr + (size_t) t * k + off, v);
}

// As rot_rows_out: grid (ceil(N/512), T), 128 threads.
extern "C" __global__ void rot_rows_out_w(float* __restrict__ y, int n, const half* __restrict__ svh)
{
    int lane = threadIdx.x & 31, chunk = blockIdx.x * 4 + (threadIdx.x >> 5), t = blockIdx.y;
    if (chunk * 128 >= n) return;
    int off = chunk * 128 + lane * 4;
    float* yr = y + (size_t) t * n + off;
    float4 yv = *reinterpret_cast<float4*>(yr);
    float4 sv = h4f(svh + off);
    float v[4] = { yv.x, yv.y, yv.z, yv.w };
    h128_warp(v, lane);
    *reinterpret_cast<float4*>(yr) = make_float4(__fmul_rn(__fmul_rn(v[0], 0.08838834764831845f), sv.x), __fmul_rn(__fmul_rn(v[1], 0.08838834764831845f), sv.y),
                                                 __fmul_rn(__fmul_rn(v[2], 0.08838834764831845f), sv.z), __fmul_rn(__fmul_rn(v[3], 0.08838834764831845f), sv.w));
}

// As rot_rows_in_g: grid (ceil(K/512), A), 128 threads.
extern "C" __global__ void rot_rows_in_g_w(const float* __restrict__ x, int x_stride, const int* __restrict__ tok,
                                           const Exl3Desc* __restrict__ desc, const int* __restrict__ dsel, half* __restrict__ xr, int k)
{
    int lane = threadIdx.x & 31, chunk = blockIdx.x * 4 + (threadIdx.x >> 5), a = blockIdx.y;
    if (chunk * 128 >= k) return;
    int off = chunk * 128 + lane * 4;
    const half* suh = desc[dsel[a]].suh;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t) tok[a] * x_stride + off);
    float4 sv = h4f(suh + off);
    float v[4] = { __fmul_rn(xv.x, sv.x), __fmul_rn(xv.y, sv.y), __fmul_rn(xv.z, sv.z), __fmul_rn(xv.w, sv.w) };
    h128_warp(v, lane);
    for (int e = 0; e < 4; ++e) v[e] = __fmul_rn(v[e], 0.08838834764831845f);
    st4h(xr + (size_t) a * k + off, v);
}

// As rot_rows_out_g: grid (ceil(N/512), A), 128 threads.
extern "C" __global__ void rot_rows_out_g_w(float* __restrict__ y, int n, const Exl3Desc* __restrict__ desc, const int* __restrict__ dsel)
{
    int lane = threadIdx.x & 31, chunk = blockIdx.x * 4 + (threadIdx.x >> 5), a = blockIdx.y;
    if (chunk * 128 >= n) return;
    int off = chunk * 128 + lane * 4;
    const half* svh = desc[dsel[a]].svh;
    float* yr = y + (size_t) a * n + off;
    float4 yv = *reinterpret_cast<float4*>(yr);
    float4 sv = h4f(svh + off);
    float v[4] = { yv.x, yv.y, yv.z, yv.w };
    h128_warp(v, lane);
    *reinterpret_cast<float4*>(yr) = make_float4(__fmul_rn(__fmul_rn(v[0], 0.08838834764831845f), sv.x), __fmul_rn(__fmul_rn(v[1], 0.08838834764831845f), sv.y),
                                                 __fmul_rn(__fmul_rn(v[2], 0.08838834764831845f), sv.z), __fmul_rn(__fmul_rn(v[3], 0.08838834764831845f), sv.w));
}

// Gate / up output rotations + SwiGLU + the down projection's input rotation in one pass (cuda LOG L-063): per
// assignment row a and 128-wide chunk, the same operations in the same order as rot_rows_out_g_w (gate), rot_rows_out_g_w
// (up), swiglu_flat and rot_rows_in_g_w (down, identity gather) — bit-identical, without the f32 round trips.
// grid (ceil(n/512), A), 128 threads; yg / yu [A, n] f32 (GEMM outputs, unrotated), xr [A, n] f16 (down input).
extern "C" __global__ void gu_swiglu_rot_g_w(const float* __restrict__ yg, const float* __restrict__ yu, int n,
                                             const Exl3Desc* __restrict__ desc, const int* __restrict__ dg,
                                             const int* __restrict__ du, const int* __restrict__ dd, half* __restrict__ xr)
{
    int lane = threadIdx.x & 31, chunk = blockIdx.x * 4 + (threadIdx.x >> 5), a = blockIdx.y;
    if (chunk * 128 >= n) return;
    int off = chunk * 128 + lane * 4;
    const float c = 0.08838834764831845f;
    float g[4], u[4];
    {
        float4 yv = *reinterpret_cast<const float4*>(yg + (size_t) a * n + off);
        float4 sv = h4f(desc[dg[a]].svh + off);
        float v[4] = { yv.x, yv.y, yv.z, yv.w };
        h128_warp(v, lane);
        g[0] = __fmul_rn(__fmul_rn(v[0], c), sv.x); g[1] = __fmul_rn(__fmul_rn(v[1], c), sv.y);
        g[2] = __fmul_rn(__fmul_rn(v[2], c), sv.z); g[3] = __fmul_rn(__fmul_rn(v[3], c), sv.w);
    }
    {
        float4 yv = *reinterpret_cast<const float4*>(yu + (size_t) a * n + off);
        float4 sv = h4f(desc[du[a]].svh + off);
        float v[4] = { yv.x, yv.y, yv.z, yv.w };
        h128_warp(v, lane);
        u[0] = __fmul_rn(__fmul_rn(v[0], c), sv.x); u[1] = __fmul_rn(__fmul_rn(v[1], c), sv.y);
        u[2] = __fmul_rn(__fmul_rn(v[2], c), sv.z); u[3] = __fmul_rn(__fmul_rn(v[3], c), sv.w);
    }
    float4 sv = h4f(desc[dd[a]].suh + off);
    float act[4] = { silu_(g[0]) * u[0], silu_(g[1]) * u[1], silu_(g[2]) * u[2], silu_(g[3]) * u[3] };
    float v[4] = { __fmul_rn(act[0], sv.x), __fmul_rn(act[1], sv.y), __fmul_rn(act[2], sv.z), __fmul_rn(act[3], sv.w) };
    h128_warp(v, lane);
    for (int e = 0; e < 4; ++e) v[e] = __fmul_rn(v[e], c);
    st4h(xr + (size_t) a * n + off, v);
}

// ------------------------------------------------------------------------------------------------ tiled attention (2.19)
// Prefill attention over query tiles (cuda LOG L-052): block (tile of 4 consecutive rows, KV head kh) with G = 12 query
// heads per KV head -> 48 rows (query qi = row / 12, head g = row % 12); keys walked in chunks of 32 positions, each
// chunk's K and V loaded once for all 48 rows (attn_rows3 re-reads them per row). Row key sets come as bitmaps
// (attn_bitmap: bit k of row t = key k selected; null = causal 0..pos); chunks no row selects are skipped (uniformly,
// no barrier). QK and PV on mma (f16 in, f32 accumulate; P rounded to f16; V^T fragments by ldmatrix.trans from a
// row-major V tile), online softmax per row. 256 threads; warps 0..5 compute scores (warp w: m-tile w / 2, key
// n-tiles 2(w % 2), +1; Q fragments in registers); all 8 warps do PV (warp w: head dims 32w .. 32w+31).
// Specialised: hd = 256, G = 12.
#define TA_Q 4
#define TA_R 48
#define TA_CH 32
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// bm[t * words + k / 32] |= 1 << (k % 32) for every selected key k of row t (bm zeroed before). grid (T), 256 threads.
extern "C" __global__ void attn_bitmap(const int* __restrict__ sel, int sel_stride, const int* __restrict__ n_sel,
                                       unsigned* __restrict__ bm, int words)
{
    int t = blockIdx.x, n = n_sel[t];
    const int* sp = sel + (size_t) t * sel_stride;
    unsigned* row = bm + (size_t) t * words;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        int k = sp[i];
        atomicOr(&row[k >> 5], 1u << (k & 31));
    }
}

// CQ (cuda LOG L-097): the keys come as the compacted union of the tile's selected keys instead of every 32-key
// window up to the diagonal. QSA selects 4-key blocks scattered over the context, so at depth nearly every window
// held some row's key and the window walk was close to dense (cost per token growing with depth); the union walk
// gathers only selected keys (as Strata's prompt_attn_kernel gathers a row's ids). Warp 0 refills a ring of
// (key | row mask << 28) entries from the bitmaps 16 words at a time; each chunk takes the next 32 entries.
#define TA_QC 544
template <bool CQ>
__device__ __forceinline__ void attn_tile_t(const float* __restrict__ q, const float* __restrict__ gate,
    const half* __restrict__ kcache, const half* __restrict__ vcache, const unsigned* __restrict__ bm, int words,
    float* __restrict__ out, int T, int nh, int nkv, int p0, float scale)
{
    constexpr int HD = 256, G = 12;
    __shared__ int qk[CQ ? TA_QC : 1];
    __shared__ int qhead, qcnt, qwc;
    __shared__ __align__(16) half sK[TA_CH][HD + 8];
    __shared__ __align__(16) half sV[TA_CH][HD + 8];
    __shared__ float sS[TA_R][TA_CH + 1];
    __shared__ __align__(16) half sP[TA_R][TA_CH + 8];
    __shared__ float mrun[TA_R], lrun[TA_R], corr[TA_R];
    int tile = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int q4 = lane & 3, gid = lane >> 2;
    int t0 = tile * TA_Q;
    int pos[TA_Q];
#pragma unroll
    for (int qi = 0; qi < TA_Q; ++qi) pos[qi] = t0 + qi < T ? p0 + t0 + qi : -1;
    int maxpos = max(max(pos[0], pos[1]), max(pos[2], pos[3]));
    if (tid < TA_R) { mrun[tid] = -FLT_MAX; lrun[tid] = 0.f; }
    if (tid == 0) { qhead = 0; qcnt = 0; qwc = 0; }
    int mt = w >> 1;
    uint32_t qa[16][4];
    if (w < 6)
    {
        int r0 = mt * 16 + gid, r1 = r0 + 8;
        int qi0 = r0 / G, g0 = r0 % G, qi1 = r1 / G, g1 = r1 % G;
        bool v0 = t0 + qi0 < T, v1 = t0 + qi1 < T;
        const float* qr0 = q + ((size_t) (v0 ? t0 + qi0 : 0) * nh + kh * G + g0) * HD;
        const float* qr1 = q + ((size_t) (v1 ? t0 + qi1 : 0) * nh + kh * G + g1) * HD;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk)
        {
            int d = kk * 16 + 2 * q4;
            half2 h0 = v0 ? __floats2half2_rn(qr0[d], qr0[d + 1]) : __floats2half2_rn(0.f, 0.f);
            half2 h1 = v1 ? __floats2half2_rn(qr1[d], qr1[d + 1]) : __floats2half2_rn(0.f, 0.f);
            half2 h2 = v0 ? __floats2half2_rn(qr0[d + 8], qr0[d + 9]) : __floats2half2_rn(0.f, 0.f);
            half2 h3 = v1 ? __floats2half2_rn(qr1[d + 8], qr1[d + 9]) : __floats2half2_rn(0.f, 0.f);
            qa[kk][0] = *reinterpret_cast<uint32_t*>(&h0); qa[kk][1] = *reinterpret_cast<uint32_t*>(&h1);
            qa[kk][2] = *reinterpret_cast<uint32_t*>(&h2); qa[kk][3] = *reinterpret_cast<uint32_t*>(&h3);
        }
    }
    float o[3][4][4];
#pragma unroll
    for (int m = 0; m < 3; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n) o[m][n][0] = o[m][n][1] = o[m][n][2] = o[m][n][3] = 0.f;
    __syncthreads();
    const int nw = maxpos / 32 + 1;
    for (int c = 0;; ++c)
    {
        int k0 = c * TA_CH, qh = 0, nc = 0;
        unsigned mk[TA_Q];
        if constexpr (CQ)
        {
            if (w == 0)
            {
                int cnt = qcnt, wc = qwc;
                const int h0 = qhead;
                while (cnt < TA_CH && wc < nw)
                {
                    int wi = wc + lane;
                    unsigned m[TA_Q], u = 0u;
#pragma unroll
                    for (int qi = 0; qi < TA_Q; ++qi)
                    {
                        int pq = pos[qi], kb = wi * 32;
                        unsigned causal = pq < kb ? 0u : (pq - kb >= 31 ? 0xffffffffu : ((1u << (pq - kb + 1)) - 1u));
                        m[qi] = (lane < 16 && wi < nw && pq >= 0) ? (bm[(size_t) (t0 + qi) * words + wi] & causal) : 0u;
                        u |= m[qi];
                    }
                    int pc = __popc(u), inc = pc;
                    for (int of = 1; of < 32; of <<= 1) { int y = __shfl_up_sync(0xffffffff, inc, of); if (lane >= of) inc += y; }
                    int at = cnt + inc - pc;
                    while (u)
                    {
                        int b = __ffs(u) - 1;
                        u &= u - 1;
                        int mm = (int) (((m[0] >> b) & 1u) | (((m[1] >> b) & 1u) << 1) | (((m[2] >> b) & 1u) << 2) | (((m[3] >> b) & 1u) << 3));
                        qk[(h0 + at++) % TA_QC] = (wi * 32 + b) | (mm << 28);
                    }
                    cnt += __shfl_sync(0xffffffff, inc, 31);
                    wc += 16;
                }
                if (lane == 0) { qcnt = cnt; qwc = wc; }
            }
            __syncthreads();
            qh = qhead;
            nc = min(qcnt, TA_CH);
            if (nc == 0) break;   // uniform
        }
        else
        {
            if (k0 > maxpos) break;
#pragma unroll
            for (int qi = 0; qi < TA_Q; ++qi)
            {
                int pq = pos[qi];
                unsigned causal = pq < k0 ? 0u : (pq - k0 >= 31 ? 0xffffffffu : ((1u << (pq - k0 + 1)) - 1u));
                mk[qi] = (pq >= 0 && bm) ? (bm[(size_t) (t0 + qi) * words + c] & causal) : causal;
            }
            if ((mk[0] | mk[1] | mk[2] | mk[3]) == 0u) continue;   // uniform across the block
        }
        for (int i = tid; i < TA_CH * HD / 8; i += 256)
        {
            int kl = i / (HD / 8), dc = (i % (HD / 8)) * 8;
            int key = CQ ? (qk[(qh + min(kl, nc - 1)) % TA_QC] & 0x0fffffff) : min(k0 + kl, maxpos);
            size_t off = ((size_t) key * nkv + kh) * HD + dc;
            *reinterpret_cast<uint4*>(&sK[kl][dc]) = *reinterpret_cast<const uint4*>(kcache + off);
            *reinterpret_cast<uint4*>(&sV[kl][dc]) = *reinterpret_cast<const uint4*>(vcache + off);
        }
        __syncthreads();
        if (w < 6)
        {
#pragma unroll
            for (int nn = 0; nn < 2; ++nn)
            {
                int nt = (w & 1) * 2 + nn;
                float cc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 16; ++kk)
                {
                    const half* kp = &sK[nt * 8 + gid][kk * 16 + 2 * q4];
                    mma_f16(cc, qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], *reinterpret_cast<const uint32_t*>(kp), *reinterpret_cast<const uint32_t*>(kp + 8));
                }
                int r0 = mt * 16 + gid, r1 = r0 + 8, kc = nt * 8 + 2 * q4;
                unsigned m0, m1;
                if constexpr (CQ)
                {
                    // bit j of m: entry j of this chunk selected by the row's query
                    unsigned e0 = kc < nc ? (unsigned) qk[(qh + kc) % TA_QC] >> 28 : 0u;
                    unsigned e1 = kc + 1 < nc ? (unsigned) qk[(qh + kc + 1) % TA_QC] >> 28 : 0u;
                    int s0 = r0 / G, s1 = r1 / G;
                    m0 = (((e0 >> s0) & 1u) << kc) | (((e1 >> s0) & 1u) << (kc + 1));
                    m1 = (((e0 >> s1) & 1u) << kc) | (((e1 >> s1) & 1u) << (kc + 1));
                }
                else
                {
                    m0 = mk[0]; m1 = mk[0];
#pragma unroll
                    for (int qi = 1; qi < TA_Q; ++qi) { if (r0 / G == qi) m0 = mk[qi]; if (r1 / G == qi) m1 = mk[qi]; }
                }
                sS[r0][kc] = (m0 >> kc) & 1u ? cc[0] * scale : -FLT_MAX;
                sS[r0][kc + 1] = (m0 >> (kc + 1)) & 1u ? cc[1] * scale : -FLT_MAX;
                sS[r1][kc] = (m1 >> kc) & 1u ? cc[2] * scale : -FLT_MAX;
                sS[r1][kc + 1] = (m1 >> (kc + 1)) & 1u ? cc[3] * scale : -FLT_MAX;
            }
        }
        __syncthreads();
        for (int r = w; r < TA_R; r += 8)
        {
            float sv = sS[r][lane];
            float mc = sv;
            for (int of = 16; of > 0; of >>= 1) mc = fmaxf(mc, __shfl_xor_sync(0xffffffff, mc, of));
            float mo = mrun[r], M = fmaxf(mo, mc);
            float e = sv > -FLT_MAX ? expf(sv - M) : 0.f;
            float se = e;
            for (int of = 16; of > 0; of >>= 1) se += __shfl_xor_sync(0xffffffff, se, of);
            sP[r][lane] = __float2half(e);
            if (lane == 0)
            {
                float cf = mo > -FLT_MAX ? expf(mo - M) : 0.f;
                corr[r] = cf;
                lrun[r] = lrun[r] * cf + se;
                mrun[r] = M;
            }
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < 3; ++m)
        {
            float c0 = corr[m * 16 + gid], c1 = corr[m * 16 + gid + 8];
#pragma unroll
            for (int n = 0; n < 4; ++n) { o[m][n][0] *= c0; o[m][n][1] *= c0; o[m][n][2] *= c1; o[m][n][3] *= c1; }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
            {
                const half* p0p = &sP[m * 16 + gid][ks * 16 + 2 * q4];
                const half* p1p = &sP[m * 16 + gid + 8][ks * 16 + 2 * q4];
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(p0p), a1 = *reinterpret_cast<const uint32_t*>(p1p);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(p0p + 8), a3 = *reinterpret_cast<const uint32_t*>(p1p + 8);
#pragma unroll
                for (int n = 0; n < 4; ++n)
                {
                    // B (16 keys x 8 dims, col layout) from row-major V: ldmatrix x2 trans, rows = keys ks*16 + (lane & 15).
                    uint32_t b0, b1;
                    const half* vp = &sV[ks * 16 + (lane & 15)][w * 32 + n * 8];
                    unsigned sa = (unsigned) __cvta_generic_to_shared(vp);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(sa));
                    mma_f16(o[m][n], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if (CQ && tid == 0) { qhead = (qh + nc) % TA_QC; qcnt -= nc; }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 3; ++m)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
        {
            int r = m * 16 + gid + hh * 8, qi = r / G, g = r % G, t = t0 + qi;
            if (t >= T || lrun[r] <= 0.f) continue;
            float inv = 1.f / lrun[r];
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                {
                    int d = w * 32 + n * 8 + 2 * q4 + j;
                    size_t oi = ((size_t) t * nh + kh * G + g) * HD + d;
                    out[oi] = o[m][n][hh * 2 + j] * inv * sigm(gate[oi]);
                }
        }
}

// attn_q8 (cuda L-154, Strata's prompt_attn_i8v3 method on our q8 KV records): one 128-thread block per (row,
// KV head) over that row's own selected keys (no tile union). Warp w owns dims 64w..64w+63 = one scale group of the
// record (512 int8 codes, then 8 fp16 scales per cell): scores per warp as f16 mma on the exact int8 codes, times
// the group's K scale, summed over the 4 warps in order; the online softmax by rows (3 per warp); p.v per warp with
// the V scale folded into p. Each warp gathers only its own K / V slices (cp.async, one stage each: K(c+1) during
// softmax(c) and p.v(c), V(c+1) during scores(c+1)). grid (T, nkv), 128 threads.
__device__ __forceinline__ uint32_t pack_q8(float lo, float hi)
{
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t q8_h2(int lo, int hi)
{
    __half2 h = __halves2half2(__int2half_rn(lo), __int2half_rn(hi));
    return *reinterpret_cast<uint32_t*>(&h);
}
// Two int8 codes (byte 0 and byte 1 of `two`) as an exact half2: (code ^ 0x80) under the f16 exponent of 1024 is
// 1024 + code + 128; minus 1152 (exact for integers below 2048). Same values as q8_h2, without the I2F conversions.
__device__ __forceinline__ uint32_t q8_h2b(uint32_t two)
{
    const uint32_t x = __byte_perm(two ^ 0x8080u, 0x64u, 0x4140);
    __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&x), __half2half2(__ushort_as_half(0x6480)));
    return *reinterpret_cast<uint32_t*>(&h);
}
template <bool B> __device__ __forceinline__ uint32_t q8_pair(const signed char* p)   // p[0], p[1]; p even
{
    if (B) return q8_h2b(*reinterpret_cast<const unsigned short*>(p));
    return q8_h2(p[0], p[1]);
}
__device__ __forceinline__ void q8_cp16(void* dst, const void* src)
{
    uint32_t d = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}
template <bool FB> __device__ __forceinline__ void attn_q8_t(const float* __restrict__ q, const float* __restrict__ gate,
    const unsigned char* __restrict__ rk, const unsigned char* __restrict__ rv, const int* __restrict__ sel, int sel_stride,
    const int* __restrict__ n_sel, float* __restrict__ out, int nh, int nkv, int p0, float scale)
{
    constexpr int HD = 256, G = 12, CH = 32, KR = 80;
    __shared__ __align__(16) signed char sK[4][CH][KR];
    __shared__ __align__(16) signed char sV[4][CH][KR];
    __shared__ float sks[4][CH], svs[4][CH];
    __shared__ float part[4][16][CH + 1];
    __shared__ float sP[16][CH + 1];
    __shared__ float mrun[16], lrun[16], corr[16];
    const int t = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gid = lane >> 2, q4 = lane & 3;
    const int kvp = nkv * HD, rec = kvp + kvp / 64 * 2, pos = p0 + t;
    const int n = n_sel[t];
    const int* sl = sel + (size_t) t * sel_stride;
    const int nch = (n + CH - 1) / CH;
    // q fragments of this warp's 64 dims (rows = the 12 heads, 12..15 zero)
    uint32_t qa[4][4];
    {
        const float* qb = q + ((size_t) t * nh + kh * G) * HD + 64 * w;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            const int d = ks * 16 + 2 * q4;
            const int r0 = gid, r1 = gid + 8;
            qa[ks][0] = pack_q8(r0 < G ? qb[(size_t) r0 * HD + d] : 0.f, r0 < G ? qb[(size_t) r0 * HD + d + 1] : 0.f);
            qa[ks][1] = pack_q8(r1 < G ? qb[(size_t) r1 * HD + d] : 0.f, r1 < G ? qb[(size_t) r1 * HD + d + 1] : 0.f);
            qa[ks][2] = pack_q8(r0 < G ? qb[(size_t) r0 * HD + d + 8] : 0.f, r0 < G ? qb[(size_t) r0 * HD + d + 9] : 0.f);
            qa[ks][3] = pack_q8(r1 < G ? qb[(size_t) r1 * HD + d + 8] : 0.f, r1 < G ? qb[(size_t) r1 * HD + d + 9] : 0.f);
        }
    }
    if (tid < 16) { mrun[tid] = -FLT_MAX; lrun[tid] = 0.f; }
    const int goff = kh * HD + 64 * w;            // this warp's codes in a record
    const int soff = kvp + (kh * 4 + w) * 2;      // its scale
    auto key_of = [&](int c, int i) -> int { const int j = c * CH + i; return sl[j < n ? j : n - 1]; };
    auto gather = [&](signed char (*dst)[KR], float* ds, const unsigned char* base, int c) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int i = lane + 32 * j, kk = i >> 2, pc = i & 3;
            q8_cp16(&dst[kk][pc * 16], base + (size_t) key_of(c, kk) * rec + goff + pc * 16);
        }
        ds[lane] = __half2float(*reinterpret_cast<const __half*>(base + (size_t) key_of(c, lane) * rec + soff));
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    gather(sK[w], sks[w], rk, 0);
    gather(sV[w], svs[w], rv, 0);
    __syncthreads();
    for (int c = 0; c < nch; ++c)
    {
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncwarp();
        // partial scores of this warp's dims: [16 rows][32 keys]
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            float cc[4] = {0.f, 0.f, 0.f, 0.f};
            const signed char* kr = sK[w][nt * 8 + gid];
#pragma unroll
            for (int ks = 0; ks < 4; ++ks)
            {
                const int d = ks * 16 + 2 * q4;
                const uint32_t b0 = q8_pair<FB>(kr + d), b1 = q8_pair<FB>(kr + d + 8);
                mma_f16(cc, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
            }
            const int kc = nt * 8 + 2 * q4;
            const float s0 = sks[w][kc], s1 = sks[w][kc + 1];
            part[w][gid][kc] = cc[0] * s0; part[w][gid][kc + 1] = cc[1] * s1;
            part[w][gid + 8][kc] = cc[2] * s0; part[w][gid + 8][kc + 1] = cc[3] * s1;
        }
        __syncwarp();
        if (c + 1 < nch) gather(sK[w], sks[w], rk, c + 1);
        else asm volatile("cp.async.commit_group;\n" ::);
        __syncthreads();
        // online softmax: warp w rows 3w .. 3w+2, lane = key
        const int key = c * CH + lane;
        const bool valid = key < n && sl[key < n ? key : 0] <= pos;
#pragma unroll
        for (int rr = 0; rr < 3; ++rr)
        {
            const int r = 3 * w + rr;
            const float sv_ = (part[0][r][lane] + part[1][r][lane] + part[2][r][lane] + part[3][r][lane]) * scale;
            float x = valid ? sv_ : -FLT_MAX;
            float mx = x;
            for (int of = 16; of > 0; of >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, of));
            const float mo = mrun[r], mn = fmaxf(mo, mx);
            const float pv = valid ? __expf(x - mn) : 0.f;
            float sum = pv;
            for (int of = 16; of > 0; of >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, of);
            sP[r][lane] = pv;
            if (lane == 0)
            {
                const float cr = __expf(mo - mn);
                corr[r] = cr;
                lrun[r] = lrun[r] * cr + sum;
                mrun[r] = mn;
            }
        }
        __syncthreads();
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncwarp();
        {
            const float c0 = gid < G ? corr[gid] : 1.f, c1 = gid + 8 < G ? corr[gid + 8] : 1.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
            {
                const int k0 = ks * 16 + 2 * q4;
                const float v0 = svs[w][k0], v1 = svs[w][k0 + 1], v8 = svs[w][k0 + 8], v9 = svs[w][k0 + 9];
                const int r0 = gid, r1 = gid + 8;
                const uint32_t a0 = pack_q8(r0 < G ? sP[r0][k0] * v0 : 0.f, r0 < G ? sP[r0][k0 + 1] * v1 : 0.f);
                const uint32_t a1 = pack_q8(r1 < G ? sP[r1][k0] * v0 : 0.f, r1 < G ? sP[r1][k0 + 1] * v1 : 0.f);
                const uint32_t a2 = pack_q8(r0 < G ? sP[r0][k0 + 8] * v8 : 0.f, r0 < G ? sP[r0][k0 + 9] * v9 : 0.f);
                const uint32_t a3 = pack_q8(r1 < G ? sP[r1][k0 + 8] * v8 : 0.f, r1 < G ? sP[r1][k0 + 9] * v9 : 0.f);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const int dcol = j * 8 + gid;
                    uint32_t b0, b1;
                    if (FB)
                    {
                        b0 = q8_h2b((uint32_t) (unsigned char) sV[w][k0][dcol] | ((uint32_t) (unsigned char) sV[w][k0 + 1][dcol] << 8));
                        b1 = q8_h2b((uint32_t) (unsigned char) sV[w][k0 + 8][dcol] | ((uint32_t) (unsigned char) sV[w][k0 + 9][dcol] << 8));
                    }
                    else
                    {
                        b0 = q8_h2(sV[w][k0][dcol], sV[w][k0 + 1][dcol]);
                        b1 = q8_h2(sV[w][k0 + 8][dcol], sV[w][k0 + 9][dcol]);
                    }
                    mma_f16(o[j], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncwarp();
        if (c + 1 < nch) gather(sV[w], svs[w], rv, c + 1);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    // out = o / l * sigmoid(gate)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
    {
        const int r = gid + hh * 8;
        if (r >= G) continue;
        const float inv = lrun[r] > 0.f ? 1.f / lrun[r] : 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e)
            {
                const int d = 64 * w + j * 8 + 2 * q4 + e;
                const size_t oi = ((size_t) t * nh + kh * G + r) * HD + d;
                out[oi] = o[j][hh * 2 + e] * inv * sigm(gate[oi]);
            }
    }
}

// attn_q8b: attn_q8 with the codes converted by q8_h2b (same values; bit-identical)
extern "C" __global__ void __launch_bounds__(128, 3) attn_q8(const float* __restrict__ q, const float* __restrict__ gate,
    const unsigned char* __restrict__ rk, const unsigned char* __restrict__ rv, const int* __restrict__ sel, int sel_stride,
    const int* __restrict__ n_sel, float* __restrict__ out, int nh, int nkv, int p0, float scale)
{ attn_q8_t<false>(q, gate, rk, rv, sel, sel_stride, n_sel, out, nh, nkv, p0, scale); }
extern "C" __global__ void __launch_bounds__(128, 3) attn_q8b(const float* __restrict__ q, const float* __restrict__ gate,
    const unsigned char* __restrict__ rk, const unsigned char* __restrict__ rv, const int* __restrict__ sel, int sel_stride,
    const int* __restrict__ n_sel, float* __restrict__ out, int nh, int nkv, int p0, float scale)
{ attn_q8_t<true>(q, gate, rk, rv, sel, sel_stride, n_sel, out, nh, nkv, p0, scale); }

extern "C" __global__ void __launch_bounds__(256) attn_tile(const float* __restrict__ q, const float* __restrict__ gate,
    const half* __restrict__ kcache, const half* __restrict__ vcache, const unsigned* __restrict__ bm, int words,
    float* __restrict__ out, int T, int nh, int nkv, int p0, float scale)
{ attn_tile_t<false>(q, gate, kcache, vcache, bm, words, out, T, nh, nkv, p0, scale); }

extern "C" __global__ void __launch_bounds__(256) attn_tile_cq(const float* __restrict__ q, const float* __restrict__ gate,
    const half* __restrict__ kcache, const half* __restrict__ vcache, const unsigned* __restrict__ bm, int words,
    float* __restrict__ out, int T, int nh, int nkv, int p0, float scale)
{ attn_tile_t<true>(q, gate, kcache, vcache, bm, words, out, T, nh, nkv, p0, scale); }

// ---------------------------------------------------------------------------------------------------------------
// Chunked GDN scan on the tensor cores (BESPOKE_PF_GDNC, default from 128 tokens, cuda LOG L-085; the method of Strata's gdn_tc_scan, our own
// numerics). WY form of the gated delta rule per value head, chunks of 32 tokens, gamma_t = inclusive sum of the
// log-decays from the chunk start, S0 the state before the chunk ([dk r][dv c]):
//   A[t][i] = beta_t exp(gamma_t - gamma_i) k_t.k_i (i < t),  T = (I + A)^-1,  P[t][i] = exp(gamma_t - gamma_i) q_t.k_i (i <= t)
//   Y_t = beta_t (v_t - exp(gamma_t) S0^T k_t),  D = T Y,  o_t = exp(gamma_t) S0^T q_t + sum_i P[t][i] D_i,
//   S = exp(gamma_L) S0 + sum_t exp(gamma_L - gamma_t) k_t D_t^T.
// gdnc_prep: a block per (chunk, key head): normalized k / q, T, P, per-token scalars, as bf16 hi / lo images (x =
// hi + lo, both bf16: bf16 keeps f32's exponent, so no scaling is needed; a product takes hi.hi + hi.lo + lo.hi in
// f32 accumulators, ~2^-16 relative). gdnc_scan: a block per value head, warp w owns value columns 16w..16w+15 of
// S^T in m16n8 accumulators (64 registers a lane); the m16n8k16 accumulator layout of two adjacent n-tiles is the A
// operand layout, so the state, Y and D feed the next product from registers.
#define GC 32
#define GCK 136   // bf16 k / q rows in shared memory (272 B: 8 rows of a fragment load on distinct banks)
#define GCT 40    // bf16 T / P rows (80 B)
#define GCV 132   // f32 v rows

__device__ __forceinline__ void bf_split(float x, __nv_bfloat16& h, __nv_bfloat16& l)
{
    h = __float2bfloat16_rn(x);
    l = __float2bfloat16_rn(x - __bfloat162float(h));
}
__device__ __forceinline__ uint32_t bf_pack(__nv_bfloat16 a, __nv_bfloat16 b)
{
    return (uint32_t) __bfloat16_as_ushort(a) | ((uint32_t) __bfloat16_as_ushort(b) << 16);
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Accumulator tiles j0 = 2kk, j0 + 1 (8 columns each) -> the hi / lo A fragments of the k16 step kk.
__device__ __forceinline__ void acc_to_a(const float* t0, const float* t1, uint32_t* ah, uint32_t* al)
{
    __nv_bfloat16 h[8], l[8];
    bf_split(t0[0], h[0], l[0]); bf_split(t0[1], h[1], l[1]); bf_split(t0[2], h[2], l[2]); bf_split(t0[3], h[3], l[3]);
    bf_split(t1[0], h[4], l[4]); bf_split(t1[1], h[5], l[5]); bf_split(t1[2], h[6], l[6]); bf_split(t1[3], h[7], l[7]);
    ah[0] = bf_pack(h[0], h[1]); ah[1] = bf_pack(h[2], h[3]); ah[2] = bf_pack(h[4], h[5]); ah[3] = bf_pack(h[6], h[7]);
    al[0] = bf_pack(l[0], l[1]); al[1] = bf_pack(l[2], l[3]); al[2] = bf_pack(l[4], l[5]); al[3] = bf_pack(l[6], l[7]);
}
// c += A . B in three bf16 products (hi.hi + hi.lo + lo.hi).
__device__ __forceinline__ void mma3(float* c, const uint32_t* ah, const uint32_t* al, uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1)
{
    mma_bf16(c, al, bh0, bh1);
    mma_bf16(c, ah, bl0, bl1);
    mma_bf16(c, ah, bh0, bh1);
}

// grid (nch, nk), 256 threads. Tokens t0 + ch * 32 .. of the call (< T). Outputs per chunk:
//   kq [ch][kh][4: k hi, k lo, q hi, q lo][32][128] bf16; tp [ch][vh][4: T hi, T lo, P hi, P lo][32][32] bf16;
//   sc [ch][vh][32] float4 (beta, exp(gamma), exp(gamma_L - gamma), exp(gamma_L)). Past T: zero k / q / beta, gate 0.
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// x0, x1 (x 2^8) -> f16 hi / lo pairs packed as m16n8k16 operand registers (Strata's gdn_tc split)
__device__ __forceinline__ void f16_split2(float x0, float x1, uint32_t& h, uint32_t& l)
{
    x0 *= 256.f; x1 *= 256.f;
    const __half h0 = __float2half_rn(x0), h1 = __float2half_rn(x1);
    const __half l0 = __float2half_rn(x0 - __half2float(h0)), l1 = __float2half_rn(x1 - __half2float(h1));
    h = (uint32_t) __half_as_ushort(h0) | ((uint32_t) __half_as_ushort(h1) << 16);
    l = (uint32_t) __half_as_ushort(l0) | ((uint32_t) __half_as_ushort(l1) << 16);
}
template <bool TC>
__device__ __forceinline__ void gdnc_prep_body(const float* __restrict__ conv, int conv_stride, const float* __restrict__ a,
                                                            const float* __restrict__ b, const void* __restrict__ a_log,
                                                            const void* __restrict__ dt_bias, int pwtype, int nk, int nv, int t0, int T,
                                                            __nv_bfloat16* __restrict__ kq, __nv_bfloat16* __restrict__ tp, float4* __restrict__ sc)
{
    __shared__ float smem[2 * GC * 129 + 2 * GC * (GC + 1)];   // 41.5 KB; A (3 heads) over k / q once they are read
    float (*sk)[129] = (float (*)[129]) smem, (*sq)[129] = (float (*)[129]) (smem + GC * 129);
    float (*skk)[GC + 1] = (float (*)[GC + 1]) (smem + 2 * GC * 129), (*sqk)[GC + 1] = skk + GC;
    float (*sa)[GC][GC + 1] = (float (*)[GC][GC + 1]) smem;
    const int ch = blockIdx.x, kh = blockIdx.y, nkh = gridDim.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tb = t0 + ch * GC, n = min(GC, T - tb), kd = nk * 128;
    for (int p = tid; p < GC * 128; p += 256)
    {
        int t = p >> 7, r = p & 127;
        const float* cr = conv + (size_t) (tb + t) * conv_stride;
        sq[t][r] = t < n ? cr[kh * 128 + r] : 0.f;
        sk[t][r] = t < n ? cr[kd + kh * 128 + r] : 0.f;
    }
    __syncthreads();
    // Normalize (as gdn_seq2: q * rsqrt(|q|^2 + 1e-6) / sqrt(128), k * rsqrt(|k|^2 + 1e-6)); warp w: tokens 4w..4w+3.
    for (int t = warp * 4; t < warp * 4 + 4; ++t)
    {
        float qs = 0.f, ks = 0.f;
        for (int r = lane; r < 128; r += 32) { qs += sq[t][r] * sq[t][r]; ks += sk[t][r] * sk[t][r]; }
        for (int o = 16; o > 0; o >>= 1) { qs += __shfl_xor_sync(0xffffffff, qs, o); ks += __shfl_xor_sync(0xffffffff, ks, o); }
        float fq = rsqrtf(qs + 1e-6f) * rsqrtf(128.f), fk = rsqrtf(ks + 1e-6f);
        for (int r = lane; r < 128; r += 32) { sq[t][r] *= fq; sk[t][r] *= fk; }
    }
    __syncthreads();
    {
        __nv_bfloat16* o = kq + ((size_t) ch * nkh + kh) * 4 * GC * 128;
        for (int p = tid; p < GC * 128; p += 256)
        {
            int t = p >> 7, r = p & 127;
            __nv_bfloat16 h, l;
            bf_split(sk[t][r], h, l); o[p] = h; o[GC * 128 + p] = l;
            bf_split(sq[t][r], h, l); o[2 * GC * 128 + p] = h; o[3 * GC * 128 + p] = l;
        }
    }
    if constexpr (TC)
    {   // Strata's gdn_tc_prep_kernel: the Gram products on the tensor cores — f16 hi / lo images x 2^8, three products
        // (lo.hi, hi.lo, hi.hi) per m16n8k16 step, f32 accumulators (within ~3 x 2^-22 of the FFMA form). Warp w: matrix
        // w >> 2 (0: k_t.k_i, 1: q_t.k_i), m-tile (w >> 1) & 1, n-tiles 2 (w & 1) and 2 (w & 1) + 1.
        const int gsel = warp >> 2, mt = (warp >> 1) & 1, nt0 = (warp & 1) * 2, gid = lane >> 2, t4 = lane & 3;
        float (*ar)[129] = gsel ? sq : sk;
        float acc[2][4] = {};
        const int r0 = mt * 16 + gid;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
        {
            const int k0 = ks * 16 + t4 * 2;
            uint32_t ah[4], al[4];
            f16_split2(ar[r0][k0], ar[r0][k0 + 1], ah[0], al[0]);
            f16_split2(ar[r0 + 8][k0], ar[r0 + 8][k0 + 1], ah[1], al[1]);
            f16_split2(ar[r0][k0 + 8], ar[r0][k0 + 9], ah[2], al[2]);
            f16_split2(ar[r0 + 8][k0 + 8], ar[r0 + 8][k0 + 9], ah[3], al[3]);
#pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                const int nn = (nt0 + j) * 8 + gid;
                uint32_t bh0, bl0, bh1, bl1;
                f16_split2(sk[nn][k0], sk[nn][k0 + 1], bh0, bl0);
                f16_split2(sk[nn][k0 + 8], sk[nn][k0 + 9], bh1, bl1);
                mma_f16(acc[j], al, bh0, bh1);
                mma_f16(acc[j], ah, bl0, bl1);
                mma_f16(acc[j], ah, bh0, bh1);
            }
        }
        float (*dst)[GC + 1] = gsel ? sqk : skk;
#pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int col = (nt0 + j) * 8 + t4 * 2;
            const float u = 1.f / 65536.f;
            dst[r0][col] = acc[j][0] * u; dst[r0][col + 1] = acc[j][1] * u;
            dst[r0 + 8][col] = acc[j][2] * u; dst[r0 + 8][col + 1] = acc[j][3] * u;
        }
    }
    else
    {   // lane i, rows warp + 8m: k_t.k_i and q_t.k_i
        float kk[4] = {}, qk[4] = {};
        for (int r = 0; r < 128; ++r)
        {
            float ki = sk[lane][r];
#pragma unroll
            for (int m = 0; m < 4; ++m) { kk[m] = fmaf(sk[warp + 8 * m][r], ki, kk[m]); qk[m] = fmaf(sq[warp + 8 * m][r], ki, qk[m]); }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) { skk[warp + 8 * m][lane] = kk[m]; sqk[warp + 8 * m][lane] = qk[m]; }
    }
    __syncthreads();
    const int g = nv / nk;
    if (warp >= g) return;
    const int vh = kh * g + warp, i = lane;
    float (*A)[GC + 1] = sa[warp];
    const float alog = expf(ldw(a_log, pwtype, vh)), dtb = ldw(dt_bias, pwtype, vh);
    float bt = 0.f, gam = 0.f;
    if (i < n)
    {
        bt = sigm(b[(size_t) (tb + i) * nv + vh]);
        gam = -alog * softplus_(a[(size_t) (tb + i) * nv + vh] + dtb);
    }
    for (int o = 1; o < 32; o <<= 1)
    {
        float u = __shfl_up_sync(0xffffffff, gam, o);
        if (lane >= o) gam += u;
    }
    const float gl = __shfl_sync(0xffffffff, gam, 31);
    for (int t = 0; t < GC; ++t)
    {
        float gt = __shfl_sync(0xffffffff, gam, t), btt = __shfl_sync(0xffffffff, bt, t);
        A[t][i] = i < t ? btt * expf(gt - gam) * skk[t][i] : (i == t ? 1.f : 0.f);
    }
    __syncwarp();
    // T = (I + A)^-1 by forward substitution, row by row in place (lane i: column i).
    for (int t = 1; t < GC; ++t)
    {
        float v = 0.f;
        for (int k = 0; k < t; ++k) v = fmaf(-A[t][k], A[k][i], v);
        __syncwarp();
        if (i < t) A[t][i] = v;
        __syncwarp();
    }
    __nv_bfloat16* o = tp + ((size_t) ch * nv + vh) * 4 * GC * GC;
    for (int t = 0; t < GC; ++t)
    {
        float gt = __shfl_sync(0xffffffff, gam, t);
        float pv = i <= t ? expf(gt - gam) * sqk[t][i] : 0.f;
        __nv_bfloat16 h, l;
        bf_split(A[t][i], h, l); o[t * GC + i] = h; o[GC * GC + t * GC + i] = l;
        bf_split(pv, h, l); o[2 * GC * GC + t * GC + i] = h; o[3 * GC * GC + t * GC + i] = l;
    }
    sc[((size_t) ch * nv + vh) * GC + i] = make_float4(bt, expf(gam), expf(gl - gam), expf(gl));
}
#define GDNC_PREP_K(NAME, TC) \
    extern "C" __global__ void __launch_bounds__(256) NAME(const float* __restrict__ conv, int conv_stride, const float* __restrict__ a, \
        const float* __restrict__ b, const void* __restrict__ a_log, const void* __restrict__ dt_bias, int pwtype, int nk, int nv, int t0, \
        int T, __nv_bfloat16* __restrict__ kq, __nv_bfloat16* __restrict__ tp, float4* __restrict__ sc) \
    { gdnc_prep_body<TC>(conv, conv_stride, a, b, a_log, dt_bias, pwtype, nk, nv, t0, T, kq, tp, sc); }
GDNC_PREP_K(gdnc_prep, false)
GDNC_PREP_K(gdnc_prep_tc, true)

__device__ __forceinline__ void gc_cp16(void* dst, const void* src)
{
    uint32_t d = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}

// grid nv, 256 threads (8 warps x 16 value columns), dynamic shared memory GDNC_SMEM. Walks the nch chunks prepared by
// gdnc_prep for tokens t0 + 32 ch (< T); the state S [nv][128][128] in and out (and to `snap` when not null);
// output oraw [T][nv * 128]. k / q images and token scalars double-buffered; v, T, P single (staged for the next
// chunk after this chunk's last read of them).
#define GDNC_KQ (4 * GC * GCK)          // bf16 per k / q buffer
#define GDNC_TP (4 * GC * GCT)          // bf16
#define GDNC_SMEM (2 * GDNC_KQ * 2 + 2 * GC * 16 + GC * GCV * 4 + GDNC_TP * 2 + 8 * GC * 4)   // + SD7's sums of squares
extern "C" __global__ void __launch_bounds__(256, 1) gdnc_scan(const float* __restrict__ conv, int conv_stride, int nk, int nv, int t0, int nch, int T,
                                                               const __nv_bfloat16* __restrict__ kq, const __nv_bfloat16* __restrict__ tp,
                                                               const float4* __restrict__ sc, float* __restrict__ S, float* __restrict__ snap,
                                                               float* __restrict__ oraw, const float* __restrict__ zg, const void* __restrict__ nw,
                                                               int pwtype, float eps, float* __restrict__ nout, half* __restrict__ nout_h,
                                                               const int* __restrict__ inv)
{
    // SD7 (nout != null; Strata's gdn_tc_scan NORM): gdn_norm_rows fused — each thread squares its own outputs, the
    // per-token sums meet across the 8 warps in shared memory (one barrier), and the thread writes its values normalized:
    // f16 into out_h (the out projection's permuted input) when given, else f32 into nout; oraw unused. The sum order
    // differs from gdn_norm_rows (KL-gated).
    extern __shared__ __align__(16) unsigned char gsm[];
    __nv_bfloat16* skq = (__nv_bfloat16*) gsm;                          // [2][4][GC][GCK]
    float4* ssc = (float4*) (gsm + 2 * GDNC_KQ * 2);                    // [2][GC]
    float* sv = (float*) (gsm + 2 * GDNC_KQ * 2 + 2 * GC * 16);         // [GC][GCV]
    __nv_bfloat16* stp = (__nv_bfloat16*) (sv + GC * GCV);              // [4][GC][GCT]
    const int vh = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int kh = vh / (nv / nk), kd = nk * 128, c0 = 16 * w;
    auto stage_kq = [&](int ch, int buf) {
        const uint4* src = (const uint4*) (kq + ((size_t) ch * nk + kh) * 4 * GC * 128);
        __nv_bfloat16* dst = skq + (size_t) buf * GDNC_KQ;
        for (int p = tid; p < 4 * GC * 16; p += 256)   // 16 B = 8 bf16; 16 a row
        {
            int row = p >> 4, cc = (p & 15) * 8;
            gc_cp16(dst + row * GCK + cc, src + p);
        }
        if (tid < GC * 16 / 16) gc_cp16(ssc + buf * GC + tid, sc + ((size_t) ch * nv + vh) * GC + tid);
    };
    auto stage_vtp = [&](int ch) {
        int tb = t0 + ch * GC, n = min(GC, T - tb);
        for (int p = tid; p < GC * 32; p += 256)        // v: 32 tokens x 128 f32 = 32 x 32 x 16 B
        {
            int t = p >> 5, cc = (p & 31) * 4;
            if (t < n) gc_cp16(sv + t * GCV + cc, conv + (size_t) (tb + t) * conv_stride + 2 * kd + vh * 128 + cc);
            else *(float4*) (sv + t * GCV + cc) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        const uint4* src = (const uint4*) (tp + ((size_t) ch * nv + vh) * 4 * GC * GC);
        for (int p = tid; p < 4 * GC * 4; p += 256)     // 4 x 32 rows x 4 x 16 B
        {
            int row = p >> 2, cc = (p & 3) * 8;
            gc_cp16(stp + row * GCT + cc, src + p);
        }
    };
    // State S^T (16 c x 128 r) as 16 accumulator tiles: s[j] = S^T[gid][8j + 2tig, +1], S^T[gid + 8][...].
    float s[16][4];
    float* Sh = S + (size_t) vh * 128 * 128;
#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        int r = 8 * j + 2 * tig;
        s[j][0] = Sh[r * 128 + c0 + gid]; s[j][1] = Sh[(r + 1) * 128 + c0 + gid];
        s[j][2] = Sh[r * 128 + c0 + gid + 8]; s[j][3] = Sh[(r + 1) * 128 + c0 + gid + 8];
    }
    stage_kq(0, 0);
    stage_vtp(0);
    asm volatile("cp.async.commit_group;\n");
    for (int ch = 0; ch < nch; ++ch)
    {
        const int buf = ch & 1, tb = t0 + ch * GC, n = min(GC, T - tb);
        if (ch + 1 < nch) stage_kq(ch + 1, buf ^ 1);
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();   // (A) this chunk's k / q / scalars / v / T / P landed
        const __nv_bfloat16* kh_ = skq + (size_t) buf * GDNC_KQ;
        const __nv_bfloat16 *kl_ = kh_ + GC * GCK, *qh_ = kl_ + GC * GCK, *ql_ = qh_ + GC * GCK;
        const float4* scb = ssc + buf * GC;
        // SD7: this chunk's gates z loaded now (consumed by the fused norm after the MMAs)
        float zr[4][4];
        if (nout)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    const int i = 8 * nt + 2 * tig + h;
                    const size_t base = ((size_t) (tb + min(i, n - 1)) * nv + vh) * 128 + c0 + gid;
                    zr[nt][h] = __ldg(zg + base); zr[nt][2 + h] = __ldg(zg + base + 8);
                }
        // X^T = S0^T K^T, QS^T = S0^T Q^T: k = state row (8 steps), n = token (4 tiles).
        float x[4][4], qs[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) x[nt][e] = qs[nt][e] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
        {
            uint32_t ah[4], al[4];
            acc_to_a(s[2 * kk], s[2 * kk + 1], ah, al);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                int o = (8 * nt + gid) * GCK + 16 * kk + 2 * tig;
                uint32_t kb0 = *(const uint32_t*) (kh_ + o), kb1 = *(const uint32_t*) (kh_ + o + 8);
                uint32_t kl0 = *(const uint32_t*) (kl_ + o), kl1 = *(const uint32_t*) (kl_ + o + 8);
                mma3(x[nt], ah, al, kb0, kb1, kl0, kl1);
                uint32_t qb0 = *(const uint32_t*) (qh_ + o), qb1 = *(const uint32_t*) (qh_ + o + 8);
                uint32_t ql0 = *(const uint32_t*) (ql_ + o), ql1 = *(const uint32_t*) (ql_ + o + 8);
                mma3(qs[nt], ah, al, qb0, qb1, ql0, ql1);
            }
        }
        // Y^T[c][i] = beta_i (v_i[c] - e_i X^T[c][i]) in place of x.
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            int i0 = 8 * nt + 2 * tig;
            float4 s0 = scb[i0], s1 = scb[i0 + 1];
            x[nt][0] = s0.x * (sv[i0 * GCV + c0 + gid] - s0.y * x[nt][0]);
            x[nt][1] = s1.x * (sv[(i0 + 1) * GCV + c0 + gid] - s1.y * x[nt][1]);
            x[nt][2] = s0.x * (sv[i0 * GCV + c0 + gid + 8] - s0.y * x[nt][2]);
            x[nt][3] = s1.x * (sv[(i0 + 1) * GCV + c0 + gid + 8] - s1.y * x[nt][3]);
        }
        // D^T = Y^T T^T (k = i', 2 steps; B[i'][i] = T[i][i']), then o^T = e_t QS^T + D^T P^T.
        const __nv_bfloat16 *th = stp, *tl = stp + GC * GCT, *ph = tl + GC * GCT, *pl = ph + GC * GCT;
        float d[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) d[nt][e] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
        {
            uint32_t ah[4], al[4];
            acc_to_a(x[2 * kk], x[2 * kk + 1], ah, al);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                int o = (8 * nt + gid) * GCT + 16 * kk + 2 * tig;
                mma3(d[nt], ah, al, *(const uint32_t*) (th + o), *(const uint32_t*) (th + o + 8), *(const uint32_t*) (tl + o),
                     *(const uint32_t*) (tl + o + 8));
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            int i0 = 8 * nt + 2 * tig;
            float e0 = scb[i0].y, e1 = scb[i0 + 1].y;
            qs[nt][0] *= e0; qs[nt][1] *= e1; qs[nt][2] *= e0; qs[nt][3] *= e1;
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
        {
            uint32_t ah[4], al[4];
            acc_to_a(d[2 * kk], d[2 * kk + 1], ah, al);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                int o = (8 * nt + gid) * GCT + 16 * kk + 2 * tig;
                mma3(qs[nt], ah, al, *(const uint32_t*) (ph + o), *(const uint32_t*) (ph + o + 8), *(const uint32_t*) (pl + o),
                     *(const uint32_t*) (pl + o + 8));
            }
        }
#pragma unroll
        if (nout)
        {
            float* sred = (float*) (stp + 4 * GC * GCT);   // [8 warps][GC tokens]
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                float s0 = qs[nt][0] * qs[nt][0] + qs[nt][2] * qs[nt][2], s1 = qs[nt][1] * qs[nt][1] + qs[nt][3] * qs[nt][3];
#pragma unroll
                for (int off = 4; off < 32; off <<= 1) { s0 += __shfl_xor_sync(0xffffffff, s0, off); s1 += __shfl_xor_sync(0xffffffff, s1, off); }
                if (gid == 0) { sred[w * GC + 8 * nt + 2 * tig] = s0; sred[w * GC + 8 * nt + 2 * tig + 1] = s1; }
            }
            __syncthreads();   // (C) the per-warp sums of squares
            const int ncol = nv * 128;
            const float w0 = ldw(nw, pwtype, c0 + gid), w1 = ldw(nw, pwtype, c0 + gid + 8);
            const int iv0 = nout_h ? inv[vh * 128 + c0 + gid] : 0, iv1 = nout_h ? inv[vh * 128 + c0 + gid + 8] : 0;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    const int i = 8 * nt + 2 * tig + h;
                    if (i >= n) continue;
                    float tot = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) tot += sred[k * GC + i];
                    const float r = rsqrtf(tot / 128 + eps);
                    const size_t row = tb + i, base = (row * nv + vh) * 128 + c0 + gid;
                    const float v0 = qs[nt][h] * r * w0 * sigm(zr[nt][h]), v1 = qs[nt][2 + h] * r * w1 * sigm(zr[nt][2 + h]);
                    if (nout_h) { nout_h[row * ncol + iv0] = __float2half_rn(v0); nout_h[row * ncol + iv1] = __float2half_rn(v1); }
                    else { nout[base] = v0; nout[base + 8] = v1; }
                }
        }
        else
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            int i0 = 8 * nt + 2 * tig;
            float* op = oraw + (size_t) (tb + i0) * nv * 128 + vh * 128 + c0 + gid;
            if (i0 < n) { op[0] = qs[nt][0]; op[8] = qs[nt][2]; }
            if (i0 + 1 < n) { op[nv * 128] = qs[nt][1]; op[nv * 128 + 8] = qs[nt][3]; }
        }
        // Dd^T = f_t D^T; S^T = e_L S^T + Dd^T K (k = token, 2 steps; n = state row, 16 tiles; B[t][r] = K[t][r]).
        const float eL = scb[0].w;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            int i0 = 8 * nt + 2 * tig;
            float f0 = scb[i0].z, f1 = scb[i0 + 1].z;
            d[nt][0] *= f0; d[nt][1] *= f1; d[nt][2] *= f0; d[nt][3] *= f1;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[j][e] *= eL;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
        {
            uint32_t ah[4], al[4];
            acc_to_a(d[2 * kk], d[2 * kk + 1], ah, al);
            const int t0r = 16 * kk + 2 * tig;
#pragma unroll
            for (int j = 0; j < 16; ++j)
            {
                int r = 8 * j + gid;
                auto ld2 = [&](const __nv_bfloat16* base, int t) {
                    return (uint32_t) __bfloat16_as_ushort(base[t * GCK + r]) | ((uint32_t) __bfloat16_as_ushort(base[(t + 1) * GCK + r]) << 16);
                };
                mma3(s[j], ah, al, ld2(kh_, t0r), ld2(kh_, t0r + 8), ld2(kl_, t0r), ld2(kl_, t0r + 8));
            }
        }
        __syncthreads();   // (B) every read of v / T / P / this k-q buffer done
        if (ch + 1 < nch) stage_vtp(ch + 1);
        asm volatile("cp.async.commit_group;\n");
    }
    asm volatile("cp.async.wait_group 0;\n");
#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        int r = 8 * j + 2 * tig;
        Sh[r * 128 + c0 + gid] = s[j][0]; Sh[(r + 1) * 128 + c0 + gid] = s[j][1];
        Sh[r * 128 + c0 + gid + 8] = s[j][2]; Sh[(r + 1) * 128 + c0 + gid + 8] = s[j][3];
        if (snap)
        {
            float* Sn = snap + (size_t) vh * 128 * 128;
            Sn[r * 128 + c0 + gid] = s[j][0]; Sn[(r + 1) * 128 + c0 + gid] = s[j][1];
            Sn[r * 128 + c0 + gid + 8] = s[j][2]; Sn[(r + 1) * 128 + c0 + gid + 8] = s[j][3];
        }
    }
}
