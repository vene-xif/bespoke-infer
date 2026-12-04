// Hy4-Flash kernels (sm_86). The Flash Next core's gguf.cu is included unchanged for the GGUF codebooks, the int8
// activation quantizer (gq_quant), the int8 GEMVs (gq_gemv_*) and the expert down kernels (gq_moe_dn_*); this file adds
// what Hy4 needs on top: identity hyper-connections, MLA attention over a q8 latent cache with sinks, the compressed
// indexer (pooling, scores, top-k selection), the sigmoid router, LatentMoE expert gate/up with the SwiGLU clamp, Engram
// and the per-head GEMVs. Math follows the GGUF's reference graph (hy_v4_flash) as Maya's maya-hy4 implements it
// (bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md §1.2); every activation is f32 [rows][width] unless noted.
#include "gguf.cu"

#define HY_INF __int_as_float(0x7f800000)

__device__ __forceinline__ float hy_warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float hy_warp_max(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block's sum (blockDim.x a multiple of 32, at most 1024); every thread gets it
__device__ float hy_block_sum(float v)
{
    __shared__ float sh[32];
    __syncthreads();
    v = hy_warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = l < nw ? sh[l] : 0.0f;
    return hy_warp_sum(r);
}
__device__ __forceinline__ float hy_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// ------------------------------------------------------------------------------------------------ embedding
// x[t][s][E] = dequant(table row ids[t]) for every stream s < hc (Q8_0 rows: 34 bytes per 32 values)
extern "C" __global__ void hy_embed_q8(const unsigned char* __restrict__ table, long row_bytes, const int* __restrict__ ids, int E,
                                       int hc, float* __restrict__ x)
{
    const int t = blockIdx.y;
    const unsigned char* row = table + (size_t) ids[t] * row_bytes;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < E; i += gridDim.x * blockDim.x)
    {
        const unsigned char* b = row + (size_t) (i / 32) * 34;
        const float v = gh(b) * (float) (signed char) b[2 + (i & 31)];
        for (int s = 0; s < hc; ++s) x[((size_t) t * hc + s) * E + i] = v;
    }
}

// ------------------------------------------------------------------------------------------------ norms
extern "C" __global__ void hy_rmsnorm(const float* __restrict__ x, long ldx, int n, const float* __restrict__ w, float eps,
                                      float* __restrict__ y, long ldy)
{
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = hy_block_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) n + eps);
    float* yr = y + (size_t) blockIdx.x * ldy;
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * (w ? w[i] : 1.0f);
}

// ------------------------------------------------------------------------------------------------ hyper-connections
// iHC (Hy4: no comb term). x [T][hc][E]. mixes = fn [nm][hc E] . rmsnorm(x flat, no weight); pre = sigmoid(mix[0:hc]
// scale[0] + base[0:hc]) + hc_eps; post = sigmoid(mix[hc:2hc] scale[1] + base[hc:]) mag + hc_eps; cur = sum_s pre[s]
// x[s] (then optionally rmsnorm with nw). The head variant: nm = hc, no post.
#define HY_HC_BLOCKS 24
#define HY_HC_M 16
extern "C" __global__ void __launch_bounds__(256) hy_hc_part(const float* __restrict__ x, int HE, int nm, const float* __restrict__ fn,
                                                             float* __restrict__ part)
{
    __shared__ float sh[8][HY_HC_M + 1];
    const int t = blockIdx.y, b = blockIdx.x;
    const int per = (HE + HY_HC_BLOCKS - 1) / HY_HC_BLOCKS, i0 = b * per, i1 = min(HE, i0 + per);
    const float* xt = x + (size_t) t * HE;
    float acc[HY_HC_M + 1];
#pragma unroll
    for (int j = 0; j <= HY_HC_M; ++j) acc[j] = 0.0f;
    for (int i = i0 + (int) threadIdx.x; i < i1; i += blockDim.x)
    {
        const float v = xt[i];
        acc[HY_HC_M] = fmaf(v, v, acc[HY_HC_M]);
#pragma unroll
        for (int j = 0; j < HY_HC_M; ++j)
            if (j < nm) acc[j] = fmaf(fn[(size_t) j * HE + i], v, acc[j]);
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int j = 0; j <= HY_HC_M; ++j)
    {
        const float v = hy_warp_sum(acc[j]);
        if (l == 0) sh[w][j] = v;
    }
    __syncthreads();
    if ((int) threadIdx.x <= HY_HC_M)
    {
        float v = 0.0f;
        for (int q = 0; q < (int) (blockDim.x >> 5); ++q) v += sh[q][threadIdx.x];
        part[((size_t) t * HY_HC_BLOCKS + b) * (HY_HC_M + 1) + threadIdx.x] = v;
    }
}
// a block (512 threads) a token; E <= 512 * 8
extern "C" __global__ void __launch_bounds__(512) hy_hc_fin(const float* __restrict__ x, int hc, int E, int head,
                                                            const float* __restrict__ part, const float* __restrict__ scale,
                                                            const float* __restrict__ base, float eps, float hc_eps, float mag,
                                                            float* __restrict__ cur, float* __restrict__ post,
                                                            const float* __restrict__ nw, float neps)
{
    __shared__ float s_mix[HY_HC_M + 1], s_pre[8];
    const int t = blockIdx.x, nm = head ? hc : 2 * hc, HE = hc * E;
    if ((int) threadIdx.x <= HY_HC_M)
    {
        float v = 0.0f;
        for (int b = 0; b < HY_HC_BLOCKS; ++b) v += part[((size_t) t * HY_HC_BLOCKS + b) * (HY_HC_M + 1) + threadIdx.x];
        s_mix[threadIdx.x] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        const float r = 1.0f / sqrtf(s_mix[HY_HC_M] / (float) HE + eps);
        for (int j = 0; j < nm; ++j) s_mix[j] *= r;
        for (int j = 0; j < hc; ++j) s_pre[j] = hy_sigmoid(s_mix[j] * scale[0] + base[j]) + hc_eps;
        if (!head)
            for (int j = 0; j < hc; ++j) post[(size_t) t * hc + j] = hy_sigmoid(s_mix[hc + j] * scale[1] + base[hc + j]) * mag + hc_eps;
    }
    __syncthreads();
    const float* xt = x + (size_t) t * HE;
    float vals[8], ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        const int d = threadIdx.x + q * blockDim.x;
        float v = 0.0f;
        if (d < E)
            for (int j = 0; j < 8; ++j)
                if (j < hc) v = fmaf(s_pre[j], xt[(size_t) j * E + d], v);
        vals[q] = v;
        ss += v * v;
    }
    float r = 1.0f;
    if (nw)
    {
        ss = hy_block_sum(ss);
        r = 1.0f / sqrtf(ss / (float) E + neps);
    }
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        const int d = threadIdx.x + q * blockDim.x;
        if (d < E) cur[(size_t) t * E + d] = nw ? vals[q] * r * nw[d] : vals[q];
    }
}
// grid (12, T): x[t][s] += rmsnorm(y[t]) w post[t][s]
#define HY_POST_BLOCKS 12
extern "C" __global__ void __launch_bounds__(256) hy_hc_post_norm(float* __restrict__ x, int hc, int E, const float* __restrict__ y,
                                                                  const float* __restrict__ post, const float* __restrict__ w, float eps)
{
    const int t = blockIdx.y, b = blockIdx.x;
    const float* yt = y + (size_t) t * E;
    float ss = 0.0f;
    for (int d = threadIdx.x * 4; d < E; d += blockDim.x * 4)
    {
        const float4 v = *(const float4*) (yt + d);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = hy_block_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) E + eps);
    const int per = (E + HY_POST_BLOCKS - 1) / HY_POST_BLOCKS, d0 = b * per, d1 = min(E, d0 + per);
    float* xt = x + (size_t) t * hc * E;
    float pw[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) pw[j] = j < hc ? post[(size_t) t * hc + j] : 0.0f;
    for (int d = d0 + (int) threadIdx.x; d < d1; d += blockDim.x)
    {
        const float v = yt[d] * r * w[d];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (j < hc) xt[(size_t) j * E + d] += v * pw[j];
    }
}

// ------------------------------------------------------------------------------------------------ RoPE (NORM)
__device__ __forceinline__ void hy_rope_pair(float& a, float& b, float pos, int i, int n_rot, float base)
{
    const float theta_scale = powf(base, -2.0f / (float) n_rot);
    const float theta = pos * powf(theta_scale, (float) i);
    float s, c;
    sincosf(theta, &s, &c);
    const float x0 = a, x1 = b;
    a = x0 * c - x1 * s;
    b = x0 * s + x1 * c;
}
// in place over dims [off, off + n_rot) of every head: x[t][h] at t ldt + h ld
extern "C" __global__ void hy_rope(float* __restrict__ x, int nh, long ld, long ldt, int off, int n_rot, const int* __restrict__ pos,
                                   float base)
{
    const int t = blockIdx.y, half = n_rot / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh * half) return;
    const int h = i / half, p = i % half;
    float* v = x + (size_t) t * ldt + (size_t) h * ld + off + 2 * p;
    hy_rope_pair(v[0], v[1], (float) pos[t], p, n_rot, base);
}

// ------------------------------------------------------------------------------------------------ latent cache (q8)
// Row layout (672 B for 512 + 64): int8 latent [kv_lora], F16 scales [kv_lora / 32], F16 rotated part [n_rot], pad.
// The latent is rmsnormed with w; the rotated part roped at the position. Row of position p: p % ring (ring 0: p).
extern "C" __global__ void hy_kv_store_q8(const float* __restrict__ kv, int kv_lora, int n_rot, const float* __restrict__ w, float eps,
                                          const int* __restrict__ pos, float base, unsigned char* __restrict__ cache, int ring, int rb)
{
    __shared__ float v[1024];
    const int t = blockIdx.x, row = kv_lora + n_rot;
    const float* x = kv + (size_t) t * row;
    const int p = pos[t];
    unsigned char* dst = cache + (size_t) (ring > 0 ? p % ring : p) * rb;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) ss += x[i] * x[i];
    ss = hy_block_sum(ss);
    const float r = 1.0f / sqrtf(ss / (float) kv_lora + eps);
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) v[i] = x[i] * r * w[i];
    for (int i = threadIdx.x; i < n_rot / 2; i += blockDim.x)
    {
        float a = x[kv_lora + 2 * i], b = x[kv_lora + 2 * i + 1];
        hy_rope_pair(a, b, (float) p, i, n_rot, base);
        v[kv_lora + 2 * i] = a;
        v[kv_lora + 2 * i + 1] = b;
    }
    __syncthreads();
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    __half* sc = (__half*) (dst + kv_lora);
    __half* rp = sc + kv_lora / 32;
    for (int i = threadIdx.x; i < n_rot; i += blockDim.x) rp[i] = __float2half_rn(v[kv_lora + i]);
    for (int b = wp; b < kv_lora / 32; b += nw)
    {
        const float x0 = v[32 * b + lane];
        const float am = hy_warp_max(fabsf(x0));
        const __half dh = __float2half_rn(am / 127.0f);
        const float d = __half2float(dh);
        const int q = d > 0.0f ? max(-127, min(127, __float2int_rn(x0 / d))) : 0;
        dst[32 * b + lane] = (unsigned char) (signed char) q;
        if (lane == 0) sc[b] = dh;
    }
    for (int i = kv_lora + kv_lora / 16 + 2 * n_rot + threadIdx.x; i < rb; i += blockDim.x) dst[i] = 0;
}

// ------------------------------------------------------------------------------------------------ MLA attention
// q [T][H][576] (absorbed q_nope 512, rotated q_pe 64), keys of token t: keys[t][0..nk[t]) (keys != 0, ldk apart) or the
// range [lo[t], lo[t] + nk[t]). Latent rows q8 (above). Partial (m, l, acc[512]) per (t, head, chunk) into ws; then
// hy_attn_combine merges the chunks with the head's sink. grid (chunks, ceil(H/8), T), 256 threads: a warp a head.
#define HY_TILE 32
#define HY_ROWW 288
extern "C" __global__ void __launch_bounds__(256) hy_attn(const float* __restrict__ q, int H, const unsigned char* __restrict__ cache, int ring,
                                                          const int* __restrict__ keys, int ldk, const int* __restrict__ lo,
                                                          const int* __restrict__ nk, float scale, int nchunk, int kc,
                                                          float* __restrict__ ws, int rb)
{
    __shared__ __half2 tile[HY_TILE][HY_ROWW];
    __shared__ int rows[HY_TILE];
    const int c = blockIdx.x, t = blockIdx.z, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + w;
    const int n = nk[t], k0 = c * kc, k1 = min(n, k0 + kc);
    float qr[18];
    if (h < H)
    {
        const float* qh = q + ((size_t) t * H + h) * (2 * HY_ROWW);
#pragma unroll
        for (int i = 0; i < 9; ++i)
        {
            qr[2 * i] = qh[2 * (lane + 32 * i)];
            qr[2 * i + 1] = qh[2 * (lane + 32 * i) + 1];
        }
    }
    float m = -HY_INF, l = 0.0f, acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    for (int kt = k0; kt < k1; kt += HY_TILE)
    {
        const int nt = min(HY_TILE, k1 - kt);
        __syncthreads();
        if ((int) threadIdx.x < nt)
        {
            const int p = keys ? keys[(size_t) t * ldk + kt + threadIdx.x] : lo[t] + kt + (int) threadIdx.x;
            rows[threadIdx.x] = ring > 0 ? p % ring : p;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nt * HY_ROWW; i += blockDim.x)
        {
            const int r = i / HY_ROWW, col = i % HY_ROWW;
            const unsigned char* rp = cache + (size_t) rows[r] * rb;
            if (col < 256)
            {
                const char2 qv = *(const char2*) (rp + 2 * col);
                const float d = __half2float(*(const __half*) (rp + 512 + 2 * (col >> 4)));
                tile[r][col] = __floats2half2_rn(d * (float) qv.x, d * (float) qv.y);
            }
            else
                tile[r][col] = *(const __half2*) (rp + 544 + 4 * (col - 256));
        }
        __syncthreads();
        if (h >= H) continue;
        for (int j = 0; j < nt; ++j)
        {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 9; ++i)
            {
                const float2 kv = __half22float2(tile[j][lane + 32 * i]);
                s = fmaf(qr[2 * i], kv.x, fmaf(qr[2 * i + 1], kv.y, s));
            }
            s = hy_warp_sum(s) * scale;
            const float mn = fmaxf(m, s);
            const float corr = expf(m - mn), pj = expf(s - mn);
            l = l * corr + pj;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const float2 v = __half22float2(tile[j][lane + 32 * i]);
                acc[2 * i] = fmaf(pj, v.x, acc[2 * i] * corr);
                acc[2 * i + 1] = fmaf(pj, v.y, acc[2 * i + 1] * corr);
            }
            m = mn;
        }
    }
    if (h >= H) return;
    float* o = ws + (((size_t) t * H + h) * nchunk + c) * (512 + 2);
    if (lane == 0)
    {
        o[0] = m;
        o[1] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        o[2 + 2 * (lane + 32 * i)] = acc[2 * i];
        o[2 + 2 * (lane + 32 * i) + 1] = acc[2 * i + 1];
    }
}
// a block (512 threads, a value dim each) a (head, t): the chunks merged with the sink
extern "C" __global__ void hy_attn_combine(int H, int nchunk, int kc, const int* __restrict__ nk, const float* __restrict__ sinks,
                                           const float* __restrict__ ws, float* __restrict__ out)
{
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int used = (nk[t] + kc - 1) / kc;
    const float* base = ws + ((size_t) t * H + h) * nchunk * (512 + 2);
    float M = sinks[h];
    for (int c = 0; c < used; ++c) M = fmaxf(M, base[(size_t) c * 514]);
    float den = expf(sinks[h] - M), num = 0.0f;
    for (int c = 0; c < used; ++c)
    {
        const float* o = base + (size_t) c * 514;
        if (o[0] == -HY_INF) continue;
        const float f = expf(o[0] - M);
        den += o[1] * f;
        num += o[2 + d] * f;
    }
    out[((size_t) t * H + h) * 512 + d] = den > 0.0f ? num / den : 0.0f;
}

// ------------------------------------------------------------------------------------------------ elementwise
extern "C" __global__ void hy_sigmoid_mul(float* __restrict__ x, const float* __restrict__ g, long n)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t) n) x[i] *= hy_sigmoid(g[i]);
}
// h[r][c] = silu(g[r][c]) u[r][c], g / u rows ldg apart, h rows ldh apart
extern "C" __global__ void hy_swiglu(const float* __restrict__ g, const float* __restrict__ u, long ldg, int n, float* __restrict__ h,
                                     long ldh, long total)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) total) return;
    const size_t r = i / n, c = i % n;
    const float gv = g[r * ldg + c];
    h[r * ldh + c] = gv / (1.0f + expf(-gv)) * u[r * ldg + c];
}
extern "C" __global__ void hy_add(float* __restrict__ y, const float* __restrict__ x, long n)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t) n) y[i] += x[i];
}
// dst[r * ldd + c] = src[r * lds + c], c < n
extern "C" __global__ void hy_copy_cols(const float* __restrict__ src, long lds, float* __restrict__ dst, long ldd, int n, long total)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) total) return;
    const size_t r = i / n, c = i % n;
    dst[r * ldd + c] = src[r * lds + c];
}
// ring[pos[t] % R] = src[t] as F16 (rows of n)
extern "C" __global__ void hy_store_rows_h(const float* __restrict__ src, int n, __half* __restrict__ ring, int R, const int* __restrict__ pos)
{
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        ring[(size_t) (pos[t] % R) * n + i] = __float2half_rn(src[(size_t) t * n + i]);
}

// ------------------------------------------------------------------------------------------------ F32 / BF16 GEMV
// y[c * ldy + r] = alpha sum_i W[r][i] x[c * ldx + i] for c < ncol, r < n. A warp a row, 16-byte loads, the same sum
// order for any column count (k % 128 == 0, aligned).
template <typename W> struct hy_is_half { static constexpr bool v = false; };
template <> struct hy_is_half<__half> { static constexpr bool v = true; };
template <typename W, int NC>
__device__ __forceinline__ void hy_gemv4_body(const W* __restrict__ w, long ld, int k, int n, const float* __restrict__ x, long ldx,
                                              int ncol, float* __restrict__ y, long ldy, float alpha)
{
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int c0 = blockIdx.y * NC;
    if (row >= n) return;
    const W* wr = w + (size_t) row * ld;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int i = lane * 4; i < k; i += 128)
    {
        float4 wv;
        if constexpr (hy_is_half<W>::v)
        {
            const uint2 p = *(const uint2*) (wr + i);
            const float2 a = __half22float2(*(const __half2*) &p.x), b = __half22float2(*(const __half2*) &p.y);
            wv = make_float4(a.x, a.y, b.x, b.y);
        }
        else if constexpr (sizeof(W) == 2)
        {
            const uint2 p = *(const uint2*) (wr + i);
            wv.x = __uint_as_float(p.x << 16);
            wv.y = __uint_as_float(p.x & 0xffff0000u);
            wv.z = __uint_as_float(p.y << 16);
            wv.w = __uint_as_float(p.y & 0xffff0000u);
        }
        else
            wv = *(const float4*) (wr + i);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c0 + c < ncol)
            {
                const float4 xv = *(const float4*) (x + (size_t) (c0 + c) * ldx + i);
                acc[c] = fmaf(wv.w, xv.w, fmaf(wv.z, xv.z, fmaf(wv.y, xv.y, fmaf(wv.x, xv.x, acc[c]))));
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
    {
        const float v = hy_warp_sum(acc[c]);
        if (lane == 0 && c0 + c < ncol) y[(size_t) (c0 + c) * ldy + row] = alpha * v;
    }
}
extern "C" __global__ void __launch_bounds__(256) hy_gemv_f32(const float* __restrict__ w, long ld, int k, int n, const float* __restrict__ x,
                                                              long ldx, int ncol, float* __restrict__ y, long ldy, float alpha)
{
    hy_gemv4_body<float, 8>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
}
extern "C" __global__ void __launch_bounds__(256) hy_gemv_f16(const __half* __restrict__ w, long ld, int k, int n,
                                                              const float* __restrict__ x, long ldx, int ncol, float* __restrict__ y,
                                                              long ldy, float alpha)
{
    hy_gemv4_body<__half, 8>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
}
extern "C" __global__ void __launch_bounds__(256) hy_gemv_bf16(const unsigned short* __restrict__ w, long ld, int k, int n,
                                                               const float* __restrict__ x, long ldx, int ncol, float* __restrict__ y,
                                                               long ldy, float alpha)
{
    hy_gemv4_body<unsigned short, 8>(w, ld, k, n, x, ldx, ncol, y, ldy, alpha);
}
// rows of few outputs (n < 128 or k not a multiple of 128): a block per (row, column)
extern "C" __global__ void __launch_bounds__(256) hy_gemv_rows_f32(const float* __restrict__ w, long ld, int k, const float* __restrict__ x,
                                                                   long ldx, float* __restrict__ y, long ldy, float alpha)
{
    const int row = blockIdx.x, c = blockIdx.y;
    const float* wr = w + (size_t) row * ld;
    const float* xc = x + (size_t) c * ldx;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) acc = fmaf(wr[i], xc[i], acc);
    acc = hy_block_sum(acc);
    if (threadIdx.x == 0) y[(size_t) c * ldy + row] = alpha * acc;
}

// ------------------------------------------------------------------------------------------------ int8 activations
// gq_quant's arithmetic for rows with a stride and per-head slices: x row r = (h, t) at t ldt + h ldh, k values ->
// xq [r][k / 4] (int8 x4), xd [r][k / 32]; r = h T + t. One warp per 32-value block.
extern "C" __global__ void hy_quant_heads(const float* __restrict__ x, long ldt, long ldh, int T, int H, int k, int* __restrict__ xq,
                                          float* __restrict__ xd)
{
    const int nb = k / 32;
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk >= nb * T * H) return;
    const int r = blk / nb, b = blk % nb, h = r / T, t = r % T;
    const float v = x[(size_t) t * ldt + (size_t) h * ldh + (size_t) b * 32 + lane];
    const float a = hy_warp_max(fabsf(v));
    const float d = a / 127.f;
    const int q = d > 0.f ? __float2int_rn(v / d) : 0;
    const unsigned bq = (unsigned) (q & 0xff);
    unsigned wv = bq << (8 * (lane & 3));
    wv |= __shfl_xor_sync(0xffffffff, wv, 1);
    wv |= __shfl_xor_sync(0xffffffff, wv, 2);
    if ((lane & 3) == 0) xq[(size_t) r * (k / 4) + b * 8 + lane / 4] = (int) wv;
    if (lane == 0) xd[(size_t) r * nb + b] = d;
}
// Per-head GEMV of a 3D Q8_0 weight [H][N rows][K]: y[t * ldyt + h * ldyh + n] = W[h][n] . x[h T + t] (int8 rows from
// hy_quant_heads). grid (ceil(N / 32), H), 256 threads: 8 lanes a row; T <= 8.
extern "C" __global__ void __launch_bounds__(256) hy_heads_q8(const unsigned char* __restrict__ W, long row_bytes, int K, int N,
                                                              const int* __restrict__ xq, const float* __restrict__ xd, int T,
                                                              float* __restrict__ y, long ldyt, long ldyh)
{
    const int h = blockIdx.y, n = blockIdx.x * 32 + threadIdx.x / 8, sl = threadIdx.x % 8;
    const bool live = n < N;
    const unsigned char* row = W + ((size_t) h * N + (live ? n : 0)) * row_bytes;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (live)
        for (int sb = sl; sb < K / 32; sb += 8)
        {
            int w[8];
            float s0, s1;
            wunit32<GT_Q8_0>(row, sb, w, s0, s1);
#pragma unroll
            for (int t = 0; t < 8; ++t)
            {
                if (t >= T) break;
                const size_t r = (size_t) h * T + t;
                dot32(w, xq + r * (K / 4) + 8 * sb, s0, s1, xd[r * (K / 32) + sb], acc[t]);
            }
        }
#pragma unroll
    for (int t = 0; t < 8; ++t)
    {
        if (t >= T) break;
        const float v = group_sum<8>(acc[t]);
        if (live && sl == 0) y[(size_t) t * ldyt + (size_t) h * ldyh + n] = v;
    }
}

// ------------------------------------------------------------------------------------------------ router
// a block (512 threads) a token: sigmoid scores, picks by sigmoid + bias (bitonic sort, larger first, ties: lower index),
// weights = the picks' sigmoids / their sum (norm) * scale
extern "C" __global__ void __launch_bounds__(512) hy_router(const float* __restrict__ logits, int n_exp, const float* __restrict__ bias,
                                                            int n_used, int norm, float scale, int* __restrict__ ids,
                                                            float* __restrict__ wout)
{
    __shared__ float sv[512], sp[512];
    __shared__ int si[512];
    const int t = blockIdx.x, i = threadIdx.x;
    const float* lr = logits + (size_t) t * n_exp;
    if (i < n_exp)
    {
        const float p = hy_sigmoid(lr[i]);
        sp[i] = p;
        sv[i] = p + (bias ? bias[i] : 0.0f);
        si[i] = i;
    }
    else
    {
        sv[i] = -HY_INF;
        si[i] = 0x7fffffff;
    }
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1)
        {
            const int ixj = i ^ j;
            if (ixj > i)
            {
                const float a = sv[i], b = sv[ixj];
                const int ia = si[i], ib = si[ixj];
                const bool b_first = b > a || (b == a && ib < ia);
                const bool desc = (i & k) == 0;
                if (desc ? b_first : !b_first)
                {
                    sv[i] = b;
                    sv[ixj] = a;
                    si[i] = ib;
                    si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    if (i < 32)
    {
        const float p = i < n_used ? sp[si[i]] : 0.0f;
        const float sum = hy_warp_sum(p);
        const float den = norm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
        if (i < n_used)
        {
            ids[(size_t) t * n_used + i] = si[i];
            wout[(size_t) t * n_used + i] = p / den * scale;
        }
    }
}

// ------------------------------------------------------------------------------------------------ experts
// H-019: `vram` is the layer's slot address table (u64 per slot: own slots, the prompt arena's, the KV tail's)
__device__ __forceinline__ unsigned long long hy_slot_addr(int s, int n_own, unsigned long long vram, unsigned long long lend, long blob)
{
    return ((const unsigned long long*) vram)[s];
}
// The window's (row, rank) picks deduplicated into unique experts: ue[u] the expert, uq[u * 8 + j] its picks q = t nr +
// k (a pick's x row is q / nr), un[u] how many, addr[u] its blob (VRAM slot when slot[e] >= 0, else the pinned host
// store: zero-copy). One block, thread 0 dedups in order (deterministic). n_unique into *nu. nq <= 128.
extern "C" __global__ void hy_plan(const int* __restrict__ ids, int nq, const int* __restrict__ slot, unsigned long long vram,
                                   unsigned long long host, long blob, int* __restrict__ ue, int* __restrict__ uq, int* __restrict__ un,
                                   unsigned long long* __restrict__ addr, int* __restrict__ nu, int n_own, unsigned long long lend)
{
    __shared__ int se[128], su[128], sn[128], sq[128 * 8];
    __shared__ int U;
    const int tid = threadIdx.x;
    if (tid < nq) se[tid] = ids[tid];
    __syncthreads();
    if (tid == 0)
    {
        int n = 0;
        for (int q = 0; q < nq; ++q)
        {
            const int e = se[q];
            int u = 0;
            while (u < n && su[u] != e) ++u;
            if (u == n)
            {
                su[n] = e;
                sn[n] = 0;
                ++n;
            }
            sq[u * 8 + sn[u]] = q;
            ++sn[u];
        }
        U = n;
    }
    __syncthreads();
    for (int u = tid; u < U; u += blockDim.x)
    {
        const int e = su[u], s = slot[e];
        ue[u] = e;
        un[u] = sn[u];
        for (int j = 0; j < 8; ++j) uq[u * 8 + j] = j < sn[u] ? sq[u * 8 + j] : 0;
        addr[u] = s >= 0 ? hy_slot_addr(s, n_own, vram, lend, blob) : host + (unsigned long long) e * blob;
    }
    if (tid == 0) *nu = U;
}
// hbuf[q][n] = silu(min(g, lim)) clamp(u, -lim, lim) with g = gate_n . x_r, u = up_n . x_r, for the picks q of unique
// expert u = blockIdx.y (x row q / nr). The expert blob: gate rows, then up rows (gate_bytes on), then down rows.
template <int T, int L, int MQ>
__device__ __forceinline__ void hy_moe_gu_body(const int* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ uq,
                                               const int* __restrict__ un, const unsigned long long* __restrict__ addr, int nr,
                                               long gate_bytes, long row_bytes, int K, int N, float lim, float* __restrict__ hbuf)
{
    __shared__ unsigned long long tab[GqTab<T>::words];
    if constexpr (GqTab<T>::words > 1)
    {
        gq_tab_load<T>(tab);
        __syncthreads();
    }
    const int u = blockIdx.y, cnt = un[u];
    if (cnt == 0) return;
    const int n = blockIdx.x * (256 / L) + threadIdx.x / L, sl = threadIdx.x % L;
    const bool live = n < N;
    const unsigned char* grow = (const unsigned char*) addr[u] + (size_t) (live ? n : 0) * row_bytes;
    const unsigned char* urow = grow + gate_bytes;
    int qs[MQ];
#pragma unroll
    for (int j = 0; j < MQ; ++j) qs[j] = j < cnt ? uq[u * 8 + j] / nr : 0;
    float g[MQ], up[MQ];
#pragma unroll
    for (int j = 0; j < MQ; ++j) g[j] = up[j] = 0.f;
    if (live)
        for (int sb = sl; sb < K / 32; sb += L)
        {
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
#pragma unroll
    for (int j = 0; j < MQ; ++j)
    {
        if (j >= cnt) break;
        float gs = group_sum<L>(g[j]), us = group_sum<L>(up[j]);
        if (lim > 0.f)
        {
            gs = fminf(gs, lim);
            us = fminf(fmaxf(us, -lim), lim);
        }
        if (live && sl == 0) hbuf[(size_t) uq[u * 8 + j] * N + n] = gs / (1.f + expf(-gs)) * us;
    }
}
#define HY_GU_KERNEL(NAME, T, MQ)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) hy_moe_gu_##NAME##_##MQ(const int* xq, const float* xd, const int* uq,       \
                                                                              const int* un, const unsigned long long* addr, int nr, \
                                                                              long gate_bytes, long row_bytes, int K, int N,        \
                                                                              float lim, float* hbuf)                               \
    { hy_moe_gu_body<T, 8, MQ>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, lim, hbuf); }
#define HY_GU_KERNELS(NAME, T) HY_GU_KERNEL(NAME, T, 1) HY_GU_KERNEL(NAME, T, 2) HY_GU_KERNEL(NAME, T, 4) HY_GU_KERNEL(NAME, T, 8)
HY_GU_KERNELS(iq3_xxs, GT_IQ3_XXS)
HY_GU_KERNELS(iq4_xs, GT_IQ4_XS)
HY_GU_KERNELS(q8_0, GT_Q8_0)

// Generic float expert GEMVs for weight types without an int8-dot unit (K-quants with mins / offsets: Q3_K, Q4_K):
// f32 activations, values from deq8<T>. Correctness path (KL tests of other quants), not tuned. A warp per output row n
// of unique expert u (grid (ceil(N / 8), n_unique), 256 threads); every pick of the expert in the window shares the
// decoded weights. Layouts as hy_moe_gu / gq_moe_dn: x [row][K] (row = pick / nr), h / y [pick][N].
template <int T> __device__ __forceinline__ void hy_moe_gu_f_body(const float* __restrict__ x, const int* __restrict__ uq,
                                                                 const int* __restrict__ un, const unsigned long long* __restrict__ addr,
                                                                 int nr, long gate_bytes, long row_bytes, int K, int N, float lim,
                                                                 float* __restrict__ hbuf)
{
    const int u = blockIdx.y, cnt = un[u];
    const int n = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (cnt == 0 || n >= N) return;
    const unsigned char* grow = (const unsigned char*) addr[u] + (size_t) n * row_bytes;
    const unsigned char* urow = grow + gate_bytes;
    float g[8], up[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) g[j] = up[j] = 0.f;
    for (int i = lane * 8; i < K; i += 256)
    {
        float wg[8], wu[8];
        deq8<T>(grow, i, wg);
        deq8<T>(urow, i, wu);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            if (j >= cnt) break;
            const float* xr = x + (size_t) (uq[u * 8 + j] / nr) * K + i;
#pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                g[j] = fmaf(wg[k], xr[k], g[j]);
                up[j] = fmaf(wu[k], xr[k], up[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        if (j >= cnt) break;
        float gs = hy_warp_sum(g[j]), us = hy_warp_sum(up[j]);
        if (lim > 0.f)
        {
            gs = fminf(gs, lim);
            us = fminf(fmaxf(us, -lim), lim);
        }
        if (lane == 0) hbuf[(size_t) uq[u * 8 + j] * N + n] = gs / (1.f + expf(-gs)) * us;
    }
}
template <int T> __device__ __forceinline__ void hy_moe_dn_f_body(const float* __restrict__ h, const int* __restrict__ uq,
                                                                 const int* __restrict__ un, const unsigned long long* __restrict__ addr,
                                                                 long down_off, long row_bytes, int K, int N, float* __restrict__ yd)
{
    const int u = blockIdx.y, cnt = un[u];
    const int n = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (cnt == 0 || n >= N) return;
    const unsigned char* row = (const unsigned char*) addr[u] + down_off + (size_t) n * row_bytes;
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    for (int i = lane * 8; i < K; i += 256)
    {
        float w[8];
        deq8<T>(row, i, w);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            if (j >= cnt) break;
            const float* hr = h + (size_t) uq[u * 8 + j] * K + i;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[j] = fmaf(w[k], hr[k], acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        if (j >= cnt) break;
        const float v = hy_warp_sum(acc[j]);
        if (lane == 0) yd[(size_t) uq[u * 8 + j] * N + n] = v;
    }
}
#define HY_F_KERNELS(NAME, T)                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) hy_moe_gu_f_##NAME(const float* x, const int* uq, const int* un,           \
                                                                         const unsigned long long* addr, int nr, long gate_bytes, \
                                                                         long row_bytes, int K, int N, float lim, float* hbuf)    \
    { hy_moe_gu_f_body<T>(x, uq, un, addr, nr, gate_bytes, row_bytes, K, N, lim, hbuf); }                                        \
    extern "C" __global__ void __launch_bounds__(256) hy_moe_dn_f_##NAME(const float* h, const int* uq, const int* un,           \
                                                                         const unsigned long long* addr, long down_off,           \
                                                                         long row_bytes, int K, int N, float* yd)                 \
    { hy_moe_dn_f_body<T>(h, uq, un, addr, down_off, row_bytes, K, N, yd); }
HY_F_KERNELS(q3_k, GT_Q3_K)
HY_F_KERNELS(q4_k, GT_Q4_K)
HY_F_KERNELS(q5_k, GT_Q5_K)
HY_F_KERNELS(q6_k, GT_Q6_K)

// out[t][n] = sum_k w[t][k] part[t nr + k][n] (rows of n)
extern "C" __global__ void hy_moe_sum(const float* __restrict__ part, int nr, int n, const float* __restrict__ w, float* __restrict__ out)
{
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int k = 0; k < nr; ++k)
    {
        const float wk = w[t * nr + k];
        if (wk != 0.0f) s = fmaf(wk, part[((size_t) t * nr + k) * n + i], s);
    }
    out[(size_t) t * n + i] = s;
}

// ------------------------------------------------------------------------------------------------ Engram
__device__ __forceinline__ float hy_f8e4m3(unsigned char x)
{
    const int ax = x & 0x7f;
    if (ax == 0x7f) return __int_as_float(0x7fc00000);
    const int e = (ax >> 3) & 0xf, m = ax & 7;
    const float v = e == 0 ? ldexpf((float) m, -9) : ldexpf(1.0f + (float) m / 8.0f, e - 7);
    return (x & 0x80) ? -v : v;
}
// a block (dim threads, padded to 32) a (column, token): r = rmsnorm(row) * lookup_norm[col] * valid[t]
// fmt 0: FP8 E4M3 rows of dim bytes; 1: IQ4_NL rows (dim / 32 blocks of 18 bytes) at the start of each dim-byte slot.
__device__ __forceinline__ float hy_eg_val(const unsigned char* __restrict__ slot, int i, int fmt)
{
    if (fmt == 0) return hy_f8e4m3(slot[i]);
    const signed char kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const unsigned char* b = slot + (i / 32) * 18;
    const int j = i % 32;
    const int q = j < 16 ? (b[2 + j] & 15) : (b[2 + j - 16] >> 4);
    return gh(b) * (float) kv[q];
}
extern "C" __global__ void hy_engram_rows(const unsigned char* __restrict__ rows, const float* __restrict__ valid, int cols, int dim,
                                          const float* __restrict__ ln, float eps, float* __restrict__ r, int fmt)
{
    const int col = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const float v = i < dim ? hy_eg_val(rows + ((size_t) t * cols + col) * dim, i, fmt) : 0.0f;
    const float ss = hy_block_sum(v * v);
    const float rr = 1.0f / sqrtf(ss / (float) dim + eps);
    if (i < dim) r[((size_t) t * cols + col) * dim + i] = v * rr * ln[(size_t) col * dim + i] * valid[t];
}
// kv [T][(hc + 1) E] (engram_kv without its bias kv_b) -> x[t][s] += rms(value + b) gamma (gate[s] + hc_scale[s]) for the
// tokens with valid[t]; gate[s] = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))), dot = sum rms(x[s]) rms(key[s]) egate[s]
// / sqrt(E). A block (512 threads) a token.
extern "C" __global__ void hy_engram_mix(float* __restrict__ x, const float* __restrict__ kv, const float* __restrict__ kv_b, int hc,
                                         int E, const float* __restrict__ egate, const float* __restrict__ gamma,
                                         const float* __restrict__ hcs, const float* __restrict__ valid, float eps, float eps_qk)
{
    __shared__ float s_gate[8];
    __shared__ float s_rv;
    const int t = blockIdx.x;
    if (valid[t] == 0.0f) return;
    const float* kt = kv + (size_t) t * (hc + 1) * E;
    float* xt = x + (size_t) t * hc * E;
    for (int s = 0; s < hc; ++s)
    {
        float sx = 0.0f, sk = 0.0f, sd = 0.0f;
        for (int d = threadIdx.x; d < E; d += blockDim.x)
        {
            const float xv = xt[(size_t) s * E + d], kvv = kt[(size_t) s * E + d] + kv_b[(size_t) s * E + d];
            sx += xv * xv;
            sk += kvv * kvv;
            sd += xv * kvv * egate[(size_t) s * E + d];
        }
        sx = hy_block_sum(sx);
        sk = hy_block_sum(sk);
        sd = hy_block_sum(sd);
        if (threadIdx.x == 0)
        {
            // the gate's key / query norms: eps_qk (vLLM's nn.RMSNorm without eps: the activation dtype's machine eps)
            const float rx = 1.0f / sqrtf(sx / (float) E + eps_qk), rk = 1.0f / sqrtf(sk / (float) E + eps_qk);
            const float dot = sd * rx * rk / sqrtf((float) E);
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            s_gate[s] = hy_sigmoid(dot < 0.0f ? -mag : mag);
        }
    }
    float sv = 0.0f;
    for (int d = threadIdx.x; d < E; d += blockDim.x)
    {
        const float v = kt[(size_t) hc * E + d] + kv_b[(size_t) hc * E + d];
        sv += v * v;
    }
    sv = hy_block_sum(sv);
    if (threadIdx.x == 0) s_rv = 1.0f / sqrtf(sv / (float) E + eps);
    __syncthreads();
    for (int d = threadIdx.x; d < E; d += blockDim.x)
    {
        const float sig = (kt[(size_t) hc * E + d] + kv_b[(size_t) hc * E + d]) * s_rv * gamma[d];
        for (int s = 0; s < hc; ++s) xt[(size_t) s * E + d] += sig * (s_gate[s] + hcs[(size_t) s * E + d]);
    }
}

// ------------------------------------------------------------------------------------------------ the indexer
// a block (dim threads) a new group g = g0 + blockIdx.x: pooled[g] = rope(rmsnorm(sum_k softmax_k(gate_k + ape[k])
// value_k) w) at position kpool g. ivg ring [R][2 dim] F16 (value | gate a position), pooled F16.
extern "C" __global__ void hy_ix_pool(const __half* __restrict__ ivg, int ring, const int* __restrict__ pos, int kpool, int dim,
                                      const float* __restrict__ ape, const float* __restrict__ w, float eps, int n_rot, float base,
                                      __half* __restrict__ pooled)
{
    // block t pools the group whose last member is window token t (none if pos[t] % kpool != kpool - 1)
    __shared__ float sv[1024];
    const int pt = pos[blockIdx.x];
    if (pt % kpool != kpool - 1) return;
    const int g = pt / kpool, c = threadIdx.x;
    float lg[8], mx = -HY_INF;
    for (int k = 0; k < kpool; ++k)
    {
        const int p = g * kpool + k;
        lg[k] = __half2float(ivg[(size_t) (p % ring) * 2 * dim + dim + c]) + ape[(size_t) k * dim + c];
        mx = fmaxf(mx, lg[k]);
    }
    float den = 0.0f, num = 0.0f;
    for (int k = 0; k < kpool; ++k)
    {
        const int p = g * kpool + k;
        const float e = expf(lg[k] - mx);
        den += e;
        num += e * __half2float(ivg[(size_t) (p % ring) * 2 * dim + c]);
    }
    const float v = num / den;
    const float ss = hy_block_sum(v * v);
    sv[c] = v / sqrtf(ss / (float) dim + eps) * w[c];
    __syncthreads();
    const int nope = dim - n_rot;
    if (c >= nope && ((c - nope) & 1) == 0)
    {
        float a = sv[c], b = sv[c + 1];
        hy_rope_pair(a, b, (float) (g * kpool), (c - nope) / 2, n_rot, base);
        sv[c] = a;
        sv[c + 1] = b;
    }
    __syncthreads();
    pooled[(size_t) g * dim + c] = __float2half_rn(sv[c]);
}
// score[t][g] = sum_h relu(q[t][h] . pk[g]) wt[t][h] for the pools the token sees (g < pos[t] / kpool), -inf beyond.
// grid (ceil(n_pool / 256), T): a thread a pool; heads <= 16.
extern "C" __global__ void __launch_bounds__(256) hy_ix_score(const float* __restrict__ q, const float* __restrict__ wt, int heads, int dim,
                                                              const __half* __restrict__ pooled, const int* __restrict__ pos, int kpool,
                                                              float* __restrict__ score, long ld)
{
    extern __shared__ float sq[];
    const int t = blockIdx.y, g = blockIdx.x * blockDim.x + threadIdx.x;
    if ((int) (blockIdx.x * blockDim.x) >= pos[t] / kpool) return;   // (the grid covers the longest context)
    for (int i = threadIdx.x; i < heads * dim; i += blockDim.x) sq[i] = q[(size_t) t * heads * dim + i];
    for (int i = threadIdx.x; i < heads; i += blockDim.x) sq[heads * dim + i] = wt[(size_t) t * heads + i];
    __syncthreads();
    const int nv = pos[t] / kpool;
    if (g >= nv) return;
    float out;
    {
        float acc[16];
#pragma unroll
        for (int h = 0; h < 16; ++h) acc[h] = 0.0f;
        const __half* pk = pooled + (size_t) g * dim;
        for (int i = 0; i < dim / 4; ++i)
        {
            const uint2 u = ((const uint2*) pk)[i];
            const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y);
#pragma unroll
            for (int h = 0; h < 16; ++h)
                if (h < heads)
                {
                    const float* qh = sq + h * dim + 4 * i;
                    acc[h] = fmaf(qh[0], a.x, fmaf(qh[1], a.y, fmaf(qh[2], b.x, fmaf(qh[3], b.y, acc[h]))));
                }
        }
        out = 0.0f;
#pragma unroll
        for (int h = 0; h < 16; ++h)
            if (h < heads) out = fmaf(fmaxf(acc[h], 0.0f), sq[heads * dim + h], out);
    }
    score[(size_t) t * ld + g] = out;
}
__device__ __forceinline__ unsigned hy_ord_key(float f)
{
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// a block (1024 threads) a token: the top `top` of its nv = pos / kpool pool scores (radix select, then the picks in
// index order with the ties at the threshold the lowest indices), kpool positions each, then its own group's positions
// up to itself -> keys[t][0 .. nk[t])
extern "C" __global__ void __launch_bounds__(1024) hy_ix_select(const float* __restrict__ score, long ld, const int* __restrict__ pos,
                                                                int kpool, int top, int* __restrict__ keys, int ldk, int* __restrict__ nk)
{
    __shared__ int hist[256];
    __shared__ unsigned s_prefix, s_mask;
    __shared__ int s_need;
    __shared__ int s_gt[1024], s_eq[1024];
    const int t = blockIdx.x, nth = blockDim.x, tid = threadIdx.x;
    const int p = pos[t], nv = p / kpool;
    const float* sc = score + (size_t) t * ld;
    int* kt = keys + (size_t) t * ldk;
    const int nsel = min(nv, top);
    unsigned thr = 0;
    int take_eq = 0;
    if (nv > top)
    {
        if (tid == 0)
        {
            s_prefix = 0;
            s_mask = 0;
            s_need = top;
        }
        for (int shift = 24; shift >= 0; shift -= 8)
        {
            for (int i = tid; i < 256; i += nth) hist[i] = 0;
            __syncthreads();
            const unsigned pre = s_prefix, msk = s_mask;
            for (int g = tid; g < nv; g += nth)
            {
                const unsigned kk = hy_ord_key(sc[g]);
                if ((kk & msk) == pre) atomicAdd(&hist[(kk >> shift) & 255], 1);
            }
            __syncthreads();
            if (tid == 0)
            {
                int need = s_need, b = 255;
                for (; b > 0; --b)
                {
                    if (hist[b] >= need) break;
                    need -= hist[b];
                }
                s_need = need;
                s_prefix = pre | ((unsigned) b << shift);
                s_mask = msk | (255u << shift);
            }
            __syncthreads();
        }
        thr = s_prefix;
        take_eq = s_need;
    }
    const int per = (nv + nth - 1) / nth, b0 = min(nv, tid * per), b1 = min(nv, b0 + per);
    int cg = 0, ce = 0;
    if (nv > top)
        for (int g = b0; g < b1; ++g)
        {
            const unsigned kk = hy_ord_key(sc[g]);
            cg += kk > thr;
            ce += kk == thr;
        }
    else
        cg = b1 - b0;
    s_gt[tid] = cg;
    s_eq[tid] = ce;
    __syncthreads();
    if (tid == 0)
    {
        int a = 0, e = 0;
        for (int i = 0; i < nth; ++i)
        {
            const int x = s_gt[i], y = s_eq[i];
            s_gt[i] = a;
            s_eq[i] = e;
            a += x;
            e += y;
        }
    }
    __syncthreads();
    int ng = s_gt[tid], ne = s_eq[tid];
    for (int g = b0; g < b1; ++g)
    {
        int slot = -1;
        if (nv <= top)
            slot = ng++;
        else
        {
            const unsigned kk = hy_ord_key(sc[g]);
            if (kk > thr)
            {
                slot = ng + min(ne, take_eq);
                ++ng;
            }
            else if (kk == thr)
            {
                if (ne < take_eq) slot = ng + ne;
                ++ne;
            }
        }
        if (slot < 0) continue;
        for (int k = 0; k < kpool; ++k) kt[slot * kpool + k] = g * kpool + k;
    }
    __syncthreads();
    const int ntail = p % kpool + 1;
    for (int k = tid; k < ntail; k += nth) kt[nsel * kpool + k] = nv * kpool + k;
    if (tid == 0) nk[t] = nsel * kpool + ntail;
}

// ------------------------------------------------------------------------------------------------ head helpers
// out[t] = argmax of row t (ties: lower id) and its softmax probability
extern "C" __global__ void __launch_bounds__(1024) hy_top1(const float* __restrict__ logits, int n, float* __restrict__ out)
{
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float s_den;
    const float* r = logits + (size_t) blockIdx.x * n;
    float bv = -HY_INF;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (r[i] > bv || (r[i] == bv && i < bi))
        {
            bv = r[i];
            bi = i;
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi))
        {
            bv = ov;
            bi = oi;
        }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0)
    {
        sv[w] = bv;
        si[w] = bi;
    }
    __syncthreads();
    if (w == 0)
    {
        bv = l < (int) (blockDim.x >> 5) ? sv[l] : -HY_INF;
        bi = l < (int) (blockDim.x >> 5) ? si[l] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi))
            {
                bv = ov;
                bi = oi;
            }
        }
        if (l == 0)
        {
            sv[0] = bv;
            si[0] = bi;
        }
    }
    __syncthreads();
    const float mx = sv[0];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += expf(r[i] - mx);
    s = hy_block_sum(s);
    if (threadIdx.x == 0)
    {
        out[2 * blockIdx.x] = __int_as_float(si[0]);
        out[2 * blockIdx.x + 1] = 1.0f / s;
        s_den = s;
    }
}

// routing counts (the residency profile): counts[ids[i]] += 1, i < nq
extern "C" __global__ void hy_count(const int* __restrict__ ids, int nq, unsigned* __restrict__ counts)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nq) atomicAdd(&counts[ids[i]], 1u);
}

// ------------------------------------------------------------------------------------------------ adaptive expert cache
// Per MoE layer: slot_of[e] (the VRAM slot holding expert e, -1 none), owner[s] (the expert in slot s, -1 none), score[e]
// (decayed routing frequency), stamp[s] (the window that last used slot s). hy_plan2 dedups the window's picks into
// unique experts, decays and bumps the scores, and gives every unique expert a VRAM address: its slot when resident;
// else (a miss) the resident slot of the lowest score not used by this window, when the miss scores higher (admission:
// the slot changes owner), else a staging slot. Each miss becomes a fetch job (host blob -> VRAM). One block of 512
// threads; thread 0 decides in pick order (deterministic). nq <= 128.
extern "C" __global__ void __launch_bounds__(512) hy_plan2(const int* __restrict__ ids, int nq, int nrows, int* __restrict__ slot_of,
                                                           int* __restrict__ owner, float* __restrict__ score, unsigned* __restrict__ stamp,
                                                           const unsigned* __restrict__ winp, int n_res, float decay, unsigned long long vram,
                                                           unsigned long long stage, unsigned long long host, long blob, int* __restrict__ ue,
                                                           int* __restrict__ uq, int* __restrict__ un, unsigned long long* __restrict__ addr,
                                                           unsigned long long* __restrict__ jobs, int* __restrict__ njobs, int n_exp,
                                                           int n_stage, int pcie_milli, int cpu_cap, volatile unsigned* post,
                                                           float* __restrict__ rw, const float* __restrict__ lat, int n_lat,
                                                           int* __restrict__ cpu_n, int il, unsigned* __restrict__ pst,
                                                           int n_own, unsigned long long lend, float skip_w)
{
    __shared__ int se[128], su[128], sn[128], sq[128 * 8], smiss[128];
    __shared__ int U, M, NJ, NS;
    __shared__ float rv[512];
    __shared__ int ri[512];
    const int tid = threadIdx.x;
    const unsigned window = *winp;
    if (tid < nq) se[tid] = ids[tid];
    // decay every score once per row of the window, then count this window's picks
    const float dk = powf(decay, (float) nrows);
    for (int e = tid; e < n_exp; e += blockDim.x) score[e] *= dk;
    __syncthreads();
    if (tid == 0)
    {
        int n = 0;
        for (int q = 0; q < nq; ++q)
        {
            const int e = se[q];
            int u = 0;
            while (u < n && su[u] != e) ++u;
            if (u == n)
            {
                su[n] = e;
                sn[n] = 0;
                ++n;
            }
            sq[u * 8 + sn[u]] = q;
            ++sn[u];
            score[e] += 1.0f;
        }
        U = n;
        // stamp the resident uniques (they may not be evicted by this window's misses)
        int m = 0, sk = 0;
        for (int u = 0; u < n; ++u)
        {
            const int s = slot_of[su[u]];
            if (s >= 0) { stamp[s] = window; continue; }
            if (skip_w > 0.0f)
            {
                // (lossy, HY4_SKIP_W) a miss whose weight in every pick is small is dropped
                float wmax = 0.0f;
                for (int j = 0; j < sn[u]; ++j) wmax = fmaxf(wmax, rw[sq[u * 8 + j]]);
                if (wmax < skip_w)
                {
                    for (int j = 0; j < sn[u]; ++j) rw[sq[u * 8 + j]] = 0.0f;
                    sk += sn[u];
                    sn[u] = 0;
                    continue;
                }
            }
            smiss[m++] = u;
        }
        pst[5] += sk;
        // stats: picks, uniques, missed uniques, missed picks, CPU uniques
        int mp = 0;
        for (int k = 0; k < m; ++k) mp += sn[smiss[k]];
        pst[0] += nq;
        pst[1] += n;
        pst[2] += m;
        pst[3] += mp;
        // the CPU tier takes the last M - floor(M pcie) misses (at most cpu_cap): computed there from the host store,
        // never fetched (the weights of their picks zeroed here; the host applies them)
        int nc = post ? m - (m * pcie_milli) / 1000 : 0;
        nc = min(nc, cpu_cap);
        unsigned* pw = (unsigned*) post;
        if (nc > 0)
        {
            pw[1] = (unsigned) nc;
            pw[2] = (unsigned) nrows;
            for (int c = 0; c < nc; ++c)
            {
                const int u = smiss[m - nc + c];
                volatile unsigned* jw = post + 16 + c * 20;
                jw[0] = (unsigned) su[u];
                jw[1] = (unsigned) sn[u];
                for (int j = 0; j < sn[u]; ++j)
                {
                    const int q = sq[u * 8 + j];
                    jw[2 + 2 * j] = (unsigned) q;
                    jw[3 + 2 * j] = __float_as_uint(rw[q]);
                    rw[q] = 0.0f;
                }
                sn[u] = 0;   // (no GPU work for it)
            }
        }
        *cpu_n = nc;
        pst[4] += nc;
        M = m - nc;
        NJ = 0;
        NS = 0;
    }
    __syncthreads();
    if (post && *cpu_n > 0)
    {
        // the latent rows for the CPU, then the post's sequence number (window * 64 + layer) after a system fence
        volatile float* px = (volatile float*) (post + 4096);
        for (int i = tid; i < nrows * n_lat; i += blockDim.x) px[i] = lat[i];
        __threadfence_system();
        __syncthreads();
        if (tid == 0) post[0] = window * 64u + (unsigned) il;
    }
    for (int k = 0; k < M; ++k)
    {
        const int u = smiss[k], e = su[u];
        // the lowest-score slot not used by this window (parallel argmin; ties: lower slot)
        float bv = HY_INF;
        int bi = 0x7fffffff;
        for (int s = tid; s < n_res; s += blockDim.x)
        {
            const int o = owner[s];
            const float v = stamp[s] == window ? HY_INF : (o < 0 ? -1.0f : score[o]);
            if (v < bv || (v == bv && s < bi))
            {
                bv = v;
                bi = s;
            }
        }
        rv[tid] = bv;
        ri[tid] = bi;
        __syncthreads();
        for (int w = blockDim.x / 2; w > 0; w >>= 1)
        {
            if (tid < w && (rv[tid + w] < rv[tid] || (rv[tid + w] == rv[tid] && ri[tid + w] < ri[tid])))
            {
                rv[tid] = rv[tid + w];
                ri[tid] = ri[tid + w];
            }
            __syncthreads();
        }
        if (tid == 0)
        {
            const int s = ri[0];
            const unsigned long long src = host + (unsigned long long) e * blob;
            unsigned long long dst = 0;
            if (s < n_res && rv[0] < score[e])
            {
                const int o = owner[s];
                if (o >= 0) slot_of[o] = -1;
                owner[s] = e;
                slot_of[e] = s;
                stamp[s] = window;
                dst = hy_slot_addr(s, n_own, vram, lend, blob);
            }
            else if (NS < n_stage)
                dst = stage + (unsigned long long) (NS++) * blob;
            if (dst)
            {
                jobs[2 * NJ] = src;
                jobs[2 * NJ + 1] = dst;
                ++NJ;
                addr[u] = dst;
            }
            else
                addr[u] = src;   // (past the staging slots: read in place, zero-copy)
        }
        __syncthreads();
    }
    for (int u = tid; u < U; u += blockDim.x)
    {
        ue[u] = su[u];
        un[u] = sn[u];
        for (int j = 0; j < 8; ++j) uq[u * 8 + j] = j < sn[u] ? sq[u * 8 + j] : 0;
        const int s = slot_of[su[u]];
        if (s >= 0) addr[u] = hy_slot_addr(s, n_own, vram, lend, blob);
    }
    if (tid == 0) *njobs = NJ;
}
// copy the fetch jobs' blobs (host-mapped -> VRAM): grid (blocks per job, max jobs), 16-byte loads; blob % 16 == 0
extern "C" __global__ void __launch_bounds__(256) hy_fetch(const unsigned long long* __restrict__ jobs, const int* __restrict__ njobs, long blob)
{
    const int j = blockIdx.y;
    if (j >= *njobs) return;
    const uint4* src = (const uint4*) jobs[2 * j];
    uint4* dst = (uint4*) jobs[2 * j + 1];
    const long n = blob / 16;
    // four independent loads in flight per thread before their stores (zero-copy reads over PCIe need many
    // outstanding requests; one load per thread at a time left the link at ~60 %)
    const long stride = (long) gridDim.x * blockDim.x;
    long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride)
    {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
            asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(src + i + u * stride));
#pragma unroll
        for (int u = 0; u < 4; ++u) dst[i + u * stride] = v[u];
    }
    for (; i < n; i += stride)
    {
        uint4 v;
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + i));
        dst[i] = v;
    }
}

// the window counter the adaptive cache stamps slots with (one increment per window, inside the graph)
extern "C" __global__ void hy_tick(unsigned* w) { *w += 1u; }

// wait for the CPU tier's sum of this layer (when it took any picks) and add it: latout[t][i] += y[t][i]
extern "C" __global__ void __launch_bounds__(256) hy_cpu_wait(const int* __restrict__ cpu_n, volatile const unsigned* done,
                                                              const unsigned* __restrict__ winp, int il, volatile const float* y,
                                                              float* __restrict__ latout, int n, int sleep_ns)
{
    if (*cpu_n == 0) return;
    const unsigned want = *winp * 64u + (unsigned) il;
    // every block's thread 0 polls the done word in mapped host memory over PCIe (HY4_WAIT_NS between polls, H-024)
    if (threadIdx.x == 0)
        while (*done != want) __nanosleep(sleep_ns);
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) latout[i] += y[i];
}

// ------------------------------------------------------------------------------------------------ the prompt path
// f32 rows (ld apart) -> f16 rows (k values each, contiguous)
extern "C" __global__ void hy_to_f16(const float* __restrict__ x, long ldx, int k, long total, __half* __restrict__ y)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) total) return;
    const size_t r = i / k, c = i % k;
    y[i] = __float2half_rn(x[r * ldx + c]);
}
// rows gathered by index: y[r] = f16(x[idx[r]]), k values a row
extern "C" __global__ void hy_gather_f16(const float* __restrict__ x, const int* __restrict__ idx, int k, long total, __half* __restrict__ y)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) total) return;
    const size_t r = i / k, c = i % k;
    y[i] = __float2half_rn(x[(size_t) idx[r] * k + c]);
}
// the experts' gate | up rows [rows][2 ff] -> f16 h = silu(min(g, lim)) clamp(u, ±lim)
extern "C" __global__ void hy_swiglu_clamp_h(const float* __restrict__ gu, int ff, long total, float lim, __half* __restrict__ h)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) total) return;
    const size_t r = i / ff, c = i % ff;
    float g = gu[r * 2 * ff + c], u = gu[r * 2 * ff + ff + c];
    if (lim > 0.f)
    {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    h[i] = __float2half_rn(g / (1.f + expf(-g)) * u);
}
// out[tok[r]] += w[r] y[r] over sorted rows, rows of n, one block per token range of rows: deterministic order — the rows
// of a token are summed in their (sorted) order by one thread column. tok_rows: for token t, its rows list via
// first[t] .. first[t + 1] in perm (the row indices).
extern "C" __global__ void hy_combine_rows(const float* __restrict__ y, const int* __restrict__ first, const int* __restrict__ perm,
                                           const float* __restrict__ w, int n, float* __restrict__ out)
{
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int j = first[t]; j < first[t + 1]; ++j)
    {
        const int r = perm[j];
        s = fmaf(w[r], y[(size_t) r * n + i], s);
    }
    out[(size_t) t * n + i] = s;
}

// ------------------------------------------------------------------------------------------------ prompt attention (tensor cores)
// The latent rows of positions k0 .. k0 + n (q8 cache rows, row p % ring; ring 0: p) as F16: K [n][576] (latent, then
// rope part) and V^T [512][ldv] (the latent transposed; columns n .. ldv zero-filled), one block per row.
extern "C" __global__ void hy_kv_f16(const unsigned char* __restrict__ cache, int ring, int rb, int k0, int n, __half* __restrict__ K,
                                     __half* __restrict__ VT, int ldv)
{
    const int j = blockIdx.x;
    if (j >= ldv) return;
    if (j >= n)
    {
        for (int c = threadIdx.x; c < 512; c += blockDim.x) VT[(size_t) c * ldv + j] = __float2half_rn(0.f);
        for (int c = threadIdx.x; c < 576; c += blockDim.x) K[(size_t) j * 576 + c] = __float2half_rn(0.f);
        return;
    }
    const int p = k0 + j;
    const unsigned char* rp = cache + (size_t) (ring > 0 ? p % ring : p) * rb;
    for (int c = threadIdx.x; c < 576; c += blockDim.x)
    {
        __half v;
        if (c < 512)
        {
            const float d = __half2float(*(const __half*) (rp + 512 + 2 * (c >> 5)));
            v = __float2half_rn(d * (float) (signed char) rp[c]);
            VT[(size_t) c * ldv + j] = v;
        }
        else
            v = *(const __half*) (rp + 544 + 2 * (c - 512));
        K[(size_t) j * 576 + c] = v;
    }
}
// q [rows][576] f32 (rows = token h + head... any) -> f16
// P = softmax(scale S + mask) with the head's sink: S [T H][ldS] f32 over keys k0 .. k0 + nkr; token t (position pos[t])
// sees keys in [max(k0, pos - window + 1), pos] (window > 0), or (window 0) the keys j with mask[t][j] == 0 up to pos;
// P f16 [T H][ldP] (zeros elsewhere, columns up to ldP). A block (256) per row.
extern "C" __global__ void __launch_bounds__(256) hy_attn_softmax(const float* __restrict__ S, int ldS, int H, int nkr, int k0,
                                                                  const int* __restrict__ pos, int window, const float* __restrict__ mask,
                                                                  long ldm, float scale, const float* __restrict__ sinks,
                                                                  __half* __restrict__ P, int ldP)
{
    const int row = blockIdx.x, t = row / H, h = row % H;
    const int p = pos[t];
    const int lo = window > 0 ? max(k0, p - window + 1) : k0;
    const float* s = S + (size_t) row * ldS;
    __half* pr = P + (size_t) row * ldP;
    float mx = sinks[h];
    for (int j = threadIdx.x; j < nkr; j += blockDim.x)
    {
        const int kp = k0 + j;
        const bool ok = kp >= lo && kp <= p && (window > 0 || mask == nullptr || mask[(size_t) t * ldm + j] == 0.f);
        if (ok) mx = fmaxf(mx, s[j] * scale);
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -HY_INF;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    mx = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < nkr; j += blockDim.x)
    {
        const int kp = k0 + j;
        const bool ok = kp >= lo && kp <= p && (window > 0 || mask == nullptr || mask[(size_t) t * ldm + j] == 0.f);
        if (ok) sum += expf(s[j] * scale - mx);
    }
    sum = hy_block_sum(sum) + expf(sinks[h] - mx);
    const float inv = 1.f / sum;
    for (int j = threadIdx.x; j < ldP; j += blockDim.x)
    {
        float v = 0.f;
        if (j < nkr)
        {
            const int kp = k0 + j;
            const bool ok = kp >= lo && kp <= p && (window > 0 || mask == nullptr || mask[(size_t) t * ldm + j] == 0.f);
            if (ok) v = expf(s[j] * scale - mx) * inv;
        }
        pr[j] = __float2half_rn(v);
    }
}
// mask[t][j] = 0 for every key position k0 + j among keys[t][0 .. nk[t]), else -inf (row ldm wide, nkr used)
extern "C" __global__ void hy_dsa_mask(const int* __restrict__ keys, int ldk, const int* __restrict__ nk, int k0, int nkr,
                                       float* __restrict__ mask, long ldm)
{
    const int t = blockIdx.x;
    float* m = mask + (size_t) t * ldm;
    for (int j = threadIdx.x; j < nkr; j += blockDim.x) m[j] = -HY_INF;
    __syncthreads();
    for (int i = threadIdx.x; i < nk[t]; i += blockDim.x)
    {
        const int j = keys[(size_t) t * ldk + i] - k0;
        if (j >= 0 && j < nkr) m[j] = 0.f;
    }
}

// ------------------------------------------------------------------------------------------------ batched per-head GEMM
// C[z][m][n] (f32) = sum_k A[z][m][k] B[z][n][k] for z < Z (blockIdx.z): A f16 rows lda apart (z stride sa), B f16 [n][k]
// rows ldb apart (z stride sb), C rows ldc apart (z stride sc). WMMA 16x16x16 tiles, a 64 x 64 block tile of 4 warps
// (32 x 32 each), k steps of 32 through shared memory. M, N any (guarded), K % 32 == 0.
#include <mma.h>
extern "C" __global__ void __launch_bounds__(128) hy_bgemm(const __half* __restrict__ A, long lda, long sa, const __half* __restrict__ B,
                                                           long ldb, long sb, float* __restrict__ C, long ldc, long sc, int M, int N, int K)
{
    using namespace nvcuda;
    __shared__ __align__(32) __half sA[64][40];
    __shared__ __align__(32) __half sB[64][40];
    __shared__ __align__(32) float sC[4][16][16];
    const int z = blockIdx.z, m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const __half* a = A + (size_t) z * sa;
    const __half* b = B + (size_t) z * sb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    for (int k0 = 0; k0 < K; k0 += 32)
    {
        // 64 rows x 32 halves each of A and B: 128 threads, 16 halves (2 x 16 B) per thread
        for (int i = threadIdx.x; i < 64 * 4; i += blockDim.x)
        {
            const int r = i >> 2, c = (i & 3) * 8;
            uint4 va = make_uint4(0, 0, 0, 0), vb = make_uint4(0, 0, 0, 0);
            if (m0 + r < M) va = *(const uint4*) (a + (size_t) (m0 + r) * lda + k0 + c);
            if (n0 + r < N) vb = *(const uint4*) (b + (size_t) (n0 + r) * ldb + k0 + c);
            *(uint4*) &sA[r][c] = va;
            *(uint4*) &sB[r][c] = vb;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &sA[wm + 16 * i][kk], 40);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &sB[wn + 16 * j][kk], 40);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }
    float* c = C + (size_t) z * sc;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int r0 = m0 + wm + 16 * i, c0 = n0 + wn + 16 * j;
            wmma::store_matrix_sync(&sC[warp][0][0], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32)
            {
                const int rr = r0 + (e >> 4), cc = c0 + (e & 15);
                if (rr < M && cc < N) c[(size_t) rr * ldc + cc] = sC[warp][e >> 4][e & 15];
            }
            __syncwarp();
        }
}

// hc_part over 4 tokens a block (fn's slice read once for them): grid (24, ceil(T / 4))
#define HY_HCT 4
template <int MM>
__device__ __forceinline__ void hy_hc_part8_t(const float* __restrict__ x, int HE, int nm, int T, const float* __restrict__ fn,
                                                              float* __restrict__ part)
{
    __shared__ float sh[8][HY_HCT][MM + 1];
    const int b = blockIdx.x, t0 = blockIdx.y * HY_HCT;
    const int per = (HE + HY_HC_BLOCKS - 1) / HY_HC_BLOCKS, i0 = b * per, i1 = min(HE, i0 + per);
    float acc[HY_HCT][MM + 1];
#pragma unroll
    for (int t = 0; t < HY_HCT; ++t)
#pragma unroll
        for (int j = 0; j <= MM; ++j) acc[t][j] = 0.0f;
    for (int i = i0 + (int) threadIdx.x; i < i1; i += blockDim.x)
    {
        float f[MM];
#pragma unroll
        for (int j = 0; j < MM; ++j) f[j] = j < nm ? fn[(size_t) j * HE + i] : 0.f;
#pragma unroll
        for (int t = 0; t < HY_HCT; ++t)
        {
            if (t0 + t >= T) break;
            const float v = x[(size_t) (t0 + t) * HE + i];
            acc[t][MM] = fmaf(v, v, acc[t][MM]);
#pragma unroll
            for (int j = 0; j < MM; ++j) acc[t][j] = fmaf(f[j], v, acc[t][j]);
        }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int t = 0; t < HY_HCT; ++t)
#pragma unroll
        for (int j = 0; j <= MM; ++j)
        {
            const float v = hy_warp_sum(acc[t][j]);
            if (l == 0) sh[w][t][j] = v;
        }
    __syncthreads();
    for (int q = threadIdx.x; q < HY_HCT * (MM + 1); q += blockDim.x)
    {
        const int t = q / (MM + 1), j = q % (MM + 1);
        if (t0 + t >= T) continue;
        float v = 0.0f;
        for (int ww = 0; ww < (int) (blockDim.x >> 5); ++ww) v += sh[ww][t][j];
        part[((size_t) (t0 + t) * HY_HC_BLOCKS + b) * (HY_HC_M + 1) + (j == MM ? HY_HC_M : j)] = v;
    }
}

extern "C" __global__ void __launch_bounds__(256) hy_hc_part8(const float* __restrict__ x, int HE, int nm, int T, const float* __restrict__ fn,
                                                              float* __restrict__ part)
{
    hy_hc_part8_t<HY_HC_M>(x, HE, nm, T, fn, part);
}
// nm = 8 (the layers' pre / post mixes): half the accumulators of the 16-wide form
extern "C" __global__ void __launch_bounds__(256) hy_hc_part8_m8(const float* __restrict__ x, int HE, int nm, int T, const float* __restrict__ fn,
                                                                 float* __restrict__ part)
{
    hy_hc_part8_t<8>(x, HE, nm, T, fn, part);
}
// cur (f32 rows) -> f16 copy, used after hy_hc_fin (rows of E)

// hy_bgemm with f16 output (C rows ldc apart, z stride sc, in halves)
extern "C" __global__ void __launch_bounds__(128) hy_bgemm_h(const __half* __restrict__ A, long lda, long sa, const __half* __restrict__ B,
                                                             long ldb, long sb, __half* __restrict__ C, long ldc, long sc, int M, int N, int K)
{
    using namespace nvcuda;
    __shared__ __align__(32) __half sA[64][40];
    __shared__ __align__(32) __half sB[64][40];
    __shared__ __align__(32) float sC[4][16][16];
    const int z = blockIdx.z, m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const __half* a = A + (size_t) z * sa;
    const __half* b = B + (size_t) z * sb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    for (int k0 = 0; k0 < K; k0 += 32)
    {
        for (int i = threadIdx.x; i < 64 * 4; i += blockDim.x)
        {
            const int r = i >> 2, c = (i & 3) * 8;
            uint4 va = make_uint4(0, 0, 0, 0), vb = make_uint4(0, 0, 0, 0);
            if (m0 + r < M) va = *(const uint4*) (a + (size_t) (m0 + r) * lda + k0 + c);
            if (n0 + r < N) vb = *(const uint4*) (b + (size_t) (n0 + r) * ldb + k0 + c);
            *(uint4*) &sA[r][c] = va;
            *(uint4*) &sB[r][c] = vb;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &sA[wm + 16 * i][kk], 40);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &sB[wn + 16 * j][kk], 40);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }
    __half* c = C + (size_t) z * sc;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int r0 = m0 + wm + 16 * i, c0 = n0 + wn + 16 * j;
            wmma::store_matrix_sync(&sC[warp][0][0], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32)
            {
                const int rr = r0 + (e >> 4), cc = c0 + (e & 15);
                if (rr < M && cc < N) c[(size_t) rr * ldc + cc] = __float2half_rn(sC[warp][e >> 4][e & 15]);
            }
            __syncwarp();
        }
}
// rows of n f32 values (lds apart) -> f16 rows (ldd apart, halves)
extern "C" __global__ void hy_copy_cols_h(const float* __restrict__ src, long lds, __half* __restrict__ dst, long ldd, int n, long total)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) total) return;
    const size_t r = i / n, c = i % n;
    dst[r * ldd + c] = __float2half_rn(src[r * lds + c]);
}

// ------------------------------------------------------------------------------------------------ gathered attention (indexed layers, long context)
// Token t's selected keys (keys[t][0 .. nk[t]), positions) as f16: K[t][i][576] and V^T[t][c][i] (c < 512), slots past nk
// zero-filled up to kp. grid (kp, T), 128 threads.
extern "C" __global__ void hy_gather_kv(const unsigned char* __restrict__ cache, int rb, const int* __restrict__ keys, int ldk,
                                        const int* __restrict__ nk, int kp, __half* __restrict__ K, __half* __restrict__ VT)
{
    const int i = blockIdx.x, t = blockIdx.y;
    __half* kt = K + ((size_t) t * kp + i) * 576;
    __half* vt = VT + (size_t) t * 512 * kp;
    if (i >= nk[t])
    {
        for (int c = threadIdx.x; c < 576; c += blockDim.x) kt[c] = __float2half_rn(0.f);
        for (int c = threadIdx.x; c < 512; c += blockDim.x) vt[(size_t) c * kp + i] = __float2half_rn(0.f);
        return;
    }
    const unsigned char* rp = cache + (size_t) keys[(size_t) t * ldk + i] * rb;
    for (int c = threadIdx.x; c < 576; c += blockDim.x)
    {
        __half v;
        if (c < 512)
        {
            v = __float2half_rn(__half2float(*(const __half*) (rp + 512 + 2 * (c >> 5))) * (float) (signed char) rp[c]);
            vt[(size_t) c * kp + i] = v;
        }
        else
            v = *(const __half*) (rp + 544 + 2 * (c - 512));
        kt[c] = v;
    }
}
// softmax over the first nk[t] slots of each (t, h) row with the head's sink -> P f16 (zeros past nk, up to ldP)
extern "C" __global__ void __launch_bounds__(256) hy_softmax_nk(const float* __restrict__ S, int ldS, int H, const int* __restrict__ nk,
                                                                float scale, const float* __restrict__ sinks, __half* __restrict__ P, int ldP)
{
    const int row = blockIdx.x, t = row / H, h = row % H, n = nk[t];
    const float* s = S + (size_t) row * ldS;
    __half* pr = P + (size_t) row * ldP;
    float mx = sinks[h];
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, s[j] * scale);
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -HY_INF;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    mx = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) sum += expf(s[j] * scale - mx);
    sum = hy_block_sum(sum) + expf(sinks[h] - mx);
    const float inv = 1.f / sum;
    for (int j = threadIdx.x; j < ldP; j += blockDim.x) pr[j] = __float2half_rn(j < n ? expf(s[j] * scale - mx) * inv : 0.f);
}

// ------------------------------------------------------------------------------------------------ templated batched GEMM
// C[z][m][n] = sum_k A[z][m][k] B[z](k, n): A f16 row-major (lda, z stride sa); B f16 either [n][k] (NT: ldb between
// n rows) or [k][n] (NN: ldb between k rows); C f32 or f16. Block tile BM x 64, 4 warps (2 x 2), k steps of 32.
template <int BM, bool NN, typename CT>
__device__ __forceinline__ void hy_bgemm_t(const __half* __restrict__ A, long lda, long sa, const __half* __restrict__ B, long ldb, long sb,
                                           CT* __restrict__ C, long ldc, long sc, int M, int N, int K)
{
    using namespace nvcuda;
    constexpr int WM = BM / 2;          // rows per warp (16 or 32)
    constexpr int FM = WM / 16;         // fragments along m per warp
    __shared__ __align__(32) __half sA[BM][40];
    __shared__ __align__(32) __half sBt[NN ? 32 : 64][NN ? 72 : 40];
    __shared__ __align__(32) float sC[4][16][16];
    const int z = blockIdx.z, m0 = blockIdx.y * BM, n0 = blockIdx.x * 64;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = (warp >> 1) * WM, wn = (warp & 1) * 32;
    const __half* a = A + (size_t) z * sa;
    const __half* b = B + (size_t) z * sb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][2];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    for (int k0 = 0; k0 < K; k0 += 32)
    {
        for (int i = threadIdx.x; i < BM * 4; i += blockDim.x)
        {
            const int r = i >> 2, c = (i & 3) * 8;
            uint4 va = make_uint4(0, 0, 0, 0);
            if (m0 + r < M) va = *(const uint4*) (a + (size_t) (m0 + r) * lda + k0 + c);
            *(uint4*) &sA[r][c] = va;
        }
        if (NN)
            for (int i = threadIdx.x; i < 32 * 8; i += blockDim.x)
            {
                const int r = i >> 3, c = (i & 7) * 8;   // k row r, n columns c .. c + 7
                uint4 vb = make_uint4(0, 0, 0, 0);
                if (k0 + r < K && n0 + c < N) vb = *(const uint4*) (b + (size_t) (k0 + r) * ldb + n0 + c);
                *(uint4*) &sBt[r][c] = vb;
            }
        else
            for (int i = threadIdx.x; i < 64 * 4; i += blockDim.x)
            {
                const int r = i >> 2, c = (i & 3) * 8;
                uint4 vb = make_uint4(0, 0, 0, 0);
                if (n0 + r < N) vb = *(const uint4*) (b + (size_t) (n0 + r) * ldb + k0 + c);
                *(uint4*) &sBt[r][c] = vb;
            }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[FM];
#pragma unroll
            for (int i = 0; i < FM; ++i) wmma::load_matrix_sync(fa[i], &sA[wm + 16 * i][kk], 40);
            if constexpr (NN)
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &sBt[kk][wn + 16 * j], 72);
#pragma unroll
                for (int i = 0; i < FM; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
            else
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &sBt[wn + 16 * j][kk], 40);
#pragma unroll
                for (int i = 0; i < FM; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
        }
        __syncthreads();
    }
    CT* c = C + (size_t) z * sc;
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int r0 = m0 + wm + 16 * i, c0 = n0 + wn + 16 * j;
            wmma::store_matrix_sync(&sC[warp][0][0], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32)
            {
                const int rr = r0 + (e >> 4), cc = c0 + (e & 15);
                if (rr < M && cc < N)
                {
                    if constexpr (sizeof(CT) == 2) c[(size_t) rr * ldc + cc] = __float2half_rn(sC[warp][e >> 4][e & 15]);
                    else c[(size_t) rr * ldc + cc] = sC[warp][e >> 4][e & 15];
                }
            }
            __syncwarp();
        }
}
#define HY_BG(NAME, BM, NN)                                                                                                         \
    extern "C" __global__ void __launch_bounds__(128) NAME(const __half* A, long lda, long sa, const __half* B, long ldb, long sb,  \
                                                           float* C, long ldc, long sc, int M, int N, int K)                       \
    { hy_bgemm_t<BM, NN, float>(A, lda, sa, B, ldb, sb, C, ldc, sc, M, N, K); }
HY_BG(hy_bg32_nt, 32, false)
HY_BG(hy_bg32_nn, 32, true)
HY_BG(hy_bg64_nn, 64, true)
// gathered keys, K rows only (V is the K rows' first 512 values, read row-major by the NN GEMM): grid (kp, T)
extern "C" __global__ void hy_gather_k(const unsigned char* __restrict__ cache, int rb, const int* __restrict__ keys, int ldk,
                                       const int* __restrict__ nk, int kp, __half* __restrict__ K)
{
    const int i = blockIdx.x, t = blockIdx.y;
    __half* kt = K + ((size_t) t * kp + i) * 576;
    if (i >= nk[t])
    {
        for (int c = threadIdx.x; c < 576; c += blockDim.x) kt[c] = __float2half_rn(0.f);
        return;
    }
    const unsigned char* rp = cache + (size_t) keys[(size_t) t * ldk + i] * rb;
    for (int c = threadIdx.x; c < 576; c += blockDim.x)
        kt[c] = c < 512 ? __float2half_rn(__half2float(*(const __half*) (rp + 512 + 2 * (c >> 5))) * (float) (signed char) rp[c])
                        : *(const __half*) (rp + 544 + 2 * (c - 512));
}
// the latent rows of positions k0 .. k0 + n as f16 K [ld rows][576] (rows past n zero), no transpose (dense masked path)
extern "C" __global__ void hy_kv_f16k(const unsigned char* __restrict__ cache, int ring, int rb, int k0, int n, __half* __restrict__ K, int ld)
{
    const int j = blockIdx.x;
    if (j >= ld) return;
    __half* kt = K + (size_t) j * 576;
    if (j >= n)
    {
        for (int c = threadIdx.x; c < 576; c += blockDim.x) kt[c] = __float2half_rn(0.f);
        return;
    }
    const int p = k0 + j;
    const unsigned char* rp = cache + (size_t) (ring > 0 ? p % ring : p) * rb;
    for (int c = threadIdx.x; c < 576; c += blockDim.x)
        kt[c] = c < 512 ? __float2half_rn(__half2float(*(const __half*) (rp + 512 + 2 * (c >> 5))) * (float) (signed char) rp[c])
                        : *(const __half*) (rp + 544 + 2 * (c - 512));
}

// ------------------------------------------------------------------------------------------------ f32 tiled GEMM
// C[m][n] = alpha sum_k A[m][k] W[n][k] (A rows lda apart, W rows ldw apart, C rows ldc apart), exact f32 FMAs in k order
// per output (the routing and the indexer's selections must not move with the prompt path). 64 x 64 tiles, 256 threads
// of 4 x 4 outputs, k steps of 16 through shared memory. k % 4 == 0.
extern "C" __global__ void __launch_bounds__(256) hy_sgemm(const float* __restrict__ A, long lda, const float* __restrict__ W, long ldw,
                                                           float* __restrict__ C, long ldc, int M, int N, int K, float alpha)
{
    __shared__ float sA[16][64 + 4], sW[16][64 + 4];
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 16)
    {
        // 64 rows x 16 k of A and W: 256 threads x 4 values each
        {
            const int r = threadIdx.x / 4, c = (threadIdx.x % 4) * 4;
#pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                sA[c + q][r] = (m0 + r < M && k0 + c + q < K) ? A[(size_t) (m0 + r) * lda + k0 + c + q] : 0.f;
                sW[c + q][r] = (n0 + r < N && k0 + c + q < K) ? W[(size_t) (n0 + r) * ldw + k0 + c + q] : 0.f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk)
        {
            float a[4], w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sA[kk][ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = sW[kk][tx * 4 + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], w[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int r = m0 + ty * 4 + i, c = n0 + tx * 4 + j;
            if (r < M && c < N) C[(size_t) r * ldc + c] = alpha * acc[i][j];
        }
}

// ------------------------------------------------------------------------------------------------ DFly2 drafter (P4)
extern "C" __global__ void hy_copy_u32(const unsigned* __restrict__ src, unsigned* __restrict__ dst, long n)
{
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) dst[i] = src[i];
}
// y[i] += w[i % E] x[i] (the fusion's gated add)
extern "C" __global__ void hy_mul_add(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ w, int E, long n)
{
    const long i = blockIdx.x * (long) blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaf(w[i % E], x[i], y[i]);
}
// The draft block's keys for row r (block r): the target layer's indexer picks for the source row (snap row srow, its
// snk[srow] positions, all before anchor), then the causal query block anchor .. anchor + r.
extern "C" __global__ void hy_dfly_keys(const int* __restrict__ snap, int ld_snap, const int* __restrict__ snk, int srow, int anchor,
                                        int* __restrict__ keys, int ldk, int* __restrict__ nk)
{
    const int r = blockIdx.x;
    const int n0 = snk[srow];
    const int* s = snap + (size_t) srow * ld_snap;
    int* k = keys + (size_t) r * ldk;
    for (int i = threadIdx.x; i < n0; i += blockDim.x) k[i] = s[i];
    for (int i = threadIdx.x; i <= r; i += blockDim.x) k[n0 + i] = anchor + i;
    if (threadIdx.x == 0) nk[r] = n0 + r + 1;
}
__device__ __forceinline__ void hy_bitonic_desc(float* sv, int* si, int N)
{
    for (int size = 2; size <= N; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1)
        {
            for (int k = threadIdx.x; k < N / 2; k += blockDim.x)
            {
                int lo = 2 * k - (k & (stride - 1)), hi = lo + stride;
                bool desc = ((lo & size) == 0);
                float a = sv[lo], b = sv[hi];
                int ia = si[lo], ib = si[hi];
                bool a_first = a > b || (a == b && ia < ib);
                if (a_first != desc) { sv[lo] = b; sv[hi] = a; si[lo] = ib; si[hi] = ia; }
            }
            __syncthreads();
        }
}
// Top-32 of each row (the Flash Next core's topk32_part_rows / topk32_merge_rows): grid (G, rows) x 256, then rows x 1024;
// out[r][0..32) ids, [32..64) value bits, descending, ties by lower id.
extern "C" __global__ void hy_top32_part(const float* __restrict__ logits, int n, float* __restrict__ cv, int* __restrict__ ci)
{
    __shared__ float sv[1024];
    __shared__ int si[1024];
    const size_t r = blockIdx.y;
    logits += r * (size_t) n;
    cv += r * gridDim.x * 32;
    ci += r * gridDim.x * 32;
    int G = gridDim.x, b = blockIdx.x, t = threadIdx.x;
    int c0 = (int) ((long long) n * b / G), c1 = (int) ((long long) n * (b + 1) / G);
    const int kq = 1024 / blockDim.x;
    float v[8];
    int id[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = -HY_INF; id[j] = 0x7fffffff; }
    for (int i = c0 + t; i < c1; i += blockDim.x)
    {
        float x = logits[i];
        if (x > v[kq - 1])
        {
            int j = kq - 1;
            while (j > 0 && x > v[j - 1]) { v[j] = v[j - 1]; id[j] = id[j - 1]; --j; }
            v[j] = x; id[j] = i;
        }
    }
    for (int j = 0; j < kq; ++j) { sv[t * kq + j] = v[j]; si[t * kq + j] = id[j]; }
    __syncthreads();
    hy_bitonic_desc(sv, si, 1024);
    if (t < 32) { cv[b * 32 + t] = sv[t]; ci[b * 32 + t] = si[t]; }
}
extern "C" __global__ void hy_top32_merge(const float* __restrict__ cv, const int* __restrict__ ci, int m, int* __restrict__ out)
{
    __shared__ float sv[2048];
    __shared__ int si[2048];
    const size_t r = blockIdx.x;
    cv += r * m;
    ci += r * m;
    for (int k = threadIdx.x; k < 2048; k += blockDim.x)
    {
        sv[k] = k < m ? cv[k] : -HY_INF;
        si[k] = k < m ? ci[k] : 0x7fffffff;
    }
    __syncthreads();
    hy_bitonic_desc(sv, si, 2048);
    if (threadIdx.x < 32) { out[r * 64 + threadIdx.x] = si[threadIdx.x]; out[r * 64 + 32 + threadIdx.x] = __float_as_int(sv[threadIdx.x]); }
}

// ------------------------------------------------------------------------------------------------ DMA fetch tier (H-020)
// the layer's fetch jobs to the DMA thread's post (mapped host memory): jobs, then the sequence word last
extern "C" __global__ void hy_dma_post(const unsigned long long* __restrict__ jobs, const int* __restrict__ njobs,
                                       const unsigned* __restrict__ winp, int il, volatile unsigned long long* post, int maxj)
{
    // always posted (zero jobs too): the CPU tier pairs it with its own post of the layer (H-023)
    const int n = min(*njobs, maxj);
    for (int i = threadIdx.x; i < 2 * n; i += blockDim.x) post[2 + i] = jobs[i];
    if (threadIdx.x == 0) post[1] = (unsigned long long) n;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence_system();
        post[0] = (unsigned long long) (*winp) * 64ull + (unsigned long long) il;
    }
}
extern "C" __global__ void hy_dma_wait(const int* __restrict__ njobs, volatile const unsigned* flag, const unsigned* __restrict__ winp, int il)
{
    if (*njobs == 0) return;
    const unsigned want = *winp * 64u + (unsigned) il;
    while (*flag != want) __nanosleep(64);
}

// ------------------------------------------------------------------------------------------------ indexer scores on tensor cores
// hy_ix_score's result by WMMA (H-021, default; HY4_IX_TC=0: the f32 kernel): score[t][g] = sum_h relu(q[t][h] . pooled[g]) wt[t][h] for g < pos[t] /
// kpool. A block: 6 queries (rows q0 ..) x 64 groups (g0 = blockIdx.x 64); warp w owns groups g0 + 16 w .. + 16, keeps their
// 8 key fragments (dim 128) in registers and runs them against each query's 16 head rows (f16 in shared memory).
// heads == 16, dim == 128. npool: pooled rows allocated (tile rows past it read as zero).
#define HY_IXQ 6
extern "C" __global__ void __launch_bounds__(128) hy_ix_score_tc(const float* __restrict__ q, const float* __restrict__ wt, int T,
                                                                 const __half* __restrict__ pooled, int npool, const int* __restrict__ pos,
                                                                 int kpool, float* __restrict__ score, long ld)
{
    using namespace nvcuda;
    __shared__ __align__(32) __half sq[HY_IXQ][16 * 128];
    __shared__ __align__(32) __half sk[4][16 * 128];
    __shared__ __align__(32) float sc[4][16 * 16];
    __shared__ float sw[HY_IXQ][16];
    const int t0 = blockIdx.y * HY_IXQ, g0 = blockIdx.x * 64, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nvmax = 0;
    for (int i = 0; i < HY_IXQ; ++i)
        if (t0 + i < T) nvmax = max(nvmax, pos[t0 + i] / kpool);
    if (g0 >= nvmax) return;
    for (int i = threadIdx.x; i < HY_IXQ * 16 * 128; i += blockDim.x)
    {
        const int qq = i / 2048;
        sq[qq][i % 2048] = __float2half_rn(t0 + qq < T ? q[(size_t) (t0 + qq) * 2048 + i % 2048] : 0.0f);
    }
    for (int i = threadIdx.x; i < HY_IXQ * 16; i += blockDim.x) sw[i / 16][i % 16] = t0 + i / 16 < T ? wt[(size_t) (t0 + i / 16) * 16 + i % 16] : 0.0f;
    const int gw = g0 + 16 * w;
    for (int i = lane; i < 16 * 128; i += 32)
    {
        const int g = gw + i / 128;
        sk[w][i] = g < npool ? pooled[(size_t) g * 128 + i % 128] : __float2half_rn(0.0f);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) wmma::load_matrix_sync(fb[k], sk[w] + 16 * k, 128);
    for (int qq = 0; qq < HY_IXQ; ++qq)
    {
        const int t = t0 + qq;
        if (t >= T) break;
        const int nv = pos[t] / kpool;
        if (gw >= nv) continue;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, sq[qq] + 16 * k, 128);
            wmma::mma_sync(acc, fa, fb[k], acc);
        }
        wmma::store_matrix_sync(sc[w], acc, 16, wmma::mem_row_major);
        __syncwarp();
        if (lane < 16)
        {
            const int g = gw + lane;
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < 16; ++h) s = fmaf(fmaxf(sc[w][h * 16 + lane], 0.0f), sw[qq][h], s);
            if (g < nv) score[(size_t) t * ld + g] = s;
        }
        __syncwarp();
    }
}

// ------------------------------------------------------------------------------------------------ next-layer expert prefetch (H-025)
// Decode (one row): layer L+1's router applied to layer L's FFN input (`logits`) predicts L+1's picks; up to `budget` of the
// top `topm` by choice score (sigmoid + bias) that are not resident get a cache slot of layer L+1 now (the planner's rule:
// the lowest-score slot not used this window, admitted when its score is below the expert's + 1, the expected pick; the
// slot stamped so L+1's own plan keeps it) and a copy job posted to the DMA thread (mapped host memory, always posted,
// zero jobs too). pf_n[L+1] = jobs, for hy_pf_wait. One block of 512 threads.
extern "C" __global__ void __launch_bounds__(512) hy_pf_plan(const float* __restrict__ logits, const float* __restrict__ bias, int n_exp,
                                                             int* __restrict__ slot_of, int* __restrict__ owner, const float* __restrict__ score,
                                                             unsigned* __restrict__ stamp, const unsigned* __restrict__ winp, int n_res,
                                                             const unsigned long long* __restrict__ saddr, unsigned long long host, long blob,
                                                             int topm, int budget, volatile unsigned long long* post, int il_next,
                                                             int* __restrict__ pf_n, unsigned* __restrict__ pst)
{
    __shared__ float sv[512];
    __shared__ int si[512];
    const int tid = threadIdx.x;
    const unsigned window = *winp;
    if (tid < n_exp)
    {
        sv[tid] = hy_sigmoid(logits[tid]) + (bias ? bias[tid] : 0.0f);
        si[tid] = tid;
    }
    else
    {
        sv[tid] = -HY_INF;
        si[tid] = 0x7fffffff;
    }
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1)
        {
            const int ixj = tid ^ j;
            if (ixj > tid)
            {
                const float a = sv[tid], b = sv[ixj];
                const int ia = si[tid], ib = si[ixj];
                const bool b_first = b > a || (b == a && ib < ia);
                const bool desc = (tid & k) == 0;
                if (desc ? b_first : !b_first)
                {
                    sv[tid] = b; sv[ixj] = a; si[tid] = ib; si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    if (tid == 0)
    {
        int nj = 0;
        for (int r = 0; r < topm && nj < budget; ++r)
        {
            const int e = si[r];
            if (slot_of[e] >= 0) continue;
            float bv = HY_INF;
            int bs = -1;
            for (int s = 0; s < n_res; ++s)
            {
                const int o = owner[s];
                const float v = stamp[s] == window ? HY_INF : (o < 0 ? -1.0f : score[o]);
                if (v < bv) { bv = v; bs = s; }
            }
            if (bs < 0 || !(bv < score[e] + 1.0f)) break;
            const int o = owner[bs];
            if (o >= 0) slot_of[o] = -1;
            owner[bs] = e;
            slot_of[e] = bs;
            stamp[bs] = window;
            post[2 + 2 * nj] = host + (unsigned long long) e * blob;
            post[3 + 2 * nj] = saddr[bs];
            ++nj;
        }
        post[1] = (unsigned long long) nj;
        pf_n[il_next] = nj;
        pst[6] += nj;
        __threadfence_system();
        post[0] = (unsigned long long) window * 64ull + (unsigned long long) il_next;
    }
}
// before layer L's expert kernels: its prefetched experts have landed (no-op without any)
extern "C" __global__ void hy_pf_wait(int* __restrict__ pf_n, int il, volatile const unsigned* flag, const unsigned* __restrict__ winp)
{
    if (pf_n[il] == 0) return;
    const unsigned want = *winp * 64u + (unsigned) il;
    while (flag[il] != want) __nanosleep(64);   // one landed flag per layer (H-026)
    pf_n[il] = 0;
}
