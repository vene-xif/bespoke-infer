// Ling-3.2-air kernels (sm_86), bespoke-infer/cores/vene-ling32-cuda/plans/ling32-core.md. The Hy4 core's hy4.cu (and through it the Flash Next core's
// gguf.cu) is included unchanged: GGUF row decoders and float GEMVs (gg_gemv_*), the dequantizer (gg_deq_rows_*), the
// expert plan (hy_plan), expert down GEMVs (hy_moe_dn_f_*), the expert mix (hy_moe_sum), rmsnorm, residual add, and MLA
// attention over the q8 latent cache (hy_kv_store_q8, hy_attn, hy_attn_combine). This file adds Ling's own pieces: the
// BF16 embedding, KDA (short conv, recurrent step with the softplus gate, gated RMSNorm), grouped sigmoid routing, the
// post-activation SwiGLU clamp, and the MLA query absorption / value projection with the head-wise sigmoid gate.
// Activations are f32 [rows][width]; math follows inclusionAI's modeling_bailing_moe_v3_vl.py with the KDA gate of
// plan D7 (g = -exp(A_log) softplus(f + dt_bias)).
#include "hy4.cu"

__device__ __forceinline__ float ling_softplus(float x) { return x < 20.0f ? log1pf(expf(x)) : x; }
__device__ __forceinline__ float ling_silu(float x) { return x / (1.0f + expf(-x)); }

// ------------------------------------------------------------------------------------------------ embedding
// x[t][i] = table[ids[t]][i] (BF16 rows; table in pinned host memory mapped into the device's address space)
extern "C" __global__ void ling_embed_bf16(const unsigned short* __restrict__ table, const int* __restrict__ ids, int E,
                                           float* __restrict__ x)
{
    const int t = blockIdx.y;
    const unsigned short* row = table + (size_t) ids[t] * E;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < E; i += gridDim.x * blockDim.x)
        x[(size_t) t * E + i] = __uint_as_float((unsigned) row[i] << 16);
}

// ------------------------------------------------------------------------------------------------ f32 GEMV
// y[r][n] = w[n] . x[r] for r < t (router: F32 weights); a warp per output row
extern "C" __global__ void __launch_bounds__(256) ling_gemv_f32(const float* __restrict__ w, int K, int N, const float* __restrict__ x,
                                                                int t, float* __restrict__ y)
{
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (n >= N) return;
    const float* wr = w + (size_t) n * K;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = lane * 4; i < K; i += 128)
    {
        const float4 a = *(const float4*) (wr + i);
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            if (r >= t) break;
            const float4 b = *(const float4*) (x + (size_t) r * K + i);
            acc[r] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r)
    {
        if (r >= t) break;
        const float s = hy_warp_sum(acc[r]);
        if (lane == 0) y[(size_t) r * N + n] = s;
    }
}

// ------------------------------------------------------------------------------------------------ KDA
// Causal short convolution (kernel 4) + SiLU over T new rows, with the layer's tail of the last 3 inputs:
// out[t][c] = silu(sum_j w[c][j] x[t - 3 + j][c]); state[j][c] (j = 0 oldest) is updated to the newest 3 inputs.
extern "C" __global__ void ling_conv_silu(const float* __restrict__ x, int T, int C, const float* __restrict__ w,
                                          float* __restrict__ state, float* __restrict__ out)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2], w3 = w[4 * c + 3];
    float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
    for (int t = 0; t < T; ++t)
    {
        const float xt = x[(size_t) t * C + c];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt;
        out[(size_t) t * C + c] = ling_silu(y);
        h0 = h1;
        h1 = h2;
        h2 = xt;
    }
    state[c] = h0;
    state[C + c] = h1;
    state[2 * C + c] = h2;
}

// One KDA head over T rows (in order), fla's recurrence (naive_recurrent_kda):
//   q, k L2-normalized (eps 1e-6), q scaled by D^-0.5; g = -exp(A_log[h]) softplus(f + dt_bias) per key channel;
//   S = S * exp(g)[:, None];  S += beta k (v - k^T S)^T;  o = q^T S.
// S [H][D][D] f32 (key-major), D = 128. Block per head, 256 threads: thread (half, v) holds S[half*64 .. +64][v].
#define LING_D 128
extern "C" __global__ void __launch_bounds__(256) ling_kda_step(const float* __restrict__ q, const float* __restrict__ k,
                                                                const float* __restrict__ v, const float* __restrict__ f,
                                                                const float* __restrict__ beta, const float* __restrict__ A_log,
                                                                const float* __restrict__ dt_bias, int T, int H,
                                                                float* __restrict__ S, float* __restrict__ o)
{
    __shared__ float qn[LING_D], kn[LING_D], eg[LING_D], red[2][LING_D], nrm[2];
    const int h = blockIdx.x, tid = threadIdx.x, vv = tid & (LING_D - 1), half = tid >> 7;
    const int ld = H * LING_D;
    float* Sh = S + (size_t) h * LING_D * LING_D;
    float s[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) s[i] = Sh[(size_t) (half * 64 + i) * LING_D + vv];
    const float a = expf(A_log[h]);
    const float scale = rsqrtf((float) LING_D);
    for (int t = 0; t < T; ++t)
    {
        const size_t base = (size_t) t * ld + (size_t) h * LING_D;
        // norms: warps 0-3 sum q^2, warps 4-7 sum k^2
        const float xv = half == 0 ? q[base + vv] : k[base + vv];
        float ss = hy_warp_sum(xv * xv);
        __shared__ float part[8];
        if ((tid & 31) == 0) part[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0)
        {
            nrm[0] = rsqrtf(part[0] + part[1] + part[2] + part[3] + 1e-6f);
            nrm[1] = rsqrtf(part[4] + part[5] + part[6] + part[7] + 1e-6f);
        }
        __syncthreads();
        if (half == 0) qn[vv] = xv * nrm[0] * scale;
        else kn[vv] = xv * nrm[1];
        if (tid < LING_D)
        {
            const float g = -a * ling_softplus(f[base + tid] + dt_bias[h * LING_D + tid]);
            eg[tid] = expf(g);
        }
        __syncthreads();
        float kv = 0.f;
#pragma unroll
        for (int i = 0; i < 64; ++i)
        {
            const int kk = half * 64 + i;
            s[i] *= eg[kk];
            kv = fmaf(kn[kk], s[i], kv);
        }
        red[half][vv] = kv;
        __syncthreads();
        const float u = beta[(size_t) t * H + h] * (v[base + vv] - (red[0][vv] + red[1][vv]));
        float ov = 0.f;
#pragma unroll
        for (int i = 0; i < 64; ++i)
        {
            const int kk = half * 64 + i;
            s[i] = fmaf(kn[kk], u, s[i]);
            ov = fmaf(qn[kk], s[i], ov);
        }
        __syncthreads();
        red[half][vv] = ov;
        __syncthreads();
        if (half == 0) o[base + vv] = red[0][vv] + red[1][vv];
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 64; ++i) Sh[(size_t) (half * 64 + i) * LING_D + vv] = s[i];
}

// out[t][h][i] = rmsnorm(x[t][h]) w[i] sigmoid(g[t][h][i]) (fla FusedRMSNormGated, activation sigmoid); block (h, t)
extern "C" __global__ void ling_gated_norm(const float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ w,
                                           int D, float eps, float* __restrict__ out)
{
    const size_t base = ((size_t) blockIdx.y * gridDim.x + blockIdx.x) * D;
    const int i = threadIdx.x;
    const float xv = i < D ? x[base + i] : 0.f;
    const float ss = hy_block_sum(xv * xv);
    if (i < D) out[base + i] = xv * rsqrtf(ss / (float) D + eps) * w[i] * hy_sigmoid(g[base + i]);
}

// beta[t][h] = sigmoid(b[t][h])
extern "C" __global__ void ling_sigmoid(const float* __restrict__ x, int n, float* __restrict__ y)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hy_sigmoid(x[i]);
}

// ------------------------------------------------------------------------------------------------ routing
// BailingMoeV3Gate: scores = sigmoid(logits); biased = scores + bias; group score = sum of the top-2 biased scores of
// each of n_group groups; keep the top topk_group groups; the top n_used biased scores among them; weights = their
// unbiased scores / (sum + 1e-20) * scale. One block (512 threads) a row; n_exp = 512, n_group = 8.
extern "C" __global__ void __launch_bounds__(512) ling_route(const float* __restrict__ logits, const float* __restrict__ bias,
                                                            int n_group, int topk_group, int n_used, float scale,
                                                            int* __restrict__ ids, float* __restrict__ wout)
{
    __shared__ float sv[512], sp[512];
    __shared__ int si[512];
    __shared__ float gsc[16];
    __shared__ int keep[16];
    const int t = blockIdx.x, i = threadIdx.x;
    const int per = 512 / n_group;
    const float p = hy_sigmoid(logits[(size_t) t * 512 + i]);
    sp[i] = p;
    sv[i] = p + bias[i];
    __syncthreads();
    if (i < n_group)
    {
        float m1 = -HY_INF, m2 = -HY_INF;
        for (int j = 0; j < per; ++j)
        {
            const float x = sv[i * per + j];
            if (x > m1)
            {
                m2 = m1;
                m1 = x;
            }
            else if (x > m2)
                m2 = x;
        }
        gsc[i] = m1 + m2;
    }
    __syncthreads();
    if (i == 0)
    {
        for (int g = 0; g < n_group; ++g) keep[g] = 0;
        for (int r = 0; r < topk_group; ++r)
        {
            int best = -1;
            for (int g = 0; g < n_group; ++g)
                if (!keep[g] && (best < 0 || gsc[g] > gsc[best])) best = g;
            keep[best] = 1;
        }
    }
    __syncthreads();
    if (!keep[i / per]) sv[i] = -HY_INF;
    si[i] = i;
    __syncthreads();
    for (int kk = 2; kk <= 512; kk <<= 1)
        for (int j = kk >> 1; j > 0; j >>= 1)
        {
            const int ixj = i ^ j;
            if (ixj > i)
            {
                const float a = sv[i], b = sv[ixj];
                const int ia = si[i], ib = si[ixj];
                const bool b_first = b > a || (b == a && ib < ia);
                const bool desc = (i & kk) == 0;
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
        const float pv = i < n_used ? sp[si[i]] : 0.0f;
        const float sum = hy_warp_sum(pv);
        if (i < n_used)
        {
            ids[(size_t) t * n_used + i] = si[i];
            wout[(size_t) t * n_used + i] = pv / (sum + 1e-20f) * scale;
        }
    }
}

// ------------------------------------------------------------------------------------------------ SwiGLU (Ling clamp)
// h = min(silu(g), lim) * clamp(u, -lim, lim) (lim > 0), else silu(g) * u. g, u, h [rows][n] (ld = n).
__device__ __forceinline__ float ling_swiglu_v(float g, float u, float lim)
{
    float a = ling_silu(g);
    if (lim > 0.f)
    {
        a = fminf(a, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    return a * u;
}
extern "C" __global__ void ling_swiglu(const float* __restrict__ g, const float* __restrict__ u, long total, float lim,
                                       float* __restrict__ h)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t) total) h[i] = ling_swiglu_v(g[i], u[i], lim);
}

// Routed experts' gate / up (float activations, K-quant rows): hbuf[q][n] = swiglu(gate_n . x, up_n . x) for the picks q
// of unique expert u = blockIdx.y (x row q / nr); the expert blob is [gate rows][up rows (gate_bytes on)][down rows].
template <int T> __device__ __forceinline__ void ling_moe_gu_body(const float* __restrict__ x, const int* __restrict__ uq,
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
            for (int kk = 0; kk < 8; ++kk)
            {
                g[j] = fmaf(wg[kk], xr[kk], g[j]);
                up[j] = fmaf(wu[kk], xr[kk], up[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        if (j >= cnt) break;
        const float gs = hy_warp_sum(g[j]), us = hy_warp_sum(up[j]);
        if (lane == 0) hbuf[(size_t) uq[u * 8 + j] * N + n] = ling_swiglu_v(gs, us, lim);
    }
}
#define LING_GU_KERNELS(NAME, T)                                                                                                   \
    extern "C" __global__ void __launch_bounds__(256) ling_moe_gu_f_##NAME(const float* x, const int* uq, const int* un,         \
                                                                           const unsigned long long* addr, int nr,              \
                                                                           long gate_bytes, long row_bytes, int K, int N,       \
                                                                           float lim, float* hbuf)                              \
    { ling_moe_gu_body<T>(x, uq, un, addr, nr, gate_bytes, row_bytes, K, N, lim, hbuf); }
LING_GU_KERNELS(q4_k, GT_Q4_K)
LING_GU_KERNELS(q6_k, GT_Q6_K)

// ------------------------------------------------------------------------------------------------ gated MLA
// qcat[t][h] = [q_nope[t][h] . wk[h] (512) | rope(q_pe[t][h]) (64)]; q [t][H * 192] = [nope 128 | pe 64] per head,
// wk [H][128][512] f32 (kv_b's key rows). Block (h, t), 512 threads.
extern "C" __global__ void ling_mla_qabs(const float* __restrict__ q, const float* __restrict__ wk, int H, const int* __restrict__ pos,
                                         float base, float* __restrict__ qcat)
{
    __shared__ float qs[192];
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const float* qh = q + ((size_t) t * H + h) * 192;
    if (j < 192) qs[j] = qh[j];
    __syncthreads();
    const float* w = wk + (size_t) h * 128 * 512 + j;
    float acc = 0.f;
#pragma unroll 8
    for (int d = 0; d < 128; ++d) acc = fmaf(qs[d], w[(size_t) d * 512], acc);
    float* out = qcat + ((size_t) t * H + h) * 576;
    out[j] = acc;
    if (j < 32)
    {
        float a = qs[128 + 2 * j], b = qs[128 + 2 * j + 1];
        hy_rope_pair(a, b, (float) pos[t], j, 64, base);
        out[512 + 2 * j] = a;
        out[512 + 2 * j + 1] = b;
    }
}
// o[t][h][d] = sigmoid(gate[t][h]) (lat[t][h] . wv[h][d]); lat [t][H][512], wv [H][128][512] f32. Block (h, t), 128 thr:
// a warp per 32 outputs, lanes over the 512 latent dims.
extern "C" __global__ void ling_mla_vout(const float* __restrict__ lat, const float* __restrict__ wv, const float* __restrict__ gate,
                                         int H, float* __restrict__ o)
{
    __shared__ float ls[512];
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const float* lr = lat + ((size_t) t * H + h) * 512;
    for (int i = tid; i < 512; i += blockDim.x) ls[i] = lr[i];
    __syncthreads();
    const float gs = hy_sigmoid(gate[(size_t) t * H + h]);
    for (int d = wp; d < 128; d += blockDim.x >> 5)
    {
        const float* w = wv + ((size_t) h * 128 + d) * 512;
        float acc = 0.f;
        for (int i = lane; i < 512; i += 32) acc = fmaf(ls[i], w[i], acc);
        acc = hy_warp_sum(acc);
        if (lane == 0) o[((size_t) t * H + h) * 128 + d] = acc * gs;
    }
}
// kv_b rows [H][256][512] (per head: 128 key rows, then 128 value rows), dequantized to f32 -> wk [H][128][512], wv
extern "C" __global__ void ling_split_kvb(const float* __restrict__ kvb, int H, float* __restrict__ wk, float* __restrict__ wv)
{
    const size_t n = (size_t) H * 256 * 512;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
    {
        const size_t h = i / (256 * 512), r = (i / 512) % 256, c = i % 512;
        float* dst = r < 128 ? wk + (h * 128 + r) * 512 + c : wv + (h * 128 + (r - 128)) * 512 + c;
        *dst = kvb[i];
    }
}
// -inf fill (no attention sinks in Ling: hy_attn_combine's sink term vanishes)
extern "C" __global__ void ling_fill(float* __restrict__ x, int n, float v)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}

// ------------------------------------------------------------------------------------------------ int8 activations
// gguf.cu's gq method (activations int8 per 32 values with an f32 scale, gq_quant; dp4a against unpacked weights) with a
// unit that also carries Q4_K's per-sub-block min: a 32-weight unit is w = s0 q (first 16) / s1 q (last 16) - m, so
// unit . x = dx (s0 a + s1 c - m sum(xq)). Q6_K uses gguf.cu's wunit32 (m = 0).
template <int T> __device__ __forceinline__ void lq_unit(const unsigned char* __restrict__ row, int sb, int* w, float& s0, float& s1, float& m)
{
    if constexpr (T == GT_Q4_K)
    {
        const unsigned char* b = row + (sb >> 3) * 144;
        const int j = sb & 7;
        const unsigned char* sc = b + 4;
        int ls, lm;
        if (j < 4)
        {
            ls = sc[j] & 63;
            lm = sc[j + 4] & 63;
        }
        else
        {
            ls = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
            lm = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
        s0 = s1 = gh(b) * (float) ls;
        m = gh(b + 2) * (float) lm;
        const unsigned char* q = b + 16 + 32 * (j >> 1);
        const int sh = 4 * (j & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = (int) ((ld32(q + 4 * i) >> sh) & 0x0F0F0F0Fu);
    }
    else
    {
        wunit32<T>(row, sb, w, s0, s1);
        m = 0.f;
    }
}
__device__ __forceinline__ void lq_dot(const int* w, const int* __restrict__ xr, float s0, float s1, float m, float dx, float& acc)
{
    const int4 x0 = *(const int4*) xr, x1 = *(const int4*) (xr + 4);
    int a = __dp4a(w[0], x0.x, 0); a = __dp4a(w[1], x0.y, a); a = __dp4a(w[2], x0.z, a); a = __dp4a(w[3], x0.w, a);
    int c = __dp4a(w[4], x1.x, 0); c = __dp4a(w[5], x1.y, c); c = __dp4a(w[6], x1.z, c); c = __dp4a(w[7], x1.w, c);
    float v = s0 * (float) a + s1 * (float) c;
    if (m != 0.f)
    {
        const int one = 0x01010101;
        int sx = __dp4a(one, x0.x, 0); sx = __dp4a(one, x0.y, sx); sx = __dp4a(one, x0.z, sx); sx = __dp4a(one, x0.w, sx);
        sx = __dp4a(one, x1.x, sx); sx = __dp4a(one, x1.y, sx); sx = __dp4a(one, x1.z, sx); sx = __dp4a(one, x1.w, sx);
        v -= m * (float) sx;
    }
    acc += dx * v;
}

// y[r][n] = W[n] . x[r] for r < t <= 8; L lanes per row (gq_lanes); xq [t][K/4], xd [t][K/32]
template <int T, int L> __device__ void lq_gemv_body(const unsigned char* __restrict__ W, long row_bytes, int K, int N, const int* __restrict__ xq,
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
            float s0, s1, m;
            lq_unit<T>(row, sb, w, s0, s1, m);
#pragma unroll
            for (int r = 0; r < 8; ++r)
            {
                if (r >= t) break;
                lq_dot(w, xq + (size_t) r * (K / 4) + 8 * sb, s0, s1, m, xd[(size_t) r * (K / 32) + sb], acc[r]);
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

// Routed experts with int8 activations (layouts as ling_moe_gu_f / hy_moe_dn_f): gate / up of unique expert u for its
// picks (x row q / nr, the window's xq / xd), Ling's clamp; down over hq / hd [pick][ff].
template <int T, int L> __device__ void lq_moe_gu_body(const int* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ uq,
                                                       const int* __restrict__ un, const unsigned long long* __restrict__ addr, int nr,
                                                       long gate_bytes, long row_bytes, int K, int N, float lim, float* __restrict__ hbuf)
{
    const int u = blockIdx.y, cnt = un[u];
    if (cnt == 0) return;
    const int n = blockIdx.x * (256 / L) + threadIdx.x / L, sl = threadIdx.x % L;
    const bool live = n < N;
    const unsigned char* grow = (const unsigned char*) addr[u] + (size_t) (live ? n : 0) * row_bytes;
    const unsigned char* urow = grow + gate_bytes;
    float g[8], up[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) g[j] = up[j] = 0.f;
    if (live)
        for (int sb = sl; sb < K / 32; sb += L)
        {
            int wg[8], wu[8];
            float g0, g1, gm, u0, u1, um;
            lq_unit<T>(grow, sb, wg, g0, g1, gm);
            lq_unit<T>(urow, sb, wu, u0, u1, um);
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                if (j >= cnt) break;
                const int r = uq[u * 8 + j] / nr;
                const int* xr = xq + (size_t) r * (K / 4) + 8 * sb;
                const float dx = xd[(size_t) r * (K / 32) + sb];
                lq_dot(wg, xr, g0, g1, gm, dx, g[j]);
                lq_dot(wu, xr, u0, u1, um, dx, up[j]);
            }
        }
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        if (j >= cnt) break;
        const float gs = group_sum<L>(g[j]), us = group_sum<L>(up[j]);
        if (live && sl == 0) hbuf[(size_t) uq[u * 8 + j] * N + n] = ling_swiglu_v(gs, us, lim);
    }
}
template <int T, int L> __device__ void lq_moe_dn_body(const int* __restrict__ hq, const float* __restrict__ hd, const int* __restrict__ uq,
                                                       const int* __restrict__ un, const unsigned long long* __restrict__ addr, long down_off,
                                                       long row_bytes, int K, int N, float* __restrict__ yd)
{
    const int u = blockIdx.y, cnt = un[u];
    if (cnt == 0) return;
    const int n = blockIdx.x * (256 / L) + threadIdx.x / L, sl = threadIdx.x % L;
    const bool live = n < N;
    const unsigned char* row = (const unsigned char*) addr[u] + down_off + (size_t) (live ? n : 0) * row_bytes;
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    if (live)
        for (int sb = sl; sb < K / 32; sb += L)
        {
            int w[8];
            float s0, s1, m;
            lq_unit<T>(row, sb, w, s0, s1, m);
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                if (j >= cnt) break;
                const int q = uq[u * 8 + j];
                lq_dot(w, hq + (size_t) q * (K / 4) + 8 * sb, s0, s1, m, hd[(size_t) q * (K / 32) + sb], acc[j]);
            }
        }
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        if (j >= cnt) break;
        const float v = group_sum<L>(acc[j]);
        if (live && sl == 0) yd[(size_t) uq[u * 8 + j] * N + n] = v;
    }
}
#define LQ_KERNELS(NAME, T)                                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) lq_gemv_##NAME(const unsigned char* W, long row_bytes, int K, int N,       \
                                                                     const int* xq, const float* xd, float* y, long ys, int t)   \
    {                                                                                                                              \
        if (gq_lanes(K) == 16) lq_gemv_body<T, 16>(W, row_bytes, K, N, xq, xd, y, ys, t);                                         \
        else lq_gemv_body<T, 8>(W, row_bytes, K, N, xq, xd, y, ys, t);                                                            \
    }                                                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) lq_moe_gu_##NAME(const int* xq, const float* xd, const int* uq, const int* un, \
                                                                       const unsigned long long* addr, int nr, long gate_bytes,  \
                                                                       long row_bytes, int K, int N, float lim, float* hbuf)     \
    { lq_moe_gu_body<T, 16>(xq, xd, uq, un, addr, nr, gate_bytes, row_bytes, K, N, lim, hbuf); }                                \
    extern "C" __global__ void __launch_bounds__(256) lq_moe_dn_##NAME(const int* hq, const float* hd, const int* uq, const int* un, \
                                                                       const unsigned long long* addr, long down_off,             \
                                                                       long row_bytes, int K, int N, float* yd)                   \
    { lq_moe_dn_body<T, 8>(hq, hd, uq, un, addr, down_off, row_bytes, K, N, yd); }
LQ_KERNELS(q4_k, GT_Q4_K)
LQ_KERNELS(q6_k, GT_Q6_K)
LQ_KERNELS(q8_0, GT_Q8_0)

// ------------------------------------------------------------------------------------------------ prompt path GEMMs
// gguf.cu's gg_moe_gemm3 structure (tile 128 rows x 128 outputs x 32 k, 256 threads, warps 2 x 4 with 64 x 32 warp
// tiles, ldmatrix + mma.m16n8k16 f16 -> f32, x rows f16 staged by cp.async, the weight tile decoded one K step ahead by
// threads 0-127, one 32-value unit each) with Ling's unit (Q4_K's min: value = s q - m) and an output-width guard (N
// need not be a multiple of 128). Work items: (weights, row0, rows <= 128); x row r of an item is x[gidx[row0 + r]]
// (gidx != 0) or x[row0 + r]; y f32 [row0 + r][N] (ldy = N).
template <int T> __device__ void lg_gemm_body(const GgWork* __restrict__ work, const half* __restrict__ x, float* __restrict__ y,
                                              int N, int K, long row_bytes, const int* __restrict__ gidx)
{
    constexpr int BM = 128, BN = 128, BK = 32, PAD = 8;
    __shared__ __align__(16) half sA[2][BM][BK + PAD];
    __shared__ __align__(16) half sB[2][BN][BK + PAD];
    const GgWork wk = work[blockIdx.y];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * BN;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    const int nrow = n0 + (tid & 127);
    const bool dec = tid < 128;
    const bool wlive = nrow < N;
    const unsigned char* wrow = (const unsigned char*) wk.w + (size_t) (wlive ? nrow : 0) * row_bytes;
    float c[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    int w8[8];
    float s0 = 0.f, s1 = 0.f, mm = 0.f;
    auto load_x = [&](int b, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 2, cc = (ch & 3) * 8;
            const bool p = r < wk.rows;
            const int xr = p ? (gidx ? gidx[wk.row0 + r] : wk.row0 + r) : 0;
            cp_async16(&sA[b][r][cc], x + (size_t) xr * K + k0 + cc, p);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto unit = [&](int sb) {
        if (dec && wlive) lq_unit<T>(wrow, sb, w8, s0, s1, mm);
        else
        {
#pragma unroll
            for (int i = 0; i < 8; ++i) w8[i] = 0;
            s0 = s1 = mm = 0.f;
        }
    };
    auto store_w = [&](int b) {
        if (!dec) return;
        half2* dst = (half2*) &sB[b][tid][0];
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const float s = i < 4 ? s0 : s1;
            dst[2 * i] = __floats2half2_rn(s * (float) (signed char) (w8[i]) - mm, s * (float) (signed char) (w8[i] >> 8) - mm);
            dst[2 * i + 1] = __floats2half2_rn(s * (float) (signed char) (w8[i] >> 16) - mm, s * (float) (signed char) (w8[i] >> 24) - mm);
        }
    };
    load_x(0, 0);
    unit(0);
    store_w(0);
    int b = 0;
    for (int k0 = 0; k0 < K; k0 += BK)
    {
        const bool more = k0 + BK < K;
        if (more)
        {
            load_x(b ^ 1, k0 + BK);
            unit((k0 + BK) >> 5);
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
            if (cn >= N) continue;   // N even: cn + 1 < N too
            if (r < wk.rows) { yw[(size_t) r * N + cn] = c[i][j][0]; yw[(size_t) r * N + cn + 1] = c[i][j][1]; }
            if (r + 8 < wk.rows) { yw[(size_t) (r + 8) * N + cn] = c[i][j][2]; yw[(size_t) (r + 8) * N + cn + 1] = c[i][j][3]; }
        }
}
#define LG_GEMM(NAME, T)                                                                                                           \
    extern "C" __global__ void __launch_bounds__(256) lg_gemm_##NAME(const GgWork* work, const half* x, float* y, int N, int K,  \
                                                                     long row_bytes, const int* gidx)                             \
    { lg_gemm_body<T>(work, x, y, N, K, row_bytes, gidx); }
LG_GEMM(q4_k, GT_Q4_K)
LG_GEMM(q6_k, GT_Q6_K)
LG_GEMM(q8_0, GT_Q8_0)

// f32 [n] -> f16 [n]
extern "C" __global__ void ling_to_f16(const float* __restrict__ x, long n, half* __restrict__ y)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

// ------------------------------------------------------------------------------------------------ prompt path MoE
// counting sort of the picks (C tokens x nr) by expert: cnt[e] (zeroed by the caller) += 1; then the scatter after the
// host's exclusive scan: slot[q] = off[e] + atomicAdd(cur[e], 1), tok[slot] = q / nr (gidx for the gate / up GEMM).
extern "C" __global__ void ling_pick_count(const int* __restrict__ ids, int nq, int* __restrict__ cnt)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < nq) atomicAdd(&cnt[ids[q]], 1);
}
extern "C" __global__ void ling_pick_scatter(const int* __restrict__ ids, int nq, int nr, const int* __restrict__ off,
                                             int* __restrict__ cur, int* __restrict__ slot, int* __restrict__ tok)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= nq) return;
    const int e = ids[q];
    const int s = off[e] + atomicAdd(&cur[e], 1);
    slot[q] = s;
    tok[s] = q / nr;
}
// gu [rows][2 ff] (gate then up) -> h f16 [rows][ff] = swiglu with Ling's clamp
extern "C" __global__ void ling_swiglu_gu_h(const float* __restrict__ gu, int ff, long total, float lim, half* __restrict__ h)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long r = i / ff, c = i % ff;
    h[i] = __float2half_rn(ling_swiglu_v(gu[r * 2 * ff + c], gu[r * 2 * ff + ff + c], lim));
}
// y[t][i] (+)= sum_k w[t][k] yd[slot[t nr + k]][i] (accumulate: y += ...)
extern "C" __global__ void ling_combine(const float* __restrict__ yd, const int* __restrict__ slot, const float* __restrict__ w, int nr,
                                        int n, float* __restrict__ y, int accumulate)
{
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int k = 0; k < nr; ++k)
    {
        const int q = t * nr + k;
        s = fmaf(w[q], yd[(size_t) slot[q] * n + i], s);
    }
    y[(size_t) t * n + i] = accumulate ? y[(size_t) t * n + i] + s : s;
}

// ------------------------------------------------------------------------------------------------ MLA prompt attention
// Non-absorbed (MHA) causal flash attention for a prompt chunk (plan P3.2c): per head d_k = 192 (128 nope from kv_b's
// key rows + 64 rope shared by all heads), d_v = 128, scale 192^-0.5. Keys come in blocks decompressed from the q8
// latent cache (ling_lat_f16 -> GEMM with kv_b -> f16 [nkb][H * 256]); the running (m, l, O) per (query, head) lives
// in global memory between blocks. FA2 layout: block = (64-query tile, head), 4 warps x 16 query rows, 64-key tiles,
// mma.m16n8k16 f16 -> f32, P re-packed in registers as the A operand of P . V (V via ldmatrix.trans).

// latent rows [k0, k0 + n) of the q8 cache -> f16 latent [n][512] (dequantized, as hy_attn reads it) + f16 rope [n][64]
extern "C" __global__ void ling_lat_f16(const unsigned char* __restrict__ cache, int rb, int k0, half* __restrict__ lat,
                                        half* __restrict__ rope)
{
    const int r = blockIdx.x;
    const unsigned char* rp = cache + (size_t) (k0 + r) * rb;
    for (int i = threadIdx.x; i < 512; i += blockDim.x)
    {
        const float d = __half2float(*(const __half*) (rp + 512 + 2 * (i >> 5)));
        lat[(size_t) r * 512 + i] = __float2half_rn(d * (float) (signed char) rp[i]);
    }
    for (int i = threadIdx.x; i < 64; i += blockDim.x) rope[(size_t) r * 64 + i] = *(const half*) (rp + 544 + 2 * i);
}
// q f32 [C][H][192] -> f16, rope (interleaved pairs, theta base) on dims 128..191 at pos[t]
extern "C" __global__ void ling_q_f16(const float* __restrict__ q, int H, const int* __restrict__ pos, float base, half* __restrict__ out)
{
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;   // 96 threads: pairs
    const float* qh = q + ((size_t) t * H + h) * 192;
    half* o = out + ((size_t) t * H + h) * 192;
    float a = qh[2 * i], b = qh[2 * i + 1];
    if (i >= 64) hy_rope_pair(a, b, (float) pos[t], i - 64, 64, base);
    o[2 * i] = __float2half_rn(a);
    o[2 * i + 1] = __float2half_rn(b);
}
__device__ __forceinline__ void lfa_ldm_x4t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p)
{
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}
__device__ __forceinline__ uint32_t lfa_pack(float a, float b)
{
    const half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*) &h;
}
#define LFA_QP 200   // padded row (halves) of the Q / K tiles
#define LFA_VP 136
// q16 [C][H][192]; kv16 [nkb][H * 256] (keys kb0 .. kb0 + nkb - 1); rope16 [nkb][64]; queries at positions p0 + i;
// O [C][H][128] f32, M / L [C][H] f32 (first: initialize). Dynamic smem: (64 LFA_QP * 2 + 64 LFA_VP) halves.
extern "C" __global__ void __launch_bounds__(128) ling_fa(const half* __restrict__ q16, const half* __restrict__ kv16,
                                                          const half* __restrict__ rope16, int C, int H, int p0, int kb0, int nkb,
                                                          float scale, float* __restrict__ O, float* __restrict__ M,
                                                          float* __restrict__ L, int first)
{
    extern __shared__ __align__(16) half lfa_smem[];
    half (*sQ)[LFA_QP] = (half (*)[LFA_QP]) lfa_smem;
    half (*sK)[LFA_QP] = (half (*)[LFA_QP]) (lfa_smem + 64 * LFA_QP);
    half (*sV)[LFA_VP] = (half (*)[LFA_VP]) (lfa_smem + 128 * LFA_QP);
    const int qt = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, qq = lane & 3;
    const int q0 = qt * 64;
    const int qmax = min(C, q0 + 64) - 1;          // last query row of the tile
    const int kend = min(kb0 + nkb, p0 + qmax + 1); // keys past this are masked for every row of the tile
    // Q tile -> smem (16-byte chunks: 24 per row)
    for (int ch = tid; ch < 64 * 24; ch += 128)
    {
        const int r = ch / 24, c = (ch % 24) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (q0 + r < C) v = *(const uint4*) (q16 + ((size_t) (q0 + r) * H + h) * 192 + c);
        *(uint4*) &sQ[r][c] = v;
    }
    __syncthreads();
    uint32_t qa[12][4];
#pragma unroll
    for (int ks = 0; ks < 12; ++ks) ldm_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], &sQ[warp * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
    // running state of rows r0 = q0 + warp 16 + g and r1 = r0 + 8
    const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
    float m0 = -HY_INF, m1 = -HY_INF, l0 = 0.f, l1 = 0.f;
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    if (!first)
    {
        if (r0 < C) { m0 = M[(size_t) r0 * H + h]; l0 = L[(size_t) r0 * H + h]; }
        if (r1 < C) { m1 = M[(size_t) r1 * H + h]; l1 = L[(size_t) r1 * H + h]; }
#pragma unroll
        for (int j = 0; j < 16; ++j)
        {
            const int cn = j * 8 + 2 * qq;
            if (r0 < C) { o[j][0] = O[((size_t) r0 * H + h) * 128 + cn]; o[j][1] = O[((size_t) r0 * H + h) * 128 + cn + 1]; }
            if (r1 < C) { o[j][2] = O[((size_t) r1 * H + h) * 128 + cn]; o[j][3] = O[((size_t) r1 * H + h) * 128 + cn + 1]; }
        }
    }
    const int pr0 = p0 + r0, pr1 = p0 + r1;
    for (int kt = kb0; kt < kend; kt += 64)
    {
        __syncthreads();
        // K tile: nope 128 from kv16 (head h's key rows), rope 64; V tile 128 (value rows)
        for (int ch = tid; ch < 64 * 24; ch += 128)
        {
            const int r = ch / 24, c = (ch % 24) * 8, key = kt + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (key < kend)
                v = c < 128 ? *(const uint4*) (kv16 + (size_t) (key - kb0) * H * 256 + h * 256 + c)
                            : *(const uint4*) (rope16 + (size_t) (key - kb0) * 64 + (c - 128));
            *(uint4*) &sK[r][c] = v;
        }
        for (int ch = tid; ch < 64 * 16; ch += 128)
        {
            const int r = ch / 16, c = (ch % 16) * 8, key = kt + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (key < kend) v = *(const uint4*) (kv16 + (size_t) (key - kb0) * H * 256 + h * 256 + 128 + c);
            *(uint4*) &sV[r][c] = v;
        }
        __syncthreads();
        // S = Q K^T (16 x 64 per warp)
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 12; ++ks)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj)
            {
                uint32_t b0, b1, b2, b3;
                ldm_x4(b0, b1, b2, b3, &sK[jj * 16 + (lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
                gg_mma16816(s[2 * jj], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                gg_mma16816(s[2 * jj + 1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
            }
        // mask, scale, online softmax (rows r0: s[.][0..1], r1: s[.][2..3])
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e)
            {
                const int key = kt + j * 8 + 2 * qq + e;
                s[j][e] = (key < kend && key <= pr0) ? s[j][e] * scale : -HY_INF;
                s[j][2 + e] = (key < kend && key <= pr1) ? s[j][2 + e] * scale : -HY_INF;
                mx0 = fmaxf(mx0, s[j][e]);
                mx1 = fmaxf(mx1, s[j][2 + e]);
            }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1)
        {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
        }
        const float c0 = mx0 == -HY_INF ? 1.f : expf(m0 - mx0), c1 = mx1 == -HY_INF ? 1.f : expf(m1 - mx1);
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e)
            {
                s[j][e] = mx0 == -HY_INF ? 0.f : expf(s[j][e] - mx0);
                s[j][2 + e] = mx1 == -HY_INF ? 0.f : expf(s[j][2 + e] - mx1);
                ls0 += s[j][e];
                ls1 += s[j][2 + e];
            }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1)
        {
            ls0 += __shfl_xor_sync(0xffffffffu, ls0, off);
            ls1 += __shfl_xor_sync(0xffffffffu, ls1, off);
        }
        l0 = l0 * c0 + ls0;
        l1 = l1 * c1 + ls1;
        m0 = mx0;
        m1 = mx1;
#pragma unroll
        for (int j = 0; j < 16; ++j)
        {
            o[j][0] *= c0; o[j][1] *= c0;
            o[j][2] *= c1; o[j][3] *= c1;
        }
        // O += P V (P 16 x 64 as A fragments, k = keys)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            const uint32_t a0 = lfa_pack(s[2 * ks][0], s[2 * ks][1]), a1 = lfa_pack(s[2 * ks][2], s[2 * ks][3]);
            const uint32_t a2 = lfa_pack(s[2 * ks + 1][0], s[2 * ks + 1][1]), a3 = lfa_pack(s[2 * ks + 1][2], s[2 * ks + 1][3]);
#pragma unroll
            for (int jj = 0; jj < 8; ++jj)
            {
                uint32_t b0, b1, b2, b3;
                lfa_ldm_x4t(b0, b1, b2, b3, &sV[ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][jj * 16 + (lane >> 4) * 8]);
                gg_mma16816(o[2 * jj], a0, a1, a2, a3, b0, b1);
                gg_mma16816(o[2 * jj + 1], a0, a1, a2, a3, b2, b3);
            }
        }
    }
    if (r0 < C) { M[(size_t) r0 * H + h] = m0; L[(size_t) r0 * H + h] = l0; }
    if (r1 < C) { M[(size_t) r1 * H + h] = m1; L[(size_t) r1 * H + h] = l1; }
#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const int cn = j * 8 + 2 * qq;
        if (r0 < C) { O[((size_t) r0 * H + h) * 128 + cn] = o[j][0]; O[((size_t) r0 * H + h) * 128 + cn + 1] = o[j][1]; }
        if (r1 < C) { O[((size_t) r1 * H + h) * 128 + cn] = o[j][2]; O[((size_t) r1 * H + h) * 128 + cn + 1] = o[j][3]; }
    }
}
// mo[t][h][d] = O / L * sigmoid(gate[t][h])
extern "C" __global__ void ling_fa_fin(const float* __restrict__ O, const float* __restrict__ L, const float* __restrict__ gate, int H,
                                       long total, float* __restrict__ mo)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long th = i / 128;
    const float l = L[th];
    mo[i] = (l > 0.f ? O[i] / l : 0.f) * hy_sigmoid(gate[th]);
}

// lg_gemm over one weight matrix without a work list: item = 128-row block blockIdx.y of M rows (no host upload / sync)
#define LG_GEMM_DENSE(NAME, T)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) lg_dense_##NAME(unsigned long long w, const half* x, float* y, int N, int K, \
                                                                      long row_bytes, int M)                                       \
    {                                                                                                                              \
        __shared__ GgWork it;                                                                                                      \
        if (threadIdx.x == 0) { it.w = w; it.row0 = blockIdx.y * 128; it.rows = min(128, M - (int) blockIdx.y * 128); }           \
        __syncthreads();                                                                                                           \
        lg_gemm_body<T>(&it - blockIdx.y, x, y, N, K, row_bytes, nullptr);                                                         \
    }
LG_GEMM_DENSE(q4_k, GT_Q4_K)
LG_GEMM_DENSE(q6_k, GT_Q6_K)
LG_GEMM_DENSE(q8_0, GT_Q8_0)

// Causal conv (kernel 4) + SiLU over T rows, parallel over (row, channel): out[t] = silu(sum_j w[j] x[t - 3 + j]), rows
// before the chunk from the tail state[3][C]; x and out distinct. ling_conv_tail then stores the last 3 inputs.
extern "C" __global__ void ling_conv_par(const float* __restrict__ x, int T, int C, const float* __restrict__ w,
                                         const float* __restrict__ state, float* __restrict__ out)
{
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) T * C) return;
    const int t = (int) (i / C), c = (int) (i % C);
    float y = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const int tt = t - 3 + j;
        const float xv = tt >= 0 ? x[(size_t) tt * C + c] : state[(size_t) (3 + tt) * C + c];
        y = fmaf(w[4 * c + j], xv, y);
    }
    out[i] = ling_silu(y);
}
extern "C" __global__ void ling_conv_tail(const float* __restrict__ x, int T, int C, float* __restrict__ state)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s[3];
#pragma unroll
    for (int j = 0; j < 3; ++j)
    {
        const int tt = T - 3 + j;
        s[j] = tt >= 0 ? x[(size_t) tt * C + c] : state[(size_t) (j + T) * C + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) state[(size_t) j * C + c] = s[j];
}

// gu [rows][2 ff] -> h f16 [rows][ff] (Ling's clamp) for the rows of the work items (blockIdx.y = item)
extern "C" __global__ void ling_swiglu_items(const GgWork* __restrict__ items, const float* __restrict__ gu, int ff, float lim,
                                             half* __restrict__ h)
{
    const GgWork it = items[blockIdx.y];
    const long n = (long) it.rows * ff;
    for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x)
    {
        const long r = it.row0 + i / ff, c = i % ff;
        h[r * ff + c] = __float2half_rn(ling_swiglu_v(gu[r * 2 * ff + c], gu[r * 2 * ff + ff + c], lim));
    }
}

// ling_fa2 (plan P3.2c refine): ling_fa with 128-query tiles (8 warps x 16 rows share every K / V tile), K / V tiles
// double-buffered by cp.async, and warps whose rows all precede a key tile skip its math. Same math / layouts / state.
// Dynamic smem: 2 stages x (64 LFA_QP + 64 LFA_VP) halves (the Q tile is staged in the same region first).
#define LFA2_STAGE (64 * LFA_QP + 64 * LFA_VP)
extern "C" __global__ void __launch_bounds__(256) ling_fa2(const half* __restrict__ q16, const half* __restrict__ kv16,
                                                           const half* __restrict__ rope16, int C, int H, int p0, int kb0, int nkb,
                                                           float scale, float* __restrict__ O, float* __restrict__ M,
                                                           float* __restrict__ L, int first)
{
    extern __shared__ __align__(16) half lfa_smem[];
    const int qt = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, qq = lane & 3;
    const int q0 = qt * 128;
    const int qmax = min(C, q0 + 128) - 1;
    const int kend = min(kb0 + nkb, p0 + qmax + 1);
    {
        half (*sQ)[LFA_QP] = (half (*)[LFA_QP]) lfa_smem;
        for (int ch = tid; ch < 128 * 24; ch += 256)
        {
            const int r = ch / 24, c = (ch % 24) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (q0 + r < C) v = *(const uint4*) (q16 + ((size_t) (q0 + r) * H + h) * 192 + c);
            *(uint4*) &sQ[r][c] = v;
        }
        __syncthreads();
    }
    uint32_t qa[12][4];
    {
        half (*sQ)[LFA_QP] = (half (*)[LFA_QP]) lfa_smem;
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) ldm_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], &sQ[warp * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
    }
    __syncthreads();
    const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
    const int wlast = p0 + min(C - 1, q0 + warp * 16 + 15);   // the warp's last query position
    float m0 = -HY_INF, m1 = -HY_INF, l0 = 0.f, l1 = 0.f;
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    if (!first)
    {
        if (r0 < C) { m0 = M[(size_t) r0 * H + h]; l0 = L[(size_t) r0 * H + h]; }
        if (r1 < C) { m1 = M[(size_t) r1 * H + h]; l1 = L[(size_t) r1 * H + h]; }
#pragma unroll
        for (int j = 0; j < 16; ++j)
        {
            const int cn = j * 8 + 2 * qq;
            if (r0 < C) { o[j][0] = O[((size_t) r0 * H + h) * 128 + cn]; o[j][1] = O[((size_t) r0 * H + h) * 128 + cn + 1]; }
            if (r1 < C) { o[j][2] = O[((size_t) r1 * H + h) * 128 + cn]; o[j][3] = O[((size_t) r1 * H + h) * 128 + cn + 1]; }
        }
    }
    const int pr0 = p0 + r0, pr1 = p0 + r1;
    auto load_kv = [&](int st, int kt) {
        half (*sK)[LFA_QP] = (half (*)[LFA_QP]) (lfa_smem + st * LFA2_STAGE);
        half (*sV)[LFA_VP] = (half (*)[LFA_VP]) (lfa_smem + st * LFA2_STAGE + 64 * LFA_QP);
        for (int ch = tid; ch < 64 * 24; ch += 256)
        {
            const int r = ch / 24, c = (ch % 24) * 8, key = kt + r;
            const bool p = key < kend;
            const half* src = !p ? kv16 : c < 128 ? kv16 + (size_t) (key - kb0) * H * 256 + h * 256 + c : rope16 + (size_t) (key - kb0) * 64 + (c - 128);
            cp_async16(&sK[r][c], src, p);
        }
        for (int ch = tid; ch < 64 * 16; ch += 256)
        {
            const int r = ch / 16, c = (ch % 16) * 8, key = kt + r;
            const bool p = key < kend;
            cp_async16(&sV[r][c], p ? kv16 + (size_t) (key - kb0) * H * 256 + h * 256 + 128 + c : kv16, p);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    int st = 0;
    if (kb0 < kend) load_kv(0, kb0);
    for (int kt = kb0; kt < kend; kt += 64)
    {
        const bool more = kt + 64 < kend;
        if (more)
        {
            load_kv(st ^ 1, kt + 64);
            asm volatile("cp.async.wait_group 1;\n" ::);
        }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        half (*sK)[LFA_QP] = (half (*)[LFA_QP]) (lfa_smem + st * LFA2_STAGE);
        half (*sV)[LFA_VP] = (half (*)[LFA_VP]) (lfa_smem + st * LFA2_STAGE + 64 * LFA_QP);
        if (kt <= wlast)   // warp-uniform: some key of the tile is visible to some row of the warp
        {
            float s[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 12; ++ks)
#pragma unroll
                for (int jj = 0; jj < 4; ++jj)
                {
                    uint32_t b0, b1, b2, b3;
                    ldm_x4(b0, b1, b2, b3, &sK[jj * 16 + (lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
                    gg_mma16816(s[2 * jj], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                    gg_mma16816(s[2 * jj + 1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
                }
            float mx0 = m0, mx1 = m1;
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    const int key = kt + j * 8 + 2 * qq + e;
                    s[j][e] = (key < kend && key <= pr0) ? s[j][e] * scale : -HY_INF;
                    s[j][2 + e] = (key < kend && key <= pr1) ? s[j][2 + e] * scale : -HY_INF;
                    mx0 = fmaxf(mx0, s[j][e]);
                    mx1 = fmaxf(mx1, s[j][2 + e]);
                }
#pragma unroll
            for (int off = 1; off < 4; off <<= 1)
            {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
            }
            const float c0 = mx0 == -HY_INF ? 1.f : expf(m0 - mx0), c1 = mx1 == -HY_INF ? 1.f : expf(m1 - mx1);
            float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    s[j][e] = mx0 == -HY_INF ? 0.f : expf(s[j][e] - mx0);
                    s[j][2 + e] = mx1 == -HY_INF ? 0.f : expf(s[j][2 + e] - mx1);
                    ls0 += s[j][e];
                    ls1 += s[j][2 + e];
                }
#pragma unroll
            for (int off = 1; off < 4; off <<= 1)
            {
                ls0 += __shfl_xor_sync(0xffffffffu, ls0, off);
                ls1 += __shfl_xor_sync(0xffffffffu, ls1, off);
            }
            l0 = l0 * c0 + ls0;
            l1 = l1 * c1 + ls1;
            m0 = mx0;
            m1 = mx1;
#pragma unroll
            for (int j = 0; j < 16; ++j)
            {
                o[j][0] *= c0; o[j][1] *= c0;
                o[j][2] *= c1; o[j][3] *= c1;
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks)
            {
                const uint32_t a0 = lfa_pack(s[2 * ks][0], s[2 * ks][1]), a1 = lfa_pack(s[2 * ks][2], s[2 * ks][3]);
                const uint32_t a2 = lfa_pack(s[2 * ks + 1][0], s[2 * ks + 1][1]), a3 = lfa_pack(s[2 * ks + 1][2], s[2 * ks + 1][3]);
#pragma unroll
                for (int jj = 0; jj < 8; ++jj)
                {
                    uint32_t b0, b1, b2, b3;
                    lfa_ldm_x4t(b0, b1, b2, b3, &sV[ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][jj * 16 + (lane >> 4) * 8]);
                    gg_mma16816(o[2 * jj], a0, a1, a2, a3, b0, b1);
                    gg_mma16816(o[2 * jj + 1], a0, a1, a2, a3, b2, b3);
                }
            }
        }
        __syncthreads();
        st ^= 1;
    }
    if (r0 < C) { M[(size_t) r0 * H + h] = m0; L[(size_t) r0 * H + h] = l0; }
    if (r1 < C) { M[(size_t) r1 * H + h] = m1; L[(size_t) r1 * H + h] = l1; }
#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const int cn = j * 8 + 2 * qq;
        if (r0 < C) { O[((size_t) r0 * H + h) * 128 + cn] = o[j][0]; O[((size_t) r0 * H + h) * 128 + cn + 1] = o[j][1]; }
        if (r1 < C) { O[((size_t) r1 * H + h) * 128 + cn] = o[j][2]; O[((size_t) r1 * H + h) * 128 + cn + 1] = o[j][3]; }
    }
}

// ling_kda_step2: ling_kda_step with the next row's inputs (q or k, v, f, beta) loaded into registers while the current
// row computes (the step is latency-bound: one row at a time per head), and the norm partials kept per warp in shared
// memory without the extra barrier. Same math and order of operations per row.
extern "C" __global__ void __launch_bounds__(256) ling_kda_step2(const float* __restrict__ q, const float* __restrict__ k,
                                                                 const float* __restrict__ v, const float* __restrict__ f,
                                                                 const float* __restrict__ beta, const float* __restrict__ A_log,
                                                                 const float* __restrict__ dt_bias, int T, int H,
                                                                 float* __restrict__ S, float* __restrict__ o)
{
    __shared__ float qn[LING_D], kn[LING_D], eg[LING_D], red[2][LING_D], part[2][8];
    const int h = blockIdx.x, tid = threadIdx.x, vv = tid & (LING_D - 1), half = tid >> 7;
    const int ld = H * LING_D;
    float* Sh = S + (size_t) h * LING_D * LING_D;
    float s[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) s[i] = Sh[(size_t) (half * 64 + i) * LING_D + vv];
    const float a = expf(A_log[h]);
    const float scale = rsqrtf((float) LING_D);
    const float db = dt_bias[h * LING_D + vv];
    // row 0's inputs
    size_t base = (size_t) h * LING_D;
    float xv = T > 0 ? (half == 0 ? q[base + vv] : k[base + vv]) : 0.f;
    float vval = T > 0 ? v[base + vv] : 0.f;
    float fv = (T > 0 && half == 0) ? f[base + vv] : 0.f;
    float bt = T > 0 ? beta[h] : 0.f;
    for (int t = 0; t < T; ++t)
    {
        base = (size_t) t * ld + (size_t) h * LING_D;
        // prefetch row t + 1
        float xn = 0.f, vn = 0.f, fn = 0.f, bn = 0.f;
        if (t + 1 < T)
        {
            const size_t nb = base + ld;
            xn = half == 0 ? q[nb + vv] : k[nb + vv];
            vn = v[nb + vv];
            if (half == 0) fn = f[nb + vv];
            bn = beta[(size_t) (t + 1) * H + h];
        }
        const float ss = hy_warp_sum(xv * xv);
        const int pb = t & 1;
        if ((tid & 31) == 0) part[pb][tid >> 5] = ss;
        __syncthreads();
        const float n0 = rsqrtf(part[pb][0] + part[pb][1] + part[pb][2] + part[pb][3] + 1e-6f);
        const float n1 = rsqrtf(part[pb][4] + part[pb][5] + part[pb][6] + part[pb][7] + 1e-6f);
        if (half == 0)
        {
            qn[vv] = xv * n0 * scale;
            eg[vv] = expf(-a * ling_softplus(fv + db));
        }
        else kn[vv] = xv * n1;
        __syncthreads();
        float kv = 0.f;
#pragma unroll
        for (int i = 0; i < 64; ++i)
        {
            const int kk = half * 64 + i;
            s[i] *= eg[kk];
            kv = fmaf(kn[kk], s[i], kv);
        }
        red[half][vv] = kv;
        __syncthreads();
        const float u = bt * (vval - (red[0][vv] + red[1][vv]));
        float ov = 0.f;
#pragma unroll
        for (int i = 0; i < 64; ++i)
        {
            const int kk = half * 64 + i;
            s[i] = fmaf(kn[kk], u, s[i]);
            ov = fmaf(qn[kk], s[i], ov);
        }
        __syncthreads();
        red[half][vv] = ov;
        __syncthreads();
        if (half == 0) o[base + vv] = red[0][vv] + red[1][vv];
        xv = xn;
        vval = vn;
        fv = fn;
        bt = bn;
    }
#pragma unroll
    for (int i = 0; i < 64; ++i) Sh[(size_t) (half * 64 + i) * LING_D + vv] = s[i];
}

// lg_gemm2 (Q4_K): lg_gemm with the weight rows' raw bytes staged in shared memory a 256-value super-block (8 k steps)
// ahead by coalesced cp.async (128 rows x 144 bytes per stage, double-buffered), the 32-value units decoded from shared
// memory. Q4_K rows are 16-byte aligned (row_bytes = 144 K / 256). Dynamic smem: sA 2 x 128 x 40, sB 2 x 128 x 40 halves,
// raw 2 x 128 x 144 bytes.
#define LG2_SMEM (2 * 128 * 40 * 2 * 2 + 2 * 128 * 144)
template <int BIAS> __device__ void lg_gemm2_q4k_body(const GgWork* __restrict__ work, const half* __restrict__ x, float* __restrict__ y,
                                                     int N, int K, long row_bytes, const int* __restrict__ gidx)
{
    constexpr int BM = 128, BN = 128, BK = 32, LD = BK + 8;
    extern __shared__ __align__(16) unsigned char lg2_smem[];
    half (*sA)[BM][LD] = (half (*)[BM][LD]) lg2_smem;
    half (*sB)[BN][LD] = (half (*)[BN][LD]) (lg2_smem + 2 * BM * LD * 2);
    unsigned char (*raw)[BN * 144] = (unsigned char (*)[BN * 144]) (lg2_smem + 4 * BM * LD * 2);
    const GgWork wk = work[blockIdx.y];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * BN;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    const bool dec = tid < 128;
    const int nsb = K / 256;
    float c[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    auto load_raw = [&](int st, int sb) {
        // 128 rows x 9 chunks of 16 bytes
        for (int ch = tid; ch < BN * 9; ch += 256)
        {
            const int r = ch / 9, cc = ch % 9;
            const bool p = n0 + r < N;
            const unsigned char* src = (const unsigned char*) wk.w + (size_t) (p ? n0 + r : 0) * row_bytes + (size_t) sb * 144 + cc * 16;
            cp_async16(&raw[st][r * 144 + cc * 16], src, p);
        }
    };
    auto load_x = [&](int b, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int ch = tid + i * 256, r = ch >> 2, cc = (ch & 3) * 8;
            const bool p = r < wk.rows;
            const int xr = p ? (gidx ? gidx[wk.row0 + r] : wk.row0 + r) : 0;
            cp_async16(&sA[b][r][cc], x + (size_t) xr * K + k0 + cc, p);
        }
    };
    auto store_w = [&](int b, int st, int ks) {
        if (!dec) return;
        int w8[8];
        float s0, s1, mm;
        lq_unit<GT_Q4_K>(&raw[st][tid * 144], ks, w8, s0, s1, mm);   // ks < 8: the unit within the staged super-block
        half2* dst = (half2*) &sB[b][tid][0];
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const float s = i < 4 ? s0 : s1;
            dst[2 * i] = __floats2half2_rn(s * (float) (signed char) (w8[i]) - mm, s * (float) (signed char) (w8[i] >> 8) - mm);
            dst[2 * i + 1] = __floats2half2_rn(s * (float) (signed char) (w8[i] >> 16) - mm, s * (float) (signed char) (w8[i] >> 24) - mm);
        }
    };
    // prologue: raw super-block 0, x step 0
    load_raw(0, 0);
    load_x(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    store_w(0, 0, 0);
    int b = 0;
    const int nk = K / BK;
    for (int kt = 0; kt < nk; ++kt)
    {
        const int sb = kt >> 3, ks = kt & 7;
        const bool more = kt + 1 < nk;
        if (more)
        {
            load_x(b ^ 1, (kt + 1) * BK);
            if (ks == 0 && sb + 1 < nsb) load_raw((sb + 1) & 1, sb + 1);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        // everything but this step's group: the current x tile is ready; the next super-block's raw bytes were issued
        // with the group of its super-block's first step and are complete by the time ks wraps (waited below)
        asm volatile("cp.async.wait_group 1;\n" ::);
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
        if (more)
        {
            const int nsb2 = (kt + 1) >> 3, nks = (kt + 1) & 7;
            if (nks == 0)
            {
                // the next super-block's raw bytes must be complete: wait for all groups
                asm volatile("cp.async.wait_group 0;\n" ::);
                __syncthreads();
            }
            store_w(b ^ 1, nsb2 & 1, nks);
        }
        __syncthreads();
        b ^= 1;
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    const int gid = lane >> 2, q = lane & 3;
    float* yw = y + (size_t) wk.row0 * N;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int r = wm + i * 16 + gid, cn = n0 + wn + j * 8 + 2 * q;
            if (cn >= N) continue;
            if (r < wk.rows) { yw[(size_t) r * N + cn] = c[i][j][0]; yw[(size_t) r * N + cn + 1] = c[i][j][1]; }
            if (r + 8 < wk.rows) { yw[(size_t) (r + 8) * N + cn] = c[i][j][2]; yw[(size_t) (r + 8) * N + cn + 1] = c[i][j][3]; }
        }
}
extern "C" __global__ void __launch_bounds__(256) lg_gemm2_q4_k(const GgWork* work, const half* x, float* y, int N, int K, long row_bytes,
                                                                const int* gidx)
{ lg_gemm2_q4k_body<0>(work, x, y, N, K, row_bytes, gidx); }

// ling_kda_step3 (EXPERIMENTAL, LING_KDA=3, not yet KL-checked): the value columns of a head are independent in the delta rule (u_v and S[:, v] only use column v), so
// a head is split over gridDim.y blocks of 32 columns (grid (H, 4)): thread = (column c < 32, key group kg < 8 of 16
// keys), 16 state values each, a shorter serial chain per row. q / k norms and the gate recomputed per block. Next row's
// inputs prefetched. Same math per (row, column); the k^T S and q^T S sums are reduced over 8 key groups (16 + 16 ...).
extern "C" __global__ void __launch_bounds__(256) ling_kda_step3(const float* __restrict__ q, const float* __restrict__ k,
                                                                 const float* __restrict__ v, const float* __restrict__ f,
                                                                 const float* __restrict__ beta, const float* __restrict__ A_log,
                                                                 const float* __restrict__ dt_bias, int T, int H,
                                                                 float* __restrict__ S, float* __restrict__ o)
{
    __shared__ float qn[LING_D], kn[LING_D], eg[LING_D], red[8][33], part[2][8];
    const int h = blockIdx.x, tid = threadIdx.x;
    const int c = tid & 31, kg = tid >> 5, col = blockIdx.y * 32 + c;
    const int ld = H * LING_D;
    float* Sh = S + (size_t) h * LING_D * LING_D;
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = Sh[(size_t) (kg * 16 + i) * LING_D + col];
    const float a = expf(A_log[h]);
    const float scale = rsqrtf((float) LING_D);
    const int nv = tid & (LING_D - 1), isk = tid >> 7;   // norm / gate lane: tid < 128 -> q[nv], else k[nv]
    const float db = dt_bias[h * LING_D + nv];
    size_t base = (size_t) h * LING_D;
    float xv = T > 0 ? (isk ? k[base + nv] : q[base + nv]) : 0.f;
    float fv = (T > 0 && !isk) ? f[base + nv] : 0.f;
    float vv = (T > 0 && kg == 0) ? v[base + col] : 0.f;
    float bt = T > 0 ? beta[h] : 0.f;
    for (int t = 0; t < T; ++t)
    {
        base = (size_t) t * ld + (size_t) h * LING_D;
        float xn = 0.f, fn = 0.f, vn = 0.f, bn = 0.f;
        if (t + 1 < T)
        {
            const size_t nb = base + ld;
            xn = isk ? k[nb + nv] : q[nb + nv];
            if (!isk) fn = f[nb + nv];
            if (kg == 0) vn = v[nb + col];
            bn = beta[(size_t) (t + 1) * H + h];
        }
        const float ss = hy_warp_sum(xv * xv);
        const int pb = t & 1;
        if ((tid & 31) == 0) part[pb][tid >> 5] = ss;
        __syncthreads();
        if (!isk)
        {
            qn[nv] = xv * rsqrtf(part[pb][0] + part[pb][1] + part[pb][2] + part[pb][3] + 1e-6f) * scale;
            eg[nv] = expf(-a * ling_softplus(fv + db));
        }
        else kn[nv] = xv * rsqrtf(part[pb][4] + part[pb][5] + part[pb][6] + part[pb][7] + 1e-6f);
        __syncthreads();
        float kv = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            const int kk = kg * 16 + i;
            s[i] *= eg[kk];
            kv = fmaf(kn[kk], s[i], kv);
        }
        red[kg][c] = kv;
        __syncthreads();
        if (kg == 0)
        {
            float tot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) tot += red[j][c];
            kv = bt * (vv - tot);
        }
        __syncthreads();
        if (kg == 0) red[0][c] = kv;   // u for column c
        __syncthreads();
        const float u = red[0][c];
        float ov = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            const int kk = kg * 16 + i;
            s[i] = fmaf(kn[kk], u, s[i]);
            ov = fmaf(qn[kk], s[i], ov);
        }
        __syncthreads();
        red[kg][c] = ov;
        __syncthreads();
        if (kg == 0)
        {
            float tot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) tot += red[j][c];
            o[base + col] = tot;
        }
        xv = xn;
        fv = fn;
        vv = vn;
        bt = bn;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) Sh[(size_t) (kg * 16 + i) * LING_D + col] = s[i];
}
