// Flash Next decode-step kernels, first (plain, correct) versions. One token per call unless noted; f32 activations.
// Semantics mirror bespoke-model::flashnext (CPU reference, validated vs the BF16 references, model LOG L-001).
#include <cuda_fp16.h>
#include <cuda_bf16.h>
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
// SD4 (g_kvv8): a streamed layer's VRAM pages hold the q8 records (slot row r at r * kvq_rec) instead of x' in fp16; the
// loads rebuild x' = fp16(code * scale) exactly as kvq_deq, so attention reads the same values (bit-identical outputs).
__constant__ int g_kvv8;
__device__ __forceinline__ void kvr8(const half* __restrict__ base, size_t row, int off, int nkv, int hd, float4& a, float4& b)
{
    const unsigned char* r = reinterpret_cast<const unsigned char*>(base) + row * kvq_rec(nkv, hd);
    const uint2 u = *reinterpret_cast<const uint2*>(r + off);
    const unsigned short sb = *reinterpret_cast<const unsigned short*>(r + (size_t) nkv * hd + (size_t) (off / KVQ_G) * 2);
    float f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const unsigned w = i < 4 ? u.x : u.y;
        f[i] = __half2float(kvq_deq((int) (signed char) ((w >> (8 * (i & 3))) & 0xff), sb));
    }
    a = make_float4(f[0], f[1], f[2], f[3]);
    b = make_float4(f[4], f[5], f[6], f[7]);
}
__device__ __forceinline__ float kvr1(const half* __restrict__ base, size_t row, int off, int nkv, int hd)
{
    const unsigned char* r = reinterpret_cast<const unsigned char*>(base) + row * kvq_rec(nkv, hd);
    const unsigned short sb = *reinterpret_cast<const unsigned short*>(r + (size_t) nkv * hd + (size_t) (off / KVQ_G) * 2);
    return __half2float(kvq_deq((int) (signed char) r[off], sb));
}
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
// KV streaming page: one indexer block of cells (Phase K; indexer_compress_ratio, checked on the host).
#define KVP 4

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu_(float x) { return x * sigm(x); }
__device__ __forceinline__ float softplus_(float x) { return x > 20.f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float ldw(const void* w, int wtype, size_t i)
{
    if (wtype == 5) __trap(); // packed 2-D weights only reach load_w8 (W0c / W0d)
    return wtype == 0 ? __half2float(((const half*) w)[i]) : __bfloat162float(((const __nv_bfloat16*) w)[i]);
}

// Deterministic block sum (fixed shuffle + shared order). All threads must call it.
__device__ float bsum(float v)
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

// ------------------------------------------------------------------------------------------------ dense f16 / bf16

// y[out] = W[out, in] · x[in] (torch layout), one warp per output row. wtype 0 f16, 1 bf16.

// KV cache in f16: 8 consecutive values -> two float4 (one 16-byte load).
__device__ __forceinline__ void kv8(const half* __restrict__ p, float4& a, float4& b)
{
    uint4 u = *(const uint4*) p;
    float2 f0 = __half22float2(*(const half2*) &u.x), f1 = __half22float2(*(const half2*) &u.y);
    float2 f2 = __half22float2(*(const half2*) &u.z), f3 = __half22float2(*(const half2*) &u.w);
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

extern "C" __global__ void gemv_rows(const void* __restrict__ w, int wtype, const float* __restrict__ x,
                                     float* __restrict__ y, int out, int in)
{
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= out) return;
    float acc = 0.f;
    for (int i = lane; i < in; i += 32) acc += ldw(w, wtype, (size_t) row * in + i) * x[i];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[row] = acc;
}

// ------------------------------------------------------------------------------------------------ EXL3 GEMV (m = 1)

__device__ __forceinline__ half decode_state(uint32_t x, int cb)
{
    if (cb == 2)
    {
        x *= 0x83DCD12Du;
        uint32_t sum = 0x6400u + (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24);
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

// y_inner[n] = sum_k xr[k] * W^[k, n], xr already rotated (H(x ∘ suh)). One block of 256 threads per 16-column tile
// column; thread p decodes trellis step p of each tile down the column. f32 accumulate, fixed reduction order.
extern "C" __global__ void exl3_gemv_plain(const uint16_t* __restrict__ trellis, const float* __restrict__ xr,
                                           float* __restrict__ y, int k, int n, int words, int ka, int half_k, int cb)
{
    __shared__ float red[256];
    int tiles_n = n / 16, nt = blockIdx.x;
    int p = threadIdx.x;
    int total = words * 16;
    int end = end_bit(p, ka, half_k) % total;
    int start = (end + total - 16) % total;
    int wi = start >> 5, wi2 = (wi + 1) % (words >> 1), sh = 48 - (start & 31);
    int cell = perm_cell(p), r = cell >> 4, c = cell & 15;
    float acc = 0.f;
    for (int kt = 0; kt < k / 16; ++kt)
    {
        const uint16_t* tp = trellis + ((size_t) kt * tiles_n + nt) * words;
        uint32_t a = (uint32_t) tp[2 * wi] | ((uint32_t) tp[2 * wi + 1] << 16);
        uint32_t b = (uint32_t) tp[2 * wi2] | ((uint32_t) tp[2 * wi2 + 1] << 16);
        uint32_t w = (uint32_t) ((((uint64_t) a << 32) | b) >> sh) & 0xffff;
        acc += __half2float(decode_state(w, cb)) * xr[kt * 16 + r];
    }
    // Reduce the 16 rows of each column: cell = r * 16 + c.
    red[cell] = acc;
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = 0.f;
        for (int rr = 0; rr < 16; ++rr) s += red[rr * 16 + threadIdx.x];
        y[nt * 16 + threadIdx.x] = s;
    }
}

// x[i] = H128(x ∘ pre)[i] (∘ post), in place over len (multiple of 128). One block of 128 threads per chunk.
extern "C" __global__ void had128(float* __restrict__ x, const half* __restrict__ pre, const half* __restrict__ post)
{
    __shared__ float s[128];
    int off = blockIdx.x * 128, t = threadIdx.x;
    float v = x[off + t];
    if (pre) v *= __half2float(pre[off + t]);
    s[t] = v;
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float a = s[t], b = s[t ^ h];
        __syncthreads();
        s[t] = (t & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    v = s[t] * 0.08838834764831845f;
    if (post) v *= __half2float(post[off + t]);
    x[off + t] = v;
}

// ------------------------------------------------------------------------------------------------ norms, HC

// Zero-centred RMSNorm per group: y = x / rms * (1 + w). One block per group.
extern "C" __global__ void __launch_bounds__(1024) rmsnorm_1p_g(const float* __restrict__ x, float* __restrict__ y, const void* __restrict__ w,
                                        int wtype, int group, float eps, int wgroups)
{
    int g = blockIdx.x;
    const float* xs = x + (size_t) g * group;
    float ss = 0.f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) ss += xs[i] * xs[i];
    ss = bsum(ss);
    float r = rsqrtf(ss / group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) y[(size_t) g * group + i] = xs[i] * r * (1.f + ldw(w, wtype, (size_t) (g % wgroups) * group + i));
}

// mixed[i] = mean_s sigmoid(up[s*h+i]) * normed[s*h+i]
extern "C" __global__ void hc_mix(const float* __restrict__ normed, const float* __restrict__ up, float* __restrict__ mixed, int h, int hc)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h) return;
    float a = 0.f;
    for (int s = 0; s < hc; ++s) a += sigm(up[s * h + i]) * normed[s * h + i];
    mixed[i] = a / hc;
}

// hs[s*h+i] += out[i] * 2 sigmoid(inj[s] / hc)
extern "C" __global__ void hc_inject(float* __restrict__ hs, const float* __restrict__ out, const float* __restrict__ inj, int h, int hc)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= h * hc) return;
    int s = idx / h, i = idx % h;
    hs[idx] += out[i] * 2.f * sigm(inj[s] / hc);
}

extern "C" __global__ void silu_div(float* __restrict__ x, int n, float div)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu_(x[i] / div);
}

extern "C" __global__ void swiglu(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ a, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = silu_(g[i]) * u[i];
}

// y[i] += s * x[i], s = scale * (gate ? sigmoid(*gate) : 1)
extern "C" __global__ void axpy_gated(float* __restrict__ y, const float* __restrict__ x, int n, float scale, const float* __restrict__ gate)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = scale * (gate ? sigm(*gate) : 1.f);
    y[i] += s * x[i];
}

extern "C" __global__ void add_inplace(float* __restrict__ y, const float* __restrict__ x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

// ------------------------------------------------------------------------------------------------ Gated DeltaNet

// Causal depthwise conv (kernel 4) over channels with a rolling state [ch, 3] (oldest first), SiLU.
extern "C" __global__ void conv4_step(const float* __restrict__ x, float* __restrict__ state, const void* __restrict__ w,
                                      int wtype, float* __restrict__ y, int ch)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float s0 = state[c * 3], s1 = state[c * 3 + 1], s2 = state[c * 3 + 2], v = x[c];
    float acc = ldw(w, wtype, c * 4) * s0 + ldw(w, wtype, c * 4 + 1) * s1 + ldw(w, wtype, c * 4 + 2) * s2 + ldw(w, wtype, c * 4 + 3) * v;
    state[c * 3] = s1; state[c * 3 + 1] = s2; state[c * 3 + 2] = v;
    y[c] = silu_(acc);
}

// conv4_step over T rows in one launch (verify; BESPOKE_GDN_ROWS, WORKPLAN N.3): the same per-row arithmetic in row order,
// x / y [T][ch]. Bit-identical to T conv4_step launches.
// raw != nullptr (verify without state writes, WORKPLAN D.S.W11 G1): the state is left as is and each row's input is
// stored to raw [T][ch] for gdn_commit; same arithmetic either way.
extern "C" __global__ void conv4_rows(const float* __restrict__ x, float* __restrict__ state, const void* __restrict__ w,
                                      int wtype, float* __restrict__ y, int ch, int T, float* __restrict__ raw)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float s0 = state[c * 3], s1 = state[c * 3 + 1], s2 = state[c * 3 + 2];
    float w0 = ldw(w, wtype, c * 4), w1 = ldw(w, wtype, c * 4 + 1), w2 = ldw(w, wtype, c * 4 + 2), w3 = ldw(w, wtype, c * 4 + 3);
    for (int t = 0; t < T; ++t)
    {
        float v = x[(size_t) t * ch + c];
        float acc = __fmaf_rn(w3, v, __fmaf_rn(w2, s2, __fmaf_rn(w1, s1, __fmul_rn(w0, s0))));
        s0 = s1; s1 = s2; s2 = v;
        y[(size_t) t * ch + c] = silu_(acc);
        if (raw) raw[(size_t) t * ch + c] = v;
    }
    if (!raw) { state[c * 3] = s0; state[c * 3 + 1] = s1; state[c * 3 + 2] = s2; }
}

// gdn_step over T rows in one launch: thread j keeps state column j (128 values) in registers across the rows, the
// per-row arithmetic is gdn_step's in the same order (bit-identical to T gdn_step launches); S read / written once.
// conv [T][ch], a / b [T][nv], z / out [T][nv * dv].
extern "C" __global__ void __launch_bounds__(128) gdn_rows(const float* __restrict__ conv, int ch, const float* __restrict__ a,
                                    const float* __restrict__ b, const float* __restrict__ z, float* __restrict__ S,
                                    const void* __restrict__ a_log, const void* __restrict__ dt_bias,
                                    const void* __restrict__ norm_w, int pwtype, float* __restrict__ out,
                                    int nk, int nv, float eps, int T, float* __restrict__ t_decay,
                                    float* __restrict__ t_kk, float* __restrict__ t_delta, int ab_stride, int z_stride,
                                    const float* __restrict__ p_decay, const float* __restrict__ p_kk,
                                    const float* __restrict__ p_delta, const int* __restrict__ p_defer_keep)
{
    // z_stride: row stride of z (D.S.W11 G2: z rows of the merged qkv / z launch, stride 10,240); 0 = nv·dv.
    // ab_stride: row stride of a / b (D.S.W11 G2: rows of the merged in_proj_ab GEMV, stride 2·nv); 0 = nv.
    const int abs_ = ab_stride > 0 ? ab_stride : nv;
    // t_decay != nullptr (verify without state writes, D.S.W11 G1): S is not written after the T verify rows; each
    // row's terms go to t_decay [T][nv], t_kk [T][nk][dk] (normalised keys), t_delta [T][nv][dv].
    // Neon #7 (deferred GDN commit): when p_defer_keep && *p_defer_keep > 0, apply the previous verify's kept rows
    // from the disjoint prev bank (p_decay, p_kk, p_delta) to st[] and store the committed S once before running T.
    const int dk = 128, dv = 128;
    __shared__ float q[128], kk[128];
    __shared__ float part_q[4], part_k[4], part_o[2][4];
    __shared__ float pkk_s[8][128];
    __shared__ float pdec_s[8];
    const int hv = blockIdx.x, j = threadIdx.x;
    const int warp = j >> 5, lane = j & 31;
    const int hk = hv / (nv / nk);
    const int kd = nk * dk;
    float* Sh = S + (size_t) hv * dk * dv;
    float st[128];
#pragma unroll
    for (int i = 0; i < dk; ++i) st[i] = Sh[i * dv + j];
    const int dkeep = p_defer_keep ? *p_defer_keep : 0;
    if (dkeep > 0)
    {
        float pe[8];
        for (int pt = 0; pt < dkeep; ++pt)
        {
            if (j == 0) pdec_s[pt] = p_decay[(size_t) pt * nv + hv];
            pe[pt] = p_delta[((size_t) pt * nv + hv) * dv + j];
            pkk_s[pt][j] = p_kk[((size_t) pt * nk + hk) * dk + j];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < dk; ++i)
        {
            float sv = st[i];
            for (int pt = 0; pt < dkeep; ++pt)
                sv = __fmaf_rn(pkk_s[pt][i], pe[pt], __fmul_rn(sv, pdec_s[pt]));
            st[i] = sv;
            Sh[i * dv + j] = sv;
        }
    }
    const float alog = ldw(a_log, pwtype, hv), dtb = ldw(dt_bias, pwtype, hv), nwj = ldw(norm_w, pwtype, j);
    const float neg_ea = -expf(alog);
    const float inv_sqrt_dk = rsqrtf((float) dk);
    const int zst = z_stride > 0 ? z_stride : nv * dv;
    for (int t = 0; t < T; ++t)
    {
        const float* cv = conv + (size_t) t * ch;
        const float qj = cv[hk * dk + j];
        const float kj = cv[kd + hk * dk + j];
        // Every float op pinned (__fmul_rn / __fmaf_rn / __fadd_rn / __fsub_rn): under --use_fast_math the compiler may
        // otherwise contract a product into a neighbouring add differently per kernel (cuda LOG L-076 / L-114).
        // Fused q/k 4-warp reduction (1 barrier instead of 8; bit-identical shuffle + 0+1+2+3 warp-sum order).
        float q2 = __fmul_rn(qj, qj), k2 = __fmul_rn(kj, kj);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            q2 += __shfl_xor_sync(0xffffffff, q2, o);
            k2 += __shfl_xor_sync(0xffffffff, k2, o);
        }
        if (lane == 0) { part_q[warp] = q2; part_k[warp] = k2; }
        __syncthreads();
        float qn = ((part_q[0] + part_q[1]) + part_q[2]) + part_q[3];
        float kn = ((part_k[0] + part_k[1]) + part_k[2]) + part_k[3];
        float qs = __fmul_rn(rsqrtf(__fadd_rn(qn, 1e-6f)), inv_sqrt_dk), ks = rsqrtf(__fadd_rn(kn, 1e-6f));
        q[j] = __fmul_rn(qj, qs);
        kk[j] = __fmul_rn(kj, ks);
        __syncthreads();
        float v = cv[2 * kd + hv * dv + j];
        float beta = sigm(b[(size_t) t * abs_ + hv]);
        float g = __fmul_rn(neg_ea, softplus_(__fadd_rn(a[(size_t) t * abs_ + hv], dtb)));
        float decay = expf(g);
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < dk; ++i) { float sv = __fmul_rn(st[i], decay); st[i] = sv; mem = __fmaf_rn(sv, kk[i], mem); }
        float delta = __fmul_rn(__fsub_rn(v, mem), beta);
        if (t_decay)
        {
            if (j == 0) t_decay[(size_t) t * nv + hv] = decay;
            if (hv % (nv / nk) == 0) t_kk[((size_t) t * nk + hk) * dk + j] = kk[j];
            t_delta[((size_t) t * nv + hv) * dv + j] = delta;
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < dk; ++i) { float sv = __fmaf_rn(kk[i], delta, st[i]); st[i] = sv; o = __fmaf_rn(sv, q[i], o); }
        float o2 = __fmul_rn(o, o);
#pragma unroll
        for (int oo = 16; oo > 0; oo >>= 1) o2 += __shfl_xor_sync(0xffffffff, o2, oo);
        float* po = part_o[t & 1];
        if (lane == 0) po[warp] = o2;
        __syncthreads();  // also fences q[]/kk[] reads before next row writes them after barrier #1
        float ss = ((po[0] + po[1]) + po[2]) + po[3];
        float r = rsqrtf(__fadd_rn(ss / dv, eps));
        out[(size_t) t * nv * dv + hv * dv + j] = __fmul_rn(__fmul_rn(__fmul_rn(o, r), nwj), sigm(z[(size_t) t * zst + hv * dv + j]));
    }
    if (!t_decay)
    {
#pragma unroll
        for (int i = 0; i < dk; ++i) Sh[i * dv + j] = st[i];
    }
}

// Commit of a verify (D.S.W11 G1 / neon #7): every GDN layer's S and/or conv state advanced by the first `keep` verify
// rows, from the terms gdn_rows / conv4_rows recorded. mode: 0 = S + conv, 1 = conv only (S deferred into next
// gdn_rows), 2 = S only (gdn_settle flush). Grid (nv, layers), 128 threads.
extern "C" __global__ void __launch_bounds__(128) gdn_commit(const unsigned long long* __restrict__ sp,
                                    const unsigned long long* __restrict__ cp, const float* __restrict__ t_decay,
                                    const float* __restrict__ t_kk, const float* __restrict__ t_delta,
                                    const float* __restrict__ t_raw, int nk, int nv, int ch, int cap, int keep, int mode)
{
    const int dk = 128, dv = 128;
    int hv = blockIdx.x, l = blockIdx.y, j = threadIdx.x;
    if (mode != 1)
    {
        int hk = hv / (nv / nk);
        const float* dec = t_decay + (size_t) l * cap * nv;
        const float* kk = t_kk + (size_t) l * cap * nk * dk;
        const float* del = t_delta + (size_t) l * cap * nv * dv;
        float* Sh = reinterpret_cast<float*>(sp[l]) + (size_t) hv * dk * dv;
        float d[8], e[8];
        for (int t = 0; t < keep; ++t) { d[t] = dec[(size_t) t * nv + hv]; e[t] = del[((size_t) t * nv + hv) * dv + j]; }
        for (int i = 0; i < dk; ++i)
        {
            float s = Sh[i * dv + j];
            for (int t = 0; t < keep; ++t) s = __fmaf_rn(kk[((size_t) t * nk + hk) * dk + i], e[t], __fmul_rn(s, d[t]));
            Sh[i * dv + j] = s;
        }
    }
    if (mode != 2)
    {
        // Conv state: the last 3 of [s0, s1, s2, raw_0 .. raw_{keep-1}], channels strided over the layer's blocks.
        float* cs = reinterpret_cast<float*>(cp[l]);
        const float* raw = t_raw + (size_t) l * cap * ch;
        for (int c = hv * 128 + j; c < ch; c += nv * 128)
        {
            float w[11];
            w[0] = cs[c * 3]; w[1] = cs[c * 3 + 1]; w[2] = cs[c * 3 + 2];
            for (int t = 0; t < keep; ++t) w[3 + t] = raw[(size_t) t * ch + c];
            cs[c * 3] = w[keep]; cs[c * 3 + 1] = w[keep + 1]; cs[c * 3 + 2] = w[keep + 2];
        }
    }
}

// One block per value head (128 threads = value dims). conv: [q (nk*dk) | k (nk*dk) | v (nv*dv)] after conv+SiLU.
// S: [nv, dk, dv]. Writes the gated-normed output (sigmoid gate z) into out [nv*dv].
extern "C" __global__ void gdn_step(const float* __restrict__ conv, const float* __restrict__ a, const float* __restrict__ b,
                                    const float* __restrict__ z, float* __restrict__ S,
                                    const void* __restrict__ a_log, const void* __restrict__ dt_bias,
                                    const void* __restrict__ norm_w, int pwtype, float* __restrict__ out,
                                    int nk, int nv, float eps)
{
    const int dk = 128, dv = 128;
    __shared__ float q[128], kk[128];
    int hv = blockIdx.x, j = threadIdx.x;
    int hk = hv / (nv / nk);
    int kd = nk * dk;
    q[j] = conv[hk * dk + j];
    kk[j] = conv[kd + hk * dk + j];
    __syncthreads();
    float qn = bsum(q[j] * q[j]), kn = bsum(kk[j] * kk[j]);
    float qs = rsqrtf(qn + 1e-6f) * rsqrtf((float) dk), ks = rsqrtf(kn + 1e-6f);
    __syncthreads();
    q[j] *= qs; kk[j] *= ks;
    __syncthreads();
    float v = conv[2 * kd + hv * dv + j];
    float beta = sigm(b[hv]);
    float g = -expf(ldw(a_log, pwtype, hv)) * softplus_(a[hv] + ldw(dt_bias, pwtype, hv));
    float decay = expf(g);
    float* Sh = S + (size_t) hv * dk * dv;
    float mem = 0.f;
    for (int i = 0; i < dk; ++i) { float sv = Sh[i * dv + j] * decay; Sh[i * dv + j] = sv; mem += sv * kk[i]; }
    float delta = (v - mem) * beta;
    float o = 0.f;
    for (int i = 0; i < dk; ++i) { float sv = Sh[i * dv + j] + kk[i] * delta; Sh[i * dv + j] = sv; o += sv * q[i]; }
    // Gated RMSNorm over the head (plain weight), sigmoid(z).
    float ss = bsum(o * o);
    float r = rsqrtf(ss / dv + eps);
    out[hv * dv + j] = o * r * ldw(norm_w, pwtype, j) * sigm(z[hv * dv + j]);
}

// ------------------------------------------------------------------------------------------------ attention + QSA

// q_raw [nh, 2*hd] (q | gate per head) -> q [nh, hd] (normed + RoPE), gate [nh, hd]; k_raw [nkv, hd] -> normed +
// RoPE, written into the KV cache at `pos`. v likewise (copied). One block per head (q heads, then kv heads), hd threads.
__device__ __forceinline__ void attn_prep_body(const float* __restrict__ q_raw, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                                     const void* __restrict__ qn_w, const void* __restrict__ kn_w, int wtype,
                                     float* __restrict__ q, float* __restrict__ gate, half* __restrict__ kcache, half* __restrict__ vcache,
                                     int nh, int nkv, int hd, int rot, const int* __restrict__ prm, float theta, float eps,
                                     const int* __restrict__ kvpt, half* __restrict__ hk, half* __restrict__ hv)
{
    extern __shared__ float sp[];
    const int pos = prm[0];
    int hblk = blockIdx.x, d = threadIdx.x;
    bool is_q = hblk < nh;
    int hh = is_q ? hblk : hblk - nh;
    float x = is_q ? q_raw[hh * 2 * hd + d] : k_raw[hh * hd + d];
    float ss = bsum(x * x);
    float r = rsqrtf(ss / hd + eps);
    x = x * r * (1.f + ldw(is_q ? qn_w : kn_w, wtype, d));
    sp[d] = x;
    __syncthreads();
    int half_r = rot / 2;
    if (d < rot)
    {
        int i = d < half_r ? d : d - half_r;
        double inv = 1.0 / pow((double) theta, (double) (2 * i) / rot);
        double ang = pos * inv;
        float sn, cs;
        rope_sc(ang, i, rot, theta, sn, cs);
        x = d < half_r ? sp[d] * cs - sp[d + half_r] * sn : sp[d] * cs + sp[d - half_r] * sn;
    }
    if (is_q) { q[hh * hd + d] = x; gate[hh * hd + d] = q_raw[hh * 2 * hd + hd + d]; }
    else
    {
        half kx = __float2half(x), vx = __float2half(v_raw[hh * hd + d]);
        size_t row = pos;
        int ck = 0, cv = 0;
        unsigned short sk = 0, sv = 0;
        if (g_kvq8)
        {
            // q8 KV: quantize the f32 values (this block = one KV head, hd threads), store x' (Strata kv_append_q8).
            __shared__ float qred[16];
            ck = kvq_quant(x, d, qred, &sk);
            cv = kvq_quant(v_raw[hh * hd + d], d, qred, &sv);
            kx = kvq_deq(ck, sk);
            vx = kvq_deq(cv, sv);
        }
        if (kvpt)
        {
            // KV streaming (Phase K): the host copy always (identity layout; q8: the cell's record), the VRAM slot only
            // if the block is resident.
            if (g_kvq8)
            {
                const size_t rec = kvq_rec(nkv, hd);
                unsigned char* rk = reinterpret_cast<unsigned char*>(hk) + (size_t) pos * rec;
                unsigned char* rv = reinterpret_cast<unsigned char*>(hv) + (size_t) pos * rec;
                rk[hh * hd + d] = (unsigned char) (signed char) ck;
                rv[hh * hd + d] = (unsigned char) (signed char) cv;
                if ((d & (KVQ_G - 1)) == 0)
                {
                    const size_t so = (size_t) nkv * hd + (size_t) (hh * (hd / KVQ_G) + d / KVQ_G) * 2;
                    *reinterpret_cast<unsigned short*>(rk + so) = sk;
                    *reinterpret_cast<unsigned short*>(rv + so) = sv;
                }
            }
            else
            {
                const size_t hi = ((size_t) pos * nkv + hh) * hd + d;
                hk[hi] = kx;
                hv[hi] = vx;
            }
            const int sl = kvpt[pos / KVP];
            if (sl < 0) return;
            row = (size_t) sl * KVP + pos % KVP;
        }
        if (g_kvv8)
        {
            // SD4: the slot holds the cell's record, as the host copy does
            const size_t rec = kvq_rec(nkv, hd);
            unsigned char* rk = reinterpret_cast<unsigned char*>(kcache) + row * rec;
            unsigned char* rv = reinterpret_cast<unsigned char*>(vcache) + row * rec;
            rk[hh * hd + d] = (unsigned char) (signed char) ck;
            rv[hh * hd + d] = (unsigned char) (signed char) cv;
            if ((d & (KVQ_G - 1)) == 0)
            {
                const size_t so = (size_t) nkv * hd + (size_t) (hh * (hd / KVQ_G) + d / KVQ_G) * 2;
                *reinterpret_cast<unsigned short*>(rk + so) = sk;
                *reinterpret_cast<unsigned short*>(rv + so) = sv;
            }
            return;
        }
        kcache[(row * nkv + hh) * hd + d] = kx;
        vcache[(row * nkv + hh) * hd + d] = vx;
    }
}
extern "C" __global__ void attn_prep(const float* __restrict__ q_raw, const float* __restrict__ k_raw, const float* __restrict__ v_raw, const void* __restrict__ qn_w, const void* __restrict__ kn_w, int wtype, float* __restrict__ q, float* __restrict__ gate, half* __restrict__ kcache, half* __restrict__ vcache, int nh, int nkv, int hd, int rot, const int* __restrict__ prm, float theta, float eps,
                                     const int* __restrict__ kvpt, half* __restrict__ hk, half* __restrict__ hv)
{ attn_prep_body(q_raw, k_raw, v_raw, qn_w, kn_w, wtype, q, gate, kcache, vcache, nh, nkv, hd, rot, prm, theta, eps, kvpt, hk, hv); }
// Verify rows (cuda LOG L-083): the decode kernel once per row in one launch, row = the extra grid dimension; each
// row's pointers offset by its stride, its scalars at prm + 8 * row. Same arithmetic per row as the decode kernel.
extern "C" __global__ void attn_prep_r(const float* __restrict__ q_raw, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                                       const void* __restrict__ qn_w, const void* __restrict__ kn_w, int wtype,
                                       float* __restrict__ q, float* __restrict__ gate, half* __restrict__ kcache, half* __restrict__ vcache,
                                       int nh, int nkv, int hd, int rot, const int* __restrict__ prm, float theta, float eps,
                                       const int* __restrict__ kvpt, half* __restrict__ hk, half* __restrict__ hv)
{
    int r = blockIdx.y;
    attn_prep_body(q_raw + (size_t) r * nh * 2 * hd, k_raw + (size_t) r * nkv * hd, v_raw + (size_t) r * nkv * hd, qn_w, kn_w, wtype,
                   q + (size_t) r * nh * hd, gate + (size_t) r * nh * hd, kcache, vcache, nh, nkv, hd, rot, prm + 8 * r, theta, eps,
                   kvpt, hk, hv);
}

// Attention for one query over `n_sel` selected positions (sel == null: positions 0..n_sel-1). One block per q head,
// 256 threads = head dims. Two passes over the keys (max, then exp-sum and value accumulate); f32.
extern "C" __global__ void attn_decode(const float* __restrict__ q, const float* __restrict__ gate,
                                       const half* __restrict__ kcache, const half* __restrict__ vcache,
                                       const int* __restrict__ sel, int n_sel, float* __restrict__ out,
                                       float* __restrict__ scores, int nh, int nkv, int hd, float scale)
{
    int hh = blockIdx.x, d = threadIdx.x, kh = hh / (nh / nkv);
    float qd = q[hh * hd + d];
    float* sc = scores + (size_t) hh * n_sel;
    float mx = -FLT_MAX;
    for (int t = 0; t < n_sel; ++t)
    {
        int j = sel ? sel[t] : t;
        float dot = bsum(qd * __half2float(kcache[((size_t) j * nkv + kh) * hd + d])) * scale;
        if (d == 0) sc[t] = dot;
        mx = fmaxf(mx, dot);
    }
    __syncthreads();
    float z = 0.f, acc = 0.f;
    for (int t = 0; t < n_sel; ++t)
    {
        int j = sel ? sel[t] : t;
        float w = expf(sc[t] - mx);
        z += w;
        acc += w * __half2float(vcache[((size_t) j * nkv + kh) * hd + d]);
    }
    out[hh * hd + d] = acc / z * sigm(gate[hh * hd + d]);
}

// QSA indexer, one query at position `pos`. qk_raw: [ih*ihd | ihd] (queries, raw key). Appends the raw key to
// raw_keys[pos]; when a 4-token block completes, writes its pooled, normed, RoPE'd key to block_keys[b].
// Then scores all complete blocks: score_b = sum_h relu(q_h · K_b) / sqrt(ihd). One block of ihd threads.
extern "C" __global__ void qsa_index(const float* __restrict__ qk_raw, float* __restrict__ raw_keys, float* __restrict__ block_keys,
                                     const void* __restrict__ qn_w, const void* __restrict__ kn_w, int wtype,
                                     float* __restrict__ q_out, int ih, int ihd, int ratio, int rot, const int* __restrict__ prm, float theta, float eps)
{
    const int pos = prm[0];
    extern __shared__ float s[];  // [ih * ihd] queries, then [ihd] scratch
    float* qs = s;
    float* tmp = s + ih * ihd;
    int d = threadIdx.x, half_r = rot / 2;
    raw_keys[(size_t) pos * ihd + d] = qk_raw[ih * ihd + d];
    for (int hh = 0; hh < ih; ++hh)
    {
        float x = qk_raw[hh * ihd + d];
        float r = rsqrtf(bsum(x * x) / ihd + eps);
        tmp[d] = x * r * (1.f + ldw(qn_w, wtype, d));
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
        __syncthreads();
        qs[hh * ihd + d] = v;
    }
    __syncthreads();
    if ((pos + 1) % ratio == 0)
    {
        int b = pos / ratio;
        float m = 0.f;
        for (int t = b * ratio; t < (b + 1) * ratio; ++t) m += raw_keys[(size_t) t * ihd + d];
        m /= ratio;
        float r = rsqrtf(bsum(m * m) / ihd + eps);
        tmp[d] = m * r * (1.f + ldw(kn_w, wtype, d));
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
        __syncthreads();
    }
    for (int hh = 0; hh < ih; ++hh) q_out[hh * ihd + d] = qs[hh * ihd + d];
}

// Select the top `k` of n block scores (ties: lower index first) by binary search on the threshold, then emit the
// token positions of the selected blocks in ascending order plus the tail [complete*ratio, pos]. One block, 1024 thr.
extern "C" __global__ void qsa_select(const float* __restrict__ scores, const int* __restrict__ prm, int k, int ratio,
                                      int* __restrict__ sel, int* __restrict__ n_sel)
{
    const int pos = prm[0], n = prm[3];
    __shared__ int cnt;
    __shared__ unsigned lo_s, hi_s;
    // Order-preserving map of floats to uints.
    auto key = [](float f) { unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); };
    if (threadIdx.x == 0) { lo_s = 0; hi_s = 0xffffffffu; }
    __syncthreads();
    // Largest threshold T with count(key >= T) >= k.
    for (int it = 0; it < 33 && k < n; ++it)
    {
        unsigned lo = lo_s, hi = hi_s;
        if (lo >= hi) break;
        unsigned mid = lo + (unsigned) (((unsigned long long) hi - lo + 1) / 2);  // 64-bit: hi - lo + 1 overflows at the start
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        int c = 0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) c += key(scores[i]) >= mid;
        atomicAdd(&cnt, c);
        __syncthreads();
        if (threadIdx.x == 0) { if (cnt >= k) lo_s = mid; else hi_s = mid - 1; }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        unsigned T = k < n ? lo_s : 0;
        int above = 0;
        if (k < n) for (int i = 0; i < n; ++i) above += key(scores[i]) > T;
        int ties_left = k - above, m = 0;
        for (int b = 0; b < n; ++b)
        {
            unsigned kb = key(scores[b]);
            bool take = k >= n || kb > T || (kb == T && ties_left-- > 0);
            if (take) for (int t = b * ratio; t < (b + 1) * ratio; ++t) sel[m++] = t;
        }
        for (int t = n * ratio; t <= pos; ++t) sel[m++] = t;
        *n_sel = m;
    }
}

// ------------------------------------------------------------------------------------------------ MoE routing

// Softmax over n logits, top-k (ties: lower index), renormalized weights. One block of 512 threads (n <= 512):
// k rounds of a block-wide (value, index) argmax.
extern "C" __global__ void route_topk(const float* __restrict__ logits, int n, int k, int* __restrict__ idx, float* __restrict__ wts, int ld)
{
    // Row blockIdx.x (multi-row MoE); single-token callers launch one block. ld: logits row stride (0 = n).
    logits += (size_t) blockIdx.x * (ld > 0 ? ld : n);
    idx += blockIdx.x * k;
    wts += blockIdx.x * k;
    __shared__ float rv[32];
    __shared__ int ri[32];
    __shared__ float sel_w[64];
    __shared__ int sel_i[64];
    int t = threadIdx.x, lane = t & 31, w = t >> 5, nw = blockDim.x >> 5;
    float v = t < n ? logits[t] : -FLT_MAX;
    // max
    float m = v;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) rv[w] = m;
    __syncthreads();
    float mx = -FLT_MAX;
    for (int i = 0; i < nw; ++i) mx = fmaxf(mx, rv[i]);
    __syncthreads();
    float e = t < n ? expf(v - mx) : 0.f;
    float z = bsum(e);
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
        __syncthreads();
    }
    if (t == 0)
    {
        float tot = 0.f;
        for (int j = 0; j < k; ++j) tot += sel_w[j];
        for (int j = 0; j < k; ++j) { idx[j] = sel_i[j]; wts[j] = sel_w[j] / tot; }
    }
}

// ------------------------------------------------------------------------------------------------ PLE

// Gate + value for 4 streams, then normed copy. keyn [hc*h] (already normed), qn [hc*h] (normed hidden), value [h].
// gv[s*h+i] = sigmoid(sqrt|g_s| sign g_s) * value[i], g_s = keyn_s·qn_s / sqrt(h). One block per stream.
extern "C" __global__ void ple_gate(const float* __restrict__ keyn, const float* __restrict__ qn, const float* __restrict__ value,
                                    float* __restrict__ gv, int h)
{
    int st = blockIdx.x;
    float acc = 0.f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) acc += keyn[st * h + i] * qn[st * h + i];
    float g = bsum(acc) / sqrtf((float) h);
    g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f));
    float sg = sigm(g);
    for (int i = threadIdx.x; i < h; i += blockDim.x) gv[st * h + i] = sg * value[i];
}

// Dilated causal depthwise conv over gv_normed with a rolling history [ch, (k-1)*dil] (oldest first), SiLU,
// added to gv: out = gv + silu(conv). k = 4, dil = 3.
extern "C" __global__ void ple_conv(const float* __restrict__ gvn, const float* __restrict__ gv, float* __restrict__ hist,
                                    const void* __restrict__ w, int wtype, float* __restrict__ out, int ch)
{
    const int K = 4, DIL = 3, HL = (K - 1) * DIL;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float* hs = hist + (size_t) c * HL;
    float x = gvn[c];
    // taps j = 0..3 at back = (3-j)*3: history index HL - back for back > 0.
    float acc = ldw(w, wtype, c * K + 3) * x;
    for (int j = 0; j < K - 1; ++j) acc += ldw(w, wtype, c * K + j) * hs[HL - (K - 1 - j) * DIL];
    for (int i = 0; i < HL - 1; ++i) hs[i] = hs[i + 1];
    hs[HL - 1] = x;
    out[c] = gv[c] + silu_(acc);
}

// ple_conv with the history read as [hist, rows[0 .. r)] (verify row r without history writes, D.S.W11 G1; row r's
// input stored to rows[r]) or, with rows == nullptr, written as ple_conv does (plain decode while the commit path is on).
// One kernel and pinned arithmetic for both, so verify and plain decode agree bit for bit.
extern "C" __global__ void ple_conv_v(const float* __restrict__ gvn, const float* __restrict__ gv, float* __restrict__ hist,
                                      float* __restrict__ rows, int r, const void* __restrict__ w, int wtype,
                                      float* __restrict__ out, int ch)
{
    const int K = 4, DIL = 3, HL = (K - 1) * DIL;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float* hs = hist + (size_t) c * HL;
    float x = gvn[c];
    // The same expressions as ple_conv (not pinned ops): the batch gate (L-117) showed the pinned version rounding
    // differently from ple_conv, so plain decode with the commit path on diverged from the default build.
    float acc = ldw(w, wtype, c * K + 3) * x;
    for (int j = 0; j < K - 1; ++j)
    {
        int back = (K - 1 - j) * DIL;
        float hv = (rows && back <= r) ? rows[(size_t) (r - back) * ch + c] : hs[HL - back + (rows ? r : 0)];
        acc += ldw(w, wtype, c * K + j) * hv;
    }
    if (rows) rows[(size_t) r * ch + c] = x;
    else { for (int i = 0; i < HL - 1; ++i) hs[i] = hs[i + 1]; hs[HL - 1] = x; }
    out[c] = gv[c] + silu_(acc);
}

// cuda L-183: ple_gate for the t rows of a verify in one launch (grid (hc, t)); row r's keyn / qn / gv at r * hc * h,
// its value at r * h. The same arithmetic as ple_gate per row.
extern "C" __global__ void ple_gate_rows(const float* __restrict__ keyn, const float* __restrict__ qn, const float* __restrict__ value,
                                         float* __restrict__ gv, int h)
{
    const size_t r = blockIdx.y, hc = gridDim.x;
    keyn += r * hc * h;
    qn += r * hc * h;
    value += r * h;
    gv += r * hc * h;
    int st = blockIdx.x;
    float acc = 0.f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) acc += keyn[st * h + i] * qn[st * h + i];
    float g = bsum(acc) / sqrtf((float) h);
    g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f));
    float sg = sigm(g);
    for (int i = threadIdx.x; i < h; i += blockDim.x) gv[st * h + i] = sg * value[i];
}

// cuda L-183: ple_conv_v for all t verify rows in one launch: row r's taps reach back into this window's earlier rows'
// inputs (gvn rows r - back, which ple_conv_v read from `rows` after earlier launches stored them) or the committed
// history; the same expressions in the same order, rows[r] stored as before.
extern "C" __global__ void ple_conv_rows(const float* __restrict__ gvn, const float* __restrict__ gv, const float* __restrict__ hist,
                                         float* __restrict__ rows, int t, const void* __restrict__ w, int wtype,
                                         float* __restrict__ out, int ch)
{
    const int K = 4, DIL = 3, HL = (K - 1) * DIL;
    long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) t * ch) return;
    const int r = (int) (i / ch), c = (int) (i % ch);
    const float* hs = hist + (size_t) c * HL;
    float x = gvn[(size_t) r * ch + c];
    float acc = ldw(w, wtype, c * K + 3) * x;
    for (int j = 0; j < K - 1; ++j)
    {
        int back = (K - 1 - j) * DIL;
        float hv = back <= r ? gvn[(size_t) (r - back) * ch + c] : hs[HL - back + r];
        acc += ldw(w, wtype, c * K + j) * hv;
    }
    rows[(size_t) r * ch + c] = x;
    out[(size_t) r * ch + c] = gv[(size_t) r * ch + c] + silu_(acc);
}

// The PLE history advanced by the first `keep` verify rows: the last HL of [hist, rows[0 .. keep)].
extern "C" __global__ void ple_commit(float* __restrict__ hist, const float* __restrict__ rows, int ch, int keep)
{
    const int HL = 9;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float* hs = hist + (size_t) c * HL;
    float w[HL + 8];
    for (int i = 0; i < HL; ++i) w[i] = hs[i];
    for (int t = 0; t < keep; ++t) w[HL + t] = rows[(size_t) t * ch + c];
    for (int i = 0; i < HL; ++i) hs[i] = w[keep + i];
}

// ------------------------------------------------------------------------------------------------ batched EXL3 (MoE)

// One EXL3 linear, addressed by raw device pointers (VRAM or device-mapped pinned host memory).
struct Exl3Desc
{
    const uint16_t* trellis;
    const half* suh;
    const half* svh;
    int k, n, words, ka, half_k, cb;
    int phase;  // MoE overlap: 0 = ready now, 1 = being staged (see moe_build_desc)
    int pad_;
};

// xr[j, :] = H128(x_j ∘ suh_j), x_j = x + j * x_stride (x_stride 0: shared input). grid (k/128, count), 128 thr.
extern "C" __global__ void batch_rot_in(const Exl3Desc* __restrict__ desc, const float* __restrict__ x, int x_stride,
                                        float* __restrict__ xr, int xr_stride, int phase, int xdiv)
{
    __shared__ float s[128];
    int j = blockIdx.y, t = threadIdx.x, off = blockIdx.x * 128;
    const Exl3Desc d = desc[j];
    if (off >= d.k || (phase >= 0 && d.phase != phase)) return;
    s[t] = x[(size_t) (j / xdiv) * x_stride + off + t] * __half2float(d.suh[off + t]);
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float a = s[t], b = s[t ^ h];
        __syncthreads();
        s[t] = (t & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    xr[(size_t) j * xr_stride + off + t] = s[t] * 0.08838834764831845f;
}

// part[j, split, n] = sum over this split's k-tiles of xr_j · Ŵ_j. grid (n/16, count, splits), 256 threads.
extern "C" __global__ void batch_gemv(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                      float* __restrict__ part, int part_stride, int splits)
{
    __shared__ float red[256];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z, p = threadIdx.x;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    int total = d.words * 16;
    int end = end_bit(p, d.ka, d.half_k) % total;
    int start = (end + total - 16) % total;
    int wi = start >> 5, wi2 = (wi + 1) % (d.words >> 1), sh = 48 - (start & 31);
    int cell = perm_cell(p), r = cell >> 4, c = cell & 15;
    const float* xj = xr + (size_t) j * xr_stride;
    float acc = 0.f;
    for (int kt = kt0; kt < kt1; ++kt)
    {
        const uint16_t* tp = d.trellis + ((size_t) kt * tiles_n + nt) * d.words;
        uint32_t a = (uint32_t) tp[2 * wi] | ((uint32_t) tp[2 * wi + 1] << 16);
        uint32_t b = (uint32_t) tp[2 * wi2] | ((uint32_t) tp[2 * wi2 + 1] << 16);
        uint32_t w = (uint32_t) ((((uint64_t) a << 32) | b) >> sh) & 0xffff;
        acc += __half2float(decode_state(w, d.cb)) * xj[kt * 16 + r];
    }
    red[cell] = acc;
    __syncthreads();
    if (p < 16)
    {
        float s = 0.f;
        for (int rr = 0; rr < 16; ++rr) s += red[rr * 16 + p];
        part[((size_t) j * splits + split) * part_stride + nt * 16 + p] = s;
    }
}

// y[j, :] = H128(sum_split part[j, split, :]) ∘ svh_j (splits summed in order). grid (n/128, count), 128 threads.
extern "C" __global__ void batch_rot_out(const Exl3Desc* __restrict__ desc, const float* __restrict__ part, int part_stride,
                                         int splits, float* __restrict__ y, int y_stride, int phase)
{
    __shared__ float s[128];
    int j = blockIdx.y, t = threadIdx.x, off = blockIdx.x * 128;
    const Exl3Desc d = desc[j];
    if (off >= d.n || (phase >= 0 && d.phase != phase)) return;
    float v = 0.f;
    for (int sp = 0; sp < splits; ++sp) v += part[((size_t) j * splits + sp) * part_stride + off + t];
    s[t] = v;
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float a = s[t], b = s[t ^ h];
        __syncthreads();
        s[t] = (t & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    y[(size_t) j * y_stride + off + t] = s[t] * 0.08838834764831845f * __half2float(d.svh[off + t]);
}

// a[e, i] = silu(y[e, i]) * y[e + ne, i] for gate rows 0..ne-1 and up rows ne..2ne-1.
extern "C" __global__ void moe_swiglu(const float* __restrict__ y, float* __restrict__ a, int ne, int n,
                                      const Exl3Desc* __restrict__ desc, int phase)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ne * n) return;
    int e = idx / n, i = idx % n;
    if (phase >= 0 && desc[e].phase != phase) return;
    a[idx] = silu_(y[(size_t) e * n + i]) * y[(size_t) (e + ne) * n + i];
}

// out[i] = sum_{e<nr} w[e] * y[e, i] + sigmoid(*shared_gate) * y[nr, i]  (fixed order).
extern "C" __global__ void moe_combine(const float* __restrict__ y, const float* __restrict__ w, const float* __restrict__ shared_gate,
                                       float* __restrict__ out, int nr, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.f;
    for (int e = 0; e < nr; ++e) acc += w[e] * y[(size_t) e * n + i];
    out[i] = acc + sigm(*shared_gate) * y[(size_t) nr * n + i];
}

// ------------------------------------------------------------------------------------------------ batched EXL3 GEMV v2

// part[j, split, n] for one tensor j, one 16-column tile column nt, k-tiles of this split. 4 warps per block; each
// warp takes k-tiles round-robin. A warp loads the tile's u32 words once (coalesced, lanes hold words lane and
// lane+32), resolves each step's 16-bit window by shuffles, and decodes steps lane*8 .. lane*8+7, which by the
// tensor-core permutation are rows {r0, r0+1, r0+8, r0+9} of columns c0 = lane/4 and c0+8. Fixed-order reductions.
extern "C" __global__ void batch_gemv2(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                       float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];  // this split's slice of xr_j
    __shared__ float red[4][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const float* xj = xr + (size_t) j * xr_stride;
    for (int i = threadIdx.x; i < (kt1 - kt0) * 16; i += blockDim.x) sx[i] = xj[kt0 * 16 + i];
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    int r0 = (lane & 3) * 2;
    // The 8 steps' windows are at the same place in every tile: resolve them once.
    int wa[8], wb[8], sh[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int end = end_bit(lane * 8 + i, d.ka, d.half_k) % total;
        int start = (end + total - 16) % total;
        wa[i] = start >> 5;
        wb[i] = (wa[i] + 1) % nwords;
        sh[i] = 48 - (start & 31);
    }
    float acc0 = 0.f, acc1 = 0.f;  // columns c0 and c0 + 8
    for (int kt = kt0 + warp; kt < kt1; kt += 4)
    {
        const uint32_t* tp = (const uint32_t*) (d.trellis + ((size_t) kt * tiles_n + nt) * d.words);
        // u16 pairs viewed little-endian: stream word i = lo | hi << 16 = the u32 load itself.
        uint32_t w0 = lane < nwords ? tp[lane] : 0u;
        uint32_t w1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        const float* xs = sx + (kt - kt0) * 16;
        float x0 = xs[r0], x1 = xs[r0 + 1], x2 = xs[r0 + 8], x3 = xs[r0 + 9];
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wa[i] & 31), a1 = __shfl_sync(0xffffffff, w1, wa[i] & 31);
            uint32_t b0 = __shfl_sync(0xffffffff, w0, wb[i] & 31), b1 = __shfl_sync(0xffffffff, w1, wb[i] & 31);
            uint32_t a = wa[i] >= 32 ? a1 : a0, b = wb[i] >= 32 ? b1 : b0;
            uint32_t win = (uint32_t) ((((uint64_t) a << 32) | b) >> sh[i]) & 0xffff;
            float v = __half2float(decode_state(win, d.cb));
            // i: bit0 -> +1 row, bit1 -> +8 rows, bit2 -> column + 8
            float xv = (i & 2) ? ((i & 1) ? x3 : x2) : ((i & 1) ? x1 : x0);
            if (i & 4) acc1 += v * xv; else acc0 += v * xv;
        }
    }
    // Sum the 4 lanes sharing a column pair (lane & 3), fixed xor order.
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
    if ((lane & 3) == 0)
    {
        int c0 = lane >> 2;
        red[warp][c0] = acc0;
        red[warp][c0 + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
        part[((size_t) j * splits + split) * part_stride + nt * 16 + threadIdx.x] = s;
    }
}

// ------------------------------------------------------------------------------------------------ device-side MoE tables

// Build layer l's MoE descriptor tables from the routing just computed: a resident expert points into its VRAM slot
// (store descriptor re-based), a non-resident one keeps the store descriptor (zero-copy reads of pinned host memory).
// gu: [gate x nr, shared gate, up x nr, shared up]; dn: [down x nr, shared down]. One thread per entry (nr + 1).
// Misses get a staging slot (stage_ctr, up to n_stage) and are copied there by moe_stage; stage_rec[t] records it
// (-1: zero-copy fallback, -2: resident).
extern "C" __global__ void moe_build_desc(const int* __restrict__ idx, const int* __restrict__ resid,
                                          const Exl3Desc* __restrict__ sdesc, const unsigned long long* __restrict__ range_off,
                                          unsigned long long store_dev, const unsigned long long* __restrict__ slot_tab, unsigned long long slot_bytes,
                                          const Exl3Desc* __restrict__ shared3, int l, int n_exp, int nr,
                                          Exl3Desc* __restrict__ gu, Exl3Desc* __restrict__ dn,
                                          int* __restrict__ stage_ctr, int n_stage, const unsigned long long* __restrict__ stage_tab, int* __restrict__ stage_rec,
                                          const int* __restrict__ cpu_tab, int cpu_cap, int cpu_frac_milli)
{
    __shared__ int cpu_n;
    __shared__ int pick[32];
    if (threadIdx.x == 0) cpu_n = 0;
    // Row blockIdx.x (multi-row MoE): its own idx / stage_rec / descriptor slices.
    idx += blockIdx.x * nr;
    stage_rec += blockIdx.x * nr;
    gu += blockIdx.x * 2 * (nr + 1);
    dn += blockIdx.x * (nr + 1);
    // Balanced split (cpu_frac_milli >= 0, BESPOKE_CPU_FRAC, cuda LOG L-060): of the layer's M misses the CPU takes
    // k = min(cap, round(frac * M)) CPU-tier ones; otherwise the first cap CPU-tier misses (L-046).
    if (cpu_tab && cpu_frac_milli >= 0 && threadIdx.x == 0)
    {
        int m = 0;
        for (int j = 0; j < nr; ++j) { pick[j] = 0; m += resid[(size_t) l * n_exp + idx[j]] < 0; }
        // cpu_frac_milli >= 10000: Strata's --pcie-frac rule (BESPOKE_PCIE_FRAC = (v - 10000) / 1000, cuda L-165): PCIe takes
        // floor(M * frac), the CPU the rest
        int k = min(cpu_cap, cpu_frac_milli >= 10000 ? m - m * (cpu_frac_milli - 10000) / 1000 : (m * cpu_frac_milli + 500) / 1000);
        for (int j = 0; j < nr && k > 0; ++j)
        {
            size_t key = (size_t) l * n_exp + idx[j];
            if (resid[key] < 0 && cpu_tab[key] >= 0) { pick[j] = 1; --k; }
        }
    }
    __syncthreads();
    int t = threadIdx.x;
    if (t > nr) return;
    Exl3Desc g, u, d;
    if (t < nr)
    {
        int e = idx[t];
        size_t key = (size_t) l * n_exp + e;
        g = sdesc[key * 3]; u = sdesc[key * 3 + 1]; d = sdesc[key * 3 + 2];
        int slot = resid[key];
        unsigned long long to = 0;
        int ph = 0;
        // cpu_frac_milli == 2000 (BESPOKE_CPU_FORCE=1, quality measurement, step 4): every CPU-tier expert runs on the
        // CPU, resident or not.
        bool force = cpu_tab && cpu_frac_milli == 2000 && cpu_tab[key] >= 0;
        if (force) { stage_rec[t] = -3; ph = 2; }
        else if (slot >= 0) { to = slot_tab[slot]; stage_rec[t] = -2; }
        else if (cpu_tab && cpu_frac_milli != 2000 && (cpu_frac_milli >= 0 ? pick[t] == 1 : (cpu_tab[key] >= 0 && atomicAdd(&cpu_n, 1) < cpu_cap)))
        { stage_rec[t] = -3; ph = 2; }   // CPU tier (cuda LOG L-046 / L-060)
        else
        {
            int ss = atomicAdd(stage_ctr, 1);
            if (ss < n_stage) { to = stage_tab[ss]; stage_rec[t] = ss; ph = 1; }
            else stage_rec[t] = -1;
        }
        g.phase = u.phase = d.phase = ph;
        if (to)
        {
            unsigned long long from = store_dev + range_off[key];
            Exl3Desc* ds[3] = {&g, &u, &d};
            for (int i = 0; i < 3; ++i)
            {
                ds[i]->trellis = (const uint16_t*) ((unsigned long long) ds[i]->trellis - from + to);
                ds[i]->suh = (const half*) ((unsigned long long) ds[i]->suh - from + to);
                ds[i]->svh = (const half*) ((unsigned long long) ds[i]->svh - from + to);
            }
        }
    }
    else { g = shared3[0]; u = shared3[1]; d = shared3[2]; g.phase = u.phase = d.phase = 0; }
    gu[t] = g;
    gu[nr + 1 + t] = u;
    dn[t] = d;
}

// ------------------------------------------------------------------------------------------------ batched EXL3 GEMV v3

// As v2, but a lane's 8 consecutive steps span at most 16 + 7*8 = 72 bits = 3 stream words: fetch those 3 words with
// 3 shuffles per tile and cut all 8 windows by shifts (selectors precomputed per lane, identical for every tile),
// and prefetch the next tile's words while decoding the current one.
extern "C" __global__ void batch_gemv3(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                       float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];
    __shared__ float red[4][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const float* xj = xr + (size_t) j * xr_stride;
    for (int i = threadIdx.x; i < (kt1 - kt0) * 16; i += blockDim.x) sx[i] = xj[kt0 * 16 + i];
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    // First window start of this lane (in the "+ one tile" frame so it never underflows), and its word.
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    // Per step: offset of its window start from bit 0 of word w_first (0 .. 56), split into pair + shift.
    int sel[8], shf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;                  // window inside (w1:w2) instead of (w0:w1)
        shf[i] = 48 - (st - 32 * sel[i]);   // right shift of the 64-bit pair
    }
    int r0 = (lane & 3) * 2;
    float acc0 = 0.f, acc1 = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    size_t tile_u32 = (size_t) d.words >> 1;
    int kt = kt0 + warp;
    uint32_t n0 = 0, n1 = 0;
    if (kt < kt1)
    {
        const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * tile_u32;
        n0 = lane < nwords ? tp[lane] : 0u;
        n1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = n0, w1 = n1;
        int kn = kt + 4;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * tile_u32;
            n0 = lane < nwords ? tp[lane] : 0u;
            n1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
        uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
        uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
        uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
        uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
        const float* xs = sx + (kt - kt0) * 16;
        float x0 = xs[r0], x1 = xs[r0 + 1], x2 = xs[r0 + 8], x3 = xs[r0 + 9];
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            uint32_t win = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
            float v = __half2float(decode_state(win, d.cb));
            float xv = (i & 2) ? ((i & 1) ? x3 : x2) : ((i & 1) ? x1 : x0);
            if (i & 4) acc1 += v * xv; else acc0 += v * xv;
        }
    }
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
    if ((lane & 3) == 0)
    {
        int c = lane >> 2;
        red[warp][c] = acc0;
        red[warp][c + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
        part[((size_t) j * splits + split) * part_stride + nt * 16 + threadIdx.x] = s;
    }
}

// ------------------------------------------------------------------------------------------------ dense GEMV v2

// Eight weights of row `row` starting at element 8*v, for wtype 0 (f16), 1 (bf16), 2 (int8 per row: the f32 row
// scales follow the [out][in] int8 block in the same buffer).
__device__ __forceinline__ void unpack8(uint4 v, int wtype, float* o);
__device__ __forceinline__ void load_w8(const void* __restrict__ w, int wtype, int row, int in, int out, int v, float* o)
{
    if (wtype == 5)
    {
        // Dense f16 weights of bf16 origin packed losslessly (WORKPLAN D.S.W0c / W0d, docs/quant-study/03): planes
        // S = sign << 7 | 7-bit mantissa, a 5-bit exponent offset (L low nibble + H bit) from a per-32 base, offset
        // 31 = +-0. Decodes to the exact f32 of the f16 original, bit for bit.
        const uint8_t* b = (const uint8_t*) w;
        const size_t N = (size_t) out * in, i = (size_t) row * in + (size_t) v * 8;
        const uint2 sv = *(const uint2*) (b + i);
        const uint32_t lo = *(const uint32_t*) (b + N + i / 2);
        const uint32_t hi = b[N + N / 2 + i / 8];
        const uint32_t base = b[N + N / 2 + N / 8 + i / 32];
        const uint8_t* sb = (const uint8_t*) &sv;
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            const uint32_t off = ((lo >> (4 * k)) & 15u) | (((hi >> k) & 1u) << 4), sm = sb[k];
            const uint32_t bits = ((sm & 0x80u) << 8) | (off == 31u ? 0u : ((base + off) << 7) | (sm & 0x7fu));
            o[k] = __uint_as_float(bits << 16);
        }
        return;
    }
    if (wtype == 4)
    {
        // int4 (+ 8, even index in the low nibble) with one f16 scale per 32 weights of a row (scales after, L-086).
        const uint8_t* b = (const uint8_t*) w;
        uint32_t q = ((const uint32_t*) (b + (size_t) row * in / 2))[v];
        float sc = __half2float(((const half*) (b + (size_t) out * in / 2))[((size_t) row * in + v * 8) >> 5]);
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = (float) ((int) ((q >> (4 * i)) & 15u) - 8) * sc;
        return;
    }
    if (wtype == 3)
    {
        // int8 with one f16 scale per 32 consecutive weights of a row (scales after the int8 block).
        const int8_t* b = (const int8_t*) w;
        uint2 q = ((const uint2*) (b + (size_t) row * in))[v];
        float sc = __half2float(((const half*) (b + (size_t) out * in))[((size_t) row * in + v * 8) >> 5]);
        const int8_t* qb = (const int8_t*) &q;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = (float) qb[i] * sc;
        return;
    }
    if (wtype == 2)
    {
        const int8_t* b = (const int8_t*) w;
        uint2 q = ((const uint2*) (b + (size_t) row * in))[v];
        float sc = ((const float*) (b + (size_t) out * in))[row];
        const int8_t* qb = (const int8_t*) &q;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = (float) qb[i] * sc;
        return;
    }
    unpack8(((const uint4*) ((const uint16_t*) w + (size_t) row * in))[v], wtype, o);
}
__device__ __forceinline__ void unpack8(uint4 v, int wtype, float* o)
{
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        if (wtype == 0)
        {
            float2 f = __half22float2(*reinterpret_cast<const half2*>(&u[i]));
            o[2 * i] = f.x; o[2 * i + 1] = f.y;
        }
        else
        {
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i]));
            o[2 * i] = f.x; o[2 * i + 1] = f.y;
        }
    }
}

// y[out] = W[out, in] · x, 16-byte vector loads (in % 8 == 0). rows_per_block warps-per-row layout:
// block_rows > 0: each warp owns one row (blockDim/32 rows per block); block_rows == 0: a whole block per row
// (long rows, few of them). Fixed-order reductions.
// Strata's PLE flag (verify.cpp: the window graph's one host wait): the verify graph runs the embedding and the layers
// before the PLE layer while the host reads the rows' n-gram entries; this one-thread kernel holds the stream until the
// host has written them and raised the mapped flag to this round's number (prm[5] of row 0).
// BESPOKE_LAYER_TS (measurement): the GPU's global timer and a counter (the step's staging counter) into buf[2 slot ..],
// one thread; marks inside a captured graph give per-layer spans without a profiler.
extern "C" __global__ void ts_mark(unsigned long long* __restrict__ buf, int slot, const int* __restrict__ ctr)
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    buf[2 * slot] = t;
    buf[2 * slot + 1] = ctr ? (unsigned long long) (unsigned) *ctr : 0ull;
}

// A/B harness positive control (BESPOKE_AB_FEATURE=spinctl): one thread holds the stream for `ns` nanoseconds.
extern "C" __global__ void ab_spin(unsigned long long ns)
{
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}

// Strata's MTP drafter attention (core/mtp.hpp: dense over every cell the draft layer has seen, a window of w cells):
// the window's cells as an explicit selection, sel[i] = start + i for the last min(n_vis, w) positions (n_vis = prm[1]).
extern "C" __global__ void seq_sel(int* __restrict__ sel, const int* __restrict__ prm, int w)
{
    const int n = prm[1], s0 = n > w ? n - w : 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n - s0; i += gridDim.x * blockDim.x) sel[i] = s0 + i;
}

extern "C" __global__ void ple_wait(const volatile int* __restrict__ flag, const int* __restrict__ prm)
{
    const int want = prm[5];
    while (*flag - want < 0) __nanosleep(256);
    __threadfence_system();
}

// Token embeddings on the device (D.S.W0b): row prm[8 r + 7] (the token id) of the pinned, device-mapped embedding
// table (bf16 or f16), converted exactly to f32 and written hc times: out[(r * hc + st) * h + i]. grid (rows), 256 thr.
extern "C" __global__ void emb_gather(const unsigned short* __restrict__ table, int bf16, const int* __restrict__ prm,
                                      int h, int hc, float* __restrict__ out)
{
    const int r = blockIdx.x;
    const size_t id = (size_t) prm[8 * r + 7];
    const unsigned short* row = table + id * h;
    for (int i = threadIdx.x; i < h; i += blockDim.x)
    {
        const unsigned short b = row[i];
        const float v = bf16 ? __uint_as_float((unsigned) b << 16) : __half2float(__ushort_as_half(b));
        for (int st = 0; st < hc; ++st) out[((size_t) r * hc + st) * h + i] = v;
    }
}

// wtype 5 / 3 / 1 -> f16, one thread per 8 values: the prefill GEMMs read raw f16. wtype 5: exact (every value is
// f16-representable); wtype 3 (HC from the file's Q8_0, WORKPLAN Q3) and the HC's bf16 inject: q * scale rounded to f16 —
// the same values the old dequantized f16 copies held, so prefill keeps its f16 HC kernels and numerics.
extern "C" __global__ void w5_to_f16(const void* __restrict__ w, uint4* __restrict__ out, int rows, int in, int wtype)
{
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x, nv = (size_t) rows * in / 8;
    if (idx >= nv) return;
    const int row = idx / (in / 8), v = idx % (in / 8);
    float f[8];
    load_w8(w, wtype, row, in, rows, v, f);
    half2 h[4] = {__floats2half2_rn(f[0], f[1]), __floats2half2_rn(f[2], f[3]), __floats2half2_rn(f[4], f[5]), __floats2half2_rn(f[6], f[7])};
    out[idx] = *reinterpret_cast<uint4*>(h);
}

extern "C" __global__ void gemv_rows_v(const void* __restrict__ w, int wtype, const float* __restrict__ x,
                                       float* __restrict__ y, int out, int in, int whole_block)
{
    __shared__ float red[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int row = whole_block ? blockIdx.x : blockIdx.x * nw + warp;
    if (row >= out) return;
    int nv = in / 8;
    int start = whole_block ? threadIdx.x : lane, step = whole_block ? blockDim.x : 32;
    float acc = 0.f;
    float wf[8];
    for (int v = start; v < nv; v += step)
    {
        load_w8(w, wtype, row, in, out, v, wf);
        const float4 xa = ((const float4*) x)[2 * v], xb = ((const float4*) x)[2 * v + 1];
        acc += wf[0] * xa.x + wf[1] * xa.y + wf[2] * xa.z + wf[3] * xa.w + wf[4] * xb.x + wf[5] * xb.y + wf[6] * xb.z + wf[7] * xb.w;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (!whole_block)
    {
        if (lane == 0) y[row] = acc;
        return;
    }
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float s = 0.f;
        for (int i = 0; i < nw; ++i) s += red[i];
        y[row] = s;
    }
}

// ------------------------------------------------------------------------------------------------ attention v2

#define ATT_CHUNK 64
// Partial attention of one q head over keys [c*CHUNK, (c+1)*CHUNK) of the selected list (sel == null: positions).
// 256 threads (hd = 256). Warps compute dot products (8 dims per lane), then each thread accumulates one value dim.
// Writes m (max score), l (sum exp) and acc[hd] (unnormalized) per (head, chunk).
extern "C" __global__ void attn_partial(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache,
                                        const int* __restrict__ sel, const int* __restrict__ prm, float* __restrict__ pm, float* __restrict__ pl,
                                        float* __restrict__ pacc, int nh, int nkv, int hd, float scale)
{
    __shared__ float sc[ATT_CHUNK];
    __shared__ int pos[ATT_CHUNK];
    const int n_sel = prm[2];
    int hh = blockIdx.x, c = blockIdx.y, nch = gridDim.y;
    if (c * ATT_CHUNK >= n_sel) return;
    int kh = hh / (nh / nkv);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int t0 = c * ATT_CHUNK, cnt = min(ATT_CHUNK, n_sel - t0);
    const float* qh = q + hh * hd;
    float qv[8];
    for (int i = 0; i < 8; ++i) qv[i] = qh[lane * 8 + i];
    for (int t = warp; t < cnt; t += nw)
    {
        int j = sel ? sel[t0 + t] : t0 + t;
        float4 a, b;
        kv8(kcache + ((size_t) j * nkv + kh) * hd + lane * 8, a, b);
        float s = qv[0] * a.x + qv[1] * a.y + qv[2] * a.z + qv[3] * a.w + qv[4] * b.x + qv[5] * b.y + qv[6] * b.z + qv[7] * b.w;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        if (lane == 0) { sc[t] = s * scale; pos[t] = j; }
    }
    __syncthreads();
    float m = -FLT_MAX;
    for (int t = 0; t < cnt; ++t) m = fmaxf(m, sc[t]);
    float l = 0.f, acc = 0.f;
    int d = threadIdx.x;
    for (int t = 0; t < cnt; ++t)
    {
        float w = expf(sc[t] - m);
        l += w;
        acc += w * __half2float(vcache[((size_t) pos[t] * nkv + kh) * hd + d]);
    }
    size_t o = (size_t) hh * nch + c;
    pacc[o * hd + d] = acc;
    if (d == 0) { pm[o] = m; pl[o] = l; }
}

// Merge the chunks of each head in order, normalize, apply the sigmoid output gate. One block per head, hd threads.
__device__ __forceinline__ void attn_merge_body(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                      const float* __restrict__ gate, float* __restrict__ out, int nch_stride, const int* __restrict__ prm, int hd)
{
    int hh = blockIdx.x, d = threadIdx.x;
    const int nch = prm[4];
    float m = -FLT_MAX;
    for (int c = 0; c < nch; ++c) m = fmaxf(m, pm[hh * nch_stride + c]);
    float l = 0.f, acc = 0.f;
    for (int c = 0; c < nch; ++c)
    {
        size_t o = (size_t) hh * nch_stride + c;
        float f = expf(pm[o] - m);
        l += pl[o] * f;
        acc += pacc[o * hd + d] * f;
    }
    out[hh * hd + d] = acc / l * sigm(gate[hh * hd + d]);
}
extern "C" __global__ void attn_merge(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc, const float* __restrict__ gate, float* __restrict__ out, int nch_stride, const int* __restrict__ prm, int hd)
{ attn_merge_body(pm, pl, pacc, gate, out, nch_stride, prm, hd); }
extern "C" __global__ void attn_merge_r(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                        const float* __restrict__ gate, float* __restrict__ out, int nch_stride, const int* __restrict__ prm, int hd)
{
    size_t r = blockIdx.y, nh = gridDim.x, np = nh * nch_stride;
    attn_merge_body(pm + r * np, pl + r * np, pacc + r * np * hd, gate + r * nh * hd, out + r * nh * hd, nch_stride, prm + 8 * r, hd);
}

// QSA block scores for n complete blocks: score_b = sum_h relu(q_h · K_b) / sqrt(ihd). One warp per block key;
// queries (already normed + RoPE'd, [ih * ihd]) from qs. ihd = 128: 4 dims per lane.
__device__ __forceinline__ void qsa_score_body(const float* __restrict__ qs, const float* __restrict__ block_keys, float* __restrict__ scores,
                                     const int* __restrict__ prm, int ih, int ihd)
{
    int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= prm[3]) return;
    const float4 k = qsa_bk_load4(block_keys, (size_t) b, ihd, lane);
    float tot = 0.f;
    for (int hh = 0; hh < ih; ++hh)
    {
        const float4 qv = ((const float4*) (qs + hh * ihd))[lane];
        float s = qv.x * k.x + qv.y * k.y + qv.z * k.z + qv.w * k.w;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        tot += fmaxf(s, 0.f);
    }
    if (lane == 0) scores[b] = tot * rsqrtf((float) ihd);
}
extern "C" __global__ void qsa_score(const float* __restrict__ qs, const float* __restrict__ block_keys, float* __restrict__ scores, const int* __restrict__ prm, int ih, int ihd)
{ qsa_score_body(qs, block_keys, scores, prm, ih, ihd); }
extern "C" __global__ void qsa_score_r(const float* __restrict__ qs, const float* __restrict__ block_keys, float* __restrict__ scores,
                                       const int* __restrict__ prm, int ih, int ihd, int nb_max)
{
    int r = blockIdx.y;
    qsa_score_body(qs + (size_t) r * ih * ihd, block_keys, scores + (size_t) r * nb_max, prm + 8 * r, ih, ihd);
}

// D.S.W13 A3: QSA block scores for all t <= 8 rows in one pass over the block keys (each key read once, not t times),
// on a fixed grid striding over the live block count (prm[8r+3] per row; grids no longer scale with kv_cap). Same
// per-score arithmetic as qsa_score_body (head order, butterfly, relu, scale): bit-identical scores.
extern "C" __global__ void qsa_score_g(const float* __restrict__ qs, const float* __restrict__ block_keys, float* __restrict__ scores,
                                       const int* __restrict__ prm, int ih, int ihd, int nb_max, int t)
{
    int lane = threadIdx.x & 31, warps = gridDim.x * (blockDim.x >> 5);
    int nb[8], nb_hi = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) { nb[r] = r < t ? prm[8 * r + 3] : 0; nb_hi = max(nb_hi, nb[r]); }
    for (int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); b < nb_hi; b += warps)
    {
        const float4 k = qsa_bk_load4(block_keys, (size_t) b, ihd, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            if (r >= t || b >= nb[r]) continue;
            const float* q = qs + (size_t) r * ih * ihd;
            float tot = 0.f;
            for (int hh = 0; hh < ih; ++hh)
            {
                const float4 qv = ((const float4*) (q + hh * ihd))[lane];
                float s = qv.x * k.x + qv.y * k.y + qv.z * k.z + qv.w * k.w;
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
                tot += fmaxf(s, 0.f);
            }
            if (lane == 0) scores[(size_t) r * nb_max + b] = tot * rsqrtf((float) ihd);
        }
    }
}

// Copy layer l's staged misses from the pinned store to their staging slots, 16-byte loads. grid (blocks, nr).
extern "C" __global__ void moe_stage(const int* __restrict__ idx, const int* __restrict__ stage_rec,
                                     const unsigned long long* __restrict__ range_off, const unsigned long long* __restrict__ range_len,
                                     const uint4* __restrict__ store, const unsigned long long* __restrict__ stage_tab, unsigned long long slot_bytes, int l, int n_exp)
{
    int t = blockIdx.y;
    int ss = stage_rec[t];
    if (ss < 0) return;
    size_t key = (size_t) l * n_exp + idx[t];
    const uint4* src = store + range_off[key] / 16;
    // Staging index -> device address (D.S.W10 M4: staging slots are relabelled cache slots).
    uint4* dst = reinterpret_cast<uint4*>(stage_tab[ss]);
    size_t n = range_len[key] / 16;
    // 4 independent loads in flight per thread: few blocks still keep PCIe busy, leaving SMs to the GEMV.
    size_t stride = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride)
    {
        uint4 a = src[i], b = src[i + stride], c = src[i + 2 * stride], d = src[i + 3 * stride];
        dst[i] = a; dst[i + stride] = b; dst[i + 2 * stride] = c; dst[i + 3 * stride] = d;
    }
    for (; i < n; i += stride) dst[i] = src[i];
}

// ------------------------------------------------------------------------------------------------ batched EXL3 GEMV v4 (mul1)

// mul1 codebook, two states at once: products, dp4a byte sums, one hfma2 (bit-identical to two decode_state calls).
__device__ __forceinline__ half2 decode_mul1_2(uint32_t x0, uint32_t x1)
{
    x0 *= 0x83DCD12Du;
    x1 *= 0x83DCD12Du;
    uint32_t s0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
    half2 h = __halves2half2(__ushort_as_half((unsigned short) s0), __ushort_as_half((unsigned short) s1));
    return __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
}

// As v3 for the mul1 codebook, with pairwise decode and half2 accumulation inside a tile (folded to f32 per tile).
// Steps 2m and 2m+1 of a lane are rows r and r+1 of the same column, so (w_2m, w_2m+1) · (x_r, x_r+1) is one hfma2.
extern "C" __global__ void batch_gemv4(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                       float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];
    __shared__ float red[4][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const float* xj = xr + (size_t) j * xr_stride;
    for (int i = threadIdx.x; i < (kt1 - kt0) * 16; i += blockDim.x) sx[i] = xj[kt0 * 16 + i];
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
    }
    int r0 = (lane & 3) * 2;
    float acc0 = 0.f, acc1 = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    size_t tile_u32 = (size_t) d.words >> 1;
    int kt = kt0 + warp;
    // Two tiles in flight per warp (prefetch depth 2).
    uint32_t n0 = 0, n1 = 0, m0 = 0, m1 = 0;
    if (kt < kt1)
    {
        const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * tile_u32;
        n0 = lane < nwords ? tp[lane] : 0u;
        n1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    if (kt + 4 < kt1)
    {
        const uint32_t* tp = base + ((size_t) (kt + 4) * tiles_n + nt) * tile_u32;
        m0 = lane < nwords ? tp[lane] : 0u;
        m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = n0, w1 = n1;
        n0 = m0; n1 = m1;
        int kn = kt + 8;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * tile_u32;
            m0 = lane < nwords ? tp[lane] : 0u;
            m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
        uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
        uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
        uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
        uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
        const float* xs = sx + (kt - kt0) * 16;
        half2 x01 = __floats2half2_rn(xs[r0], xs[r0 + 1]);
        half2 x89 = __floats2half2_rn(xs[r0 + 8], xs[r0 + 9]);
        uint32_t win[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) win[i] = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
        half2 h0 = __hmul2(decode_mul1_2(win[0], win[1]), x01);
        h0 = __hfma2(decode_mul1_2(win[2], win[3]), x89, h0);
        half2 h1 = __hmul2(decode_mul1_2(win[4], win[5]), x01);
        h1 = __hfma2(decode_mul1_2(win[6], win[7]), x89, h1);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        acc0 += f0.x + f0.y;
        acc1 += f1.x + f1.y;
    }
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
    if ((lane & 3) == 0)
    {
        int c = lane >> 2;
        red[warp][c] = acc0;
        red[warp][c + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
        part[((size_t) j * splits + split) * part_stride + nt * 16 + threadIdx.x] = s;
    }
}
// v6: v4 with the first weight tiles requested before the shared-memory x fill.
extern "C" __global__ void batch_gemv6(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                       float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];
    __shared__ float red[4][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
    }
    int r0 = (lane & 3) * 2;
    float acc0 = 0.f, acc1 = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    size_t tile_u32 = (size_t) d.words >> 1;
    int kt = kt0 + warp;
    // Two tiles in flight per warp (prefetch depth 2).
    uint32_t n0 = 0, n1 = 0, m0 = 0, m1 = 0;
    if (kt < kt1)
    {
        const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * tile_u32;
        n0 = lane < nwords ? tp[lane] : 0u;
        n1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    if (kt + 4 < kt1)
    {
        const uint32_t* tp = base + ((size_t) (kt + 4) * tiles_n + nt) * tile_u32;
        m0 = lane < nwords ? tp[lane] : 0u;
        m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    const float* xj = xr + (size_t) j * xr_stride;
    for (int i = threadIdx.x; i < (kt1 - kt0) * 16; i += blockDim.x) sx[i] = xj[kt0 * 16 + i];
    __syncthreads();
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = n0, w1 = n1;
        n0 = m0; n1 = m1;
        int kn = kt + 8;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * tile_u32;
            m0 = lane < nwords ? tp[lane] : 0u;
            m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
        uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
        uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
        uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
        uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
        const float* xs = sx + (kt - kt0) * 16;
        half2 x01 = __floats2half2_rn(xs[r0], xs[r0 + 1]);
        half2 x89 = __floats2half2_rn(xs[r0 + 8], xs[r0 + 9]);
        uint32_t win[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) win[i] = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
        half2 h0 = __hmul2(decode_mul1_2(win[0], win[1]), x01);
        h0 = __hfma2(decode_mul1_2(win[2], win[3]), x89, h0);
        half2 h1 = __hmul2(decode_mul1_2(win[4], win[5]), x01);
        h1 = __hfma2(decode_mul1_2(win[6], win[7]), x89, h1);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        acc0 += f0.x + f0.y;
        acc1 += f1.x + f1.y;
    }
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
    if ((lane & 3) == 0)
    {
        int c = lane >> 2;
        red[warp][c] = acc0;
        red[warp][c + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
        part[((size_t) j * splits + split) * part_stride + nt * 16 + threadIdx.x] = s;
    }
}
// STREAM (timing only, wrong results): v6's loads and grid without the trellis decode.
extern "C" __global__ void batch_gemv_stream(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                       float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];
    __shared__ float red[4][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
    }
    int r0 = (lane & 3) * 2;
    float acc0 = 0.f, acc1 = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    size_t tile_u32 = (size_t) d.words >> 1;
    int kt = kt0 + warp;
    // Two tiles in flight per warp (prefetch depth 2).
    uint32_t n0 = 0, n1 = 0, m0 = 0, m1 = 0;
    if (kt < kt1)
    {
        const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * tile_u32;
        n0 = lane < nwords ? tp[lane] : 0u;
        n1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    if (kt + 4 < kt1)
    {
        const uint32_t* tp = base + ((size_t) (kt + 4) * tiles_n + nt) * tile_u32;
        m0 = lane < nwords ? tp[lane] : 0u;
        m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    const float* xj = xr + (size_t) j * xr_stride;
    for (int i = threadIdx.x; i < (kt1 - kt0) * 16; i += blockDim.x) sx[i] = xj[kt0 * 16 + i];
    __syncthreads();
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = n0, w1 = n1;
        n0 = m0; n1 = m1;
        int kn = kt + 8;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * tile_u32;
            m0 = lane < nwords ? tp[lane] : 0u;
            m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        acc0 += __uint_as_float(w0 & 0x3fffffffu) * sx[(kt - kt0) * 16 + (lane & 15)];
        acc1 += __uint_as_float(w1 & 0x3fffffffu);
    }
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
    if ((lane & 3) == 0)
    {
        int c = lane >> 2;
        red[warp][c] = acc0;
        red[warp][c + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
        part[((size_t) j * splits + split) * part_stride + nt * 16 + threadIdx.x] = s;
    }
}
// v7: v6 with 8 warps per block (256 threads).
extern "C" __global__ void batch_gemv7(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                       float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];
    __shared__ float red[8][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
    }
    int r0 = (lane & 3) * 2;
    float acc0 = 0.f, acc1 = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    size_t tile_u32 = (size_t) d.words >> 1;
    int kt = kt0 + warp;
    // Two tiles in flight per warp (prefetch depth 2).
    uint32_t n0 = 0, n1 = 0, m0 = 0, m1 = 0;
    if (kt < kt1)
    {
        const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * tile_u32;
        n0 = lane < nwords ? tp[lane] : 0u;
        n1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    if (kt + 8 < kt1)
    {
        const uint32_t* tp = base + ((size_t) (kt + 8) * tiles_n + nt) * tile_u32;
        m0 = lane < nwords ? tp[lane] : 0u;
        m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    const float* xj = xr + (size_t) j * xr_stride;
    for (int i = threadIdx.x; i < (kt1 - kt0) * 16; i += blockDim.x) sx[i] = xj[kt0 * 16 + i];
    __syncthreads();
    for (; kt < kt1; kt += 8)
    {
        uint32_t w0 = n0, w1 = n1;
        n0 = m0; n1 = m1;
        int kn = kt + 16;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * tile_u32;
            m0 = lane < nwords ? tp[lane] : 0u;
            m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
        uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
        uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
        uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
        uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
        const float* xs = sx + (kt - kt0) * 16;
        half2 x01 = __floats2half2_rn(xs[r0], xs[r0 + 1]);
        half2 x89 = __floats2half2_rn(xs[r0 + 8], xs[r0 + 9]);
        uint32_t win[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) win[i] = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
        half2 h0 = __hmul2(decode_mul1_2(win[0], win[1]), x01);
        h0 = __hfma2(decode_mul1_2(win[2], win[3]), x89, h0);
        half2 h1 = __hmul2(decode_mul1_2(win[4], win[5]), x01);
        h1 = __hfma2(decode_mul1_2(win[6], win[7]), x89, h1);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        acc0 += f0.x + f0.y;
        acc1 += f1.x + f1.y;
    }
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
    if ((lane & 3) == 0)
    {
        int c = lane >> 2;
        red[warp][c] = acc0;
        red[warp][c + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[w][threadIdx.x];
        part[((size_t) j * splits + split) * part_stride + nt * 16 + threadIdx.x] = s;
    }
}
// v8: v6 with 16 warps per block (512 threads).
extern "C" __global__ void batch_gemv8(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                       float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];
    __shared__ float red[16][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
    }
    int r0 = (lane & 3) * 2;
    float acc0 = 0.f, acc1 = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    size_t tile_u32 = (size_t) d.words >> 1;
    int kt = kt0 + warp;
    // Two tiles in flight per warp (prefetch depth 2).
    uint32_t n0 = 0, n1 = 0, m0 = 0, m1 = 0;
    if (kt < kt1)
    {
        const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * tile_u32;
        n0 = lane < nwords ? tp[lane] : 0u;
        n1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    if (kt + 16 < kt1)
    {
        const uint32_t* tp = base + ((size_t) (kt + 16) * tiles_n + nt) * tile_u32;
        m0 = lane < nwords ? tp[lane] : 0u;
        m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    const float* xj = xr + (size_t) j * xr_stride;
    for (int i = threadIdx.x; i < (kt1 - kt0) * 16; i += blockDim.x) sx[i] = xj[kt0 * 16 + i];
    __syncthreads();
    for (; kt < kt1; kt += 16)
    {
        uint32_t w0 = n0, w1 = n1;
        n0 = m0; n1 = m1;
        int kn = kt + 32;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * tile_u32;
            m0 = lane < nwords ? tp[lane] : 0u;
            m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
        uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
        uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
        uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
        uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
        const float* xs = sx + (kt - kt0) * 16;
        half2 x01 = __floats2half2_rn(xs[r0], xs[r0 + 1]);
        half2 x89 = __floats2half2_rn(xs[r0 + 8], xs[r0 + 9]);
        uint32_t win[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) win[i] = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
        half2 h0 = __hmul2(decode_mul1_2(win[0], win[1]), x01);
        h0 = __hfma2(decode_mul1_2(win[2], win[3]), x89, h0);
        half2 h1 = __hmul2(decode_mul1_2(win[4], win[5]), x01);
        h1 = __hfma2(decode_mul1_2(win[6], win[7]), x89, h1);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        acc0 += f0.x + f0.y;
        acc1 += f1.x + f1.y;
    }
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
    if ((lane & 3) == 0)
    {
        int c = lane >> 2;
        red[warp][c] = acc0;
        red[warp][c + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) s += red[w][threadIdx.x];
        part[((size_t) j * splits + split) * part_stride + nt * 16 + threadIdx.x] = s;
    }
}
// v4 with the input rotation fused (x raw; per-workgroup Hadamard of its 128-aligned k-range in shared memory).
extern "C" __global__ void batch_gemv4f(const Exl3Desc* __restrict__ desc, const float* __restrict__ x, int x_stride, int xdiv,
                                        float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];
    __shared__ float red[4][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    // k-range aligned to 128-element Hadamard blocks; the rotation happens here (no batch_rot_in pass).
    int blocks_k = d.k / 128;
    int b0 = blocks_k * split / splits, b1 = blocks_k * (split + 1) / splits;
    int kt0 = b0 * 8, kt1 = b1 * 8;
    const float* xj = x + (size_t) (j / xdiv) * x_stride;
    int nk = (b1 - b0) * 128, k0 = b0 * 128;
    for (int i = threadIdx.x; i < nk; i += blockDim.x) sx[i] = xj[k0 + i] * __half2float(d.suh[k0 + i]);
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        for (int pi = threadIdx.x; pi < nk / 2; pi += blockDim.x)
        {
            int g = ((pi / h) * 2 * h) + (pi % h);  // low element of the pair (bit h clear)
            float a = sx[g], b = sx[g + h];
            sx[g] = a + b;
            sx[g + h] = a - b;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < nk; i += blockDim.x) sx[i] *= 0.08838834764831845f;
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
    }
    int r0 = (lane & 3) * 2;
    float acc0 = 0.f, acc1 = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    size_t tile_u32 = (size_t) d.words >> 1;
    int kt = kt0 + warp;
    // Two tiles in flight per warp (prefetch depth 2).
    uint32_t n0 = 0, n1 = 0, m0 = 0, m1 = 0;
    if (kt < kt1)
    {
        const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * tile_u32;
        n0 = lane < nwords ? tp[lane] : 0u;
        n1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    if (kt + 4 < kt1)
    {
        const uint32_t* tp = base + ((size_t) (kt + 4) * tiles_n + nt) * tile_u32;
        m0 = lane < nwords ? tp[lane] : 0u;
        m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = n0, w1 = n1;
        n0 = m0; n1 = m1;
        int kn = kt + 8;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * tile_u32;
            m0 = lane < nwords ? tp[lane] : 0u;
            m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
        uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
        uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
        uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
        uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
        const float* xs = sx + (kt - kt0) * 16;
        half2 x01 = __floats2half2_rn(xs[r0], xs[r0 + 1]);
        half2 x89 = __floats2half2_rn(xs[r0 + 8], xs[r0 + 9]);
        uint32_t win[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) win[i] = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
        half2 h0 = __hmul2(decode_mul1_2(win[0], win[1]), x01);
        h0 = __hfma2(decode_mul1_2(win[2], win[3]), x89, h0);
        half2 h1 = __hmul2(decode_mul1_2(win[4], win[5]), x01);
        h1 = __hfma2(decode_mul1_2(win[6], win[7]), x89, h1);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        acc0 += f0.x + f0.y;
        acc1 += f1.x + f1.y;
    }
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
    if ((lane & 3) == 0)
    {
        int c = lane >> 2;
        red[warp][c] = acc0;
        red[warp][c + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
        part[((size_t) j * splits + split) * part_stride + nt * 16 + threadIdx.x] = s;
    }
}
// v5: v4 with prefetch depth 4 (more bytes in flight per warp).
extern "C" __global__ void batch_gemv5(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                       float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];
    __shared__ float red[4][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const float* xj = xr + (size_t) j * xr_stride;
    for (int i = threadIdx.x; i < (kt1 - kt0) * 16; i += blockDim.x) sx[i] = xj[kt0 * 16 + i];
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
    }
    int r0 = (lane & 3) * 2;
    float acc0 = 0.f, acc1 = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    size_t tile_u32 = (size_t) d.words >> 1;
    int kt = kt0 + warp;
    // Four tiles in flight per warp (prefetch depth 4): ring n <- m <- o <- q.
    uint32_t n0 = 0, n1 = 0, m0 = 0, m1 = 0, o0 = 0, o1 = 0, q0 = 0, q1 = 0;
    auto ld = [&](int kk, uint32_t& x0, uint32_t& x1) {
        if (kk < kt1)
        {
            const uint32_t* tp = base + ((size_t) kk * tiles_n + nt) * tile_u32;
            x0 = lane < nwords ? tp[lane] : 0u;
            x1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
    };
    ld(kt, n0, n1);
    ld(kt + 4, m0, m1);
    ld(kt + 8, o0, o1);
    ld(kt + 12, q0, q1);
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = n0, w1 = n1;
        n0 = m0; n1 = m1;
        m0 = o0; m1 = o1;
        o0 = q0; o1 = q1;
        q0 = 0; q1 = 0;
        ld(kt + 16, q0, q1);
        uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
        uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
        uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
        uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
        uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
        const float* xs = sx + (kt - kt0) * 16;
        half2 x01 = __floats2half2_rn(xs[r0], xs[r0 + 1]);
        half2 x89 = __floats2half2_rn(xs[r0 + 8], xs[r0 + 9]);
        uint32_t win[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) win[i] = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
        half2 h0 = __hmul2(decode_mul1_2(win[0], win[1]), x01);
        h0 = __hfma2(decode_mul1_2(win[2], win[3]), x89, h0);
        half2 h1 = __hmul2(decode_mul1_2(win[4], win[5]), x01);
        h1 = __hfma2(decode_mul1_2(win[6], win[7]), x89, h1);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        acc0 += f0.x + f0.y;
        acc1 += f1.x + f1.y;
    }
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
    if ((lane & 3) == 0)
    {
        int c = lane >> 2;
        red[warp][c] = acc0;
        red[warp][c + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = red[0][threadIdx.x] + red[1][threadIdx.x] + red[2][threadIdx.x] + red[3][threadIdx.x];
        part[((size_t) j * splits + split) * part_stride + nt * 16 + threadIdx.x] = s;
    }
}
// Multi-row v4 (speculative verify): one weight, T <= 8 input rows (xr rows at xr_stride, smem holds T x span);
// each lane decodes its 8 weights once per tile and applies them to every row. part[row][split][n].
extern "C" __global__ void batch_gemv4_rows(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                            float* __restrict__ part, int part_stride, int splits, int T)
{
    extern __shared__ float sx[];
    __shared__ float red[4][16];
    int nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[0];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const int span = (kt1 - kt0) * 16;
    for (int r = 0; r < T; ++r)
        for (int i = threadIdx.x; i < span; i += blockDim.x) sx[r * span + i] = xr[(size_t) r * xr_stride + kt0 * 16 + i];
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
    }
    int r0 = (lane & 3) * 2;
    float acc0[8], acc1[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) { acc0[r] = 0.f; acc1[r] = 0.f; }
    const uint32_t* base = (const uint32_t*) d.trellis;
    size_t tile_u32 = (size_t) d.words >> 1;
    int kt = kt0 + warp;
    // Two tiles in flight per warp (prefetch depth 2).
    uint32_t n0 = 0, n1 = 0, m0 = 0, m1 = 0;
    if (kt < kt1)
    {
        const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * tile_u32;
        n0 = lane < nwords ? tp[lane] : 0u;
        n1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    if (kt + 4 < kt1)
    {
        const uint32_t* tp = base + ((size_t) (kt + 4) * tiles_n + nt) * tile_u32;
        m0 = lane < nwords ? tp[lane] : 0u;
        m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = n0, w1 = n1;
        n0 = m0; n1 = m1;
        int kn = kt + 8;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * tile_u32;
            m0 = lane < nwords ? tp[lane] : 0u;
            m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
        uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
        uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
        uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
        uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
        uint32_t win[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) win[i] = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
        half2 d0 = decode_mul1_2(win[0], win[1]), d1 = decode_mul1_2(win[2], win[3]);
        half2 d2 = decode_mul1_2(win[4], win[5]), d3 = decode_mul1_2(win[6], win[7]);
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            if (r >= T) break;
            const float* xs = sx + r * span + (kt - kt0) * 16;
            half2 x01 = __floats2half2_rn(xs[r0], xs[r0 + 1]);
            half2 x89 = __floats2half2_rn(xs[r0 + 8], xs[r0 + 9]);
            half2 h0 = __hfma2(d1, x89, __hmul2(d0, x01));
            half2 h1 = __hfma2(d3, x89, __hmul2(d2, x01));
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            acc0[r] += f0.x + f0.y;
            acc1[r] += f1.x + f1.y;
        }
    }
    __shared__ float redr[8][4][16];
#pragma unroll
    for (int rr = 0; rr < 8; ++rr)
    {
        if (rr >= T) break;
        float a0 = acc0[rr], a1 = acc1[rr];
        a0 += __shfl_xor_sync(0xffffffff, a0, 1);
        a0 += __shfl_xor_sync(0xffffffff, a0, 2);
        a1 += __shfl_xor_sync(0xffffffff, a1, 1);
        a1 += __shfl_xor_sync(0xffffffff, a1, 2);
        if ((lane & 3) == 0)
        {
            int c = lane >> 2;
            redr[rr][warp][c] = a0;
            redr[rr][warp][c + 8] = a1;
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < T * 16; idx += blockDim.x)
    {
        int rr = idx >> 4, c = idx & 15;
        float sum = redr[rr][0][c] + redr[rr][1][c] + redr[rr][2][c] + redr[rr][3][c];
        part[((size_t) rr * splits + split) * part_stride + nt * 16 + c] = sum;
    }
}
template <int T>
__device__ __forceinline__ void gemv4_rows_t(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                             float* __restrict__ part, int part_stride, int splits)
{
    extern __shared__ float sx[];
    __shared__ float red[4][16];
    int nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[0];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const int span = (kt1 - kt0) * 16;
    for (int r = 0; r < T; ++r)
        for (int i = threadIdx.x; i < span; i += blockDim.x) sx[r * span + i] = xr[(size_t) r * xr_stride + kt0 * 16 + i];
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwords = d.words >> 1, total = d.words * 16;
    int s_first = end_bit(lane * 8, d.ka, d.half_k) - 16 + total;
    int w_first = s_first >> 5;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int sel[8], shf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int st = end_bit(lane * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
        sel[i] = st >= 32;
        shf[i] = 48 - (st - 32 * sel[i]);
    }
    int r0 = (lane & 3) * 2;
    float acc0[T], acc1[T];
#pragma unroll
    for (int r = 0; r < T; ++r) { acc0[r] = 0.f; acc1[r] = 0.f; }
    const uint32_t* base = (const uint32_t*) d.trellis;
    size_t tile_u32 = (size_t) d.words >> 1;
    int kt = kt0 + warp;
    // Two tiles in flight per warp (prefetch depth 2).
    uint32_t n0 = 0, n1 = 0, m0 = 0, m1 = 0;
    if (kt < kt1)
    {
        const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * tile_u32;
        n0 = lane < nwords ? tp[lane] : 0u;
        n1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    if (kt + 4 < kt1)
    {
        const uint32_t* tp = base + ((size_t) (kt + 4) * tiles_n + nt) * tile_u32;
        m0 = lane < nwords ? tp[lane] : 0u;
        m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
    }
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = n0, w1 = n1;
        n0 = m0; n1 = m1;
        int kn = kt + 8;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * tile_u32;
            m0 = lane < nwords ? tp[lane] : 0u;
            m1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
        uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
        uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
        uint32_t A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
        uint64_t AB = ((uint64_t) A << 32) | B, BC = ((uint64_t) B << 32) | C;
        uint32_t win[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) win[i] = (uint32_t) ((sel[i] ? BC : AB) >> shf[i]) & 0xffff;
        half2 d0 = decode_mul1_2(win[0], win[1]), d1 = decode_mul1_2(win[2], win[3]);
        half2 d2 = decode_mul1_2(win[4], win[5]), d3 = decode_mul1_2(win[6], win[7]);
#pragma unroll
        for (int r = 0; r < T; ++r)
        {
            const float* xs = sx + r * span + (kt - kt0) * 16;
            half2 x01 = __floats2half2_rn(xs[r0], xs[r0 + 1]);
            half2 x89 = __floats2half2_rn(xs[r0 + 8], xs[r0 + 9]);
            half2 h0 = __hfma2(d1, x89, __hmul2(d0, x01));
            half2 h1 = __hfma2(d3, x89, __hmul2(d2, x01));
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            acc0[r] += f0.x + f0.y;
            acc1[r] += f1.x + f1.y;
        }
    }
    __shared__ float redr[T][4][16];
#pragma unroll
    for (int rr = 0; rr < T; ++rr)
    {
        float a0 = acc0[rr], a1 = acc1[rr];
        a0 += __shfl_xor_sync(0xffffffff, a0, 1);
        a0 += __shfl_xor_sync(0xffffffff, a0, 2);
        a1 += __shfl_xor_sync(0xffffffff, a1, 1);
        a1 += __shfl_xor_sync(0xffffffff, a1, 2);
        if ((lane & 3) == 0)
        {
            int c = lane >> 2;
            redr[rr][warp][c] = a0;
            redr[rr][warp][c + 8] = a1;
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < T * 16; idx += blockDim.x)
    {
        int rr = idx >> 4, c = idx & 15;
        float sum = redr[rr][0][c] + redr[rr][1][c] + redr[rr][2][c] + redr[rr][3][c];
        part[((size_t) rr * splits + split) * part_stride + nt * 16 + c] = sum;
    }
}

extern "C" __global__ void batch_gemv4_rows_1(const Exl3Desc* __restrict__ d, const float* __restrict__ x, int xs, float* __restrict__ p, int ps, int sp)
{ gemv4_rows_t<1>(d, x, xs, p, ps, sp); }
extern "C" __global__ void batch_gemv4_rows_2(const Exl3Desc* __restrict__ d, const float* __restrict__ x, int xs, float* __restrict__ p, int ps, int sp)
{ gemv4_rows_t<2>(d, x, xs, p, ps, sp); }
extern "C" __global__ void batch_gemv4_rows_3(const Exl3Desc* __restrict__ d, const float* __restrict__ x, int xs, float* __restrict__ p, int ps, int sp)
{ gemv4_rows_t<3>(d, x, xs, p, ps, sp); }
extern "C" __global__ void batch_gemv4_rows_4(const Exl3Desc* __restrict__ d, const float* __restrict__ x, int xs, float* __restrict__ p, int ps, int sp)
{ gemv4_rows_t<4>(d, x, xs, p, ps, sp); }
extern "C" __global__ void batch_gemv4_rows_5(const Exl3Desc* __restrict__ d, const float* __restrict__ x, int xs, float* __restrict__ p, int ps, int sp)
{ gemv4_rows_t<5>(d, x, xs, p, ps, sp); }
extern "C" __global__ void batch_gemv4_rows_6(const Exl3Desc* __restrict__ d, const float* __restrict__ x, int xs, float* __restrict__ p, int ps, int sp)
{ gemv4_rows_t<6>(d, x, xs, p, ps, sp); }
extern "C" __global__ void batch_gemv4_rows_7(const Exl3Desc* __restrict__ d, const float* __restrict__ x, int xs, float* __restrict__ p, int ps, int sp)
{ gemv4_rows_t<7>(d, x, xs, p, ps, sp); }
extern "C" __global__ void batch_gemv4_rows_8(const Exl3Desc* __restrict__ d, const float* __restrict__ x, int xs, float* __restrict__ p, int ps, int sp)
{ gemv4_rows_t<8>(d, x, xs, p, ps, sp); }
// Dense f16/bf16-weight mat-vec over T <= 8 rows (speculative verify): weights read and unpacked once, applied to
// every row (x rows at stride `in`, y rows at stride `out`). Same layout choices as gemv_rows_v.
extern "C" __global__ void gemv_rows_vt(const void* __restrict__ w, int wtype, const float* __restrict__ x,
                                        float* __restrict__ y, int out, int in, int whole_block, int T)
{
    __shared__ float red[8][32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int row = whole_block ? blockIdx.x : blockIdx.x * nw + warp;
    if (row >= out) return;
    const uint4* wr = (const uint4*) ((const uint16_t*) w + (size_t) row * in);
    int nv = in / 8;
    int start = whole_block ? threadIdx.x : lane, step = whole_block ? blockDim.x : 32;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wf[8];
    for (int v = start; v < nv; v += step)
    {
        unpack8(wr[v], wtype, wf);
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            if (r >= T) break;
            const float4* xr = (const float4*) (x + (size_t) r * in);
            const float4 xa = xr[2 * v], xb = xr[2 * v + 1];
            acc[r] += wf[0] * xa.x + wf[1] * xa.y + wf[2] * xa.z + wf[3] * xa.w + wf[4] * xb.x + wf[5] * xb.y + wf[6] * xb.z + wf[7] * xb.w;
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r)
    {
        if (r >= T) break;
        float a = acc[r];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (!whole_block)
        {
            if (lane == 0) y[(size_t) r * out + row] = a;
        }
        else if (lane == 0) red[r][warp] = a;
    }
    if (!whole_block) return;
    __syncthreads();
    if (threadIdx.x < T)
    {
        float s = 0.f;
        for (int i = 0; i < nw; ++i) s += red[threadIdx.x][i];
        y[(size_t) threadIdx.x * out + row] = s;
    }
}
template <int T>
__device__ __forceinline__ void gemv_rows_vt_t(const void* __restrict__ w, int wtype, const float* __restrict__ x,
                                               float* __restrict__ y, int out, int in, int whole_block)
{
    __shared__ float red[T][32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int row = whole_block ? blockIdx.x : blockIdx.x * nw + warp;
    if (row >= out) return;
    int nv = in / 8;
    int start = whole_block ? threadIdx.x : lane, step = whole_block ? blockDim.x : 32;
    float acc[T];
#pragma unroll
    for (int r = 0; r < T; ++r) acc[r] = 0.f;
    float wf[8];
    for (int v = start; v < nv; v += step)
    {
        load_w8(w, wtype, row, in, out, v, wf);
#pragma unroll
        for (int r = 0; r < T; ++r)
        {
            const float4* xr = (const float4*) (x + (size_t) r * in);
            const float4 xa = xr[2 * v], xb = xr[2 * v + 1];
            acc[r] += wf[0] * xa.x + wf[1] * xa.y + wf[2] * xa.z + wf[3] * xa.w + wf[4] * xb.x + wf[5] * xb.y + wf[6] * xb.z + wf[7] * xb.w;
        }
    }
#pragma unroll
    for (int r = 0; r < T; ++r)
    {
        float a = acc[r];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (!whole_block)
        {
            if (lane == 0) y[(size_t) r * out + row] = a;
        }
        else if (lane == 0) red[r][warp] = a;
    }
    if (!whole_block) return;
    __syncthreads();
    if (threadIdx.x < T)
    {
        float s = 0.f;
        for (int i = 0; i < nw; ++i) s += red[threadIdx.x][i];
        y[(size_t) threadIdx.x * out + row] = s;
    }
}

extern "C" __global__ void gemv_rows_vt_2(const void* __restrict__ w, int wt, const float* __restrict__ x, float* __restrict__ y, int out, int in, int wb)
{ gemv_rows_vt_t<2>(w, wt, x, y, out, in, wb); }
extern "C" __global__ void gemv_rows_vt_3(const void* __restrict__ w, int wt, const float* __restrict__ x, float* __restrict__ y, int out, int in, int wb)
{ gemv_rows_vt_t<3>(w, wt, x, y, out, in, wb); }
extern "C" __global__ void gemv_rows_vt_4(const void* __restrict__ w, int wt, const float* __restrict__ x, float* __restrict__ y, int out, int in, int wb)
{ gemv_rows_vt_t<4>(w, wt, x, y, out, in, wb); }
extern "C" __global__ void gemv_rows_vt_5(const void* __restrict__ w, int wt, const float* __restrict__ x, float* __restrict__ y, int out, int in, int wb)
{ gemv_rows_vt_t<5>(w, wt, x, y, out, in, wb); }
extern "C" __global__ void gemv_rows_vt_6(const void* __restrict__ w, int wt, const float* __restrict__ x, float* __restrict__ y, int out, int in, int wb)
{ gemv_rows_vt_t<6>(w, wt, x, y, out, in, wb); }
extern "C" __global__ void gemv_rows_vt_7(const void* __restrict__ w, int wt, const float* __restrict__ x, float* __restrict__ y, int out, int in, int wb)
{ gemv_rows_vt_t<7>(w, wt, x, y, out, in, wb); }
extern "C" __global__ void gemv_rows_vt_8(const void* __restrict__ w, int wt, const float* __restrict__ x, float* __restrict__ y, int out, int in, int wb)
{ gemv_rows_vt_t<8>(w, wt, x, y, out, in, wb); }
// Decode attention partials, GQA-shared: block = (kv head, chunk of ATT_CHUNK = 64 selected keys), 256 threads;
// the G = nh / nkv query heads of the kv head share each K / V row read (attn_partial reads them G times).
// Same output layout as attn_partial (pm / pl [nh][nch], pacc [nh][nch][hd]); attn_merge combines. hd = 256, G <= 12.
#define DG 12
__device__ __forceinline__ void attn_partial_gqa_body(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache,
                                            const int* __restrict__ sel, const int* __restrict__ prm, float* __restrict__ pm, float* __restrict__ pl,
                                            float* __restrict__ pacc, int nh, int nkv, int hd, float scale)
{
    __shared__ float sc[DG][ATT_CHUNK];
    __shared__ int pos[ATT_CHUNK];
    const int n_sel = prm[2];
    int kh = blockIdx.x, c = blockIdx.y, nch = gridDim.y;
    if (c * ATT_CHUNK >= n_sel) return;
    int G = nh / nkv;
    int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int t0 = c * ATT_CHUNK, cnt = min(ATT_CHUNK, n_sel - t0);
    float qa[DG][8];
#pragma unroll
    for (int g = 0; g < DG; ++g)
        if (g < G)
        {
            const float4* qp = (const float4*) (q + (kh * G + g) * hd + lane * 8);
            float4 x = qp[0], y = qp[1];
            qa[g][0] = x.x; qa[g][1] = x.y; qa[g][2] = x.z; qa[g][3] = x.w; qa[g][4] = y.x; qa[g][5] = y.y; qa[g][6] = y.z; qa[g][7] = y.w;
        }
    for (int i = 0; i < 8; ++i)
    {
        int t = w * 8 + i;
        if (t < cnt)
        {
            int j = sel ? sel[t0 + t] : t0 + t;
            if (lane == 0) pos[t] = j;
            float4 x, y;
            kv8(kcache + ((size_t) j * nkv + kh) * hd + lane * 8, x, y);
#pragma unroll
            for (int g = 0; g < DG; ++g)
                if (g < G)
                {
                    float s = qa[g][0] * x.x + qa[g][1] * x.y + qa[g][2] * x.z + qa[g][3] * x.w + qa[g][4] * y.x + qa[g][5] * y.y + qa[g][6] * y.z + qa[g][7] * y.w;
                    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
                    if (lane == 0) sc[g][t] = s * scale;
                }
        }
    }
    __syncthreads();
    // Per head: max and exp-weights over the chunk (warp w: heads w, w + 8), written back into sc.
    for (int g = w; g < G; g += 8)
    {
        float a = lane < cnt ? sc[g][lane] : -FLT_MAX, b = lane + 32 < cnt ? sc[g][lane + 32] : -FLT_MAX;
        float m = fmaxf(a, b);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        float ea = lane < cnt ? expf(a - m) : 0.f, eb = lane + 32 < cnt ? expf(b - m) : 0.f;
        float l = ea + eb;
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffff, l, o);
        if (lane < cnt) sc[g][lane] = ea;
        if (lane + 32 < cnt) sc[g][lane + 32] = eb;
        if (lane == 0)
        {
            size_t o = (size_t) (kh * G + g) * nch + c;
            pm[o] = m;
            pl[o] = l;
        }
    }
    __syncthreads();
    float acc[DG];
#pragma unroll
    for (int g = 0; g < DG; ++g) acc[g] = 0.f;
    for (int t = 0; t < cnt; ++t)
    {
        float v = __half2float(vcache[((size_t) pos[t] * nkv + kh) * hd + tid]);
#pragma unroll
        for (int g = 0; g < DG; ++g)
            if (g < G) acc[g] += sc[g][t] * v;
    }
#pragma unroll
    for (int g = 0; g < DG; ++g)
        if (g < G) pacc[((size_t) (kh * G + g) * nch + c) * hd + tid] = acc[g];
}
extern "C" __global__ void attn_partial_gqa(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache, const int* __restrict__ sel, const int* __restrict__ prm, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc, int nh, int nkv, int hd, float scale)
{ attn_partial_gqa_body(q, kcache, vcache, sel, prm, pm, pl, pacc, nh, nkv, hd, scale); }
extern "C" __global__ void attn_partial_gqa_r(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache,
                                              const int* __restrict__ sel, int sel_stride, const int* __restrict__ prm, float* __restrict__ pm,
                                              float* __restrict__ pl, float* __restrict__ pacc, int nh, int nkv, int hd, float scale)
{
    size_t r = blockIdx.z, np = (size_t) nh * gridDim.y;
    attn_partial_gqa_body(q + r * nh * hd, kcache, vcache, sel ? sel + r * sel_stride : nullptr, prm + 8 * r, pm + r * np, pl + r * np,
                          pacc + r * np * hd, nh, nkv, hd, scale);
}

// Decode attention partials v3 (BESPOKE_ATTN_V3, cuda LOG L-091; Strata's attn_chunk_kernel_pre75, the kernel its
// 3090 runs): same blocks and output layout as attn_partial_gqa (kv head × 64-key chunk, 256 threads, pm / pl /
// pacc), but the G <= 12 query heads in shared memory (attn_partial_gqa held them in 96 registers: 134 a thread, one
// block an SM), two keys per step sharing each lane's q loads, one transposed butterfly for all heads' partial dots
// (16 shuffles instead of G × 5), probabilities stored key-major in the dead q tile so the value loop reads a key's
// G weights as three float4 broadcasts, and the value loads issued four keys at a time.
__device__ __forceinline__ float reduce12_t(const float (&part)[16], int lane)
{
    float r8[8], r4[4], r2[2];
    const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4, h2 = lane & 2;
#pragma unroll
    for (int k = 0; k < 8; ++k) r8[k] = (h16 ? part[k + 8] : part[k]) + __shfl_xor_sync(0xffffffff, h16 ? part[k] : part[k + 8], 16);
#pragma unroll
    for (int k = 0; k < 4; ++k) r4[k] = (h8 ? r8[k + 4] : r8[k]) + __shfl_xor_sync(0xffffffff, h8 ? r8[k] : r8[k + 4], 8);
#pragma unroll
    for (int k = 0; k < 2; ++k) r2[k] = (h4 ? r4[k + 2] : r4[k]) + __shfl_xor_sync(0xffffffff, h4 ? r4[k] : r4[k + 2], 4);
    const float r1 = (h2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffff, h2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffff, r1, 1);
}

__device__ __forceinline__ void attn_partial_gqa3_body(const float* __restrict__ q, const half* __restrict__ kcache,
                                                      const half* __restrict__ vcache, const int* __restrict__ sel,
                                                      const int* __restrict__ prm, float* __restrict__ pm, float* __restrict__ pl,
                                                      float* __restrict__ pacc, int nh, int nkv, int hd, float scale)
{
    __shared__ __align__(16) float sq[12][256];   // q heads; then probabilities key-major [64][12]
    __shared__ float sp[12][ATT_CHUNK];
    __shared__ int pos[ATT_CHUNK];
    const int n_sel = prm[2];
    const int kh = blockIdx.x, c = blockIdx.y, nch = gridDim.y;
    if (c * ATT_CHUNK >= n_sel) return;
    const int G = nh / nkv;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int t0 = c * ATT_CHUNK, cnt = min(ATT_CHUNK, n_sel - t0);
    for (int i = tid; i < 12 * 256; i += 256) sq[i >> 8][i & 255] = (i >> 8) < G ? q[(size_t) (kh * G) * hd + i] : 0.f;
    if (tid < ATT_CHUNK) pos[tid] = tid < cnt ? (sel ? sel[t0 + tid] : t0 + tid) : 0;
    __syncthreads();
    const int head = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
    // scores: warp w takes keys w + 8i, two at a time
    for (int i = 0; i < ATT_CHUNK / 8; i += 2)
    {
        const int ca = w + 8 * i, cb = w + 8 * (i + 1);
        float ka[8], kb[8];
        {
            float4 x, y;
            if (g_kvv8) kvr8(kcache, pos[ca], kh * hd + lane * 8, nkv, hd, x, y);
            else kv8(kcache + ((size_t) pos[ca] * nkv + kh) * hd + lane * 8, x, y);
            ka[0] = x.x; ka[1] = x.y; ka[2] = x.z; ka[3] = x.w; ka[4] = y.x; ka[5] = y.y; ka[6] = y.z; ka[7] = y.w;
            if (g_kvv8) kvr8(kcache, pos[cb], kh * hd + lane * 8, nkv, hd, x, y);
            else kv8(kcache + ((size_t) pos[cb] * nkv + kh) * hd + lane * 8, x, y);
            kb[0] = x.x; kb[1] = x.y; kb[2] = x.z; kb[3] = x.w; kb[4] = y.x; kb[5] = y.y; kb[6] = y.z; kb[7] = y.w;
        }
        float pa[16], pb[16];
#pragma unroll
        for (int g = 0; g < 12; ++g)
        {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[g][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[g][lane * 8 + 4]);
            pa[g] = ka[0] * qa.x + ka[1] * qa.y + ka[2] * qa.z + ka[3] * qa.w + ka[4] * qb.x + ka[5] * qb.y + ka[6] * qb.z + ka[7] * qb.w;
            pb[g] = kb[0] * qa.x + kb[1] * qa.y + kb[2] * qa.z + kb[3] * qa.w + kb[4] * qb.x + kb[5] * qb.y + kb[6] * qb.z + kb[7] * qb.w;
        }
#pragma unroll
        for (int g = 12; g < 16; ++g) pa[g] = pb[g] = 0.f;
        const float sa = reduce12_t(pa, lane), sb = reduce12_t(pb, lane);
        if ((lane & 1) == 0 && head < G)
        {
            sp[head][ca] = ca < cnt ? sa * scale : -FLT_MAX;
            sp[head][cb] = cb < cnt ? sb * scale : -FLT_MAX;
        }
    }
    __syncthreads();
    float (*spt)[12] = reinterpret_cast<float (*)[12]>(&sq[0][0]);   // probabilities, key-major
    for (int g = w; g < 12; g += 8)
    {
        if (g >= G)
        {
            spt[lane][g] = 0.f;
            spt[lane + 32][g] = 0.f;
            continue;
        }
        const float a = sp[g][lane], b2 = sp[g][lane + 32];
        float m = fmaxf(a, b2);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        const float ea = lane < cnt ? expf(a - m) : 0.f, eb = lane + 32 < cnt ? expf(b2 - m) : 0.f;
        float l = ea + eb;
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffff, l, o);
        spt[lane][g] = ea;
        spt[lane + 32][g] = eb;
        if (lane == 0)
        {
            const size_t o = (size_t) (kh * G + g) * nch + c;
            pm[o] = m;
            pl[o] = l;
        }
    }
    __syncthreads();
    float acc[12];
#pragma unroll
    for (int g = 0; g < 12; ++g) acc[g] = 0.f;
    auto fold = [&](int t, float v) {
        const float4* w4 = reinterpret_cast<const float4*>(spt[t]);
        const float4 a0 = w4[0], a1 = w4[1], a2 = w4[2];
        acc[0] = fmaf(a0.x, v, acc[0]); acc[1] = fmaf(a0.y, v, acc[1]); acc[2] = fmaf(a0.z, v, acc[2]); acc[3] = fmaf(a0.w, v, acc[3]);
        acc[4] = fmaf(a1.x, v, acc[4]); acc[5] = fmaf(a1.y, v, acc[5]); acc[6] = fmaf(a1.z, v, acc[6]); acc[7] = fmaf(a1.w, v, acc[7]);
        acc[8] = fmaf(a2.x, v, acc[8]); acc[9] = fmaf(a2.y, v, acc[9]); acc[10] = fmaf(a2.z, v, acc[10]); acc[11] = fmaf(a2.w, v, acc[11]);
    };
    const half* vb = vcache + (size_t) kh * hd + tid;
    const size_t vs = (size_t) nkv * hd;
    auto ldv = [&](int p) -> float { return g_kvv8 ? kvr1(vcache, p, kh * hd + tid, nkv, hd) : __half2float(vb[p * vs]); };
    int t = 0;
    for (; t + 4 <= cnt; t += 4)
    {
        const float v0 = ldv(pos[t]), v1 = ldv(pos[t + 1]);
        const float v2 = ldv(pos[t + 2]), v3 = ldv(pos[t + 3]);
        fold(t, v0); fold(t + 1, v1); fold(t + 2, v2); fold(t + 3, v3);
    }
    for (; t < cnt; ++t) fold(t, ldv(pos[t]));
#pragma unroll
    for (int g = 0; g < 12; ++g)
        if (g < G) pacc[((size_t) (kh * G + g) * nch + c) * hd + tid] = acc[g];
}
extern "C" __global__ void attn_partial_gqa3(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache,
                                             const int* __restrict__ sel, const int* __restrict__ prm, float* __restrict__ pm, float* __restrict__ pl,
                                             float* __restrict__ pacc, int nh, int nkv, int hd, float scale)
{ attn_partial_gqa3_body(q, kcache, vcache, sel, prm, pm, pl, pacc, nh, nkv, hd, scale); }
extern "C" __global__ void attn_partial_gqa3_r(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache,
                                               const int* __restrict__ sel, int sel_stride, const int* __restrict__ prm, float* __restrict__ pm,
                                               float* __restrict__ pl, float* __restrict__ pacc, int nh, int nkv, int hd, float scale)
{
    size_t r = blockIdx.z, np = (size_t) nh * gridDim.y;
    attn_partial_gqa3_body(q + r * nh * hd, kcache, vcache, sel ? sel + r * sel_stride : nullptr, prm + 8 * r, pm + r * np, pl + r * np,
                           pacc + r * np * hd, nh, nkv, hd, scale);
}

// Decode attention partials v2 (BESPOKE_ATTN_V2=1, WORKPLAN N.3d; Strata's attn_chunk): chunks of 32 keys (twice the
// blocks of attn_partial_gqa: ~130 on 82 SMs) and one transposed butterfly per key that reduces all G <= 16 heads'
// partial dots in 16 shuffles (lane l ends with the head ((l>>4)&1)*8 + ((l>>3)&1)*4 + ((l>>2)&1)*2 + ((l>>1)&1)),
// instead of G separate 5-shuffle reductions. Same output layout as attn_partial_gqa with nch = ceil(n_sel / 32);
// combine with attn_merge_ch(chunk = 32). hd = 256, G <= 12.
#define AC2 32
extern "C" __global__ void attn_partial_gqa2(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache,
                                             const int* __restrict__ sel, const int* __restrict__ prm, float* __restrict__ pm, float* __restrict__ pl,
                                             float* __restrict__ pacc, int nh, int nkv, int hd, float scale)
{
    __shared__ float sc[16][AC2];
    __shared__ int pos[AC2];
    const int n_sel = prm[2];
    int kh = blockIdx.x, c = blockIdx.y, nch = gridDim.y;
    if (c * AC2 >= n_sel) return;
    int G = nh / nkv;
    int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int t0 = c * AC2, cnt = min(AC2, n_sel - t0);
    float qa[DG][8];
#pragma unroll
    for (int g = 0; g < DG; ++g)
        if (g < G)
        {
            const float4* qp = (const float4*) (q + (kh * G + g) * hd + lane * 8);
            float4 x = qp[0], y = qp[1];
            qa[g][0] = x.x; qa[g][1] = x.y; qa[g][2] = x.z; qa[g][3] = x.w; qa[g][4] = y.x; qa[g][5] = y.y; qa[g][6] = y.z; qa[g][7] = y.w;
        }
    const int head = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
    for (int i = 0; i < AC2 / 8; ++i)
    {
        int t = w * (AC2 / 8) + i;
        if (t < cnt)
        {
            int j = sel ? sel[t0 + t] : t0 + t;
            if (lane == 0) pos[t] = j;
            float4 x, y;
            kv8(kcache + ((size_t) j * nkv + kh) * hd + lane * 8, x, y);
            float p[16];
#pragma unroll
            for (int g = 0; g < 16; ++g) p[g] = 0.f;
#pragma unroll
            for (int g = 0; g < DG; ++g)
                if (g < G)
                    p[g] = qa[g][0] * x.x + qa[g][1] * x.y + qa[g][2] * x.z + qa[g][3] * x.w + qa[g][4] * y.x + qa[g][5] * y.y + qa[g][6] * y.z + qa[g][7] * y.w;
            float r8[8], r4[4], r2[2];
            const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4, h2 = lane & 2;
#pragma unroll
            for (int k = 0; k < 8; ++k) r8[k] = (h16 ? p[k + 8] : p[k]) + __shfl_xor_sync(0xffffffff, h16 ? p[k] : p[k + 8], 16);
#pragma unroll
            for (int k = 0; k < 4; ++k) r4[k] = (h8 ? r8[k + 4] : r8[k]) + __shfl_xor_sync(0xffffffff, h8 ? r8[k] : r8[k + 4], 8);
#pragma unroll
            for (int k = 0; k < 2; ++k) r2[k] = (h4 ? r4[k + 2] : r4[k]) + __shfl_xor_sync(0xffffffff, h4 ? r4[k] : r4[k + 2], 4);
            float r1 = (h2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffff, h2 ? r2[0] : r2[1], 2);
            float tot = r1 + __shfl_xor_sync(0xffffffff, r1, 1);
            if ((lane & 1) == 0 && head < G) sc[head][t] = tot * scale;
        }
    }
    __syncthreads();
    // Per head: max and exp-weights over the chunk (warp w: heads w, w + 8).
    for (int g = w; g < G; g += 8)
    {
        float a = lane < cnt ? sc[g][lane] : -FLT_MAX;
        float m = a;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        float ea = lane < cnt ? expf(a - m) : 0.f;
        float l = ea;
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffff, l, o);
        if (lane < cnt) sc[g][lane] = ea;
        if (lane == 0)
        {
            size_t o = (size_t) (kh * G + g) * nch + c;
            pm[o] = m;
            pl[o] = l;
        }
    }
    __syncthreads();
    float acc[DG];
#pragma unroll
    for (int g = 0; g < DG; ++g) acc[g] = 0.f;
    for (int t = 0; t < cnt; ++t)
    {
        float v = __half2float(vcache[((size_t) pos[t] * nkv + kh) * hd + tid]);
#pragma unroll
        for (int g = 0; g < DG; ++g)
            if (g < G) acc[g] += sc[g][t] * v;
    }
#pragma unroll
    for (int g = 0; g < DG; ++g)
        if (g < G) pacc[((size_t) (kh * G + g) * nch + c) * hd + tid] = acc[g];
}

// attn_merge for chunks of `chunk` keys (the chunk count from the live n_sel, prm[2]).
extern "C" __global__ void attn_merge_ch(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                         const float* __restrict__ gate, float* __restrict__ out, int nch_stride, const int* __restrict__ prm, int hd,
                                         int chunk)
{
    int hh = blockIdx.x, d = threadIdx.x;
    const int nch = (prm[2] + chunk - 1) / chunk;
    float m = -FLT_MAX;
    for (int c = 0; c < nch; ++c) m = fmaxf(m, pm[hh * nch_stride + c]);
    float l = 0.f, acc = 0.f;
    for (int c = 0; c < nch; ++c)
    {
        size_t o = (size_t) hh * nch_stride + c;
        float f = expf(pm[o] - m);
        l += pl[o] * f;
        acc += pacc[o * hd + d] * f;
    }
    out[hh * hd + d] = acc / l * sigm(gate[hh * hd + d]);
}

// Multi-row MoE helpers: y [rows][2ne][n] -> a [rows][ne][n] (silu(gate) * up, phase-filtered by the row's gate desc).
extern "C" __global__ void moe_swiglu_rows(const float* __restrict__ y, float* __restrict__ a, int ne, int n, int rows,
                                           const Exl3Desc* __restrict__ desc, int phase)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) rows * ne * n) return;
    int r = idx / ((size_t) ne * n), e = (idx / n) % ne, i = idx % n;
    if (phase >= 0 && desc[r * 2 * ne + e].phase != phase) return;
    const float* yr = y + (size_t) r * 2 * ne * n;
    a[idx] = silu_(yr[(size_t) e * n + i]) * yr[(size_t) (e + ne) * n + i];
}
// out[r] = sum_e w[r][e] y[r][e] + sigmoid(g[r]) y[r][nr] for y [rows][nr+1][n].
extern "C" __global__ void moe_combine_rows2(const float* __restrict__ y, const float* __restrict__ w, const float* __restrict__ g,
                                             float* __restrict__ out, int nr, int n, int rows)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) rows * n) return;
    int r = idx / n, i = idx % n;
    const float* yr = y + (size_t) r * (nr + 1) * n;
    float acc = 0.f;
    for (int e = 0; e < nr; ++e) acc += w[r * nr + e] * yr[(size_t) e * n + i];
    out[idx] = acc + sigm(g[r]) * yr[(size_t) nr * n + i];
}

// v9: v6 with the bit width as a template parameter. A lane's 8 windows then sit at compile-time offsets from its first
// window, so one funnel-shifted word triple (D, E, F) replaces the per-window runtime select + 64-bit shift. x is staged
// in shared memory as half2 pairs (the same rounding v4 does per tile). NW warps per block. Bit-identical to v4.
__device__ __host__ constexpr int rel_bit(int i, int ka, int half_k)
{
    return half_k ? ((i & 1) ? ((i + 1) >> 1) * (2 * ka + 1) - ka : (i >> 1) * (2 * ka + 1)) : i * ka;
}

template <int O>
__device__ __forceinline__ uint32_t win16(uint32_t D, uint32_t E, uint32_t F)
{
    constexpr int q = O / 32, r = O % 32;
    uint32_t hi = q == 0 ? D : (q == 1 ? E : F);
    uint32_t lo = q == 0 ? E : F;
    if (r + 16 <= 32) return (hi << r) >> 16;
    return __funnelshift_l(lo, hi, r) >> 16;
}

template <int KA, int HALF, int NW>
__device__ __forceinline__ void gemv9_body(const Exl3Desc& d, const half2* __restrict__ sxh, float* red, int nt, int kt0, int kt1,
                                           float* __restrict__ out)
{
    int tiles_n = d.n / 16;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16;
    int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    int w_first = s_first >> 5, st0 = s_first & 31;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int q = lane & 3;
    float acc0 = 0.f, acc1 = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    int kt = kt0 + warp;
    // Ring of PD tiles in flight per warp (small low-bit tiles need depth to keep enough bytes outstanding).
    constexpr int PD = 4;
    uint32_t b0[PD], b1[PD];
#pragma unroll
    for (int i = 0; i < PD; ++i)
    {
        int kq = kt + i * NW;
        b0[i] = 0u; b1[i] = 0u;
        if (kq < kt1)
        {
            const uint32_t* tp = base + ((size_t) kq * tiles_n + nt) * nwords;
            b0[i] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[i] = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
    }
    for (; kt < kt1; kt += NW)
    {
        uint32_t w0 = b0[0], w1 = b1[0];
#pragma unroll
        for (int i = 0; i < PD - 1; ++i) { b0[i] = b0[i + 1]; b1[i] = b1[i + 1]; }
        int kn = kt + PD * NW;
        b0[PD - 1] = 0u; b1[PD - 1] = 0u;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * nwords;
            b0[PD - 1] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[PD - 1] = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t A, B, C;
        if (nwords > 32)
        {
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
            uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
            uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
            A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? b1 : b0; C = wi2 >= 32 ? c1 : c0;
        }
        else
        {
            A = __shfl_sync(0xffffffff, w0, wi0);
            B = __shfl_sync(0xffffffff, w0, wi1);
            C = __shfl_sync(0xffffffff, w0, wi2);
        }
        uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
        half2 x01 = sxh[(kt - kt0) * 8 + q], x89 = sxh[(kt - kt0) * 8 + 4 + q];
        half2 h0 = __hmul2(decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F)), x01);
        h0 = __hfma2(decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F)), x89, h0);
        half2 h1 = __hmul2(decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F)), x01);
        h1 = __hfma2(decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F)), x89, h1);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        acc0 += f0.x + f0.y;
        acc1 += f1.x + f1.y;
    }
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffff, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffff, acc1, 2);
    if ((lane & 3) == 0)
    {
        int c = lane >> 2;
        red[warp * 16 + c] = acc0;
        red[warp * 16 + c + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16)
    {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) s += red[w * 16 + threadIdx.x];
        out[nt * 16 + threadIdx.x] = s;
    }
}

template <int NW>
__device__ __forceinline__ void gemv9(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                      float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];
    __shared__ float red[NW * 16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    half2* sxh = (half2*) sx;
    // float4 loads, all issued before the stores (the fill is on every block's critical path).
    const float4* xj = (const float4*) (xr + (size_t) j * xr_stride + kt0 * 16);
    {
        int n4 = (kt1 - kt0) * 4;
#pragma unroll 4
        for (int i = threadIdx.x; i < n4; i += blockDim.x)
        {
            float4 v = xj[i];
            sxh[2 * i] = __floats2half2_rn(v.x, v.y);
            sxh[2 * i + 1] = __floats2half2_rn(v.z, v.w);
        }
    }
    __syncthreads();
    float* out = part + ((size_t) j * splits + split) * part_stride;
    switch (d.half_k * 16 + d.ka)
    {
#define G9(KA, H) case H * 16 + KA: gemv9_body<KA, H, NW>(d, sxh, red, nt, kt0, kt1, out); break;
        G9(1, 0) G9(2, 0) G9(3, 0) G9(4, 0) G9(5, 0) G9(6, 0) G9(7, 0) G9(8, 0)
        G9(1, 1) G9(2, 1) G9(3, 1) G9(4, 1) G9(5, 1) G9(6, 1) G9(7, 1)
#undef G9
    }
}

extern "C" __global__ void batch_gemv9(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                       float* __restrict__ part, int part_stride, int splits, int phase)
{
    gemv9<4>(desc, xr, xr_stride, part, part_stride, splits, phase);
}

extern "C" __global__ void __launch_bounds__(256) batch_gemv9w(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr,
                                                              int xr_stride, float* __restrict__ part, int part_stride, int splits,
                                                              int phase)
{
    gemv9<8>(desc, xr, xr_stride, part, part_stride, splits, phase);
}

// ------------------------------------------------------------------------------------------------ fused hyper-connections
// Bit-identical to the unfused chains (same per-row reduction orders as gemv_rows_v, rmsnorm_1p_g, hc_mix, hc_inject).

// hs[s] += out * 2 sigmoid(inj[s] / hc) (inj null: no inject), then normed[s] = rmsnorm_1p(hs[s]). grid hc, 256 thr.
extern "C" __global__ void __launch_bounds__(1024) hc_inject_norm(float* __restrict__ hs, const float* __restrict__ out, const float* __restrict__ inj,
                                          const void* __restrict__ w, int wtype, float* __restrict__ normed, int h, int hc, float eps)
{
    // Up to 4 elements per thread held in registers: all loads issue before the (unchanged-order) sums.
    int g = blockIdx.x;
    float* xs = hs + (size_t) g * h;
    float v[4];
    float f = inj ? 2.f * sigm(inj[g] / hc) : 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u)
    {
        int i = threadIdx.x + u * blockDim.x;
        if (i < h) v[u] = inj ? xs[i] + out[i] * f : xs[i];
    }
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u)
    {
        int i = threadIdx.x + u * blockDim.x;
        if (i < h)
        {
            if (inj) xs[i] = v[u];
            ss += v[u] * v[u];
        }
    }
    for (int i = threadIdx.x + 4 * blockDim.x; i < h; i += blockDim.x)
    {
        float x = inj ? xs[i] + out[i] * f : xs[i];
        if (inj) xs[i] = x;
        ss += x * x;
    }
    ss = bsum(ss);
    float r = rsqrtf(ss / h + eps);
#pragma unroll
    for (int u = 0; u < 4; ++u)
    {
        int i = threadIdx.x + u * blockDim.x;
        if (i < h) normed[(size_t) g * h + i] = v[u] * r * (1.f + ldw(w, wtype, (size_t) g * h + i));
    }
    for (int i = threadIdx.x + 4 * blockDim.x; i < h; i += blockDim.x) normed[(size_t) g * h + i] = xs[i] * r * (1.f + ldw(w, wtype, (size_t) g * h + i));
}

// Rows [0, n_down) of w_down -> down[r] = silu(dot / div); rows of w_inj (n_inj, may be 0) -> inj[r] = dot.
// A block per row (whole-block reduction as gemv_rows_v). grid n_down + n_inj, 256 thr.
// HC down + inject kernels: `wtype` packs the down weight's type (low byte) and the inject weight's type + 1 (next
// byte, 0 = same as down) — WORKPLAN Q3: down / up int8 from the file's Q8_0 (wtype 3), inject exact bf16 (wtype 1).
__device__ __forceinline__ int hc_wt(int packed, bool inj)
{
    const int i = packed >> 8;
    return inj && i ? i - 1 : (packed & 255);
}
extern "C" __global__ void hc_down_inj(const void* __restrict__ w_down, const void* __restrict__ w_inj, int wtype,
                                       const float* __restrict__ x, float* __restrict__ down, float* __restrict__ inj,
                                       int in, int n_down, int n_inj, float div)
{
    __shared__ float red[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int row = blockIdx.x;
    bool is_inj = row >= n_down;
    const void* w = is_inj ? w_inj : w_down;
    int r = is_inj ? row - n_down : row, out = is_inj ? n_inj : n_down;
    int nv = in / 8;
    float acc = 0.f;
    float wf[8];
    for (int v = threadIdx.x; v < nv; v += blockDim.x)
    {
        load_w8(w, hc_wt(wtype, is_inj), r, in, out, v, wf);
        const float4 xa = ((const float4*) x)[2 * v], xb = ((const float4*) x)[2 * v + 1];
        acc += wf[0] * xa.x + wf[1] * xa.y + wf[2] * xa.z + wf[3] * xa.w + wf[4] * xb.x + wf[5] * xb.y + wf[6] * xb.z + wf[7] * xb.w;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float s = 0.f;
        for (int i = 0; i < nw; ++i) s += red[i];
        if (is_inj) inj[r] = s;
        else down[r] = silu_(s / div);
    }
}

// mixed[i] = mean_s sigmoid(W_up[s*h+i] . a) * normed[s*h+i]; a warp per i (rows reduced as gemv_rows_v's warp mode).
// grid h / 8, 256 thr.
extern "C" __global__ void hc_up_mix(const void* __restrict__ w, int wtype, const float* __restrict__ a, const float* __restrict__ normed,
                                     float* __restrict__ mixed, int in, int h, int hc)
{
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int i = blockIdx.x * nw + warp;
    if (i >= h) return;
    int nv = in / 8, out = h * hc;
    float m = 0.f;
    float wf[8];
    for (int s = 0; s < hc; ++s)
    {
        int row = s * h + i;
        float acc = 0.f;
        for (int v = lane; v < nv; v += 32)
        {
            load_w8(w, wtype, row, in, out, v, wf);
            const float4 xa = ((const float4*) a)[2 * v], xb = ((const float4*) a)[2 * v + 1];
            acc += wf[0] * xa.x + wf[1] * xa.y + wf[2] * xa.z + wf[3] * xa.w + wf[4] * xb.x + wf[5] * xb.y + wf[6] * xb.z + wf[7] * xb.w;
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
        m += sigm(acc) * normed[row];
    }
    if (lane == 0) mixed[i] = m / hc;
}

// ------------------------------------------------------------------------------------------------ deduplicated multi-row MoE
// Verify rows share experts: each distinct routed expert of a layer (plus the shared expert) is read once and applied
// to all T rows. Matrix j's rows are entries e = j * T + r. Per-row arithmetic equals the single-row path.

// One block (>= t*nr+1 threads). uniq slots [0, U-1): distinct routed experts in first-occurrence order (rest unused:
// phase 7, skipped by every phase-0/1 kernel); slot U-1: shared expert. pos[r*nr+k] = slot of row r's k-th expert;
// rec[r*nr+k] = its staging record (as moe_build_desc's stage_rec); uniq_id / uniq_rec feed moe_stage.
extern "C" __global__ void moe_desc_uniq(const int* __restrict__ idx, const int* __restrict__ resid,
                                         const Exl3Desc* __restrict__ sdesc, const unsigned long long* __restrict__ range_off,
                                         unsigned long long store_dev, const unsigned long long* __restrict__ slot_tab, unsigned long long slot_bytes,
                                         const Exl3Desc* __restrict__ shared3, int l, int n_exp, int nr, int t_rows,
                                         Exl3Desc* __restrict__ gu, Exl3Desc* __restrict__ dn, int* __restrict__ pos, int* __restrict__ rec,
                                         int* __restrict__ uniq_id, int* __restrict__ uniq_rec,
                                         int* __restrict__ stage_ctr, int n_stage, const unsigned long long* __restrict__ stage_tab,
                                         const int* __restrict__ cpu_tab, int cpu_cap, int cpu_frac_milli,
                                         int p1_max, Exl3Desc* __restrict__ gu1, Exl3Desc* __restrict__ dn1, int* __restrict__ p1_j)
{
    // p1_max > 0 (D.S.W10 M1, compacted phase 1): at most p1_max staged experts per layer (later misses stay phase 0,
    // read zero-copy from the pinned store, the same arithmetic); the staged ones also go to compact tables gu1 [gate
    // 0..p1_max | up p1_max..2 p1_max], dn1 [p1_max] with p1_j[k] = their uniq slot (-1 / phase 7 when unused).
    __shared__ int ids[128];
    __shared__ int nu;
    __shared__ int cpu_n;
    __shared__ int lp1;
    __shared__ int nrows[128], pick[128];
    if (threadIdx.x == 0) { cpu_n = 0; lp1 = 0; }
    __syncthreads();
    int U = t_rows * nr + 1, tid = threadIdx.x;
    // First-occurrence dedup in parallel (same slot order as a sequential scan): entry q is new if no earlier entry
    // has its expert; its slot = number of new entries before it; repeats take the slot of their first occurrence.
    __shared__ int first_of[128], slot_of[128];
    int nq = t_rows * nr;
    if (tid < nq)
    {
        int e = idx[tid], f = tid;
        for (int i = 0; i < tid; ++i)
            if (idx[i] == e) { f = i; break; }
        first_of[tid] = f;
    }
    __syncthreads();
    if (tid < 32)
    {
        int base = 0;
        for (int q0 = 0; q0 < nq; q0 += 32)
        {
            int q = q0 + tid;
            bool isnew = q < nq && first_of[q] == q;
            unsigned m = __ballot_sync(0xffffffff, isnew);
            int sl = base + __popc(m & ((1u << tid) - 1u));
            if (isnew) { slot_of[q] = sl; ids[sl] = idx[q]; }
            base += __popc(m);
        }
        if (tid == 0) nu = base;
    }
    __syncthreads();
    if (tid < nq) pos[tid] = slot_of[first_of[tid]];
    if (tid < 128) { nrows[tid] = 0; pick[tid] = 0; }
    __syncthreads();
    if (tid < nq) atomicAdd(&nrows[slot_of[first_of[tid]]], 1);
    __syncthreads();
    // Balanced split (L-060): the CPU takes k = min(cap, round(frac * M)) of the layer's M unique misses, the CPU-tier
    // ones used by the fewest rows first (CPU cost grows with rows, the GPU's barely).
    if (cpu_tab && cpu_frac_milli >= 0 && tid == 0)
    {
        int m = 0;
        for (int q = 0; q < nu; ++q) m += resid[(size_t) l * n_exp + ids[q]] < 0;
        // cpu_frac_milli >= 10000: Strata's --pcie-frac rule (BESPOKE_PCIE_FRAC = (v - 10000) / 1000, cuda L-165): PCIe takes
        // floor(M * frac), the CPU the rest
        int k = min(cpu_cap, cpu_frac_milli >= 10000 ? m - m * (cpu_frac_milli - 10000) / 1000 : (m * cpu_frac_milli + 500) / 1000);
        for (int r = 1; r <= t_rows && k > 0; ++r)
            for (int q = 0; q < nu && k > 0; ++q)
            {
                size_t key = (size_t) l * n_exp + ids[q];
                if (nrows[q] == r && resid[key] < 0 && cpu_tab[key] >= 0) { pick[q] = 1; --k; }
            }
    }
    __syncthreads();
    if (tid < U)
    {
        Exl3Desc g, u, d;
        if (tid == U - 1) { g = shared3[0]; u = shared3[1]; d = shared3[2]; g.phase = u.phase = d.phase = 0; }
        else if (tid < nu)
        {
            int e = ids[tid];
            size_t key = (size_t) l * n_exp + e;
            g = sdesc[key * 3]; u = sdesc[key * 3 + 1]; d = sdesc[key * 3 + 2];
            int slot = resid[key];
            unsigned long long to = 0;
            int ph = 0, sr;
            bool force = cpu_tab && cpu_frac_milli == 2000 && cpu_tab[key] >= 0;   // BESPOKE_CPU_FORCE (step 4)
            if (force) { sr = -3; ph = 2; }
            else if (slot >= 0) { to = slot_tab[slot]; sr = -2; }
            else if (cpu_tab && cpu_frac_milli != 2000 && (cpu_frac_milli >= 0 ? pick[tid] == 1 : (cpu_tab[key] >= 0 && atomicAdd(&cpu_n, 1) < cpu_cap)))
            { sr = -3; ph = 2; }   // CPU tier (L-046 / L-060)
            else
            {
                const int kq = p1_max > 0 ? atomicAdd(&lp1, 1) : 0;
                if (p1_max > 0 && kq >= p1_max) sr = -1;   // over the layer's compact capacity: zero-copy, phase 0
                else
                {
                    int ss = atomicAdd(stage_ctr, 1);
                    if (ss < n_stage) { to = stage_tab[ss]; sr = ss; ph = 1; }
                    else sr = -1;
                    if (p1_max > 0) p1_j[kq] = ph == 1 ? tid : -1;
                }
            }
            uniq_id[tid] = e;
            uniq_rec[tid] = sr;
            if (tid == 0) for (int q = nu; q < U - 1; ++q) uniq_rec[q] = -9;   // unused slots (cpu_post_rows scans them)
            g.phase = u.phase = d.phase = ph;
            if (to)
            {
                unsigned long long from = store_dev + range_off[key];
                Exl3Desc* ds[3] = {&g, &u, &d};
                for (int i = 0; i < 3; ++i)
                {
                    ds[i]->trellis = (const uint16_t*) ((unsigned long long) ds[i]->trellis - from + to);
                    ds[i]->suh = (const half*) ((unsigned long long) ds[i]->suh - from + to);
                    ds[i]->svh = (const half*) ((unsigned long long) ds[i]->svh - from + to);
                }
            }
        }
        else
        {
            g = shared3[0]; u = shared3[1]; d = shared3[2];
            g.phase = u.phase = d.phase = 7;
            uniq_id[tid] = 0;
            uniq_rec[tid] = -2;
        }
        gu[tid] = g;
        gu[U + tid] = u;
        dn[tid] = d;
    }
    __syncthreads();
    if (tid < t_rows * nr) rec[tid] = uniq_rec[pos[tid]];
    if (p1_max > 0 && tid < p1_max)
    {
        // Compact phase-1 tables: entry k = the k-th staged expert's descriptors, else a skipped (phase 7) entry.
        const int n1 = min(lp1, p1_max);
        const int j = tid < n1 ? p1_j[tid] : -1;
        if (tid >= n1) p1_j[tid] = -1;
        Exl3Desc g, u, d;
        if (j >= 0) { g = gu[j]; u = gu[U + j]; d = dn[j]; }
        else { g = shared3[0]; u = shared3[1]; d = shared3[2]; g.phase = u.phase = d.phase = 7; }
        gu1[tid] = g;
        gu1[p1_max + tid] = u;
        dn1[tid] = d;
    }
}

// Compacted phase 1 (D.S.W10 M1): the down outputs of the compact entries into their uniq slots' rows of yd
// (entry k -> slot p1_j[k]; rows e = slot * T + r). grid (p1_max * T), 256 threads.
extern "C" __global__ void p1_scatter(const float* __restrict__ yc, float* __restrict__ yd, const int* __restrict__ p1_j, int T, int h)
{
    const int k = blockIdx.x / T, r = blockIdx.x % T;
    const int j = p1_j[k];
    if (j < 0) return;
    const float* src = yc + ((size_t) k * T + r) * h;
    float* dst = yd + ((size_t) j * T + r) * h;
    for (int i = threadIdx.x; i < h; i += blockDim.x) dst[i] = src[i];
}

// xr[e] = H128(x_e ∘ suh_{e/T}), x_e = x + (e % T) * s_row + (e / T) * s_mat. grid (k/128, U*T), 128 thr.
extern "C" __global__ void rot_in_rows(const Exl3Desc* __restrict__ desc, const float* __restrict__ x, int s_row, int s_mat,
                                       float* __restrict__ xr, int xr_stride, int phase, int T)
{
    __shared__ float s[128];
    int e = blockIdx.y, j = e / T, r = e % T, t = threadIdx.x, off = blockIdx.x * 128;
    const Exl3Desc d = desc[j];
    if (off >= d.k || d.phase != phase) return;
    s[t] = x[(size_t) r * s_row + (size_t) j * s_mat + off + t] * __half2float(d.suh[off + t]);
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float a = s[t], b = s[t ^ h];
        __syncthreads();
        s[t] = (t & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    xr[(size_t) e * xr_stride + off + t] = s[t] * 0.08838834764831845f;
}

// y[e] = svh_{e/T} ∘ H128(sum_splits part[e]). grid (n/128, U*T), 128 thr.
extern "C" __global__ void rot_out_rows(const Exl3Desc* __restrict__ desc, const float* __restrict__ part, int part_stride,
                                        int splits, float* __restrict__ y, int y_stride, int phase, int T)
{
    __shared__ float s[128];
    int e = blockIdx.y, j = e / T, t = threadIdx.x, off = blockIdx.x * 128;
    const Exl3Desc d = desc[j];
    if (off >= d.n || d.phase != phase) return;
    float v = 0.f;
    for (int sp = 0; sp < splits; ++sp) v += part[((size_t) e * splits + sp) * part_stride + off + t];
    s[t] = v;
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float a = s[t], b = s[t ^ h];
        __syncthreads();
        s[t] = (t & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    y[(size_t) e * y_stride + off + t] = s[t] * 0.08838834764831845f * __half2float(d.svh[off + t]);
}

// a[j*T + r] = silu(y[j*T + r]) * y[(U + j)*T + r] (gate slots j < U, up slots U + j).
extern "C" __global__ void swiglu_uniq(const float* __restrict__ y, float* __restrict__ a, int U, int n, int T,
                                       const Exl3Desc* __restrict__ desc, int phase)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) U * T * n) return;
    int e = idx / n, i = idx % n, j = e / T;
    if (desc[j].phase != phase) return;
    a[idx] = silu_(y[(size_t) e * n + i]) * y[(size_t) (U * T + e) * n + i];
}

// out[r] = sum_k w[r][k] yd[pos[r][k]*T + r] + sigmoid(g[r]) yd[(U-1)*T + r] (same order as moe_combine_rows2).
extern "C" __global__ void combine_uniq(const float* __restrict__ yd, const float* __restrict__ w, const float* __restrict__ g,
                                        const int* __restrict__ pos, float* __restrict__ out, int nr, int n, int T, int U, int g_stride)
{
    // g_stride: row stride of the shared-expert gate logits (D.S.W10 M3: 513, read from the router's output); 0 = 1.
    const int gs = g_stride > 0 ? g_stride : 1;
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) T * n) return;
    int r = idx / n, i = idx % n;
    float acc = 0.f;
    for (int k = 0; k < nr; ++k) acc += w[r * nr + k] * yd[((size_t) pos[r * nr + k] * T + r) * n + i];
    out[idx] = acc + sigm(g[(size_t) r * gs]) * yd[((size_t) (U - 1) * T + r) * n + i];
}

// v9 over T rows: matrix j = blockIdx.y applied to xr rows e = j*T + r (each row's sums as batch_gemv9).
template <int KA, int HALF, int T>
__device__ __forceinline__ void gemv9r_body(const Exl3Desc& d, const half2* __restrict__ sxh, int span8, float (*red)[4][16], int nt,
                                            int kt0, int kt1, float* __restrict__ part, int j, int splits, int split, int part_stride)
{
    int tiles_n = d.n / 16;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16;
    int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    int w_first = s_first >> 5, st0 = s_first & 31;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int q = lane & 3;
    float acc0[T], acc1[T];
#pragma unroll
    for (int r = 0; r < T; ++r) { acc0[r] = 0.f; acc1[r] = 0.f; }
    const uint32_t* base = (const uint32_t*) d.trellis;
    int kt = kt0 + warp;
    // Ring of PD tiles in flight per warp (small low-bit tiles need depth to keep enough bytes outstanding).
    constexpr int PD = 4;
    uint32_t b0[PD], b1[PD];
#pragma unroll
    for (int i = 0; i < PD; ++i)
    {
        int kq = kt + i * 4;
        b0[i] = 0u; b1[i] = 0u;
        if (kq < kt1)
        {
            const uint32_t* tp = base + ((size_t) kq * tiles_n + nt) * nwords;
            b0[i] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[i] = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
    }
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = b0[0], w1 = b1[0];
#pragma unroll
        for (int i = 0; i < PD - 1; ++i) { b0[i] = b0[i + 1]; b1[i] = b1[i + 1]; }
        int kn = kt + PD * 4;
        b0[PD - 1] = 0u; b1[PD - 1] = 0u;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * nwords;
            b0[PD - 1] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[PD - 1] = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t A, B, C;
        if (nwords > 32)
        {
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
            uint32_t b0 = __shfl_sync(0xffffffff, w0, wi1 & 31), b1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
            uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
            A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? b1 : b0; C = wi2 >= 32 ? c1 : c0;
        }
        else
        {
            A = __shfl_sync(0xffffffff, w0, wi0);
            B = __shfl_sync(0xffffffff, w0, wi1);
            C = __shfl_sync(0xffffffff, w0, wi2);
        }
        uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
        half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
        half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
        half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
        half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
#pragma unroll
        for (int r = 0; r < T; ++r)
        {
            const half2* xs = sxh + r * span8 + (kt - kt0) * 8;
            half2 x01 = xs[q], x89 = xs[4 + q];
            half2 h0 = __hfma2(d23, x89, __hmul2(d01, x01));
            half2 h1 = __hfma2(d67, x89, __hmul2(d45, x01));
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            acc0[r] += f0.x + f0.y;
            acc1[r] += f1.x + f1.y;
        }
    }
#pragma unroll
    for (int r = 0; r < T; ++r)
    {
        float a0 = acc0[r], a1 = acc1[r];
        a0 += __shfl_xor_sync(0xffffffff, a0, 1);
        a0 += __shfl_xor_sync(0xffffffff, a0, 2);
        a1 += __shfl_xor_sync(0xffffffff, a1, 1);
        a1 += __shfl_xor_sync(0xffffffff, a1, 2);
        if ((lane & 3) == 0)
        {
            int c = lane >> 2;
            red[r][warp][c] = a0;
            red[r][warp][c + 8] = a1;
        }
    }
    __syncthreads();
    if (threadIdx.x < 16 * T)
    {
        int r = threadIdx.x >> 4, c = threadIdx.x & 15;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) s += red[r][w][c];
        part[((size_t) (j * T + r) * splits + split) * part_stride + nt * 16 + c] = s;
    }
}

template <int T>
__device__ __forceinline__ void gemv9r(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                       float* __restrict__ part, int part_stride, int splits, int phase)
{
    extern __shared__ float sx[];
    __shared__ float red[T][4][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || d.phase != phase) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    int span8 = (kt1 - kt0) * 8;
    half2* sxh = (half2*) sx;
    {
        int n4 = span8 / 2;
#pragma unroll
        for (int r = 0; r < T; ++r)
        {
            const float4* xj = (const float4*) (xr + (size_t) (j * T + r) * xr_stride + kt0 * 16);
#pragma unroll 4
            for (int i = threadIdx.x; i < n4; i += blockDim.x)
            {
                float4 v = xj[i];
                sxh[r * span8 + 2 * i] = __floats2half2_rn(v.x, v.y);
                sxh[r * span8 + 2 * i + 1] = __floats2half2_rn(v.z, v.w);
            }
        }
    }
    __syncthreads();
    switch (d.half_k * 16 + d.ka)
    {
#define G9R(KA, H) case H * 16 + KA: gemv9r_body<KA, H, T>(d, sxh, span8, red, nt, kt0, kt1, part, j, splits, split, part_stride); break;
        G9R(2, 0) G9R(3, 0) G9R(4, 0) G9R(5, 0) G9R(6, 0) G9R(7, 0) G9R(8, 0)
        G9R(1, 1) G9R(2, 1) G9R(3, 1) G9R(4, 1)
#undef G9R
        default: __trap();
    }
}
#define GEMV9R(T) extern "C" __global__ void batch_gemv9_rows_##T(const Exl3Desc* __restrict__ d, const float* __restrict__ x, int xs, \
    float* __restrict__ p, int ps, int sp, int ph) { gemv9r<T>(d, x, xs, p, ps, sp, ph); }
GEMV9R(1) GEMV9R(2) GEMV9R(3) GEMV9R(4) GEMV9R(5) GEMV9R(6) GEMV9R(7) GEMV9R(8)
#undef GEMV9R

// ------------------------------------------------------------------------------------------------ QSA selection v2
// Same selection as qsa_select (top-k blocks by score, ties to the lower index, then the uncompressed tail), with a
// 4-pass radix select for the threshold and a parallel, scan-based output. One block of 1024 threads.
__device__ __forceinline__ int block_excl_scan1024(int v, int* total)
{
    __shared__ int wsum[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1)
    {
        int y = __shfl_up_sync(0xffffffff, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    if (warp == 0)
    {
        int w = wsum[lane];
        for (int o = 1; o < 32; o <<= 1)
        {
            int y = __shfl_up_sync(0xffffffff, w, o);
            if (lane >= o) w += y;
        }
        wsum[lane] = w;
    }
    __syncthreads();
    int before = (warp ? wsum[warp - 1] : 0) + x - v;
    *total = wsum[31];
    return before;
}

__device__ void qsa_select_core(const float* __restrict__ scores, int n, int pos, int k, int ratio, int* __restrict__ sel,
                                int* __restrict__ n_sel)
{
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s;
    __shared__ int kk_s;
    auto key = [](float f) { unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); };
    int tid = threadIdx.x;
    unsigned T = 0;
    bool all = k >= n;
    if (!all)
    {
        unsigned prefix = 0, mask = 0;
        int kk = k;
        for (int shift = 24; shift >= 0; shift -= 8)
        {
            for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
            __syncthreads();
            for (int i = tid; i < n; i += blockDim.x)
            {
                unsigned u = key(scores[i]);
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0)
            {
                int acc = 0;
                for (int b = 255; b >= 0; --b)
                {
                    if (acc + (int) hist[b] >= kk) { prefix_s = prefix | ((unsigned) b << shift); kk_s = kk - acc; break; }
                    acc += hist[b];
                }
            }
            __syncthreads();
            prefix = prefix_s;
            kk = kk_s;
            mask |= 255u << shift;
        }
        T = prefix;
    }
    // Contiguous chunk of blocks per thread.
    int per = (n + blockDim.x - 1) / blockDim.x;
    int b0 = min(n, tid * per), b1 = min(n, b0 + per);
    int gt = 0, eq = 0;
    if (!all)
        for (int b = b0; b < b1; ++b)
        {
            unsigned kb = key(scores[b]);
            gt += kb > T;
            eq += kb == T;
        }
    int above, ties_tot;
    int tie0 = block_excl_scan1024(eq, &ties_tot);
    (void) block_excl_scan1024(gt, &above);
    int ties_left = k - above;
    int taken = all ? (b1 - b0) : gt + min(max(ties_left - tie0, 0), eq);
    int m_tot;
    int m = block_excl_scan1024(taken, &m_tot) * ratio;
    int tr = tie0;
    for (int b = b0; b < b1; ++b)
    {
        bool take = all;
        if (!all)
        {
            unsigned kb = key(scores[b]);
            take = kb > T || (kb == T && tr++ < ties_left);
        }
        if (take)
        {
            for (int t = 0; t < ratio; ++t) sel[m + t] = b * ratio + t;
            m += ratio;
        }
    }
    int base = m_tot * ratio, tail0 = n * ratio;
    for (int t = tail0 + tid; t <= pos; t += blockDim.x) sel[base + (t - tail0)] = t;
    if (tid == 0) *n_sel = base + max(0, pos - tail0 + 1);
}

extern "C" __global__ void qsa_select2(const float* __restrict__ scores, const int* __restrict__ prm, int k, int ratio,
                                       int* __restrict__ sel, int* __restrict__ n_sel)
{
    qsa_select_core(scores, prm[3], prm[0], k, ratio, sel, n_sel);
}

extern "C" __global__ void qsa_select2_r(const float* __restrict__ scores, int nb_max, const int* __restrict__ prm, int k, int ratio,
                                         int* __restrict__ sel, int sel_stride, int* __restrict__ n_sel)
{
    int r = blockIdx.x;
    qsa_select_core(scores + (size_t) r * nb_max, prm[8 * r + 3], prm[8 * r], k, ratio, sel + (size_t) r * sel_stride, n_sel + r);
}

// Rows variant (prefill / verify): row blockIdx.x at position p0 + row; dense below the budget. 1024 thr.
extern "C" __global__ void qsa_select_rows2(const float* __restrict__ scores, int nb_max, int k, int ratio, int p0, int budget,
                                            int* __restrict__ sel, int sel_stride, int* __restrict__ n_sel)
{
    int t = blockIdx.x, pos = p0 + t;
    int* out = sel + (size_t) t * sel_stride;
    if (pos + 1 <= budget)
    {
        for (int i = threadIdx.x; i <= pos; i += blockDim.x) out[i] = i;
        if (threadIdx.x == 0) n_sel[t] = pos + 1;
        return;
    }
    qsa_select_core(scores + (size_t) t * nb_max, (pos + 1) / ratio, pos, k, ratio, out, n_sel + t);
}

// ------------------------------------------------------------------------------------------------ QSA selection v3
// Bit-identical to qsa_select_core (top-k blocks by score, ties to lower index, ascending index order, then tail),
// eliminating stride-64 uncoalesced reads, thread-0 serial loops, and unaggregated SMEM atomics:
//   Pass 1: 12-bit top radix (4096 buckets, coalesced float4 loads + warp-aggregated __match_any_sync atomics + parallel scan)
//   Pass 2: collect matching top-12 candidates into SMEM (<= 4096) and finish 12+8 bit radix in SMEM (0 global reads),
//           with coalesced global fallback if > 4096 candidates share the winning top-12 bucket
//   Pass 3: coalesced 1024-wide tiled emit in ascending block order with warp-ballot scans + int4 stores (ratio == 4).
__device__ __forceinline__ unsigned qsa_key(float f)
{
    unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ void qsa_hist_add(unsigned* hist, unsigned b)
{
    unsigned m = __match_any_sync(__activemask(), b);
    int leader = __ffs(m) - 1;
    if ((threadIdx.x & 31) == leader) atomicAdd(&hist[b], (unsigned) __popc(m));
}

// Parallel descending find-kth across 4096 buckets in `hist[0..4095]` (1024 threads, 4 buckets/thread).
__device__ __forceinline__ void qsa_find_kth_4096(const unsigned* hist, int kk, unsigned* wsum,
                                                  unsigned* out_b, int* out_kk, int* out_above)
{
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int d0 = 4095 - 4 * tid;
    unsigned c0 = hist[d0], c1 = hist[d0 - 1], c2 = hist[d0 - 2], c3 = hist[d0 - 3];
    unsigned sum4 = c0 + c1 + c2 + c3;
    unsigned x = sum4;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        unsigned y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    if (warp == 0)
    {
        unsigned w = wsum[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            unsigned y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        wsum[lane] = w;
    }
    __syncthreads();
    int excl = (int) ((warp ? wsum[warp - 1] : 0u) + x - sum4);
    if (excl < kk && excl + (int) sum4 >= kk)
    {
        int acc = excl;
        unsigned b;
        if (acc + (int) c0 >= kk) b = (unsigned) d0;
        else if ((acc += (int) c0) + (int) c1 >= kk) b = (unsigned) (d0 - 1);
        else if ((acc += (int) c1) + (int) c2 >= kk) b = (unsigned) (d0 - 2);
        else { acc += (int) c2; b = (unsigned) (d0 - 3); }
        *out_b = b;
        *out_kk = kk - acc;
        *out_above = acc;
    }
    __syncthreads();
}

// Parallel descending find-kth across 256 buckets in `hist[0..255]` (first 256 threads).
__device__ __forceinline__ void qsa_find_kth_256(const unsigned* hist, int kk, unsigned* wsum,
                                                 unsigned* out_b, int* out_above)
{
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    unsigned c = tid < 256 ? hist[255 - tid] : 0u;
    unsigned x = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        unsigned y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31 && warp < 8) wsum[warp] = x;
    __syncthreads();
    if (warp == 0 && lane < 8)
    {
        unsigned w = wsum[lane];
#pragma unroll
        for (int o = 1; o < 8; o <<= 1)
        {
            unsigned y = __shfl_up_sync(0xffu, w, o);
            if (lane >= o) w += y;
        }
        wsum[lane] = w;
    }
    __syncthreads();
    if (tid < 256)
    {
        int excl = (int) ((warp ? wsum[warp - 1] : 0u) + x - c);
        if (excl < kk && excl + (int) c >= kk)
        {
            *out_b = (unsigned) (255 - tid);
            *out_above = excl;
        }
    }
    __syncthreads();
}

// Parallel bitonic sort ascending on arr[0..np2-1] (np2 power of 2, 1024 threads).
__device__ __forceinline__ void qsa_bitonic_sort_asc(int* arr, int np2)
{
    const int tid = threadIdx.x;
    for (int sz = 2; sz <= np2; sz <<= 1)
    {
        for (int st = sz >> 1; st > 0; st >>= 1)
        {
            for (int p = tid; p < (np2 >> 1); p += 1024)
            {
                int lo = p & (st - 1);
                int i = ((p - lo) << 1) + lo;
                int j = i + st;
                bool dir = (i & sz) == 0;
                int a = arr[i], b = arr[j];
                if ((a > b) == dir)
                {
                    arr[i] = b;
                    arr[j] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ void qsa_select_core_v3(const float* __restrict__ scores, int n, int pos, int k, int ratio, int* __restrict__ sel,
                                   int* __restrict__ n_sel)
{
    constexpr int MAX_CAND = 3072;
    constexpr int MAX_WIN = 1024;
    __shared__ unsigned hist[4096];        // 16 KB (also reused as eq_b[<=4096] for tie sorting)
    __shared__ unsigned cand_u[MAX_CAND];  // 12 KB
    __shared__ int cand_b[MAX_CAND];       // 12 KB
    __shared__ int win[MAX_WIN];           //  4 KB
    __shared__ unsigned wsum[2][32];
    __shared__ unsigned b_s, cand_n, win_n;
    __shared__ int kk_s, above_s;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (k >= n)
    {
        if (ratio == 4 && (((uintptr_t) sel) & 15) == 0)
        {
            int4* sel4 = (int4*) sel;
            for (int b = tid; b < n; b += 1024)
                sel4[b] = make_int4(4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3);
        }
        else
        {
            for (int b = tid; b < n; b += 1024)
                for (int j = 0; j < ratio; ++j) sel[b * ratio + j] = b * ratio + j;
        }
        int base = n * ratio;
        for (int t = base + tid; t <= pos; t += 1024) sel[t] = t;
        if (tid == 0) *n_sel = base + max(0, pos - base + 1);
        return;
    }

    // Pass 1: 12-bit top radix (bits 31..20), coalesced float4 loads + warp-aggregated SMEM atomics.
#pragma unroll
    for (int i = 0; i < 4; ++i) hist[tid + i * 1024] = 0u;
    __syncthreads();
    const bool vec4 = (((uintptr_t) scores) & 15) == 0;
    const int n4 = vec4 ? (n >> 2) : 0;
    if (vec4)
    {
        const float4* s4 = (const float4*) scores;
        for (int i = tid; i < n4; i += 1024)
        {
            float4 v = s4[i];
            qsa_hist_add(hist, qsa_key(v.x) >> 20);
            qsa_hist_add(hist, qsa_key(v.y) >> 20);
            qsa_hist_add(hist, qsa_key(v.z) >> 20);
            qsa_hist_add(hist, qsa_key(v.w) >> 20);
        }
    }
    for (int i = n4 * 4 + tid; i < n; i += 1024)
        qsa_hist_add(hist, qsa_key(scores[i]) >> 20);
    __syncthreads();

    qsa_find_kth_4096(hist, k, wsum[0], &b_s, &kk_s, &above_s);
    const unsigned top12 = b_s;
    int kk = kk_s;
    int above = above_s;
    const unsigned top_cnt = hist[top12];
    __syncthreads();  // WAR fence before hist[] is cleared in fallback or fast-path Pass 2a

    if (top_cnt <= (unsigned) MAX_CAND && k <= MAX_WIN)
    {
        // 2-pass fast path: a single coalesced float4 sweep gathers all strictly-above winners into win[]
        // and all top12 candidates (u & 0xfffff, idx) into cand_u/cand_b, then resolves the remaining 20 bits,
        // ties, and ascending index order purely in SMEM (only 2 global reads of scores total).
        if (tid == 0) { cand_n = 0u; win_n = 0u; }
        __syncthreads();
        auto inspect = [&](unsigned u, int idx) {
            unsigned hi = u >> 20;
            unsigned am = __activemask();
            if (!__ballot_sync(am, hi >= top12)) return;
            bool is_gt = hi > top12;
            bool is_eq = hi == top12;
            unsigned gbm = __ballot_sync(am, is_gt);
            if (gbm)
            {
                int ld = __ffs(gbm) - 1;
                unsigned bw = 0u;
                if (lane == ld) bw = atomicAdd(&win_n, (unsigned) __popc(gbm));
                bw = __shfl_sync(__activemask(), bw, ld);
                if (is_gt) win[bw + __popc(gbm & ((1u << lane) - 1u))] = idx;
            }
            unsigned ebm = __ballot_sync(__activemask(), is_eq);
            if (ebm)
            {
                int ld = __ffs(ebm) - 1;
                unsigned bc = 0u;
                if (lane == ld) bc = atomicAdd(&cand_n, (unsigned) __popc(ebm));
                bc = __shfl_sync(__activemask(), bc, ld);
                if (is_eq)
                {
                    unsigned p = bc + __popc(ebm & ((1u << lane) - 1u));
                    cand_u[p] = u & 0xfffffu;
                    cand_b[p] = idx;
                }
            }
        };
        if (vec4)
        {
            const float4* s4 = (const float4*) scores;
            for (int i = tid; i < n4; i += 1024)
            {
                float4 v = s4[i];
                int b0 = i * 4;
                inspect(qsa_key(v.x), b0);
                inspect(qsa_key(v.y), b0 + 1);
                inspect(qsa_key(v.z), b0 + 2);
                inspect(qsa_key(v.w), b0 + 3);
            }
        }
        for (int i = n4 * 4 + tid; i < n; i += 1024)
            inspect(qsa_key(scores[i]), i);
        __syncthreads();
        const int nc = (int) cand_n;

        // Pass 2a (SMEM): bits 19..8
#pragma unroll
        for (int i = 0; i < 4; ++i) hist[tid + i * 1024] = 0u;
        __syncthreads();
        for (int i = tid; i < nc; i += 1024) qsa_hist_add(hist, cand_u[i] >> 8);
        __syncthreads();
        qsa_find_kth_4096(hist, kk, wsum[1], &b_s, &kk_s, &above_s);
        const unsigned mid12 = b_s;
        kk = kk_s;
        above += above_s;

        // Pass 2b (SMEM): bits 7..0
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < nc; i += 1024)
        {
            unsigned c = cand_u[i];
            if ((c >> 8) == mid12) qsa_hist_add(hist, c & 255u);
        }
        __syncthreads();
        qsa_find_kth_256(hist, kk, wsum[0], &b_s, &above_s);
        const unsigned bot8 = b_s;
        above += above_s;
        const unsigned T20 = (mid12 << 8) | bot8;
        const int ties_left = k - above;
        const int eq_tot = (int) hist[bot8];

        // Collect strictly-above candidates (> T20) from cand[] into win[].
        for (int i = tid; i < nc; i += 1024)
        {
            bool is_gt = cand_u[i] > T20;
            unsigned gbm = __ballot_sync(__activemask(), is_gt);
            if (gbm)
            {
                int ld = __ffs(gbm) - 1;
                unsigned bw = 0u;
                if (lane == ld) bw = atomicAdd(&win_n, (unsigned) __popc(gbm));
                bw = __shfl_sync(__activemask(), bw, ld);
                if (is_gt) win[bw + __popc(gbm & ((1u << lane) - 1u))] = cand_b[i];
            }
        }
        __syncthreads();

        // Collect == T20 ties (lowest block indices first).
        if (ties_left > 0)
        {
            if (eq_tot == ties_left)
            {
                for (int i = tid; i < nc; i += 1024)
                {
                    bool is_eq = cand_u[i] == T20;
                    unsigned ebm = __ballot_sync(__activemask(), is_eq);
                    if (ebm)
                    {
                        int ld = __ffs(ebm) - 1;
                        unsigned bw = 0u;
                        if (lane == ld) bw = atomicAdd(&win_n, (unsigned) __popc(ebm));
                        bw = __shfl_sync(__activemask(), bw, ld);
                        if (is_eq) win[bw + __popc(ebm & ((1u << lane) - 1u))] = cand_b[i];
                    }
                }
                __syncthreads();
            }
            else
            {
                // Reuse hist[0..4095] as int eq_b[] to gather and sort ties by ascending index.
                int* eq_b = (int*) hist;
                if (tid == 0) cand_n = 0u;
                __syncthreads();
                for (int i = tid; i < nc; i += 1024)
                {
                    bool is_eq = cand_u[i] == T20;
                    unsigned ebm = __ballot_sync(__activemask(), is_eq);
                    if (ebm)
                    {
                        int ld = __ffs(ebm) - 1;
                        unsigned be = 0u;
                        if (lane == ld) be = atomicAdd(&cand_n, (unsigned) __popc(ebm));
                        be = __shfl_sync(__activemask(), be, ld);
                        if (is_eq) eq_b[be + __popc(ebm & ((1u << lane) - 1u))] = cand_b[i];
                    }
                }
                __syncthreads();
                int neq = (int) cand_n;
                int np2 = 1;
                while (np2 < neq) np2 <<= 1;
                for (int i = neq + tid; i < np2; i += 1024) eq_b[i] = 0x7fffffff;
                __syncthreads();
                qsa_bitonic_sort_asc(eq_b, np2);
                int wbase = (int) win_n;
                for (int i = tid; i < ties_left; i += 1024) win[wbase + i] = eq_b[i];
                __syncthreads();
            }
        }

        // Bitonic sort win[0..k-1] into exact ascending block index order.
        int np2 = 1;
        while (np2 < k) np2 <<= 1;
        for (int i = k + tid; i < np2; i += 1024) win[i] = 0x7fffffff;
        __syncthreads();
        qsa_bitonic_sort_asc(win, np2);

        // Coalesced int4 emit.
        if (ratio == 4 && (((uintptr_t) sel) & 15) == 0)
        {
            int4* sel4 = (int4*) sel;
            if (tid < k)
            {
                int b = win[tid];
                sel4[tid] = make_int4(4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3);
            }
        }
        else
        {
            if (tid < k)
            {
                int b = win[tid];
                for (int j = 0; j < ratio; ++j) sel[tid * ratio + j] = b * ratio + j;
            }
        }
        const int base_out = k * ratio, tail0 = n * ratio;
        for (int t = tail0 + tid; t <= pos; t += 1024) sel[base_out + (t - tail0)] = t;
        if (tid == 0) *n_sel = base_out + max(0, pos - tail0 + 1);
        return;
    }

    // Fallback for pathological heavy-tie (> 3072 items share top12) or k > 1024: exact coalesced tiled path.
#pragma unroll
    for (int i = 0; i < 4; ++i) hist[tid + i * 1024] = 0u;
    __syncthreads();
    for (int i = tid; i < n; i += 1024)
    {
        unsigned u = qsa_key(scores[i]);
        if ((u >> 20) == top12) qsa_hist_add(hist, (u >> 8) & 4095u);
    }
    __syncthreads();
    qsa_find_kth_4096(hist, kk, wsum[1], &b_s, &kk_s, &above_s);
    const unsigned mid12 = b_s;
    kk = kk_s;
    above += above_s;

    const unsigned top24 = (top12 << 12) | mid12;
    if (tid < 256) hist[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < n; i += 1024)
    {
        unsigned u = qsa_key(scores[i]);
        if ((u >> 8) == top24) qsa_hist_add(hist, u & 255u);
    }
    __syncthreads();
    qsa_find_kth_256(hist, kk, wsum[0], &b_s, &above_s);
    const unsigned T = (top12 << 20) | (mid12 << 8) | b_s;
    above += above_s;
    const int ties_left = k - above;
    int ties_used = 0, out_cursor = 0, buf = 0;
    const bool sel_vec4 = (ratio == 4) && ((((uintptr_t) sel) & 15) == 0);
    int4* sel4 = (int4*) sel;

    for (int base = 0; base < n; base += 1024)
    {
        const int b = base + tid;
        const bool inb = b < n;
        const unsigned kb = inb ? qsa_key(scores[b]) : 0u;
        bool take = inb && (kb > T);

        if (ties_used < ties_left)
        {
            const bool is_eq = inb && (kb == T);
            const unsigned eq_bm = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) wsum[buf][warp] = (unsigned) __popc(eq_bm);
            __syncthreads();
            if (warp == 0)
            {
                unsigned w = wsum[buf][lane];
#pragma unroll
                for (int o = 1; o < 32; o <<= 1)
                {
                    unsigned y = __shfl_up_sync(0xffffffffu, w, o);
                    if (lane >= o) w += y;
                }
                wsum[buf][lane] = w;
            }
            __syncthreads();
            const int eq_tot = (int) wsum[buf][31];
            if (is_eq)
            {
                const int eq_rank = (int) (warp ? wsum[buf][warp - 1] : 0u) + __popc(eq_bm & ((1u << lane) - 1u));
                if (ties_used + eq_rank < ties_left) take = true;
            }
            ties_used += eq_tot;
            buf ^= 1;
        }

        const unsigned tk_bm = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wsum[buf][warp] = (unsigned) __popc(tk_bm);
        __syncthreads();
        if (warp == 0)
        {
            unsigned w = wsum[buf][lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                unsigned y = __shfl_up_sync(0xffffffffu, w, o);
                if (lane >= o) w += y;
            }
            wsum[buf][lane] = w;
        }
        __syncthreads();
        const int tk_tot = (int) wsum[buf][31];
        if (take)
        {
            const int pos_blk = out_cursor + (int) (warp ? wsum[buf][warp - 1] : 0u) + __popc(tk_bm & ((1u << lane) - 1u));
            if (sel_vec4)
                sel4[pos_blk] = make_int4(4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3);
            else
                for (int j = 0; j < ratio; ++j) sel[pos_blk * ratio + j] = b * ratio + j;
        }
        out_cursor += tk_tot;
        buf ^= 1;
    }

    const int base_out = out_cursor * ratio, tail0 = n * ratio;
    for (int t = tail0 + tid; t <= pos; t += 1024) sel[base_out + (t - tail0)] = t;
    if (tid == 0) *n_sel = base_out + max(0, pos - tail0 + 1);
}

extern "C" __global__ void __launch_bounds__(1024, 1) qsa_select3(const float* __restrict__ scores, const int* __restrict__ prm, int k, int ratio,
                                       int* __restrict__ sel, int* __restrict__ n_sel)
{
    qsa_select_core_v3(scores, prm[3], prm[0], k, ratio, sel, n_sel);
}

extern "C" __global__ void __launch_bounds__(1024, 1) qsa_select3_r(const float* __restrict__ scores, int nb_max, const int* __restrict__ prm, int k, int ratio,
                                         int* __restrict__ sel, int sel_stride, int* __restrict__ n_sel)
{
    int r = blockIdx.x;
    qsa_select_core_v3(scores + (size_t) r * nb_max, prm[8 * r + 3], prm[8 * r], k, ratio, sel + (size_t) r * sel_stride, n_sel + r);
}

extern "C" __global__ void __launch_bounds__(1024, 1) qsa_select_rows3(const float* __restrict__ scores, int nb_max, int k, int ratio, int p0, int budget,
                                            int* __restrict__ sel, int sel_stride, int* __restrict__ n_sel)
{
    int t = blockIdx.x, pos = p0 + t;
    int* out = sel + (size_t) t * sel_stride;
    if (pos + 1 <= budget)
    {
        for (int i = threadIdx.x; i <= pos; i += 1024) out[i] = i;
        if (threadIdx.x == 0) n_sel[t] = pos + 1;
        return;
    }
    qsa_select_core_v3(scores + (size_t) t * nb_max, (pos + 1) / ratio, pos, k, ratio, out, n_sel + t);
}

// y[(r * hc + s) * h + i] += e[r * h + i] (MTP: the embedding branch added to every stream of every row).
extern "C" __global__ void add_bcast_streams(float* __restrict__ y, const float* __restrict__ e, int h, int hc, int n)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) n * hc * h) return;
    int i = idx % h;
    size_t r = idx / ((size_t) hc * h);
    y[idx] += e[r * h + i];
}

// ------------------------------------------------------------------------------------------------ EXL3 GEMV v10 (tensor cores)
// One mma.m16n8k16 per 16x16 tile per warp: the decoded tile (W^T, n x k) is the A fragment as decoded — a lane's
// windows 0..7 are (k 2t..2t+1 | +8, n g | +8), t = lane & 3, g = lane >> 2 — and up to 8 x rows are B's columns
// (column g = row g; zero above T). f32 accumulation across k-tiles in the C fragment. Every T in 1..8 costs the
// same; T = 1 and the verify rows run the same arithmetic per row (bit-identical between them).
// x rows of matrix j: xr + (j * T + r) * xr_stride; partials at ((j * T + r) * splits + split) * part_stride.
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t h2u(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// f16-accumulate mma (2x the f32-accumulate rate on GeForce Ampere): C = 2 regs of half2 (row g cols 2t..2t+1, row g+8).
__device__ __forceinline__ void mma16816h(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int KA, int HALF>
__device__ __forceinline__ void gemv10_body(const Exl3Desc& d, const half2* __restrict__ sxh, int span8, float (*red)[8][16], int nt,
                                            int kt0, int kt1, float* __restrict__ part, int j, int T, int splits, int split, int part_stride)
{
    int tiles_n = d.n / 16;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16;
    int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    int w_first = s_first >> 5, st0 = s_first & 31;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int q = lane & 3, g = lane >> 2;
    bool has_row = g < T;
    const half2* xg = sxh + (has_row ? g : 0) * span8;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t* base = (const uint32_t*) d.trellis;
    int kt = kt0 + warp;
    constexpr int PD = 4;
    uint32_t b0[PD], b1[PD];
#pragma unroll
    for (int i = 0; i < PD; ++i)
    {
        int kq = kt + i * 4;
        b0[i] = 0u; b1[i] = 0u;
        if (kq < kt1)
        {
            const uint32_t* tp = base + ((size_t) kq * tiles_n + nt) * nwords;
            b0[i] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[i] = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
    }
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = b0[0], w1 = b1[0];
#pragma unroll
        for (int i = 0; i < PD - 1; ++i) { b0[i] = b0[i + 1]; b1[i] = b1[i + 1]; }
        int kn = kt + PD * 4;
        b0[PD - 1] = 0u; b1[PD - 1] = 0u;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * nwords;
            b0[PD - 1] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[PD - 1] = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t A, B, C;
        if (nwords > 32)
        {
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
            uint32_t bb0 = __shfl_sync(0xffffffff, w0, wi1 & 31), bb1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
            uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
            A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? bb1 : bb0; C = wi2 >= 32 ? c1 : c0;
        }
        else
        {
            A = __shfl_sync(0xffffffff, w0, wi0);
            B = __shfl_sync(0xffffffff, w0, wi1);
            C = __shfl_sync(0xffffffff, w0, wi2);
        }
        uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
        half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
        half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
        half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
        half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
        const half2* xs = xg + (kt - kt0) * 8;
        uint32_t x01 = has_row ? h2u(xs[q]) : 0u, x89 = has_row ? h2u(xs[4 + q]) : 0u;
        mma16816(c, h2u(d01), h2u(d45), h2u(d23), h2u(d67), x01, x89);
    }
    // c: (n g, col 2q), (n g, col 2q+1), (n g+8, col 2q), (n g+8, col 2q+1).
    red[warp][2 * q][g] = c[0];
    red[warp][2 * q + 1][g] = c[1];
    red[warp][2 * q][g + 8] = c[2];
    red[warp][2 * q + 1][g + 8] = c[3];
    __syncthreads();
    if (threadIdx.x < 16 * T)
    {
        int r = threadIdx.x >> 4, cc = threadIdx.x & 15;
        float s = red[0][r][cc] + red[1][r][cc] + red[2][r][cc] + red[3][r][cc];
        part[((size_t) (j * T + r) * splits + split) * part_stride + nt * 16 + cc] = s;
    }
}

template <int KA, int HALF>
__device__ __forceinline__ void gemv10g_body(const Exl3Desc& d, const float* __restrict__ xrow0, int xr_stride, float (*red)[8][16], int nt,
                                            int kt0, int kt1, float* __restrict__ part, int j, int T, int splits, int split, int part_stride)
{
    int tiles_n = d.n / 16;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16;
    int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    int w_first = s_first >> 5, st0 = s_first & 31;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int q = lane & 3, g = lane >> 2;
    bool has_row = g < T;
    const float* xg = xrow0 + (size_t) (has_row ? g : 0) * xr_stride;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t* base = (const uint32_t*) d.trellis;
    int kt = kt0 + warp;
    constexpr int PD = 4;
    uint32_t b0[PD], b1[PD];
#pragma unroll
    for (int i = 0; i < PD; ++i)
    {
        int kq = kt + i * 4;
        b0[i] = 0u; b1[i] = 0u;
        if (kq < kt1)
        {
            const uint32_t* tp = base + ((size_t) kq * tiles_n + nt) * nwords;
            b0[i] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[i] = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
    }
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = b0[0], w1 = b1[0];
#pragma unroll
        for (int i = 0; i < PD - 1; ++i) { b0[i] = b0[i + 1]; b1[i] = b1[i + 1]; }
        int kn = kt + PD * 4;
        b0[PD - 1] = 0u; b1[PD - 1] = 0u;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * nwords;
            b0[PD - 1] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[PD - 1] = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t A, B, C;
        if (nwords > 32)
        {
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
            uint32_t bb0 = __shfl_sync(0xffffffff, w0, wi1 & 31), bb1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
            uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
            A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? bb1 : bb0; C = wi2 >= 32 ? c1 : c0;
        }
        else
        {
            A = __shfl_sync(0xffffffff, w0, wi0);
            B = __shfl_sync(0xffffffff, w0, wi1);
            C = __shfl_sync(0xffffffff, w0, wi2);
        }
        uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
        half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
        half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
        half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
        half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
        uint32_t x01 = 0u, x89 = 0u;
        if (has_row)
        {
            float2 a = *(const float2*) (xg + kt * 16 + 2 * q), b = *(const float2*) (xg + kt * 16 + 8 + 2 * q);
            x01 = h2u(__floats2half2_rn(a.x, a.y));
            x89 = h2u(__floats2half2_rn(b.x, b.y));
        }
        mma16816(c, h2u(d01), h2u(d45), h2u(d23), h2u(d67), x01, x89);
    }
    // c: (n g, col 2q), (n g, col 2q+1), (n g+8, col 2q), (n g+8, col 2q+1).
    red[warp][2 * q][g] = c[0];
    red[warp][2 * q + 1][g] = c[1];
    red[warp][2 * q][g + 8] = c[2];
    red[warp][2 * q + 1][g + 8] = c[3];
    __syncthreads();
    if (threadIdx.x < 16 * T)
    {
        int r = threadIdx.x >> 4, cc = threadIdx.x & 15;
        float s = red[0][r][cc] + red[1][r][cc] + red[2][r][cc] + red[3][r][cc];
        part[((size_t) (j * T + r) * splits + split) * part_stride + nt * 16 + cc] = s;
    }
}

// v10 with B fragments read straight from the f32 x rows (L1 / L2), no shared-memory staging: occupancy does not
// fall with T. Same arguments and arithmetic as batch_gemv10 (bit-identical to it).
extern "C" __global__ void batch_gemv10g(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                         float* __restrict__ part, int part_stride, int splits, int phase, int T)
{
    __shared__ float red[4][8][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const float* x0 = xr + (size_t) j * T * xr_stride;
    switch (d.half_k * 16 + d.ka)
    {
#define G10(KA, H) case H * 16 + KA: gemv10g_body<KA, H>(d, x0, xr_stride, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;
        G10(2, 0) G10(3, 0) G10(4, 0) G10(5, 0) G10(6, 0) G10(7, 0) G10(8, 0)
        G10(1, 1) G10(2, 1) G10(3, 1) G10(4, 1)
#undef G10
        default: __trap();
    }
}

// grid (n/16, count, splits), 128 threads; dynamic smem = T * span * 2 bytes (half x). phase < 0: all descriptors.
extern "C" __global__ void batch_gemv10(const Exl3Desc* __restrict__ desc, const float* __restrict__ xr, int xr_stride,
                                        float* __restrict__ part, int part_stride, int splits, int phase, int T)
{
    extern __shared__ float sx[];
    __shared__ float red[4][8][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    int span8 = (kt1 - kt0) * 8;
    half2* sxh = (half2*) sx;
    {
        int n4 = span8 / 2;
        for (int r = 0; r < T; ++r)
        {
            const float4* xj = (const float4*) (xr + (size_t) (j * T + r) * xr_stride + kt0 * 16);
#pragma unroll 4
            for (int i = threadIdx.x; i < n4; i += blockDim.x)
            {
                float4 v = xj[i];
                sxh[r * span8 + 2 * i] = __floats2half2_rn(v.x, v.y);
                sxh[r * span8 + 2 * i + 1] = __floats2half2_rn(v.z, v.w);
            }
        }
    }
    __syncthreads();
    switch (d.half_k * 16 + d.ka)
    {
#define G10(KA, H) case H * 16 + KA: gemv10_body<KA, H>(d, sxh, span8, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;
        G10(2, 0) G10(3, 0) G10(4, 0) G10(5, 0) G10(6, 0) G10(7, 0) G10(8, 0)
        G10(1, 1) G10(2, 1) G10(3, 1) G10(4, 1)
#undef G10
        default: __trap();
    }
}

// ------------------------------------------------------------------------------------------------ EXL3 GEMV v11
// Input rotation straight into the mma B-fragment layout (half): for matrix j, k-tile kt, row r, the 8 bytes a lane
// (g = r, q) needs — (x[2q], x[2q+1]) and (x[8+2q], x[9+2q]) of that tile — sit at uint2 index ((j*tk + kt)*T + r)*4 + q.
// rot_in_xb: grid (k/128, count * T), 128 thr; row e = j*T + r reads x + r*s_row + (j / xdiv)*s_mat.
extern "C" __global__ void rot_in_xb(const Exl3Desc* __restrict__ desc, const float* __restrict__ x, int s_row, int s_mat, int xdiv,
                                     uint32_t* __restrict__ xb, int phase, int T)
{
    __shared__ float s[128];
    int e = blockIdx.y, j = e / T, r = e % T, t = threadIdx.x, off = blockIdx.x * 128;
    const Exl3Desc d = desc[j];
    if (off >= d.k || (phase >= 0 && d.phase != phase)) return;
    s[t] = x[(size_t) r * s_row + (size_t) (j / xdiv) * s_mat + off + t] * __half2float(d.suh[off + t]);
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float a = s[t], b = s[t ^ h];
        __syncthreads();
        s[t] = (t & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    if (t & 1) return;
    float v0 = s[t] * 0.08838834764831845f, v1 = s[t + 1] * 0.08838834764831845f;
    int kk = off + t, kt = kk >> 4, p = (kk & 15) >> 1;  // pair p of the tile: q = p & 3, slot p >> 2
    int tk = d.k / 16;
    half2 hv = __floats2half2_rn(v0, v1);
    xb[(((size_t) j * tk + kt) * T + r) * 8 + (p & 3) * 2 + (p >> 2)] = *reinterpret_cast<uint32_t*>(&hv);
}

template <int KA, int HALF>
__device__ __forceinline__ void gemv11_body(const Exl3Desc& d, const uint2* __restrict__ xbj, float (*red)[8][16], int nt,
                                            int kt0, int kt1, float* __restrict__ part, int j, int T, int splits, int split, int part_stride)
{
    int tiles_n = d.n / 16;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16;
    int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    int w_first = s_first >> 5, st0 = s_first & 31;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int q = lane & 3, g = lane >> 2;
    bool has_row = g < T;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t* base = (const uint32_t*) d.trellis;
    int kt = kt0 + warp;
    constexpr int PD = 4;
    uint32_t b0[PD], b1[PD];
    uint2 xv[PD];
#pragma unroll
    for (int i = 0; i < PD; ++i)
    {
        int kq = kt + i * 4;
        b0[i] = 0u; b1[i] = 0u; xv[i] = make_uint2(0u, 0u);
        if (kq < kt1)
        {
            const uint32_t* tp = base + ((size_t) kq * tiles_n + nt) * nwords;
            b0[i] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[i] = lane + 32 < nwords ? tp[lane + 32] : 0u;
            if (has_row) xv[i] = xbj[((size_t) kq * T + g) * 4 + q];
        }
    }
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = b0[0], w1 = b1[0];
        uint2 xc = xv[0];
#pragma unroll
        for (int i = 0; i < PD - 1; ++i) { b0[i] = b0[i + 1]; b1[i] = b1[i + 1]; xv[i] = xv[i + 1]; }
        int kn = kt + PD * 4;
        b0[PD - 1] = 0u; b1[PD - 1] = 0u; xv[PD - 1] = make_uint2(0u, 0u);
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * nwords;
            b0[PD - 1] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[PD - 1] = lane + 32 < nwords ? tp[lane + 32] : 0u;
            if (has_row) xv[PD - 1] = xbj[((size_t) kn * T + g) * 4 + q];
        }
        uint32_t A, B, C;
        if (nwords > 32)
        {
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
            uint32_t bb0 = __shfl_sync(0xffffffff, w0, wi1 & 31), bb1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
            uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
            A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? bb1 : bb0; C = wi2 >= 32 ? c1 : c0;
        }
        else
        {
            A = __shfl_sync(0xffffffff, w0, wi0);
            B = __shfl_sync(0xffffffff, w0, wi1);
            C = __shfl_sync(0xffffffff, w0, wi2);
        }
        uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
        half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
        half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
        half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
        half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
        mma16816(c, h2u(d01), h2u(d45), h2u(d23), h2u(d67), xc.x, xc.y);
    }
    red[warp][2 * q][g] = c[0];
    red[warp][2 * q + 1][g] = c[1];
    red[warp][2 * q][g + 8] = c[2];
    red[warp][2 * q + 1][g + 8] = c[3];
    __syncthreads();
    if (threadIdx.x < 16 * T)
    {
        int r = threadIdx.x >> 4, cc = threadIdx.x & 15;
        float s = red[0][r][cc] + red[1][r][cc] + red[2][r][cc] + red[3][r][cc];
        part[((size_t) (j * T + r) * splits + split) * part_stride + nt * 16 + cc] = s;
    }
}
// gemv11_body with running load pointers advanced by a constant stride and __ldg loads (L-109: SASS of v11 spends ~35
// of ~88 instructions per k-tile recomputing the prefetch addresses with 64-bit multiplies, and its weight load is a
// generic LD; the kernel is issue-bound). Same structure, registers, tiles, order, decode and mma: bit-identical.
template <int KA, int HALF>
__device__ __forceinline__ void gemv15_body(const Exl3Desc& d, const uint2* __restrict__ xbj, float (*red)[8][16], int nt,
                                            int kt0, int kt1, float* __restrict__ part, int j, int T, int splits, int split, int part_stride)
{
    int tiles_n = d.n / 16;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16;
    int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    int w_first = s_first >> 5, st0 = s_first & 31;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int q = lane & 3, g = lane >> 2;
    bool has_row = g < T;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t* base = (const uint32_t*) d.trellis;
    int kt = kt0 + warp;
    constexpr int PD = 4;
    const size_t ws = (size_t) 4 * tiles_n * nwords, xs = (size_t) 4 * T * 4;
    const uint32_t* tpn = base + ((size_t) kt * tiles_n + nt) * nwords + lane;
    const uint2* xpn = xbj + ((size_t) kt * T + g) * 4 + q;
    const bool l0 = lane < nwords, l1 = nwords > 32 && lane + 32 < nwords;
    uint32_t b0[PD], b1[PD];
    uint2 xv[PD];
#pragma unroll
    for (int i = 0; i < PD; ++i)
    {
        int kq = kt + i * 4;
        b0[i] = 0u; b1[i] = 0u; xv[i] = make_uint2(0u, 0u);
        if (kq < kt1)
        {
            if (l0) b0[i] = __ldg(tpn);
            if (l1) b1[i] = __ldg(tpn + 32);
            if (has_row) xv[i] = __ldg(xpn);
        }
        tpn += ws;
        xpn += xs;
    }
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = b0[0], w1 = b1[0];
        uint2 xc = xv[0];
#pragma unroll
        for (int i = 0; i < PD - 1; ++i) { b0[i] = b0[i + 1]; b1[i] = b1[i + 1]; xv[i] = xv[i + 1]; }
        int kn = kt + PD * 4;
        b0[PD - 1] = 0u; b1[PD - 1] = 0u; xv[PD - 1] = make_uint2(0u, 0u);
        if (kn < kt1)
        {
            if (l0) b0[PD - 1] = __ldg(tpn);
            if (l1) b1[PD - 1] = __ldg(tpn + 32);
            if (has_row) xv[PD - 1] = __ldg(xpn);
        }
        tpn += ws;
        xpn += xs;
        uint32_t A, B, C;
        if (nwords > 32)
        {
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
            uint32_t bb0 = __shfl_sync(0xffffffff, w0, wi1 & 31), bb1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
            uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
            A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? bb1 : bb0; C = wi2 >= 32 ? c1 : c0;
        }
        else
        {
            A = __shfl_sync(0xffffffff, w0, wi0);
            B = __shfl_sync(0xffffffff, w0, wi1);
            C = __shfl_sync(0xffffffff, w0, wi2);
        }
        uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
        half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
        half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
        half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
        half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
        mma16816(c, h2u(d01), h2u(d45), h2u(d23), h2u(d67), xc.x, xc.y);
    }
    red[warp][2 * q][g] = c[0];
    red[warp][2 * q + 1][g] = c[1];
    red[warp][2 * q][g + 8] = c[2];
    red[warp][2 * q + 1][g + 8] = c[3];
    __syncthreads();
    if (threadIdx.x < 16 * T)
    {
        int r = threadIdx.x >> 4, cc = threadIdx.x & 15;
        float s = red[0][r][cc] + red[1][r][cc] + red[2][r][cc] + red[3][r][cc];
        part[((size_t) (j * T + r) * splits + split) * part_stride + nt * 16 + cc] = s;
    }
}
// gemv11_body with the block's x fragments staged in shared memory once (L-109 bracket split: the per-tile x loads cost
// ~10 µs of the expert load ceiling, and their prefetch registers cost occupancy). Same tiles, order, decode and mma:
// bit-identical. xs: (kt1 - kt0) * T * 4 uint2 of dynamic shared memory.
template <int KA, int HALF>
__device__ __forceinline__ void gemv14_body(const Exl3Desc& d, const uint2* __restrict__ xbj, uint2* __restrict__ xs, float (*red)[8][16], int nt,
                                            int kt0, int kt1, float* __restrict__ part, int j, int T, int splits, int split, int part_stride)
{
    int tiles_n = d.n / 16;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16;
    int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    int w_first = s_first >> 5, st0 = s_first & 31;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int q = lane & 3, g = lane >> 2;
    bool has_row = g < T;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t* base = (const uint32_t*) d.trellis;
    for (int i = threadIdx.x; i < (kt1 - kt0) * T * 4; i += 128) xs[i] = __ldg(xbj + (size_t) kt0 * T * 4 + i);
    int kt = kt0 + warp;
    constexpr int PD = 4;
    uint32_t b0[PD], b1[PD];
#pragma unroll
    for (int i = 0; i < PD; ++i)
    {
        int kq = kt + i * 4;
        b0[i] = 0u; b1[i] = 0u;
        if (kq < kt1)
        {
            const uint32_t* tp = base + ((size_t) kq * tiles_n + nt) * nwords;
            b0[i] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[i] = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
    }
    __syncthreads();
    for (; kt < kt1; kt += 4)
    {
        uint32_t w0 = b0[0], w1 = b1[0];
        const uint2 xc = has_row ? xs[((kt - kt0) * T + g) * 4 + q] : make_uint2(0u, 0u);
#pragma unroll
        for (int i = 0; i < PD - 1; ++i) { b0[i] = b0[i + 1]; b1[i] = b1[i + 1]; }
        int kn = kt + PD * 4;
        b0[PD - 1] = 0u; b1[PD - 1] = 0u;
        if (kn < kt1)
        {
            const uint32_t* tp = base + ((size_t) kn * tiles_n + nt) * nwords;
            b0[PD - 1] = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) b1[PD - 1] = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
        uint32_t A, B, C;
        if (nwords > 32)
        {
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
            uint32_t bb0 = __shfl_sync(0xffffffff, w0, wi1 & 31), bb1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
            uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
            A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? bb1 : bb0; C = wi2 >= 32 ? c1 : c0;
        }
        else
        {
            A = __shfl_sync(0xffffffff, w0, wi0);
            B = __shfl_sync(0xffffffff, w0, wi1);
            C = __shfl_sync(0xffffffff, w0, wi2);
        }
        uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
        half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
        half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
        half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
        half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
        mma16816(c, h2u(d01), h2u(d45), h2u(d23), h2u(d67), xc.x, xc.y);
    }
    red[warp][2 * q][g] = c[0];
    red[warp][2 * q + 1][g] = c[1];
    red[warp][2 * q][g + 8] = c[2];
    red[warp][2 * q + 1][g + 8] = c[3];
    __syncthreads();
    if (threadIdx.x < 16 * T)
    {
        int r = threadIdx.x >> 4, cc = threadIdx.x & 15;
        float s = red[0][r][cc] + red[1][r][cc] + red[2][r][cc] + red[3][r][cc];
        part[((size_t) (j * T + r) * splits + split) * part_stride + nt * 16 + cc] = s;
    }
}

// gemv11_body with the loop overhead cut (decode gap: the expert GEMVs are issue-bound, ncu L-108; SASS showed ~190
// instructions per k-tile per lane, ~55 of them decode + mma): a statically indexed prefetch ring (no register
// rotation), running pointers advanced by a constant stride (no per-tile 64-bit address arithmetic), warp-uniform
// tail predicates (no divergence blocks), __ldg loads. Same tiles in the same order per warp, same decode and mma:
// bit-identical to gemv11_body.
// MODE (GEMV harness ceilings, sim/gemv bench): 0 the GEMV; 1 load-only (the same loads, no decode / mma: the memory
// ceiling of this access pattern); 2 decode-only (the first tiles' words reused from registers, perturbed per tile so
// nothing is hoisted: the decode + mma ceiling with no DRAM traffic); 3 load-only without the x-fragment loads.
// PD: tiles in flight per warp.
template <int KA, int HALF, int MODE = 0, int PD = 4>
__device__ __forceinline__ void gemv12_body(const Exl3Desc& d, const uint2* __restrict__ xbj, float (*red)[8][16], int nt,
                                            int kt0, int kt1, float* __restrict__ part, int j, int T, int splits, int split, int part_stride)
{
    const int tiles_n = d.n / 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16;
    const int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    const int w_first = s_first >> 5, st0 = s_first & 31;
    const int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    const int q = lane & 3, g = lane >> 2;
    const bool has_row = g < T;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const int kf = kt0 + warp;
    const int cnt = kf < kt1 ? (kt1 - kf + 3) >> 2 : 0;
    const size_t ws = (size_t) 4 * tiles_n * nwords, xs = (size_t) 4 * T * 4;
    const uint32_t* tp = (const uint32_t*) d.trellis + ((size_t) kf * tiles_n + nt) * nwords + lane;
    const uint2* xp = xbj + ((size_t) kf * T + g) * 4 + q;
    const bool l0 = lane < nwords, l1 = nwords > 32 && lane + 32 < nwords;
    uint32_t b0[PD], b1[PD];
    uint2 xv[PD];
#pragma unroll
    for (int s = 0; s < PD; ++s)
    {
        const bool ok = s < cnt;
        b0[s] = (ok && l0) ? __ldg(tp) : 0u;
        b1[s] = (ok && l1) ? __ldg(tp + 32) : 0u;
        xv[s] = (ok && has_row && MODE != 3) ? __ldg(xp) : make_uint2(0u, 0u);
        tp += ws;
        xp += xs;
    }
    uint32_t acc = 0u;
    for (int i = 0; i < cnt; i += PD)
    {
#pragma unroll
        for (int s = 0; s < PD; ++s)
        {
            if (i + s >= cnt) break;   // warp-uniform
            const uint32_t w0 = MODE == 2 ? b0[s] ^ (uint32_t) i : b0[s], w1 = MODE == 2 ? b1[s] ^ (uint32_t) i : b1[s];
            const uint2 xc = xv[s];
            if (MODE != 2)
            {
                const bool ok = i + s + PD < cnt;
                b0[s] = (ok && l0) ? __ldg(tp) : 0u;
                b1[s] = (ok && l1) ? __ldg(tp + 32) : 0u;
                xv[s] = (ok && has_row && MODE != 3) ? __ldg(xp) : make_uint2(0u, 0u);
                tp += ws;
                xp += xs;
            }
            if (MODE == 1 || MODE == 3)
            {
                acc ^= w0 ^ w1 ^ xc.x ^ xc.y;
                continue;
            }
            uint32_t A, B, C;
            if (nwords > 32)
            {
                uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
                uint32_t bb0 = __shfl_sync(0xffffffff, w0, wi1 & 31), bb1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
                uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
                A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? bb1 : bb0; C = wi2 >= 32 ? c1 : c0;
            }
            else
            {
                A = __shfl_sync(0xffffffff, w0, wi0);
                B = __shfl_sync(0xffffffff, w0, wi1);
                C = __shfl_sync(0xffffffff, w0, wi2);
            }
            uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
            half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
            half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
            half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
            half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
            mma16816(c, h2u(d01), h2u(d45), h2u(d23), h2u(d67), xc.x, xc.y);
        }
    }
    if (MODE == 1 || MODE == 3) c[0] = __uint_as_float(acc);
    red[warp][2 * q][g] = c[0];
    red[warp][2 * q + 1][g] = c[1];
    red[warp][2 * q][g + 8] = c[2];
    red[warp][2 * q + 1][g + 8] = c[3];
    __syncthreads();
    if (threadIdx.x < 16 * T)
    {
        int r = threadIdx.x >> 4, cc = threadIdx.x & 15;
        float s = red[0][r][cc] + red[1][r][cc] + red[2][r][cc] + red[3][r][cc];
        part[((size_t) (j * T + r) * splits + split) * part_stride + nt * 16 + cc] = s;
    }
}

// The GEMV harness's ceiling kernels (MODE 1 load-only, 2 decode-only); same arguments and grid as batch_gemv11.
#define G12M_KERNEL(NAME, MODE, PD)                                                                                         \
extern "C" __global__ void NAME(const Exl3Desc* __restrict__ desc, const uint32_t* __restrict__ xb,                    \
                                float* __restrict__ part, int part_stride, int splits, int phase, int T)              \
{                                                                                                                       \
    __shared__ float red[4][8][16];                                                                                     \
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;                                                            \
    const Exl3Desc d = desc[j];                                                                                         \
    int tiles_n = d.n / 16, tiles_k = d.k / 16;                                                                         \
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;                                                      \
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;                                           \
    const uint2* xbj = (const uint2*) xb + (size_t) j * tiles_k * T * 4;                                                \
    switch (d.half_k * 16 + d.ka)                                                                                       \
    {                                                                                                                   \
        case 2: gemv12_body<2, 0, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;     \
        case 3: gemv12_body<3, 0, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;     \
        case 4: gemv12_body<4, 0, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;     \
        case 5: gemv12_body<5, 0, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;     \
        case 6: gemv12_body<6, 0, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;     \
        case 7: gemv12_body<7, 0, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;     \
        case 8: gemv12_body<8, 0, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;     \
        case 17: gemv12_body<1, 1, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;    \
        case 18: gemv12_body<2, 1, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;    \
        case 19: gemv12_body<3, 1, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;    \
        case 20: gemv12_body<4, 1, MODE, PD>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;    \
        default: __trap();                                                                                              \
    }                                                                                                                   \
}
// The hardware ceiling for the harness: a contiguous grid-stride read of n16 16-byte words (XOR-reduced so it is kept).
extern "C" __global__ void gemv_ceil_stream(const uint4* __restrict__ p, size_t n16, unsigned* __restrict__ out)
{
    uint4 a = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x)
    {
        const uint4 v = __ldg(p + i);
        a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w;
    }
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x9e3779b9u) out[0] = 1u;
}
// Load-pattern probes (KERNEL-TUNING step 5: data layout is a knob): read every trellis word of each descriptor with
// pattern P, XOR-reduced (bandwidth depends only on the addresses, so P3's repacked order is simulated in place).
// P0 today: block = n-tile, warp w reads tile (kt, nt) for kt = w, w+4, .. (one ~96-byte tile per warp load).
// P1: block = 4 adjacent n-tiles, warp reads the 4 tiles at one kt (contiguous, 32-bit loads).
// P2: as P1 with 16-byte loads.
// P3: repacked [n-tile][k-tile]: block = n-tile, warp w streams its contiguous quarter of the k range, 16-byte loads,
//     4 in flight per lane. grid P0 / P3 (tiles_n, count), P1 / P2 (tiles_n / 4, count); 128 threads.
template <int P>
__device__ __forceinline__ void gemv_pat_body(const Exl3Desc& d, unsigned* __restrict__ out)
{
    const int tiles_n = d.n / 16, tiles_k = d.k / 16, nw = d.words / 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t* base = (const uint32_t*) d.trellis;
    uint32_t acc = 0u;
    if (P == 0)
    {
        const int nt = blockIdx.x;
        for (int kt = warp; kt < tiles_k; kt += 4)
        {
            const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * nw;
            if (lane < nw) acc ^= __ldg(tp + lane);
            if (lane + 32 < nw) acc ^= __ldg(tp + lane + 32);
        }
    }
    else if (P == 1 || P == 2)
    {
        const int nt0 = blockIdx.x * 4, len = 4 * nw;
        for (int kt = warp; kt < tiles_k; kt += 4)
        {
            const uint32_t* tp = base + ((size_t) kt * tiles_n + nt0) * nw;
            if (P == 1)
                for (int i = lane; i < len; i += 32) acc ^= __ldg(tp + i);
            else
                for (int i = lane; i < len / 4; i += 32) { const uint4 v = __ldg((const uint4*) tp + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
        }
    }
    else
    {
        const int nt = blockIdx.x, r = (tiles_k + 3) / 4;
        const int k0 = warp * r, k1 = min(tiles_k, k0 + r);
        if (k0 < k1)
        {
            const uint4* tp = (const uint4*) (base + ((size_t) nt * tiles_k + k0) * nw);
            const int n4 = (k1 - k0) * nw / 4;
            int i = lane;
            for (; i + 96 < n4; i += 128)
            {
                const uint4 a = __ldg(tp + i), b = __ldg(tp + i + 32), c = __ldg(tp + i + 64), e = __ldg(tp + i + 96);
                acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ e.x ^ e.y ^ e.z ^ e.w;
            }
            for (; i < n4; i += 32) { const uint4 v = __ldg(tp + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
        }
    }
    if (acc == 0x9e3779b9u) out[0] = 1u;
}
#define GEMV_PAT(P) \
extern "C" __global__ void __launch_bounds__(128) gemv_pat##P(const Exl3Desc* __restrict__ desc, unsigned* __restrict__ out) \
{ gemv_pat_body<P>(desc[blockIdx.y], out); }
GEMV_PAT(0) GEMV_PAT(1) GEMV_PAT(2) GEMV_PAT(3)
G12M_KERNEL(gemv_ceil_load, 1, 4)
G12M_KERNEL(gemv_ceil_decode, 2, 4)
// Bracket variants (L-109): which of the load-only bracket's costs bind. Same arguments and grid.
G12M_KERNEL(gemv_br_nox, 3, 4)
G12M_KERNEL(gemv_br_load8, 1, 8)
G12M_KERNEL(gemv_br_nox8, 3, 8)
G12M_KERNEL(gemv_br_g12pd8, 0, 8)
G12M_KERNEL(gemv_br_g12pd2, 0, 2)
G12M_KERNEL(gemv_br_dec8, 2, 8)

// gemv11_body with each warp's trellis tiles staged into shared memory by cp.async, GS deep (harness, L-109: the v11
// kernel at 78 µs sits far above both its load-pattern floor (41) and its decode ceiling (46): loads and decode do not
// overlap — ~4 tiles in flight per warp, held in registers that also cap occupancy). Same tiles in the same order per
// warp, same decode and mma: bit-identical to gemv11_body. Shared: 4 warps x GS stages x 64 u32.
#define GS 8
template <int KA, int HALF>
__device__ __forceinline__ void gemv13_body(const Exl3Desc& d, const uint2* __restrict__ xbj, float (*red)[8][16], uint32_t (*sw)[GS][64],
                                            int nt, int kt0, int kt1, float* __restrict__ part, int j, int T, int splits, int split, int part_stride)
{
    const int tiles_n = d.n / 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16, n16 = nwords / 4;
    const int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    const int w_first = s_first >> 5, st0 = s_first & 31;
    const int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    const int q = lane & 3, g = lane >> 2;
    const bool has_row = g < T;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const int kf = kt0 + warp;
    const int cnt = kf < kt1 ? (kt1 - kf + 3) >> 2 : 0;
    const size_t ws = (size_t) 4 * tiles_n * nwords, xs = (size_t) 4 * T * 4;
    const uint32_t* tbase = (const uint32_t*) d.trellis + ((size_t) kf * tiles_n + nt) * nwords;
    const uint2* xp = xbj + ((size_t) kf * T + g) * 4 + q;
    uint32_t (*ring)[64] = sw[warp];
    auto issue = [&](int i) {
        if (i < cnt && lane < n16)
        {
            const uint32_t dst = (uint32_t) __cvta_generic_to_shared(&ring[i % GS][lane * 4]);
            const uint32_t* src = tbase + (size_t) i * ws + lane * 4;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
        }
        asm volatile("cp.async.commit_group;\n");
    };
#pragma unroll
    for (int i = 0; i < GS - 1; ++i) issue(i);
    uint2 xn = (0 < cnt && has_row) ? __ldg(xp) : make_uint2(0u, 0u);
    for (int i = 0; i < cnt; ++i)
    {
        issue(i + GS - 1);
        asm volatile("cp.async.wait_group %0;\n" :: "n"(GS - 1));
        __syncwarp();
        const uint32_t w0 = lane < nwords ? ring[i % GS][lane] : 0u;
        const uint32_t w1 = (nwords > 32 && lane + 32 < nwords) ? ring[i % GS][lane + 32] : 0u;
        __syncwarp();
        const uint2 xc = xn;
        xn = (i + 1 < cnt && has_row) ? __ldg(xp + (size_t) (i + 1) * xs) : make_uint2(0u, 0u);
        uint32_t A, B, C;
        if (nwords > 32)
        {
            uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
            uint32_t bb0 = __shfl_sync(0xffffffff, w0, wi1 & 31), bb1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
            uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
            A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? bb1 : bb0; C = wi2 >= 32 ? c1 : c0;
        }
        else
        {
            A = __shfl_sync(0xffffffff, w0, wi0);
            B = __shfl_sync(0xffffffff, w0, wi1);
            C = __shfl_sync(0xffffffff, w0, wi2);
        }
        uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
        half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
        half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
        half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
        half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
        mma16816(c, h2u(d01), h2u(d45), h2u(d23), h2u(d67), xc.x, xc.y);
    }
    asm volatile("cp.async.wait_group 0;\n");
    red[warp][2 * q][g] = c[0];
    red[warp][2 * q + 1][g] = c[1];
    red[warp][2 * q][g + 8] = c[2];
    red[warp][2 * q + 1][g + 8] = c[3];
    __syncthreads();
    if (threadIdx.x < 16 * T)
    {
        int r = threadIdx.x >> 4, cc = threadIdx.x & 15;
        float s = red[0][r][cc] + red[1][r][cc] + red[2][r][cc] + red[3][r][cc];
        part[((size_t) (j * T + r) * splits + split) * part_stride + nt * 16 + cc] = s;
    }
}

// batch_gemv11 on gemv13_body (cp.async-staged tiles). Same arguments and grid.
extern "C" __global__ void __launch_bounds__(128) batch_gemv13(const Exl3Desc* __restrict__ desc, const uint32_t* __restrict__ xb,
                                        float* __restrict__ part, int part_stride, int splits, int phase, int T)
{
    __shared__ float red[4][8][16];
    __shared__ __align__(16) uint32_t sw[4][GS][64];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const uint2* xbj = (const uint2*) xb + (size_t) j * tiles_k * T * 4;
    switch (d.half_k * 16 + d.ka)
    {
#define G13(KA, H) case H * 16 + KA: gemv13_body<KA, H>(d, xbj, red, sw, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;
        G13(2, 0) G13(3, 0) G13(4, 0) G13(5, 0) G13(6, 0) G13(7, 0) G13(8, 0)
        G13(1, 1) G13(2, 1) G13(3, 1) G13(4, 1)
#undef G13
        default: __trap();
    }
}

// batch_gemv11 on gemv12_body (default; BESPOKE_GEMV12=0: batch_gemv11). Same arguments and grid.
extern "C" __global__ void batch_gemv12(const Exl3Desc* __restrict__ desc, const uint32_t* __restrict__ xb,
                                        float* __restrict__ part, int part_stride, int splits, int phase, int T)
{
    __shared__ float red[4][8][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const uint2* xbj = (const uint2*) xb + (size_t) j * tiles_k * T * 4;
    switch (d.half_k * 16 + d.ka)
    {
#define G12(KA, H) case H * 16 + KA: gemv12_body<KA, H>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;
        G12(2, 0) G12(3, 0) G12(4, 0) G12(5, 0) G12(6, 0) G12(7, 0) G12(8, 0)
        G12(1, 1) G12(2, 1) G12(3, 1) G12(4, 1)
#undef G12
        default: __trap();
    }
}

// grid (n/16, count, splits), 128 threads, no dynamic smem. xb from rot_in_xb (same T, count).
extern "C" __global__ void batch_gemv11(const Exl3Desc* __restrict__ desc, const uint32_t* __restrict__ xb,
                                        float* __restrict__ part, int part_stride, int splits, int phase, int T)
{
    __shared__ float red[4][8][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const uint2* xbj = (const uint2*) xb + (size_t) j * tiles_k * T * 4;
    switch (d.half_k * 16 + d.ka)
    {
#define G11(KA, H) case H * 16 + KA: gemv11_body<KA, H>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;
        G11(2, 0) G11(3, 0) G11(4, 0) G11(5, 0) G11(6, 0) G11(7, 0) G11(8, 0)
        G11(1, 1) G11(2, 1) G11(3, 1) G11(4, 1)
#undef G11
        default: __trap();
    }
}

// cp.async ring (GS16 tiles in flight per warp, no registers) + running pointers + the trellis window words read straight
// from shared memory (no shuffles) (L-109: v11 is issue-bound at base clock and bytes-in-flight-bound at boost; gemv13
// had the ring but recomputed addresses; gemv15 had lean addressing but 4 tiles in flight in registers). Same A / B / C
// words, decode and mma per tile in the same order: bit-identical to gemv11_body.
template <int KA, int HALF, int GS16>
__device__ __forceinline__ void gemv16_body(const Exl3Desc& d, const uint2* __restrict__ xbj, float (*red)[8][16], uint32_t* __restrict__ sw,
                                            int nt, int kt0, int kt1, float* __restrict__ part, int j, int T, int splits, int split, int part_stride)
{
    const int tiles_n = d.n / 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16, n16 = nwords / 4;
    const int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    const int w_first = s_first >> 5, st0 = s_first & 31;
    const int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    const int q = lane & 3, g = lane >> 2;
    const bool has_row = g < T;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const int kf = kt0 + warp;
    const int cnt = kf < kt1 ? (kt1 - kf + 3) >> 2 : 0;
    const size_t ws = (size_t) 4 * tiles_n * nwords, xs = (size_t) 4 * T * 4;
    const uint32_t* src = (const uint32_t*) d.trellis + ((size_t) kf * tiles_n + nt) * nwords + lane * 4;
    const uint2* xp = xbj + ((size_t) kf * T + g) * 4 + q;
    uint32_t* ring = sw + warp * GS16 * nwords;
    const uint32_t dst0 = (uint32_t) __cvta_generic_to_shared(ring + lane * 4);
    const bool cp = lane < n16;
    int issued = 0;
#pragma unroll
    for (int i = 0; i < GS16 - 1; ++i)
    {
        if (cp && issued < cnt)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst0 + (uint32_t) (i * nwords * 4)), "l"(src));
        asm volatile("cp.async.commit_group;\n");
        src += ws;
        ++issued;
    }
    uint2 xn = (0 < cnt && has_row) ? __ldg(xp) : make_uint2(0u, 0u);
    int slot = 0, wslot = GS16 - 1;
    for (int i = 0; i < cnt; ++i)
    {
        if (cp && issued < cnt)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst0 + (uint32_t) (wslot * nwords * 4)), "l"(src));
        asm volatile("cp.async.commit_group;\n");
        src += ws;
        ++issued;
        wslot = wslot == GS16 - 1 ? 0 : wslot + 1;
        asm volatile("cp.async.wait_group %0;\n" :: "n"(GS16 - 1));
        __syncwarp();
        const uint32_t* tw = ring + slot * nwords;
        const uint32_t A = tw[wi0], B = tw[wi1], C = tw[wi2];
        __syncwarp();
        slot = slot == GS16 - 1 ? 0 : slot + 1;
        const uint2 xc = xn;
        xp += xs;
        xn = (i + 1 < cnt && has_row) ? __ldg(xp) : make_uint2(0u, 0u);
        uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
        half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
        half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
        half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
        half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
        mma16816(c, h2u(d01), h2u(d45), h2u(d23), h2u(d67), xc.x, xc.y);
    }
    asm volatile("cp.async.wait_group 0;\n");
    red[warp][2 * q][g] = c[0];
    red[warp][2 * q + 1][g] = c[1];
    red[warp][2 * q][g + 8] = c[2];
    red[warp][2 * q + 1][g + 8] = c[3];
    __syncthreads();
    if (threadIdx.x < 16 * T)
    {
        int r = threadIdx.x >> 4, cc = threadIdx.x & 15;
        float s = red[0][r][cc] + red[1][r][cc] + red[2][r][cc] + red[3][r][cc];
        part[((size_t) (j * T + r) * splits + split) * part_stride + nt * 16 + cc] = s;
    }
}

// batch_gemv11 on gemv14_body (x in shared memory), and launch-bound variants of both (occupancy sweep, L-109).
// Dynamic shared memory: ceil(tiles_k / splits) * T * 32 bytes.
#define G14_KERNEL(NAME, BODY, MINB)                                                                                    \
extern "C" __global__ void __launch_bounds__(128, MINB) NAME(const Exl3Desc* __restrict__ desc, const uint32_t* __restrict__ xb, \
                                        float* __restrict__ part, int part_stride, int splits, int phase, int T)       \
{                                                                                                                       \
    __shared__ float red[4][8][16];                                                                                     \
    extern __shared__ uint2 xs_dyn[];                                                                                   \
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;                                                            \
    const Exl3Desc d = desc[j];                                                                                         \
    int tiles_n = d.n / 16, tiles_k = d.k / 16;                                                                         \
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;                                                      \
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;                                           \
    const uint2* xbj = (const uint2*) xb + (size_t) j * tiles_k * T * 4;                                                \
    switch (d.half_k * 16 + d.ka)                                                                                       \
    {                                                                                                                   \
        case 2: BODY(2, 0); break; case 3: BODY(3, 0); break; case 4: BODY(4, 0); break; case 5: BODY(5, 0); break; case 6: BODY(6, 0); break; case 7: BODY(7, 0); break; case 8: BODY(8, 0); break; case 17: BODY(1, 1); break; case 18: BODY(2, 1); break; case 19: BODY(3, 1); break; case 20: BODY(4, 1); break; \
        default: __trap();                                                                                              \
    }                                                                                                                   \
}
#define B11(KA, H) gemv11_body<KA, H>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride)
#define B14(KA, H) gemv14_body<KA, H>(d, xbj, xs_dyn, red, nt, kt0, kt1, part, j, T, splits, split, part_stride)
G14_KERNEL(gemv_br_g11k3, B11, 1)
G14_KERNEL(gemv_br_g11lb10, B11, 10)
G14_KERNEL(gemv_br_g11lb12, B11, 12)
G14_KERNEL(gemv_br_g14, B14, 1)
G14_KERNEL(gemv_br_g14lb10, B14, 10)
G14_KERNEL(gemv_br_g14lb12, B14, 12)
#define B16(KA, H, G) gemv16_body<KA, H, G>(d, xbj, red, (uint32_t*) xs_dyn, nt, kt0, kt1, part, j, T, splits, split, part_stride)
#define B16a(KA, H) B16(KA, H, 4)
#define B16b(KA, H) B16(KA, H, 8)
#define B16c(KA, H) B16(KA, H, 12)
#define B16d(KA, H) B16(KA, H, 2)
G14_KERNEL(gemv_br_g16r2, B16d, 1)
#undef B16d
G14_KERNEL(gemv_br_g16r4, B16a, 1)
G14_KERNEL(gemv_br_g16r8, B16b, 1)
G14_KERNEL(gemv_br_g16r12, B16c, 1)
#undef B16
#undef B16a
#undef B16b
#undef B16c
#define B15(KA, H) gemv15_body<KA, H>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride)
G14_KERNEL(gemv_br_g15, B15, 1)
G14_KERNEL(gemv_br_g15lb8, B15, 8)
#undef B15
#undef B11
#undef B14

// Production GEMVs chosen per shape by the harness (L-110), both bit-identical to batch_gemv11 and with its arguments,
// grid and launch (no dynamic shared memory): batch_gemv15 for the expert gate+up GEMVs (long k, many tensors),
// batch_gemv16 (cp.async ring of 2 tiles per warp) for everything else.
extern "C" __global__ void __launch_bounds__(128) batch_gemv15(const Exl3Desc* __restrict__ desc, const uint32_t* __restrict__ xb,
                                        float* __restrict__ part, int part_stride, int splits, int phase, int T)
{
    __shared__ float red[4][8][16];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const uint2* xbj = (const uint2*) xb + (size_t) j * tiles_k * T * 4;
    switch (d.half_k * 16 + d.ka)
    {
#define G15(KA, H) case H * 16 + KA: gemv15_body<KA, H>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;
        G15(2, 0) G15(3, 0) G15(4, 0) G15(5, 0) G15(6, 0) G15(7, 0) G15(8, 0)
        G15(1, 1) G15(2, 1) G15(3, 1) G15(4, 1)
#undef G15
        default: __trap();
    }
}

extern "C" __global__ void __launch_bounds__(128) batch_gemv16(const Exl3Desc* __restrict__ desc, const uint32_t* __restrict__ xb,
                                        float* __restrict__ part, int part_stride, int splits, int phase, int T)
{
    __shared__ float red[4][8][16];
    __shared__ __align__(16) uint32_t ring[4 * 2 * 64];
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const uint2* xbj = (const uint2*) xb + (size_t) j * tiles_k * T * 4;
    switch (d.half_k * 16 + d.ka)
    {
#define G16(KA, H) case H * 16 + KA: gemv16_body<KA, H, 2>(d, xbj, red, ring, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;
        G16(2, 0) G16(3, 0) G16(4, 0) G16(5, 0) G16(6, 0) G16(7, 0) G16(8, 0)
        G16(1, 1) G16(2, 1) G16(3, 1) G16(4, 1)
#undef G16
        default: __trap();
    }
}

// H128 of 128 values held 4 per lane (element 4 * lane + e), the shared-memory butterfly's stages h = 1 .. 64 in order
// with exact rounding (no FMA contraction): bit-identical to it (prefill.cu h128_warp).
__device__ __forceinline__ void h128w(float v[4], int lane)
{
    float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = __fadd_rn(a0, a1); v[1] = __fsub_rn(a0, a1); v[2] = __fadd_rn(a2, a3); v[3] = __fsub_rn(a2, a3);
    a0 = v[0]; a1 = v[1]; a2 = v[2]; a3 = v[3];
    v[0] = __fadd_rn(a0, a2); v[1] = __fadd_rn(a1, a3); v[2] = __fsub_rn(a0, a2); v[3] = __fsub_rn(a1, a3);
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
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

// rot_in_xb / rot_out_rows with one warp per 128-chunk (32-thread blocks, same grid): H128 by h128w (the shared-memory
// butterfly's stages in order, exact rounding), no __syncthreads. Lane holds elements 4 * lane + e. Bit-identical.
extern "C" __global__ void __launch_bounds__(32) rot_in_xb_w(const Exl3Desc* __restrict__ desc, const float* __restrict__ x, int s_row,
                                     int s_mat, int xdiv, uint32_t* __restrict__ xb, int phase, int T)
{
    int e = blockIdx.y, j = e / T, r = e % T, lane = threadIdx.x, off = blockIdx.x * 128;
    const Exl3Desc d = desc[j];
    if (off >= d.k || (phase >= 0 && d.phase != phase)) return;
    const float* xr = x + (size_t) r * s_row + (size_t) (j / xdiv) * s_mat + off + 4 * lane;
    const float4 xv = *reinterpret_cast<const float4*>(xr);
    const __half* su = d.suh + off + 4 * lane;
    float v[4] = {xv.x * __half2float(su[0]), xv.y * __half2float(su[1]), xv.z * __half2float(su[2]), xv.w * __half2float(su[3])};
    h128w(v, lane);
    int tk = d.k / 16;
#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        int t = 4 * lane + 2 * i;
        float v0 = v[2 * i] * 0.08838834764831845f, v1 = v[2 * i + 1] * 0.08838834764831845f;
        int kk = off + t, kt = kk >> 4, p = (kk & 15) >> 1;
        half2 hv = __floats2half2_rn(v0, v1);
        xb[(((size_t) j * tk + kt) * T + r) * 8 + (p & 3) * 2 + (p >> 2)] = *reinterpret_cast<uint32_t*>(&hv);
    }
}

extern "C" __global__ void __launch_bounds__(32) rot_out_rows_w(const Exl3Desc* __restrict__ desc, const float* __restrict__ part,
                                        int part_stride, int splits, float* __restrict__ y, int y_stride, int phase, int T)
{
    int e = blockIdx.y, j = e / T, lane = threadIdx.x, off = blockIdx.x * 128;
    const Exl3Desc d = desc[j];
    if (off >= d.n || d.phase != phase) return;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sp = 0; sp < splits; ++sp)
    {
        const float4 pv = *reinterpret_cast<const float4*>(part + ((size_t) e * splits + sp) * part_stride + off + 4 * lane);
        v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
    }
    h128w(v, lane);
    float4 o;
    const __half* sv = d.svh + off + 4 * lane;
    o.x = v[0] * 0.08838834764831845f * __half2float(sv[0]);
    o.y = v[1] * 0.08838834764831845f * __half2float(sv[1]);
    o.z = v[2] * 0.08838834764831845f * __half2float(sv[2]);
    o.w = v[3] * 0.08838834764831845f * __half2float(sv[3]);
    *reinterpret_cast<float4*>(y + (size_t) e * y_stride + off + 4 * lane) = o;
}

// v11 with the output rotation fused (decode gap step 1): after its part rows are written, the block that completes a
// 128-output chunk (the last of its 8 n-tiles x splits blocks, counted in cnt[j * 2048 + chunk], reset to 0 by that
// block) sums the splits, applies H128 and svh and writes y — batch_rot_out / rot_out_rows' arithmetic in the same
// order (bit-identical), without their launch. n % 128 == 0. Same grid as batch_gemv11.
extern "C" __global__ void batch_gemv11o(const Exl3Desc* __restrict__ desc, const uint32_t* __restrict__ xb,
                                         float* __restrict__ part, int part_stride, int splits, int phase, int T,
                                         float* __restrict__ y, int y_stride, int* __restrict__ cnt)
{
    __shared__ float red[4][8][16];
    __shared__ int last;
    int j = blockIdx.y, nt = blockIdx.x, split = blockIdx.z;
    const Exl3Desc d = desc[j];
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    if (nt >= tiles_n || (phase >= 0 && d.phase != phase)) return;
    int kt0 = tiles_k * split / splits, kt1 = tiles_k * (split + 1) / splits;
    const uint2* xbj = (const uint2*) xb + (size_t) j * tiles_k * T * 4;
    switch (d.half_k * 16 + d.ka)
    {
#define G11(KA, H) case H * 16 + KA: gemv11_body<KA, H>(d, xbj, red, nt, kt0, kt1, part, j, T, splits, split, part_stride); break;
        G11(2, 0) G11(3, 0) G11(4, 0) G11(5, 0) G11(6, 0) G11(7, 0) G11(8, 0)
        G11(1, 1) G11(2, 1) G11(3, 1) G11(4, 1)
#undef G11
        default: __trap();
    }
    __threadfence();
    __syncthreads();
    const int chunk = nt >> 3;
    int* c = cnt + (size_t) j * 2048 + chunk;
    if (threadIdx.x == 0) last = atomicAdd(c, 1) == 8 * splits - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // One row per warp, 4 rows at a time, the Hadamard in registers (h128w: the shared-memory butterfly's operations
    // in the same order, exact rounding): no block-wide syncs in the tail.
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, off = chunk * 128;
    for (int r = warp; r < T; r += 4)
    {
        const size_t e = (size_t) j * T + r;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float a = 0.f;
            for (int sp = 0; sp < splits; ++sp) a += __ldcg(&part[(e * splits + sp) * part_stride + off + lane * 4 + i]);
            v[i] = a;
        }
        h128w(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) y[e * y_stride + off + lane * 4 + i] = v[i] * 0.08838834764831845f * __half2float(d.svh[off + lane * 4 + i]);
    }
    if (threadIdx.x == 0) *c = 0;
}

// MoE middle, fused: per expert slot j, row r, 128-chunk c of the intermediate dim — gate / up output rotations (sum
// of splits, H128, svh), silu(gate) * up, then the down projection's input rotation (suh, H128) written in the v11
// fragment layout. Same operations and order as batch_rot_out x2 + swiglu + rot_in_xb (bit-identical).
// Gate entries e = j*T + r, up entries (n_slots + j)*T + r in gpart [entries][splits][inter]. grid (inter/128, n_slots*T).
extern "C" __global__ void moe_mid(const Exl3Desc* __restrict__ gu, const Exl3Desc* __restrict__ dn, const float* __restrict__ gpart,
                                   int splits, uint32_t* __restrict__ xb, int phase, int T, int n_slots)
{
    __shared__ float sg[128], su[128];
    int e = blockIdx.y, j = e / T, r = e % T, t = threadIdx.x, off = blockIdx.x * 128;
    const Exl3Desc dg = gu[j];
    if (off >= dg.n || (phase >= 0 && dg.phase != phase)) return;
    const Exl3Desc du = gu[n_slots + j], dd = dn[j];
    int inter = dg.n;
    size_t eg = (size_t) j * T + r, eu = (size_t) (n_slots + j) * T + r;
    float vg = 0.f, vu = 0.f;
    for (int sp = 0; sp < splits; ++sp)
    {
        vg += gpart[(eg * splits + sp) * inter + off + t];
        vu += gpart[(eu * splits + sp) * inter + off + t];
    }
    sg[t] = vg;
    su[t] = vu;
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float a = sg[t], b = sg[t ^ h], c = su[t], d = su[t ^ h];
        __syncthreads();
        sg[t] = (t & h) ? (b - a) : (a + b);
        su[t] = (t & h) ? (d - c) : (c + d);
        __syncthreads();
    }
    float yg = sg[t] * 0.08838834764831845f * __half2float(dg.svh[off + t]);
    float yu = su[t] * 0.08838834764831845f * __half2float(du.svh[off + t]);
    float a = silu_(yg) * yu;
    __syncthreads();
    sg[t] = a * __half2float(dd.suh[off + t]);
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float p = sg[t], q = sg[t ^ h];
        __syncthreads();
        sg[t] = (t & h) ? (q - p) : (p + q);
        __syncthreads();
    }
    if (t & 1) return;
    float v0 = sg[t] * 0.08838834764831845f, v1 = sg[t + 1] * 0.08838834764831845f;
    int kk = off + t, kt = kk >> 4, p = (kk & 15) >> 1;
    int tk = dd.k / 16;
    half2 hv = __floats2half2_rn(v0, v1);
    xb[(((size_t) j * tk + kt) * T + r) * 8 + (p & 3) * 2 + (p >> 2)] = *reinterpret_cast<uint32_t*>(&hv);
}

// route_topk with the same selection and weights: per-warp top-k by shuffles (no block barriers), then warp 0 merges
// the per-warp candidates (the global top-k is the top-k of their union; ties to the lower index throughout).
// k <= 16, blockDim <= 1024 (nw * k candidates, at most 8 per lane in the merge).
extern "C" __global__ void route_topk2(const float* __restrict__ logits, int n, int k, int* __restrict__ idx, float* __restrict__ wts, int ld)
{
    // ld: row stride of the logits (D.S.W10 M3: 513 when the shared-expert gate is the router's row 512); 0 = n.
    logits += (size_t) blockIdx.x * (ld > 0 ? ld : n);
    idx += blockIdx.x * k;
    wts += blockIdx.x * k;
    __shared__ float rv[32];
    __shared__ float cv[256];
    __shared__ int ci[256];
    int t = threadIdx.x, lane = t & 31, w = t >> 5, nw = blockDim.x >> 5;
    float v = t < n ? logits[t] : -FLT_MAX;
    float m = v;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) rv[w] = m;
    __syncthreads();
    float mx = -FLT_MAX;
    for (int i = 0; i < nw; ++i) mx = fmaxf(mx, rv[i]);
    __syncthreads();
    float e = t < n ? expf(v - mx) : 0.f;
    float z = bsum(e);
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
        if (lane == 0) { cv[w * k + j] = bv; ci[w * k + j] = bi; }
        if (t == bi) p = -1.f;
    }
    __syncthreads();
    if (w != 0) return;
    int nc = nw * k;
    float lv[8];
    int li[8];
#pragma unroll
    for (int u = 0; u < 8; ++u)
    {
        int c = lane + 32 * u;
        lv[u] = c < nc ? cv[c] : -2.f;
        li[u] = c < nc ? ci[c] : 0x7fffffff;
    }
    float sw[16];
    int si[16];
    for (int j = 0; j < k; ++j)
    {
        float bv = -3.f;
        int bi = 0x7fffffff, bu = -1;
#pragma unroll
        for (int u = 0; u < 8; ++u)
            if (lv[u] > bv || (lv[u] == bv && li[u] < bi)) { bv = lv[u]; bi = li[u]; bu = u; }
        float gv = bv;
        int gi = bi;
        for (int o = 16; o > 0; o >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffff, gv, o);
            int oi = __shfl_xor_sync(0xffffffff, gi, o);
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u)
            if (u == bu && li[u] == gi) lv[u] = -3.f;
        sw[j] = gv;
        si[j] = gi;
    }
    if (lane == 0)
    {
        float tot = 0.f;
        for (int j = 0; j < k; ++j) tot += sw[j];
        for (int j = 0; j < k; ++j) { idx[j] = si[j]; wts[j] = sw[j] / tot; }
    }
}

// route_topk2's outputs, bit for bit, one warp per row (Strata's route_multi layout: 8 rows per 256-thread block, 16
// logits per lane in registers, no shared memory or block barriers). n == 512, k <= 16. The softmax sum keeps
// route_topk2's order: lane l's value i is thread l + 32 i there (warp i), so the 16 per-warp tree sums are added in
// warp order as bsum does; the picks are the global top-k by (p desc, index asc), as route_topk2's two-level merge.
extern "C" __global__ void __launch_bounds__(256) route_warp(const float* __restrict__ logits, int n, int k, int* __restrict__ idx,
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

// qsa_index with the heads in parallel (blockDim = ih * ihd, ihd = 128, ih <= 8) and the rotary angles computed once
// per position (were: per head, in double). Per-head RMS reductions in the order bsum uses over 128 threads.
extern "C" __global__ void qsa_index2(const float* __restrict__ qk_raw, float* __restrict__ raw_keys, float* __restrict__ block_keys,
                                      const void* __restrict__ qn_w, const void* __restrict__ kn_w, int wtype,
                                      float* __restrict__ q_out, int ih, int ihd, int ratio, int rot, const int* __restrict__ prm, float theta, float eps)
{
    const int pos = prm[0];
    __shared__ float tmp[1024];
    __shared__ float sn_s[2][128], cs_s[2][128];
    __shared__ float red[32];
    int tid = threadIdx.x, hh = tid / ihd, d = tid % ihd, lane = tid & 31, warp = tid >> 5, half_r = rot / 2;
    bool blk = (pos + 1) % ratio == 0;
    if (tid < rot)
    {
        int i = tid < half_r ? tid : tid - half_r;
        double den = pow((double) theta, (double) (2 * i) / rot);
        double ang = pos / den;
        rope_sc(ang, i, rot, theta, sn_s[0][tid], cs_s[0][tid]);
        if (blk)
        {
            // the pooled block key's angle through rope_sc like every other site (raw sin / cos ignored YaRN;
            // identical when scaling is off)
            double a2 = ((pos / ratio) * ratio) / den;
            rope_sc(a2, i, rot, theta, sn_s[1][tid], cs_s[1][tid]);
        }
    }
    if (hh == 0) raw_keys[(size_t) pos * ihd + d] = qk_raw[ih * ihd + d];
    float x = qk_raw[hh * ihd + d];
    float v = x * x;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    int w0 = hh * (ihd / 32);
    float ss = 0.f;
    for (int i = 0; i < ihd / 32; ++i) ss += red[w0 + i];
    float r = rsqrtf(ss / ihd + eps);
    tmp[tid] = x * r * (1.f + ldw(qn_w, wtype, d));
    __syncthreads();
    float q = tmp[tid];
    if (d < rot)
    {
        float sn = sn_s[0][d], cs = cs_s[0][d];
        q = d < half_r ? tmp[tid] * cs - tmp[tid + half_r] * sn : tmp[tid] * cs + tmp[tid - half_r] * sn;
    }
    q_out[hh * ihd + d] = q;
    if (!blk) return;
    // Block key of the just-completed block (threads of the first head; raw_keys[pos] was written above).
    __syncthreads();
    int b = pos / ratio;
    float m = 0.f;
    if (hh == 0)
    {
        for (int t = b * ratio; t < (b + 1) * ratio; ++t) m += raw_keys[(size_t) t * ihd + d];
        m /= ratio;
    }
    float mv = m * m;
    for (int o = 16; o > 0; o >>= 1) mv += __shfl_xor_sync(0xffffffff, mv, o);
    __syncthreads();
    if (lane == 0) red[warp] = mv;
    __syncthreads();
    if (hh != 0) return;
    float ms = 0.f;
    for (int i = 0; i < ihd / 32; ++i) ms += red[i];
    float rk = rsqrtf(ms / ihd + eps);
    tmp[d] = m * rk * (1.f + ldw(kn_w, wtype, d));
    __syncwarp();
    asm volatile("bar.sync 1, %0;" :: "r"(ihd));
    float kv = tmp[d];
    if (d < rot)
    {
        float sn = sn_s[1][d], cs = cs_s[1][d];
        kv = d < half_r ? tmp[d] * cs - tmp[d + half_r] * sn : tmp[d] * cs + tmp[d - half_r] * sn;
    }
    qsa_bk_store(block_keys, (size_t) b * ihd + d, kv);
}

// qsa_index2 for the t rows of a verify window in ONE launch (block r = row r; was one single-block launch per row,
// ~3 µs each). Rows hold consecutive positions prm_r[0] = prm_0[0] + r. The only cross-row dependency is the block
// key of a block a row completes: it averages raw keys of earlier positions, which may be earlier rows of this window
// not yet in raw_keys (another block writes them), so those are read from their rows' qk_raw — the same floats
// raw_keys gets, summed in the same order: bit-identical to the per-row launches.
extern "C" __global__ void qsa_index2_r(const float* __restrict__ qk_raw, int ni, float* __restrict__ raw_keys, float* __restrict__ block_keys,
                                        const void* __restrict__ qn_w, const void* __restrict__ kn_w, int wtype,
                                        float* __restrict__ q_out, int ih, int ihd, int ratio, int rot, const int* __restrict__ prm0, float theta, float eps)
{
    const int r = blockIdx.x;
    const int* prm = prm0 + 8 * r;
    qk_raw += (size_t) r * ni;
    q_out += (size_t) r * ih * ihd;
    const int pos = prm[0], pos_w = prm0[0];
    __shared__ float tmp[1024];
    __shared__ float sn_s[2][128], cs_s[2][128];
    __shared__ float red[32];
    int tid = threadIdx.x, hh = tid / ihd, d = tid % ihd, lane = tid & 31, warp = tid >> 5, half_r = rot / 2;
    bool blk = (pos + 1) % ratio == 0;
    if (tid < rot)
    {
        int i = tid < half_r ? tid : tid - half_r;
        double den = pow((double) theta, (double) (2 * i) / rot);
        double ang = pos / den;
        rope_sc(ang, i, rot, theta, sn_s[0][tid], cs_s[0][tid]);
        if (blk)
        {
            // the pooled block key's angle through rope_sc like every other site (raw sin / cos ignored YaRN;
            // identical when scaling is off)
            double a2 = ((pos / ratio) * ratio) / den;
            rope_sc(a2, i, rot, theta, sn_s[1][tid], cs_s[1][tid]);
        }
    }
    if (hh == 0) raw_keys[(size_t) pos * ihd + d] = qk_raw[ih * ihd + d];
    float x = qk_raw[hh * ihd + d];
    float v = x * x;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    int w0 = hh * (ihd / 32);
    float ss = 0.f;
    for (int i = 0; i < ihd / 32; ++i) ss += red[w0 + i];
    float rr = rsqrtf(ss / ihd + eps);
    tmp[tid] = x * rr * (1.f + ldw(qn_w, wtype, d));
    __syncthreads();
    float q = tmp[tid];
    if (d < rot)
    {
        float sn = sn_s[0][d], cs = cs_s[0][d];
        q = d < half_r ? tmp[tid] * cs - tmp[tid + half_r] * sn : tmp[tid] * cs + tmp[tid - half_r] * sn;
    }
    q_out[hh * ihd + d] = q;
    if (!blk) return;
    __syncthreads();
    int b = pos / ratio;
    float m = 0.f;
    if (hh == 0)
    {
        const float* base = qk_raw - (size_t) r * ni;   // row 0's qk_raw
        for (int t = b * ratio; t < (b + 1) * ratio; ++t)
        {
            const int wr = t - pos_w;   // this window's row holding position t, if any (rows <= r)
            m += (wr >= 0 && wr <= r) ? base[(size_t) wr * ni + ih * ihd + d] : raw_keys[(size_t) t * ihd + d];
        }
        m /= ratio;
    }
    float mv = m * m;
    for (int o = 16; o > 0; o >>= 1) mv += __shfl_xor_sync(0xffffffff, mv, o);
    __syncthreads();
    if (lane == 0) red[warp] = mv;
    __syncthreads();
    if (hh != 0) return;
    float ms = 0.f;
    for (int i = 0; i < ihd / 32; ++i) ms += red[i];
    float rk = rsqrtf(ms / ihd + eps);
    tmp[d] = m * rk * (1.f + ldw(kn_w, wtype, d));
    __syncwarp();
    asm volatile("bar.sync 1, %0;" :: "r"(ihd));
    float kv = tmp[d];
    if (d < rot)
    {
        float sn = sn_s[1][d], cs = cs_s[1][d];
        kv = d < half_r ? tmp[d] * cs - tmp[d + half_r] * sn : tmp[d] * cs + tmp[d - half_r] * sn;
    }
    qsa_bk_store(block_keys, (size_t) b * ihd + d, kv);
}

// Greedy pick on device: out_i[0] = argmax (ties: lower index), out_f[0] = its softmax probability. One block, 1024 thr.
extern "C" __global__ void argmax_prob(const float* __restrict__ logits, int n, int* __restrict__ out_i, float* __restrict__ out_f)
{
    __shared__ float bv_s[32];
    __shared__ int bi_s[32];
    __shared__ float m_s;
    __shared__ int i_s;
    int t = threadIdx.x, lane = t & 31, w = t >> 5;
    float bv = -FLT_MAX;
    int bi = 0x7fffffff;
    for (int i = t; i < n; i += blockDim.x)
    {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1)
    {
        float ov = __shfl_xor_sync(0xffffffff, bv, o);
        int oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { bv_s[w] = bv; bi_s[w] = bi; }
    __syncthreads();
    if (t == 0)
    {
        float b = bv_s[0];
        int ix = bi_s[0];
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i)
            if (bv_s[i] > b || (bv_s[i] == b && bi_s[i] < ix)) { b = bv_s[i]; ix = bi_s[i]; }
        m_s = b;
        i_s = ix;
    }
    __syncthreads();
    float m = m_s, z = 0.f;
    for (int i = t; i < n; i += blockDim.x) z += expf(logits[i] - m);
    z = bsum(z);
    if (t == 0) { out_i[0] = i_s; out_f[0] = 1.f / z; }
}

// ------------------------------------------------------------------------------------------------ EXL3 GEMM v2 (prefill)
// y[T, N] (f32, row-major) = xr[T, K] (f16, rotated, row-major) · Ŵ[K, N]. Block: 4 warps x one 16-column tile each
// (64 columns), GT2 tokens. Each warp decodes its 16x16 weight tile once per k-tile straight into the mma A fragment
// (as the v11 GEMV) and applies it to all GT2/8 token groups; activations are staged 4 k-tiles (64 k) at a time.
#define GT2 64
#define GK2 64
// SW (cuda LOG L-087; dense GEMM default): the slab's trellis words staged in shared memory by cp.async with the
// activations (double-buffered) and read from there, instead of a one-k-tile register prefetch + shuffles.
template <int KA, int HALF, bool H16 = false, bool SW = false, int NW = 4, int TT = GT2>
__device__ __forceinline__ void gemm2_body(const Exl3Desc& d, const half* __restrict__ xr, float* __restrict__ y, int T, int m0, int n0,
                                           half (*sX)[GK2 + 8], uint32_t (*sW)[NW][4][64] = nullptr)
{
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    int nt = n0 / 16 + warp;
    bool live = nt < tiles_n;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16;
    int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    int w_first = s_first >> 5, st0 = s_first & 31;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int q = lane & 3, gid = lane >> 2;
    float c[TT / 8][4];
#pragma unroll
    for (int g = 0; g < TT / 8; ++g) c[g][0] = c[g][1] = c[g][2] = c[g][3] = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    auto ldw = [&](int kt, uint32_t& w0, uint32_t& w1) {
        w0 = 0u; w1 = 0u;
        if (live && kt < tiles_k)
        {
            const uint32_t* tp = base + ((size_t) kt * tiles_n + nt) * nwords;
            w0 = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) w1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
    };
    uint32_t nw0 = 0u, nw1 = 0u;
    if constexpr (!SW) ldw(0, nw0, nw1);
    // Activation slabs [TT tokens][64 k] double-buffered with cp.async (cuda LOG L-081: the synchronous slab load was the
    // kernel's top stall, long scoreboard): the next slab streams in while this one is used. sX holds 2 * TT rows.
    auto load_slab = [&](int k0s, int buf) {
        for (int i = threadIdx.x; i < TT * GK2 / 8; i += blockDim.x)
        {
            int r = i / (GK2 / 8), cc = (i % (GK2 / 8)) * 8;
            bool ok = m0 + r < T && k0s + cc < d.k;
            const half* src = ok ? xr + (size_t) (m0 + r) * d.k + k0s + cc : xr;
            uint32_t dst = (uint32_t) __cvta_generic_to_shared(&sX[buf * TT + r][cc]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0));
        }
        if constexpr (SW)
        {
            constexpr int pt = nwords / 4;   // 16-byte pieces a tile
            for (int p = lane; p < 4 * pt; p += 32)
            {
                int kk = p / pt, pc = (p % pt) * 4, kt = k0s / 16 + kk;
                bool ok = live && kt < tiles_k;
                const uint32_t* src = ok ? base + ((size_t) kt * tiles_n + nt) * nwords + pc : base;
                uint32_t dst = (uint32_t) __cvta_generic_to_shared(&sW[buf][warp][kk][pc]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0));
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
    load_slab(0, 0);
    for (int k0 = 0, it = 0; k0 < d.k; k0 += GK2, ++it)
    {
        const int buf = it & 1;
        if (k0 + GK2 < d.k)
        {
            load_slab(k0 + GK2, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n");
        }
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        // H16 (BESPOKE_PF_H16ACC=1, N.3f): this slab's 4 k-tiles accumulate in f16, then join the f32 sums.
        uint32_t ch[TT / 8][2];
        if (H16)
        {
#pragma unroll
            for (int g = 0; g < TT / 8; ++g) ch[g][0] = ch[g][1] = 0u;
        }
#pragma unroll
        for (int kk = 0; kk < GK2 / 16; ++kk)
        {
            int kt = k0 / 16 + kk;
            if (kt >= tiles_k) break;
            uint32_t A, B, C;
            if constexpr (SW)
            {
                const uint32_t* tw = sW[buf][warp][kk];
                A = tw[wi0]; B = tw[wi1]; C = tw[wi2];
            }
            else
            {
            uint32_t w0 = nw0, w1 = nw1;
            ldw(kt + 1, nw0, nw1);
            if (nwords > 32)
            {
                uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
                uint32_t bb0 = __shfl_sync(0xffffffff, w0, wi1 & 31), bb1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
                uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
                A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? bb1 : bb0; C = wi2 >= 32 ? c1 : c0;
            }
            else
            {
                A = __shfl_sync(0xffffffff, w0, wi0);
                B = __shfl_sync(0xffffffff, w0, wi1);
                C = __shfl_sync(0xffffffff, w0, wi2);
            }
            }
            uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
            half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
            half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
            half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
            half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
            uint32_t a0 = h2u(d01), a1 = h2u(d45), a2 = h2u(d23), a3 = h2u(d67);
            // B fragments of two token groups per ldmatrix.x4 (L-094: 4 LDSM instead of 16 LDS.32 per k-tile; the
            // short-scoreboard / MIO stalls of the 3-blocks-an-SM staged-word kernel). Same values, same mma order.
            const int lm_mi = lane >> 3, lm_r = lane & 7;
#pragma unroll
            for (int gp = 0; gp < TT / 16; ++gp)
            {
                uint32_t bb[4];
                const uint32_t ad = (uint32_t) __cvta_generic_to_shared(&sX[buf * TT + (2 * gp + (lm_mi >> 1)) * 8 + lm_r][kk * 16 + (lm_mi & 1) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(bb[0]), "=r"(bb[1]), "=r"(bb[2]), "=r"(bb[3]) : "r"(ad));
                if (H16)
                {
                    mma16816h(ch[2 * gp], a0, a1, a2, a3, bb[0], bb[1]);
                    mma16816h(ch[2 * gp + 1], a0, a1, a2, a3, bb[2], bb[3]);
                }
                else
                {
                    mma16816(c[2 * gp], a0, a1, a2, a3, bb[0], bb[1]);
                    mma16816(c[2 * gp + 1], a0, a1, a2, a3, bb[2], bb[3]);
                }
            }
        }
        if (H16)
        {
#pragma unroll
            for (int g = 0; g < TT / 8; ++g)
            {
                float2 lo = __half22float2(*reinterpret_cast<half2*>(&ch[g][0])), hi = __half22float2(*reinterpret_cast<half2*>(&ch[g][1]));
                c[g][0] += lo.x; c[g][1] += lo.y; c[g][2] += hi.x; c[g][3] += hi.y;
            }
        }
        __syncthreads();
    }
    if (!live) return;
    int n = nt * 16 + gid;
#pragma unroll
    for (int g = 0; g < TT / 8; ++g)
    {
        int t0 = m0 + g * 8 + 2 * q;
        if (t0 < T) { y[(size_t) t0 * d.n + n] = c[g][0]; y[(size_t) t0 * d.n + n + 8] = c[g][2]; }
        if (t0 + 1 < T) { y[(size_t) (t0 + 1) * d.n + n] = c[g][1]; y[(size_t) (t0 + 1) * d.n + n + 8] = c[g][3]; }
    }
}

// exl3_gemm2 with f16 slab accumulation (BESPOKE_PF_H16ACC=1).
extern "C" __global__ void exl3_gemm2h(const Exl3Desc* __restrict__ desc, const half* __restrict__ xr, float* __restrict__ y, int T)
{
    __shared__ __align__(16) half sX[2 * GT2][GK2 + 8];
    const Exl3Desc d = *desc;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * GT2;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H, true>(d, xr, y, T, m0, n0, sX); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
    }
}

// grid (n/64, ceil(T/64)), 128 threads.
extern "C" __global__ void exl3_gemm2(const Exl3Desc* __restrict__ desc, const half* __restrict__ xr, float* __restrict__ y, int T)
{
    __shared__ __align__(16) half sX[2 * GT2][GK2 + 8];
    const Exl3Desc d = *desc;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * GT2;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H>(d, xr, y, T, m0, n0, sX); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// exl3_gemm2 capped at 64 registers for 8 blocks per SM (BESPOKE_PF_G2LB=1, cuda LOG L-082): 7 per SM left the
// 640-block grid of a 1k-token chunk a ~10 %-full second wave.
extern "C" __global__ void __launch_bounds__(128, 8) exl3_gemm2_lb8(const Exl3Desc* __restrict__ desc, const half* __restrict__ xr, float* __restrict__ y, int T)
{
    __shared__ __align__(16) half sX[2 * GT2][GK2 + 8];
    const Exl3Desc d = *desc;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * GT2;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H>(d, xr, y, T, m0, n0, sX); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// EXL3 GEMM v3 (prefill, BESPOKE_PF_GEMM3=1; cuda LOG L-050 reopen): the warps share decoded weight tiles. Block: 8
// warps over 32 output columns (2 tiles) x 256 tokens. Per 64-k slab each warp decodes ONE of the 2 x 4 weight tiles
// (its column tile, k-tile) into shared memory as mma A fragments, then applies one column tile to its own 64 tokens
// (64-row accumulators per warp, as gemm2). Decode per token is 1/4 of gemm2's; the per-output f32 mma order over the
// k-tiles is gemm2's, so y is bit-identical. grid (ceil(n/32), ceil(T/256)), 256 threads.
#define G3T 256
template <int KA, int HALF>
__device__ __forceinline__ void gemm3_body(const Exl3Desc& d, const half* __restrict__ xr, float* __restrict__ y, int T, int m0, int n0,
                                           half (*sX)[GK2 + 8], uint32_t (*sA)[4][32][4])
{
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tiles_n = d.n / 16, tiles_k = d.k / 16;
    // Decode role: column tile dct, k-tile dkk of the slab.  MMA role: column tile mct, token group mg (64 tokens).
    int dct = warp >> 2, dkk = warp & 3;
    int mct = warp & 1, mg = warp >> 1;
    int dnt = n0 / 16 + dct, mnt = n0 / 16 + mct;
    bool dlive = dnt < tiles_n, mlive = mnt < tiles_n;
    constexpr int words = HALF ? (2 * KA + 1) * 8 : KA * 16;
    constexpr int nwords = words >> 1, total = words * 16;
    int s_first = end_bit(lane * 8, KA, HALF) - 16 + total;
    int w_first = s_first >> 5, st0 = s_first & 31;
    int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
    int q = lane & 3, gid = lane >> 2;
    float c[GT2 / 8][4];
#pragma unroll
    for (int g = 0; g < GT2 / 8; ++g) c[g][0] = c[g][1] = c[g][2] = c[g][3] = 0.f;
    const uint32_t* base = (const uint32_t*) d.trellis;
    auto ldw = [&](int kt, uint32_t& w0, uint32_t& w1) {
        w0 = 0u; w1 = 0u;
        if (dlive && kt < tiles_k)
        {
            const uint32_t* tp = base + ((size_t) kt * tiles_n + dnt) * nwords;
            w0 = lane < nwords ? tp[lane] : 0u;
            if (nwords > 32) w1 = lane + 32 < nwords ? tp[lane + 32] : 0u;
        }
    };
    uint32_t nw0, nw1;
    ldw(dkk, nw0, nw1);
    for (int k0 = 0; k0 < d.k; k0 += GK2)
    {
        for (int i = threadIdx.x; i < G3T * GK2 / 8; i += blockDim.x)
        {
            int r = i / (GK2 / 8), cc = (i % (GK2 / 8)) * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + r < T && k0 + cc < d.k) v = *(const uint4*) (xr + (size_t) (m0 + r) * d.k + k0 + cc);
            *(uint4*) &sX[r][cc] = v;
        }
        {
            int kt = k0 / 16 + dkk;
            uint32_t w0 = nw0, w1 = nw1;
            ldw(kt + GK2 / 16, nw0, nw1);
            uint32_t A, B, C;
            if (nwords > 32)
            {
                uint32_t a0 = __shfl_sync(0xffffffff, w0, wi0 & 31), a1 = __shfl_sync(0xffffffff, w1, wi0 & 31);
                uint32_t bb0 = __shfl_sync(0xffffffff, w0, wi1 & 31), bb1 = __shfl_sync(0xffffffff, w1, wi1 & 31);
                uint32_t c0 = __shfl_sync(0xffffffff, w0, wi2 & 31), c1 = __shfl_sync(0xffffffff, w1, wi2 & 31);
                A = wi0 >= 32 ? a1 : a0; B = wi1 >= 32 ? bb1 : bb0; C = wi2 >= 32 ? c1 : c0;
            }
            else
            {
                A = __shfl_sync(0xffffffff, w0, wi0);
                B = __shfl_sync(0xffffffff, w0, wi1);
                C = __shfl_sync(0xffffffff, w0, wi2);
            }
            uint32_t D = __funnelshift_l(B, A, st0), E = __funnelshift_l(C, B, st0), F = C << st0;
            half2 d01 = decode_mul1_2(win16<rel_bit(0, KA, HALF)>(D, E, F), win16<rel_bit(1, KA, HALF)>(D, E, F));
            half2 d23 = decode_mul1_2(win16<rel_bit(2, KA, HALF)>(D, E, F), win16<rel_bit(3, KA, HALF)>(D, E, F));
            half2 d45 = decode_mul1_2(win16<rel_bit(4, KA, HALF)>(D, E, F), win16<rel_bit(5, KA, HALF)>(D, E, F));
            half2 d67 = decode_mul1_2(win16<rel_bit(6, KA, HALF)>(D, E, F), win16<rel_bit(7, KA, HALF)>(D, E, F));
            sA[dct][dkk][lane][0] = h2u(d01);
            sA[dct][dkk][lane][1] = h2u(d45);
            sA[dct][dkk][lane][2] = h2u(d23);
            sA[dct][dkk][lane][3] = h2u(d67);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GK2 / 16; ++kk)
        {
            if (k0 / 16 + kk >= tiles_k) break;
            uint32_t a0 = sA[mct][kk][lane][0], a1 = sA[mct][kk][lane][1], a2 = sA[mct][kk][lane][2], a3 = sA[mct][kk][lane][3];
#pragma unroll
            for (int g = 0; g < GT2 / 8; ++g)
            {
                const half* xs = &sX[mg * GT2 + g * 8 + gid][kk * 16];
                uint32_t b0 = *(const uint32_t*) (xs + 2 * q), b1 = *(const uint32_t*) (xs + 8 + 2 * q);
                mma16816(c[g], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    if (!mlive) return;
    int n = mnt * 16 + gid;
#pragma unroll
    for (int g = 0; g < GT2 / 8; ++g)
    {
        int t0 = m0 + mg * GT2 + g * 8 + 2 * q;
        if (t0 < T) { y[(size_t) t0 * d.n + n] = c[g][0]; y[(size_t) t0 * d.n + n + 8] = c[g][2]; }
        if (t0 + 1 < T) { y[(size_t) (t0 + 1) * d.n + n] = c[g][1]; y[(size_t) (t0 + 1) * d.n + n + 8] = c[g][3]; }
    }
}

extern "C" __global__ void __launch_bounds__(256) exl3_gemm3(const Exl3Desc* __restrict__ desc, const half* __restrict__ xr, float* __restrict__ y, int T)
{
    __shared__ __align__(16) half sX[G3T][GK2 + 8];
    __shared__ __align__(16) uint32_t sA[2][4][32][4];
    const Exl3Desc d = *desc;
    int n0 = blockIdx.x * 32, m0 = blockIdx.y * G3T;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm3_body<KA, H>(d, xr, y, T, m0, n0, sX, sA); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// Grouped GEMM v2: work item (descriptor, first row, rows <= 64) over gathered rows xr [A, K] -> y [A, N].
// grid (N/64, n_work), 128 threads. Same layout as prefill.cu's exl3_gemm_grouped.
struct WorkG { int desc; int row0; int rows; int pad_; };
extern "C" __global__ void exl3_gemm2_grouped(const Exl3Desc* __restrict__ descs, const WorkG* __restrict__ work,
                                              const half* __restrict__ xr, float* __restrict__ y)
{
    __shared__ __align__(16) half sX[2 * GT2][GK2 + 8];
    const WorkG wk = work[blockIdx.y];
    const Exl3Desc d = descs[wk.desc];
    int n0 = blockIdx.x * 64;
    const half* xw = xr + (size_t) wk.row0 * d.k;
    float* yw = y + (size_t) wk.row0 * d.n;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H>(d, xw, yw, wk.rows, 0, n0, sX); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// exl3_gemm2_grouped with f16 slab accumulation (BESPOKE_PF_H16ACC=1).
extern "C" __global__ void exl3_gemm2_groupedh(const Exl3Desc* __restrict__ descs, const WorkG* __restrict__ work,
                                              const half* __restrict__ xr, float* __restrict__ y)
{
    __shared__ __align__(16) half sX[2 * GT2][GK2 + 8];
    const WorkG wk = work[blockIdx.y];
    const Exl3Desc d = descs[wk.desc];
    int n0 = blockIdx.x * 64;
    const half* xw = xr + (size_t) wk.row0 * d.k;
    float* yw = y + (size_t) wk.row0 * d.n;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H, true>(d, xw, yw, wk.rows, 0, n0, sX); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// Gate + up of one expert chunk in one launch (cuda LOG L-062): grid (2 * N/64, n_work); blocks x < nblk compute the
// gate projection, the rest the up projection, each exactly as exl3_gemm2_grouped would (same body, same tiles). Two
// separate launches ran ~1.2 waves per SM each (ncu: 58–62 % SM throughput vs 75 % at 4.7 waves).
extern "C" __global__ void exl3_gemm2_grouped_gu(const Exl3Desc* __restrict__ descs, const WorkG* __restrict__ wg,
                                                 const WorkG* __restrict__ wu, const half* __restrict__ xg,
                                                 const half* __restrict__ xu, float* __restrict__ yg, float* __restrict__ yu, int nblk)
{
    __shared__ __align__(16) half sX[2 * GT2][GK2 + 8];
    const bool up = blockIdx.x >= nblk;
    const WorkG wk = (up ? wu : wg)[blockIdx.y];
    const Exl3Desc d = descs[wk.desc];
    int n0 = (blockIdx.x - (up ? nblk : 0)) * 64;
    const half* xw = (up ? xu : xg) + (size_t) wk.row0 * d.k;
    float* yw = (up ? yu : yg) + (size_t) wk.row0 * d.n;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H>(d, xw, yw, wk.rows, 0, n0, sX); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// exl3_gemm2_grouped_gu with f16 slab accumulation (BESPOKE_PF_H16ACC=1).
extern "C" __global__ void exl3_gemm2_grouped_guh(const Exl3Desc* __restrict__ descs, const WorkG* __restrict__ wg,
                                                 const WorkG* __restrict__ wu, const half* __restrict__ xg,
                                                 const half* __restrict__ xu, float* __restrict__ yg, float* __restrict__ yu, int nblk)
{
    __shared__ __align__(16) half sX[2 * GT2][GK2 + 8];
    const bool up = blockIdx.x >= nblk;
    const WorkG wk = (up ? wu : wg)[blockIdx.y];
    const Exl3Desc d = descs[wk.desc];
    int n0 = (blockIdx.x - (up ? nblk : 0)) * 64;
    const half* xw = (up ? xu : xg) + (size_t) wk.row0 * d.k;
    float* yw = (up ? yu : yg) + (size_t) wk.row0 * d.n;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H, true>(d, xw, yw, wk.rows, 0, n0, sX); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// exl3_gemm2_sw with 8 warps (128 output columns) per block sharing one activation slab (default; BESPOKE_PF_G2W8=0 off, L-095):
// 34.6 KB of shared memory for 8 warps instead of 26.6 KB for 4 (16 warps an SM instead of 12). grid (n/128, T/64).
extern "C" __global__ void __launch_bounds__(256) exl3_gemm2_sw8(const Exl3Desc* __restrict__ desc, const half* __restrict__ xr, float* __restrict__ y, int T)
{
    __shared__ __align__(16) half sX[2 * GT2][GK2 + 8];
    __shared__ __align__(16) uint32_t sW[2][8][4][64];
    const Exl3Desc d = *desc;
    int n0 = blockIdx.x * 128, m0 = blockIdx.y * GT2;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H, false, true, 8>(d, xr, y, T, m0, n0, sX, sW); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// exl3_gemm2_sw with 128 tokens a block (BESPOKE_PF_G2T=128, L-099 pending): each warp's decoded 16x16 weight tile
// feeds 16 mma instead of 8 (half the trellis decodes a token; ncu L-098 note: decode ALU and the tensor pipe contend).
// 4 warps (64 columns), sX 2 x 128 rows (36.9 KB) + sW 8 KB. grid (n/64, T/128).
extern "C" __global__ void __launch_bounds__(128) exl3_gemm2_sw4t(const Exl3Desc* __restrict__ desc, const half* __restrict__ xr, float* __restrict__ y, int T)
{
    __shared__ __align__(16) half sX[2 * 128][GK2 + 8];
    __shared__ __align__(16) uint32_t sW[2][4][4][64];
    const Exl3Desc d = *desc;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * 128;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H, false, true, 4, 128>(d, xr, y, T, m0, n0, sX, sW); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// Grouped expert GEMMs with 8 warps (128 output columns) per block sharing the activation slab (default; BESPOKE_PF_GRP8=0 off,
// L-096): grid (N/128, n_work) / (2 * N/128, n_work) for gate + up.
extern "C" __global__ void __launch_bounds__(256) exl3_gemm2_grouped8(const Exl3Desc* __restrict__ descs, const WorkG* __restrict__ work,
                                                                     const half* __restrict__ xr, float* __restrict__ y)
{
    __shared__ __align__(16) half sX[2 * GT2][GK2 + 8];
    const WorkG wk = work[blockIdx.y];
    const Exl3Desc d = descs[wk.desc];
    int n0 = blockIdx.x * 128;
    const half* xw = xr + (size_t) wk.row0 * d.k;
    float* yw = y + (size_t) wk.row0 * d.n;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H, false, false, 8>(d, xw, yw, wk.rows, 0, n0, sX); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}
extern "C" __global__ void __launch_bounds__(256) exl3_gemm2_grouped_gu8(const Exl3Desc* __restrict__ descs, const WorkG* __restrict__ wg,
                                                                        const WorkG* __restrict__ wu, const half* __restrict__ xg,
                                                                        const half* __restrict__ xu, float* __restrict__ yg, float* __restrict__ yu, int nblk)
{
    __shared__ __align__(16) half sX[2 * GT2][GK2 + 8];
    const bool up = blockIdx.x >= nblk;
    const WorkG wk = (up ? wu : wg)[blockIdx.y];
    const Exl3Desc d = descs[wk.desc];
    int n0 = (blockIdx.x - (up ? nblk : 0)) * 128;
    const half* xw = (up ? xu : xg) + (size_t) wk.row0 * d.k;
    float* yw = (up ? yu : yg) + (size_t) wk.row0 * d.n;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H, false, false, 8>(d, xw, yw, wk.rows, 0, n0, sX); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// Staged-word variants (cuda LOG L-087: exl3_gemm2_sw default; the grouped ones with BESPOKE_PF_G2SW=all).
#define G2SW_SMEM __shared__ __align__(16) half sX[2 * GT2][GK2 + 8]; __shared__ __align__(16) uint32_t sW[2][4][4][64];
extern "C" __global__ void exl3_gemm2_sw(const Exl3Desc* __restrict__ desc, const half* __restrict__ xr, float* __restrict__ y, int T)
{
    G2SW_SMEM
    const Exl3Desc d = *desc;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * GT2;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H, false, true>(d, xr, y, T, m0, n0, sX, sW); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}
extern "C" __global__ void exl3_gemm2_grouped_sw(const Exl3Desc* __restrict__ descs, const WorkG* __restrict__ work,
                                                 const half* __restrict__ xr, float* __restrict__ y)
{
    G2SW_SMEM
    const WorkG wk = work[blockIdx.y];
    const Exl3Desc d = descs[wk.desc];
    int n0 = blockIdx.x * 64;
    const half* xw = xr + (size_t) wk.row0 * d.k;
    float* yw = y + (size_t) wk.row0 * d.n;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H, false, true>(d, xw, yw, wk.rows, 0, n0, sX, sW); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}
extern "C" __global__ void exl3_gemm2_grouped_gu_sw(const Exl3Desc* __restrict__ descs, const WorkG* __restrict__ wg,
                                                    const WorkG* __restrict__ wu, const half* __restrict__ xg,
                                                    const half* __restrict__ xu, float* __restrict__ yg, float* __restrict__ yu, int nblk)
{
    G2SW_SMEM
    const bool up = blockIdx.x >= nblk;
    const WorkG wk = (up ? wu : wg)[blockIdx.y];
    const Exl3Desc d = descs[wk.desc];
    int n0 = (blockIdx.x - (up ? nblk : 0)) * 64;
    const half* xw = (up ? xu : xg) + (size_t) wk.row0 * d.k;
    float* yw = (up ? yu : yg) + (size_t) wk.row0 * d.n;
    switch (d.half_k * 16 + d.ka)
    {
#define GG(KA, H) case H * 16 + KA: gemm2_body<KA, H, false, true>(d, xw, yw, wk.rows, 0, n0, sX, sW); break;
        GG(2, 0) GG(3, 0) GG(4, 0) GG(5, 0) GG(6, 0) GG(7, 0) GG(8, 0)
        GG(1, 1) GG(2, 1) GG(3, 1) GG(4, 1)
#undef GG
        default: __trap();
    }
}

// Dense f16-weight GEMM v3 (prefill): part[z][T][out] = x[T, k-range z] · W^T. W [out, in] f16 rows are read straight
// as mma A fragments (a warp owns 16 output rows; the 4 k-tiles of a 64-wide chunk are loaded while x is staged), x
// staged as f16 [64 tokens][64 k]. grid (ceil(out/64), ceil(T/64), ksplit), 128 threads; in % 8 == 0.
extern "C" __global__ void dense_gemm3(const half* __restrict__ w, const float* __restrict__ x, float* __restrict__ part, int T, int out, int in,
                                       int ksplit, int wtype)
{
    __shared__ __align__(16) half sX[64][64 + 8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane & 3, gid = lane >> 2;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64, z = blockIdx.z;
    int kchunk = ((in + ksplit - 1) / ksplit + 63) / 64 * 64;
    int kb = z * kchunk, ke = min(in, kb + kchunk);
    int r0 = n0 + warp * 16 + gid, r1 = r0 + 8;
    const half* w0 = w + (size_t) min(r0, out - 1) * in;
    const half* w1 = w + (size_t) min(r1, out - 1) * in;
    // wtype 3: int8 rows + f16 scale per 32 weights (pairs dequantized to half2 for the A fragment).
    const int8_t* qb = (const int8_t*) w;
    const half* qs = (const half*) (qb + (size_t) out * in);
    auto pair = [&](int r, int k) -> uint32_t {
        if (wtype != 3) return *(const uint32_t*) ((r == r0 ? w0 : w1) + k);
        size_t idx = (size_t) min(r, out - 1) * in + k;
        float sc = __half2float(qs[idx >> 5]);
        half2 h = __floats2half2_rn((float) qb[idx] * sc, (float) qb[idx + 1] * sc);
        return *reinterpret_cast<uint32_t*>(&h);
    };
    bool v0 = r0 < out, v1 = r1 < out;
    float c[8][4];
#pragma unroll
    for (int g = 0; g < 8; ++g) c[g][0] = c[g][1] = c[g][2] = c[g][3] = 0.f;
    for (int k0 = kb; k0 < ke; k0 += 64)
    {
        uint32_t a[4][4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            int k = k0 + kk * 16;
            bool in_k = k < ke;
            a[kk][0] = (v0 && in_k) ? pair(r0, k + 2 * q) : 0u;
            a[kk][1] = (v1 && in_k) ? pair(r1, k + 2 * q) : 0u;
            a[kk][2] = (v0 && in_k) ? pair(r0, k + 8 + 2 * q) : 0u;
            a[kk][3] = (v1 && in_k) ? pair(r1, k + 8 + 2 * q) : 0u;
        }
        for (int i = threadIdx.x; i < 64 * 16; i += blockDim.x)
        {
            int r = i / 16, cc = (i % 16) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + r < T && k0 + cc < ke) v = *(const float4*) (x + (size_t) (m0 + r) * in + k0 + cc);
            *(half2*) &sX[r][cc] = __floats2half2_rn(v.x, v.y);
            *(half2*) &sX[r][cc + 2] = __floats2half2_rn(v.z, v.w);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            if (k0 + kk * 16 >= ke) break;
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const half* xs = &sX[g * 8 + gid][kk * 16];
                mma16816(c[g], a[kk][0], a[kk][1], a[kk][2], a[kk][3], *(const uint32_t*) (xs + 2 * q), *(const uint32_t*) (xs + 8 + 2 * q));
            }
        }
        __syncthreads();
    }
    float* y = part + (size_t) z * T * out;
#pragma unroll
    for (int g = 0; g < 8; ++g)
    {
        int t0 = m0 + g * 8 + 2 * q;
        if (t0 < T) { if (v0) y[(size_t) t0 * out + r0] = c[g][0]; if (v1) y[(size_t) t0 * out + r1] = c[g][2]; }
        if (t0 + 1 < T) { if (v0) y[(size_t) (t0 + 1) * out + r0] = c[g][1]; if (v1) y[(size_t) (t0 + 1) * out + r1] = c[g][3]; }
    }
}

// dense_gemm3hp (SD6): dense_gemm3h for f16 weights (wtype 0), pipelined — the next 64-wide k step's weight fragments are
// loaded into registers and its x tile copied by cp.async while the current step's MMAs run (dense_gemm3h waited for
// both at every step). Same grid, split-K chunks, k order, fragment roles and mma16816 sequence: bit-identical.
// grid (ceil(out/64), ceil(T/64), ksplit), 128 threads; in % 8 == 0.
__device__ __forceinline__ void cpa16zp(void* smem, const void* gmem, bool ok)
{
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(gmem), "r"(n));
}
template <bool INJ, int WM> __device__ __forceinline__ void dense_gemm3hp_b(const half* __restrict__ w, const half* __restrict__ x, float* __restrict__ part,
                                                                int T, int out, int in, int ksplit, const half* __restrict__ wi, float* __restrict__ parti)
{
    // WM = 2: 128-token tiles, 8 warps (warp & 3: the 16 output rows, warp >> 2: the 64-token half; same per-element
    // k chunks and MMA order, bit-identical); half the weight-fragment reads per MMA
    __shared__ __align__(16) half sX[2][64 * WM][64 + 8];
    const int lane = threadIdx.x & 31, wq = (threadIdx.x >> 5) & 3, wh = threadIdx.x >> 7, q = lane & 3, gid = lane >> 2;
    const int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64 * WM, mb = m0 + wh * 64, z = blockIdx.z;
    const int kchunk = ((in + ksplit - 1) / ksplit + 63) / 64 * 64;
    const int kb = z * kchunk, ke = min(in, kb + kchunk);
    const int r0 = n0 + wq * 16 + gid, r1 = r0 + 8;
    const half* w0 = w + (size_t) min(r0, out - 1) * in;
    const half* w1 = w + (size_t) min(r1, out - 1) * in;
    const bool v0 = r0 < out, v1 = r1 < out;
    auto load_a = [&](uint32_t (&a)[4][4], int k0) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            const int k = k0 + kk * 16;
            const bool in_k = k < ke;
            a[kk][0] = (v0 && in_k) ? *(const uint32_t*) (w0 + k + 2 * q) : 0u;
            a[kk][1] = (v1 && in_k) ? *(const uint32_t*) (w1 + k + 2 * q) : 0u;
            a[kk][2] = (v0 && in_k) ? *(const uint32_t*) (w0 + k + 8 + 2 * q) : 0u;
            a[kk][3] = (v1 && in_k) ? *(const uint32_t*) (w1 + k + 8 + 2 * q) : 0u;
        }
    };
    auto load_x = [&](int st, int k0) {
        // 64 rows x 64 halves: 512 chunks of 8 halves, 4 per thread (dense_gemm3h zero-filled rows >= T and k >= ke)
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int ch = threadIdx.x + i * 128 * WM, r = ch >> 3, cc = (ch & 7) * 8;
            const bool ok = m0 + r < T && k0 + cc < ke;
            cpa16zp(&sX[st][r][cc], x + (size_t) (ok ? m0 + r : 0) * in + (ok ? k0 + cc : 0), ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float c[8][4];
#pragma unroll
    for (int g = 0; g < 8; ++g) c[g][0] = c[g][1] = c[g][2] = c[g][3] = 0.f;
    uint32_t a[4][4], an[4][4];
    // INJ: n-block 0 also computes the 4-row inject projection (rows gid < 4 of one extra m16 tile; warp w: token groups
    // 2w, 2w + 1) from the same x tiles
    const bool inj = INJ && blockIdx.x == 0;
    const half* wir = wi + (size_t) (gid & 3) * in;
    float ci[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    uint32_t ai[4][2], ain[4][2];
    auto load_i = [&](uint32_t (&f)[4][2], int k0) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            const int k = k0 + kk * 16;
            const bool ok = gid < 4 && k < ke;
            f[kk][0] = ok ? *(const uint32_t*) (wir + k + 2 * q) : 0u;
            f[kk][1] = ok ? *(const uint32_t*) (wir + k + 8 + 2 * q) : 0u;
        }
    };
    int st = 0;
    if (kb < ke) { load_a(a, kb); if (inj) load_i(ai, kb); load_x(0, kb); }
    for (int k0 = kb; k0 < ke; k0 += 64)
    {
        const bool more = k0 + 64 < ke;
        if (more) { load_x(st ^ 1, k0 + 64); load_a(an, k0 + 64); if (inj) load_i(ain, k0 + 64); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            if (k0 + kk * 16 >= ke) break;
#pragma unroll
            for (int g = 0; g < 8; g += 2)
            {
                // B fragments of token groups g and g + 1 in one ldmatrix.x4 (the same values the two 32-bit loads gave)
                const int rr = wh * 64 + (g + (lane >> 4)) * 8 + (lane & 7), cc = kk * 16 + ((lane >> 3) & 1) * 8;
                const unsigned sa = (unsigned) __cvta_generic_to_shared(&sX[st][rr][cc]);
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(sa));
                mma16816(c[g], a[kk][0], a[kk][1], a[kk][2], a[kk][3], b0, b1);
                mma16816(c[g + 1], a[kk][0], a[kk][1], a[kk][2], a[kk][3], b2, b3);
                if (inj && g == 2 * wq)
                {
                    mma16816(ci[0], ai[kk][0], 0u, ai[kk][1], 0u, b0, b1);
                    mma16816(ci[1], ai[kk][0], 0u, ai[kk][1], 0u, b2, b3);
                }
            }
        }
        __syncthreads();
        if (more)
        {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
#pragma unroll
                for (int e = 0; e < 4; ++e) a[kk][e] = an[kk][e];
            if (inj)
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) { ai[kk][0] = ain[kk][0]; ai[kk][1] = ain[kk][1]; }
        }
        st ^= 1;
    }
    float* y = part + (size_t) z * T * out;
#pragma unroll
    for (int g = 0; g < 8; ++g)
    {
        int t0 = mb + g * 8 + 2 * q;
        if (t0 < T) { if (v0) y[(size_t) t0 * out + r0] = c[g][0]; if (v1) y[(size_t) t0 * out + r1] = c[g][2]; }
        if (t0 + 1 < T) { if (v0) y[(size_t) (t0 + 1) * out + r0] = c[g][1]; if (v1) y[(size_t) (t0 + 1) * out + r1] = c[g][3]; }
    }
    if (inj && gid < 4)
    {
        float* yi = parti + (size_t) z * T * 4;
#pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int t0 = mb + (2 * wq + j) * 8 + 2 * q;
            if (t0 < T) yi[(size_t) t0 * 4 + gid] = ci[j][0];
            if (t0 + 1 < T) yi[(size_t) (t0 + 1) * 4 + gid] = ci[j][1];
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) dense_gemm3hp(const half* __restrict__ w, const half* __restrict__ x, float* __restrict__ part,
                                                                int T, int out, int in, int ksplit, int wtype)
{
    dense_gemm3hp_b<false, 1>(w, x, part, T, out, in, ksplit, nullptr, nullptr);
}
// dense_gemm3hp_inj (SD6): the HC down GEMM with the 4-row inject GEMM on the same x tiles (one read of the f16 rows;
// the inject's split-K follows the down's: KL-gated, not bit-identical). wi: [4][in] f16; parti: [ksplit][T][4].
extern "C" __global__ void __launch_bounds__(128) dense_gemm3hp_inj(const half* __restrict__ w, const half* __restrict__ x, float* __restrict__ part,
                                                                    int T, int out, int in, int ksplit, const half* __restrict__ wi, float* __restrict__ parti)
{
    dense_gemm3hp_b<true, 1>(w, x, part, T, out, in, ksplit, wi, parti);
}
// dense_gemm3hp2(_inj): 128-token tiles (grid (ceil(out/64), ceil(T/128), ksplit), 256 threads); bit-identical to the above
extern "C" __global__ void __launch_bounds__(256) dense_gemm3hp2(const half* __restrict__ w, const half* __restrict__ x, float* __restrict__ part,
                                                                 int T, int out, int in, int ksplit, int wtype)
{
    dense_gemm3hp_b<false, 2>(w, x, part, T, out, in, ksplit, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(256) dense_gemm3hp2_inj(const half* __restrict__ w, const half* __restrict__ x, float* __restrict__ part,
                                                                     int T, int out, int in, int ksplit, const half* __restrict__ wi, float* __restrict__ parti)
{
    dense_gemm3hp_b<true, 2>(w, x, part, T, out, in, ksplit, wi, parti);
}

// dense_gemm3h (cuda L-148): dense_gemm3 with x already f16 (the HC norm writes its rows as f16; same values as
// dense_gemm3's own rounding, bit-identical).
extern "C" __global__ void dense_gemm3h(const half* __restrict__ w, const half* __restrict__ x, float* __restrict__ part, int T, int out, int in,
                                       int ksplit, int wtype)
{
    __shared__ __align__(16) half sX[64][64 + 8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane & 3, gid = lane >> 2;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64, z = blockIdx.z;
    int kchunk = ((in + ksplit - 1) / ksplit + 63) / 64 * 64;
    int kb = z * kchunk, ke = min(in, kb + kchunk);
    int r0 = n0 + warp * 16 + gid, r1 = r0 + 8;
    const half* w0 = w + (size_t) min(r0, out - 1) * in;
    const half* w1 = w + (size_t) min(r1, out - 1) * in;
    // wtype 3: int8 rows + f16 scale per 32 weights (pairs dequantized to half2 for the A fragment).
    const int8_t* qb = (const int8_t*) w;
    const half* qs = (const half*) (qb + (size_t) out * in);
    auto pair = [&](int r, int k) -> uint32_t {
        if (wtype != 3) return *(const uint32_t*) ((r == r0 ? w0 : w1) + k);
        size_t idx = (size_t) min(r, out - 1) * in + k;
        float sc = __half2float(qs[idx >> 5]);
        half2 h = __floats2half2_rn((float) qb[idx] * sc, (float) qb[idx + 1] * sc);
        return *reinterpret_cast<uint32_t*>(&h);
    };
    bool v0 = r0 < out, v1 = r1 < out;
    float c[8][4];
#pragma unroll
    for (int g = 0; g < 8; ++g) c[g][0] = c[g][1] = c[g][2] = c[g][3] = 0.f;
    for (int k0 = kb; k0 < ke; k0 += 64)
    {
        uint32_t a[4][4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            int k = k0 + kk * 16;
            bool in_k = k < ke;
            a[kk][0] = (v0 && in_k) ? pair(r0, k + 2 * q) : 0u;
            a[kk][1] = (v1 && in_k) ? pair(r1, k + 2 * q) : 0u;
            a[kk][2] = (v0 && in_k) ? pair(r0, k + 8 + 2 * q) : 0u;
            a[kk][3] = (v1 && in_k) ? pair(r1, k + 8 + 2 * q) : 0u;
        }
        for (int i = threadIdx.x; i < 64 * 16; i += blockDim.x)
        {
            int r = i / 16, cc = (i % 16) * 4;
            uint2 v = make_uint2(0u, 0u);
            if (m0 + r < T && k0 + cc < ke) v = *(const uint2*) (x + (size_t) (m0 + r) * in + k0 + cc);
            *(uint2*) &sX[r][cc] = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            if (k0 + kk * 16 >= ke) break;
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const half* xs = &sX[g * 8 + gid][kk * 16];
                mma16816(c[g], a[kk][0], a[kk][1], a[kk][2], a[kk][3], *(const uint32_t*) (xs + 2 * q), *(const uint32_t*) (xs + 8 + 2 * q));
            }
        }
        __syncthreads();
    }
    float* y = part + (size_t) z * T * out;
#pragma unroll
    for (int g = 0; g < 8; ++g)
    {
        int t0 = m0 + g * 8 + 2 * q;
        if (t0 < T) { if (v0) y[(size_t) t0 * out + r0] = c[g][0]; if (v1) y[(size_t) t0 * out + r1] = c[g][2]; }
        if (t0 + 1 < T) { if (v0) y[(size_t) (t0 + 1) * out + r0] = c[g][1]; if (v1) y[(size_t) (t0 + 1) * out + r1] = c[g][3]; }
    }
}

// Prefill HC up-mix fused (cuda LOG L-098): mixed[t, i] = mean_s sigmoid(up[t, s*h + i]) * normed[t, s*h + i] with
// up = down · W_up^T computed in place (W_up [hc*h, in] f16 / int8, hc = 4): warp s of a block computes the output rows
// s*h + i0 .. +15 for 64 tokens exactly as dense_gemm3 (ksplit 1) does, the sigmoids meet in shared memory and the
// mean is taken in hc_mix_rows' order (bit-identical to dense_gemm3 + dense_reduce + hc_mix_rows). The [T, hc*h] up
// tensor is never written. grid (h / 16, ceil(T / 64)), 128 threads; in % 16 == 0.
extern "C" __global__ void __launch_bounds__(128) hc_upmix(const half* __restrict__ w, const float* __restrict__ x,
    const float* __restrict__ normed, float* __restrict__ mixed, int T, int h, int in, int wtype)
{
    constexpr int HC = 4;
    __shared__ __align__(16) half sX[64][64 + 8];
    __shared__ float sU[HC][64][17];
    const int out = HC * h;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane & 3, gid = lane >> 2;
    int i0 = blockIdx.x * 16, m0 = blockIdx.y * 64;
    int r0 = warp * h + i0 + gid, r1 = r0 + 8;
    const half* w0 = w + (size_t) r0 * in;
    const half* w1 = w + (size_t) r1 * in;
    const int8_t* qb = (const int8_t*) w;
    const half* qs = (const half*) (qb + (size_t) out * in);
    auto pair = [&](int r, int k) -> uint32_t {
        if (wtype != 3) return *(const uint32_t*) ((r == r0 ? w0 : w1) + k);
        size_t idx = (size_t) r * in + k;
        float sc = __half2float(qs[idx >> 5]);
        half2 hh = __floats2half2_rn((float) qb[idx] * sc, (float) qb[idx + 1] * sc);
        return *reinterpret_cast<uint32_t*>(&hh);
    };
    float c[8][4];
#pragma unroll
    for (int g = 0; g < 8; ++g) c[g][0] = c[g][1] = c[g][2] = c[g][3] = 0.f;
    for (int k0 = 0; k0 < in; k0 += 64)
    {
        uint32_t a[4][4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            int k = k0 + kk * 16;
            bool in_k = k < in;
            a[kk][0] = in_k ? pair(r0, k + 2 * q) : 0u;
            a[kk][1] = in_k ? pair(r1, k + 2 * q) : 0u;
            a[kk][2] = in_k ? pair(r0, k + 8 + 2 * q) : 0u;
            a[kk][3] = in_k ? pair(r1, k + 8 + 2 * q) : 0u;
        }
        for (int i = threadIdx.x; i < 64 * 16; i += blockDim.x)
        {
            int r = i / 16, cc = (i % 16) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + r < T && k0 + cc < in) v = *(const float4*) (x + (size_t) (m0 + r) * in + k0 + cc);
            *(half2*) &sX[r][cc] = __floats2half2_rn(v.x, v.y);
            *(half2*) &sX[r][cc + 2] = __floats2half2_rn(v.z, v.w);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
        {
            if (k0 + kk * 16 >= in) break;
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const half* xs = &sX[g * 8 + gid][kk * 16];
                mma16816(c[g], a[kk][0], a[kk][1], a[kk][2], a[kk][3], *(const uint32_t*) (xs + 2 * q), *(const uint32_t*) (xs + 8 + 2 * q));
            }
        }
        __syncthreads();
    }
    // dense_reduce adds the single split to 0.f: the same here (keeps -0.f -> +0.f as it did).
#pragma unroll
    for (int g = 0; g < 8; ++g)
    {
        int tl = g * 8 + 2 * q;
        sU[warp][tl][gid] = sigm(0.f + c[g][0]);
        sU[warp][tl + 1][gid] = sigm(0.f + c[g][1]);
        sU[warp][tl][gid + 8] = sigm(0.f + c[g][2]);
        sU[warp][tl + 1][gid + 8] = sigm(0.f + c[g][3]);
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 64 * 16; idx += blockDim.x)
    {
        int tl = idx / 16, il = idx % 16, t = m0 + tl, i = i0 + il;
        if (t >= T) continue;
        const float* nr = normed + (size_t) t * out + i;
        float a = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < HC; ++s2) a += sU[s2][tl][il] * nr[(size_t) s2 * h];
        mixed[(size_t) t * h + i] = a / HC;
    }
}

// Rows versions of hc_down_inj / hc_up_mix (verify, T <= 8): weights read once for all rows; each row's sums in the
// order of the single-row kernels (bit-identical per row). x rows at stride `in`, outputs at stride n_down / hc / h.
extern "C" __global__ void hc_down_inj_rows(const void* __restrict__ w_down, const void* __restrict__ w_inj, int wtype,
                                            const float* __restrict__ x, float* __restrict__ down, float* __restrict__ inj,
                                            int in, int n_down, int n_inj, float div, int T)
{
    __shared__ float red[8][32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int row = blockIdx.x;
    bool is_inj = row >= n_down;
    const void* w = is_inj ? w_inj : w_down;
    int r = is_inj ? row - n_down : row, out = is_inj ? n_inj : n_down;
    int nv = in / 8;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wf[8];
    for (int v = threadIdx.x; v < nv; v += blockDim.x)
    {
        load_w8(w, hc_wt(wtype, is_inj), r, in, out, v, wf);
#pragma unroll
        for (int t = 0; t < 8; ++t)
        {
            if (t >= T) break;
            const float4 xa = ((const float4*) (x + (size_t) t * in))[2 * v], xb = ((const float4*) (x + (size_t) t * in))[2 * v + 1];
            acc[t] += wf[0] * xa.x + wf[1] * xa.y + wf[2] * xa.z + wf[3] * xa.w + wf[4] * xb.x + wf[5] * xb.y + wf[6] * xb.z + wf[7] * xb.w;
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t)
    {
        if (t >= T) break;
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0) red[t][warp] = a;
    }
    __syncthreads();
    if (threadIdx.x < T)
    {
        int t = threadIdx.x;
        float s = 0.f;
        for (int i = 0; i < nw; ++i) s += red[t][i];
        if (is_inj) inj[t * n_inj + r] = s;
        else down[t * n_down + r] = silu_(s / div);
    }
}

extern "C" __global__ void hc_up_mix_rows(const void* __restrict__ w, int wtype, const float* __restrict__ a, const float* __restrict__ normed,
                                          float* __restrict__ mixed, int in, int h, int hc, int T)
{
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int i = blockIdx.x * nw + warp;
    if (i >= h) return;
    int nv = in / 8, out = h * hc;
    float m[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wf[8];
    for (int s = 0; s < hc; ++s)
    {
        int row = s * h + i;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int v = lane; v < nv; v += 32)
        {
            load_w8(w, wtype, row, in, out, v, wf);
#pragma unroll
            for (int t = 0; t < 8; ++t)
            {
                if (t >= T) break;
                const float4 xa = ((const float4*) (a + (size_t) t * in))[2 * v], xb = ((const float4*) (a + (size_t) t * in))[2 * v + 1];
                acc[t] += wf[0] * xa.x + wf[1] * xa.y + wf[2] * xa.z + wf[3] * xa.w + wf[4] * xb.x + wf[5] * xb.y + wf[6] * xb.z + wf[7] * xb.w;
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t)
        {
            if (t >= T) break;
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            m[t] += sigm(v) * normed[(size_t) t * out + row];
        }
    }
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < T) mixed[(size_t) t * h + i] = m[t] / hc;
}

// HC kernels v3 (D.S.W0e, docs/quant-study/04-hc-rows-kernels.md): one family for every T (1..8), so a row's arithmetic
// never depends on T (plain == speculative); summation order differs from v1 -> KL-gated. BESPOKE_HC_V3=1.
//
// Down / inject: grid (ceil(R / HC3_HR), HC3_KS), 256 threads; R = n_down + n_inj weight rows; block (g, ks) covers rows
// g*HR .. and the ks-th of KS k-chunks; per (row, t) a fixed-order block sum -> part[(ks * T + t) * R + row]; the last
// block of row group g (counter cnt[g], reset by it) sums the KS partials in ks order and writes SiLU(s / div) / inj.
#define HC3_HR 2
#define HC3_KS 5
extern "C" __global__ void __launch_bounds__(256) hc_down_inj_v3(const void* __restrict__ w_down, const void* __restrict__ w_inj, int wtype,
                                          const float* __restrict__ x, float* __restrict__ down, float* __restrict__ inj,
                                          int in, int n_down, int n_inj, float div, int T, float* __restrict__ part, int* __restrict__ cnt)
{
    __shared__ float red[HC3_HR][8][8];
    __shared__ int last;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int R = n_down + n_inj, g = blockIdx.x, ks = blockIdx.y;
    const int nv = in / 8, chunk = (nv + HC3_KS - 1) / HC3_KS;
    const int v0 = ks * chunk, v1 = min(nv, v0 + chunk);
    float acc[HC3_HR][8];
#pragma unroll
    for (int hr = 0; hr < HC3_HR; ++hr)
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[hr][t] = 0.f;
    for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x)
    {
        float4 xa[8], xb[8];
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < T) { xa[t] = ((const float4*) (x + (size_t) t * in))[2 * v]; xb[t] = ((const float4*) (x + (size_t) t * in))[2 * v + 1]; }
#pragma unroll
        for (int hr = 0; hr < HC3_HR; ++hr)
        {
            const int row = g * HC3_HR + hr;
            if (row >= R) break;
            const bool is_inj = row >= n_down;
            float wf[8];
            load_w8(is_inj ? w_inj : w_down, hc_wt(wtype, is_inj), is_inj ? row - n_down : row, in, is_inj ? n_inj : n_down, v, wf);
#pragma unroll
            for (int t = 0; t < 8; ++t)
            {
                if (t >= T) break;
                acc[hr][t] += wf[0] * xa[t].x + wf[1] * xa[t].y + wf[2] * xa[t].z + wf[3] * xa[t].w
                            + wf[4] * xb[t].x + wf[5] * xb[t].y + wf[6] * xb[t].z + wf[7] * xb[t].w;
            }
        }
    }
#pragma unroll
    for (int hr = 0; hr < HC3_HR; ++hr)
#pragma unroll
        for (int t = 0; t < 8; ++t)
        {
            if (t >= T) break;
            float a = acc[hr][t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0) red[hr][t][warp] = a;
        }
    __syncthreads();
    if (threadIdx.x < HC3_HR * T)
    {
        const int hr = threadIdx.x / T, t = threadIdx.x % T, row = g * HC3_HR + hr;
        if (row < R)
        {
            float s = 0.f;
            for (int i = 0; i < 8; ++i) s += red[hr][t][i];
            part[((size_t) ks * T + t) * R + row] = s;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&cnt[g], 1) == HC3_KS - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < HC3_HR * T)
    {
        const int hr = threadIdx.x / T, t = threadIdx.x % T, row = g * HC3_HR + hr;
        if (row < R)
        {
            float s = 0.f;
            for (int k = 0; k < HC3_KS; ++k) s += ((volatile float*) part)[((size_t) k * T + t) * R + row];
            if (row >= n_down) inj[t * n_inj + row - n_down] = s;
            else down[t * n_down + row] = silu_(s / div);
        }
    }
    if (threadIdx.x == 0) cnt[g] = 0;
}

// Up-mix v3: grid ceil(h / 8), 256 threads; the T down rows (in <= 512 floats each) staged in shared memory; warp ->
// output i; lane l -> stream s = l / 8, sub-lane q = l % 8 striding the in / 8 vectors; 8-lane tree; stream leaders'
// sigm(acc) * normed summed in stream order (0, 1, 2, 3) by lane 0. hc == 4.
extern "C" __global__ void __launch_bounds__(256) hc_up_mix_v3(const void* __restrict__ w, int wtype, const float* __restrict__ a,
                                        const float* __restrict__ normed, float* __restrict__ mixed, int in, int h, int hc, int T)
{
    __shared__ __align__(16) float sa[8 * 512];
    for (int k = threadIdx.x; k < T * in; k += blockDim.x) sa[k] = a[k];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int i = blockIdx.x * 8 + warp;
    if (i >= h) return;
    const int st = lane >> 3, q = lane & 7, nv = in / 8, out = h * hc, row = st * h + i;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int v = q; v < nv; v += 8)
    {
        float wf[8];
        load_w8(w, wtype, row, in, out, v, wf);
#pragma unroll
        for (int t = 0; t < 8; ++t)
        {
            if (t >= T) break;
            const float4 xa = ((const float4*) (sa + t * in))[2 * v], xb = ((const float4*) (sa + t * in))[2 * v + 1];
            acc[t] += wf[0] * xa.x + wf[1] * xa.y + wf[2] * xa.z + wf[3] * xa.w + wf[4] * xb.x + wf[5] * xb.y + wf[6] * xb.z + wf[7] * xb.w;
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t)
    {
        if (t >= T) break;
        float v = acc[t];
        v += __shfl_xor_sync(0xffffffff, v, 4);
        v += __shfl_xor_sync(0xffffffff, v, 2);
        v += __shfl_xor_sync(0xffffffff, v, 1);
        float m = sigm(v) * normed[(size_t) t * out + row];
        const float m1 = __shfl_sync(0xffffffff, m, 8), m2 = __shfl_sync(0xffffffff, m, 16), m3 = __shfl_sync(0xffffffff, m, 24);
        if (lane == 0) mixed[(size_t) t * h + i] = (((m + m1) + m2) + m3) / hc;
    }
}

// hc_down_inj_rows with HR output rows per block (decode gap D.2): the T x rows are read once per block for HR rows
// (was: once per row, ~T x 40 KB of L2 traffic per output row). Each row keeps the old thread -> slice assignment,
// warp tree and warp order (blockDim 256): bit-identical. grid ceil((n_down + n_inj) / HR), 256 threads.
#define HR 4
extern "C" __global__ void __launch_bounds__(256) hc_down_inj_rows2(const void* __restrict__ w_down, const void* __restrict__ w_inj, int wtype,
                                             const float* __restrict__ x, float* __restrict__ down, float* __restrict__ inj,
                                             int in, int n_down, int n_inj, float div, int T)
{
    __shared__ float red[HR][8][8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int row0 = blockIdx.x * HR, n_all = n_down + n_inj;
    int nv = in / 8;
    float acc[HR][8];
#pragma unroll
    for (int q = 0; q < HR; ++q)
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[q][t] = 0.f;
    float wf[HR][8];
    for (int v = threadIdx.x; v < nv; v += blockDim.x)
    {
#pragma unroll
        for (int q = 0; q < HR; ++q)
        {
            const int row = row0 + q;
            if (row >= n_all) break;
            const bool is_inj = row >= n_down;
            load_w8(is_inj ? w_inj : w_down, hc_wt(wtype, is_inj), is_inj ? row - n_down : row, in, is_inj ? n_inj : n_down, v, wf[q]);
        }
#pragma unroll
        for (int t = 0; t < 8; ++t)
        {
            if (t >= T) break;
            const float4 xa = ((const float4*) (x + (size_t) t * in))[2 * v], xb = ((const float4*) (x + (size_t) t * in))[2 * v + 1];
#pragma unroll
            for (int q = 0; q < HR; ++q)
            {
                if (row0 + q >= n_all) break;
                acc[q][t] += wf[q][0] * xa.x + wf[q][1] * xa.y + wf[q][2] * xa.z + wf[q][3] * xa.w + wf[q][4] * xb.x + wf[q][5] * xb.y + wf[q][6] * xb.z + wf[q][7] * xb.w;
            }
        }
    }
#pragma unroll
    for (int q = 0; q < HR; ++q)
#pragma unroll
        for (int t = 0; t < 8; ++t)
        {
            if (t >= T) break;
            float a = acc[q][t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0) red[q][t][warp] = a;
        }
    __syncthreads();
    if (threadIdx.x < HR * T)
    {
        const int q = threadIdx.x / T, t = threadIdx.x % T, row = row0 + q;
        if (row < n_all)
        {
            float s = 0.f;
            for (int i = 0; i < nw; ++i) s += red[q][t][i];
            if (row >= n_down) inj[t * n_inj + (row - n_down)] = s;
            else down[t * n_down + row] = silu_(s / div);
        }
    }
}

// hc_up_mix_rows with the hc rows' weight loads issued together (decode gap D.2; was one row after the other, latency-
// bound). Each output's sums, reductions and the m accumulation keep their order: bit-identical. Same grid / block.
extern "C" __global__ void hc_up_mix_rows2(const void* __restrict__ w, int wtype, const float* __restrict__ a, const float* __restrict__ normed,
                                           float* __restrict__ mixed, int in, int h, int hc, int T)
{
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int i = blockIdx.x * nw + warp;
    if (i >= h || hc > 4) return;
    int nv = in / 8, out = h * hc;
    float m[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc[4][8];
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[s][t] = 0.f;
    float wf[4][8];
    for (int v = lane; v < nv; v += 32)
    {
#pragma unroll
        for (int s = 0; s < 4; ++s)
            if (s < hc) load_w8(w, wtype, s * h + i, in, out, v, wf[s]);
#pragma unroll
        for (int t = 0; t < 8; ++t)
        {
            if (t >= T) break;
            const float4 xa = ((const float4*) (a + (size_t) t * in))[2 * v], xb = ((const float4*) (a + (size_t) t * in))[2 * v + 1];
#pragma unroll
            for (int s = 0; s < 4; ++s)
                if (s < hc) acc[s][t] += wf[s][0] * xa.x + wf[s][1] * xa.y + wf[s][2] * xa.z + wf[s][3] * xa.w + wf[s][4] * xb.x + wf[s][5] * xb.y + wf[s][6] * xb.z + wf[s][7] * xb.w;
        }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        if (s >= hc) break;
        const int row = s * h + i;
#pragma unroll
        for (int t = 0; t < 8; ++t)
        {
            if (t >= T) break;
            float v = acc[s][t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            m[t] += sigm(v) * normed[(size_t) t * out + row];
        }
    }
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < T) mixed[(size_t) t * h + i] = m[t] / hc;
}

// Approximate top-32 of n logits (draft distributions for speculative sampling): each of 1024 threads keeps the
// best 4 of its strided share, then a bitonic sort of the 4,096 candidates in shared memory (descending, ties to the
// lower id). One block, 1024 threads; out ids / vals [32].
// Draft picks over the vocabulary in two phases (N.3a; the one-block argmax_prob / topk32_vocab took ~0.1 ms each per draft,
// Strata's argmax + prob 0.013 ms). argmax_part: grid G blocks x 256 threads, block b scans its chunk: max, its index
// (ties: lower index) and sum exp(x - max) (online softmax). argmax_final: one block combines -> out_i, out_f = 1 / z.
extern "C" __global__ void argmax_part(const float* __restrict__ logits, int n, float* __restrict__ pm, float* __restrict__ ps, int* __restrict__ pi)
{
    __shared__ float sm[256];
    __shared__ int si[256];
    __shared__ float ss[256];
    int G = gridDim.x, b = blockIdx.x, t = threadIdx.x;
    int c0 = (int) ((long long) n * b / G), c1 = (int) ((long long) n * (b + 1) / G);
    float m = -FLT_MAX, z = 0.f;
    int mi = 0x7fffffff;
    for (int i = c0 + t; i < c1; i += blockDim.x)
    {
        float x = logits[i];
        if (x > m) { z = z * expf(m - x) + 1.f; m = x; mi = i; }
        else z += expf(x - m);
    }
    sm[t] = m; si[t] = mi; ss[t] = z;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1)
    {
        if (t < o)
        {
            float m2 = sm[t + o], z2 = ss[t + o];
            int i2 = si[t + o];
            float m1 = sm[t], z1 = ss[t];
            int i1 = si[t];
            float M = fmaxf(m1, m2);
            ss[t] = (m1 == -FLT_MAX ? 0.f : z1 * expf(m1 - M)) + (m2 == -FLT_MAX ? 0.f : z2 * expf(m2 - M));
            sm[t] = M;
            si[t] = (m2 > m1 || (m2 == m1 && i2 < i1)) ? i2 : i1;
        }
        __syncthreads();
    }
    if (t == 0) { pm[b] = sm[0]; ps[b] = ss[0]; pi[b] = si[0]; }
}

extern "C" __global__ void argmax_final(const float* __restrict__ pm, const float* __restrict__ ps, const int* __restrict__ pi, int G,
                                        int* __restrict__ out_i, float* __restrict__ out_f)
{
    if (threadIdx.x != 0) return;
    float m = -FLT_MAX;
    int mi = 0x7fffffff;
    for (int b = 0; b < G; ++b)
        if (pm[b] > m || (pm[b] == m && pi[b] < mi)) { m = pm[b]; mi = pi[b]; }
    float z = 0.f;
    for (int b = 0; b < G; ++b) if (pm[b] != -FLT_MAX) z += ps[b] * expf(pm[b] - m);
    out_i[0] = mi;
    out_f[0] = 1.f / z;
}

// Top-32 in two phases: topk32_part (grid G x 256): each thread keeps its top 4 over its stride of the block's chunk,
// the block sorts its 1,024 candidates (bitonic, descending by (value, -id)) and writes its best 32; topk32_merge (one
// block, 1024 threads) sorts the G * 32 <= 2048 candidates and writes the top 32 (same tie order as topk32_vocab).
__device__ __forceinline__ void bitonic_desc(float* sv, int* si, int N)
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

extern "C" __global__ void topk32_part(const float* __restrict__ logits, int n, float* __restrict__ cv, int* __restrict__ ci)
{
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int G = gridDim.x, b = blockIdx.x, t = threadIdx.x;
    int c0 = (int) ((long long) n * b / G), c1 = (int) ((long long) n * (b + 1) / G);
    // Each thread keeps its top kq = 1024 / blockDim.x (4 at 256 threads for draft picks, 8 at 128 for sampling candidates).
    const int kq = 1024 / blockDim.x;
    float v[8];
    int id[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = -FLT_MAX; id[j] = 0x7fffffff; }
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
    bitonic_desc(sv, si, 1024);
    if (t < 32) { cv[b * 32 + t] = sv[t]; ci[b * 32 + t] = si[t]; }
}

// SD2a: the draft's top-32 (ids, logit bits) into mapped host memory out[1..65), then the sequence word out[0] = ++*ctr
// (device counter) after a system fence: the host spins on out[0] instead of copying and synchronizing. 64 threads.
extern "C" __global__ void draft_publish(const int* __restrict__ ids, const float* __restrict__ vals, unsigned* __restrict__ ctr,
                                         volatile unsigned* __restrict__ out)
{
    const int i = threadIdx.x;
    if (i < 32) out[1 + i] = (unsigned) ids[i];
    else if (i < 64) out[1 + i] = __float_as_uint(vals[i - 32]);
    __syncthreads();
    if (i == 0)
    {
        __threadfence_system();
        const unsigned c = *ctr + 1;
        *ctr = c;
        out[0] = c;
    }
}

extern "C" __global__ void topk32_merge(const float* __restrict__ cv, const int* __restrict__ ci, int m, int* __restrict__ out_ids, float* __restrict__ out_vals)
{
    __shared__ float sv[2048];
    __shared__ int si[2048];
    for (int k = threadIdx.x; k < 2048; k += blockDim.x)
    {
        sv[k] = k < m ? cv[k] : -FLT_MAX;
        si[k] = k < m ? ci[k] : 0x7fffffff;
    }
    __syncthreads();
    bitonic_desc(sv, si, 2048);
    if (threadIdx.x < 32) { out_ids[threadIdx.x] = si[threadIdx.x]; out_vals[threadIdx.x] = sv[threadIdx.x]; }
}

// cuda L-183: topk32_part / topk32_merge for all t rows of a verify in one launch each (row = blockIdx.y / blockIdx.x),
// the same per-row arithmetic; the merge writes ids and value bits into one [t][64] buffer for one host copy.
extern "C" __global__ void topk32_part_rows(const float* __restrict__ logits, int n, float* __restrict__ cv, int* __restrict__ ci)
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
    for (int j = 0; j < 8; ++j) { v[j] = -FLT_MAX; id[j] = 0x7fffffff; }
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
    bitonic_desc(sv, si, 1024);
    if (t < 32) { cv[b * 32 + t] = sv[t]; ci[b * 32 + t] = si[t]; }
}
extern "C" __global__ void topk32_merge_rows(const float* __restrict__ cv, const int* __restrict__ ci, int m, int* __restrict__ out)
{
    __shared__ float sv[2048];
    __shared__ int si[2048];
    const size_t r = blockIdx.x;
    cv += r * m;
    ci += r * m;
    for (int k = threadIdx.x; k < 2048; k += blockDim.x)
    {
        sv[k] = k < m ? cv[k] : -FLT_MAX;
        si[k] = k < m ? ci[k] : 0x7fffffff;
    }
    __syncthreads();
    bitonic_desc(sv, si, 2048);
    if (threadIdx.x < 32) { out[r * 64 + threadIdx.x] = si[threadIdx.x]; out[r * 64 + 32 + threadIdx.x] = __float_as_int(sv[threadIdx.x]); }
}

extern "C" __global__ void topk32_vocab(const float* __restrict__ logits, int n, int* __restrict__ out_ids, float* __restrict__ out_vals)
{
    __shared__ float sv[4096];
    __shared__ int si[4096];
    int t = threadIdx.x;
    float v[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    int id[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    for (int i = t; i < n; i += blockDim.x)
    {
        float x = logits[i];
        if (x > v[3])
        {
            int j = 3;
            while (j > 0 && x > v[j - 1]) { v[j] = v[j - 1]; id[j] = id[j - 1]; --j; }
            v[j] = x; id[j] = i;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) { sv[t * 4 + j] = v[j]; si[t * 4 + j] = id[j]; }
    __syncthreads();
    // Bitonic sort, descending by (value, -id).
    for (int size = 2; size <= 4096; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1)
        {
            for (int k = t; k < 2048; k += blockDim.x)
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
    if (t < 32) { out_ids[t] = si[t]; out_vals[t] = sv[t]; }
}

// MTP drafter never stalls (WORKPLAN 2.3, cuda LOG L-043): after routing the draft layer, each selected expert that is
// not resident is replaced by a resident one of the same selection with weight 0, and the kept weights are rescaled to
// the original total. No copy is issued; verify keeps the output exact. If none of the selection is resident, nothing
// changes (the misses are staged as usual). One warp.
// D.S.W7: drafter-only expert top-m (BESPOKE_MTP_TOPK=m < k): the router's selection is sorted by weight; keep the
// first m, rescale them to the original total, the rest become the first expert at weight 0 (k-wide buffers kept).
extern "C" __global__ void route_cut(int* __restrict__ idx, float* __restrict__ w, int k, int m)
{
    if (threadIdx.x != 0 || m >= k || m < 1) return;
    float tot = 0.f, kept = 0.f;
    for (int j = 0; j < k; ++j) { tot += w[j]; if (j < m) kept += w[j]; }
    if (kept <= 0.f) return;
    float sc = tot / kept;
    for (int j = 0; j < k; ++j)
    {
        if (j < m) w[j] *= sc;
        else { idx[j] = idx[0]; w[j] = 0.f; }
    }
}

extern "C" __global__ void route_skip_missing(int* __restrict__ idx, float* __restrict__ w, const int* __restrict__ resid,
                                             int layer, int n_exp, int k)
{
    if (threadIdx.x != 0) return;
    int keep = -1;
    float tot = 0.f, kept = 0.f;
    for (int j = 0; j < k; ++j)
    {
        tot += w[j];
        if (resid[layer * n_exp + idx[j]] >= 0) { kept += w[j]; if (keep < 0) keep = idx[j]; }
    }
    if (keep < 0 || kept <= 0.f) return;
    float sc = tot / kept;
    for (int j = 0; j < k; ++j)
    {
        if (resid[layer * n_exp + idx[j]] >= 0) w[j] *= sc;
        else { idx[j] = keep; w[j] = 0.f; }
    }
}


// ------------------------------------------------------------------------------------------------ CPU expert tier
// (WORKPLAN 3.6b, cuda LOG L-046) Mapped host block layout (ints / floats): [0] post sequence, [16] done sequence,
// [31] rows T, [32] count, [33 ..] (slot, cpu expert id) pairs, x at float offset 256 (T × h floats, room for 8 rows),
// outputs at 256 + 8h (count × T × h).

// Post this layer's CPU-tier experts (stage_rec == -3) and the input row; bump the device sequence and publish it.
extern "C" __global__ void cpu_post(const int* __restrict__ stage_rec, const int* __restrict__ idx, const int* __restrict__ cpu_tab,
                                    const float* __restrict__ x, volatile int* host, unsigned* __restrict__ seq, int l, int n_exp, int nr, int h)
{
    // A layer without CPU-tier experts posts nothing (count 0, no input copy, no sequence bump): cpu_gather sees the
    // count and returns at once (cuda LOG L-059; before, every layer paid a CPU round trip).
    __shared__ int ns;
    if (threadIdx.x == 0)
    {
        int n = 0;
        for (int j = 0; j < nr; ++j)
            if (stage_rec[j] == -3) { host[33 + 2 * n] = j; host[34 + 2 * n] = cpu_tab[(size_t) l * n_exp + idx[j]]; ++n; }
        host[32] = n;
        host[31] = 1;
        ns = n;
    }
    __syncthreads();
    if (ns == 0) { __threadfence_system(); return; }
    // 16-byte stores over PCIe (L-090: 4-byte stores made the post ~4-8 µs)
    float4* hx = (float4*) (host + 256);
    for (int i = threadIdx.x; i < h / 4; i += blockDim.x) hx[i] = ((const float4*) x)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { unsigned s = *seq + 1; *seq = s; __threadfence_system(); host[0] = (int) s; }
}

// Wait until the CPU answered the current sequence, then copy its outputs into the routed experts' output rows.
extern "C" __global__ void cpu_gather(volatile int* host, const unsigned* __restrict__ seq, float* __restrict__ yd, int nr, int h)
{
    __shared__ int n;
    if (threadIdx.x == 0)
    {
        n = host[32];   // written by this layer's post (stream order); 0 = nothing was posted
        if (n > 0)
        {
            unsigned s = *seq;
            while ((unsigned) host[16] != s) { __nanosleep(200); }
            __threadfence_system();
        }
    }
    __syncthreads();
    // Every block waited for the answer above; 16-byte reads spread over the grid (L-090: scalar reads from host
    // memory by one block were PCIe round-trip bound, ~1 µs per 1 KB).
    const float4* hy = (const float4*) ((const float*) (host + 256) + 8 * h);
    const int h4 = h / 4;
    for (int q = 0; q < n; ++q)
    {
        int j = host[33 + 2 * q];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < h4; i += gridDim.x * blockDim.x)
            ((float4*) yd)[(size_t) j * h4 + i] = hy[(size_t) q * h4 + i];
    }
}

// Multi-row (verify) variant: the layer's CPU-tier unique experts (uniq_rec == -3) for all T rows of x.
extern "C" __global__ void cpu_post_rows(const int* __restrict__ uniq_rec, const int* __restrict__ uniq_id, const int* __restrict__ cpu_tab,
                                         const float* __restrict__ x, volatile int* host, unsigned* __restrict__ seq, int l, int n_exp,
                                         int nu_max, int t, int h)
{
    __shared__ int ns;
    if (threadIdx.x == 0)
    {
        int n = 0;
        for (int q = 0; q < nu_max; ++q)
            if (uniq_rec[q] == -3) { host[33 + 2 * n] = q; host[34 + 2 * n] = cpu_tab[(size_t) l * n_exp + uniq_id[q]]; ++n; }
        host[32] = n;
        host[31] = t;
        ns = n;
    }
    __syncthreads();
    if (ns == 0) { __threadfence_system(); return; }   // nothing for the CPU (see cpu_post)
    float4* hx = (float4*) (host + 256);
    for (int i = threadIdx.x; i < t * h / 4; i += blockDim.x) hx[i] = ((const float4*) x)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { unsigned s = *seq + 1; *seq = s; __threadfence_system(); host[0] = (int) s; }
}

// Wait for the answer, then copy expert q's T output rows into yd[uniq slot][row][:].
extern "C" __global__ void cpu_gather_rows(volatile int* host, const unsigned* __restrict__ seq, float* __restrict__ yd, int t, int h)
{
    __shared__ int n;
    if (threadIdx.x == 0)
    {
        n = host[32];   // written by this layer's post (stream order); 0 = nothing was posted
        if (n > 0)
        {
            unsigned s = *seq;
            while ((unsigned) host[16] != s) { __nanosleep(200); }
            __threadfence_system();
        }
    }
    __syncthreads();
    const float4* hy = (const float4*) ((const float*) (host + 256) + 8 * h);
    const int th4 = t * h / 4;
    for (int q = 0; q < n; ++q)
    {
        int u = host[33 + 2 * q];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < th4; i += gridDim.x * blockDim.x)
            ((float4*) yd)[(size_t) u * th4 + i] = hy[(size_t) q * th4 + i];
    }
}

// ------------------------------------------------------------------------------------------------ staging by DMA (Phase V.2)
// Strata's copy-engine path (docs/research/2026-11-10-strata-decode.md): instead of moe_stage (a copy kernel on the SMs),
// the layer's staged misses are posted to a host thread that issues them as DMA on its own stream and writes a landed
// counter after them; the staged experts' GEMVs wait for that counter. Mapped host ring (u32 words): [0] latest post k;
// record r at 1 + r * DMA_REC: [layer, n, (key = l * n_exp + e, staging slot) * n].
#define DMA_RING 128
#define DMA_MAX 64
#define DMA_REC (2 + 2 * DMA_MAX)

// One thread: post layer l's staged unique experts (uniq_rec >= 0) of a verify window; *cur = this post's k (0: none,
// the wait passes at once).
extern "C" __global__ void dma_post_rows(const int* __restrict__ uniq_id, const int* __restrict__ uniq_rec, int nu_max, int l,
                                         int n_exp, volatile unsigned* host, unsigned* ctr, unsigned* cur)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int n = 0;
    for (int q = 0; q < nu_max && n < DMA_MAX; ++q)
        if (uniq_rec[q] >= 0) ++n;
    if (n == 0) { *cur = 0u; return; }
    unsigned k = *ctr + 1u;
    *ctr = k;
    volatile unsigned* rec = host + 1 + (size_t) (k % DMA_RING) * DMA_REC;
    rec[0] = (unsigned) l;
    rec[1] = (unsigned) n;
    int j = 0;
    for (int q = 0; q < nu_max && j < n; ++q)
        if (uniq_rec[q] >= 0) { rec[2 + 2 * j] = (unsigned) (l * n_exp + uniq_id[q]); rec[3 + 2 * j] = (unsigned) uniq_rec[q]; ++j; }
    __threadfence_system();
    host[0] = k;
    __threadfence_system();
    *cur = k;
}

// One thread: wait until the host's DMA stream has written landed >= *cur (the post's k).
extern "C" __global__ void dma_wait(const volatile unsigned* landed, const unsigned* cur)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned k = *cur;
    if (k == 0u) return;
    while (*landed < k) { __nanosleep(64); }
    __threadfence();
}

// int4 draft head GEMV (wtype 4: [out][in/2] nibbles + 8, even index low, then f16 scales [out][in/32]; cuda LOG
// L-086): a lane takes 32 weights (one 16-byte load + its scale) at a time, a warp 4 rows at once (12 loads in flight
// for in = 2560), x in shared memory padded to 33 floats per 32 (a lane's 32 values on 32 distinct banks).
// grid: any (rows strided over all warps), 256 threads, dynamic smem (in / 32) * 33 * 4. in % 32 == 0, in <= 4096.
extern "C" __global__ void __launch_bounds__(256) gemv_q4_rows(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                                               float* __restrict__ y, int out, int in)
{
    extern __shared__ float sxp[];
    const int nc = in >> 5, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < in; i += blockDim.x) sxp[(i >> 5) * 33 + (i & 31)] = x[i];
    __syncthreads();
    const half* sc = (const half*) (w + (size_t) out * in / 2);
    const int nwarps = gridDim.x * (blockDim.x >> 5);
    for (int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4; r0 < out; r0 += nwarps * 4)
    {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int c = lane; c < nc; c += 32)
        {
            uint4 q[4];
            float s[4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                int row = min(r0 + r, out - 1);
                q[r] = __ldg(((const uint4*) (w + (size_t) row * in / 2)) + c);
                s[r] = __half2float(sc[(size_t) row * nc + c]);
            }
            const float* xc = sxp + c * 33;
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                const uint32_t u[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
                float t = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k)
#pragma unroll
                    for (int j = 0; j < 8; ++j) t = fmaf((float) ((int) ((u[k] >> (4 * j)) & 15u) - 8), xc[8 * k + j], t);
                acc[r] = fmaf(s[r], t, acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
        {
            float a = acc[r];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && r0 + r < out) y[r0 + r] = a;
        }
    }
}


// ------------------------------------------------------------------------------------------------ KV streaming (Phase K)
// Strata's method (strata include/strata/kernels/kv_stream.hpp, src/kernels/cuda/kv_stream.cu). A streamed attention
// layer keeps its AUTHORITATIVE K/V in pinned, device-mapped host memory, identity layout [cell][kv head][hd] f16.
// VRAM holds `n_slots` pages of KVP cells (the layer's kcache / vcache become the slot pools, same row layout), and
// pt[block] is the slot holding that block, or -1. After the selection and before the attention, kv_resolve makes
// every selected block resident: hits get this call's epoch and their clock reference bit, a missing block is claimed
// once (-1 -> -2), victims come from a CLOCK sweep that never takes a slot this call uses, the table is re-pointed,
// and kv_copy pulls the missed blocks from the host copy (zero-copy over PCIe). Appends (attn_prep) write the host
// copy always and the slot only if resident, so nothing goes stale.
// Ours on top: kv_resolve also writes each row's selection remapped to physical rows (slot * KVP + cell % KVP), so the
// decode attention kernels read it as an ordinary selection, unchanged (same values, same order: bit-identical).
// One int buffer per layer: [ctl 32][pt n_blocks][slot_block n_slots][stamp][ref][miss_block][miss_slot].
// ctl: [0] epoch [1] clock hand [2] blocks placed this call [3] overflow count [4] max placed in one call;
// u64 at ints 8 misses, 10 lookups, 12 calls, 14 evictions, 16 prefill slot refreshes.
#define KV_RT 1024
#define KV_CTL 32
__device__ __forceinline__ int kv_block_scan(int v, int* warp_sums, int& total)
{
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0)
    {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, t, o); if (lane >= o) t += y; }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

// sel: nrows rows of positions at stride sel_stride (null: positions 0 .. n-1, the dense branch); row r's count at
// prm[8 * r + 2]. sel_out: the same rows remapped to physical slot rows. One block of KV_RT threads; n_slots >= KV_RT.
extern "C" __global__ void __launch_bounds__(KV_RT) kv_resolve(int* __restrict__ map, int n_blocks, int n_slots,
    const int* __restrict__ sel, int sel_stride, const int* __restrict__ prm, int nrows, int* __restrict__ sel_out)
{
    int* ctl = map;
    int* pt = map + KV_CTL;
    int* slot_block = pt + n_blocks;
    int* stamp = slot_block + n_slots;
    int* ref = stamp + n_slots;
    int* miss_block = ref + n_slots;
    int* miss_slot = miss_block + n_slots;
    __shared__ int s_nmiss, s_lookups, s_cut, s_evict, s_over;
    __shared__ int warp_sums[32];
    const int epoch = ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; s_evict = 0; s_over = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int r = 0; r < nrows; ++r)
    {
        const int n = prm[8 * r + 2];
        const int* ids = sel ? sel + (size_t) r * sel_stride : nullptr;
        for (int i = threadIdx.x; i < n; i += KV_RT)
        {
            const int b = (ids ? ids[i] : i) / KVP;
            if (i > 0 && (ids ? ids[i - 1] : i - 1) / KVP == b) continue;   // one lookup per run of a block
            ++lookups;
            const int sl = pt[b];
            if (sl >= 0) { stamp[sl] = epoch; ref[sl] = 1; }
            else if (sl == -1 && atomicCAS(&pt[b], -1, -2) == -1)
            {
                const int k = atomicAdd(&s_nmiss, 1);
                if (k < n_slots) miss_block[k] = b;
                else { pt[b] = -1; atomicAdd(&s_over, 1); }
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand; a slot this call uses (stamp == epoch) is never taken, a
    //    referenced one loses its bit as the hand passes and is taken on the next pass.
    const int need = min(s_nmiss, n_slots), n = n_slots;
    int hand = ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += KV_RT)
    {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = stamp[j] == epoch;
        const bool cand = !mine && (slot_block[j] < 0 || ref[j] == 0);
        int total = 0;
        const int rank = kv_block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = KV_RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) { miss_slot[got + rank] = j; stamp[j] = epoch; }
        else if (threadIdx.x < cut && !mine) ref[j] = 0;
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; kv_copy fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += KV_RT)
    {
        const int b = miss_block[k];
        if (k >= placed) { pt[b] = -1; atomicAdd(&s_over, 1); continue; }
        const int sl = miss_slot[k];
        const int old = slot_block[sl];
        if (old >= 0) { pt[old] = -1; atomicAdd(&s_evict, 1); }
        slot_block[sl] = b;
        stamp[sl] = epoch;
        ref[sl] = 1;
        pt[b] = sl;
    }
    __syncthreads();
    // 4. (ours) the selections remapped to physical rows for the unchanged attention kernels
    for (int r = 0; r < nrows; ++r)
    {
        const int nr = prm[8 * r + 2];
        const int* ids = sel ? sel + (size_t) r * sel_stride : nullptr;
        int* out = sel_out + (size_t) r * sel_stride;
        for (int i = threadIdx.x; i < nr; i += KV_RT)
        {
            const int c = ids ? ids[i] : i;
            const int sl = pt[c / KVP];
            out[i] = (sl >= 0 ? sl : 0) * KVP + c % KVP;   // sl < 0 only on overflow (counted; never with a legal n_slots)
        }
    }
    if (threadIdx.x == 0)
    {
        ctl[0] = epoch;
        ctl[1] = hand;
        ctl[2] = placed;
        ctl[3] += s_over;
        ctl[4] = max(ctl[4], placed);
        unsigned long long* c = reinterpret_cast<unsigned long long*>(ctl + 8);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
        c[3] += (unsigned long long) s_evict;
    }
}

// One block per missed block (grid-stride): its K and V pages from the host copy (device-mapped) into its slot.
// blk = halves of one page (KVP * nkv * hd), a multiple of 8.
extern "C" __global__ void kv_copy(const int* __restrict__ map, int n_blocks, int n_slots, const half* __restrict__ hk,
                                   const half* __restrict__ hv, half* __restrict__ sk, half* __restrict__ sv, int blk)
{
    const int* miss_block = map + KV_CTL + n_blocks + 3 * n_slots;
    const int* miss_slot = miss_block + n_slots;
    const int need = map[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x)
    {
        const size_t b = miss_block[k], sl = miss_slot[k];
        const uint4* ks = reinterpret_cast<const uint4*>(hk + b * blk);
        const uint4* vs = reinterpret_cast<const uint4*>(hv + b * blk);
        uint4* kd = reinterpret_cast<uint4*>(sk + sl * blk);
        uint4* vd = reinterpret_cast<uint4*>(sv + sl * blk);
        for (int i = threadIdx.x; i < blk / 8; i += blockDim.x) { kd[i] = ks[i]; vd[i] = vs[i]; }
    }
}

// kv_copy for q8 host records (WORKPLAN Q.2): each missed block's KVP cells dequantized into its slot (x', the values
// the append stored). grid-stride over missed blocks, 128 threads.
extern "C" __global__ void kv_copy_q8(const int* __restrict__ map, int n_blocks, int n_slots, const unsigned char* __restrict__ hk,
                                      const unsigned char* __restrict__ hv, half* __restrict__ sk, half* __restrict__ sv, int nkv, int hd)
{
    const int* miss_block = map + KV_CTL + n_blocks + 3 * n_slots;
    const int* miss_slot = miss_block + n_slots;
    const int need = map[2];
    const size_t rec = kvq_rec(nkv, hd), kvp = (size_t) nkv * hd;
    if (g_kvv8)
    {
        // SD4: the records as they are, 16 B per thread (Strata's kv_stream copy_kernel)
        const size_t n16 = KVP * rec / 16;
        for (int k = blockIdx.x; k < need; k += gridDim.x)
        {
            const size_t b = miss_block[k], sl = miss_slot[k];
            const uint4* ks = reinterpret_cast<const uint4*>(hk + b * KVP * rec);
            const uint4* vs = reinterpret_cast<const uint4*>(hv + b * KVP * rec);
            uint4* kd = reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(sk) + sl * KVP * rec);
            uint4* vd = reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(sv) + sl * KVP * rec);
            for (size_t i = threadIdx.x; i < n16; i += blockDim.x) { kd[i] = ks[i]; vd[i] = vs[i]; }
        }
        return;
    }
    for (int k = blockIdx.x; k < need; k += gridDim.x)
    {
        const size_t b = miss_block[k], sl = miss_slot[k];
        for (size_t i = threadIdx.x; i < KVP * kvp; i += blockDim.x)
        {
            const size_t c = i / kvp, j = i % kvp;
            const unsigned char* rk = hk + (b * KVP + c) * rec;
            const unsigned char* rv = hv + (b * KVP + c) * rec;
            const size_t so = kvp + (j / KVQ_G) * 2;
            sk[(sl * KVP + c) * kvp + j] = kvq_deq((signed char) rk[j], *reinterpret_cast<const unsigned short*>(rk + so));
            sv[(sl * KVP + c) * kvp + j] = kvq_deq((signed char) rv[j], *reinterpret_cast<const unsigned short*>(rv + so));
        }
    }
}

// Cells [c0, c1) of q8 records (rec arrays: cell c at c * rec) dequantized into fp16 rows (cell c at c * nkv * hd):
// the prefill staging copy's prefix after its records arrive (WORKPLAN Q.2). grid-stride, any launch shape.
extern "C" __global__ void kv_deq_rows(const unsigned char* __restrict__ rk_, const unsigned char* __restrict__ rv_, half* __restrict__ k,
                                       half* __restrict__ v, long long c0, long long c1, int nkv, int hd)
{
    const size_t rec = kvq_rec(nkv, hd), kvp = (size_t) nkv * hd;
    const size_t n = (size_t) (c1 - c0) * kvp;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
    {
        const size_t c = (size_t) c0 + i / kvp, j = i % kvp;
        const unsigned char* rk = rk_ + c * rec;
        const unsigned char* rv = rv_ + c * rec;
        const size_t so = kvp + (j / KVQ_G) * 2;
        k[c * kvp + j] = kvq_deq((signed char) rk[j], *reinterpret_cast<const unsigned short*>(rk + so));
        v[c * kvp + j] = kvq_deq((signed char) rv[j], *reinterpret_cast<const unsigned short*>(rv + so));
    }
}

// Nothing resident, counters zero (a new sequence). The host copy is not cleared: nothing reads a cell before this
// sequence has written it (Strata layer.cpp, the same reasoning).
extern "C" __global__ void kv_reset(int* __restrict__ map, int n_blocks, int n_slots)
{
    int* pt = map + KV_CTL;
    int* slot_block = pt + n_blocks;
    int* stamp = slot_block + n_slots;
    int* ref = stamp + n_slots;
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < n_blocks; i += st) pt[i] = -1;
    for (long long i = i0; i < n_slots; i += st) { slot_block[i] = -1; stamp[i] = -1; ref[i] = 0; }
    if (i0 < KV_CTL) map[i0] = 0;
}

// Prefill publish (after a pass wrote its cells into the full-layer identity staging copy): every block of [b0, b1)
// that is resident gets its page from the staging copy (the host copy gets the cells by DMA). grid (b1 - b0), 128 thr.
// SD4: kv_publish for a q8-record pool — every resident block of [b0, b0 + grid) gets its cells' records. grid (b1 - b0),
// 128 threads.
extern "C" __global__ void kv_publish_rec(int* __restrict__ map, int n_blocks, const unsigned char* __restrict__ srk,
                                          const unsigned char* __restrict__ srv, const unsigned char* __restrict__ hk,
                                          const unsigned char* __restrict__ hv, long long f, unsigned char* __restrict__ sk,
                                          unsigned char* __restrict__ sv, int b0, int rec)
{
    // cells >= f from the pass's record buffers (offset base: cell c at c * rec), earlier cells of a partial first block
    // from the host copy (written by earlier passes / decode)
    const int* pt = map + KV_CTL;
    const size_t b = (size_t) b0 + blockIdx.x;
    const int sl = pt[b];
    if (sl < 0) return;
    const int per = rec / 16;
    for (int i = threadIdx.x; i < KVP * per; i += blockDim.x)
    {
        const size_t cell = b * KVP + i / per, o = cell * rec + (size_t) (i % per) * 16;
        const bool pass = (long long) cell >= f;
        const uint4 kx = *reinterpret_cast<const uint4*>((pass ? srk : hk) + o);
        const uint4 vx = *reinterpret_cast<const uint4*>((pass ? srv : hv) + o);
        const size_t d = (size_t) sl * KVP * rec + (size_t) (i / per) * rec + (size_t) (i % per) * 16;
        *reinterpret_cast<uint4*>(sk + d) = kx;
        *reinterpret_cast<uint4*>(sv + d) = vx;
    }
    if (threadIdx.x == 0) atomicAdd(reinterpret_cast<unsigned long long*>(map + 16), 1ull);
}

extern "C" __global__ void kv_publish(int* __restrict__ map, int n_blocks, const half* __restrict__ stk,
                                      const half* __restrict__ stv, half* __restrict__ sk, half* __restrict__ sv, int b0, int blk)
{
    const int* pt = map + KV_CTL;
    const size_t b = (size_t) b0 + blockIdx.x;
    const int sl = pt[b];
    if (sl < 0) return;
    const uint4* ks = reinterpret_cast<const uint4*>(stk + b * blk);
    const uint4* vs = reinterpret_cast<const uint4*>(stv + b * blk);
    uint4* kd = reinterpret_cast<uint4*>(sk + (size_t) sl * blk);
    uint4* vd = reinterpret_cast<uint4*>(sv + (size_t) sl * blk);
    for (int i = threadIdx.x; i < blk / 8; i += blockDim.x) { kd[i] = ks[i]; vd[i] = vs[i]; }
    if (threadIdx.x == 0) atomicAdd(reinterpret_cast<unsigned long long*>(map + 16), 1ull);
}
