// EXL3 kernels, first (plain) versions: correctness reference on the GPU, not tuned.
// Format and codebook arithmetic ported from exllamav3 (MIT, turboderp): codebook.cuh, exl3_dq.cuh, reconstruct.cu.
#include <cuda_fp16.h>
#include <stdint.h>

// Codebook ids as in exllamav3: 0 plain, 1 mcg, 2 mul1.
__device__ __forceinline__ half decode_state(uint32_t x, int cb)
{
    if (cb == 2)
    {
        x *= 0x83DCD12Du;
        uint32_t sum = 0x6400u + (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24);
        __half h = __ushort_as_half((unsigned short) sum);
        return __hfma(h, __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
    }
    if (cb == 1) x *= 0xCBAC1FEDu;
    else { x *= 89226354u; x += 64248484u; }
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    __half lo = __ushort_as_half((unsigned short) (x & 0xffff));
    __half hi = __ushort_as_half((unsigned short) (x >> 16));
    return __hadd(lo, hi);
}

// Exclusive end bit of trellis step p: integer K (ka = K, half_k = 0) or KA + 0.5 (half_k = 1).
__device__ __forceinline__ int end_bit(int p, int ka, int half_k)
{
    if (!half_k) return (p + 1) * ka;
    int bits2 = 2 * ka + 1;
    return (p & 1) ? ((p + 1) >> 1) * bits2 : (p >> 1) * bits2 + ka;
}

// tensor_core_perm: row-major tile cell of trellis step p.
__device__ __forceinline__ int perm_cell(int p)
{
    int t = p >> 3, j = p & 7;
    int r0 = (t & 3) * 2;
    int c = (t >> 2) + ((j & 4) ? 8 : 0);
    int r = r0 + ((j & 1) ? 1 : 0) + ((j & 2) ? 8 : 0);
    return r * 16 + c;
}

// Reconstruct the inner (rotated-basis) weight Ŵ [k, n] f16 from trellis [k/16, n/16, words].
// One block per tile, one thread per trellis step.
extern "C" __global__ void exl3_reconstruct(
    const uint16_t* __restrict__ trellis, half* __restrict__ out,
    int k, int n, int words, int ka, int half_k, int cb)
{
    int tiles_n = n / 16;
    int tile = blockIdx.x;
    int kt = tile / tiles_n, nt = tile % tiles_n;
    const uint16_t* tp = trellis + (size_t) tile * words;
    int p = threadIdx.x;
    int total = words * 16;
    int end = end_bit(p, ka, half_k) % total;
    int start = (end + total - 16) % total;
    int i = start >> 5;
    int nwords = words >> 1;
    uint32_t a = (uint32_t) tp[2 * i] | ((uint32_t) tp[2 * i + 1] << 16);
    int i2 = (i + 1) % nwords;
    uint32_t b = (uint32_t) tp[2 * i2] | ((uint32_t) tp[2 * i2 + 1] << 16);
    uint64_t merged = ((uint64_t) a << 32) | b;
    uint32_t w = (uint32_t) (merged >> (48 - (start & 31))) & 0xffff;
    int cell = perm_cell(p);
    int r = cell >> 4, c = cell & 15;
    out[(size_t) (kt * 16 + r) * n + nt * 16 + c] = decode_state(w, cb);
}

// In-place normalized Hadamard-128 on each 128-element block of `rows` vectors of length `len`, optionally scaled
// elementwise by `pre` before (input side) or `post` after (output side). One block of 128 threads per 128-chunk.
extern "C" __global__ void hadamard128_f32(float* __restrict__ x, int len, const half* __restrict__ pre,
                                          const half* __restrict__ post)
{
    __shared__ float s[128];
    int chunk = blockIdx.x;                 // over rows * (len / 128)
    int row = chunk / (len / 128);
    int off = row * len + (chunk % (len / 128)) * 128;
    int t = threadIdx.x;
    int col = (chunk % (len / 128)) * 128 + t;
    float v = x[off + t];
    if (pre) v *= __half2float(pre[col]);
    s[t] = v;
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1)
    {
        float a = s[t], b = s[t ^ h];
        __syncthreads();
        s[t] = (t & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    v = s[t] * 0.08838834764831845f;  // 1 / sqrt(128)
    if (post) v *= __half2float(post[col]);
    x[off + t] = v;
}

// y[m, n] = x[m, k] · W[k, n] with f16 W, f32 accumulate. One thread per output, plain loop (reference only).
extern "C" __global__ void gemm_f16w_naive(const float* __restrict__ x, const half* __restrict__ w,
                                           float* __restrict__ y, int m, int k, int n)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= n || row >= m) return;
    float acc = 0.f;
    for (int i = 0; i < k; ++i) acc += x[row * k + i] * __half2float(w[(size_t) i * n + col]);
    y[row * n + col] = acc;
}
