// Small elementwise / reduction ops for Flash Next, first (plain) versions. f32 activations.
// Semantics follow bespoke-model::flashnext (CPU reference); each is checked against it.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x * sigmoidf_(x); }

// Block-wide sum of one float per thread (blockDim.x a multiple of 32, <= 1024). Fixed order: deterministic.
__device__ float block_sum(float v)
{
    __shared__ float warp_part[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) warp_part[w] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += warp_part[i];
    return s;
}

// Zero-centred RMSNorm over groups: y = x / rms(x) * (1 + w). One block per (row, group).
// x, y: [rows, groups * group]; w: f16 or bf16 [groups * group] (wtype 0 f16, 1 bf16).
extern "C" __global__ void rmsnorm_1p(const float* __restrict__ x, float* __restrict__ y, const void* __restrict__ w,
                                      int wtype, int group, int groups, float eps)
{
    int row = blockIdx.x / groups, g = blockIdx.x % groups;
    const float* xs = x + (size_t) row * groups * group + (size_t) g * group;
    float* ys = y + (size_t) row * groups * group + (size_t) g * group;
    float ss = 0.f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) ss += xs[i] * xs[i];
    ss = block_sum(ss);
    float r = rsqrtf(ss / group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x)
    {
        int wi = g * group + i;
        float wv = wtype == 0 ? __half2float(((const half*) w)[wi]) : __bfloat162float(((const __nv_bfloat16*) w)[wi]);
        ys[i] = xs[i] * r * (1.f + wv);
    }
}

// Hyper-connection mix: mixed[row, i] = mean_s sigmoid(up[row, s*h + i]) * normed[row, s*h + i].
extern "C" __global__ void hc_mix(const float* __restrict__ normed, const float* __restrict__ up, float* __restrict__ mixed,
                                  int h, int hc, int rows)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * h) return;
    int row = idx / h, i = idx % h;
    float acc = 0.f;
    for (int s = 0; s < hc; ++s)
    {
        size_t o = (size_t) row * hc * h + s * h + i;
        acc += sigmoidf_(up[o]) * normed[o];
    }
    mixed[idx] = acc / hc;
}

// Hyper-connection inject: hs[row, s*h + i] += out[row, i] * 2 * sigmoid(inj_logit[row, s] / hc).
extern "C" __global__ void hc_inject(float* __restrict__ hs, const float* __restrict__ out, const float* __restrict__ inj_logit,
                                     int h, int hc, int rows)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * hc * h) return;
    int row = idx / (hc * h), s = (idx / h) % hc, i = idx % h;
    float w = 2.f * sigmoidf_(inj_logit[row * hc + s] / hc);
    hs[idx] += out[(size_t) row * h + i] * w;
}

// In place: x = silu(x / div).
extern "C" __global__ void silu_div(float* __restrict__ x, int n, float div)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = siluf_(x[i] / div);
}

// SwiGLU: a = silu(gate) * up.
extern "C" __global__ void swiglu(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ a, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = siluf_(gate[i]) * up[i];
}
