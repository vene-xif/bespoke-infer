// Shared declarations for the engine shaders: buffer-device-address types and the EXL3 descriptor.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_clustered : require

// Two builds of every shader (build.rs): default (RDNA2: wave32, f16 arithmetic) and GCN (wave64, no f16
// arithmetic: f16 is storage only and the math runs in f32). Code is written for 32-lane clusters: LANE / VW (virtual
// warp) / NVW, add32 / max32 / shfl32 reduce or shuffle within a cluster, so it runs on both subgroup sizes.
#ifdef GCN
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : disable
#define HV2 vec2
#else
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define HV2 f16vec2
#endif
#define LANE (gl_LocalInvocationID.x & 31u)
#define VW (gl_LocalInvocationID.x >> 5)
#define NVW (gl_WorkGroupSize.x >> 5)
#define add32(x) subgroupClusteredAdd(x, 32)
#define max32(x) subgroupClusteredMax(x, 32)
#define shfl32(x, i) subgroupShuffle(x, (gl_SubgroupInvocationID & ~31u) | (uint(i) & 31u))

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };

// q8 KV (stage S4): int8 values packed 4 per uint, one f32 scale per 32 dims. Byte i of a uint is dim 4*u + i.
float q8f(uint u, int i) {
    uint b = (u >> (uint(i) * 8u)) & 255u;
    return float(int(b) - (b >= 128u ? 256 : 0));
}

// One EXL3 linear in a batch: W = diag(suh) H W^ H diag(svh); reads x[xrow], writes y[yrow]. 64 bytes.
struct Desc {
    uint64_t trellis;  // u16 [k/16, n/16, words]
    uint64_t suh;      // f16 [k]
    uint64_t svh;      // f16 [n]
    int k, n, words, ka, half_k, cb, xrow, yrow;
    int pad0, pad1;
};
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Descs { Desc d[]; };

float silu_(float x) { return x / (1.0 + exp(-x)); }
float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }
float softplus_(float x) { return x > 20.0 ? x : log(1.0 + exp(x)); }

int end_bit(int p, int ka, int half_k) {
    if (half_k == 0) return (p + 1) * ka;
    int bits2 = 2 * ka + 1;
    return (p & 1) != 0 ? ((p + 1) >> 1) * bits2 : (p >> 1) * bits2 + ka;
}

// 128-point Walsh-Hadamard (unnormalized) held by one subgroup of 32: element i = e * 32 + lane in v[e].
// Stages h = 1 .. 64 in order (same rounding as the LDS version): 1..16 across lanes, 32 / 64 within a lane.
vec4 had_step(vec4 v, uint h) {
    vec4 b = subgroupShuffleXor(v, h);
    return (gl_SubgroupInvocationID & h) != 0 ? (b - v) : (v + b);
}
vec4 had128(vec4 v) {
    v = had_step(v, 1u);
    v = had_step(v, 2u);
    v = had_step(v, 4u);
    v = had_step(v, 8u);
    v = had_step(v, 16u);
    v = vec4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    return vec4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
}
