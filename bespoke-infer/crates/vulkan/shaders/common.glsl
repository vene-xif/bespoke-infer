// Shared declarations for the engine shaders: buffer-device-address types and the EXL3 descriptor.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };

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
