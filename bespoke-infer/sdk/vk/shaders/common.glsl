// Shared declarations for the SDK baseline shaders: buffer-device-address types and 32-lane cluster helpers.
// Two builds of every shader (build.rs): default (RDNA2, wave32) and GCN (wave64, `-DGCN`). Baseline shaders use f16
// for storage only (all math in f32), so both builds share the code. Reductions are written for 32-lane clusters.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_16bit_storage : require
#ifdef GCN
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : disable
#else
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#endif
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require

#define LANE (gl_LocalInvocationID.x & 31u)
#define VW (gl_LocalInvocationID.x >> 5)
#define NVW (gl_WorkGroupSize.x >> 5)
#define add32(x) subgroupClusteredAdd(x, 32)
#define max32(x) subgroupClusteredMax(x, 32)

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };

float silu_(float x) { return x / (1.0 + exp(-x)); }
float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }
float softplus_(float x) { return x > 20.0 ? x : log(1.0 + exp(x)); }

// Workgroup-wide sum over 256 threads (8 clusters of 32); `red` must hold 8 floats.
#define WG_SUM(val, red, out) { float s_ = add32(val); if (LANE == 0) red[VW] = s_; barrier(); out = 0.0; \
    for (uint i_ = 0; i_ < NVW; ++i_) out += red[i_]; barrier(); }
#define WG_MAX(val, red, out) { float s_ = max32(val); if (LANE == 0) red[VW] = s_; barrier(); out = -1e30; \
    for (uint i_ = 0; i_ < NVW; ++i_) out = max(out, red[i_]); barrier(); }
