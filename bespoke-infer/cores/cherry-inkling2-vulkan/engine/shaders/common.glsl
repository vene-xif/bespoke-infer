// Shared declarations: buffer references (all buffers are passed as 64-bit device addresses in push constants),
// the per-microbatch tick block, and small helpers. GCN target: wave64, fp32 math.
#ifndef COMMON_GLSL
#define COMMON_GLSL

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer V4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32 { uint v[]; };
// 16-B-aligned uvec4 view (xq2_transpose writes one 4-token Q8_1 quad per 16-B store).
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
// 64-bit SoA plane fetches (mmv6 / mmv6_moe_dedup): one Aligned-8 OpLoad -> global_load_dwordx2
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64v { uvec2 v[]; };
// Data written by an earlier dispatch of the same submission and read with a workgroup-uniform index (routing ids,
// weights, work items): coherent, so ACO emits vector glc loads instead of scalar loads, which can hit stale
// scalar-cache lines across dispatches (pipelined decode read old routing: wrong logits, intermittently).
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer GU32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer GI32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer GF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8 { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer I8 { int8_t v[]; };

// Tick block (one per microbatch slot, host-written before each submission):
//   [0] n rows, [1] n sequences, [2] n output rows, [3] reserved, then
//   rows[NROW_MAX] of RowDesc (12 u32 each) at word 16,
//   outs[NROW_MAX] u32 (row index of each output row) after the rows.
// RowDesc: seq (resident index), pos, base (first batch position of the row's sequence), r0 (first batch row of
// its sequence), nseq (rows of its sequence in this batch), page-table address lo/hi, ring set. Words 8..11
// unused (the KVarN cache boundary lives in the card's sealed block, [res][8 full slots], pushed separately).
#define TICK_ROWS 16u
#define ROWD 12u

uint tick_n(uint64_t tick) { return U32(tick).v[0]; }
uint tick_nout(uint64_t tick) { return U32(tick).v[2]; }
uint row_seq(uint64_t tick, uint r) { return U32(tick).v[TICK_ROWS + r * ROWD + 0]; }
uint row_pos(uint64_t tick, uint r) { return U32(tick).v[TICK_ROWS + r * ROWD + 1]; }
uint row_base(uint64_t tick, uint r) { return U32(tick).v[TICK_ROWS + r * ROWD + 2]; }
uint row_r0(uint64_t tick, uint r) { return U32(tick).v[TICK_ROWS + r * ROWD + 3]; }
uint row_nseq(uint64_t tick, uint r) { return U32(tick).v[TICK_ROWS + r * ROWD + 4]; }
uint64_t row_pt(uint64_t tick, uint r) {
    return uint64_t(U32(tick).v[TICK_ROWS + r * ROWD + 5]) | (uint64_t(U32(tick).v[TICK_ROWS + r * ROWD + 6]) << 32);
}
uint row_ring(uint64_t tick, uint r) { return U32(tick).v[TICK_ROWS + r * ROWD + 7]; }

float ldf(uint64_t base, uint64_t i) { return F32(base + i * 4ul).v[0]; }
void stf(uint64_t base, uint64_t i, float v) { F32(base + i * 4ul).v[0] = v; }
float f16_at(uint64_t a) { return unpackHalf2x16(uint(U16(a).v[0])).x; }

// Workgroup-wide reductions that work for any subgroup size (wave64 on GCN: one subgroup per 64 threads; llvmpipe
// for CPU-side correctness runs has 8). Must be called in uniform control flow.
// WG_RED_SPEC (attn_merge): the C1 single-chunk pipeline never calls these, so its scratch is one element.
#ifdef WG_RED_SPEC
shared float wg_red[C1 == 0u ? 128u : 1u];
#else
shared float wg_red[128];
#endif
float wg_sum(float x) {
    float s = subgroupAdd(x);
    if (gl_NumSubgroups == 1u) return s;
    barrier();
    if (subgroupElect()) wg_red[gl_SubgroupID] = s;
    barrier();
    float t = 0.0;
    for (uint i = 0u; i < gl_NumSubgroups; ++i) t += wg_red[i];
    return t;
}
float wg_max(float x) {
    float s = subgroupMax(x);
    if (gl_NumSubgroups == 1u) return s;
    barrier();
    if (subgroupElect()) wg_red[gl_SubgroupID] = s;
    barrier();
    float t = -3.0e38;
    for (uint i = 0u; i < gl_NumSubgroups; ++i) t = max(t, wg_red[i]);
    return t;
}

float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }

// tanh that stays finite for large |x| (GLSL tanh may return NaN on overflow on some drivers).
float tanh_s(float x) {
    float e = exp(-2.0 * abs(x));
    float t = (1.0 - e) / (1.0 + e);
    return x < 0.0 ? -t : t;
}

#endif
