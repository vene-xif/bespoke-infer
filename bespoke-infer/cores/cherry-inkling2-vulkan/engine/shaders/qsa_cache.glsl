// L-041: the GPU-resident QSA block VRAM cache (bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-block-cache-spec.md
// Rev 2). Shared device-side pieces of qsa_cache_enq / qsa_cache_fill / attn_qsa / attn_qsa_u.
//
// One 8-way set-associative pool of UNPACKED f16 K+V block cells is shared by every full-attention
// slot of every resident stream: line key (slot_id = res * 8 + layer, block_id), set =
// qc_hash(slot_id, b) % sets, way payload 16 KiB laid out exactly like the f16 tail cell
// [plane(2)][kvh(8)][tok(4)][256 B] (the kernels read it through their existing fmt-7 tail_row8 /
// mode-1 branch), way meta {tag_hi = epoch, tag_lo = (slot_id << 21) | (b + 1), stamp, aux}.
// tag 0 is invalid: the epoch counts from 1 and never stores 0 or 0xFFFFFFFF (Engine::qsa_cache_bump).
//
// The epoch lives in RowDesc word 8 - DECLARED UNUSED in common.glsl and host-written by
// Engine::write_tick before every submit ("every per-tick value comes from the tick block"): the
// recorded command buffers freeze their push constants, so no per-visit value may ride a push
// constant (spec 1.2; Rev 1's pushed cache_stamp was the red-team finding this design removes).
// L-041b: the per-visit ctl block is ONE scratch slice per engine (never per res / recorded Rec).
// ctl[0] = wcnt (relaxed enq slot counter, rest 0), ctl[16..28] = vkDispatchIndirect args
// {dirty_sets, 1, 1} (rest 0), ctl[32..] = worklist[set ids]. enq links only cache misses: for the
// first miss of a set it reserves one dense worklist slot and atomicMax(args.x, slot+1); fill is
// launched with that indirect grid, maps WG g -> worklist[g], and WG 0 restores wcnt / args.x to
// the rest state for the next visit. Warm (all tag hits) launches ZERO fill workgroups. No push
// constant carries a per-visit value: only addresses are frozen into recorded CBs.

#ifndef QSA_CACHE_GLSL
#define QSA_CACHE_GLSL
#include "common.glsl"

#define QC_WAYS 8u                 // ways per set (spec 1.6)
#define QC_WAY_BYTES 16384ul       // payload bytes per way: 4 tok x 2 planes x 8 kvh x 256 B
#define QC_PLANE_BYTES 8192ul      // the V plane's offset inside a way (the tail-cell stride)

// RowDesc word 8: the per-resident QSA cache epoch (host writer: Engine::write_tick).
uint row_epoch(uint64_t tick, uint r) { return U32(tick).v[TICK_ROWS + r * ROWD + 8]; }

// ctl layout constants (engine/src/qsa.rs mirrors these offsets; selftest uses them too)
#define QC_WCNT   0u          // ctl word 0: enq slot counter, rest value 0
#define QC_ARGS   4u          // ctl word 4: vkDispatchIndirect args start (byte offset 16)
#define QC_WL     8u          // ctl word 8: worklist start (byte offset 32)

// RowDesc word 9: the per-submit visit clock (host writer: Engine::write_tick). Deterministic
// across rows of one submit, monotone across submits, never 0 or 0xFFFFFFFF. Unlike the old
// device-local clock it is a plain tick-block value, so an enq-side hit bump can write it without
// any cross-workgroup coordination (I5: all rows of the visit store the same stamp).
uint row_clock(uint64_t tick, uint r) { return U32(tick).v[TICK_ROWS + r * ROWD + 9]; }

// 32-bit avalanche for the set index (the CPU mirror in qsa.rs must keep this arithmetic exactly).
uint qc_hash(uint slot_id, uint b) {
    uint a = b * 0x9E3779B1u ^ slot_id * 0x85EBCA6Bu;
    a ^= a >> 15u;
    a *= 0x27d4eb2du;
    a ^= a >> 15u;
    return a;
}

// lo half of a line tag: b + 1 fits in 21 bits (kblk <= 2048 selected ids, nblk <= 65536 by
// QSA_MAX_CTX), slot_id in 11 bits (res < 256, asserted at boot) - the +1 keeps every tag non-zero.
uint qc_tag_lo(uint slot_id, uint b) { return (slot_id << 21) | (b + 1u); }

// Lookup of (slot_id, b) in the pre-hashed set with the row's epoch: the way index 0..7, or -1.
// GU32: the coherent-load discipline of common.glsl (cross-dispatch GPU writes).
int qc_lookup(uint64_t meta, uint set, uint epoch, uint lo) {
    for (uint w = 0u; w < QC_WAYS; ++w) {
        const uint mw = (set * QC_WAYS + w) * 4u;
        if (GU32(meta).v[mw] == epoch && GU32(meta).v[mw + 1u] == lo) return int(w);
    }
    return -1;
}

// qc_stats counter pair w (u64 as two u32, best-effort carry - the counters are probe-only, spec 5.6/8).
void qc_stat(uint64_t stats, uint w, uint inc) {
    const uint old = atomicAdd(GU32(stats).v[2u * w], inc);
    if (old + inc < old) atomicAdd(GU32(stats).v[2u * w + 1u], 1u);
}

#endif
