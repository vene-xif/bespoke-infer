// Training-free sparse attention at depth (engine LOG L-009, plan L-009).
//
// Layouts shared by attn_meta / attn_score / attn_topk / attn_bg and the sparse read path of attn3.
// Selection granularity: 8-key sub-blocks (mask bit per sub-block). Metadata is stored per 32-key
// block; Method B scores 8-key centroids (four per 32-key record).
//
// All statistics live in the STORED basis (the KV cache's rotation, if any): the Hadamard
// transform is orthonormal, so <q_rot, mu_rot> = <q, mu> and the Gaussian estimate is exact in
// either basis; the diagonal-variance and min/max bounding-box terms are basis-dependent and are
// evaluated with the query in the same basis as the statistics (qkvr rotates Q whenever the slot
// format pair rotates K).
//
// Buffers, indexed by (slot s in 0..8, kv head g in 0..8), block b = key >> 5 (32 keys):
//   M1 meta   : record 768 B = f16[128] mu_K | f16[128] var_K | f16[128] mu_V   (mean/var over the 32 keys)
//   M2 cent   : record 1024 B = f16[128] mu_K x 4                               (per 8-key centroid, Method B)
//   M3 minmax : record 512 B = f16[128] K_min | f16[128] K_max                  (Method C bounding box)
//   mask      : bit per 8-key sub-block, word (key >> 8), bit (key >> 3) & 31; 1 = read exactly.
//               Written by attn_topk (production) or by the host (oracle probes); the always-exact
//               regions (sink page [0, 256) and the recent tail [pos + 1 - W, pos + 1)) are set by the writer.
//   score     : per (row, slot, g): f32 per 32-key block (Method A/A2/C) or per 8-key block (Method B).
//   mass      : exact per-block log-mass, per (row, slot, g): f32 x 3 heads per 32-key block (probe dumps only).
//
// Constants (fixed, not runtime knobs): SINK = 256 keys (first page read exactly), W = 1024 recent
// keys read exactly (the active learned relative-bias extent, matching the engine window), and the
// 32/8 key metadata/selection granularity.
#ifndef SPARSE_GLSL
#define SPARSE_GLSL

#define SP_SINK 256u
#define SP_WRECENT 1024u
#define SP_B8 8u
#define SP_B32 32u
#define SP_M1_BYTES 768u
#define SP_M2_BYTES 1024u
#define SP_M3_BYTES 512u

// attn3 push bit 0: the sub-page mask is active; bit 1: dump exact per-block log-mass (dense runs).
#define SP_MASK 1u
#define SP_MASS 2u

// methods (attn_score uniform `method`, attn_topk `gran` derives from it)
#define SP_M_A 0u    // Gaussian log-mass: ln(32) + scale q.mu_K + tab_ext + scale^2/2 q^2.var_K, per 32 keys
#define SP_M_A2 1u   // same without the variance term
#define SP_M_B8 2u   // 8-key centroid dot: ln(8) + scale q.mu8 + tab_ext, per 8 keys
#define SP_M_C 3u    // Quest bounding box: scale sum_d max(q_d min_d, q_d max_d) + tab_ext, per 32 keys

#endif
