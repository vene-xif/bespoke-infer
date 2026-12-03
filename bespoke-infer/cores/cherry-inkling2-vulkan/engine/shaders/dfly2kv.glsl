// Shared declarations for the DFly2-KV draft shaders (spec §5). All per-tick values come
// from ctl / tick / sel_ctl BAR words; push constants hold only boot-stable device addresses
// and shape constants, so a recorded CB can be replayed verbatim for every tick.
// Weight decoders live in the matvec kernels (mmv); this header carries only the shared shape /
// rotation helpers and the Q4_K embedding decoder.
#ifndef DFLY2KV_GLSL
#define DFLY2KV_GLSL
#include "kv.glsl"

const uint DF_D = 2304u;
const uint DF_FF = 8192u;
const uint DF_QH = 24u;
const uint DF_KVH = 8u;
const uint DF_DH = 128u;
const uint DF_DR = 16u;
const uint DF_RE = 1024u;
const uint DF_WIN = 1024u;
const uint DF_BS = 8u;
const uint DF_NMAX = 2048u;
const float DF_EPS = 1.0e-6;
const float DF_QCLIP = 22.627416997969522;
const float DF_RCLIP = 8.0;
const float DF_SCALE = 0.08838834764831845; // 128^-0.5
const float DF_CAP = 30.0;

// SPEC_WORDS (engine.rs): [0] anchor, [1] frow (tap row only), [2] pos0, [3] rewind, [4] keep,
// [5] nch_qsa, [6] nch_swa, [7] res, [8] sel_row, [9] flags (bit 0: dense full-slot read). The
// two chunk counts are the live context-chunk counts of the QSA / SWA attention grids (the intra
// chunk is the shader's c == nch); the host rewrites them every round.
#define DF_CTL_ANCHOR 0u
#define DF_CTL_FROW   1u   // tap row only (dfly2kv_mtp); NOT the sel row
#define DF_CTL_POS0   2u
#define DF_CTL_NCH_QSA 5u
#define DF_CTL_NCH_SWA 6u
#define DF_CTL_RES    7u
// B1: the sel[] row of the last committed target row, or 0xFFFFFFFF when that pass did not run
// the QSA score/select chain (prefill / short-dense / disarmed). Never derived from FROW.
#define DF_CTL_SELROW 8u
// B3: bit 0 = this round reads the full slot densely ([0, p0) instead of sel[] + window).
#define DF_CTL_FLAGS  9u
#define DF_FLAG_DENSE 1u
const uint DF_QSA_ROWS = 32u; // == engine/src/qsa.rs QSA_ROWS (sel[] row capacity; keep in sync)
// dtick words: [0]=8 rows, [2]=8 output rows, [8..10]=full chunk counts,
// [12..14]=SWA chunk counts.
#define DF_DT_NROWS   0u
#define DF_DT_NOUT    2u
#define DF_DT_FULL    8u
#define DF_DT_SWA    12u
// SEL_WORDS: temperature bits, greedy, 7 draws, anchor, adaptive threshold.
#define DF_SEL_TEMP   0u
#define DF_SEL_GREEDY 1u
#define DF_SEL_DRAWS  2u
#define DF_SEL_ANCHOR 9u

// reference_kernels._compute_log_scaling_tau: (pos+1)/n_floor, not pos/n_floor.
float df_tau(uint64_t ctl, uint s) {
    uint pos = GU32(ctl).v[DF_CTL_POS0] + s;
    float ratio = max((float(pos) + 1.0) / 8192.0, 1.0);
    precise float tv = 1.0 + 0.1 * log(ratio);
    return tv;
}

// Exact Q4_K element of the target token_embd table (same as dspark_handoff H0).
uint df_q4k_u8(uint64_t a) { return uint(U8(a).v[0]); }
void df_q4k_sm(uint64_t blk, uint j, out uint s, out uint m) {
    if (j < 4u) {
        s = df_q4k_u8(blk + 4ul + j) & 63u;
        m = df_q4k_u8(blk + 8ul + j) & 63u;
    } else {
        uint hi = df_q4k_u8(blk + 8ul + j);
        s = (hi & 15u) | ((df_q4k_u8(blk + j) >> 6u) << 4u);
        m = (hi >> 4u) | ((df_q4k_u8(blk + 4ul + j) >> 6u) << 4u);
    }
}
float df_q4k(uint64_t blk, uint i) {
    uint n = i >> 6u, l = i & 63u;
    uint s1, m1, s2, m2;
    df_q4k_sm(blk, n << 1u, s1, m1);
    df_q4k_sm(blk, (n << 1u) + 1u, s2, m2);
    float d = f16_at(blk), dmin = f16_at(blk + 2ul);
    precise float d1 = d * float(s1), mn1 = dmin * float(m1);
    precise float d2 = d * float(s2), mn2 = dmin * float(m2);
    uint qq = df_q4k_u8(blk + 16ul + 32ul * n + (l & 31u));
    precise float sc = l < 32u ? d1 : d2;
    precise float mn = l < 32u ? mn1 : mn2;
    precise float qv = l < 32u ? float(qq & 15u) : float(qq >> 4u);
    precise float prod = sc * qv;
    return prod - mn;
}

#endif
