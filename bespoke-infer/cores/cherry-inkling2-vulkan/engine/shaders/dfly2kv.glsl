// Shared declarations for the DFly2-KV draft shaders (spec §5). All per-tick values come
// from ctl / tick / sel_ctl BAR words; push constants hold only boot-stable device addresses
// and shape constants, so a recorded CB can be replayed verbatim for every tick.
// Weights use the exact converters' convention (todfly2kv_gguf.py): F32 linears are stored
// [in, out] (fastest-first GGUF dims [out, in]); Q8_0 / IQ4_NL rows are output rows with
// 32-wide contiguous input blocks. df_wget is the one decoder for all three formats.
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

// SPEC_WORDS (engine.rs): anchor, frow, pos0, rewind, keep, nch_qsa, nch_swa, res. The two chunk
// counts are the live context-chunk counts of the QSA / SWA attention grids (the intra chunk is the
// shader's c == nch); the host rewrites them every round.
#define DF_CTL_ANCHOR 0u
#define DF_CTL_FROW   1u
#define DF_CTL_POS0   2u
#define DF_CTL_NCH_QSA 5u
#define DF_CTL_NCH_SWA 6u
#define DF_CTL_RES    7u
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

// One weight element of a converted GGUF linear. fmt is Tensor.fmt (model.rs::fmt_of):
// 0 = F32, 2 = Q8_0, 10 = IQ4_NL. F32 is stored [in, out]; Q8_0 / IQ4_NL rows are output
// rows with 32-wide contiguous input blocks.
float df_wget(uint64_t base, uint fmt, uint o, uint i, uint nout, uint nin) {
    if (fmt == 0u) return F32(base + (uint64_t(i) * nout + o) * 4ul).v[0];
    uint nb = nin >> 5u;
    uint64_t a = base + (uint64_t(o) * nb + (i >> 5u)) * (fmt == 2u ? 34ul : 18ul);
    float d = f16_at(a);
    if (fmt == 2u) return float(I8(a + 2ul + (i & 31u)).v[0]) * d;
    uint j = i & 31u;
    uint q = j < 16u ? (uint(U8(a + 2ul + j).v[0]) & 15u) : (uint(U8(a + 2ul + (j - 16u)).v[0]) >> 4u);
    return IQ4NL[q] * d;
}

// y[o] = sum_i x[i] * W[i][o], ascending i, in f32 (no cross-thread reduction).
float df_dot(uint64_t w, uint fmt, uint64_t x, uint o, uint nin, uint nout) {
    precise float acc = 0.0;
    for (uint i = 0u; i < nin; ++i) acc += ldf(x, i) * df_wget(w, fmt, o, i, nout, nin);
    return acc;
}

// Standard Inkling-2-Mini RMSNorm (no Qwen 1+x), one row per workgroup, 256 threads.
// gain == 0 means unit RMSNorm (no learned weight), matching i2m_rms_norm(..., None).
void df_rms(uint64_t x, uint64_t y, uint64_t gain, uint row, uint n, uint t, float eps) {
    float v[18];
    float s2 = 0.0;
    for (uint j = 0u; j < 18u; ++j) {
        uint i = t + 256u * j;
        v[j] = i < n ? F32(x + (uint64_t(row) * n + i) * 4ul).v[0] : 0.0;
        s2 += v[j] * v[j];
    }
    float tot = wg_sum(s2);
    float sc = 1.0 / sqrt(tot / float(n) + eps);
    for (uint j = 0u; j < 18u; ++j) {
        uint i = t + 256u * j;
        if (i < n) {
            float a = (v[j] * sc);
            F32(y + (uint64_t(row) * n + i) * 4ul).v[0] = gain != 0ul ? a * F32(gain + uint64_t(i) * 4ul).v[0] : a;
        }
    }
}

float df_silu(float x) { return x / (1.0 + exp(-x)); }

// reference_kernels._l2_clip_* : scale first, clip by ||x|| (eps in denominator), tau last.
float df_clip_factor(float nrm, float thresh) { return min(thresh / (nrm + DF_EPS), 1.0); }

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
