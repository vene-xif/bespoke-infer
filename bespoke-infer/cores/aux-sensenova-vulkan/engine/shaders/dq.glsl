// Dequantization of GGUF blocks, 8 consecutive values at a time, in place (no repacking). Semantics and float
// operation order follow ggml's dequantize_row_* (sdk/weights/gguf_dequant.rs is the CPU twin).
// `row` is the byte address of a weight row, `u` the unit index: values [8u, 8u + 8) of the row.
#ifndef DQ_GLSL
#define DQ_GLSL
#include "common.glsl"

#define FMT_F32 0u
#define FMT_BF16 1u
#define FMT_Q8_0 2u
#define FMT_Q4_K 3u
#define FMT_Q5_K 4u
#define FMT_Q6_K 5u
#define FMT_IQ2_XXS 6u
#define FMT_IQ2_XS 7u
#define FMT_IQ2_S 8u
#define FMT_IQ3_XXS 9u
#define FMT_IQ4_NL 10u
#define FMT_NVFP4 11u
#define FMT_F16 12u
#define FMT_IQ4_XS 13u

// Codebooks live in a device buffer (u32 words; a dynamically indexed const array would be copied to per-thread
// scratch by the compiler): iq2xxs grid (u64 as 2 words) at 0, iq2xs at 512, iq2s at 1536, iq3xxs at 3584,
// ksigns at 3840, iq4nl values (f32 bits) at 3968, fp4 values (f32 bits) at 3984.
#define T_IQ2XXS 0u
#define T_IQ2XS 512u
#define T_IQ2S 1536u
#define T_IQ3XXS 3584u
#define T_KSIGNS 3840u
#define T_IQ4NL 3968u
#define T_FP4 3984u
uint tw(uint64_t tabs, uint i) { return U32(tabs).v[i]; }
// Overridable codebook read for the IQ4 value tables (a shader can stage the 16 words in LDS, per mmv6).
#ifndef DQ_IQ4_VALUE
#define DQ_IQ4_VALUE(tabs, i) tf(tabs, i)
#endif
float tf(uint64_t tabs, uint i) { return uintBitsToFloat(U32(tabs).v[i]); }

uint b8(uint64_t a) { return uint(U8(a).v[0]); }
uint b16(uint64_t a) { return uint(U16(a).v[0]); }
// u32 at a 2-byte aligned address
uint b32h(uint64_t a) { return uint(U16(a).v[0]) | (uint(U16(a + 2).v[0]) << 16); }

float ue4m3(uint x) {
    if (x == 0u || x == 0x7Fu) return 0.0;
    int e = int((x >> 3) & 15u);
    float m = float(x & 7u);
    float raw = e == 0 ? m * exp2(-9.0) : (1.0 + m / 8.0) * exp2(float(e - 7));
    return raw * 0.5;
}

// K-quant 6-bit scale / min for sub-block j (0..7) of a Q4_K / Q5_K block (scales at `s`).
void scale_min_k4(uint j, uint64_t s, out float sc, out float mn) {
    if (j < 4u) {
        sc = float(b8(s + j) & 63u);
        mn = float(b8(s + j + 4u) & 63u);
    } else {
        sc = float((b8(s + j + 4u) & 15u) | ((b8(s + j - 4u) >> 6) << 4));
        mn = float((b8(s + j + 4u) >> 4) | ((b8(s + j) >> 6) << 4));
    }
}

void grid_signed(uint lo, uint hi, uint signs, float db, out float w[8]) {
    for (uint j = 0u; j < 8u; ++j) {
        uint g = j < 4u ? (lo >> (8u * j)) & 255u : (hi >> (8u * (j - 4u))) & 255u;
        w[j] = db * float(g) * (((signs >> j) & 1u) != 0u ? -1.0 : 1.0);
    }
}

void dq8(const uint fmt, uint64_t tabs, uint64_t row, uint u, out float w[8]) {
    if (fmt == FMT_F32) {
        V4 p = V4(row + uint64_t(u) * 32u);
        vec4 a = p.v[0], b = p.v[1];
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    } else if (fmt == FMT_BF16) {
        uint64_t a = row + uint64_t(u) * 16u;
        for (uint j = 0u; j < 8u; ++j) w[j] = uintBitsToFloat(b16(a + 2u * j) << 16);
    } else if (fmt == FMT_F16) {
        uint64_t a = row + uint64_t(u) * 16u;
        for (uint j = 0u; j < 8u; ++j) w[j] = unpackHalf2x16(b16(a + 2u * j)).x;
    } else if (fmt == FMT_Q8_0) {
        uint64_t blk = row + uint64_t(u >> 2) * 34u;
        float d = f16_at(blk);
        uint64_t q = blk + 2u + (u & 3u) * 8u;
        for (uint j = 0u; j < 8u; ++j) w[j] = d * float(I8(q).v[j]);
    } else if (fmt == FMT_IQ4_NL) {
        uint64_t blk = row + uint64_t(u >> 2) * 18u;
        float d = f16_at(blk);
        uint part = u & 3u;
        uint64_t q = blk + 2u + (part & 1u) * 8u;
        uint sh = part >= 2u ? 4u : 0u;
        for (uint j = 0u; j < 8u; ++j) w[j] = d * tf(tabs, T_IQ4NL + ((b8(q + j) >> sh) & 15u));
    } else if (fmt == FMT_IQ4_XS) {
        uint64_t blk = row + uint64_t(u >> 5) * 136u;
        uint sub = (u >> 2) & 7u;
        uint part = u & 3u;
        uint ls = ((b8(blk + 4u + (sub >> 1u)) >> (4u * (sub & 1u))) & 15u) | (((b16(blk + 2u) >> (2u * sub)) & 3u) << 4);
        float dl = f16_at(blk) * float(int(ls) - 32);
        uint64_t q = blk + 8u + 16u * sub + 8u * (part & 1u);
        uint sh = (part >> 1u) * 4u;
        for (uint j = 0u; j < 8u; ++j) w[j] = dl * DQ_IQ4_VALUE(tabs, T_IQ4NL + ((b8(q + j) >> sh) & 15u));
    } else if (fmt == FMT_NVFP4) {
        uint64_t blk = row + uint64_t(u >> 3) * 36u;
        uint s = (u & 7u) >> 1;
        float d = ue4m3(b8(blk + s));
        uint sh = (u & 1u) * 4u;
        uint64_t q = blk + 4u + s * 8u;
        for (uint j = 0u; j < 8u; ++j) w[j] = tf(tabs, T_FP4 + ((b8(q + j) >> sh) & 15u)) * d;
    } else if (fmt == FMT_Q4_K) {
        uint64_t blk = row + uint64_t(u >> 5) * 144u;
        uint v0 = (u & 31u) * 8u;
        uint g = v0 >> 6, hi = (v0 >> 5) & 1u, l0 = v0 & 31u;
        float d = f16_at(blk), dmin = f16_at(blk + 2u);
        float sc, mn;
        scale_min_k4(2u * g + hi, blk + 4u, sc, mn);
        float d1 = d * sc, m1 = dmin * mn;
        uint64_t q = blk + 16u + 32u * g + l0;
        for (uint j = 0u; j < 8u; ++j) w[j] = d1 * float((b8(q + j) >> (4u * hi)) & 15u) - m1;
    } else if (fmt == FMT_Q5_K) {
        uint64_t blk = row + uint64_t(u >> 5) * 176u;
        uint v0 = (u & 31u) * 8u;
        uint g = v0 >> 6, hi = (v0 >> 5) & 1u, l0 = v0 & 31u;
        float d = f16_at(blk), dmin = f16_at(blk + 2u);
        float sc, mn;
        scale_min_k4(2u * g + hi, blk + 4u, sc, mn);
        float d1 = d * sc, m1 = dmin * mn;
        uint mask = (1u << (2u * g)) << hi;
        uint64_t qh = blk + 16u + l0;
        uint64_t ql = blk + 48u + 32u * g + l0;
        for (uint j = 0u; j < 8u; ++j) {
            uint v = ((b8(ql + j) >> (4u * hi)) & 15u) + ((b8(qh + j) & mask) != 0u ? 16u : 0u);
            w[j] = d1 * float(v) - m1;
        }
    } else if (fmt == FMT_Q6_K) {
        uint64_t blk = row + uint64_t(u >> 5) * 210u;
        uint v0 = (u & 31u) * 8u;
        uint n = v0 >> 7, r = v0 & 127u, quarter = r >> 5, l0 = r & 31u;
        float d = f16_at(blk + 208u);
        uint is = l0 >> 4;
        float sc = float(I8(blk + 192u + 8u * n + is + 2u * quarter).v[0]);
        uint64_t ql = blk + 64u * n + l0 + ((quarter & 1u) != 0u ? 32u : 0u);
        uint64_t qh = blk + 128u + 32u * n + l0;
        uint shl = quarter >= 2u ? 4u : 0u;
        for (uint j = 0u; j < 8u; ++j) {
            int q = int(((b8(ql + j) >> shl) & 15u) | (((b8(qh + j) >> (2u * quarter)) & 3u) << 4)) - 32;
            w[j] = d * sc * float(q);
        }
    } else if (fmt == FMT_IQ2_XXS) {
        uint64_t blk = row + uint64_t(u >> 5) * 66u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        float d = f16_at(blk);
        uint64_t a = blk + 2u + 8u * ib32;
        uint aux1 = b32h(a + 4u);
        float db = d * (0.5 + float(aux1 >> 28)) * 0.25;
        uint gi = b8(a + l);
        uint signs = tw(tabs, T_KSIGNS + ((aux1 >> (7u * l)) & 127u));
        grid_signed(tw(tabs, T_IQ2XXS + 2u * gi), tw(tabs, T_IQ2XXS + 2u * gi + 1u), signs, db, w);
    } else if (fmt == FMT_IQ2_XS) {
        uint64_t blk = row + uint64_t(u >> 5) * 74u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        float d = f16_at(blk);
        uint sc = b8(blk + 66u + ib32);
        float db = d * (0.5 + float((sc >> (4u * (l >> 1))) & 15u)) * 0.25;
        uint q = b16(blk + 2u + 2u * (4u * ib32 + l));
        uint gi = q & 511u;
        grid_signed(tw(tabs, T_IQ2XS + 2u * gi), tw(tabs, T_IQ2XS + 2u * gi + 1u), tw(tabs, T_KSIGNS + (q >> 9)), db, w);
    } else if (fmt == FMT_IQ2_S) {
        uint64_t blk = row + uint64_t(u >> 5) * 82u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        float d = f16_at(blk);
        uint sc = b8(blk + 74u + ib32);
        float db = d * (0.5 + float((sc >> (4u * (l >> 1))) & 15u)) * 0.25;
        uint gi = b8(blk + 2u + 4u * ib32 + l) | ((b8(blk + 66u + ib32) << (8u - 2u * l)) & 0x300u);
        uint signs = b8(blk + 34u + 4u * ib32 + l);
        grid_signed(tw(tabs, T_IQ2S + 2u * gi), tw(tabs, T_IQ2S + 2u * gi + 1u), signs, db, w);
    } else if (fmt == FMT_IQ3_XXS) {
        uint64_t blk = row + uint64_t(u >> 5) * 98u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        float d = f16_at(blk);
        uint aux = b32h(blk + 66u + 4u * ib32);
        float db = d * (0.5 + float(aux >> 28)) * 0.5;
        uint signs = tw(tabs, T_KSIGNS + ((aux >> (7u * l)) & 127u));
        uint g1 = tw(tabs, T_IQ3XXS + b8(blk + 2u + 8u * ib32 + 2u * l));
        uint g2 = tw(tabs, T_IQ3XXS + b8(blk + 2u + 8u * ib32 + 2u * l + 1u));
        grid_signed(g1, g2, signs, db, w);
    }
}


// Same decoders reading a weight tile staged in shared memory (`WS`, u32 words, byte offsets).
#ifdef DQ_SHARED
uint s8(uint o) { return (WS[o >> 2] >> (8u * (o & 3u))) & 255u; }
uint s16(uint o) { return (WS[o >> 2] >> (8u * (o & 3u))) & 0xFFFFu; }
uint s32h(uint o) { return s16(o) | (s16(o + 2u) << 16); }
float sf16(uint o) { return unpackHalf2x16(s16(o)).x; }
int si8(uint o) { return int(s8(o) << 24) >> 24; }
// 8 consecutive bytes at byte offset o (any alignment) as two words, from 3 word reads
uvec2 s8x8(uint o) {
    uint wi = o >> 2, sh = 8u * (o & 3u);
    uint w0 = WS[wi], w1 = WS[wi + 1u];
    if (sh == 0u) return uvec2(w0, w1);
    uint w2 = WS[wi + 2u];
    return uvec2((w0 >> sh) | (w1 << (32u - sh)), (w1 >> sh) | (w2 << (32u - sh)));
}
uint byt(uvec2 v, uint j) { return ((j < 4u ? v.x : v.y) >> (8u * (j & 3u))) & 255u; }

void scale_min_k4s(uint j, uint s, out float sc, out float mn) {
    if (j < 4u) {
        sc = float(s8(s + j) & 63u);
        mn = float(s8(s + j + 4u) & 63u);
    } else {
        sc = float((s8(s + j + 4u) & 15u) | ((s8(s + j - 4u) >> 6) << 4));
        mn = float((s8(s + j + 4u) >> 4) | ((s8(s + j) >> 6) << 4));
    }
}

void dq8s(const uint fmt, uint64_t tabs, uint row, uint u, out float w[8]) {
    if (fmt == FMT_F32) {
        uint o = (row + u * 32u) >> 2;
        for (uint j = 0u; j < 8u; ++j) w[j] = uintBitsToFloat(WS[o + j]);
    } else if (fmt == FMT_BF16) {
        uint a = row + u * 16u;
        for (uint j = 0u; j < 8u; ++j) w[j] = uintBitsToFloat(s16(a + 2u * j) << 16);
    } else if (fmt == FMT_F16) {
        uint a = row + u * 16u;
        for (uint j = 0u; j < 8u; ++j) w[j] = unpackHalf2x16(s16(a + 2u * j)).x;
    } else if (fmt == FMT_Q8_0) {
        uint blk = row + (u >> 2) * 34u;
        float d = sf16(blk);
        uvec2 qb = s8x8(blk + 2u + (u & 3u) * 8u);
        for (uint j = 0u; j < 8u; ++j) w[j] = d * float(int(byt(qb, j) << 24) >> 24);
    } else if (fmt == FMT_IQ4_NL) {
        uint blk = row + (u >> 2) * 18u;
        float d = sf16(blk);
        uint part = u & 3u;
        uvec2 qb = s8x8(blk + 2u + (part & 1u) * 8u);
        uint sh = part >= 2u ? 4u : 0u;
        for (uint j = 0u; j < 8u; ++j) w[j] = d * uintBitsToFloat(tbl((byt(qb, j) >> sh) & 15u));
    } else if (fmt == FMT_NVFP4) {
        uint blk = row + (u >> 3) * 36u;
        uint s = (u & 7u) >> 1;
        float d = ue4m3(s8(blk + s));
        uint sh = (u & 1u) * 4u;
        uvec2 qb = s8x8(blk + 4u + s * 8u);
        for (uint j = 0u; j < 8u; ++j) w[j] = uintBitsToFloat(tbl(16u + ((byt(qb, j) >> sh) & 15u))) * d;
    } else if (fmt == FMT_Q4_K) {
        uint blk = row + (u >> 5) * 144u;
        uint v0 = (u & 31u) * 8u;
        uint g = v0 >> 6, hi = (v0 >> 5) & 1u, l0 = v0 & 31u;
        float d = sf16(blk), dmin = sf16(blk + 2u);
        float sc, mn;
        scale_min_k4s(2u * g + hi, blk + 4u, sc, mn);
        float d1 = d * sc, m1 = dmin * mn;
        uvec2 qb = s8x8(blk + 16u + 32u * g + l0);
        for (uint j = 0u; j < 8u; ++j) w[j] = d1 * float((byt(qb, j) >> (4u * hi)) & 15u) - m1;
    } else if (fmt == FMT_Q5_K) {
        uint blk = row + (u >> 5) * 176u;
        uint v0 = (u & 31u) * 8u;
        uint g = v0 >> 6, hi = (v0 >> 5) & 1u, l0 = v0 & 31u;
        float d = sf16(blk), dmin = sf16(blk + 2u);
        float sc, mn;
        scale_min_k4s(2u * g + hi, blk + 4u, sc, mn);
        float d1 = d * sc, m1 = dmin * mn;
        uint mask = (1u << (2u * g)) << hi;
        uvec2 qh = s8x8(blk + 16u + l0);
        uvec2 ql = s8x8(blk + 48u + 32u * g + l0);
        for (uint j = 0u; j < 8u; ++j) {
            uint v = ((byt(ql, j) >> (4u * hi)) & 15u) + ((byt(qh, j) & mask) != 0u ? 16u : 0u);
            w[j] = d1 * float(v) - m1;
        }
    } else if (fmt == FMT_Q6_K) {
        uint blk = row + (u >> 5) * 210u;
        uint v0 = (u & 31u) * 8u;
        uint n = v0 >> 7, r = v0 & 127u, quarter = r >> 5, l0 = r & 31u;
        float d = sf16(blk + 208u);
        uint is = l0 >> 4;
        float sc = float(si8(blk + 192u + 8u * n + is + 2u * quarter + 0));
        uvec2 ql = s8x8(blk + 64u * n + l0 + ((quarter & 1u) != 0u ? 32u : 0u));
        uvec2 qh = s8x8(blk + 128u + 32u * n + l0);
        uint shl = quarter >= 2u ? 4u : 0u;
        for (uint j = 0u; j < 8u; ++j) {
            int q = int(((byt(ql, j) >> shl) & 15u) | (((byt(qh, j) >> (2u * quarter)) & 3u) << 4)) - 32;
            w[j] = d * sc * float(q);
        }
    } else if (fmt == FMT_IQ2_XXS) {
        uint blk = row + (u >> 5) * 66u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        float d = sf16(blk);
        uint a = blk + 2u + 8u * ib32;
        uint aux1 = s32h(a + 4u);
        float db = d * (0.5 + float(aux1 >> 28)) * 0.25;
        uint gi = s8(a + l);
        uint signs = tbl(KS_OFF + ((aux1 >> (7u * l)) & 127u));
        grid_signed(tbl(2u * gi), tbl(2u * gi + 1u), signs, db, w);
    } else if (fmt == FMT_IQ2_XS) {
        uint blk = row + (u >> 5) * 74u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        float d = sf16(blk);
        uint sc = s8(blk + 66u + ib32);
        float db = d * (0.5 + float((sc >> (4u * (l >> 1))) & 15u)) * 0.25;
        uint q = s16(blk + 2u + 2u * (4u * ib32 + l));
        uint gi = q & 511u;
        grid_signed(tbl(2u * gi), tbl(2u * gi + 1u), tbl(KS_OFF + (q >> 9)), db, w);
    } else if (fmt == FMT_IQ2_S) {
        uint blk = row + (u >> 5) * 82u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        float d = sf16(blk);
        uint sc = s8(blk + 74u + ib32);
        float db = d * (0.5 + float((sc >> (4u * (l >> 1))) & 15u)) * 0.25;
        uint gi = s8(blk + 2u + 4u * ib32 + l) | ((s8(blk + 66u + ib32) << (8u - 2u * l)) & 0x300u);
        uint signs = s8(blk + 34u + 4u * ib32 + l);
        grid_signed(tbl(2u * gi), tbl(2u * gi + 1u), signs, db, w);
    } else if (fmt == FMT_IQ3_XXS) {
        uint blk = row + (u >> 5) * 98u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        float d = sf16(blk);
        uint aux = s32h(blk + 66u + 4u * ib32);
        float db = d * (0.5 + float(aux >> 28)) * 0.5;
        uint signs = tbl(KS_OFF + ((aux >> (7u * l)) & 127u));
        uint g1 = tbl(s8(blk + 2u + 8u * ib32 + 2u * l));
        uint g2 = tbl(s8(blk + 2u + 8u * ib32 + 2u * l + 1u));
        grid_signed(g1, g2, signs, db, w);
    }
}


// Fused decode + dot of unit u with x[0..8) (batch-1 path): block scales factored out of the inner sum, grid bytes
// converted with single byte->float conversions, signs applied by flipping the sign bit of x.
float xsg(float x, uint signs, uint j) { return uintBitsToFloat(floatBitsToUint(x) ^ ((signs << (31u - j)) & 0x80000000u)); }
float gdot(uint lo, uint hi, uint signs, vec4 a, vec4 b) {
    return float(lo & 255u) * xsg(a.x, signs, 0u) + float((lo >> 8) & 255u) * xsg(a.y, signs, 1u)
         + float((lo >> 16) & 255u) * xsg(a.z, signs, 2u) + float(lo >> 24) * xsg(a.w, signs, 3u)
         + float(hi & 255u) * xsg(b.x, signs, 4u) + float((hi >> 8) & 255u) * xsg(b.y, signs, 5u)
         + float((hi >> 16) & 255u) * xsg(b.z, signs, 6u) + float(hi >> 24) * xsg(b.w, signs, 7u);
}
float bdot(uvec2 q, uint sh, vec4 a, vec4 b) {
    return float((q.x >> sh) & 15u) * a.x + float((q.x >> (8u + sh)) & 15u) * a.y + float((q.x >> (16u + sh)) & 15u) * a.z + float((q.x >> (24u + sh)) & 15u) * a.w
         + float((q.y >> sh) & 15u) * b.x + float((q.y >> (8u + sh)) & 15u) * b.y + float((q.y >> (16u + sh)) & 15u) * b.z + float((q.y >> (24u + sh)) & 15u) * b.w;
}
float hsum(vec4 a, vec4 b) { return (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w); }

float dotu(const uint fmt, uint row, uint u, vec4 a, vec4 b) {
    if (fmt == FMT_IQ2_S) {
        uint blk = row + (u >> 5) * 82u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        uint sc = s8(blk + 74u + ib32);
        float db = sf16(blk) * (0.5 + float((sc >> (4u * (l >> 1))) & 15u)) * 0.25;
        uint gi = s8(blk + 2u + 4u * ib32 + l) | ((s8(blk + 66u + ib32) << (8u - 2u * l)) & 0x300u);
        return db * gdot(tbl(2u * gi), tbl(2u * gi + 1u), s8(blk + 34u + 4u * ib32 + l), a, b);
    } else if (fmt == FMT_IQ3_XXS) {
        uint blk = row + (u >> 5) * 98u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        uint aux = s32h(blk + 66u + 4u * ib32);
        float db = sf16(blk) * (0.5 + float(aux >> 28)) * 0.5;
        uint gq = s16(blk + 2u + 8u * ib32 + 2u * l);
        return db * gdot(tbl(gq & 255u), tbl(gq >> 8), tbl(KS_OFF + ((aux >> (7u * l)) & 127u)), a, b);
    } else if (fmt == FMT_IQ2_XS) {
        uint blk = row + (u >> 5) * 74u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        uint sc = s8(blk + 66u + ib32);
        float db = sf16(blk) * (0.5 + float((sc >> (4u * (l >> 1))) & 15u)) * 0.25;
        uint q = s16(blk + 2u + 2u * (4u * ib32 + l));
        uint gi = q & 511u;
        return db * gdot(tbl(2u * gi), tbl(2u * gi + 1u), tbl(KS_OFF + (q >> 9)), a, b);
    } else if (fmt == FMT_IQ2_XXS) {
        uint blk = row + (u >> 5) * 66u;
        uint ib32 = (u & 31u) >> 2, l = u & 3u;
        uint o = blk + 2u + 8u * ib32;
        uint aux1 = s32h(o + 4u);
        float db = sf16(blk) * (0.5 + float(aux1 >> 28)) * 0.25;
        uint gi = s8(o + l);
        return db * gdot(tbl(2u * gi), tbl(2u * gi + 1u), tbl(KS_OFF + ((aux1 >> (7u * l)) & 127u)), a, b);
    } else if (fmt == FMT_NVFP4) {
        uint blk = row + (u >> 3) * 36u;
        uint s = (u & 7u) >> 1;
        float d = ue4m3(s8(blk + s));
        uint sh = (u & 1u) * 4u;
        uvec2 q = s8x8(blk + 4u + s * 8u);
        float r = uintBitsToFloat(tbl(16u + ((q.x >> sh) & 15u))) * a.x + uintBitsToFloat(tbl(16u + ((q.x >> (8u + sh)) & 15u))) * a.y
                + uintBitsToFloat(tbl(16u + ((q.x >> (16u + sh)) & 15u))) * a.z + uintBitsToFloat(tbl(16u + ((q.x >> (24u + sh)) & 15u))) * a.w
                + uintBitsToFloat(tbl(16u + ((q.y >> sh) & 15u))) * b.x + uintBitsToFloat(tbl(16u + ((q.y >> (8u + sh)) & 15u))) * b.y
                + uintBitsToFloat(tbl(16u + ((q.y >> (16u + sh)) & 15u))) * b.z + uintBitsToFloat(tbl(16u + ((q.y >> (24u + sh)) & 15u))) * b.w;
        return d * r;
    } else if (fmt == FMT_IQ4_NL) {
        uint blk = row + (u >> 2) * 18u;
        uint part = u & 3u;
        uvec2 q = s8x8(blk + 2u + (part & 1u) * 8u);
        uint sh = part >= 2u ? 4u : 0u;
        float r = uintBitsToFloat(tbl((q.x >> sh) & 15u)) * a.x + uintBitsToFloat(tbl((q.x >> (8u + sh)) & 15u)) * a.y
                + uintBitsToFloat(tbl((q.x >> (16u + sh)) & 15u)) * a.z + uintBitsToFloat(tbl((q.x >> (24u + sh)) & 15u)) * a.w
                + uintBitsToFloat(tbl((q.y >> sh) & 15u)) * b.x + uintBitsToFloat(tbl((q.y >> (8u + sh)) & 15u)) * b.y
                + uintBitsToFloat(tbl((q.y >> (16u + sh)) & 15u)) * b.z + uintBitsToFloat(tbl((q.y >> (24u + sh)) & 15u)) * b.w;
        return sf16(blk) * r;
    } else if (fmt == FMT_Q4_K || fmt == FMT_Q5_K) {
        uint bs = fmt == FMT_Q4_K ? 144u : 176u;
        uint blk = row + (u >> 5) * bs;
        uint v0 = (u & 31u) * 8u;
        uint g = v0 >> 6, hi = (v0 >> 5) & 1u, l0 = v0 & 31u;
        float sc, mn;
        scale_min_k4s(2u * g + hi, blk + 4u, sc, mn);
        uvec2 q = s8x8(blk + (fmt == FMT_Q4_K ? 16u : 48u) + 32u * g + l0);
        float qd = bdot(q, 4u * hi, a, b);
        if (fmt == FMT_Q5_K) {
            uvec2 qh = s8x8(blk + 16u + l0);
            uint bit = 2u * g + hi;
            qd += 16.0 * (float((qh.x >> bit) & 1u) * a.x + float((qh.x >> (8u + bit)) & 1u) * a.y + float((qh.x >> (16u + bit)) & 1u) * a.z + float((qh.x >> (24u + bit)) & 1u) * a.w
                        + float((qh.y >> bit) & 1u) * b.x + float((qh.y >> (8u + bit)) & 1u) * b.y + float((qh.y >> (16u + bit)) & 1u) * b.z + float((qh.y >> (24u + bit)) & 1u) * b.w);
        }
        return sf16(blk) * sc * qd - sf16(blk + 2u) * mn * hsum(a, b);
    } else if (fmt == FMT_Q8_0) {
        uint blk = row + (u >> 2) * 34u;
        uvec2 q = s8x8(blk + 2u + (u & 3u) * 8u);
        float r = float(bitfieldExtract(int(q.x), 0, 8)) * a.x + float(bitfieldExtract(int(q.x), 8, 8)) * a.y
                + float(bitfieldExtract(int(q.x), 16, 8)) * a.z + float(bitfieldExtract(int(q.x), 24, 8)) * a.w
                + float(bitfieldExtract(int(q.y), 0, 8)) * b.x + float(bitfieldExtract(int(q.y), 8, 8)) * b.y
                + float(bitfieldExtract(int(q.y), 16, 8)) * b.z + float(bitfieldExtract(int(q.y), 24, 8)) * b.w;
        return sf16(blk) * r;
    } else {
        float w[8];
        dq8s(fmt, 0ul, row, u, w);
        return w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w;
    }
}
#endif
#endif
