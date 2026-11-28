// Dequantize 16 consecutive weights (half h of 32-weight group g) of a row of the expert formats IQ2_XXS / IQ2_XS /
// IQ2_S / IQ3_XXS / IQ4_NL / NVFP4, with the tables in shared memory (see dq16_tables). The includer defines FMT and
// `shared uint WT[DQ16_WT]`. Field layouts follow ggml (as in mmv6.comp); values bit-identical to dq.glsl's dq8.
#ifndef DQ16_GLSL
#define DQ16_GLSL
const uint DQ16_GRID = FMT == 6u ? 512u : FMT == 7u ? 1024u : FMT == 8u ? 2048u : FMT == 9u ? 256u : 288u;
const uint DQ16_KS = DQ16_GRID;              // ksigns (IQ2 / IQ3); IQ4_NL / NVFP4: values at 0 / 16, ue4m3 at 32
const uint DQ16_WT = DQ16_GRID + 128u;
bool dq16_fmt() { return FMT >= 6u && FMT <= 11u; }

layout(buffer_reference, scalar, buffer_reference_align = 2) buffer DqU16 { uint16_t v[]; };
uint dq_u8(uint64_t a) { return uint(U8(a).v[0]); }
uint dq_u16(uint64_t a) { return uint(DqU16(a).v[0]); }
uint dq_u32(uint64_t a) { return dq_u16(a) | (dq_u16(a + 2u) << 16); }
float dq_h16(uint64_t a) { return unpackHalf2x16(dq_u16(a)).x; }

// copy the format's tables into WT (all threads, then a barrier by the caller)
void dq16_tables(uint64_t tabs, uint t, uint nt) {
    if (FMT <= 9u) {
        uint lo = FMT == 6u ? T_IQ2XXS : FMT == 7u ? T_IQ2XS : FMT == 8u ? T_IQ2S : T_IQ3XXS;
        for (uint i = t; i < DQ16_GRID; i += nt) WT[i] = U32(tabs).v[lo + i];
        for (uint i = t; i < 128u; i += nt) WT[DQ16_KS + i] = U32(tabs).v[T_KSIGNS + i];
    } else {
        for (uint i = t; i < 32u; i += nt) WT[i] = U32(tabs).v[T_IQ4NL + i];
        for (uint i = t; i < 256u; i += nt) WT[32u + i] = floatBitsToUint(ue4m3(i));
    }
    // WTf fill above; function continues? no, end here after guard
#ifdef DQ16_WTF
    if (WTF_ON && FMT == 9u) {
        for (uint i = t; i < 512u; i += nt) {
            uint u = U32(tabs).v[T_IQ3XXS + (i >> 1u)];
            uint ph = i & 1u;
            WTf[i] = packHalf2x16(vec2(float((u >> (8u * (2u * ph))) & 255u),
                                       float((u >> (8u * (2u * ph + 1u))) & 255u)));
        }
        if (t < 4u) WSm[t] = t == 0u ? 0u : t == 1u ? 0x00008000u
                            : t == 2u ? 0x80000000u : 0x80008000u;
    }
#endif
}

// 8 grid bytes (lo, hi) with sign byte s, times db
void dq_grid8(uint lo, uint hi, uint s, float db, inout float w[16], uint o) {
    for (uint j = 0u; j < 8u; ++j) {
        uint b = ((j < 4u ? lo : hi) >> (8u * (j & 3u))) & 255u;
        float v = db * float(b);
        w[o + j] = ((s >> j) & 1u) != 0u ? -v : v;
    }
}

void dq16(uint64_t row, uint g, uint h, out float w[16]) {
    uint ib = g & 7u;
    if (FMT == 6u) {          // IQ2_XXS: d; per group 4 grid bytes + u32 (4 x 7-bit sign index | scale << 28)
        uint64_t blk = row + uint64_t(g >> 3) * 66u;
        uint64_t a = blk + 2u + 8u * ib;
        uint gq = dq_u32(a), aux = dq_u32(a + 4u);
        float db = dq_h16(blk) * (0.5 + float(aux >> 28)) * 0.25;
        for (uint l2 = 0u; l2 < 2u; ++l2) {
            uint l = 2u * h + l2;
            uint gi = (gq >> (8u * l)) & 255u;
            dq_grid8(WT[2u * gi], WT[2u * gi + 1u], WT[DQ16_KS + ((aux >> (7u * l)) & 127u)], db, w, 8u * l2);
        }
    } else if (FMT == 7u) {   // IQ2_XS: d; qs[32] u16 (9-bit grid | 7-bit sign index); scales[8] (nibble per 16)
        uint64_t blk = row + uint64_t(g >> 3) * 74u;
        uint sc = dq_u8(blk + 66u + ib);
        float db = dq_h16(blk) * (0.5 + float(h == 0u ? sc & 15u : sc >> 4)) * 0.25;
        for (uint l2 = 0u; l2 < 2u; ++l2) {
            uint q = dq_u16(blk + 2u + 8u * ib + 2u * (2u * h + l2));
            uint gi = q & 511u;
            dq_grid8(WT[2u * gi], WT[2u * gi + 1u], WT[DQ16_KS + (q >> 9)], db, w, 8u * l2);
        }
    } else if (FMT == 8u) {   // IQ2_S: d; qs[32] grid low bytes; signs[32]; qh[8]; scales[8]
        uint64_t blk = row + uint64_t(g >> 3) * 82u;
        uint sc = dq_u8(blk + 74u + ib), qh = dq_u8(blk + 66u + ib);
        float db = dq_h16(blk) * (0.5 + float(h == 0u ? sc & 15u : sc >> 4)) * 0.25;
        for (uint l2 = 0u; l2 < 2u; ++l2) {
            uint l = 2u * h + l2;
            uint gi = dq_u8(blk + 2u + 4u * ib + l) | ((qh << (8u - 2u * l)) & 0x300u);
            dq_grid8(WT[2u * gi], WT[2u * gi + 1u], dq_u8(blk + 34u + 4u * ib + l), db, w, 8u * l2);
        }
    } else if (FMT == 9u) {   // IQ3_XXS: d; qs[64] grid indices (two 4-value entries per 8); u32 per group (signs | scale)
        uint64_t blk = row + uint64_t(g >> 3) * 98u;
        uint aux = dq_u32(blk + 66u + 4u * ib);
        float db = dq_h16(blk) * (0.5 + float(aux >> 28)) * 0.5;
        for (uint l2 = 0u; l2 < 2u; ++l2) {
            uint l = 2u * h + l2;
            uint qq = dq_u16(blk + 2u + 8u * ib + 2u * l);
            dq_grid8(WT[qq & 255u], WT[qq >> 8], WT[DQ16_KS + ((aux >> (7u * l)) & 127u)], db, w, 8u * l2);
        }
    } else if (FMT == 10u) {  // IQ4_NL: d, qs[16]: weight i low nibble of qs[i], 16 + i high nibble
        uint64_t blk = row + uint64_t(g) * 18u;
        float d = dq_h16(blk);
        for (uint i = 0u; i < 4u; ++i) {
            uint q = dq_u32(blk + 2u + 4u * i) >> (4u * h);
            for (uint j = 0u; j < 4u; ++j) w[4u * i + j] = d * uintBitsToFloat(WT[(q >> (8u * j)) & 15u]);
        }
    } else {                  // NVFP4: 64-weight blocks, ue4m3 scale per 16, qs[32]; half h of group g = sub-block s
        uint64_t blk = row + uint64_t(g >> 1) * 36u;
        uint s = 2u * (g & 1u) + h;
        float d = uintBitsToFloat(WT[32u + dq_u8(blk + s)]);
        for (uint i = 0u; i < 2u; ++i) {
            uint q = dq_u32(blk + 4u + 8u * s + 4u * i);
            for (uint j = 0u; j < 4u; ++j) {
                w[4u * i + j] = uintBitsToFloat(WT[16u + ((q >> (8u * j)) & 15u)]) * d;
                w[8u + 4u * i + j] = uintBitsToFloat(WT[16u + ((q >> (8u * j + 4u)) & 15u)]) * d;
            }
        }
    }
}
#endif
