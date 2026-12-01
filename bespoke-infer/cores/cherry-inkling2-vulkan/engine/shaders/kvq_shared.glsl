// Shared 32-value block quantizer: one 32-dim sub-block of a 128-dim k/v row into one cache cell.
// The arithmetic is the body kvq.comp shipped with, byte for byte (amax / signed max walk, f32 d,
// packHalf2x16 scale store - RADV truncates toward zero), so kvq.comp and kv_commit.comp's SRC32
// arm write identical cells for identical f32 input.
//   fmt   destination cell format (kv.glsl's 0..7 codebook)
//   src   the 32 f32 values (a row's sub-block; kvq passes row base + blk * 32)
//   blk   sub-block index inside the 128-dim row (0..3)
//   data  the cell's data base (bat_data / bat_data_f)
//   sc    the cell's scale base (bat_scale / bat_scale_f)
#ifndef KVQ_SHARED_GLSL
#define KVQ_SHARED_GLSL
#include "kv.glsl"
void kv_quant32(uint fmt, F32 src, uint blk, uint64_t data, uint64_t sc) {
    if (fmt == 0u || fmt == 7u) {
        // bf16 / f16: pack the 32 dims as 16 half pairs, no scales. fmt 7 must be bit-identical to the
        // f16 tail cell for the same row (spec=2 verify vs plain decode, 0.00e0 drift).
        // L-035: four uvec4 stores instead of 16 u32 stores (114 -> 517 GB/s, -13.72 ms @ 4k, 0 bit-diffs);
        // legal because fmt 0/7 cells are 256 B (kv_cell) and the plane stride a multiple of 2048 B, so
        // every blk's 64-B window starts 16-B aligned.
        U4 dst = U4(data + blk * 64u);
        for (uint g = 0u; g < 4u; ++g) {
            uvec4 q;
            for (uint j = 0u; j < 4u; ++j) {
                uint wd = 4u * g + j;
                uint lo, hi;
                if (fmt == 0u) {
                    lo = bf16_pack(src.v[wd * 2u]); hi = bf16_pack(src.v[wd * 2u + 1u]);
                } else {
                    lo = f16_pack(src.v[wd * 2u]); hi = f16_pack(src.v[wd * 2u + 1u]);
                }
                uint w = lo | (hi << 16);
                if (j == 0u) q.x = w; else if (j == 1u) q.y = w; else if (j == 2u) q.z = w; else q.w = w;
            }
            dst.v[g] = q;
        }
        return;
    }
    float amax = 0.0, amin = 0.0, maxv = 0.0;
    if (fmt == 5u) {
        amax = src.v[0]; amin = src.v[0];
        for (uint i = 1u; i < 32u; ++i) { amax = max(amax, src.v[i]); amin = min(amin, src.v[i]); }
    } else {
        for (uint i = 0u; i < 32u; ++i) {
            float a = abs(src.v[i]);
            if (a > amax) { amax = a; maxv = src.v[i]; }   // signed element of largest magnitude (llama.cpp)
        }
    }
    // quantize with the f32 d, store and dequantize with its f16 value; the signed max uses the full codebook
    float d = fmt == 5u ? (amax - amin) / 15.0
            : fmt == 2u ? maxv / -32.0
            : fmt == 3u ? maxv / -16.0
            : fmt == 4u ? maxv / -8.0
            : amax / 127.0;                                  // q8_0 (1), iq4_nl (6)
    float id = d != 0.0 ? 1.0 / d : 0.0;
    if (fmt == 1u) {
        U32 dst = U32(data + blk * 32u);
        for (uint wd = 0u; wd < 8u; ++wd) {
            uint packed = 0u;
            for (uint b = 0u; b < 4u; ++b) {
                float x = src.v[wd * 4u + b] * id;
                int q = int(sign(x) * floor(abs(x) + 0.5));
                packed |= (uint(q) & 255u) << (8u * b);
            }
            dst.v[wd] = packed;
        }
    } else {
        uint hiw = 0u;
        for (uint g = 0u; g < 4u; ++g) {
            uint lo = 0u;
            uint h16 = 0u, h8 = 0u;
            for (uint e = 0u; e < 8u; ++e) {
                float x = src.v[g * 8u + e];
                uint u;
                if (fmt == 2u) {
                    int q = clamp(int(sign(x * id) * floor(abs(x * id) + 0.5)), -32, 31);
                    u = uint(q + 32);
                    h16 |= (u >> 4) << (2u * e);
                } else if (fmt == 3u) {
                    int q = clamp(int(sign(x * id) * floor(abs(x * id) + 0.5)), -16, 15);
                    u = uint(q + 16);
                    h8 |= (u >> 4) << e;
                } else if (fmt == 4u) {
                    int q = clamp(int(sign(x * id) * floor(abs(x * id) + 0.5)), -8, 7);
                    u = uint(q + 8);
                } else if (fmt == 5u) {
                    int q = clamp(int(sign((x - amin) * id) * floor(abs((x - amin) * id) + 0.5)), 0, 15);
                    u = uint(q);
                } else {
                    float y = x * id;
                    // nearest of the 16 sorted IQ4NL entries: count the midpoints at or below y (ties round up)
                    uint idx = 0u;
                    for (uint j = 1u; j < 16u; ++j) {
                        float mid = 0.5 * (IQ4NL[int(j)] + IQ4NL[int(j) - 1]);
                        idx += y >= mid ? 1u : 0u;
                    }
                    u = idx;
                }
                lo |= (u & 15u) << (4u * e);
            }
            uint l = blk * 4u + g;
            U32(data + l * 4u).v[0] = lo;
            if (fmt == 2u) {
                U16(data + 64u + l * 2u).v[0] = uint16_t(h16);
            } else if (fmt == 3u) {
                hiw |= h8 << (8u * g);
            }
        }
        if (fmt == 3u) {
            U32(data + 64u + blk * 4u).v[0] = hiw;
        }
    }
    // scales: one f16 per 32 dims (q4_1: the mins follow at offset 8 B)
    U16(sc + blk * 2u).v[0] = uint16_t(packHalf2x16(vec2(d, 0.0)) & 0xFFFFu);
    if (fmt == 5u) {
        U16(sc + 8u + blk * 2u).v[0] = uint16_t(packHalf2x16(vec2(amin, 0.0)) & 0xFFFFu);
    }
}
#endif
