// KV planes, one per (slot, K|V): rows of 128 dims per kv head. Formats (specialization constants):
//   KQ / VQ     format of the paged pool (full-attention slots), KVB / VVB format of the batch scratch and the rings.
//   0: bf16      rows of 128 x u16 bf16 (256 B), no scales
//   1: q8_0      128 B int8 + 4 x f16 scales (d = amax / 127, q = round(x / d))
//   2: q6_0      96 B (dword l < 16: low nibbles of dims 8l..8l+7, nibble e at bits 4e; u16 l at offset 64: their
//                high 2 bits at bits 2e; code u = q + 32, q in [-32, 31]) + 4 x f16 (d = signed_max / -32)
//   3: q5_0      64 B low nibbles of u = q + 16 + 16 B high bits (dword b: bits 8s + e of dims 32b + 8s + e) +
//                4 x f16 (d = signed_max / -16, q in [-16, 15])
//   4: q4_0      64 B nibbles of u = q + 8 + 4 x f16 (d = signed_max / -8, q in [-8, 7])
//   5: q4_1      64 B unsigned nibbles u in [0, 15] + 4 x f16 scales d = (max - min) / 15 + 4 x f16 mins m: v = u * d + m
//   6: iq4_nl    64 B nibble indices into IQ4NL + 4 x f16 (d = amax / 127): v = IQ4NL[u] * d
//   7: f16      rows of 128 x u16 IEEE half (256 B), no scales (lossless recent-token tail and in-flight
//              KVarN batch cells: bit-identical to the tile source, so spec=2 verify reads match plain decode)
// 12..18: KVarN 2..8 bit — pool only (a KVarN slot's batch cells are f16, fmt 7: the verify batch's in-flight
//        tokens must match their exact f16 tail-ring cells; ring cells stay at the SWA formats): the pool plane of a 256-token
//        page holds 8 kv heads x 2 tiles of 128 tokens; a tile is `codes` (128 rows of 128 N-bit unsigned codes,
//        N*16 B per row) followed by 1024 B of axes: K[t][c] = Ck[t] * (Ak[c] * q + Bk[c]) from split arrays
//        Ak f32[128] at +0, Bk f16[128] at +512, Ck f16[128] at +768; V[t][c] = Cv[c] * (Av[t] * q + Bv[t]) from
//        Cv f32[128] at +0, Av f16[128] at +512, Bv f16[128] at +768. Sealed by kvarn_seal from the f16 tail ring.
// Scales: one f16 per 32 dims per plane row (8 B, 16 B for q4_1, 0 B for bf16 / f16). Pages hold all 8 full-attention
// slots of the GPU with a per-slot (K, V) format: page = sum of slot pairs at 16 B-aligned `slot_off[s]`
// (cache_loc takes the pushed page_bytes / slot_off); rings hold the 40 sliding-window slots of a sequence (cap
// RING, one shared format); the batch scratch holds the microbatch rows (cap NMAX).
#ifndef KV_GLSL
#define KV_GLSL
#include "common.glsl"
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer U4 { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U2 { uvec2 v[]; };
#define PAGE 256u
#define MAXPAGES 1024u
layout(constant_id = 0) const uint KQ = 1u;   // pool K format
layout(constant_id = 1) const uint VQ = 1u;   // pool V format
layout(constant_id = 2) const uint KVB = 1u;  // batch scratch + ring K format
layout(constant_id = 3) const uint VVB = 1u;  // batch scratch + ring V format
// iq4_nl codebook (ggml's KVALUES_IQ4NL)
const float IQ4NL[16] = float[](-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
bool kvn_fmt(uint f) { return f >= 12u && f <= 18u; }
uint kv_nbits(uint f) { return f - 10u; }   // 12 -> 2 .. 18 -> 8
uint kv_fmt_b(uint kv) { return kv == 0u ? KQ : VQ; }
uint kv_fmt_bb(uint kv) { return kv == 0u ? KVB : VVB; }
// Tile 0 (the first 128 sink tokens) is pinned permanently at the head of the tail; only positions >= 128
// cycle through the ring portion [128, tail_cap). One mapping for every writer / reader / sealer.
uint tail_idx(uint pos, uint tail_cap) {
    if (tail_cap == 0u) return 0u;
    return (pos < 128u || tail_cap <= 128u) ? (pos % tail_cap) : (128u + (pos - 128u) % (tail_cap - 128u));
}
// data bytes / scale bytes / cell bytes of one 128-dim row of a block format (pool cells and batch / ring cells)
uint kv_db(uint f) { return f == 0u || f == 7u ? 256u : f == 1u ? 128u : f == 2u ? 96u : f == 3u ? 80u : 64u; }
uint kv_sb(uint f) { return f == 0u || f == 7u ? 0u : f == 5u ? 16u : 8u; }
uint kv_cell(uint f) { return kv_db(f) + kv_sb(f); }
// a KVarN tile: codes of 128 rows + the 1024 B axis block
uint64_t kv_tile_bytes(uint f) { return uint64_t(2048u * kv_nbits(f)) + 1024ul; }
// batch scratch / ring planes (K plane then V plane), one shared format pair; a plane holds the cells (db data +
// sb padding each) AND, after them, the scale region of cap * 8 * sb bytes
uint64_t bat_plane_bytes(uint cap, uint kv) { uint f = kv_fmt_bb(kv); return uint64_t(cap) * 8u * (kv_cell(f) + kv_sb(f)); }
uint64_t bat_pair_bytes(uint cap) { return bat_plane_bytes(cap, 0u) + bat_plane_bytes(cap, 1u); }
uint64_t batch_plane(uint64_t bkv, uint cap, uint kv) { return bkv + (kv == 0u ? 0ul : bat_plane_bytes(cap, 0u)); }
// cell addressing with the plane's format given explicitly (pool planes may differ from the batch ones)
uint64_t bat_data_f(uint64_t plane, uint cap, uint fmt, uint kvh, uint idx) {
    return plane + (uint64_t(kvh) * cap + idx) * kv_cell(fmt);
}
uint64_t bat_scale_f(uint64_t plane, uint cap, uint fmt, uint kvh, uint idx) {
    return plane + uint64_t(cap) * 8u * kv_cell(fmt) + (uint64_t(kvh) * cap + idx) * kv_sb(fmt);
}
uint64_t bat_data(uint64_t plane, uint cap, uint kv, uint kvh, uint idx) {
    return bat_data_f(plane, cap, kv_fmt_bb(kv), kvh, idx);
}
uint64_t bat_scale(uint64_t plane, uint cap, uint kv, uint kvh, uint idx) {
    return bat_scale_f(plane, cap, kv_fmt_bb(kv), kvh, idx);
}
// pool planes of one slot pair (per-slot format from KQ / VQ); a KVarN plane is 8 kv heads x 2 tiles
uint64_t pool_plane_bytes(uint kv) {
    uint f = kv_fmt_b(kv);
    return kvn_fmt(f) ? 16ul * kv_tile_bytes(f) : uint64_t(PAGE) * 8u * (kv_cell(f) + kv_sb(f));
}
// Cache of a cached position: kind 0 = paged pool (pair at page * page_bytes + slot_off), kind 1 = ring.
struct Cache { uint64_t base, page_bytes, slot_off; uint kind, slot, nsw, ring; };
void cache_loc(Cache c, uint64_t pt, uint ringset, uint kv, uint pos, out uint64_t plane, out uint cap, out uint idx) {
    if (c.kind == 0u) {
        uint page = U32(pt).v[pos >> 8];
        plane = c.base + uint64_t(page) * c.page_bytes + c.slot_off + (kv == 0u ? 0ul : pool_plane_bytes(0u));
        cap = PAGE; idx = pos & (PAGE - 1u);
    } else {
        plane = c.base + (uint64_t(ringset) * c.nsw + c.slot) * bat_pair_bytes(c.ring) + (kv == 0u ? 0ul : bat_plane_bytes(c.ring, 0u));
        cap = c.ring; idx = pos % c.ring;
    }
}
// the KVarN tile of (pos, kvh) in a pool plane pair
uint64_t kvn_tile(Cache c, uint64_t pt, uint kv, uint pos, uint kvh) {
    uint page = U32(pt).v[pos >> 8];
    uint64_t pair = c.base + uint64_t(page) * c.page_bytes + c.slot_off + (kv == 0u ? 0ul : pool_plane_bytes(0u));
    uint64_t ts = kv_tile_bytes(kv_fmt_b(kv));
    return pair + (uint64_t(kvh) * 2ul + uint64_t((pos >> 7) & 1u)) * ts;
}
// bf16 helpers
float bf16_at(uint64_t a) { return uintBitsToFloat(uint(U16(a).v[0]) << 16); }
uint bf16_pack(float x) { uint b = floatBitsToUint(x); return (b + 32767u + ((b >> 16) & 1u)) >> 16; }
uint f16_pack(float x) { return packHalf2x16(vec2(clamp(x, -65504.0, 65504.0), 0.0)) & 0xFFFFu; }
// one uvec4 = 8 f16 values (dims 8l .. 8l + 7), decoded in ascending order
void f16_unpack8(uvec4 w, out float v[8]) {
    vec2 p0 = unpackHalf2x16(w.x), p1 = unpackHalf2x16(w.y);
    vec2 p2 = unpackHalf2x16(w.z), p3 = unpackHalf2x16(w.w);
    v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
}
// 8 dequantized dims (8l .. 8l + 7) of a block-format row; sc = the row's scale area (ignored for bf16)
void bf_unpack8(uvec4 w0, uvec4 w1, out float v[8]) {
    uvec4 w[2] = uvec4[2](w0, w1);
    for (uint i = 0u; i < 4u; ++i) {
        uint b = w[i >> 1u][i & 1u];
        v[2u * i] = uintBitsToFloat(b << 16);
        v[2u * i + 1u] = uintBitsToFloat(b & 0xFFFF0000u);
    }
}
// One 8-dim dequant (dims 8l .. 8l + 7) of a block-format row. All per-32-dim quantities (the f16 scales
// d / mn, the nibble dword, the high-bit word) arrive pre-selected per l, so the identical arithmetic
// serves the per-8-dim loader (kv_row8) and the block-32 hoist (kv_row32):
//   lo4 = the dword of nibbles at data + 4l (formats 2..6: dim 8l + e at bits 4e; unused for bf16 / q8_0)
//   hi  = f == 2: the u16 at data + 64 + 2l (dim 8l + e's high 2 bits at bits 2e);
//         f == 3: the high byte (data + 64 + 4b) >> (8 * (l & 3)) (dim 8l + e's bit at bit e)
void kv_deq8(uint f, uint64_t data, uint l, uint lo4, uint hi, float d, float mn, out float v[8]) {
    if (f == 0u) {
        bf_unpack8(U4(data + l * 16u).v[0], U4(data + l * 16u + 8u).v[0], v);
    } else if (f == 7u) {
        f16_unpack8(U4(data + l * 16u).v[0], v);
    } else if (f == 1u) {
        uvec2 w = U2(data + l * 8u).v[0];   // one 8-B load: the q8_0 codes of dims 8l .. 8l + 7
        for (uint e = 0u; e < 4u; ++e) {
            v[e] = float(bitfieldExtract(int(w.x), int(8u * e), 8)) * d;
            v[4u + e] = float(bitfieldExtract(int(w.y), int(8u * e), 8)) * d;
        }
    } else if (f == 2u) {
        for (uint e = 0u; e < 8u; ++e) v[e] = float(int(((lo4 >> (4u * e)) & 15u) | (((hi >> (2u * e)) & 3u) << 4)) - 32) * d;
    } else if (f == 3u) {
        for (uint e = 0u; e < 8u; ++e) v[e] = float(int(((lo4 >> (4u * e)) & 15u) | ((hi >> e) & 1u) << 4) - 16) * d;
    } else if (f == 4u) {
        for (uint e = 0u; e < 8u; ++e) v[e] = float(int((lo4 >> (4u * e)) & 15u) - 8) * d;
    } else if (f == 5u) {
        for (uint e = 0u; e < 8u; ++e) v[e] = float(int((lo4 >> (4u * e)) & 15u)) * d + mn;
    } else {
        for (uint e = 0u; e < 8u; ++e) v[e] = IQ4NL[int((lo4 >> (4u * e)) & 15u)] * d;
    }
}
// 8 dequantized dims (8l .. 8l + 7) of a block-format row; sc = the row's scale area (ignored for bf16)
void kv_row8(uint f, uint64_t data, uint64_t sc, uint l, out float v[8]) {
    if (f == 0u) {
        bf_unpack8(U4(data + l * 16u).v[0], U4(data + l * 16u + 8u).v[0], v);
        return;
    }
    if (f == 7u) {
        f16_unpack8(U4(data + l * 16u).v[0], v);
        return;
    }
    float d = f16_at(sc + (l >> 2u) * 2u);
    float mn = f == 5u ? f16_at(sc + 8u + (l >> 2u) * 2u) : 0.0;
    uint lo4 = f >= 2u ? U32(data + l * 4u).v[0] : 0u;
    uint hi = f == 2u ? uint(U16(data + 64u + l * 2u).v[0])
            : f == 3u ? U32(data + 64u + (l >> 2u) * 4u).v[0] >> (8u * (l & 3u)) : 0u;
    kv_deq8(f, data, l, lo4, hi, d, mn, v);
}
// 32 dequantized dims (32b .. 32b + 31) of a block-format row (L-020a4): the per-32-dim quantities load
// once - the f16 scales (4 loads per row instead of 16), the q4_1 mins, the 16-B nibble plane (2 U2
// loads instead of 4 U32), the q6_0 high-bit plane (one U2 instead of four U16) and q5_0's high dword.
// Every address stays 8-B aligned, legal for all cell strides (kv_cell is 8-B aligned; batch / ring
// cells are not 16-B). The arithmetic is byte-identical to 16 x kv_row8 (kv_deq8, same per-8 grouping,
// same per-element `* d` order - folding d into the weights would change the FP order).
void kv_row32(uint f, uint64_t data, uint64_t sc, uint b, out float v[32]) {
    if (f == 7u) {
        for (uint j = 0u; j < 4u; ++j) {
            float t[8];
            f16_unpack8(U4(data + (4u * b + j) * 16u).v[0], t);
            for (uint e = 0u; e < 8u; ++e) v[8u * j + e] = t[e];
        }
        return;
    }
    if (f == 0u) {
        for (uint j = 0u; j < 4u; ++j) {
            float t[8];
            bf_unpack8(U4(data + (4u * b + j) * 16u).v[0], U4(data + (4u * b + j) * 16u + 8u).v[0], t);
            for (uint e = 0u; e < 8u; ++e) v[8u * j + e] = t[e];
        }
        return;
    }
    float d = f16_at(sc + 2ul * b);
    float mn = f == 5u ? f16_at(sc + 8ul + 2ul * b) : 0.0;
    uvec4 lo4 = uvec4(0u);
    uvec2 hi2 = uvec2(0u);
    uint hi32 = 0u;
    if (f >= 2u) lo4 = uvec4(U2(data + 16ul * b).v[0], U2(data + 16ul * b + 8ul).v[0]);
    if (f == 2u) hi2 = U2(data + 64ul + 8ul * b).v[0];
    if (f == 3u) hi32 = U32(data + 64ul + 4ul * b).v[0];
    for (uint j = 0u; j < 4u; ++j) {
        float t[8];
        uint hi = f == 2u ? (hi2[j >> 1u] >> (16u * (j & 1u))) & 0xFFFFu : hi32 >> (8u * j);
        kv_deq8(f, data, 4u * b + j, lo4[j], hi, d, mn, t);
        for (uint e = 0u; e < 8u; ++e) v[8u * j + e] = t[e];
    }
}
// K tile axis block (1024 B, L-018): Ak[c] f32 at cb+[0,512), Bk[c] f16 at cb+[512,768), Ck[t] f16 at cb+[768,1024).
// (The old 1280 B split block overflowed the 2048N+1024 tile stride; folding Ck into the per-channel affine
// loses ~2.5 dB at 6 bits because row_s drifts per row - this block is exact and fits.)
// aka/bka = Ak / Bk of dims 8l .. 8l+3; akb/bkb = of dims 8l+4 .. 8l+7.
void kvn_kaxes8(uint f, uint64_t tile, uint l, out vec4 aka, out vec4 bka, out vec4 akb, out vec4 bkb) {
    uint64_t cb = tile + uint64_t(2048u * kv_nbits(f));
    aka = V4(cb + l * 32u).v[0];              // Ak f32 dims 8l .. 8l+3 (bytes [32l, 32l+16) of [0,512))
    akb = V4(cb + l * 32u + 16u).v[0];        // Ak f32 dims 8l+4 .. 8l+7
    uvec4 wA = U4(cb + 512u + 16u * l).v[0];  // Bk f16: 16 B = dims 8l .. 8l+7 exactly
    vec2 q0 = unpackHalf2x16(wA.x), q1 = unpackHalf2x16(wA.y), q2 = unpackHalf2x16(wA.z), q3 = unpackHalf2x16(wA.w);
    bka = vec4(q0.x, q0.y, q1.x, q1.y);       // dims 8l .. 8l+3
    bkb = vec4(q2.x, q2.y, q3.x, q3.y);       // dims 8l+4 .. 8l+7
}
// codes of dims 8l..8l+7 of a row as one uvec4. Fast paths (L-020a): N == 4 is one whole dword at
// row * 64 + l * 4 (8 nibbles, no bit-offset math); N == 8 is one uvec2 at row * 128 + l * 8 (8 bytes, the
// N*16 B rows dword-aligned). L-020a2 split bitplanes for N == 5, 6: the low 4 bits of all 128 codes are a
// nibble plane (bytes [0, 64) of the row, one dword per 8 dims at l * 4, the N==4 layout) and the high
// N-4 bits a second plane (bytes [64, 64 + 16*(N-4)): N==5 one bit per dim, N==6 two bits per dim, both in
// dim order) - w.x = the low dword, w.y = the high bits of the 8 dims (8 bit for N==5, 16 bit for N==6),
// zero cross-dword shifts. Generic windowed path for N = 2, 3, 7: one aligned uvec4 (128 bits >= the 56-bit
// span at N=7, scalar align=4), clamped to the last valid uvec4 of the row (N*4 - 4) so l=15 never
// over-reads past the row end.
uvec4 kvn_codes8(uint f, uint64_t tile, uint row, uint l, out uint xw) {
    uint N = kv_nbits(f);
    if (N == 4u) {
        xw = 0u;
        return uvec4(U32(tile + uint64_t(row) * 64ul + l * 4u).v[0], 0u, 0u, 0u);
    }
    if (N == 8u) {
        xw = 0u;
        uvec2 w2 = U2(tile + uint64_t(row) * 128ul + l * 8u).v[0];
        return uvec4(w2.x, w2.y, 0u, 0u);
    }
    if (N == 5u) {
        xw = 0u;
        uint64_t rb = tile + uint64_t(row) * 80ul;
        uint hi = (U32(rb + 64u + (l >> 2u) * 4u).v[0] >> (8u * (l & 3u))) & 0xFFu;
        return uvec4(U32(rb + l * 4u).v[0], hi, 0u, 0u);
    }
    if (N == 6u) {
        xw = 0u;
        uint64_t rb = tile + uint64_t(row) * 96ul;
        uint hi = (U32(rb + 64u + (l >> 1u) * 4u).v[0] >> (16u * (l & 1u))) & 0xFFFFu;
        return uvec4(U32(rb + l * 4u).v[0], hi, 0u, 0u);
    }
    uint64_t rb = uint64_t(N) * 16u;
    uint d0 = min((N * 8u * l) >> 5, N * 4u - 4u);
    xw = d0 * 32u;
    uint64_t base = tile + uint64_t(row) * rb + uint64_t(d0) * 4ul;
    return uvec4(U32(base).v[0], U32(base + 4ul).v[0], U32(base + 8ul).v[0], U32(base + 12ul).v[0]);
}
// the 8 raw N-bit codes from the window returned by kvn_codes8 (L-020a2: split out of kvn_unpack8 so the
// hoisted attn3 loop can dot the raw codes against the per-tile hoisted axes)
void kvn_codes_q(uint f, uint l, uvec4 w, uint xw, out uint q[8]) {
    uint N = kv_nbits(f);
    if (N == 4u) {
        // fast path (L-020a): w.x = the whole dword of 8 nibbles, dims 8l + j at bits 4j
        for (uint j = 0u; j < 8u; ++j) q[j] = (w.x >> (4u * j)) & 15u;
    } else if (N == 8u) {
        // fast path (L-020a): w.xy = the 8 bytes of the row's dword pair, dim 8l + j at byte j
        for (uint j = 0u; j < 4u; ++j) { q[j] = (w.x >> (8u * j)) & 255u; q[4u + j] = (w.y >> (8u * j)) & 255u; }
    } else if (N == 5u) {
        // fast path (L-020a2): w.x = the 8 low nibbles, w.y = their high bits (bit j of dim 8l + j)
        for (uint j = 0u; j < 8u; ++j) q[j] = ((w.x >> (4u * j)) & 15u) | (((w.y >> j) & 1u) << 4u);
    } else if (N == 6u) {
        // fast path (L-020a2): w.x = the 8 low nibbles, w.y = their 2-bit high pairs at bits 2j
        for (uint j = 0u; j < 8u; ++j) q[j] = ((w.x >> (4u * j)) & 15u) | (((w.y >> (2u * j)) & 3u) << 4u);
    } else {
        uint mask = (1u << N) - 1u;
        uint win = xw;                                            // bit offset of w.x inside the row
        uint wd[4] = uint[4](w.x, w.y, w.z, w.w);
        for (uint j = 0u; j < 8u; ++j) {
            uint rb2 = (l * 8u + j) * N - win;
            uint di = rb2 >> 5, sh = rb2 & 31u;
            q[j] = wd[di] >> sh;
            if (sh + N > 32u) q[j] |= wd[di + 1u] << (32u - sh);
            q[j] &= mask;
        }
    }
}
// dequant of already-decoded codes (L-040: split out of kvn_unpack8 so a gather loop can feed codes
// fetched once per key from kvn_codes_q_row without re-reading them). chan: K tile - aka/akb = Ak,
// bka/bkb = Bk (from kvn_kaxes8 or LDS staging), cs = the row's Ck[t]. Else V tile: aka/akb = Cv[c] of
// the 8 dims (a hoisted register vector, kvn_kaxes8's shape), av / bv = the row's Av[t] / Bv[t].
void kvn_apply8(bool chan, vec4 aka, vec4 bka, vec4 akb, vec4 bkb, float cs, float av, float bv,
                uint q[8], out float v[8]) {
    float a0[8] = float[8](aka.x, aka.y, aka.z, aka.w, akb.x, akb.y, akb.z, akb.w);
    float a1[8] = float[8](bka.x, bka.y, bka.z, bka.w, bkb.x, bkb.y, bkb.z, bkb.w);
    for (uint j = 0u; j < 8u; ++j) {
        if (chan) {
            v[j] = cs * (a0[j] * float(q[j]) + a1[j]);           // a0 = Ak, a1 = Bk
        } else {
            v[j] = a0[j] * (av * float(q[j]) + bv);              // a0 = Cv
        }
    }
}
// dequant of one 8-dim group from a self-contained code window. chan / cs / av / bv as kvn_apply8;
// `xw` carries the starting bit offset `d0 * 32u` from kvn_codes8.
void kvn_unpack8(uint f, uint64_t tile, uint row, uint l, bool chan, uvec4 w, uint xw,
                 vec4 aka, vec4 bka, vec4 akb, vec4 bkb, float cs, float av, float bv, out float v[8]) {
    uint q[8];
    kvn_codes_q(f, l, w, xw, q);
    kvn_apply8(chan, aka, bka, akb, bkb, cs, av, bv, q, v);
}
// Whole-row code image for gather decoders (L-040): a thread that owns ONE key across all 16 dim groups
// used to call kvn_codes8 per group - one 4-B load per (l, plane) - and in a 256-key-per-wave gather
// those addresses sit 16*N B apart, so every load fetched a whole 32-B sector and the sectors were
// re-fetched once the wave's working set (256 x (N*16 code + 768 axis) B, ~220 KB) left L1: the measured
// ~2.7x per-key code read amplification on the --ram-kv host pool. Load the row's N*16 code bytes ONCE
// as N aligned uvec4s (exactly the row, no over-read past it; every row start is 16-B aligned because
// N*16 is), then extract all 16 groups out of registers.
// w[] is select-indexed through kvn_img_word only (constant indices): a dynamically indexed private
// array is spilled to scratch memory on gfx803 / gfx1030 (kernel-kb hardware/gfx803/compiler-scratch.md).
void kvn_codes_row(uint f, uint64_t tile, uint row, out uvec4 w[8]) {
    uint N = kv_nbits(f);
    uint64_t rb = tile + uint64_t(row) * uint64_t(16u * N);
    w[0] = U4(rb).v[0];
    w[1] = uvec4(0u); w[2] = uvec4(0u); w[3] = uvec4(0u);
    w[4] = uvec4(0u); w[5] = uvec4(0u); w[6] = uvec4(0u); w[7] = uvec4(0u);
    if (N > 1u) w[1] = U4(rb + 16ul).v[0];
    if (N > 2u) w[2] = U4(rb + 32ul).v[0];
    if (N > 3u) w[3] = U4(rb + 48ul).v[0];
    if (N > 4u) w[4] = U4(rb + 64ul).v[0];
    if (N > 5u) w[5] = U4(rb + 80ul).v[0];
    if (N > 6u) w[6] = U4(rb + 96ul).v[0];
    if (N > 7u) w[7] = U4(rb + 112ul).v[0];
}
// word i of a row image; past the row's N words it is the zero padding kvn_codes_row wrote
uvec4 kvn_img_word(uvec4 w[8], uint i) {
    return i == 0u ? w[0] : i == 1u ? w[1] : i == 2u ? w[2] : i == 3u ? w[3]
         : i == 4u ? w[4] : i == 5u ? w[5] : i == 6u ? w[6] : i == 7u ? w[7] : uvec4(0u);
}
uint kvn_img_comp(uvec4 v, uint i) { return i == 0u ? v.x : i == 1u ? v.y : i == 2u ? v.z : v.w; }
// the dword at byte offset `o` (a multiple of 4) of the row image
uint kvn_img_dw(uvec4 w[8], uint o) { return kvn_img_comp(kvn_img_word(w, o >> 4u), (o >> 2u) & 3u); }
// bits [bit, bit + n) of the row's flat code stream (the N = 2, 3, 7 layouts kvn_codes8 windows over)
uint kvn_img_bits(uvec4 w[8], uint bit, uint n) {
    uint di = bit >> 5u, s = bit & 31u;
    uint x = kvn_img_dw(w, 4u * di) >> s;
    if (s + n > 32u) x |= kvn_img_dw(w, 4u * (di + 1u)) << (32u - s);
    return x & ((1u << n) - 1u);
}
// the 8 raw codes of dims 8l..8l+7 out of the row image; per-format layouts exactly as kvn_codes8 (same
// nibble / high-bit planes for N = 4, 5, 6, 8, same flat bit window for N = 2, 3, 7), so q[] is identical.
void kvn_codes_q_row(uint f, uint l, uvec4 w[8], out uint q[8]) {
    uint N = kv_nbits(f);
    if (N == 4u) {
        uint lo = kvn_img_dw(w, 4u * l);
        for (uint j = 0u; j < 8u; ++j) q[j] = (lo >> (4u * j)) & 15u;
    } else if (N == 8u) {
        uint lo = kvn_img_dw(w, 8u * l), hi = kvn_img_dw(w, 8u * l + 4u);
        for (uint j = 0u; j < 4u; ++j) { q[j] = (lo >> (8u * j)) & 255u; q[4u + j] = (hi >> (8u * j)) & 255u; }
    } else if (N == 5u) {
        uint lo = kvn_img_dw(w, 4u * l);
        uint hb = (kvn_img_dw(w, 64u + 4u * (l >> 2u)) >> (8u * (l & 3u))) & 0xFFu;
        for (uint j = 0u; j < 8u; ++j) q[j] = ((lo >> (4u * j)) & 15u) | (((hb >> j) & 1u) << 4u);
    } else if (N == 6u) {
        uint lo = kvn_img_dw(w, 4u * l);
        uint hi = (kvn_img_dw(w, 64u + 4u * (l >> 1u)) >> (16u * (l & 1u))) & 0xFFFFu;
        for (uint j = 0u; j < 8u; ++j) q[j] = ((lo >> (4u * j)) & 15u) | (((hi >> (2u * j)) & 3u) << 4u);
    } else {
        for (uint j = 0u; j < 8u; ++j) q[j] = kvn_img_bits(w, (l * 8u + j) * N, N);
    }
}
// KVarN row of 8 dims, self-contained (axes fetched inside): the portable loader for the prefill / attn2 /
// audit paths. Hot decode loops hoist kvn_kaxes8 + the V axes across their key loop instead (L-018).
void kvn_row8(uint f, uint64_t tile, uint row, uint l, bool chan, out float v[8]) {
    uint N = kv_nbits(f);
    uint64_t cb = tile + uint64_t(2048u * N);
    vec4 aka = vec4(0.0), bka = vec4(0.0), akb = vec4(0.0), bkb = vec4(0.0);
    float av = 0.0, bv = 0.0, cs = 1.0;
    if (chan) {
        kvn_kaxes8(f, tile, l, aka, bka, akb, bkb);
        cs = f16_at(cb + 768u + row * 2u);                     // Ck[t]: the row's gauge
    } else {
        aka = V4(cb + l * 32u).v[0];                           // Cv f32 dims 8l .. 8l+3
        akb = V4(cb + l * 32u + 16u).v[0];                     // dims 8l+4 .. 8l+7
        av = f16_at(cb + 512u + row * 2u);
        bv = f16_at(cb + 768u + row * 2u);
    }
    // one aligned uvec4 per 8 dims, all N in 2..6 (kvn_codes8 clamps the window to the row end)
    uint xw;
    uvec4 w = kvn_codes8(f, tile, row, l, xw);
    kvn_unpack8(f, tile, row, l, chan, w, xw, aka, bka, akb, bkb, cs, av, bv, v);
}
// 8 f16 dims of a tail row (the lossless recent-token ring / pinned sink tile)
void tail_row8(uint64_t row, uint l, out float v[8]) {
    f16_unpack8(U4(row + l * 16u).v[0], v);
}
#endif
