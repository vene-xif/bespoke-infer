// KV planes, one per (slot, K|V): rows of 128 dims per kv head. Formats (specialization constants):
//   KQ / VQ     format of the paged pool (full-attention slots), KVB / VVB format of the batch scratch and the rings.
//   0: bf16      rows of 128 x u16 bf16 (256 B), no scales
//   1: q8_0      128 B int8 + 4 x f16 scales (d = amax / 127, q = round(x / d))
//   2: q6_0      96 B (dword l < 16: low nibbles of dims 8l..8l+7, nibble e at bits 4e; u16 l at offset 64: their
//                high 2 bits at bits 2e; code u = q + 32, q in [-31, 31]) + 4 x f16 (d = amax / 31)
//   3: q5_0      64 B low nibbles of u = q + 15 + 16 B high bits (dword b: bits 8s + e of dims 32b + 8s + e) +
//                4 x f16 (d = amax / 15, q in [-15, 15])
//   4: q4_0      64 B nibbles of u = q + 7 + 4 x f16 (d = amax / 7, q in [-7, 7])
//   5: q4_1      64 B unsigned nibbles u in [0, 15] + 4 x f16 scales d = (max - min) / 15 + 4 x f16 mins m: v = u * d + m
//   6: iq4_nl    64 B nibble indices into IQ4NL + 4 x f16 (d = amax / 127): v = IQ4NL[u] * d
//  12..16: KVarN 2..6 bit — pool only (batch / ring cells of a KVarN slot are q8_0): the pool plane of a 256-token
//        page holds 8 kv heads x 2 tiles of 128 tokens; a tile is `codes` (128 rows of 128 N-bit unsigned codes,
//        N*16 B per row) followed by 1024 B of axes: K reconstructs V[t][c]... K[t][c] = Ck[t] * (Ak[c] * q + Bk[c])
//        from Ak f32[128] (offset 0), Bk f16[128] (512), Ck f16[128] (768); V[t][c] = Cv[c] * (Av[t] * q + Bv[t])
//        from Cv f32[128], Av f16[128] (512), Bv f16[128] (768). Sealed by kvarn_seal from the bf16 tail ring.
// Scales: one f16 per 32 dims per plane row (8 B, 16 B for q4_1, 0 B for bf16). Pages hold all 8 full-attention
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
bool kvn_fmt(uint f) { return f >= 12u && f <= 16u; }
uint kv_nbits(uint f) { return f - 10u; }   // 12 -> 2 .. 16 -> 6
uint kv_fmt_b(uint kv) { return kv == 0u ? KQ : VQ; }
uint kv_fmt_bb(uint kv) { return kv == 0u ? KVB : VVB; }
// data bytes / scale bytes / cell bytes of one 128-dim row of a block format (pool cells and batch / ring cells)
uint kv_db(uint f) { return f == 0u ? 256u : f == 1u ? 128u : f == 2u ? 96u : f == 3u ? 80u : 64u; }
uint kv_sb(uint f) { return f == 0u ? 0u : f == 5u ? 16u : 8u; }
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
// 8 dequantized dims (8l .. 8l + 7) of a block-format row; sc = the row's scale area (ignored for bf16)
void bf_unpack8(uvec4 w0, uvec4 w1, out float v[8]) {
    uvec4 w[2] = uvec4[2](w0, w1);
    for (uint i = 0u; i < 4u; ++i) {
        uint b = w[i >> 1u][i & 1u];
        v[2u * i] = uintBitsToFloat(b << 16);
        v[2u * i + 1u] = uintBitsToFloat(b & 0xFFFF0000u);
    }
}
void kv_row8(uint f, uint64_t data, uint64_t sc, uint l, out float v[8]) {
    if (f == 0u) {
        bf_unpack8(U4(data + l * 16u).v[0], U4(data + l * 16u + 8u).v[0], v);
    } else if (f == 1u) {
        float d = f16_at(sc + (l >> 2u) * 2u);
        uint a = U32(data + l * 8u).v[0], b = U32(data + l * 8u + 4u).v[0];
        for (uint e = 0u; e < 4u; ++e) {
            v[e] = float(bitfieldExtract(int(a), int(8u * e), 8)) * d;
            v[4u + e] = float(bitfieldExtract(int(b), int(8u * e), 8)) * d;
        }
    } else if (f == 2u) {
        float d = f16_at(sc + (l >> 2u) * 2u);
        uint lo = U32(data + l * 4u).v[0];
        uint hi = uint(U16(data + 64u + l * 2u).v[0]);
        for (uint e = 0u; e < 8u; ++e) v[e] = float(int(((lo >> (4u * e)) & 15u) | (((hi >> (2u * e)) & 3u) << 4)) - 32) * d;
    } else if (f == 3u) {
        float d = f16_at(sc + (l >> 2u) * 2u);
        uint lo = U32(data + l * 4u).v[0];
        uint hb = U32(data + 64u + (l >> 2u) * 4u).v[0] >> (8u * (l & 3u));
        for (uint e = 0u; e < 8u; ++e) v[e] = float(int(((lo >> (4u * e)) & 15u) | (((hb >> e) & 1u) << 4)) - 15) * d;
    } else if (f == 4u) {
        float d = f16_at(sc + (l >> 2u) * 2u);
        uint lo = U32(data + l * 4u).v[0];
        for (uint e = 0u; e < 8u; ++e) v[e] = float(int((lo >> (4u * e)) & 15u) - 7) * d;
    } else if (f == 5u) {
        float d = f16_at(sc + (l >> 2u) * 2u);
        float mn = f16_at(sc + 8u + (l >> 2u) * 2u);
        uint lo = U32(data + l * 4u).v[0];
        for (uint e = 0u; e < 8u; ++e) v[e] = float(int((lo >> (4u * e)) & 15u)) * d + mn;
    } else {
        float d = f16_at(sc + (l >> 2u) * 2u);
        uint lo = U32(data + l * 4u).v[0];
        for (uint e = 0u; e < 8u; ++e) v[e] = IQ4NL[int((lo >> (4u * e)) & 15u)] * d;
    }
}
// 8 dequantized dims (8l .. 8l + 7) of row `row` (0..127) of a KVarN tile; chan: K tile (per-channel axes) else V
void kvn_row8(uint f, uint64_t tile, uint row, uint l, bool chan, out float v[8]) {
    uint N = kv_nbits(f);
    uint rb = N * 16u;
    uint mask = (1u << N) - 1u;
    uint64_t cb = tile + uint64_t(2048u * N);
    uint64_t rd = tile + uint64_t(row) * rb;
    float cs = chan ? f16_at(cb + 768u + row * 2u) : 1.0;       // K: Ck[t] scales the whole row
    float av = chan ? 0.0 : f16_at(cb + 512u + row * 2u);       // V: Av[t] scales the row's codes
    float bv = chan ? 0.0 : f16_at(cb + 768u + row * 2u);       // V: Bv[t] offsets the row
    for (uint e = 0u; e < 8u; ++e) {
        uint c = l * 8u + e;
        uint bit = c * N, di = bit >> 5, sh = bit & 31u;
        uint lo = U32(rd + di * 4u).v[0];
        uint hv = sh == 0u ? 0u : U32(rd + di * 4u + 4u).v[0] << (32u - sh);
        uint q = ((lo >> sh) | hv) & mask;
        if (chan) {
            float ak = F32(cb + c * 4u).v[0];
            float bk = f16_at(cb + 512u + c * 2u);
            v[e] = cs * (ak * float(q) + bk);
        } else {
            float cv = F32(cb + c * 4u).v[0];
            v[e] = cv * (av * float(q) + bv);
        }
    }
}
// 8 bf16 dims of a tail row (the bf16 recent-token ring, exact values)
void tail_row8(uint64_t row, uint l, out float v[8]) {
    bf_unpack8(U4(row + l * 16u).v[0], U4(row + l * 16u + 8u).v[0], v);
}
#endif
