// KV planes, one per (slot, K|V): rows of 128 dims per kv head. Format per K / V (specialization constants KQ, VQ):
//   8: q8_0, data 128 B per row (int8);
//   6: 6-bit symmetric per 32 dims, data 96 B per row: dword l (l < 16) holds the low nibbles of dims 8l..8l+7
//      (nibble e at bits 4e), then u16 l holds their high 2 bits (bits 2e); code u = q + 32, q in [-31, 31].
// Scales: one f16 per 32 dims (4 per row, 8 B). A plane with capacity `cap` cells holds data [8 kvh][cap][DB] then
// scales [8 kvh][cap][8 B]. Pages hold 4 full-attention slots, each a K plane then a V plane (cap 256); rings hold
// the sliding-window slots of a sequence (cap RING); the batch scratch holds the microbatch rows (cap NMAX).
#ifndef KV_GLSL
#define KV_GLSL
#include "common.glsl"
#define PAGE 256u
layout(constant_id = 0) const uint KQ = 8u;
layout(constant_id = 1) const uint VQ = 8u;
uint kv_db(uint kv) { return (kv == 0u ? KQ : VQ) == 8u ? 128u : 96u; }
uint64_t plane_bytes_db(uint cap, uint db) { return uint64_t(cap) * 8u * (db + 8u); }
uint64_t plane_bytes(uint cap, uint kv) { return plane_bytes_db(cap, kv_db(kv)); }
// offset of the V plane after the K plane, and of one (K, V) pair of planes
uint64_t pair_bytes(uint cap) { return plane_bytes(cap, 0u) + plane_bytes(cap, 1u); }
uint64_t kv_plane(uint64_t pair_base, uint cap, uint kv) { return pair_base + (kv == 0u ? 0ul : plane_bytes(cap, 0u)); }
uint64_t kv_data(uint64_t plane, uint cap, uint kv, uint kvh, uint idx) { return plane + (uint64_t(kvh) * cap + idx) * kv_db(kv); }
uint64_t kv_scale(uint64_t plane, uint cap, uint kv, uint kvh, uint idx) {
    return plane + uint64_t(cap) * 8u * kv_db(kv) + (uint64_t(kvh) * cap + idx) * 8u;
}
// batch scratch: K planes then V planes, cap NMAX
uint64_t batch_plane(uint64_t bkv, uint nmax, uint kv) { return bkv + (kv == 0u ? 0ul : plane_bytes(nmax, 0u)); }
// Cache plane of a cached position: kind 0 = paged pool (slot = full-attention slot on this card, 4 per page),
// kind 1 = ring (slot = sliding-window slot on this card, nsw per ring set).
struct Cache { uint64_t base; uint kind, slot, nsw, ring; };
void cache_loc(Cache c, uint64_t pt, uint ringset, uint kv, uint pos, out uint64_t plane, out uint cap, out uint idx) {
    if (c.kind == 0u) {
        uint page = U32(pt).v[pos >> 8];
        plane = kv_plane(c.base + (uint64_t(page) * 4u + c.slot) * pair_bytes(PAGE), PAGE, kv);
        cap = PAGE; idx = pos & (PAGE - 1u);
    } else {
        plane = kv_plane(c.base + (uint64_t(ringset) * c.nsw + c.slot) * pair_bytes(c.ring), c.ring, kv);
        cap = c.ring; idx = pos % c.ring;
    }
}
// 8 values (dims 8l..8l+7) of a row, without the scale
void kv_load8(uint kv, uint64_t data, uint l, out float v[8]) {
    if ((kv == 0u ? KQ : VQ) == 8u) {
        uint a = U32(data + l * 8u).v[0], b = U32(data + l * 8u + 4u).v[0];
        for (uint e = 0u; e < 4u; ++e) {
            v[e] = float(bitfieldExtract(int(a), int(8u * e), 8));
            v[4u + e] = float(bitfieldExtract(int(b), int(8u * e), 8));
        }
    } else {
        uint lo = U32(data + l * 4u).v[0];
        uint hi = uint(U16(data + 64u + l * 2u).v[0]);
        for (uint e = 0u; e < 8u; ++e) v[e] = float(int(((lo >> (4u * e)) & 15u) | (((hi >> (2u * e)) & 3u) << 4)) - 32);
    }
}
#endif
