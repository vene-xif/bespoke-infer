// KV planes: q8_0 rows of 128 dims per kv head. A plane with capacity `cap` cells holds data [8 kvh][cap][128 i8]
// followed by scales [8 kvh][cap][4 f16]. Pool pages (cap 256), sequence rings (cap RING) and the batch scratch
// (cap NROW_MAX) all use it.
#ifndef KV_GLSL
#define KV_GLSL
#include "common.glsl"
#define PAGE 256u
uint64_t plane_bytes(uint cap) { return uint64_t(cap) * 8u * 136u; }
uint64_t kv_data(uint64_t plane, uint cap, uint kvh, uint idx) { return plane + (uint64_t(kvh) * cap + idx) * 128u; }
uint64_t kv_scale(uint64_t plane, uint cap, uint kvh, uint idx) {
    return plane + uint64_t(cap) * 8u * 128u + (uint64_t(kvh) * cap + idx) * 8u;
}
// Cache plane of a cached position: kind 0 = paged pool (slot = full-attention slot on this card, 4 per page),
// kind 1 = ring (slot = sliding-window slot on this card, nsw per ring set).
struct Cache { uint64_t base; uint kind, slot, nsw, ring; };
void cache_loc(Cache c, uint64_t pt, uint ringset, uint kv, uint pos, out uint64_t plane, out uint cap, out uint idx) {
    if (c.kind == 0u) {
        uint page = U32(pt).v[pos >> 8];
        plane = c.base + ((uint64_t(page) * 4u + c.slot) * 2u + kv) * plane_bytes(PAGE);
        cap = PAGE; idx = pos & (PAGE - 1u);
    } else {
        plane = c.base + ((uint64_t(ringset) * c.nsw + c.slot) * 2u + kv) * plane_bytes(c.ring);
        cap = c.ring; idx = pos % c.ring;
    }
}
#endif
