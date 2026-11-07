// EXL3 tile decode for one subgroup of 32: the 8 weights a lane owns in a 16x16 tile (tensor-core permutation:
// rows r0, r0+1, r0+8, r0+9 of column c and c+8, r0 = (lane & 3) * 2, c = lane >> 2), as 4 f16 pairs:
// out[0] = (r0, c), (r0+1, c); out[1] = (r0+8, c), (r0+9, c); out[2] = same rows, column c+8; out[3] likewise.
#ifdef GCN
// No integer dot product on GCN: plain byte sum.
uint bytesum_(uint x) { return (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24); }
#else
#extension GL_EXT_integer_dot_product : require
uint bytesum_(uint x) { return dotPacked4x8EXT(x, 0x01010101u); }
#endif

uint mul1c_(uint x) { return x * 0x83DCD12Du; }
#ifdef GCN
// f32 math (no f16 arithmetic): the decoded value is the f16 one up to the final rounding of the FMA.
HV2 dec_mul1_2_(uint a, uint b) {
    a = mul1c_(a);
    b = mul1c_(b);
    uint sa = 0x6400u + bytesum_(a);
    uint sb = 0x6400u + bytesum_(b);
    vec2 h = unpackHalf2x16(sa | (sb << 16));
    return fma(h, vec2(unpackHalf2x16(0x1eeeu).x), vec2(unpackHalf2x16(0xc931u).x));
}
HV2 dec_mcg_2_(uint a, uint b, int cb) {
    vec2 r;
    for (int i = 0; i < 2; ++i) {
        uint x = i == 0 ? a : b;
        if (cb == 1) x *= 0xCBAC1FEDu; else { x *= 89226354u; x += 64248484u; }
        x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
        vec2 p = unpackHalf2x16(x);
        r[i] = p.x + p.y;
    }
    return r;
}
#else
HV2 dec_mul1_2_(uint a, uint b) {
    a = mul1c_(a);
    b = mul1c_(b);
    uint sa = 0x6400u + bytesum_(a);
    uint sb = 0x6400u + bytesum_(b);
    HV2 h = unpackFloat2x16(sa | (sb << 16));
    return fma(h, HV2(uint16BitsToFloat16(uint16_t(0x1eee))), HV2(uint16BitsToFloat16(uint16_t(0xc931))));
}
HV2 dec_mcg_2_(uint a, uint b, int cb) {
    HV2 r;
    for (int i = 0; i < 2; ++i) {
        uint x = i == 0 ? a : b;
        if (cb == 1) x *= 0xCBAC1FEDu; else { x *= 89226354u; x += 64248484u; }
        x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
        r[i] = uint16BitsToFloat16(uint16_t(x & 0xffffu)) + uint16BitsToFloat16(uint16_t(x >> 16));
    }
    return r;
}
#endif
HV2 dec2_(uint a, uint b, int cb) { return cb == 2 ? dec_mul1_2_(a, b) : dec_mcg_2_(a, b, cb); }

// tile: u32 offset of the tile in tw. Every lane of the subgroup must call this (shuffles).
void decode_tile(U32 tw, int tile, Desc d, out HV2 o[4]) {
    uint lane = LANE;
    uint win[8];
    if (d.ka == 4 && d.half_k == 0) {
        uint w = tw.v[tile + lane];
        uint prev = shfl32(w, (lane + 31u) & 31u);
        for (int i = 0; i < 3; ++i) win[i] = ((prev << (4 + 4 * i)) | (w >> (28 - 4 * i))) & 0xffffu;
        for (int i = 3; i < 8; ++i) win[i] = (w >> (28 - 4 * i)) & 0xffffu;
    } else {
        int nwords = d.words >> 1, total = d.words * 16;
        int s_first = end_bit(int(lane) * 8, d.ka, d.half_k) - 16 + total;
        int w_first = s_first >> 5;
        int wi0 = w_first % nwords, wi1 = (w_first + 1) % nwords, wi2 = (w_first + 2) % nwords;
        uint w0 = lane < uint(nwords) ? tw.v[tile + lane] : 0u;
        uint w1 = lane + 32u < uint(nwords) ? tw.v[tile + lane + 32] : 0u;
        uint a0 = shfl32(w0, uint(wi0 & 31)), a1 = shfl32(w1, uint(wi0 & 31));
        uint b0 = shfl32(w0, uint(wi1 & 31)), b1 = shfl32(w1, uint(wi1 & 31));
        uint c0 = shfl32(w0, uint(wi2 & 31)), c1 = shfl32(w1, uint(wi2 & 31));
        uint A = wi0 >= 32 ? a1 : a0, B = wi1 >= 32 ? b1 : b0, C = wi2 >= 32 ? c1 : c0;
        uint64_t AB = (uint64_t(A) << 32) | uint64_t(B), BC = (uint64_t(B) << 32) | uint64_t(C);
        for (int i = 0; i < 8; ++i) {
            int st = end_bit(int(lane) * 8 + i, d.ka, d.half_k) - 16 + total - w_first * 32;
            int sel = st >= 32 ? 1 : 0;
            int shf = 48 - (st - 32 * sel);
            win[i] = uint(((sel != 0 ? BC : AB) >> uint(shf)) & 0xffffUL);
        }
    }
    for (int i = 0; i < 4; ++i) o[i] = dec2_(win[2 * i], win[2 * i + 1], d.cb);
}
