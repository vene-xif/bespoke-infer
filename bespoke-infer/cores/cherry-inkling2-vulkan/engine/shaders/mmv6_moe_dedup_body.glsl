// Bit-exact per-pair group_dot body, included once per compile-time pair count (PAIR_N).
// Do not add an include guard: the caller re-includes this file for PAIR_N = 1..8.
    uint ib = g & 7u;
    uint xo = g * 8u;
    float rp[8];                 // sized for the largest specialization, see acc[] in the caller
    for (uint pi = 0u; pi < PAIR_N; ++pi) rp[pi] = 0.0;

    if (FMT == 0u) {           // F32: 32 floats (8 vec4) per 32-weight group
        uint64_t blk = row + uint64_t(g) * 128u;
        vec4 wv[8];
        for (uint i = 0u; i < 8u; ++i) wv[i] = V4(blk).v[i];
        for (uint pi = 0u; pi < PAIR_N; ++pi) {
            uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
            for (uint i = 0u; i < 8u; ++i) rp[pi] += dot(wv[i], xvAt(bp, xo + i));
        }
    } else if (FMT == 1u) {    // BF16: 32 bf16 (16 u32) per 32-weight group
        uint64_t blk = row + uint64_t(g) * 64u;
        vec4 wv[8];
        for (uint i = 0u; i < 8u; ++i) {
            uint w0 = U32(blk).v[2u * i], w1 = U32(blk).v[2u * i + 1u];
            wv[i] = uintBitsToFloat(uvec4(w0 << 16, w0 & 0xFFFF0000u, w1 << 16, w1 & 0xFFFF0000u));
        }
        for (uint pi = 0u; pi < PAIR_N; ++pi) {
            uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
            for (uint i = 0u; i < 8u; ++i) rp[pi] += dot(wv[i], xvAt(bp, xo + i));
        }
    } else if (FMT == 8u) {    // IQ2_S: d, qs[32] grid low bytes, signs[32], qh[8], scales[8]
        uint64_t blk = row + uint64_t(g >> 3) * 82u;
        float d;
        uint sc, qs, sg, qh;
        if (SOA != 0u) {       // planes: d | [qs 4][sign 4] x 8 | [qh, sc] x 8
            uint64_t sb = uint64_t(g >> 3);
            d = h16(g_wd + sb * 2u);
            uvec2 v = U64v(g_wa + sb * 64u + uint64_t(ib) * 8u).v[0];
            qs = v.x; sg = v.y;
            uint qhsc = u16a(g_wb + sb * 16u + uint64_t(ib) * 2u);
            qh = qhsc & 255u; sc = qhsc >> 8u;
        } else {
            d = h16(blk);
            sc = u8a(blk + 74u + ib);
            qs = u32h(blk + 2u + 4u * ib);
            sg = u32h(blk + 34u + 4u * ib);
            qh = u8a(blk + 66u + ib);
        }
        uint glo[4], ghi[4], gs[4];
        for (uint l = 0u; l < 4u; ++l) {
            uint gi = ((qs >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
            glo[l] = TB(2u * gi); ghi[l] = TB(2u * gi + 1u); gs[l] = (sg >> (8u * l)) & 255u;
        }
        for (uint pi = 0u; pi < PAIR_N; ++pi) {
            uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
            float s0 = 0.0, s1 = 0.0;
            for (uint l = 0u; l < 4u; ++l) {
                float v = gd(glo[l], ghi[l], gs[l], xvAt(bp, xo + 2u * l), xvAt(bp, xo + 2u * l + 1u));
                if (l < 2u) s0 += v; else s1 += v;
            }
            rp[pi] = d * 0.25 * ((0.5 + float(sc & 15u)) * s0 + (0.5 + float(sc >> 4)) * s1);
        }
    } else if (FMT == 7u) {    // IQ2_XS: d, qs[32] u16 (9-bit grid | 7-bit sign index), scales[8]
        uint64_t blk = row + uint64_t(g >> 3) * 74u;
        float d;
        uint sc, q01, q23;
        if (SOA != 0u) {       // planes: d | qs 8 x u16 | sc[8]
            uint64_t sb = uint64_t(g >> 3);
            d = h16(g_wd + sb * 2u);
            uvec2 v = U64v(g_wa + sb * 64u + uint64_t(ib) * 8u).v[0];
            q01 = v.x; q23 = v.y;
            sc = u8a(g_wb + sb * 8u + uint64_t(ib));
        } else {
            d = h16(blk);
            sc = u8a(blk + 66u + ib);
            q01 = u32h(blk + 2u + 8u * ib); q23 = u32h(blk + 6u + 8u * ib);
        }
        uint glo[4], ghi[4], gs[4];
        for (uint l = 0u; l < 4u; ++l) {
            uint q = ((l < 2u ? q01 : q23) >> (16u * (l & 1u))) & 0xFFFFu;
            uint gi = q & 511u;
            glo[l] = TB(2u * gi); ghi[l] = TB(2u * gi + 1u); gs[l] = TB(KS_OFF + (q >> 9));
        }
        for (uint pi = 0u; pi < PAIR_N; ++pi) {
            uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
            float s0 = 0.0, s1 = 0.0;
            for (uint l = 0u; l < 4u; ++l) {
                float v = gd(glo[l], ghi[l], gs[l], xvAt(bp, xo + 2u * l), xvAt(bp, xo + 2u * l + 1u));
                if (l < 2u) s0 += v; else s1 += v;
            }
            rp[pi] = d * 0.25 * ((0.5 + float(sc & 15u)) * s0 + (0.5 + float(sc >> 4)) * s1);
        }
    } else if (FMT == 6u) {    // IQ2_XXS: d, then per group: 4 grid bytes + u32 (4 x 7-bit sign index | scale << 28)
        uint64_t blk = row + uint64_t(g >> 3) * 66u;
        float d;
        uint gq, aux;
        if (SOA != 0u) {       // planes: d | [grid 4][aux 4] x 8
            uint64_t sb = uint64_t(g >> 3);
            d = h16(g_wd + sb * 2u);
            uvec2 v = U64v(g_wa + sb * 64u + uint64_t(ib) * 8u).v[0];
            gq = v.x; aux = v.y;
        } else {
            uint64_t a = blk + 2u + 8u * ib;
            d = h16(blk);
            gq = u32h(a); aux = u32h(a + 4u);
        }
        uint glo[4], ghi[4], gs[4];
        for (uint l = 0u; l < 4u; ++l) {
            uint gi = (gq >> (8u * l)) & 255u;
            glo[l] = TB(2u * gi); ghi[l] = TB(2u * gi + 1u); gs[l] = TB(KS_OFF + ((aux >> (7u * l)) & 127u));
        }
        for (uint pi = 0u; pi < PAIR_N; ++pi) {
            uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
            float s = 0.0;
            for (uint l = 0u; l < 4u; ++l)
                s += gd(glo[l], ghi[l], gs[l], xvAt(bp, xo + 2u * l), xvAt(bp, xo + 2u * l + 1u));
            rp[pi] = d * (0.5 + float(aux >> 28)) * 0.25 * s;
        }
    } else if (FMT == 2u) {    // Q8_0: d, qs[32] int8
        uint64_t blk = row + uint64_t(g) * 34u;
        float d = h16(blk);
        uint qv[8];
        for (uint i = 0u; i < 8u; ++i) qv[i] = u32h(blk + 2u + 4u * i);
        for (uint pi = 0u; pi < PAIR_N; ++pi) {
            uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
            float sl = 0.0;
            for (uint i = 0u; i < 8u; ++i) sl += dot(cvs(qv[i]), xvAt(bp, xo + i));
            rp[pi] = d * sl;
        }
    } else if (FMT == 3u || FMT == 4u) {
        // Q4_K / Q5_K: keep the scaled-q and min-offset sums separate (no pre-subtraction: that reassociates).
        uint j = ib >> 1, l0 = 16u * (ib & 1u);
        uint64_t blk = row + uint64_t(g >> 3) * (FMT == 3u ? 144u : 176u);
        U32 sw = U32(blk + 4u);
        uint S0 = sw.v[0], S1 = sw.v[1], S2 = sw.v[2];
        uvec2 sm0 = kscale(S0, S1, S2, 2u * j), sm1 = kscale(S0, S1, S2, 2u * j + 1u);
        U32 qw = U32(blk + (FMT == 3u ? 16u : 48u) + 32u * j + l0);
        U32 hw = U32(blk + 16u + l0);
        uint qv[4], hv[4];
        for (uint t = 0u; t < 4u; ++t) { qv[t] = qw.v[t]; hv[t] = hw.v[t]; }
        float dd = h16(blk), dm = h16(blk + 2u);
        uint xb = (g >> 3) * 64u + 16u * j + (l0 >> 2);
        for (uint pi = 0u; pi < PAIR_N; ++pi) {
            uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
            float s0 = 0.0, s1 = 0.0, x0s = 0.0, x1s = 0.0;
            [[unroll]] for (uint t = 0u; t < 4u; ++t) {
                uint q = qv[t];
                uint lo = q & 0x0F0F0F0Fu, hi = (q >> 4) & 0x0F0F0F0Fu;
                if (FMT == 4u) {
                    uint v = hv[t];
                    lo |= ((v >> (2u * j)) & 0x01010101u) << 4;
                    hi |= ((v >> (2u * j + 1u)) & 0x01010101u) << 4;
                }
                vec4 xa = xvAt(bp, xb + t), xc = xvAt(bp, xb + 8u + t);
                s0 += dot(cvb(lo), xa);
                s1 += dot(cvb(hi), xc);
                x0s += dot(xa, vec4(1.0));
                x1s += dot(xc, vec4(1.0));
            }
            rp[pi] = dd * (float(sm0.x) * s0 + float(sm1.x) * s1) - dm * (float(sm0.y) * x0s + float(sm1.y) * x1s);
        }
    } else if (FMT == 5u) {    // Q6_K: four sq terms with the same scale accumulation order
        uint h = ib >> 2, l0 = 8u * (ib & 3u);
        uint64_t blk = row + uint64_t(g >> 3) * 210u;
        uint64_t a0 = blk + 64u * h + l0, a1 = a0 + 32u, ah = blk + 128u + 32u * h + l0;
        uvec2 L0 = ld8(a0), L1 = ld8(a1), H = ld8(ah);
        uvec2 S = ld8e(blk + 192u + 8u * h);
        float d = h16(blk + 208u);
        uint xb = (g >> 3) * 64u + 32u * h + (l0 >> 2);
        for (uint pi = 0u; pi < PAIR_N; ++pi) {
            uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
            float acc6 = 0.0;
            [[unroll]] for (uint q = 0u; q < 4u; ++q) {
                uvec2 L = (q & 1u) != 0u ? L1 : L0;
                uint sh = 4u * (q >> 1);
                uint qa = ((L.x >> sh) & 0x0F0F0F0Fu) | (((H.x >> (2u * q)) & 0x03030303u) << 4);
                uint qb = ((L.y >> sh) & 0x0F0F0F0Fu) | (((H.y >> (2u * q)) & 0x03030303u) << 4);
                vec4 x0 = xvAt(bp, xb + 8u * q), x1 = xvAt(bp, xb + 8u * q + 1u);
                float sq = dot(cvb(qa), x0) + dot(cvb(qb), x1) - 32.0 * dot(x0 + x1, vec4(1.0));
                uint k = (l0 >> 4) + 2u * q;
                acc6 += float(int((k < 4u ? S.x : S.y) << (24u - 8u * (k & 3u))) >> 24) * sq;
            }
            rp[pi] = d * acc6;
        }
    } else if (FMT == 10u) {   // IQ4_NL: cache the decoded codebook vectors, keep the 4x(lo+hi) sl order
        uint64_t blk = row + uint64_t(g) * 18u;
        float d = h16(blk);
        uint qv[4];
        vec4 lo[4], hi[4];
        for (uint i = 0u; i < 4u; ++i) {
            qv[i] = u32h(blk + 2u + 4u * i);
            uint q = qv[i];
            lo[i] = vec4(TF(q & 15u), TF((q >> 8) & 15u), TF((q >> 16) & 15u), TF((q >> 24) & 15u));
            hi[i] = vec4(TF((q >> 4) & 15u), TF((q >> 12) & 15u), TF((q >> 20) & 15u), TF(q >> 28));
        }
        for (uint pi = 0u; pi < PAIR_N; ++pi) {
            uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
            float sl = 0.0;
            for (uint i = 0u; i < 4u; ++i) sl += dot(lo[i], xvAt(bp, xo + i)) + dot(hi[i], xvAt(bp, xo + 4u + i));
            rp[pi] = d * sl;
        }
    } else if (FMT == 11u) {   // NVFP4: two halves, each with its own ue4m3 scale and sl*r accumulation
        uint64_t blk = row + uint64_t(g >> 1) * 36u;
        uint s0 = 2u * (g & 1u);
        uint sc = u16a(blk + s0);
        for (uint h = 0u; h < 2u; ++h) {
            uint qv[2];
            vec4 lo[2], hi[2];
            for (uint i = 0u; i < 2u; ++i) {
                qv[i] = u32h(blk + 4u + (s0 + h) * 8u + 4u * i);
                uint q = qv[i];
                lo[i] = vec4(TF(16u + (q & 15u)), TF(16u + ((q >> 8) & 15u)), TF(16u + ((q >> 16) & 15u)), TF(16u + ((q >> 24) & 15u)));
                hi[i] = vec4(TF(16u + ((q >> 4) & 15u)), TF(16u + ((q >> 12) & 15u)), TF(16u + ((q >> 20) & 15u)), TF(16u + (q >> 28)));
            }
            float wght = TF(32u + ((sc >> (8u * h)) & 255u));
            for (uint pi = 0u; pi < PAIR_N; ++pi) {
                uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
                float sl = 0.0;
                for (uint i = 0u; i < 2u; ++i) {
                    sl += dot(lo[i], xvAt(bp, xo + 4u * h + i)) + dot(hi[i], xvAt(bp, xo + 4u * h + 2u + i));
                }
                rp[pi] += sl * wght;
            }
        }
    } else {                   // IQ3_XXS: d, qs[64] grid indices (2 per 8 weights), u32 per group
        uint64_t blk = row + uint64_t(g >> 3) * 98u;
        float d;
        uint aux, q01, q23;
        if (SOA != 0u) {       // planes: d | [qs 64][aux 32] per superblock
            uint64_t sb = uint64_t(g >> 3);
            d = h16(g_wd + sb * 2u);
            uvec2 v = U64v(g_wa + sb * 96u + uint64_t(ib) * 8u).v[0];
            q01 = v.x; q23 = v.y;
            aux = U32(g_wa + sb * 96u + 64u + uint64_t(ib) * 4u).v[0];
        } else {
            d = h16(blk);
            aux = u32h(blk + 66u + 4u * ib);
            q01 = u32h(blk + 2u + 8u * ib); q23 = u32h(blk + 6u + 8u * ib);
        }
        uint glo[4], ghi[4], gs[4];
        for (uint l = 0u; l < 4u; ++l) {
            uint qq = ((l < 2u ? q01 : q23) >> (16u * (l & 1u))) & 0xFFFFu;
            glo[l] = TB(qq & 255u); ghi[l] = TB(qq >> 8); gs[l] = TB(KS_OFF + ((aux >> (7u * l)) & 127u));
        }
        for (uint pi = 0u; pi < PAIR_N; ++pi) {
            uint64_t bp = p.x + uint64_t(xrow[pi]) * p.ldx * 4u;
            float s = 0.0;
            for (uint l = 0u; l < 4u; ++l)
                s += gd(glo[l], ghi[l], gs[l], xvAt(bp, xo + 2u * l), xvAt(bp, xo + 2u * l + 1u));
            rp[pi] = d * (0.5 + float(aux >> 28)) * 0.5 * s;
        }
    }
    for (uint pi = 0u; pi < PAIR_N; ++pi) acc[pi] += rp[pi];
