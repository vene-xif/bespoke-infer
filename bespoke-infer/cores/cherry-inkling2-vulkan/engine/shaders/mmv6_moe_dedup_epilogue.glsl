// Compile-time PAIR_N-bounded reduction / mate shuffle / epilogue.
// Included once per PAIR_N; no include guard, same convention as mmv6_moe_dedup_body.glsl.
// Every subgroup op stays in workgroup-uniform control flow (pair_count is WG-uniform).
// Caller supplies the function header and closing brace (PAIR_N is #defined there).
    const uint LPR = 64u / RPW;
    const bool PAIRED = SITU != 0u;
    if (LPR >= 8u) for (uint q = 0u; q < PAIR_N; ++q) acc[q] += subgroupShuffleXor(acc[q], 4u);
    if (LPR >= 4u) for (uint q = 0u; q < PAIR_N; ++q) acc[q] += subgroupShuffleXor(acc[q], 2u);
    if (LPR >= 2u) for (uint q = 0u; q < PAIR_N; ++q) acc[q] += subgroupShuffleXor(acc[q], 1u);

    for (uint q = 0u; q < PAIR_N; ++q) {
        float mate = PAIRED ? subgroupShuffleXor(acc[q], 32u) : 0.0;
        if (q >= pair_count || ib != 0u || row >= p.M) continue;
        uint pi = GU32(p.list).v[off + q];
        uint64_t ya = p.y + (uint64_t(pi) * p.ldy + row) * 4u;
        if (PAIRED) {
            // Same post-scale and situ_act expression as mmv6; both lane halves write the identical value.
            float o = p.acc == 2u ? p.alpha * tanh_s(acc[q] * escale / p.alpha) : p.alpha * acc[q] * escale;
            float om = p.acc == 2u ? p.alpha * tanh_s(mate * escale / p.alpha) : p.alpha * mate * escale;
            F32(ya).v[0] = situ_act(upper == 0u ? o : om, upper == 0u ? om : o, p.beta, p.lb);
        } else {
            float o = p.acc == 2u ? p.alpha * tanh_s(acc[q] * escale / p.alpha) : p.alpha * acc[q] * escale;
            if (p.acc == 1u) o += F32(ya).v[0];
            F32(ya).v[0] = o;
        }
    }
