# Red-team Pass 1 — control flow, barriers, subgroup/wave, LDS, edge cases

Target: spec `spec_pf_gemm_occupancy.md` vs `bespoke-infer/cores/cherry-inkling2-vulkan/`.
No repo edits, no GPU binaries run.

## BLOCKER

### B1. Plan A stage decode offsets are not misalignment- or SOA-aware
Spec §2.1 item 3 fixes `q0 = 2u`, `aux = rb32(r, 18u + 4u*ib64)`, `qq = rb16(r, 2u + 8u*ib64 + 2u*l)` (`spec:95-96`). Repo canonical RAW stage keeps `o = RMIS[r]` and `q0 = o + 2u` (`gemm_mmq.comp:286-289`, `gemm_mmq_v5.comp:315-319`) because `raw_load` stores `mis + SBB` bytes starting `mis` bytes before `d`. For IQ3_XXS, `98 mod 4 = 2`, so canonical rows have `mis ∈ {0,2}`; `mis=2` rows need `q0=4`, not `2`. Fixed offsets read the wrong aux/qs for every other 256-value superblock. SOA needs `q0=4u` (plane A starts at qs), not `2u`. Correct mapping must retain `q0 = SOA ? 4u : o + 2u`, with aux/qq as `q0 + 64 + 4*ib_local` and `q0 + 8*ib_local + 2*l`.

### B2. Plan A SOA record sizing / APW not specified
Spec's 26 B record and `q*26` SOA slice (`spec:92-94`) do not match the SOA plane geometry: plane A is 96 B per superblock (`qs 64 + aux 32`) and a 64-value quarter is 24 B (`gemm_mmq.comp:70-73,127-133`; `raw_load` SOA branch `j <= APW` with `APW=24`). A 64-K record must copy 6 dwords from plane offset `q*24`, not 26 bytes / `APW=24` (which copies the whole superblock). `APW` must become record-local (6) or raw_load must take a plane byte offset.

### B3. Plan A raw_load API and quarter transitions are underspecified
`raw_load(sb)` cannot derive `q = (k0 >> 6) & 3` from `sb` alone (`spec:91-92`). Need `raw_load(target_k0)` (or `(sb, q)`), with source base `row + sb*98 + q*26` for canonical and `soa_a + sb*96 + q*24` for SOA. Prefetch distance must be record-sized: `if (k0 & 63u) == 0u && k0 + 64u < end raw_load(k0 + 64u)` (spec's `k0 + 256u` leaves 3 records un-prefetched). Commit guard `k0 & 63u == 32u` is right, but the first-tile restage after commit must use the new record's local group mapping.

### B4. Dense TK=32 host gating is not implemented and lacks divisibility guards
Spec §4.1 says replace the automatic `tk = 64` with `CHERRY_DENSE_TK32=1` opt-in (`spec:245-247`; `engine.rs:2570-2572`). Current code auto-selects 64 whenever `t.k() % 64 == 0 && (t.k()/ks) % 64 == 0`. If forced to 32, must also require `t.k() % 32 == 0 && (t.k()/ks) % 32 == 0`; otherwise `stage32`/`K4` indexing and `NK=TK/32` read out of range. Dense K (2304/3072) is divisible, but other callers may not be.

## MAJOR

### M1. Plan A LDS math typo
`19,456 × 3 = 58,368 B`, not `63,168 B` (`spec:75`). Still 3 WGs/CU, but the headroom figure is wrong and should not be quoted in gates.

### M2. Plan A constant_id / spec-array counting
`gemm_mmq.comp` currently defines constant_ids 0..10 (`gemm_mmq.comp:36-46`), so `RAWCS` at id 11 is free. But `gemm_moe`'s `gemm_mmq` spec array currently has 11 entries (`engine.rs:2761`), so adding `RAWCS` makes a 12th entry (constant_id 11), not an "11th entry" (`spec:289-293`). Update the count in the implementation map to avoid a host/shader arity mismatch.

### M3. Dense TK=32 scale/min flush indexing is correct only if stage32's kb math is preserved
`stage32` derives `kb = k0 >> 5` and per-format `g4/hi/n/quarter` from `kb` (`gemm_mmq_v5.comp:228-278`, Q6_K `kb & 7`, Q4_K `(kb>>1)&3`). At TK=32, `stage(k0,b)` calls `stage32(k0, b, 0)` once (`gemm_mmq_v5.comp:348-350`); at TK=64 it calls it twice with `blk32=0,1`. The flush points (one per 32-value block; two per 32 for HALF_SCALE) are unchanged. Any rewrite must keep `blk32` as the NK index and not collapse `kb` to `k0 >> 5` globally.

### M4. WSKIP / empty-token waves are unchanged by TK=32 but must stay staged
`WSKIP` skips `dots()` only, never `stage()` (`gemm_mmq.comp:216-217`; `gemm_mmq_v5.comp:229`). At TK=32 the stage/dot/barrier cadence doubles, so empty waves still pay full staging. This is expected but should be in the A/B cost model; it is not a correctness issue.

### M5. Plan B SG/SM4 bit-identity claim needs the sign-byte indexing preserved
Current `SM[2*si]` / `SM[2*si+1]` are indexed by the 7-bit sign selector `si` (`gemm_mmq.comp:304-307`). Plan B's `SG[si>>2]` packs four sign bytes and `SM4` one mask per nibble (`spec:116-120`). This is bit-identical only if `si` remains the sign-byte index (0..127), not the nibble index; the spec's `signs = (SG[si>>2] >> (8*(si&3))) & 255` does that. Keep it.

### M6. Plan B no-RMIS formula is superblock-parity based, not record-parity based
`mis = (g_wbase + r*row_bytes + 2u*(sb & 1u)) & 3u` (`spec:123-126`) is correct for canonical rows because `98 mod 4 = 2` and `row_bytes` is 4-aligned; `sb` is the 256-value superblock index. Do not substitute the 64/128-K record index, or mis will be wrong for records 2 and 3.

### M7. Plan A `ib64 = ib & 1u` is necessary but the aux/qq offsets must use the local group
Current `stage()` uses global `ib = kb & 7u` to index `4*ib` into the 98 B superblock (`gemm_mmq.comp:275,290,301`). For a 2-group record, aux/qs offsets must use `ib64 = ib & 1u` (spec §2.1 item 3) or the second group reads beyond the 26/28 B record.

## MINOR

### N1. Plan A barrier transition count
Spec says mean barriers/step rises `1.25 → 1.75` (`spec:83-85`). For 8 blocks per 256-value superblock, the transition occurs once per 8 blocks (at block 7), i.e. 1 commit per 8 blocks, not per 2. With 64-value records the commit occurs once per 2 blocks, so the commit rate is 4× higher than the 98 B path, not the stated +0.5/step. Recompute the barrier cost before adopting.

### N2. RPS / LDS private arrays
`rpre[RPS]` with `RPS=4` (`spec:80`; `gemm_mmq.comp:117-118`) is a per-thread private array (16 B/thread), not LDS. It does not affect the 19,456 B LDS figure but does raise VGPR/private pressure; keep in the shaderstats gate.

### N3. Replay-key / arm-bit headroom
Bits 0..10 are assigned (`engine.rs:655-670`); bits 11..15 are free. Spec correctly avoids a new replay bit by keeping `RAWCS` env-static, but any future per-visit toggle must take bit 11, not reuse 10.

### N4. Dense TK=32 default-off
Keep 64 as the control and gate 32 with `CHERRY_DENSE_TK32=1` exactly; do not flip the default until the quiet-card A/B passes (`spec:245-249`).

## Summary
Plan A's occupancy arithmetic (19,456 B, 3 WGs/CU) is sound, but its stage-decode mapping is not bit-exact as written: fixed `q0=2u` / `18+4*ib64` / `2+8*ib64` offsets ignore canonical misalignment (`mis ∈ {0,2}`) and SOA plane geometry. Fix B1-B3 before any correctness gate. Dense TK=32 is mechanically sound (bit-exact per-32 flushes) but needs the host divisibility guard (B4) and a replay-key-aware rollout. Plan B/C fallbacks are internally consistent.