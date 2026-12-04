# gemm_mmq_gu_q8 — why RAW=0 loses, and a block-major SoA (BSOA) that deletes the RW[128][25] round-trip

Follow-up to `research_gu_q8_isa_microprofile.md` (same card, same dispatch shape, same harness extended).
Question: (1) why is RAW=0 +33 % slower than RAW=1, (2) can the `RW[128][25]` LDS double-staging be removed
via a coalesced register/subgroup-shuffle load or a better SoA packing, and what does it buy in ms?

**Answer in one line.** RAW=0 loses because its per-row loads are uncoalesced (one 128-B line per lane,
32 lines per warp instruction) and are not prefetched — not because of scalar loads or duplicate reads as
such. A new *block-major* SoA layout (qs/aux indexed `[sb][ib][half][row]`, `[sb][ib][row]`) makes every
weight read a coalesced 128-B wavefront, needs no LDS transpose and no shuffles, and with the same
load-a-step-ahead structure RAW=1 uses lands at **2.278 ms / dispatch at RN=8 vs 2.978 ms shipped RN=8 and
4.898 ms shipped RN=4** — bit-identical output, 128 VGPR, 0 spills, LDS 21,504 B (3 WGs/CU).

- Card: AMD Radeon RX 6900 XT (RADV NAVI21), 80 CU, gfx1030, wave32 forced.
- Mesa 26.0.8-1ubuntu0.3, RADV/ACO; glslc (glslang 11:16.2.0), `-O --target-env=vulkan1.3`.
- Artifacts, all in `/tmp/guprobe/`: `vkbench4.c` (harness: `--layout 0|1|2`, `--soa`, `--raw`, `--rn`,
  `--cap`, `--zerow`, bit-exact y hash), `gu_test.spv` (stock shader), `gu_bsoa_plain.spv` (BSOA, no
  prefetch), `gu_bsoa_pf.spv` (2-barrier prefetch), `gu_bsoa_pf1.spv` (1 barrier/step), `gu_bsoa_pf2.spv`
  (`+` x prefetch), `gu_bsoa_floor.spv` (dot-floor knockout), `gu_bsoa.comp`, `gu_bsoa_pf1.comp`,
  `gu_bsoa_pf2.comp`.
- Reproduce a number, e.g. the shipped baseline:
  `cd /tmp/guprobe && ./vkbench4 --spv gu_test.spv --reps 5 --grid 18,0,1 --cap 64 --ntok 2048 --zerow`
  and the winner:
  `./vkbench4 --spv gu_bsoa_pf2.spv --reps 5 --grid 18,0,1 --cap 128 --ntok 2048 --layout 2 --raw 0 --soa 2 --rn 8 --zerow`.

The baseline check: this harness reproduces the prior profile exactly — 4.898 ms (RN=4, cap 64) and
2.978 ms (RN=8, cap 128) per 2048-token dispatch with zero weights, i.e. the 4.88 / 2.95 ms of the first
report. All tables below are from this one harness; every comparison is a same-data pair.

## 1. What RAW=0 actually executes per 32-K step (source + ISA)

`stage()` runs for every row `r = tid & 127`, with two threads per row (`h = tid/128`). For FMT=9, RAW=0,
canonical bytes, each thread issues **5 global loads per 32-K step**:

| read | source | instr | lane stride across a warp |
|---|---|---|---|
| `d = f16_at(blk)` | per thread, per step (re-read 8×/superblock) | 1× `global_load_ushort` | 882 B |
| `aux = b32h(blk+66+4*ib)` | per thread, **duplicated** for h=0 and h=1 | 2× `global_load_short_d16` (+ `_hi`) | 882 B |
| `qq = b16(blk+2+8*ib+2*l)`, 2 per thread | disjoint halves | 2× `global_load_short_d16` | 882 B |

Per superblock that is 40 loads/row (2 threads × 5 × 8 steps), i.e. 360 loads/thread over K=2304. ISA
confirms the mix (`isa_canon_raw0.txt`: 12×`short_d16`, 4×`short_d16_hi`, 4×`ushort`, 38×`dword`; the
dwords are XQ/WT/epilogue, not the weight decode).

RAW=1 instead runs `raw_load()` **once per 256-K superblock**: `RPS = ceil(128*25/256) = 13` coalesced
dword loads per thread (117 per K), then 13 LDS stores (`ds_write2st64_b32`/`ds_write_b32`), one `RMIS`
store, and the decode reads the superblock back out of LDS (`rb16`/`rb32`, `ds_read_b32`). Its `rpre[13]`
register file also serves as the one-step-ahead prefetch (issued at `(k0&255)==0`, consumed at 224 while
the dots run).

The decisive difference is not instruction count, it is **transactions per instruction**:

- Rows are 882 B apart; a warp's 32 lanes touch **32 distinct 128-B lines for every load instruction**
  (one lane = one line, 2–4 useful bytes per line). ~514 M L1 wavefronts per dispatch by arithmetic
  [INFERENCE: 44,640 warps × 360 instr × 32].
- RAW=1's `idx = tid + 256*s2` makes consecutive lanes consecutive dwords of one row: each warp
  instruction is ~1 line (2 at row boundaries) — ~5–8 M wavefronts [INFERENCE].
- RAW=0 also duplicates `d` (2 B) and `aux` (4 B) across the two threads of a row: 20 B requested per row
  per step for 12 B unique (1.67×), plus one global latency exposure per step because the load feeds the
  decode immediately.

## 2. Measured decomposition of the +33 %

Chunk 1024, RN=4, zero weights — exact reproduction of the prior pair:

| variant @1024, RN=4 | ms | vs RAW=1 |
|---|---|---|
| RAW=1 canonical (shipped) | 2.792 | — |
| RAW=0 canonical | 3.697 | **+32.4 %** |
| BSOA pf2 (candidate) | 2.194 | −21.4 % |

At 2048 tokens the same RAW=0 pair is +15.8 % (RN=4: 5.670 vs 4.898) and **+28.1 %** (RN=8: 3.815 vs
2.978) — RAW=0 degrades as occupancy falls from 4 WGs/CU (LDS 16,384) to 3 (LDS 20,992) at RN=8, which is
the signature of exposed load latency, not bandwidth. All other numbers in this section are @2048, zero
weights, RN=4 unless stated.

**Attribution [measured pairs, not inference]:**

| lever | isolation | RN=4 @2048 | RN=8 @2048 |
|---|---|---|---|
| coalescing alone, identical 3-load decode (`SOA=3` row-strided → BSOA plain; only addresses differ) | 4.929 → 4.419 | **0.51 ms** | 3.088 → 2.722 = **0.37 ms** |
| scalar/short/duplicate/alignment (canonical 5×u16 on 2-mod-4 rows → `SOA=3` 3×dword on 4-aligned rows) | 5.670 → 4.929 | **0.74 ms** | 3.815 → 3.088 = **0.73 ms** |
| latency exposure (BSOA plain → one-step-ahead register prefetch, pf1) | 4.419 → 4.054 | **0.37 ms** | 2.722 → 2.398 = **0.32 ms** |
| XQ prefetch on top (pf1 → pf2) | 4.054 → 3.990 | 0.06 ms | 2.398 → 2.278 = **0.12 ms** |

Coalescing is the largest single term and the only one that removes transactions rather than just
instructions; the scalar/duplicate/alignment bundle is second. The existing LDS round-trip (RAW=1) is
cheaper than that whole bundle, which is why RAW=0 was +33 %.

## 3. Why the existing SoA does not fix it

`engine/src/model.rs::soa_layout` / `repack_expert` for fmt 9:

```
d  = rows*sb*2                       (plane 0)
A  = align32(d), 96 B per (row, sb): qs[64] | aux[32]
total = canonical 98 B per record    (expert_bytes preserved exactly)
```

It is still **row-major per superblock**: lane `r` reads `A + row*96 + 8*ib + 4*h`, so consecutive lanes
are 96 B apart — the same 32-lines-per-wavefront pattern as canonical. Measured, RAW=0 on it:

| | RN=4 @2048 | RN=8 @2048 |
|---|---|---|
| canonical RAW=1 | 4.898 | 2.978 |
| existing SoA RAW=0 (`SOA=1`) | 4.983 (+1.7 %) | 3.142 (+5.5 %) |
| existing SoA RAW=1 (`SOA=1`, what `engine.rs` forces today) | 6.549 (**+33.7 %**) | 4.157 (**+39.6 %**) |
| row-major SoA with dword qs+aux (`SOA=3`, prototype isolation only) | 4.929 (+0.6 %) | 3.088 (+3.7 %) |

`gemm_moe()` sets `raw = soa.is_some() || …`: **every SoA gate_up is currently pushed through RAW=1**, and
the prefill cost of that has never been measured — it is +34…40 %. (Decode-side SoA has its own numbers;
this is the prefill tile.) So "RAW=0 on the existing SoA" saves nothing, and "tighter RAW=1" cannot help
either: shrinking the staging window below 256 K K-values makes the gather strided again (per 32-K block a
row contributes only 8 B qs + 4 B aux at a 882-B stride), which is exactly RAW=0. RAW=1 is coalesced *only
because* it drags whole 98-B records through one contiguous index space.

## 4. BSOA: block-major IQ3_XXS planes (the candidate)

Same total bytes, same `expert_bytes` (required: it is also the split-K partial stride), no new push
fields — only a layout tag (the prototype uses `SOA=2`).

```
rows = 2*M (2304), sb = K/256 (9)          expert_bytes = 98*rows*sb = 2,032,128 (unchanged)
d    plane  @ 0            : [row][sb]                        2 B       41,472 B
qs   plane  @ soa_a=41,472 : [sb][ib][half][row]  dword       64 B/row/sb   1,327,104 B
aux  plane  @ soa_b=1,368,576 : [sb][ib][row]     dword       32 B/row/sb     663,552 B
```

Packing from a canonical record `p = row*882 + sb*98`:

```
sbn = K/256 (9)
d  : d_plane[row*sbn + s]              = p[0..2]   (existing SoA d plane, unchanged)
qs : qs[((sb*8+ib)*2 + half)*rows + row] = p[2 + 8*ib + half*4 .. +4]      (half = lane h)
aux: aux[(sb*8+ib)*rows + row]           = p[66 + 4*ib .. +4]
```

Decode (identical math to the shipped IQ3 branch, `qd` holds the two `qq` u16s):

```glsl
uint ib = kb & 7u, sb = kb >> 3u, rows = 2u * p.M, bi = sb * 8u + ib;
uint qd  = U32(g_wbase + p.soa_a + uint64_t((bi*2u + h)*rows + wrow)*4ul).v[0];  // 4 grid bytes
uint aux = U32(g_wbase + p.soa_b + uint64_t(bi*rows + wrow)*4ul).v[0];           // duplicated by h
float d  = f16_at(g_wbase + uint64_t(wrow*(p.K>>8u) + sb)*2u);                   // 2 B, 2-B lanes
uint si0 = (aux >> (7u*2u*h)) & 127u, si1 = (aux >> (7u*(2u*h+1u))) & 127u;
wp[0] = apply_sign_mask4(WT[qd & 255u],           SM[2u*si0]);
wp[1] = apply_sign_mask4(WT[(qd >> 8u) & 255u],   SM[2u*si0 + 1u]);
wp[2] = apply_sign_mask4(WT[(qd >> 16u) & 255u],  SM[2u*si1]);
wp[3] = apply_sign_mask4(WT[qd >> 24u],           SM[2u*si1 + 1u]);
wsc = d * (0.5 + float(aux >> 28u)) * 0.5;
```

Every lane reads 4 B at `row*4` (qs and aux) or 2 B at `row*2` (d): **one 128-B wavefront per warp
instruction**, and the consumer's row index *is* the coalescing index — no transpose, no shuffle.

**Subgroup-shuffle alternative: dead end.** A row's 25 canonical words sit in consecutive lanes, but the
consumer needs a *different word count per row* held in a *different register slot per lane* (row varies
per lane), i.e. dynamic register indexing on the source side. GLSL cannot express that; ACO spills the
array to scratch — the same failure mode recorded in the kernel itself (`dots_jg` comment: dynamically
indexed `g_acc` spilled and cost 1.6–2× on RN=8). LDS is the only legal transpose, and that is `RW`.
BSOA sidesteps the transpose instead of accelerating it.

### 4.1 Prefetch structure (this is what recovers the RAW=1 latency hiding)

Plain BSOA (like the shipped RAW=0 loop) still loads the tile it decodes, in the same step, so the global
latency is exposed. `pf0` moved the loads before the dots and the decode after them, but that costs a second
barrier per step (2.722 → 2.475 at RN8). `pf1` keeps one barrier per step: the decode of step `k0+TK` runs
first from registers loaded during the previous iteration, then `k0+2TK`'s load is issued to overlap the
dot phase, then the dots, then the barrier.

```glsl
barrier();                                    // publish WT
// prologue: decode kb from direct loads, prefetch kb+TK (weights + XQ) into registers
bsoa_load(kb, q0,a0,d0); bsoa_decode_w(0u, q0,a0,d0); xpre_commit(0u, …);
if (kb+TK < end) { bsoa_load(kb+TK, qd,aux,dd); xpre_load(kb+TK, …); }
barrier();
for (k0 = kb; k0 < end; k0 += TK) {
    b = ((k0-kb)/TK) & 1u; nb = b ^ 1u;
    if (k0+TK   < end) { bsoa_decode_w(nb, qd,aux,dd); xpre_commit(nb, …); }  // → Wi/Ws/Xi
    if (k0+2*TK < end) { bsoa_load(k0+2*TK, qd,aux,dd); xpre_load(k0+2*TK, …); } // overlaps dots
    if (KO != 2u && (WSKIP == 0u || wave_tok0 < g_n_tok)) dots(b);
    barrier();                                  // publish nb / retire b
}
```

`pf2` additionally prefetches the XQ words (`u32[0],u32[1]` + f32 `d` per 64-token pass) with the same
one-step lead. Warm-up (`kb`) is decoded from direct loads; only the steady state is prefetched.

## 5. Measured results (zero weights, chunk 2048 = 310/182 items, best of 5 runs × 5 reps)

| variant | RN=4 ms | RN=8 ms | vs shipped RN=4 | vs shipped RN=8 | VGPR / spills / LDS |
|---|---|---|---|---|---|
| **shipped** canonical RAW=1 | **4.898** | **2.978** | — | — | 128 / 0 / 29,696 (RN4), 25,600 (RN8) |
| canonical RAW=0 | 5.670 | 3.815 | +15.8 % | +28.1 % | 128 / 0 / 16,384 |
| existing SoA RAW=0 | 4.983 | 3.142 | +1.7 % | +5.5 % | 128 / 0 / 16,384 |
| existing SoA RAW=1 | 6.549 | 4.157 | +33.7 % | +39.6 % | — |
| SOA=3 row-major, dword qs+aux | 4.929 | 3.088 | +0.6 % | +3.7 % | 128 / 0 / 16,384 |
| BSOA plain (no prefetch) | 4.419 | 2.722 | −9.8 % | −8.6 % | 128 / 0 / 16,384 (RN4) · 21,504 (RN8) |
| BSOA pf0 (2 barriers/step) | 4.231 | 2.475 | −13.6 % | −16.9 % | same |
| **BSOA pf1** (1 barrier/step) | **4.054** | **2.398** | **−17.2 %** | **−19.5 %** | same |
| **BSOA pf2** (+XQ prefetch) | **3.990** | **2.278** | **−18.5 %** | **−23.5 %** | same |
| dot-floor knockout (staging removed) | 3.523 | 1.908 | −28.1 % | −35.9 % | — |

At chunk 1024: shipped 2.792 (RN4) / 2.347 (RN8); BSOA pf2 **2.194 (−21.4 %)** / **1.915 (−18.4 %)**.
RN=8 at chunk 1024 wastes half the 128 columns (mean 64 pairs/expert) and still wins; at chunk 2048 it is
the full-tile case.

`pf2` RN=8 stats (cold cache, `RADV_DEBUG=shaderstats`): **VGPR 128 (pre-sched 110), 0 VGPR/SGPR spills,
ScratchSize 0, LDS 21,504 B → 3 WGs/CU, code 11,104 B, 1,998 static instructions** vs 3,022 for the shipped
RN=8 tile (17,044 B). RN=4: LDS 16,384 → 4 WGs/CU, 10,452 B, 1,889 instr, 106 pre-sched VGPR. The 4 WGs/CU
at RN=4 and 3 at RN=8 are LDS-limited; VGPRs never cap.

### 5.1 Bit-exactness (not just timing)

`vkbench4` fills all 128 experts' 2,032,128 B with a deterministic splitmix64 stream (finite IQ3 scales,
nonzero codebook), a deterministic XQ stream, and compares the full `y` buffer of two runs by FNV-1a-64:

| shape | shipped RAW=1 hash | BSOA pf2 hash |
|---|---|---|
| 2048 tok, RN=4, cap 64 | `cd80cfcfe4a4be00` | `cd80cfcfe4a4be00` |
| 2048 tok, RN=8, cap 128 | `a50a36fb5c867122` | `a50a36fb5c867122` |
| 1024 tok, RN=4 | `223f7cb001204fb5` | `223f7cb001204fb5` |
| 1024 tok, RN=8 | `011881b4340a6d67` | `011881b4340a6d67` |

Negative control (512 tok): feeding canonical bytes to the `SOA=2` reader changes the hash
(`f76c027c…` → `6599bc09…`), so the test is sensitive to addressing/layout errors. The repack is a pure byte permutation and both layouts sum to
`expert_bytes` exactly (asserted by the harness).

## 6. Projection to the 659 ms

Prior mapping: 4.88 ms isolated ↔ 6.86 ms real per dispatch (1.406× system factor), 96 dispatches.

| change | isolated ms | ×1.406 | GU total (96) | saved vs 659 ms |
|---|---|---|---|---|
| RN=8 alone (already proposed) | 2.978 | 4.19 | 402 ms | −257 ms |
| **BSOA pf2 on RN=8** | **2.278** | **3.20** | **307 ms** | **−352 ms (−53 %)** |
| BSOA pf2 on RN=4 (no epilogue work needed) | 3.990 | 5.61 | 539 ms | −120 ms |

The BSOA-only delta on top of RN=8: 0.700 isolated ms × 1.406 × 96 ≈ **94 ms** (≈5 % of the 1.86 s prefill).
The remaining 0.37 ms above the dot floor (1.908 ms RN=8) is staging that no longer hides; the next
lever is the dot/LDS operand side, not weights.

## 7. Integration notes (repo is read-only here; no changes made)

1. `engine/src/model.rs`: add the block-major repack as a new layout. It satisfies the existing invariant
   (`total == canonical`), so `soa_plan`'s check still holds; `Soa{a,b}` already has the two offsets.
   Needs a discriminator: either a third SOA value (prototype: `SOA=2`; `soa_flag()` becomes an enum) or a
   new specialization constant. No push-layout change (words 25/26).
2. `engine/src/engine.rs::gemm_moe`: the `raw = soa.is_some() || …` rule must not force RAW=1 for the new
   layout — BSOA is a RAW=0 path by construction.
3. The prefill shader gets the `SOA==2` decode branch + the pf2 loop. `BUF` stays 2 (RAW=0), no `RW`/`RMIS`
   declarations needed for this path (the arrays are sized `RAW != 0` today, so they simply disappear —
   that is where the 12.8 KB comes from).
4. **Layout conflict with decode.** `mmv6`/`mmv6_moe_dedup` read the row-major SoA planes
   (`ridx*sbn*96`); BSOA scatters one row's 96 B across 16 dwords in 16 different lines, which is worse for
   GEMV. Options: (a) keep both layouts (+`gate_up` = 260 MB VRAM), (b) prefill-only pack when the workload
   is prefill-bound, (c) teach mmv6 BSOA and measure decode (not attempted). Do not silently switch the
   existing SoA consumers.
5. RN=8 still needs the epilogue half-extension (`g_acc[..][4..7]` for tokens 64..127) and
   `p.items` cap 128 from `moe_route`; the timing here uses the current 64-token-only epilogue, which
   under-counts by <1 % (prior report).
6. Scope of the prototype: FMT=9, MOE=1, KS=1, XQ=1, RAW=0. Dense/split-K and IQ2 formats untouched.
   Selftest must compare BSOA vs canonical over counts spanning >64 tokens and both item caps.

## 8. Caveats

- Weights/x synthetic. Prior aliasing/X-hot controls changed ≤2 %, and zero-weight vs random-weight
  baselines differ 2.2 % (4.898 vs 5.008) at identical instruction paths, so timing is effectively
  data-independent; all deltas quoted are same-data pairs.
- `best_ms` is best-of-5, 5 runs, spread ≤3 %; the 4.88 baseline reproduces within 0.1 % (4.896–4.898),
  the RN=8 2.95 baseline within 0.8 % (2.955–2.978). Deltas against RN=8 use the 2.978 run of the same matrix.
- The L1-wavefront counts in §1 are arithmetic [INFERENCE]; the measured isolation pairs in §2 are the
  evidence.
- BSOA improves the *weight* stage only; the dot floor (1.908 ms RN=8) is now the wall. Further GU gains
  need the dot/LDS operand side (RN/TN geometry, LDS read width, or 4 WGs/CU at RN=8, which needs LDS
  ≤16,384 B and is blocked by the 8 KB `Wi` + 8 KB `Xi` double buffers).
