# Deep Roofline Brainstorm: IQ3_XXS on gfx1030 (RDNA2) — read-only audit

Scope: cherry core shaders `dq.glsl`, `dq16.glsl`, `gemm2.comp`, `mmv6.comp`, `mmv7.comp` + `kernel-kb/hardware/gfx1030/*`. No GPU/cargo/git; no repo files touched.

## 1. Prefill IQ3_XXS dequant (`dq16.glsl` + `gemm2.comp` lines 39-76, RAW path)

Current IQ3 `_else` branch in `dq16r` (gemm2.comp:76-84):
- `aux = rb32(...)` (2 `rb16` -> 2 word loads + shifts)
- `db = d*(0.5+float(aux>>28))*0.5`
- two `dq_grid8(WT[qq&255], WT[qq>>8], WT[KS+((aux>>(7*l))&127)], db, w, ...)`

`dq_grid8` (dq16.glsl:30-35) per 8 weights:
- 2 `WT` u32 loads (each packs 4 grid bytes) + 1 `WT[KS+...]` u32 sign word
- 8 byte extracts (`>> (8*(j&3)) & 255`)
- 8 `uint->float`
- 8 `db * float(b)`
- 8 sign conditional negations

Per 16-weight half: ~2 aux unpacks + 4 `WT` grid words + 2 sign words + 16 byte extracts + 16 uint->float + 16 multiplies + 16 sign ops. The `float16_t(w[j])` conversion at gemm2.comp:200/213 then adds 16 f32->f16 per 16 weights.

### Can WT be staged as f16vec2/uvec2/int8 so dq_grid8 emits f16vec4 directly?
- WT is `shared uint WT[DQ16_GRID+128]` (384 u32 for IQ3). Grid values are bytes 0..255; `float(b)` is exact in f32 and f16, and db is per 32-weight group, so storing the *grid magnitude* as float (or f16) at staging is bit-safe for the magnitude. The sign word and db stay separate.
- A clean win: stage the grid table as `shared float WGrid[4*DQ16_GRID]` (1024 floats = 4 KB) in `dq16_tables`, converting each packed byte to float once per workgroup. Rewrite `dq_grid8` to read `WGrid[lo*4 + j]` / `WGrid[hi*4 + j]` directly. This removes 16 byte-extract + 16 uint->float ops per 16-weight block (32 ALU ops/block) and makes the table access a simple indexed float load. Memory grows 4x but still small vs. the 256-thread workgroup budget.
- Staging as `f16`/`f16vec4` instead would only help if the downstream accumulator stayed f16; but the multiply by `db` (f32) and the `Wt` (f32) store promote back to f32, so f16 storage saves nothing extra and risks the RADV truncation caveat (`packhalf_rounding.md`). Keep float.
- `uvec2`/byte-packed does not help: WT is already byte-packed into u32; the cost is the extract, not the pack. `int8`/`uint8` shared arrays are not a native win on this GLSL path and would still need promotion.

### LDS bank conflicts / integer ops
- `WT[qq & 255]` / `WT[qq >> 8]` are data-dependent random indices into a 256-entry table; with 64 lanes/wave and 32 banks, expect ~2-way conflicts on average. Not dominant vs. the ALU extract cost above.
- `RW[r * RWW + ...]` with `RWW` forced odd (`((SBB+2+3)/4)|1`) is already the bank-conflict mitigation; IQ3 SBB=98 -> RWW=25 (odd). Keep it. `rb8/rb16/rb32` do redundant shift/mask (`rb32` calls `rb16` twice); could fold to one u32 load when the field is 4-aligned, but fields are byte-offset and misalignment varies (rmis), so the funnel-shift path is required for correctness. Minor; not top-ranked.
- `rb8`/`rb16` extract from a single shared word with `o & 3` / `o & 2`; the cost is small next to the WT extract loop.

### Quantified ALU reduction per 16-weight block (IQ3, float-table rewrite)
- Before: 16 byte extracts + 16 uint->float + 16 mul + 16 sign + 16 f32->f16 at store = 80 ops.
- After (float table + keep sign as u32, fused sign via multiply by +/-1.0 from a parallel float sign table): ~16 mul + 16 sign-mul + 16 f32->f16 = 48 ops. **~32 ALU ops/block removed (40%)**, plus the table loads become cheaper indexed float loads. If the f16 tile store is also skipped when `F16_MOE==0` (dense path already skips via 1x1 sizing), no conversion cost on the dense path at all.

## 2. Decode n=1 / n=4 bandwidth (`mmv6.comp`, `mmv7.comp`, RX 6900 XT, 507 GB/s)

Numbers from `membw_and_matvec_baseline.md`:
- DRAM streaming peak: 507.1 GB/s (dword loads). Large mat-vecs reach ~490 GB/s.
- IQ3_XXS block size: 98 bytes / 256 weights = 3.0625 bits/weight. 5.5B active params => ~2.10 GB/step. At 507 GB/s the *weight-streaming* floor is ~4.1 ms; observed 13.3 ms is ~158 GB/s effective (31% of peak). So the gap is not DRAM bandwidth alone.

Likely causes, ranked by evidence:
- **LUT latency dominates.** `mmv6` IQ3 path calls `TB(...)` (codebook) 4x/group via `group_dot`; with `TLDS=0` (default) `TB` reads `U32(p.tabs)` from global memory through the cache. The knock-out data in the kb (`loads only 120-132 GB/s; no codebook lookups +0-1%`) shows codebook lookups are *not* the bandwidth limit but they add latency; on a latency-bound LUT-heavy path they serialize. `TLDS=1` (stage the 256+128 word table in LDS once per workgroup) should remove global LUT latency and is the cheapest decode win. [INFERENCE: not measured on this card for IQ3 specifically.]
- **Occupancy / wave count.** Default `WAVES=1`, WGS=64, 8 lanes/row. With G=72 groups, each wave does 9 iterations of 8 lanes; low VGPR pressure but only 1 wave/SIMD. Raising `WAVES` (2-4) gives the scheduler something to hide LUT latency behind, at the cost of LDS for x-staging. The kb notes mmv7 uses WAVES=4 and is the adopted batched default.
- **lm_head is 2.6 ms (~20% of 13.3 ms).** `output.weight` is Q5_K, 316 MB; mmv6 w4 reaches 491.8 GB/s on it, so a 316 MB read should be ~0.64 ms, not 2.6 ms. The extra ~2 ms is dispatch/occupancy/launch overhead or a non-optimal variant selection for the head shape. Fixing head dispatch (dedicated small-k path / larger WAVES / TLDS) is a concrete, measurable win.
- **Uncoalesced superblock reads.** IQ3 superblocks are 98 bytes (not 128); `u32h`/`ld8` funnel shifts handle misalignment. Weight reads are per-lane (each lane owns a group), so coalescing across the 8 lanes of a row is partial. Not the primary gap given the 490 GB/s large-tensor ceiling, but padding/staging could help.
- **mmv7 (n=4) is already the adopted batched path** (`mmv7-batched-decode-cherry`); its IQ3 path uses `dq16` (device, not staged) and stages x in padded LDS (`XC[NB*136]`). For n=4 the same LUT-latency and occupancy considerations apply; mmv7 stages activations, not weights, so the weight LUT is still global unless TLDS is set.

## 3. Top 3 ranked wins (decode + prefill, IQ3_XXS, gfx1030)

1. **Decode: stage the IQ3 codebook in LDS (`TLDS=1`) + raise `WAVES` for latency hiding.** Removes global LUT latency from the hottest decode path; measurable via `bench-mmv` GB/s and per-token ms. Expected to move effective decode bandwidth from ~158 GB/s toward the 400+ GB/s ceiling for the IQ3 tensors. (Decode, #1)
2. **Decode: fix lm_head dispatch (2.6 ms -> ~0.7 ms).** Dedicated path for the 316 MB Q5_K head (WAVES/variant tuning); ~2 ms/token directly, ~15% of total decode time. (Decode, #2)
3. **Prefill: convert the IQ3 grid table WT from packed u32 bytes to float in `dq16_tables` and rewrite `dq_grid8` to indexed float loads.** Removes ~32 ALU ops per 16-weight block (byte extract + uint->float) in the prefill dequant, which becomes the #1 ALU bottleneck once `v_pk_fmac_f16` lands. (Prefill, #3)

### Verification limits
- No measurements were run (strict zero-GPU). Bandwidth ceilings and latencies are from `kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md` and the kb records; the TLDS/WAVES and lm_head wins are [INFERENCE] pending a `bench-mmv` / `forward` re-measure. Bit-exactness of the float-table rewrite follows from exactness of `float(byte)` for 0..255.
