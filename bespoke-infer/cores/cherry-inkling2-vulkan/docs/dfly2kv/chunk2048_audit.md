# NMAX 1024 -> 2048: feasibility & VRAM audit (cherry-inkling2-vulkan, RX 6900 XT)

Read-only audit of `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs` (5585 lines),
shaders, and `src/serve.rs`. No repo file or running service touched.

**Verdict: GO.** The bump needs 6 coupled edits (~50 lines of real change) and costs
**+575 MiB VRAM** (deploy config, PART_BYTES unchanged) / **+767 MiB** (with the recommended
PART_BYTES raise). With `--ram-kv` (pool in host RAM) the free headroom is >3 GiB, so it fits
with ~3 GiB margin. Without `--ram-kv` the engine self-finances: the KV pool auto-shrinks by
~210-280 pages (1337 -> ~1100, still above the draft floor of 1024). Two real risks gate
adoption: the **10 s amdgpu compute-ring TDR** (attn_pf, kb 2026-11-28 record) and **MoE tile
widths** (premise correction below).

---

## 0. Premise correction: the win does NOT come free from NMAX

tokens/expert-item is **fixed at compile/push time**, not derived from NMAX:
`MOE_TN_GU = MOE_TN_DN = 64` (engine.rs:259-260) are pushed as the item caps into `moe_route`
(engine.rs:1775-1791 -> `moe_route.comp`, which splits each expert's list into `count <= cap`
items). At NMAX=1024 the mean expert load is 1024*8/128 = 64 pairs, so items/expert ~ 1.5
(Poisson tail). Raising NMAX to 2048 **without** raising the caps gives 128 pairs/expert split
into ~3 items of 64 -> the same weight bytes per token, just fewer, fatter GEMM waves. The
claimed halving of IQ3/NVFP4 weight reads + dequant needs **item width 128** as well:

| path | gate | tn=128 support |
|---|---|---|
| gemm_mmq v5 (live: `CHERRY_MMQ=1`) | `mmq = mmq_on(fmt) && (tn == 64 \|\| tn == 128) && tx == 16` (engine.rs:1818) | yes, RN = tn/16 = 8; LDS 21 KiB (gemm_mmq.comp:21-27, 128x128 tile); the `AUX_DN=128,16,32` one-tile-per-run arm already exists |
| gemm2 dense contract (`CHERRY_MMQ` unset), gate_up (tx=16) | RN spec is 4 or 8 (gemm2.comp:20) | TN=RN*TY=8*16=128 works (Xt LDS 8 KiB, ~30 KiB total with IQ3 RAW staging -> 2 WG/CU) |
| gemm2 down (tx=32, TY=8) | RN <= 8 -> TN <= 64 | **cannot** do 128 tokens. Keep cap 64 on this fallback or retune to tx=16 (128-row tile) |

`moe_gu_a256` (engine.rs:186) self-disables at tn!=64 - it is opt-in (`CHERRY_A256=1`) and the
live deploy does not set it, so nothing is lost there.
Weight loads/token ~ `(1 + P(c>tn))/tn` -> tn 64->128 halves them (E items/expert stays ~1.5
either way, but each item carries 2x tokens).

Concrete tile edit: change `MOE_TN_GU` to 128 (both paths support it), and make the **down**
cap path-aware: `moe_dn()` (engine.rs:272) already forks on `mmq_active()` -> default
`(128, 16, 32)` when MMQ is on, keep `(64, 32, 16)` for the gemm2 fallback. One WG in
`moe_route.comp` builds both lists (np = 16384 atomics over 1024 threads + serial item build
<= 384 items - trivially cheap at 1 WG).

---

## 1. Exact code changes

1. **engine.rs:256** `pub const NMAX: usize = 1024;` -> `2048`.
2. **engine.rs:259** `MOE_TN_GU: 64 -> 128`; **engine.rs:272** `moe_dn()` mmq default
   `(64,16,32) -> (128,16,32)` (keep `(MOE_TN_DN, MOE_DN.0, MOE_DN.1) = (64,32,16)` as the
   non-MMQ fallback, see §0). Keep the `AUX_GU`/`AUX_DN` A/B arms.
3. **engine.rs:548-560 (KVarN tail)**: default `cfg.tail = 1280` -> `2304`, comment update.
   The invariant is `tail_cap - 128 >= 127 + NMAX + seal_lag(256)` (max_lag at 560). With
   tail=1280 and NMAX=2048 `max_lag` saturates to **0 and silently drops seal-lag protection**
   (the L-020a3 drift bug class). tail=2304: ring = 2304+144 -> 2560, max_lag = 2560-127-2048 =
   385 >= 256, slack 128 preserved. **Live recipe is all-KVarN (kvarn6/5/4) -> this edit is
   mandatory, not optional.**
4. **engine.rs:319** `ATTN_PF_SPLIT_FROM = 49152 -> 24576` (+ comment). L-022 tuned the split
   threshold so one attn_pf dispatch stays inside the 10 s ring timeout; the per-dispatch budget
   is rows x keys, so 2048 rows halves the key threshold. Worst unsplit dispatch becomes
   2048 x 24575 = 50.3M row-key units = exactly today's proven-safe 1024 x 49151. (Irrelevant
   on cherry's KVarN recipe, which always splits - see #5; it matters for balanced/k8v6 boxes.)
5. **engine.rs:310 `PART_BYTES = 64 MiB`** - decision point for KVarN prefill (live recipe):
   `attn_chunk` caps chunks by `PART_BYTES/(n*8*392*4)`: nch_max 5 at n=1024, **2** at n=2048.
   A 2048-row chunk at a 32k frontier then runs 2048 x 17408 = 35.6M row-key units/dispatch vs
   the 7.3M proven-clean today (KVarN 512 x 13568 at 131k; L-022 record) - a 4.9x TDR exposure
   jump. **Recommend `PART_BYTES = 256 MiB` (+192 MiB)**: nch_max = 10, worst shallow dispatch
   back to ~7.3M units, deep `--chunk 2048` offline capped at 27.3M (still use --chunk 512 past
   32k, as serve's DEEP_PF rule does). Ship only behind the TDR gate (§4). Note: any (ck,nch)
   change reorders the attn_merge partials -> logits shift vs today exactly like a chunk-size
   change does (accepted precedent: L-022 acceptance used KL/needle gates, not bit-equality,
   across chunkings).
6. **serve.rs:271** warmup buckets `[1024, 512, ...] -> [2048, 1024, 512, ...]` (prebuild the
   2048-row command-buffer bucket; `nb = next_power_of_two().min(NMAX)` at engine.rs:2355/3570
   creates it lazily otherwise - first big prompt would stall). Update the L-022 comment block
   at serve.rs:41-44 (it says "a 1024-row chunk").
7. **main.rs:243** help text "passes are capped at 1024 rows" -> 2048. `seg.chunks(NMAX)`
   (main.rs:1019) and all serve caps (`.min(NMAX)`, `fits`, `kv.reserve(NMAX+8)`,
   `pf_cap`, `PF_CHUNKS*NMAX` budget) auto-scale; no logic change. Scheduling note: with
   PF_CHUNKS=4 the no-decode per-tick budget doubles to 8192 tokens - halve PF_CHUNKS to 2 if
   tick-interleave latency regresses (it is a policy knob, not correctness).

No change needed (verified):

- **pitems/pitems2/plist/ids/rw/gu/act/xq/gsplit formulas** (engine.rs:1110, 1151-1158) - all
  expressed in NMAX/np, and the worst-case item bound holds: `128 + 16384/64 = 384` items <=
  allocated cap `128 + NMAX*8/32 = 640` (cap-64 fallback path); with tn=128: 256. Indirect
  dispatch y = ni <= 384 << 65535.
- **xq**: formula max = `NMAX*8*(ff/32)*40` = 22.5 MiB @2048 = exactly the MoE down
  `x_quant` need (16384 rows x 36 blocks x 40 B); the 3-region `x_quant_pf` hoist (17.7 MiB)
  fits (engine.rs:1618-1634, 1820-1825).
- **split-K**: `gsplit = NMAX*2048` floats and the ensure at engine.rs:1652 keep `ks*rows <=
  2048` invariant; `CHERRY_SPLITK_ROWS` default 2048 = gsplit capacity still true.
- **Tick / outs**: OUTS_OFF/TICK_WORDS (327-328) host-derived; `gather.comp` takes `outs_off`
  as push; shader mirrors only TICK_ROWS/ROWD (common.glsl) - row count is read from tick[0].
- **Shaders take the row stride as `nmax` push constants** (attn2/attn3/attn_pf/attn_qsa_u/
  kv_commit/kvq/qsa_* - engine.rs:2667, 2794, 2819, 2864, 2908, 2948): every batch-plane
  (bkv, partials) addressing doubles automatically. The many `1024`s in shaders are KV
  head-dim (8x128) constants, not NMAX. attn_pf tiles 21 rows -> grid.x 98 @2048, fine.
- **RING (1056)**: sized by SWA window 1024, not NMAX. SWA rows read the batch planes for
  in-pass keys and the ring for the <=1023 keys before it (capacity 1056, slack 32 -
  unchanged); `k.n + 1024 <= RING` grouping gate (engine.rs:2837) goes false at n=2048, which
  is the *safe* (barriered) branch. Full-slot commits page-addressed, no wrap.
- **maxkeys gating in serve**: `DEEP_PF_FROM=32768 / DEEP_PF_CHUNK=512` (serve.rs:43-44)
  already drops to 512-row chunks past a 32k frontier, so no serve dispatch exceeds
  2048 x ~17.4k keys even before the split rules; deep offline runs must keep --chunk 512.
- **QSA / draft verify**: qsa_k prefill shape grid `(8, n/4+3, 1)` scales (only the sliced
  decode shape needs n<=116); spec verify (<=8 rows) and the dedup decode contract (<=64
  pairs, DEDUP_MAXR) never take the prefill lists; `qsa` ctx sizing independent of NMAX.
- **attn_merge** LDS `cm/ce[1024]` chunks: gz <= 10, fine.
- **OUTS/NOUT/topk/tabs/dedup/conv/pt/sealed/logits(_dev)/cands/rings/emb**: NMAX-independent.
- `tab` stays gemm_min-sized (attn_pf ON by default, engine.rs:1141) - **except AUX_EMU /
  AUX_NO_ATTN_PF, which grows the n-sized rel-bias tab by +97 MiB**; debug paths only.

---

## 2. VRAM delta, buffer by buffer (D=2304, top_k=8, n_exp=128, ff=1152; f32 unless noted)

Bufs (engine.rs:1115-1180) and MbBufs (1185-1198), bytes = NMAX x stride x 4. @1024 -> @2048:

| buffer (stride) | @1024 | delta |
|---|---:|---:|
| gu (=dn alias), np x 2304 | 72.0 | **+72.0** |
| act, np x 1152 | 36.0 | +36.0 |
| inp, 3x n x D | 27.0 | +27.0 |
| nrm x3, n x D | 27.0 | +27.0 |
| msgs, 4 x n x D | 36.0 | +36.0 |
| ctl[0] (2D + 64 + D + D) | 36.25 | +36.25 |
| x, opre, mx, xn, hn (5 x n x D) | 45.0 | +45.0 |
| q (=att), n x 3072 | 12.0 | +12.0 |
| gte, n x 3072 | 12.0 | +12.0 |
| xq (40 B / 32-k block, widest) | 11.25 | +11.25 |
| k, v, kpre, vpre (4 x n x 1024) | 16.0 | +16.0 |
| gsplit, n x 2048 | 8.0 | +8.0 |
| mixp x2 (n x 9 x 60) | 4.22 | +4.22 |
| **bkv (deploy: f16 planes), n x 8 x 512** | 4.0 | +4.0 |
| r, n x 384 | 1.5 | +1.5 |
| rlog + ids + rw + plist | 1.25 | +1.25 |
| sink + kdyn + vdyn | 0.34 | +0.34 |
| pitems + pitems2 | 0.018 | +0.018 |
| **Bufs subtotal** | **349.8** | **+349.8** |
| MbBufs: emb, b[4], bank_b12, bank_out, pre_out (8 x n x D) + tick | 72.05 | +72.05 |
| tail ring (deploy: nres=2 x ntslots=8 x 2 planes x 2048 B/pos), tail_cap 1664 -> 2688 | 104.0 | +64.0 |
| draft DFlash-2 (taps 4 + tapcat x NMAX x D, xn_ctx, kc, vc) | 89.0 | +89.0 |
| **base total (live deploy, with drafter)** | | **+574.9 MiB** |
| PART_BYTES -> 256 MiB (recommended, §1.5) | 64 | +192 |
| **with PART_BYTES option** | | **+766.9 MiB** |

Not counted / conditional: `prefill_dump_taps` staging +36 MiB (debug-gated, engine.rs:913,
3969); AUX_EMU `tab` +97 MiB; decode-only paths unchanged. `part` addressing
`((r*8+g)*nch+c)*392` keeps the total <= PART_BYTES by attn_chunk construction.
(bar/rb arenas: no NMAX-scaled members beyond tick +52 KiB. weights, QSA caches, conv,
pt, rings: unchanged.)

### Against the budget (16 GiB RX 6900 XT, deploy per `configs/shell-cherry-inkling2.toml`:
QSA + `--ram-kv` + all-KVarN recipe + DFlash-2 drafter + `CHERRY_MMQ=1` + `CHERRY_ATTN_PF_F16=1`
+ `CHERRY_RESERVE_MIB=384`, slots 2, ctx 262144)

- **`--ram-kv` deploy (the service)**: the 1337-page pool (1337 x 2,867,200 B = 3.66 GiB) is
  host-pinned, not VRAM. Free VRAM today >3 GiB (owner figure; sysfs 15,785/16,368 is the
  VRAM-pool accounting). Delta +575 MiB (worst-case +767 MiB) -> **still ~3-3.5 GiB free**.
  The host pool page count itself: `npages = fit.max(floor)` (engine.rs:1347) with
  floor = ctx_pages+256 = 1280; the delta drops the VRAM-fit `fit` by ~210-280 pages below
  the floor, so npages lands at the 1280 floor (3.42 GiB pinned host, host RAM 31 GiB -
  fine). QSA ctx under `--ram-kv` = wanted 262144 regardless (engine.rs:1322) - unchanged.
  Draft page floor 1024 <= 1280 holds (engine.rs:1353).
- **VRAM-pool config (no --ram-kv)**: pool self-shrinks `fit = (total - non_engine - ours)/
  page_bytes` -> ~1337 -> ~1096-1126 pages (-210k..-280k addressable tokens) and the QSA cache
  shrinks with `fit_pre` (engine.rs:1318). No boot failure; just depth tax.
- Chunk-size 0 arena (engine.rs:1105) = exact-size allocs, no rounding waste; `ours0/ours`
  accounting makes the whole delta self-financing automatically.

---

## 3. Expected win vs. costs

- MoE (24 layers x 2 projections x 80-CU cold DRAM): expert weight bytes per token halved
  (tn 64->128); IQ3_XXS gate_up LUT decode and NVFP4 mmq dequant halve with them. At the
  514 GB/s roofline this is the prefill MoE floor - the dominant prefill term.
- Dense GEMMs / attention: unchanged total work; half the dispatch count.
- Costs: per-chunk dispatch wall time ~x2 (fine for pipelined prefill, matters at the TDR),
  ~0.6-0.75 GiB VRAM, ~150-280 fewer KV pages on VRAM-pool boxes, decode path untouched.

## 4. Verification gates (kernel-kb protocol, all on cherry)

1. `cargo build --release -p cherry-inkling2-vulkan`; `selftest` (fixtures size off
   engine::NMAX automatically) - 0 FAIL.
2. **G3 shape**: `forward g2/deep.tokens --chunk {512,1024,2048} --last-only`: 2048 must match
   1024 wherever 1024 matches 512 (deep contexts legitimately differ via (ck,nch) merge
   order - use the L-022 style KL/needle band, not bit-equality, across chunkings; bit-equality
   vs the pre-change binary at identical chunking is not expected because MOE_TN reorders the
   gemm K-tile? -> no: pairs are K-accumulated independently of item width, verify bit-parity
   at chunk 1024 between old binary and new binary with AUX_GU/AUX_DN=64,*,* - if that fails,
   tile change is wrong, stop).
3. **TDR**: `journalctl -b -k` grep `ring .* timeout|device lost` = 0 across
   `forward --chunk 2048` at 32k and (KVarN) 49k, plus live single-shot HTTP 31.7k and 106.9k
   prompts (the L-022 gates), with the PART_BYTES arm under test.
4. Perf: `bench prefill/mixed`, `tools/e2e_stress.py`, tokens/s at 4k/32k prefill + decode
   regression (decode kernels untouched - decode must be bit-identical).
5. Record the attempt in `bespoke-infer/kernel-kb/` (owner rule 0), including the tn=128 tile
   A/B (AUX_GU/AUX_DN arms) and the PART_BYTES arm.

## 5. Open decisions for the owner

1. PART_BYTES 64 (TDR risk 4.9x proven, saves 192 MiB) vs 256 MiB (proven worst-case, costs
   192 MiB). Recommendation: 256, it fits.
2. Down-projection gemm2 fallback: keep cap 64 when MMQ is off (§1.2) vs retune MOE_DN tx
   32->16 for a 128-token/128-row fallback tile. Recommendation: keep 64 (deadend kb
   2026-11-25 "never adopt a tile knob on timing alone"; the live box runs MMQ).
3. PF_CHUNKS 4 -> 2 (per-tick prefill budget 8192 -> 4096 tokens) if decode steps sandwiching
   a long prefill regress in serve.
