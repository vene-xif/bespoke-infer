# Ready-to-Execute Blueprint: Decode 80-CU Saturation + MoE Expert-Stream Locality

Status: **read-only design**. No GPU, no `cargo`, no `git`, no file inside
`/home/vene/Projects/Bespoke-inkling/` was touched. Owner of the card (`omp-beam-worker`, L-023)
executes after this document is handed over. Sources: `research-decode-bandwidth-ceiling.md`,
`engine/src/{engine.rs,tune.rs,gpu.rs}`, `engine/shaders/{mmv6.comp,mmv7.comp,router.comp}`,
deployed tune cache `~/.cache/cherry-inkling2/tune-03-00.0.json` (v19), `engine/LOG.md` L-002/L-004,
`kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md`. `[D]` = derived from source, `[T]` = measured
in those sources, `[I]` = projection.

## 0. Diagnosis (answers the two questions)

### 0.1 Why `q` = 48 WGs and `o` = 72 WGs

It is **the tuned `WAVES`, not `RPW` and not missing split-K** `[D]`:

| site | cache key (v19, nb=1) | choice | `mmv6_choice` (tune.rs:28-32) | RPW (gpu.rs:587-602) | grid.x |
|---|---|---|---|---|---|
| `attn_q` M=3072 K=2304 rb2448 | `v19-f2-k2304-m3072-rb2448-dense-nb1` | `3008` | wv = 8 | 8 (G=72) | 3072/(8·8)=**48** |
| `attn_output` M=2304 K=3072 rb3264 | `v19-f2-k3072-m2304-rb3264-dense-nb1` | `3004` | wv = 4 | 8 (G=96) | 2304/(8·4)=**72** |
| `attn_k`/`v` M=1024 K=2304 rb2448 | `v19-f2-k2304-m1024-rb2448-dense-nb1` | `104` | mmv4 R4 | n/a | 1024/4=**256** (already fine) |

- `split_k()` (engine.rs:542) is used **only** by `gemm()` (prefill, engine.rs:1240); `mmv6.comp` has no
  split-K, no partial buffer and no reduction pass. Adding it would change the FMA/reduction order and
  break G3. **Do not add split-K to mmv6.**
- `RPW` is derived from `G = K/32` and the format; for these tensors it is 8 (16 only for G%4==0 &&
  G%8!=0, i.e. the K=1152 experts). Lowering it to 4 would change the lane reduction from 8 to 4
  (`mmv6.comp:343-345`) → **not bit-identical**. **Do not touch RPW.**
- The tuner prefers high WAVES because `tune_one` replays 8 back-to-back dispatches on one warm tensor
  (kb baseline lines 30-32: sub-10 MB tensors run 1.5-1.6× DRAM in that loop). In real decode the 3.2 GB
  working set evicts the 128 MB Infinity Cache, so the isolated winner underfills the 80-CU card
  (research §2, rank 2).
- **Bit-identity of lowering WAVES:** `row0 = ((gid.x + gid.y·32768)·WAVES + wave)·RPW` (mmv6.comp:298)
  only reassigns rows to waves; each row keeps `lane/LPR` group ownership, the `g = ib; g < G; g += LPR`
  order, the same `subgroupShuffleXor(4,2,1)` reduction, and identical `x`/codebook values staged at
  lines 301-319. Output per row is therefore exactly unchanged. `[D]`
- **Fusing Q+K+V into one dispatch is rejected:** `nrm[0..2]` are distinct on full layers
  (engine.rs:1794/1804), and on message visits all three are produced by separate controls
  (engine.rs:1786-1790). The three weights also differ in M (3072 / 1024 / 1024) and format; one kernel
  would need three weight pointers, three `row_bytes` and per-region format branches. More dispatches are
  not the issue (the three are already in one `group_begin_t("L1071")`), so the fusion buys nothing that
  the WAVES clamp does not buy with zero arithmetic change.

### 0.2 MoE: what is actually slow

- `mmv_moe` (engine.rs:1393-1423) is the **only** expert path at `n=1` and at `spec=2, n=4` verify
  (`grouped` at engine.rs:2201 requires `k.n >= 2 && k.spec != 2`; L-012 deliberately forces ungrouped
  verify for bit-identity). `mmv7_moe` (engine.rs:1301) runs only for genuine multi-request decode. So
  the blueprint's "mmv7 at n=4 verify" premise is incorrect: **mmv7 is absent from verify**; its MOE
  branch (mmv7.comp:112-124, indirect items) is not a lever for this task.
- n=1: grid.z = `pairs = n·top_k = 8`; n=4 verify: 32. `mmv6.comp:289-294` maps `pair → e = ids[pair]`
  and `wbase += e·expert_bytes`; each z-slice is a self-contained random 1.5-2 MB expert slice. No
  coalescing/reuse across the 8/32 streams, and the 3.2 GB/token set misses the 128 MB cache
  (research §2, rank 1). 48 visits × 8 experts × 2 matvecs = **768 cold slice reads/token** `[D]`.
- **Occupancy hole, one real one:** `ffn_down_exps` NVFP4 (fmt 10, `v19-f10-k1152-m2304-rb648-moe-nb1`
  = `3008`): RPW=16 (G=36), grid.x=18, ×8 pairs = **144 WGs < 160** on 80 CUs. Gate_up choices
  (`3004/3008/3008/3002`) give 576/288/288/1152 WGs and fmt11 down (`3001`) gives 1152 — fine.
- **Correct the research claim:** the "~1.5 ms `moe_down` lane divergence" is *already fixed and
  re-measured*: `mmv6_rpw` gpu.rs:593-598 + shader `RPIO` (mmv6.comp:22,281) implement the 4-lane
  G=36 split; LOG L-004:183-185 reports `moe_down` stage **0.17 → 0.11 ms** and states the 1.59 ms
  figure did not reproduce. The 3.79 ms MoE sum in research is L-002 (pre-tuning, inflated AUX_PROF
  scale). Upper bound to the floor is 3.79 − 2.56 = **1.23 ms/step** `[D]`, but the credible near-term
  target is much smaller; this plan is falsifiable by paired profiling.

## 1. Change A — dense decode WAVES clamp (bit-identical)

Files/lines (current tree):
1. `engine/src/tune.rs` — add helper next to `mmv6_choice` (line 28):
   ```rust
   /// Lower mmv6 WAVES until the grid has at least `min_wgs` workgroups.
   /// Preserves the 3000+ (LDS codebook) vs 3100+ (cache codebook) class and the per-row math.
   pub fn mmv6_min_wgs(t: &Tensor, ch: Choice, pairs: u32, min_wgs: u32) -> Choice {
       if min_wgs == 0 || ch < 3000 || ch >= 4000 { return ch; }
       let base = if ch >= 3100 { 3100 } else { 3000 };
       let wv = ch - base;
       let rpw = gpu::mmv6_rpw(t.fmt, t.k()) as u32;
       let wgs = |w: u32| (t.rows().div_ceil((rpw * w) as usize) as u32).saturating_mul(pairs);
       if wgs(wv) >= min_wgs { return ch; }
       for w in 1..wv { if wgs(w) >= min_wgs { return base + w; } }
       base + 1
   }
   ```
2. `engine/src/engine.rs` — after the `choice()` at line 1203 in `mmv_l`, clamp only the decode /
   nb=1 path (head is a no-op: its grid is ≈12.5k WGs):
   ```rust
   let ch = if nb == 1 && !self.pf() && !self.emu {
       crate::tune::mmv6_min_wgs(t, ch, 1, dense_wgs_min())
   } else { ch };
   ```
   with a thread-local/env knob beside `KVG_GAUGE` (line 531):
   `CHERRY_DENSE_WGS_MIN` parsed as u32, default **0** during A/B; deploy the winner (80 or 160).
3. Same clamp in `mmv_moe` after line 1397, with `pairs`:
   ```rust
   let ch = if !self.emu {
       crate::tune::mmv6_min_wgs(t, ch, pairs, dense_wgs_min())
   } else { 0 };
   ```
   This changes fmt10 down `3008 → 3004` (144 → 288 WGs) at n=1. Gate_up and n=4 verify are no-ops.
4. Do **not** change `CANDIDATES_VERSION`, the cache file, `mmv6_spec_tl`, or `gpu::mmv6_rpw`.
   Tuning stays authoritative; this is a decode-time occupancy floor on its output.

Expected grids at `CHERRY_DENSE_WGS_MIN=160`: q `3008→3002` = **192 WGs**, o `3004→3001` =
**288 WGs**, fmt10 down `3008→3004` = **288 WGs**. At `=80`: q 96, o 144, down 288. Both A/B cells
must be measured; 160 maximizes CU coverage, 80 pays less redundant x/codebook staging
(`mmv6.comp:301-319` runs once per WG; o's `XP` is 96·17·8 B ≈ 13 KB/WG).

## 2. Change B — MoE expert-stream locality (bit-identical)

Two surgical changes, both keeping every pair's dot product and destination slot unchanged:

1. **Ascending-expert traversal of mmv6 MoE pairs.** Add `engine/shaders/moe_pair_order.comp`
   (`build.rs:10-21` auto-discovers `shaders/*.comp`). One WG / 64 threads, push
   `{ uint64_t ids; uint pairs; }`; thread `p < pairs` reads `e = ids[p]`, computes
   `rank = Σ_{q<p} (ids[q] < e || (ids[q] == e && q < p))`, writes
   `ids[64 + rank] = p`. Stable, no arithmetic on weights/activations, O(pairs²) ≤ 32².
   `b.ids` is `np*4` with `np = NMAX·top_k = 1024·8 = 8192` u32 (engine.rs:847,881), so the
   `ids[64..64+pairs]` scratch is free for every target shape (8 at n=1, 32 at verify). Guard the
   shader on `pairs <= 64` (dispatch only from `mmv_moe`).
   Dispatch it once per visit immediately after `router` (engine.rs:2189) and before either
   `mmv_moe` call (engine.rs:2212/2215 and 2225), reusing the existing push `(b.ids.addr, pairs)`.
   In `mmv6.comp`: declare `layout(constant_id = 11) const uint SORTED = 0u;`, and at line 289:
   ```glsl
   uint slot = gl_WorkGroupID.z;
   pair = SORTED != 0u ? GU32(p.ids).v[64u + slot] : slot;
   ```
   `pair` still indexes `ids` for `e`, `rw`-aligned `y[pair]` (line 347) and `xr = pair/xdiv`
   (line 294) — so only the *order in which z-slices are streamed* changes, ascending by expert
   address. No push-layout change, no new buffer, no change to mmv7.
   Extend `gpu::mmv6_spec_tl` (gpu.rs:620-634) with a 12th spec entry `moe ? moe_sorted() as u32 : 0`
   driven by `CHERRY_MOE_SORTED` (default **0** until measured). `mmv6_choice` picks the spec up
   automatically; dense variants get `SORTED=0` and keep their cached pipelines.
2. **Optional falsifiable probe (second A/B cell only):** add `CHERRY_MOE_XLDS` to force `XLDS=0`
   for MoE choices in `mmv6_spec_tl` (element 9; currently always 2). At n=1 all 8 pairs share one x
   row, so the per-WG padded staging (`XP[G*17]`, ~9.8 KB) may be pure overhead; the codebook and
   group order are untouched, so output stays bit-identical. Keep only if paired profiling wins.

Do **not** touch `mmv7.comp`, `moe_route`/`moe_route_dec`, or force grouped verify: L-012 measured
2/64 verify mismatches and 14.2 → 16.2 ms/step when verify was grouped. Sorting the indirect item
list for genuine `n>=2` decode is a separate, later change with its own G3 campaign.

## 3. Gates and measurement (owner's GPU; this document ran none)

1. `G1` selftest (83/83 expected; new `moe_pair_order` needs a permutation test: identity for
   n=1/4 and stable rank for duplicate expert ids).
2. `G2` KL + `G3` `multi-check`/`decode-check` + `G4` `state-check` at k8v8 and k6v6 — all must be
   bit-identical; the dense clamp and the pair permutation are designed to be exact, any diff means
   a lane/reduction assumption above is wrong → revert that cell.
3. Stage timing, paired 3× at `depth 0, 32768`, `AUX_PROF=1 bench-depth --depths 0,32768 --seqs 1`,
   cells: baseline / `CHERRY_DENSE_WGS_MIN=80` / `=160` / `+CHERRY_MOE_SORTED=1` /
   `+CHERRY_MOE_XLDS=0`. Read `q`, `o`, `moe_gate_up`, `moe_down` and total GPU sum (AUX_PROF
   absolute scale is inflated; use ratios/deltas).
4. Verify path: `spec-check ref/long.tokens --widths 0,3` for the n=4 chunk=1 case; require G3 pass
   and record wall ms/round. Whole-step paired `bench-depth` at 1 seq decides adoption.
5. Persist only winning toggles in the bundle config + `engine/LOG.md` ledger + `kernel-kb/records/`
   (ground rule 4). Cancel any cell that is neutral within noise.

## 4. Projection (no measurements in this audit)

| change | per n=1 step | per n=4 verify round (chunk=1, 4×) |
|---|---:|---:|
| dense clamp q 48→96/192, o 72→144/288 WGs | −0.3…−0.7 ms `[I]` (research rank-2 bound 0.5–1.0; q+o floor 1.33 vs L-002 2.72 → hard cap 1.39) | −1.2…−2.8 ms `[I]` |
| MoE sorted pairs + fmt10 down 144→288 WGs | −0.1…−0.4 ms `[I]` (hard cap 1.23 vs L-002 3.79 vs 2.56 floor; L-004 down stage is only 0.11 ms, so >0.4 is unlikely) | −0.4…−1.6 ms `[I]` |
| combined | **−0.4…−1.1 ms/step** (≈3–10 % of 10.8–13.3 ms) | **−1.6…−4.4 ms/round** |

Numbers are projections, not measurements. The largest credible win is the dense grid; MoE is a
locality experiment with a strict falsification bound. Reject a cell if `AUX_PROF` shows its target
stage unchanged or if any gate drifts.

## 5. Five-line summary

1. Root cause of q=48/o=72 WGs is the warm-cache tune choice `3008`/`3004` (WAVES 8/4), not RPW or missing split-K; mmv6 has no split-K and changing RPW would alter the lane reduction.
2. Add `CHERRY_DENSE_WGS_MIN` (A/B 80 vs 160) clamping `mmv6_min_wgs()` at decode only: q `3008→3002` (192 WGs), o `3004→3001` (288 WGs), per-row math byte-identical; Q+K+V fusion rejected (different x/format/M, no dispatch-count win).
3. Same clamp fixes the one MoE occupancy hole, NVFP4 down `3008→3004` (144→288 WGs); the G=36 4-lane fix and IQ3 LDS codebook are already shipped and are not open wins.
4. For MoE n=1 and n=4 verify (both use mmv6; mmv7 is off under spec=2), add a stable ascending-expert permutation in `ids[64+]` via `moe_pair_order.comp` + `SORTED` specialization constant — z-slice order changes, every dot and destination stays identical; mmv7 stays untouched.
5. Projected −0.3…−0.7 ms/step dense and −0.1…−0.4 ms/step MoE (combined −0.4…−1.1 ms/step, −1.6…−4.4 ms per 4-row verify round) `[I]`; adopt only on paired AUX_PROF win with G1–G4 bit-clean.
