# Spec: prefetch targets — zero-roundtrip ctrl_down, and gemm_down inner loop

Read-only audit. No repo edits, no GPU dispatch. Sources: `engine/shaders/gemm2.comp`,
`engine/shaders/gemm_mmq_v5.comp`, `engine/shaders/ctrl.comp`, `engine/src/engine.rs`,
`engine/LOG.md` L-062/L-069/L-070, `kernel-kb/records/2026-12-02_pf-moe-down-lut-tk64_attempt01.md`,
`scratch/rt2_pf_moe_dequant_valu.md` (on-card shaderstats), `scratch/research_moe_mmq_roofline.md`.

Baseline profile: ctrl mode 0/2 = 18.6 ms, ctrl_down = 55.2 ms, gemm_down = 290 ms / 96 visits.
D = 2304, ff = 1152, top_k = 8, n_exp = 128, chunk = 2048, down K = 1152, fmt 11 on 88/96 down visits.

---

## 1. ctrl_down zero-roundtrip (`NORM_PROLOGUE` in gemm2.comp) — GO, bit-exact

### Current traffic (per control token-tile, n = 2048)
- `ctrl` mode 0/2: reads `cur` + `msg` = 37.75 MB, writes `c.cg` `[n][2D]` = 37.75 MB.
- `gemm2` (RM=4, TN=128, TK=16, KS=16): reads `c.cg` = 37.75 MB, writes `cgate` 0.52 MB.
- So the control path moves **113.2 MB**: 2 reads + 1 write + 1 read of a 37.75 MB f32 matrix.

The user's "29 GB" is the *cg write + cg read* only. `NORM_PROLOGUE` deletes the write
(14.5 GB over the pass) but **replaces**, not deletes, the cg read with the same 37.75 MB of
`cur`/`msg` reads (14.5 GB). Net removable traffic is **one third** of the control path, not two
thirds. Do not budget the full 29 GB.

### Design (exact 64x128 KS=16 tile preserved)
1. `ctrl.comp` add `mode == 3u` (single) / `mode == 4u` (grouped). Same loads, same `wg_sum`,
   same `sa = 1/sqrt(mean(x^2)+1e-6)`; write only `inv_rms[r*2 + half]` into the first
   `n*2*4` bytes of the existing `c.cg` (16 KiB at n=2048). No normalize/store loop.
2. `gemm2.comp` add `layout(constant_id = 13) const uint NORM = 0u;`. Specialize a second
   pipeline with `NORM=1`; `FMT=0`, `MOE=0`, `RM=4`, `RN=8`, `TK=16`, `KS=16` unchanged.
3. Alias the existing 112 B shader push block (host push stays 100 B, driver zero-pads
   `soa_*`): `p.x = cur`, `p.list = msg`, `p.items = inv_rms`, `p.ldx = D` (was `K=2D`),
   `p.K = 2D`, `p.M = 64`, `p.n = 0` (tick), `p.ldy = 64`. `p.scale`/`p.tabs` unused on FMT 0.
   No push-constant growth; `list`/`items` are MoE-only today, so the alias is safe.
4. Load `SA[2][TN]` (1,024 B) once before the K loop; the first loop `barrier()` publishes it
   (no new barrier). Two staging slots per thread ⇒ 4 scale floats live (2 tokens × 2 halves).
5. X staging (`gemm2.comp:200-247`): pick `cur` for `k0 < D`, `msg` for `k0 >= D`, offset
   `k0 - (k0 < D ? 0 : D)`, and multiply the vec4 by `SA[half][tok]` before the existing
   `Xt` stores. `D % TK == 0` (2304 % 16) makes the branch wave-uniform. With KS=16 and
   kspan=288, D=2304 = 8×288, so each slice is entirely cur or entirely msg: uniform per WG.
6. Initial `xpre` prefetch (`:200-204`) must use the same address helper; leave it unscaled
   and scale at store, or prefetch per half.

### Exactness
For the same `sa` bits, `f32(cur[i] * sa)` stored to `cg` then read = `f32(cur[i] * sa)` kept in
a register. Same value, same FMA order, same slice order (KS=16, same `k0` sequence, same
`ksum`). Expected **bitwise identical** to the shipped gemm2 ctrl_down, unlike the reverted
Fusion B (32x32 tile, single-pass K changed the sum order → KL 1.096801). This is the key
difference; do not reintroduce the old 32x32 tile.

### Cost
- LDS: +1,024 B; the shipped dense FP32 gemm2 is measured at 16,384 B (LOG L-020a5b), so expect
  ~17,408 B (17 KiB). Occupancy is unchanged (VGPR-bound at 2 WG/CU; 64 KiB / 17 KiB still ≥3).
- VGPR: +4 scale floats + ~2 address registers ≈ +6; gate with cold-cache `RADV_DEBUG=shaderstats`,
  must stay ≤128 / 0 spills.
- Math: 8 extra `v_mul_f32` per thread per K step vs 1,024 FMA ⇒ <1 %. One uniform select/step.
- Host: one new `Engine` wrapper to launch the `NORM` pipeline with the swapped pointers
  (mmv_l's push does not set `list`/`items` to msg/inv_rms) and a replay bit (31 appears free;
  verify). Toggle default 0 until gates.

### Realistic saving [INFERENCE]
- 384 control visits (4 controls × 48 layers × 2 chunks): per visit 75.5 MB / 48.4 µs ≈
  1.56 TB/s effective (Infinity Cache), i.e. 29 GB in 18.6 ms. Removing the 37.75 MB write is
  ~24 µs/visit ⇒ **~9 ms**; lower bound 6 ms if reads/writes are symmetric, upper bound ~25 ms
  only if gemm's replacement `cur`/`msg` read hits Infinity Cache and the cg read did not.
  Central estimate **9 ms (6–12)**, i.e. 73.8 → ~62–65 ms, not 44 ms.
- gemm-side compute is unchanged; its 55.2 ms is not read-bound (per visit 37.75 MB / 143.8 µs =
  263 GB/s + 604 M MAC).

### Gates
`CHERRY_PF_CTRL_NORM_PROLOGUE=0` byte-identical HEAD; `=1`: shaderstats (`gemm2` NORM LDS
≤18 KiB, VGPR ≤128, Scratch 0), bit-diff `ctrl_down[0..3]` = 0/65536, cgate bit-identical,
paired ABBA (fresh process, `AUX_PROF=1 AUX_NO_REPLAY=1`) accept only ≥5 ms ctrl+ctrl_down,
KL ≤1e-5, spec-check widths 0,1,3,7.

---

## 2. gemm_down (290 ms, 96 visits: 88 fmt 11 / 8 fmt 10)

### Measured facts
- Tile: `gemm_mmq_v5`, fmt 11/10, MoE, RM=8 (TM=128), RN=4 (TN=64), TK=64, RAW=0, BUF=2.
  Grid 18 row tiles, direct item dispatch; `moe_route` splits at 64 tokens.
- On-card shaderstats: fmt 11 **128 VGPR exactly**, 0 spills, LDS 31,744–32,768 B ⇒ 2 WG/CU,
  zero LDS headroom (rt2 §0.2/§2). TK=64 already halves barriers (38→20/WG).
- Work: 2048·8·2·2304·1152 = 8.69e10 FLOP/visit ⇒ 28.8 TFLOPS at 3.02 ms. The measured
  `v_dot4_i32_i8` ceiling is 64.2 TOPS ⇒ ideal ~1.35 ms/visit / **~130 ms total**. 290 ms is
  ~45 % of that ceiling; the gap is issue/occupancy + the per-16 scale flush, not LUT decode.
- Cg traffic is irrelevant here (raw/no cg). Dequant/staging is amortized over the 64-token item.

### Inner K-loop budget (per thread, per 32-K block, per jg)
- **256** `v_dot4_i32_i8` (2 halves × 8 rows × 4 tokens × 4 k4). This is the irreducible MAC work.
- **192 FP ops** for the per-16 scale flush: 2 halves × 8 rows × 4 tokens × 3 ops
  (`cvt f32`, `mul ws*xs`, `mac`). `gemm_mmq_v5.comp:491-494`.
- Staging: per row per 32 K, one lane loads 2×U32 q + 1 byte `UE4M3`; 4 LDS `Wi` stores and
  1 `Ws`; `fp4_packed4` is 2 LDS per int (8 per 16 weights).

### Verdict on the named items
1. **192 scale-flush ops: irreducible.** The source is already `cvt + mul + mac` per (row,token)
   pair; ACO contracts `g_acc += a*(b*c)` to `v_mac`. Re-associating to `fma(float(iacc)*ws, xs, g)`
   is still 3 ops and changes rounding; it cannot remove the 32 outer products (ws is per row,
   xs per token, both change every block). **Do not implement a "flush optimization"; it is a
   no-op or a KL regression.** The only way to remove the flush is to move the scales into the
   integer domain (not exact) or use f16 scales (quality loss) — both out of scope.
2. **FP4 LUT unpack: keep.** `FP4_LO` is already the packed two-nibble form (2 LDS per 4 weights).
   A nibble-shift table costs ≥2 ALU per nibble vs 0.5 LDS; a 16-bit-index table is 64K entries.
   There is no exact win here.
3. **Global loads: one exact win, small.** With TK=64, `stage()` calls `stage32` twice and each
   row's 36 B NVFP4 record is read twice (12 VMEM/row/64 K). A `stage64` arm can give lane 0 the
   kb block (16 B q + scale bytes 0,1) and lane 1 the kb+1 block (16 B q + bytes 2,3):
   **9 VMEM/row (−25 %)** with identical bytes/LDS stores. 16 B vector loads are not usable
   (record base is only 4 B aligned; row_bytes 648 ≡ 8 mod 16), so use 4×U32 per lane.
   [INFERENCE] **1–3 ms** — staging is ~1 % of the dot instruction count.
4. **Ws pair load: exact, ~0–1 ms.** The two half scales for one row are adjacent in
   `Ws[2*blk32+h][r]`; one 64-bit LDS read per row replaces 8 scalar loads across the two halves.
5. **iacc zero-init:** fold the first `DOT_ROW` into assignment. ACO likely already does; ≤1 ms.
6. **IQ4_NL byte LUT: rejected.** Only 8/96 visits (8.3 %), and rt2 proved it is not bit-exact
   (sign/dword packing) and is dominated by the existing pre-masked codebook. Do not retry.
7. **16 B / 8 B vector global loads: rejected** (misalignment, §3).
8. **f16 scale flush / f16 outer product: rejected** (quality, not zero-KL).

### The only lever with >5 % potential: down tile RM=4 (TM=64, TN=64, TK=64), exact
Current 128 VGPR exactly caps the tile at 2 WG/CU. `gemm_mmq_v5` already supports RM=4; a
down-only spec `[fmt,1,16,4,TK=64,1,...,RM=4]` gives `g_acc[4][4]+iacc[4][4]` (32 fewer
accumulators ≈ 80–96 VGPR) and LDS ≈21 KiB ⇒ **3 WG/CU**. Row tiles double 18→36; total dot
work, weight rows and decoded weight bytes are unchanged (row tiles are disjoint), but the X
tile is staged twice. Bit-exact (RM only remaps rows; K/slice/flush order unchanged), needs
`moe_dn_rows` = 64 and a new replay bit. Measure with shaderstats + ABBA; a 3rd resident WG can
recover a large part of the 45 %→100 % gap, or lose to the 2× X staging. This is the only
credible route below ~250 ms without changing numerics.
- Do **not** use TN=128 at chunk 2048: items/expert 2.48→1.48 but padded dot slots 159→189
  (+19 % MAC) while down is dot-bound; it helps only at chunk 4096 where 256 pairs/expert
  divides evenly (research_pf_chunk4096_tn128.md). The earlier noisy TN128 result (13.2 vs 9.4 s)
  was contested and is not evidence either way.

### Realistic expectation
- Exact inner-loop edits (3+4+5): **2–5 ms (≈1–2 %)**. This matches the owner's earlier measured
  LUT/pre-mask/TK64 batch (−25 ms included the barrier halving, already banked).
- RM=4 tile: unmeasured; **0–60 ms** depending on whether 3 WG/CU materializes and X re-staging
  is hidden. Gate before any claim.
- 290 ms cannot be cut to ~200 ms by fmt-11 inner-loop work; the dot+flush floor for this tile is
  ~130–150 ms and the 128-VGPR cap is the binding constraint.

---

## 3. Rejected / do-not-retry
- cg read "deletion": it is a replacement; budget net 14.5 GB, not 29 GB.
- 32x32 or single-pass-K ctrl_down (Fusion B): changed sum order, KL 1.096801, reverted.
- Flush re-association as a speed win: 3 ops/pair already, rounding changes.
- IQ4_NL byte LUT, 16 B NVFP4 vector loads, nibble-shift FP4 table, f16 scales.
- TN=128 down at 2048-token chunks (padding +19 % dot).

## 4. Priority
1. NORM_PROLOGUE in gemm2 (bit-exact, ~9 ms, one new pipeline + one host wrapper).
2. RM=4 down tile shaderstats + ABBA (only path to a large gemm_down cut).
3. `stage64` NVFP4 merge + Ws pair load (2–5 ms, exact, low risk).
