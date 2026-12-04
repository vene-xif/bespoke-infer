# DFlash-2 draft speed — 95 % DRAM-floor plan

Read-only audit, 2026-11-30. No repo file, shader, service or GPU job was touched. Facts below come from
`engine/src/dspark.rs`, `engine/src/engine.rs`, `engine/src/gpu.rs`, `engine/src/tune.rs`, the listed shaders,
`~/.cache/cherry-inkling2/tune-03-00.0.json`, the GGUF header of `dflash2-...-IQ4_NL-dyn-lite.gguf`,
`kernel-kb/`, and existing `/tmp/bench_*` logs. Numbers not directly measured are marked **[INFERENCE]**.

## 1. Exact byte floor of one DFlash-2 draft step

Parsed GGUF (`GgmlType::block()` from `sdk/weights/src/gguf.rs`: Q8_0 = 34 B/32, IQ4_NL = 18 B/32, F32 = 4 B):
**362,894,336 B = 346.083 MiB** of tensors. The whole-file floor is **0.723 ms @ 502 GB/s**
(0.689 ms only if 346 is treated as decimal MB; the user's number). But the selector codebooks
`selector.predecessor/successor.weight` are **2 × 54,678,528 B = 104.291 MiB** and are *not* streamed:
`dflash2_select.comp` dequantizes one 272-B predecessor row + 32 × 272-B successor rows per slot
= **62,832 B total** at `topk=32` (32,368 B at `topk=16`).

| Mandatory read set | bytes | MiB | ms @ 502 GB/s |
|---|---:|---:|---:|
| Whole drafter GGUF (optimistic user floor) | 362,894,336 | 346.083 | 0.723 |
| 5-layer backbone + `fc.weight` + norms (no selector) | 252,910,592 | 241.194 | 0.504 |
| + `selector.hidden` + 33×7 live codebook rows | 253,600,112 | 241.852 | 0.505 |
| + target `output.weight` (Q5_K, 318,422,016 B) — `dspark.rs:927` | 572,022,128 | 545.523 | 1.140 |
| + full 2048-window draft K/V, 5 layers × 2 planes × 8 heads × 2112/2048 × 136 B | 594,304,368 | 566.773 | **1.184** |
| + 8-row logits write and top-k read (6.43 MB × 2) | 607,108,080 | 578.983 | 1.209 |

**Working floor: 1.18 ms/step; a 95 %-of-floor draft CB is ≤ 1.25 ms @ 502 GB/s.** If the pillar is
scoped to drafter weights only, the corresponding target is 0.505/0.95 = **0.53 ms**.
Per-layer backbone is 46.07 MB (43.94 MiB); `fc.weight` alone is 22.56 MB; the 8-row head is the single
largest stream (303.67 MiB), already measured at 491.8 GB/s with `mmv6` (`kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md`).

## 2. Why the current round is far from that floor

- **121 commands, ~121 full barriers per draft CB.** `record_dflash2` (`dspark.rs:866-949`) issues
  `1 rewind + 1 handoff + 5×22 layer commands + 6 head/selector commands + 3 copies = 121`.
  `Rec` starts every command with `pending = true`, and `Rec::dispatch`/`copy` set a barrier after every
  command when `grouped == false` (`gpu.rs:799-808, 872-890, 943-968`). No `group_begin*` exists in the
  DFlash-2 path. At even 2–3 µs/barrier that is ~0.25–0.36 ms of pure serialization before math.
- **Matvecs are not on the kernel that reaches the roofline.** `k8.n = DBLOCK = 8`, `AUX_PF_FAM` unset,
  so `mmv_l` picks tuned `mmv/mmv3/mmv4/mmv6/mmv7` per shape (`engine.rs:1540-1587`). Cached v20 choices:
  - Q8_0 (fmt 2): `fc.weight` (k9216,m2304) = **4004** mmv7 w4; `blk.0.attn_q` (k2304,m4096) = **4008** mmv7 w8;
    `blk.4.ffn_down` (k6912,m2304) = **4004**; but `blk.0.attn_k/v` (m1024), both conv weights (m576) and
    `selector.hidden` (m256) = **0** (plain `mmv`).
  - IQ4_NL (fmt 10): `q/k/v`, `attn_output` = **4** (mmv3 R4); `ffn_gate/up` (m6912) and `ffn_down` (k6912) = **0**.
  - **No `mmv6` (3000+) choice exists for any draft shape.** mmv7 cannot take IQ4_NL (`gpu.rs:673-676` accepts
    fmt 0..=5 only). mmv6 supports IQ4_NL and is the kernel measured at 94–99 % of DRAM on large streams;
    the IQ4_NL draft weights are therefore running on kernels not proven at the roofline.
  - `gemm_mmq` is **not eligible** at W=7: `gemm_min() = 16` and `pf_fam("dense")` defaults off; forcing it
    pads 8 rows into a 64-row A256 tile (8× wasted work) for a DRAM-bound problem — reject unless an A/B pays.
  - mmv6 candidates must use the production wave-1 flags **UNR=1 + XLDS=0** (`ch = 3600 + waves`);
    `gpu.rs:mmv6_spec_tl` still defaults to UNR=0/XLDS=2 for legacy choices.
- **Attention is not the bandwidth problem.** DFlash-2 has QH=4 ⇒ NP=32, LDS ≈ 48 KiB
  (`QS[32][32]` vec4 + `S[32][256]` f32) ⇒ 1 WG/CU. At depth the grid is
  `(nch_swa = 9) × 8 kv heads = 72 WGs/layer`; at positions < 2048 it is **8 WGs/layer**, far below 80 CUs.
  `CHERRY_DSPARK_F16S=1` halves LDS to 24 KiB but does **not** increase the 72/8 WG count, so it cannot add
  parallelism; measured on stock DSpark: neutral at 32k, **+18 % worse at 300 tokens**, and it changes draft
  ids (`kernel-kb/records/2026-11-28_l025-dspark-attn-lds_attempt01.md`, LOG L-025). Keep OFF.
  The partition already uses `gl_SubgroupSize`, so it is wave-size safe.
- **Selector is a single serial workgroup**: 7 slots × (2 barriers + dot barrier + reduce barrier + writer
  barrier) ≈ 35 barriers, 256 threads, ~62 KB of codebook traffic. `topk=32` vs 16 is not a DRAM lever;
  T=1 logs (`/tmp/bench_q8_T1_k16.log` vs `_k32.log`) show no consistent throughput win for 16.
- **Two fences per round in the default configuration.** `CHERRY_ADAPTIVE_W=0.45` makes
  `handoff_on()` false for DFlash-2 (`engine.rs:4884-4888`), so `serve.rs:887-897` does
  `spec_draft_round` (submit + `gpu::wait` + `dids` readback at `engine.rs:5247-5265`), reads confs from
  BAR, picks W, then submits verify and waits again. L-027 measured a **4–6 ms/round** host-tax opportunity
  on the older stock drafter. Fixed-W7 sweep logs imply draft+host ≈ **8–11 ms/round**
  [INFERENCE: (wall/round ≈ 44–47 ms, from `drafted/7` rounds in `/tmp/sweep_df2_w7_fix.log`) −
  measured n=8 verify 36.4 ms; GPU-only draft ≈ 5–7 ms]. That is **7–9× the 1.18 ms floor**.
  Confirm with `AUX_PROF=1` before claiming a number.

## 3. Ranked optimization plan (highest payoff / risk first)

| # | Lever | Exact change | Expected | Gate |
|---|---|---|---|---|
| 1 | Put IQ4_NL draft GEMVs on mmv6 | Force per-shape tuned `mmv6` (UNR1/XLDS0, `ch=3601/3602/3604`) for all fmt-10 draft weights; keep mmv7 for Q8_0 big rows; try mmv4/mmv7 for the four Q8_0 small rows currently choice 0 | 1–3 ms off draft GPU **[INFERENCE]** | draft-kernel A/B + spec-check 0 flips |
| 2 | Remove ~22 barriers with RAW-free groups | `rec.group_begin_t` around Q/K/V mmv, NR q/k, gate/up, and the three final copies | 0.1–0.3 ms | `AUX_NO_GROUPS` diff + spec-check |
| 3 | Device-side adaptive W + one-fence round | Fold W choice into `dflash2_select`, drive verify tick/rows on device, extend handoff to sampled DFlash-2 | 2–4 ms/round **[INFERENCE]** | full G3/G4 + sampled KL/acceptance |
| 4 | Fuse draft elementwise tail | `conv(mode 1) + ew` and `act` epilogues | 0.1–0.3 ms | draft-tensor bit-diff |
| 5 | Selector / attention micro-tuning | Only after profile: wave32 `dspark_merge`, topk 16, attention split — each behind a toggle | <0.1 ms each | profiler must show top-3 stage |

### 1. mmv6 for the 8-row block diffusion (do this first)

- In `dspark.rs`, route `record_dflash2`'s `k8.mmv(...)` calls through a new
  `K::mmv_forced(..., ch: tune::Choice)` that reuses `mmv_pipe` + the exact `mmv_l` push layout, behind
  `CHERRY_DRAFT_MMV6=1` (default OFF until measured). Tag labels `draft_q/k/v/o/gate/up/down/conv/hsel`
  so `AUX_PROF=1` reports them separately.
- Tune the exact shapes, not the model shapes: `f10-k2304-m6912-rb1296`, `f10-k6912-m2304-rb3888`,
  `f10-k2304-m4096-rb1296`, `f10-k4096-m2304-rb2304`, `f10-k2304-m1024-rb1296`, and Q8_0
  `f2-k2304-m{1024,576,256}-rb2448`. Sweep `ch = 3601, 3602, 3604` (flags 6 = UNR1 + XLDS0;
  `gpu.rs:695-711`) plus the current 0/4; also `4002/4004` mmv7 for Q8_0 small rows.
- Keep the reduction order bit-stable per kernel (mmv6 variants are bit-identical by construction), but
  draft ids may change because the previous kernel had different rounding. Re-gate acceptance: greedy
  `spec-check` 0 mismatches at widths 0/1/4/7 and prompt 300/2040, sampled acceptance within ±1 pp over
  ≥128 steps. Flip default only if draft GPU time drops ≥5 % with equal acceptance.
- Explicit non-goal: `gemm_mmq`/`gemm_mmq_v5` A256 at 8 rows. Do not set `AUX_PF_FAM=dense` in production;
  if tested, require ≥10 % win to overcome the 64-row tile padding.

### 2. Group the independent dispatches

- In `record_dflash2` (`dspark.rs:891-923`), wrap:
  - the three QKV `mmv` calls (`dspark.rs:895-897`: q/k/v) in `group_begin_t("df2_qkv")`/`group_end()`;
  - the two `dspark_nr` dispatches (898–903) in `"df2_nr"`;
  - `ffn_gate` + `ffn_up` mmv (915–916) in `"df2_gu"`;
  - the three final `rec.copy` calls (946–948) in `"df2_copy"`.
  All are RAW-free inside their groups; each group ends before any consumer. Respect `gpu.rs:761-762`:
  never put a copy and a write to the same buffer in one group.
- This removes 2 + 1 + 1 = 4 barriers/layer × 5 + 2 final = **22 full barriers/draft**. Add
  `CHERRY_NO_DF2_GROUPS=1` to force old behavior. Verify with `AUX_NO_GROUPS` bit-diff and `spec-check`.

### 3. Kill the second fence (adaptive-W device handoff)

- `dflash2_select.comp` already computes the seven T=1 confidences into `out_q[224..230]` and reads
  `sel_ctl` temperature/draws. Add one device-written word (e.g. `out_q[231]` or `sel_ctl[10]`) holding
  `adaptive_w_select` applied on-device with the same threshold/util curve (`dspark.rs:215-243`).
- Extend the L-027 handoff pattern to DFlash-2 sampled path: verify CB reads the device-written W from BAR
  for tick/row words, and H2 consumes the already-resident `cand_dev`/`dids_dev` plus `out_q` q-vectors
  for `spec_accept`. Then one submission `[draft+H3] [verify+H1/H2]` with one fence replaces today's two.
- Fallback if sampled H2 is too large: keep host W selection but batch the confs read with `dids` in the
  *same* post-draft BAR read (already possible — `out_q_rb` is mapped), removing a redundant copy only.
  Do not claim a host win for that; the real win is the single fence.
- Measure with `CHERRY_SERVE_TIME=1` (per-window split) and `AUX_PROF=1` (per-kernel ns).

### 4. Fuse the small elementwise tail (after 1–3)

- `dflash2_conv.comp` mode 1 (residual add) currently writes `conv_out`, then `ew(mode 1)` adds `cur`
  (`dspark.rs:910-911, 921-922`, 10 dispatches over 5 layers). Add a mode 3 that takes `cur` as a fourth
  pointer and writes `cur = cur + conv(x, base)` directly; keep the exact add order.
- Fuse `dspark_act.comp` into a dense pair-GEMM epilogue (gate/up rows paired like mmv6's MoE SITU path)
  only after the mmv6 A/B — it removes 5 more dispatches but changes draft rounding; re-gate acceptance.

### 5. Things deliberately NOT recommended

- `CHERRY_DSPARK_F16S=1`: no WG-count gain (72/8 WGs), previously slower; reopen only if profile shows
  attention >20 % of draft GPU **and** `nch_swa ≥ 18`.
- Wave32 on `dspark_attn`/`dflash2_select`/`topk`: single-WG or subgroup-agnostic code; no occupancy
  headroom. `dspark_merge` is wave32-safe (128 threads, no subgroup ops) but needs a shaderstats + A/B
  gate like `attn_merge` before any toggle.
- `CHERRY_DFLASH2_TOPK=16`: codebook traffic is 62 KB → 32 KB; no floor impact; existing T=1 A/B mixed.
- Any change to target verify numerics, KV formats or commit logic. All wins must stay on the drafter side
  so the committed stream remains bit-identical by construction.

## 4. Verification protocol (coordinator-owned; this worker ran none of it)

1. Exclusive GPU (service stopped): `AUX_PROF=1 <binary> ... spec-check --draft
   /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf --draft-max 7
   --prompt 300 --gen 128`; record per-kernel ns for `draft_*`, `dspark_attn`, `dflash2_select`, `topk`, `head`.
2. Wall: 16+ rounds median, `CHERRY_SERVE_TIME=1`, both `CHERRY_ADAPTIVE_W=0.45` (default) and `0`.
3. Correctness: `spec-check` widths 0/1/4/7 at 300 and 2040, greedy 0 mismatches; sampled stream KL /
   acceptance within noise; `selftest --filter dflash2`; shader `glslc --target-env=vulkan1.3` + `spirv-val`.
4. Each attempt gets a `bespoke-infer/kernel-kb/records/2026-11-30_dflash2-*_attemptNN.md` entry
   (schema: README) with measured latency and verdict; default flips only on a measured win; update
   `engine/LOG.md`, README's Best Known Default Config and the ledger entry.
