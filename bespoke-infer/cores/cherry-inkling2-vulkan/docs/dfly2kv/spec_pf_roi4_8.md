# Prefill ROI #4–#8 — implementation specification

Status: **spec only**. No repo file was edited and no GPU binary was run for this document. Line numbers are from the
working copy read on 2026-12-01; anchor by symbol if the file moved. Scope: `bespoke-infer/cores/cherry-inkling2-vulkan`
(gfx1030 / RX 6900 XT), prefill only. Sources: `scratch/prefill_audit_non_gemm.md` (R3/P2, R5/P4),
`scratch/prefill_audit_attn.md` (R4, R5, R6), `kernel-kb/{index.md,deadends.md,hardware/gfx1030/subgroups.md,hardware/gfx1030/membw_and_matvec_baseline.md,README.md}`.

## 0. Hard facts and conventions

- Wave64: `g.pipe()` forces `required_subgroup_size(64)` (`engine/src/gpu.rs:440`); `g.pipe_w32()` forces 32 (`:482`).
  A 256-thread WG has **4** subgroups, never 8 (`hardware/gfx1030/subgroups.md`). All new paths use `g.pipe` only.
- Streaming roofline 507 GB/s, cached tensors up to 771 GB/s (`hardware/gfx1030/membw_and_matvec_baseline.md`).
- Replay: recorded CBs freeze grids, pushes and pipe specs. Any toggle that changes a dispatch set/grid/spec **must**
  be boot-time (LazyLock or strict parse once) **and** ride the replay key (`engine.rs:4861-4904`, `:4937-4951`).
  `K.arms` and `arms_for()` are currently `u8` with bits 0..6 used; **widen both to `u16`** and retype
  `ARM_ROUTER_GEMV1=1<<4`, `ARM_ATTN_FUSE=1<<5`, `ARM_CONV_KV_ROPE=1<<6` (`engine.rs:543-550`, `:2011`, `:4897`).
  New bits: **7** conv-commit grid, **8** qkvr 4-row, **9** prefill f32-source, **10** qsa mean staging.
  In-process arm sweeps require `AUX_NO_REPLAY=1` (deadends.md line 52).
- Bit-identity contract: ROI #4/#5/#6/#8 are byte-for-byte on all outputs; **ROI #7 is not** — removing the f16
  round-trip makes prefill attention strictly more accurate, so it needs the 4-case KL/top-1 gate. Decode, KVarN seal
  and spec=2 verify paths remain untouched in every ROI.
- No default flips in the implementation commit. Every toggle starts at the legacy arm; a default flip is a separate
  commit after the paired A/B. Gate order per ROI: **G0** build + `spirv-val` + `RADV_DEBUG=shaderstats` (0 spills)
  → **G1** selftest → **G2** bit-difference/KL oracle → **G3** paired wall A/B → **G4** kernel-kb record + engine
  `LOG.md` + ledger entry.
- GPU protocol for all gates: live service stopped, `flock /mnt/barbara/bespoke/gpu.lock`, one engine, fresh process
  per arm (boot-time env), `AUX_PROF=0` for wall time, `AUX_PROF=1` only for per-label attribution, ≥6 interleaved
  reps per arm with medians/CI. Real-data prompts ≤131072 (dense prefill wedge, deadends.md line 50). Watch
  `journalctl -k` for GPUVM faults/ring resets.

| ROI | Toggle (strict parse, boot-time) | Default | Replay bit | Files/lines |
|---|---|---|---|---|
| #4 | `CHERRY_CONV_COMMIT_GRID` (`0|1`) | `0` | 7 (+`nrun` in key) | `engine/src/engine.rs:1983-2014, 3279-3345, 4766-4799, 4807-4851, 4863-4904, 4937-4951`; `shaders/conv.comp:70-81` |
| #5 | `CHERRY_CONV_KV_ROPE` (existing `0|1`) widened to prefill; `CHERRY_QKVR_ROWS` (`0|1`) | `0` / `0` | 6 (reused) / 8 | `engine.rs:251-291, 3550-3582, 3616-3644, 4894-4902`; `shaders/qkvr.comp:5, 18-32, 49-91`; `shaders/conv_kv_fused.comp:110-136` |
| #6 | `CHERRY_SITU_Q8_WGS` (`0|144|256`; `0`→256) | legacy 256 | none (prefill-only; pipe spec key) | `engine.rs:228-235, 4398-4424`; `shaders/situ_q8.comp:12, 23-61` |
| #7 | `CHERRY_PF_F32SRC` (`0|1`) | `0` | 9 | `engine.rs:1046-1058, 3721-3739, 3987-4034, 4131-4135`; `shaders/{kv.glsl:27-34, kvq.comp:10-121, kv_commit.comp:6-32, attn_pf.comp:27-36, 175-201}` |
| #8 | `CHERRY_QSA_PF_MEAN` (`0|1`) | `0` | 10 | `engine.rs:3664-3680`; `shaders/qsa_k.comp:28-45, 60, 88-105, 160-187` |

---

## ROI #4 — conv mode-1 commit grid: launch runs, not rows

**Problem.** `conv_mode(..., only=1)` dispatches `(ceil(ch/256), k.n, 1)` (`engine.rs:4797`) while
`conv.comp:79-80` commits only when `i == row - row_r0 == 0`. At n=2048, 2047/2048 WGs early-return, twice per visit ×
48 visits. The fused K/V twin has the same grid (`conv_kv_fused_mode`, `engine.rs:4850`).

**Host changes.**
1. Add `nrun: u16` to `K` (`engine.rs:1983-2014`), `RoundPlan` and `segment_cb`/`record_into` signatures. Compute it in
   `plan_batch` (`engine.rs:5437-5507`) from `batch.rows` runs (same walk as the `qsa` count), cap at `CONV_RUN_CAP=64`;
   above the cap set the arm inactive and keep the old grid.
2. Add helper next to `qsa_k_grid_tight()` (`engine.rs:81-88`):
   `fn conv_commit_grid() -> bool` — strict `CHERRY_CONV_COMMIT_GRID` `0|1`, default `0`, LazyLock.
3. In `conv_mode` (`:4797`), for `mode == 1 && k.pf() && conv_commit_grid() && k.nrun <= 64`, use
   `grid = (ch.div_ceil(256), k.nrun as u32, 1)`; otherwise the verbatim old grid. Apply the **same** rule at
   `conv_kv_fused_mode:4850` (mode 1) so ROI #5's prefill path does not keep the waste.
4. Put `nrun` in the replay-key tuple (`engine.rs:4950-4951`) and set bit 7 in `arms_for` when either reduced grid is
   active; otherwise a CB recorded for one run layout replays with a stale `grid.y`.

**Shader change (`conv.comp`).** Add `layout(constant_id = 0) const uint RUNGRID = 0u;` and include `RUNGRID` in the
`conv` pipe spec (`g.pipe("conv", &[rungrid])` at `:4770` and the fused pipe gets its own equivalent constant only if
its grid is reduced). In `main()` (`:70-81`):
- `RUNGRID == 0`: keep `r = gl_WorkGroupID.y`, `seq/r0/ns` from row `r`, mode-0/2 bodies verbatim.
- `RUNGRID == 1`, mode 1: `q = gl_WorkGroupID.y`; `if (q >= U32(p.tick).v[1]) return;` (tick word 1 is `nseq`,
  written at `engine.rs:3342`); find `r0` by `uint r0=0; for (uint s=0u; s<q; ++s) r0 += row_nseq(p.tick, r0);`
  with `if (r0 >= tick_n(p.tick)) return;`; then `seq = row_seq(tick,r0)`, `ns = row_nseq(tick,r0)` and call the
  unchanged `commit(r0, seq, ns, c)` (`:58-68`). One state write per (sequence, channel), same `seq` index, same
  `xin()` operand order and same `coff` → bit-identical. No LDS, no barriers, no subgroup ops.

**Invariants / decode.** Gate is `k.pf()` only (plus fused twin). Decode (`n<=CTL_GROUP_ROWS`, mode 2) and spec verify
(mode-2 grid special case) never see `RUNGRID=1`. Mode 0 is untouched. State/history arrays and `conv_state` layout
unchanged.

**Gates.** G1: new `selftest --filter conv_commit` fixture using ticks `[(0,0,3)]`, `[(0,0,3),(1,4,2)]` and
`[(seq_i,pos_i,1) ...]` for i=0..8: run mode-0 then mode-1 with grid `n` vs grid `nrun`, compare `state`, `y` and
`hist` bytes → **0 bit diffs**, including the >64-run fallback. G2: `selftest --filter conv_kv_fused` and
`conv_kv_rope` unchanged (0 diffs). G3: `AUX_PROF=1` label `conv` at 4k chunk 2048 before/after (expect ~31→20–22 ms
per the audit), other labels must not move; `AUX_PROF=0` paired 4k/16k/32k prefill wall ≥2 % win. Decode cell
`bench-ram 2040 --steps 64` `W=0,3` within noise; `spec-check --widths 0,1,3,7` 0 mismatches. G4: kernel-kb record
with grid/WG counts and LOG entry.

---

## ROI #5 — arm conv K/V fusion on prefill, then 4 rows/WG in qkvr

**5a Arming (zero-shader-change).** `conv_kv_fuse_arm` (`engine.rs:288-291`) drops `!k.pf()` and
`!(k.n >= 2 && pf_fam("attn"))`, keeping `conv_kv_fuse() && conv_kv_rope() && !k.emu && !attn_pf_off() && !skip("conv")`.
At `:3563` `kv_fuse` then becomes true on prefill; `conv_kv_fused_mode` gets `kv=1` (`:3576`, `:4840-4845`) and
qkvr gets spec word `KV=0` (`:3623`). `conv_kv_fused.comp:110-136` already contains the bit-exact K clip/FWHT and V
rmsnorm/FWHT; its mode-0/1 state order is unchanged. Keep `CHERRY_CONV_KV_ROPE` strict `0|1`, default `0` — this is the
A/B. Replay bit 6 (`engine.rs:4897`) is now set on prefill too; do **not** reuse the old off-arm CB. `afuse`
(`engine.rs:3564-3566`) stays independent; `CHERRY_ATTN3_QB` is not part of this ROI.

**5b qkvr 4 rows/WG.** `qkvr.comp` currently launches `(n, 64, 1)` (`engine.rs:3644`) with 64 lanes/row.
- Shader (`qkvr.comp:5, 18-47, 49-91`): `layout(local_size_x_id = 1) in; layout(constant_id = 1) const uint ROWS = 1u;`
  Pipe spec becomes `[KV, ROWS]` (id 0 already `KV`, `:9`). Define `uint lane = gl_LocalInvocationID.x & 63u;`
  `uint row = gl_WorkGroupID.x * ROWS + (gl_LocalInvocationID.x >> 6u);` `if (row >= tick_n(p.tick)) return;` and
  replace every `gl_LocalInvocationID.x` used as a lane index in `clip_head`, `fwht` and the emu block with `lane`.
  **Critical:** `wg_sum` (`common.glsl:60-70`) reduces over the *whole workgroup*; with 4 rows it would mix rows.
  Use `float row_sum(float x) { return ROWS == 1u ? wg_sum(x) : subgroupAdd(x); }` in `clip_head`/V rmsnorm. With
  `ROWS==1` and `g.pipe`'s wave64, `wg_sum` returns `subgroupAdd` (`gl_NumSubgroups == 1`), so the old bit pattern is
  preserved; with `ROWS==4` each 64-lane subgroup is exactly one row, so `subgroupAdd` is the identical reduction.
  `fwht`'s XOR masks 1..32 and `barrier()` around clip→FWHT stay unchanged and are wave-private (one row per
  subgroup). No LDS arrays are added; no cross-row barrier is needed (rows write disjoint q/k/v/r addresses).
- Host: `let rows = if conv_kv_fuse_arm(k) && qkvr_rows() { 4 } else { 1 };` with `fn qkvr_rows()` strict
  `CHERRY_QKVR_ROWS` `0|1`, default `0`; pipe `g.pipe("qkvr", &[(!kv_fuse) as u32, rows])`; grid
  `(k.n.div_ceil(rows) as u32, 64, 1)` — heads stay 64 (Q 0..23, K 24..31, V 32..39, R 40..63), K/V heads are simply
  absent when `KV=0` but the 64-head grid is kept so `head` mapping/tau/layout never changes. Selftest pipe spec sites
  (`selftest.rs:7227, 7341`) get the second word too (`[1,1]` / `[1,rows]` as appropriate).
- Replay bit 8 set iff `rows == 4`.

**Barriers/subgroup/LDS invariants.** One wave64 subgroup owns exactly one row; `lane` is 0..63; `subgroupShuffleXor`
masks never cross a row; `barrier()` before `fwht` is retained; `emulator` (`k.emu`) never takes `ROWS=4`. No change to
conv state commit ordering (ROI #4 reduces WGs, not writes).

**Decode invariance.** The only decode-visible change is when `CHERRY_CONV_KV_ROPE=1` (a previously validated decode
arm, record `2026-12-01_conv-kv-rope-decouple`); with `=0` every decode dispatch is verbatim. `ROWS=4` is gated on the
widened prefill predicate, never on `!k.pf()`.

**Gates.** G1: extend `--filter conv_kv_rope` with a 4-row arm: run qkvr `ROWS=1` and `ROWS=4` on the same
q/k/v/r + clip/rot inputs, compare all output bytes → **0 diffs**, with `KV=1` and `KV=0` both covered; verify
`gl_SubgroupSize == 64` via a one-line probe in the fixture. G2: `--filter conv_kv_fused` 0 diffs, `--filter kv`
0 FAIL, `--filter ckpt` bit-identical replay, `spec-check --widths 0,1,3,7` at 300/2040/deep32768 0 mismatches.
G3: `AUX_PROF=1` `qkvr` 22.98→~10 ms, `conv` unchanged in the fused arm; paired 4k/16k/32k prefill wall; decode
2040/32768 `W=0,3` ≤ +0.05 ms/step. G4: record for arming and for WG fattening (separate measurements).

---

## ROI #6 — situ_q8: exact F-aligned workgroup, 0% idle

**Problem.** `situ_q8.comp:12, 26-28`: 256 threads, `i = t*8`; F=1152 → only t<144 active (112/256 = 44 % idle).

**Correct fix (use this).** 1152 = 36 Q8_1 blocks × 32 values = **144 threads × 8 values**, where each 4-lane quad
still owns one 32-value block (`blk = t>>2`, 0..35). Change `situ_q8.comp` to
`layout(local_size_x_id = 1) in; layout(constant_id = 1) const uint WGS = 256u;` and pass `&[wgs]` to
`g.pipe("situ_q8", &[wgs])` (`engine.rs:4418`); `helper fn situ_q8_wgs()` parses `CHERRY_SITU_Q8_WGS` strictly as
`0|144|256`, default `0`→256 (legacy). For `wgs=144`, keep `i = t*8` and `blk = t>>2` verbatim; add
`if (blk >= p.F / 32u) return;` before the loads as a guard for any future F ≠ 1152 (host still asserts
`p.F % 32 == 0 && p.F <= 2048`, `engine.rs:4407`). Dispatch grid stays `(1, n*top_k, 1)`.

**Why not 192.** `192*6 = 1152` only if each thread owns 6 values, but a Q8_1 block is 32 values owned by a 4-lane
quad with 8 values/lane; 192 threads make 48 quads for 36 blocks, so `i=t*6` breaks block boundaries (24 values/quad)
and `blk=t>>2` goes out of range at t≥144. A 16-lane-per-block redesign would change the f32 `sum` reduction order,
breaking bit identity. Record the rejection in `kernel-kb/deadends.md`; do not silently substitute it.

**Q8_1 reduction invariants (verify explicitly).** Per lane: `mx = max(|v[0..7]|)`, `sum = Σv[0..7]` in ascending
index order (`situ_q8.comp:40-44`). XOR masks 1 and 2 (`:46-49`) must stay inside a 4-lane quad; quad boundaries at
multiples of 4 align with wave64 boundaries, so the last partial wave (16 active lanes, threads 128..143) still has
intact quads. `dx = mx / 127`, `inv`, `round`/clamp to [-127,127], `pack4` (`:50-57`) unchanged; `part == 0`
stores `dx` and `sum` at `dst+32/36` (`:58-61`). All stores remain 16-B aligned: 40-B blocks, plane stride multiple
of 16. Result: **0 bit diffs** in every xq block; 144 threads all do work, 3 wave64 waves with the last one partial
(75 % wave-slot utilization but 0 idle shader threads) — measure whether that pays; keep opt-in if flat.

**Decode invariance.** `situ_q8` is prefill-only by construction (`engine.rs:4407`); decode `situ`, mmv6/mmv7 situ
epilogues and `dn_xq` consumers are untouched. No replay bit needed (no recorded decode CB changes).

**Gates.** G1: new `selftest --filter situ_q8` (mirror the Q8_1 model in `rmsnorm_xq_check`, `selftest.rs:6573-6695`):
F=1152, pairs n=1/4/64, beta/lb varied, run WGS 256 vs 144 and compare xq bytes → **0 diffs**, 0 nonfinite;
`RADV_DEBUG=shaderstats` both arms: 0 spills, report VGPR/LDS. G2: `--filter gemm_mmq` and `--filter kv` unchanged.
G3: `AUX_PROF=1` `situ_q8` ~13.05→~7.5 ms at 4k/2048; paired 4k/16k prefill wall; decode unchanged (no cell needed
beyond `spec-check` sanity). G4: record + deadend line for 192.

---

## ROI #7 — delete the prefill f32→f16→f32 KV round-trip

**Problem.** `kvq` (`engine.rs:3722-3724`, `shaders/kvq.comp`) quantizes f32 K/V to f16 batch cells (fmt 7); `attn_pf`
immediately dequantizes them, and `kv_commit` (`engine.rs:4132-4134`) re-quantizes them into pool cells. 3.84 ms +
1.2 GB + one WAR barrier per prefill pass.

**Source-f32 spec bit.** Add `layout(constant_id = 5) const uint SRC32 = 0u;` in `kv.glsl:27-34` (ids 0..3 are
KQ/VQ/KVB/VVB; id 4 is attn_pf's `FP16`, `attn_pf.comp:27` — do not collide). Pipe spec vectors become
`attn_pf: [kf,vf,kbf,vbf,fp16,src32]`, `kv_commit: [kf,vf,kbf,vbf,0,src32]`; `kvq`, `attn3`, `attn_qsa`,
`KvFmt::spec` (`engine.rs:1046-1058`) stay 4 words. `CHERRY_PF_F32SRC` strict `0|1`, default `0`, boot-time; bit 9
in `arms_for`; `src32 = pf && CHERRY_PF_F32SRC=1`.

**Shader/host changes.**
1. **Extract, don't rewrite:** move `kvq.comp:43-121` (amax/amin/maxv, `d` with the f32 divisor, `packHalf2x16`
   scale store — RADV truncates toward zero per `packhalf_rounding.md`) into a shared include `shaders/kvq_shared.glsl`
   called by both `kvq.comp` and `kv_commit.comp`. Keep the expression order and `packHalf2x16` calls byte-for-byte;
   only the source and destination addresses differ.
2. `attn_pf.comp:183-189` (the `kpos >= sealed` batch_plane branch): when `SRC32 != 0 && kpos >= base`, read the
   eight vec4 slices directly from pushed `p.k` / `p.v` rows (`row*1024 + kvh*128 + l8*32`), using the same `l8`
   slice mapping as `kv_row8`; otherwise execute the unchanged `batch_plane` path. Add `.p(b.k.addr).p(b.v.addr)` at
   the end of `pushp` (`engine.rs:3998-4022`; length 136→152 B, assert it) and the same two pushes in
   `selftest.rs:5140-5144`.
3. `kv_commit.comp:17-31`: when `SRC32 != 0`, set `fmt = kv_fmt_b(kv)` (pool format), load the 32 f32 values from
   `p.k`/`p.v` row `r`, kvh `w/dw`, call the shared quantizer and store into `dp`/`bat_scale(dp,...)`. Add
   `.p(b.k.addr).p(b.v.addr)` to `pushc` (`engine.rs:4133`). Batch f16 planes are not read on this arm.
4. Host skip: at `engine.rs:3722-3724`, dispatch `kvq` only when `!src32` (keep `kv_tail` at `:3725-3739` unchanged —
   it already reads b.k/v f32 and writes the f16 tail). Keep `reltab` and `kv_commit` dispatch order/barriers.

**Seal/decode invariance (hard gates).** `kv_tail.comp` writes the tail ring from b.k/v f32; `kvarn_seal.comp:3,127-132`
reads **only** that f16 tail ring, never `bkv` → KVarN seal bytes unchanged. `KvFmt::spec` still maps KVarN full slots
to batch fmt 7 (`engine.rs:1046-1058`) and `kv.glsl:14-15` still documents the exact-f16 spec=2 verify contract; no
decode visit sets `SRC32`, so `spec_check`/verify batch cells and `VVB/KVB` remain byte-identical. Record
`2026-11-28_spec-kvarn-verify-drift` forbids touching this path.

**Numerics.** This ROI is *not* bit-identical: f16 round-trip removal changes prefill keys and pool bytes by up to the
f16 quantum. Gate on 4-case prefill KL ≤ the audit's 2.9e-4 band and top-1 == 1; no tolerance widening.

**Gates.** G1: extend `--filter kv`: `pf_case` with `SRC32=1` checked against a CPU mirror that reads the f32
source (and the legacy arm still 0 mismatches); `commit_check` with `SRC32=1` checked against the CPU quantizer on
f32; `kvq` byte fixture (`selftest.rs:5960-6006`) still 0 diffs for all 8 formats. G2: `kvarn_acc` fixtures
(fmt 14/16/18, gauge 0/1, `--filter kv`) 0 diffs; `--filter ckpt` replay; `k2_gate.sh` across deployed KVarN/KV
recipes; `spec-check --widths 0,1,3,7` at 300/2040/deep32768 and `spec-mt` → 0 mismatches; 4-case `forward` KL
(top-1 == 1). G3: `AUX_PROF=1` `kvq` disappears (3.84→0), `attn_pf` drops, `kv_commit` traffic halved; paired
4k/16k/32k prefill wall. G4: record noting both the KL delta and the untouched seal/verify evidence.

---

## ROI #8 — qsa_k QKB==1: staged 4-row mean + 4× e unroll

**Problem.** `qsa_k.comp:160-187`: each of 128 lanes per block recomputes `(x0[e]+x1[e]+x2[e]+x3[e])*0.25` for all
1152 e-pairs with 4 redundant scalar global loads per iteration; 6.12 ms over 8 visits.

**New arm.** `CHERRY_QSA_PF_MEAN` strict `0|1`, default `0`, boot-time; replay bit 10. Only the non-sliced prefill
branch (`engine.rs:3676-3679`) changes: pipe spec `[i, mean ? 5 : 1]`; grid stays `(8, ny, 1)` with `ny` unchanged.
`QKB = 2/3/4` (decode) and `QKB = 0` (KT) are compiled from the same shader but their bodies are not edited.

**Shader (`qsa_k.comp:60, 88-105, 160-187`).**
1. Add `shared float mean[2][NE];` next to `red[4]` (`:60`): 2×2304×4 = 18,432 B + 16 B ≪ 64 KiB. `half = t>>7`
   (0 = block A, 1 = block B), `d = t & 127u`.
2. Stage once per block: for `j = 0..8`, `uint e = d + 128u*j` (< NE = 2304); compute `src[0..3]` exactly as
   `:99-105` for the block's `b`; `mean[half][e] = act ? (F32(src[0]).v[e] + F32(src[1]).v[e] +
   F32(src[2]).v[e] + F32(src[3]).v[e]) * 0.25f : 0.0;` — same operand order and `*0.25f` as the old per-e code.
   Then **one** `barrier()` (the old code has one barrier after `red[]`; the new one precedes the dot loop).
3. Replace `:163-173` with `[[unroll]] for (uint e = 0u; e < NE; e += 4u)`, four ordered steps k=0..3:
   `float m0 = mean[half][e+k], m1 = mean[half][e+k+1u];` and `acc += m0*w0 + m1*w1` where `w0/w1` are the
   two f16 weights for lane d, e+k. Load weights with `U4` (`kv.glsl:27`, 16-B aligned):
   `uint g = d >> 3u; uvec4 q = U4(wk + uint64_t(e+k)*256ul + uint64_t(g)*16ul).v[0];`
   `uint hw = (q[(d & 7u) >> 1u] >> (16u*((d & 7u) & 1u))) & 0xffffu; float w = unpackHalf2x16(hw).x;`
   (lane d uses same dim as before: pair index `d>>1`, half `d&1`). NE % 4 == 0; no tail scalar path.
   Keep `acc` a scalar f32 dependency in ascending e order; use `precise` if RADV reassociates the unrolled chain.
4. `red[t>>6] = subgroupAdd(act ? acc*acc : 0.0)` (`act` false writes 0 as before), `barrier()`, and the
   `halfA ? red[0]+red[1] : red[2]+red[3]` RMS/f16-store epilogue (`:174-187`) stay verbatim. So wave→red mapping,
   subgroupShuffleXor(y,1) lane pairing and `kc` store addresses are unchanged.

**Invariants / decode.** One 64-lane subgroup per half-block; 4 lanes' worth of work per lane is ordered, not reduced;
LDS has no cross-half writes; two barriers total per QKB=5 dispatch (mean publish, red publish). No change to
`QKB==2` (decode partials, 288 dims/slice, grid.z=8) or `QKB==3/4` (finalize/KT fold), including their grid and
`kps` addressing.

**Gates.** G1: extend `qsa_k_case` (`selftest.rs:5680-5860`, filter `kv`/`qsa_qk`) with a `QKB=5` arm on the same
runs/ticks (n=11, straddling tail, pos0 3/6, multi-run) and require **0 bit diffs** in `kc` f16 bytes against `QKB=1`;
capture `QKB=0/2/3/4` outputs byte-for-byte from the baseline. `RADV_DEBUG=shaderstats`: 0 spills, LDS ~18.5 KiB,
report occupancy. G2: `--filter kv` 0 FAIL, `--filter ckpt`, `spec-check --widths 0,1,3,7` 0 mismatches (QSA indexer
feeds decode selection). G3: `AUX_PROF=1` `qsa_k` 6.12→~2.0–2.5 ms at 4k/2048; paired 4k/16k and 32k/131k
prefill wall; decode 2040/32768 `W=0,3` ≤ +0.05 ms/step. G4: kernel-kb record with instruction-count/LDS evidence.

---

## 5. Landing checklist (all ROIs)

1. Five independent toggles + five independent records; no combined default flip. If an A/B is flat or slower, leave
   the toggle off (or revert per rule 4 of `CLAUDE.md`) and write the measured result in `kernel-kb/deadends.md`.
2. `cargo build --release -p cherry-inkling2-vulkan` under the GPU lock; `glslc`/`spirv-val` on all edited shaders;
   `RADV_DEBUG=shaderstats` for each new spec variant (0 spills).
3. Selftests: `--filter conv_commit`, `conv_kv_fused`, `conv_kv_rope`, `situ_q8`, `kv`, `qsa_qk`, `ckpt` — 0 FAIL /
   0 bit diffs where claimed. No tolerance widening, no skipped filters.
4. Oracle: `spec-check --widths 0,1,3,7` at 300/2040/deep32768, `spec-mt`, `k2_gate.sh` across KV recipes;
   4-case prefill `forward` KL/top-1 for ROI #7 only.
5. Paired A/B: `AUX_PROF=1` label table (`conv`, `qkvr`, `situ_q8`, `kvq`, `kv_commit`, `attn_pf`, `qsa_k`) to prove
   the win is not attribution shift, then `AUX_PROF=0` wall medians at 4k/16k/32k prefill and decode 2040/32768.
6. Engine `LOG.md` + `kernel-kb/index.md` + ledger/README default column only after a measured win.
