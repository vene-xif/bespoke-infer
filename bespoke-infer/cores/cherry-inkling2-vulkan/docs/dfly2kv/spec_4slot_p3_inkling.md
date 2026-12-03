# Phase 3 spec — 4-slot batched DFly2-KV verify (B=4, W=7 → n=32) — inkling2/cherry

Status: SPEC ONLY. No repo edits, no GPU work. All paths relative to
`/home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan`.
DFly2-KV draft has **0 B draft KV / 0 conv** (shaders `dfly2kv_*.comp`,
`dfly2kv.glsl`; no draft KV writes, no conv taps; `Stage 2B` not wired yet —
`engine.rs` / `dspark.rs` intentionally untouched).

## B=4, W=7 → n=32
- Each sequence: 1 anchor + 7 drafts = 8 rows. 4 sequences × 8 rows = n=32.
- Rows are contiguous per sequence, consecutive positions (tick discipline).
- Anchor rows: pos0 = committed position; drafts pos0+1..pos0+7.

## 1) `src/serve.rs` (~L435–530): speculation for active.len() ≤ 4
Current guards (solo attached job only):
- L~448: `keep_on = active.len() == 1 && active[0].spec && cands_ok(&active[0])`
- L~464: attach gate `active.len() == 1 && e.borrow().topk && ...`
- L~499: round gate `active[0].spec && ... kv.seq(active[0].seq).tokens.len() >= 64`
- L~505: `if let (Some(anchor), Some(sp)) = (active[0].pending, sp_now)`
- L~524: `let s = active[0].seq` — hardcoded single job.

Changes:
- **keep_on**: `active.len() <= 4 && active.iter().all(|a| a.spec && cands_ok(a) && a.fed == a.reused && a.reused < draft_ctx)`;
  if any fails, `spec_off()` and clear `spec=false` on all attached.
- **attach gate**: allow `active.len() == 1 || active.len() == 4`
  (B=4) with each attached job satisfying the solo-style attach conditions
  (`fed == reused`, `cands_ok`, reused < draft_ctx, res resident).
  Keep image/constraint vetoes per-job.
- **round gate**: iterate over `active.iter_mut()` where `a.spec && a.fed >= prompt.len() && tokens.len() >= 64`;
  per attached job, build the anchor+drafts batch for its seq only:
  `Batch { rows: once(anchor) chain drafts, outs: 0..=w }` with
  `spec=2` verify; use `qsa`/`qsa_union` per-run metadata (see §2).
- **pos0/room**: per-job `pos0 = kv.seq(a.seq).tokens.len()`,
  `room = a.job.max_tokens - a.generated.len()`; `w = min(spec_w, room-1, spec_rows_cap(pos0)-1, kv_cap-pos0-2)`;
  `w >= 1` per-job; fallthrough plain tick for jobs with w < 1.
- **reserve_or_park**: per-job, `need = pos0 + w + 2`; on Err send error per job.
- **spec_round**: refactor to per-job signature
  `spec_round(e, kv, a, res, anchor, pos0, w)` (already per-job);
  keep `e.spec_note_pass_batch` / `spec_after_round` per attached job;
  `a.draft_n += w; a.draft_acc += accepted` per job.
- **tick tick**: `spec_pass` currently `1` when attached & cands; for 4
  attached jobs, keep `spec_pass=1` with `run_cands_spec` per microbatch
  holding only the attached res (all microbatches of the tick must belong
  to attached sequences; else detach).
- **logits/sampling**: `Lg::Cands` per attached job; `sample_next_cands` per job.
- **keep-on bookkeeping**: track per-job `spec` flag; drafter context KV
  covers every committed row of the pass (already the solo invariant —
  unchanged for 4 jobs).

## 2) `engine/src/qsa.rs` + `engine/shaders/qsa_*.comp` — rings 8→32, per-run union
Current sizing (8 rows):
- `sel = 8 * QSA_NFULL * kblk * 4` (line 223); `debug_assert_eq!(sel.bytes, 8*QSA_NFULL*kblk*4)`
- `score = 8 * QSA_NFULL * nblk * 4` (line 220)
- `req = 8 * kblk * 12` (line 242); `debug_assert_eq!(req.bytes, 8*kblk*12)`
- `uhead = uhead_bytes(kblk)` (one buffer; header + 4-slack per 8-block entry)
- `qargs = 12 B`
- `cache_bytes`: `+ 8*QSA_NFULL*kblk*4` (sel), `+ 8*QSA_NFULL*nblk*4` (score)
- `SPARSE_ROWS = 8` (engine.rs line 1772); enq grid `(n*ki).div_ceil(256)`;
  enq guard `i >= nrow*nsel`; fill QCAP=256 per set; `qsa_frontier` per res

Changes:
- `sel`: `32 * QSA_NFULL * kblk * 4` bytes (32 rows); debug assert 32 rows.
- `score`: `32 * QSA_NFULL * nblk * 4` bytes (32 rows).
- `req`: `32 * kblk * 12` bytes; debug assert 32 rows.
- `SPARSE_ROWS`: 8 → 32 (engine.rs line 1772); `cache_bytes`:
  `+ 32*QSA_NFULL*kblk*4` (sel), `+ 32*QSA_NFULL*nblk*4` (score).
- `qsa_sel.comp`: r up to 31; `selb = sel + (r*8+slot)*kstride*4` — unchanged formula (r < 32 fits);
  guard `r >= min(tick_n(tick), ncap)` unchanged; `ncap` = bucket cap up to 32.
- `qsa_score.comp`: `score + r*nblk*4` unchanged; grid `(nx, n, 1)` with n up to 32.
- `qsa_cache_enq.comp`: entry i up to nrow*nsel; grid `(n*ki).div_ceil(256)` unchanged;
  `ncap` up to 32; `row_seq`/`row_epoch`/`row_clock` unchanged (RowDesc per row).
- `qsa_cache_fill.comp`: QCAP=256 per set — unchanged (per set, not per row);
  `row_seq(tick, s_r)` s_r up to 31 — unchanged.
- `attn_qsa.comp` (per-row gather): r up to 31; `sel` read `(r*8+slot)*kstride` — unchanged.
- **Union**: replace the global same-seq requirement (engine.rs line ~6569:
  `same_seq = batch.rows.windows(2).all(|w| w[0].0 == w[1].0)`) with
  **per-run union metadata**:
  - `uhead`: one buffer per run (4 runs); header per run: `[0]=U, [1]=nu`, entries from 8.
    Sizing: `uhead_bytes(kblk)` × 4 (one per run); `qargs`: 12 B × 4 (one indirect args per run).
  - `qsa_union.comp`/`qsa_union8.comp`: launched per run (grid (1,1,1)), scanning that run's
    8 rows (r = run_base + 0..8); `nrow` = 8 (per-run), not 32.
  - `attn_qsa_u.comp`: launched per run (4 dispatch_indirects); `nrow` = 8 (per-run);
    `uhead` = per-run header; `qargs` = per-run indirect args.
  - `qsa_union_cap(ki, qw)` per run — unchanged (per-run 8 rows).
  - PART_BYTES guard: partials per run: `8 rows * 392 B * nch * 4` per run — unchanged;
    total partials across 4 runs: `32 * 392 * nch * 4` — must fit PART_BYTES.
  - `qsa_frontier`: per res — unchanged (4 distinct res).
  - `qsa_frontier` advance in `spec_after_round`: unchanged (per res).
  - `RoundPlan`: `qsa_union` per run; key carries `(qsa_union, qsa_union8, nrun)` —
    nrun = 4 (number of runs); replay re-records on nrun change.

## 3) `engine/src/engine.rs` — spec==2 eligibility at n ≥ 16
Guards where spec != 2 blocks them (exact sites):
- `gemm_mmq_gu_q8` (ROI #19, `gu_fuse_q8_arm`): line ~5845:
  `gu_fuse_q8_on() && (k.pf() || (k.n >= 2 && pf_fam("moe"))) && !k.emu && k.spec != 2 && situ_q8_on() && ff % 32 == 0 && ff <= 2048 && has_eligible && mmq_xq() && gtn == 64 && gtx == 16 && (dtn == 64 || dtn == 128) && dtx == 16`
- TK=64 gemm_down (MoE-down opt, bit 26): line ~3329:
  `dn_tk64 = xdiv == 1 && (fmt 10 || fmt 11) && v5 && spec != 2 && ARM_PF_MOE_DOWN_OPT != 0 && k % 64 == 0 && kspan % 64 == 0`
- ctrl_gf_post (Tier 2 ROI #9, `pf_ctrl`): line ~5405:
  `pf_ctrl = k.pf() && k.spec != 2 && !emu && !prof && !skip("ctrl") && cs.iter().all(|c| ks8_shape(c.0))`
- conv_slide (mode-0 SWA, bit 22): `pf_conv_slide_gate` line ~977:
  `pf && spec != 2 && !emu && n >= 64 && enabled`
- ctrl_norm_prologue (L-073, bit 30): `pf_ctrl_norm_gate` line ~706:
  `pf && spec != 2 && !emu && !skipped && enabled`

Guard changes (spec==2 at n ≥ 16, i.e. n=16..32):
- `gu_fuse_q8_arm`: allow `spec == 2 && n >= 16 && n <= 32` in addition to `pf()`;
  keep `!emu`; keep `ff % 32 == 0 && ff <= 2048`; geometry ensure `n * top_k * (ff/32) * 40 <= b.act.bytes`
  (geometry check already exists at dispatch).
- `dn_tk64`: allow `spec == 2 && n >= 16`; keep `fmt 10/11 && v5 && ARM_PF_MOE_DOWN_OPT && k % 64 == 0 && kspan % 64 == 0`.
- `pf_ctrl` (ctrl_gf_post): allow `spec == 2 && n >= 16`; keep `!emu && !prof && !skip("ctrl") && all ks8_shape`.
- `conv_slide`: **DO NOT allow** — `n >= 64` gate already excludes n=32; do not change.
  (conv_slide re-primes history at sequence-run boundaries; verify batches hold rejected
  draft rows of the last partial verify batch — conv history is not primed per run boundary
  in verify batches; keep disarmed.)
- `pf_ctrl_norm_gate` (ctrl_norm_prologue): allow `spec == 2 && n >= 16`; keep `!emu && !skipped`.

Conv-history correctness:
- gemm_mmq_gu_q8: pure GEMM epilogue; no conv taps; no conv-history dependency. Safe.
- TK=64 gemm_down: pure GEMM tile; no conv taps. Safe.
- ctrl_gf_post: pure F32 GEMM; no conv taps. Safe.
- ctrl_norm_prologue: pure F32 GEMM; no conv taps. Safe.
- conv_slide: **must not** run for spec==2 (conv history not primed per run boundary in
  verify batches; rejected draft rows are in taps; keep disarmed).

## Replay/key notes
- Arm bits (bit 16 gu_fuse_q8, bit 26 TK=64 down, bit 19 ctrl_gf_post, bit 30 ctrl_norm):
  keep boot-frozen; key includes `(qsa_union, qsa_union8, nrun, spec)`.
- n=32 verify buckets re-record on nrun change (key includes nrun).

## Fail-closed discipline
- QSA disarm/frontier: unchanged (qsa_frontier per res; cold-attached prefixes disarm).
- req ring: fail-open (overflow drops stay on exact host/tail path) — unchanged.
- Union: fail-closed (fail-closed header + args on guard violation) — unchanged formula,
  per-run.
