# SD2 · Drafts: the dropped draft, the wait, the drafter's weights and KV (decode)

**Measured.** 32k depth harness: draft 2.77 ms per window (ours) vs 1.84 (Strata, its instrumented build); ~0.6 computed
drafts per window dropped; draft graph GPU ~1.1 vs 0.73 ms per draft (node trace: moe_stage ~190 µs, EXL3 projections +
rotations ~280 vs ~140 µs, attention ~215 vs ~177).

**Strata (source).** mtp.cpp `MtpDrafter::draft` (1702-1820):
- `capture_round(T)`: the round's first graph runs the MTP layer over the T verified rows (their KV, catch-up) and
  draft 0; `capture_step(j)`: one graph per later draft.
- min-p path: launch round graph → `prefetch_ple(tokens[a])` → spin (`strata_cpu_pause`, `cudaStreamQuery` every 1024
  spins) on mapped `h_out_[0]` (initialised −1); then `for j: pj >= min_p` → launch step j → prefetch_ple(draft j−1) →
  spin on `h_out_[j]`. Every computed draft is returned (n); the caller verifies all n.
- Drafts are the drafter's argmax with its probability (point-mass q). Drafter weights: rt/dense.bin (q8_0 projections,
  bf16 HC / router, f32 norms); 512 experts resident in a dedicated region (868 MiB, L-066).

**Ours (source).**
- Server sampled loop (sdk/serve/src/server.rs ~337-400): default `draft_topk(prev, j)` per draft, q = top-32
  distribution (`dist_from_cands`), cut `if 1/z < spec_pmin { break }` AFTER the draft was computed (dropped).
  `spec_strata()` switches to `backend.draft()` (main.rs: `mtp_draft`, argmax, push then break on p < pmin) — that is
  Strata's rule with point-mass q, faithfully (L-167: neutral). Not tested: the propose-last rule with our top-32 q.
- Engine: `mtp_draft_topk` (flashnext.rs 5119) → `mtp_run` (5274: flush_cache, emb row on host, graph launch per
  (dense, mode, arm) bucket, flush_late, bookkeeping at offset 0) → two `cuMemcpyDtoHAsync` of 128 B + `s.synchronize()`
  (blocking sync: BESPOKE_CUDA_SCHED=block sleeps the host thread). `mtp_body` (5408): EXL3 `lin`/`lin_rows` with
  rot_in_xb / batch_rot_out, `self.moe(lm, …)` through the expert cache (misses staged: moe_stage), head = draft head
  int4 gemv + topk32_part / topk32_merge into device `mtp_tk_ids / mtp_tk_vals`.
- Accepted rows' MTP KV: `spec_rollback` (prefill.rs ~1588) → `mtp_kv_rows` eagerly (exl3_rows, gated_residual_rows,
  attn_rows kv_only: tens of launches on the host path between the verify and the next draft), outside the rollback graph.

**Steps (each its own A/B).**
- 2a · Spin-wait on mapped results. A mapped draft buffer (as P1a's `cands_host / cands_dev`, prefill.rs 1533-1542):
  [64 i32 ids|vals] + a sequence word. `topk32_merge` writes into it (device pointer of the mapped buffer, captured in the
  draft graph), then a 1-thread kernel writes `seq = round·8 + j` after a `__threadfence_system()`. `mtp_draft_topk`
  spins on `seq` (spin_loop, `cuStreamQuery` every 1024 spins as Strata) instead of the copies + sync; same for
  `read_pick` (greedy). Output-identical. Toggle BESPOKE_DRAFT_SPIN=0; measure with BESPOKE_HOST_TIME "[mtp draft]".
- 2b · Propose-last on the sampled path: in the loop, compute gate p, push the draft and its q, then `break` when
  p < pmin (instead of breaking before the push). Exact (residual sampling unchanged). In-run A/B: rule per arm
  (`bespoke_cpu::ab_arm()` read in the server loop; BESPOKE_AB_FEATURE=plast). Gate on ms/token per arm (rows / window
  rise, dropped drafts vanish).
- 2c · Strata's drafter weights (BESPOKE_GGUF_MTP, L-179: q8_0 projections → GGUF mmvq, no rotations): re-measure after
  2a / 2b, served ×2 seeds (weights load at start; no in-run arm). Acceptance from DecTiming.
- 2d · MTP experts resident outside the cache (Strata's drafter region): `ExpertCache::pin_layer` exists (L-066); needs
  ~1 GB (our EXL3 experts) or ~0.6 GB (Strata's Q2_0 experts with 2c) of VRAM — after SD4 frees ~400 MiB. A/B served.
- 2e · Accepted rows' MTP KV in a graph: capture `mtp_kv_rows` per kept count (positions through the device prm buffer,
  as the verify graph does; attn_rows' `p0` argument becomes a device read) and launch it inside the rollback graph or
  at the start of the next draft's graph (Strata's round graph). Output-identical. Measure host time from accept to the
  first draft launch.

**Gate.** 2a / 2e output-identical (dbench 384/384); 2b exact sampler (KL not needed, distribution unchanged) — served
text differs only by rounds; 2c / 2d acceptance and ms/token.
