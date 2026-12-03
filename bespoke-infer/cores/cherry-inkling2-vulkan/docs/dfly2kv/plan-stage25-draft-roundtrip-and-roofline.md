# Stage 25 Blueprint — Draft Round-Trip Tax + Live 32k Gap + Roofline (cherry, read-only)

Scope: cherry-inkling2-vulkan engine/shaders/serve. No GPU/cargo/git touched. All line refs are against the tree at 2026-11-28.

## 1. Live-only ~25 ms/round gap at 32k (offline 46.8 vs live ~70)

Offline `spec-check` drives `Engine::spec_round` directly; `serve::spec_round` (serve.rs:772) plus the surrounding tick carry host work that never runs offline. Operations that run in live serve at 32k but not in offline spec-check:

| # | Operation (site) | Runs offline? | Cost driver at 32k |
|---|---|---|---|
| 1 | `reserve_or_park` before the round (serve.rs ~390) + per-work reserve (serve.rs ~490) | no | KV capacity check + possible eviction/park; O(active seqs) |
| 2 | `kv.checkpoint` at turn starts / end of prompt (serve.rs ~560) | no | device→host copy of conv/KV state; one per turn boundary |
| 3 | `spec_flush_rewind` before plain ticks (serve.rs ~440) | no | conv rewind kernel + fence |
| 4 | `kv.dsnap_at` / `drafter_restore` on attach (serve.rs ~330-360) | no | host snapshot lookup + device restore |
| 5 | `drafter_snap` at job end in `finish_done` (serve.rs ~900) | no | device→host snapshot of drafter KV at end of turn |
| 6 | `spec_off` on detach / job end (engine.rs:3515) | no | ctl write + (guarded) rewind |
| 7 | `spec_note_pass` after verify (serve.rs ~555) | no | bookkeeping |
| 8 | host sampling `sample_next_cands` per accepted + bonus (serve.rs spec_round ~820-860) | no-ish | sampler over 32 cands, dist_cands |
| 9 | `a.job.out.send(Ok(tok))` per emitted token (spec_round ~830-850) | no | mpsc per token |
| 10 | `finish_done` after every round (serve.rs ~865) | no | job stats, done-flag scan |
| 11 | admission loop + `prepare_images` (not at decode but interleaved) | no | image encode |
| 12 | microbatch planning / scheduling (serve.rs ~470-560) | no | O(active) per tick |
| 13 | `cands_ok` gating, `spec_rows_cap` (serve.rs ~395) | no | cap computation |
| 14 | timing `Instant::now` accounting when `CHERRY_SERVE_TIME` | debug only | negligible |

The biggest structural ones at 32k: **checkpoint (#2)** and **drafter snapshot (#5)** both move device state to host over PCIe; **reserve_or_park (#1)** can trigger eviction; **sampling + channel sends (#8,#9)** are per-token host work that scales with accepted prefix length.

Estimated split of the ~23 ms: draft round-trip tax ~9-10 ms (§2) + host checkpoint/snapshot/sampling ~13-14 ms. The checkpoint + snapshot are the likely dominant avoidable host-side cost; they exist to support multi-turn resume (L-014) and could be deferred to idle or made async.

## 2. Draft→host→verify ~9-10 ms/round tax

Site: `engine.rs:3657` `spec_draft` (called via `spec_draft_round` at engine.rs:3657; serve calls at serve.rs:773). Sequence inside one draft pass:

1. Host-side anchor embedding + rmsnorm (engine.rs:3719-3729): `model.embed_row` + GGUF bytes read + host compute. Small, ~0.1 ms.
2. `d.ctl.write` + `d.dtick.write` + `d.otick.write` (BAR writes).
3. `gpu::submit` + `gpu::wait(fences[0])` (engine.rs:3774) — full fence wait on the draft command buffer.
4. `let ids = d.dids.read::<u32>(0, w * TOPK);` (engine.rs:3776) — **PCIe readback of `w*TOPK` u32 (w=3 → 96 u32 = 384 B)**. This is the round-trip tax: the host cannot proceed to verify until the draft ids land; the read blocks on device completion.
5. `d.ctl.write(3, &[0])` clear rewind flag (engine.rs:3779).

Then serve builds the verify batch (anchor + w drafts) and calls `run_cands_spec` (a second submit+wait). So per round there are **two full submit/wait round trips** (draft fence then verify fence) plus the PCIe read in between.

Additionally `record_range` groups 6-7: group 6 runs the Markov chain including `ko.mmv(output.weight, ...)` (the target's lm_head, D→vocab, ~200k rows) **w times** (w=3 → 3 matvecs over the full vocab), plus topk. That is the +4.5 ms. Group 7 is the `dids_dev → dids` readback copy (part of the round-trip).

### Minimal fix design (L-025)

A. **Device-side BAR verify tick**: move the draft-id consumption into the verify pass itself. The drafter already writes `dids_dev` (device slice). The verify pass (`run_cands_spec`) runs on the same queue; instead of reading `dids` to host then rebuilding the batch with `drafts[j]`, record a second command buffer that reads `dids_dev` on device and feeds those token ids as the verify rows' tokens, with the host only writing `w` into a BAR word. This eliminates the `d.dids.read` PCIe round-trip and the host-side batch rebuild, collapsing draft+verify into one submit/wait. The host no longer needs the ids until sampling; sampling can read the verify cands directly (cands[accepted][0] already carries the draft comparison via greedy `pick == drafts[accepted]` — but drafts are needed for the comparison; device-side compare can write accepted count to a BAR word). Net: one fence wait instead of two, no PCIe read.

B. **Cut group 6's lm_head cost**: the chain currently does `ko.mmv(output.weight, hcorr, logits)` per step (full vocab matvec). Only the argmax/top-1 of each draft is needed for greedy verify (and top-32 cands for sampled). Options: (i) reuse the target's already-computed logits row when the draft's h_corr equals a target hidden state — not generally; (ii) reduce the draft head to a smaller vocab projection / use the target's unembedding but only compute top-k via a partial reduction; (iii) fuse the w steps' lm_head into one batched matvec (w rows × vocab) using mmv7-style batching instead of w separate `ko.mmv` (n=1) calls — the w h_corr vectors are independent, so one `run` with n=w rows reuses weight reads. Expected: w separate passes → 1 pass, ~3x bandwidth saving on the lm_head.

C. **`dspark_attn` LDS 48 KB → 24 KB for 2 WGs/CU**: current LDS ~49 KB (QS 12 KB + S 24 KB + AV 12 KB + ML 0.2 KB). RDNA2 CU LDS is 64 KB and a workgroup >32 KB halves occupancy (one WG/CU). Concrete cut: eliminate `AV[24][128]` (12 KB) by having each thread accumulate **both** key halves for its own dim subset instead of splitting even/odd threads — i.e. thread index covers `dd` over 0..127 and both halves, with half the threads (half_=0/1 collapsed) doing all keys; register cost rises by 24 floats (96 B) per thread, acceptable. That alone drops to ~37 KB. To reach ~24 KB, additionally halve `S` precision or size: S is [24][256] float used for softmax scores; could be recomputed/stored as f16 (half precision suffices for softmax exponents after max subtraction) → 12 KB, total ~25 KB. Or reduce QS from vec4[24][32] to load Q on demand per key (Q is 3072 floats = 12 KB of global reads repeated 256 times — bad). Better: keep QS but note Q is already in LDS; the real lever is S as f16. Final: AV removed + S as f16 → ~25 KB, enabling 2 WGs/CU (occupancy 2x) on the dspark attention stage, which is currently the drafter's bottleneck.

## 3. Roofline brainstorm (RX 6900 XT, 5.5B active, IQ3_XXS; decode roof 507 GB/s, prefill 46 TFLOPS FP16)

Concrete remaining RDNA2 (gfx1030) wins, grounded in the shaders:

1. **IQ3_XXS decode byte gather via `v_perm_b32`** (mmv6.comp, `group_dot` IQ3_XXS branch): currently `u32h`/`ld8`/bitfieldExtract assemble 16-bit words and shift. RDNA2 has `v_perm_b32` (byte permute) which can gather the 4 qs bytes + aux in one instruction instead of shift+mask. The IQ3_XXS path does `q01 = u32h(...)`, `q23 = ...`, then `qq = ((l<2?q01:q23) >> (16*(l&1))) & 0xFFFF`. A single `v_perm_b32` per 4-weight group could cut instruction count ~20%. Only worth it if ACO doesn't already lower it; check ISA.

2. **mmv7 NB 4 → 8 for verify bandwidth** (mmv7.comp): verify passes 1+w rows (up to 8). mmv7 stages `XC[NB*136]` vec2 and batches NB rows; NB=4 means two dispatches for w≥4. Raising NB to 8 needs XC 8*136*8 = 8.7 KB (still fine) and acc[8] registers. One dispatch instead of two → better bandwidth utilization on the verify matvec (memory-bound decode). Risk: register pressure / occupancy; benchmark.

3. **gemm2 RAW=1 for IQ3 experts** (gemm2.comp): `RAW=1` stages each row's raw superblock (98 B) in `RW[TM*RWW]` shared memory so the same superblock isn't re-read from global memory per K-step/tile. For IQ3_XXS prefill (memory-bandwidth-ish at small batch, compute at large), this is already the path; ensure it is enabled for all IQ3 expert GEMMs (gate_up and down). Current `WSKIP` skips waves past n_tok — good. Remaining: the raw-load uses `U32`/`dq_u16` with misalignment handling; on RDNA2 aligned 4-byte loads are cheaper — align expert row_bytes to 4 (already likely) and use plain loads.

4. **dspark_attn LDS cut (§2C)** also a roofline win: 2 WGs/CU doubles occupancy on the drafter attention stage, currently the drafter bottleneck at ~? ms.

5. **TLDS=1 for IQ3 decode** (mmv6): codebook LUT copied to shared memory once per workgroup. Currently default TLDS=0 (reads tabs through cache). For the model's codebook (512+ entries) and 64-thread workgroups, LDS-resident table may reduce cache pressure; benchmark TLDS=1 vs 0 on RDNA2 (LDS 64 KB, table ~2 KB). Likely small but free.

6. **mmv7 `FP16` MoE tile path** (L-020a5b): already uses packed f16 FMA (`v_pk_fma_f16`) for MoE tiles. For dense decode (FMT=IQ3_XXS is expert format ≥6, so it already goes through dq16). No further action unless ACO fails to keep pairs packed (ISA gate).

## Top 3 actionable findings

1. **Live 32k gap is mostly host-side, not GPU**: ~13-14 ms of the ~23 ms gap comes from `kv.checkpoint` + `drafter_snap` device→host copies and per-token sampling/channel sends in `serve.rs`; only ~9-10 ms is the draft round-trip tax. Defer or async the snapshots to recover most of it without touching kernels.
2. **Draft round-trip tax is two fence waits + a PCIe read + 3 redundant lm_head matvecs**: `engine.rs:3774-3776` submit/wait then `d.dids.read` blocks; group 6 runs `output.weight` matvec w times separately. Fix: device-side BAR verify tick collapsing draft+verify into one submit, and batch the w lm_head matvecs into one mmv7-style pass.
3. **dspark_attn is occupancy-limited at 48 KB LDS**: cutting AV (12 KB) + f16 S (12 KB) → ~25 KB enables 2 WGs/CU on RDNA2, doubling occupancy on the drafter's attention stage; this is the highest-leverage kernel-side win available without new algorithms.
