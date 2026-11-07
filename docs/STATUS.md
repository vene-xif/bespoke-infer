# STATUS

> Live state of Bespoke development (DESIGN §9a). Updated and pushed at every meaningful step. History lives in git
> and in module LOG.md files; this file shows only the current state.

**Updated:** 2026-11-07 (evening)

## Now

- **VENE track (Flash Next, CUDA): VENE is back (power-cycled ~07:50).** Strata stopped again (user unit). CUDA graph decode verified (+8%, bit-identical). Batched prefill had two bugs, both fixed (row RMSNorm weight indexing; QSA top-k threshold overflow, which **also broke decode past 2,048 tokens**). Prefill ~190–210 t/s on 2–4k tokens, fidelity on par with decode. Next: prefill speed (M0: ≥ 500), server, W1–W5. cuda LOG L-005.
- **cherry/aux1 track (Sage A1.5, Vulkan): usable on cherry's RX 6900 XT.** `bespoke vk-serve`: OpenAI chat with thinking, tool calls, streaming, multi-turn prefix reuse.
  - **Decode ~124 t/s** (12 prompts × 192 tokens, median; ~85–90 t/s in the server at ~3k context). **Prefill 650–750 t/s** on 2–3k-token prompts.
  - Fidelity vs our CPU reference: KL 1e-5 on short cases; at 2k context prefill KL 3.5e-4, decode path 2.1e-3 (f16 x in the decode gemv: a fidelity toggle to measure).
  - Sage CPU reference matches JunkInfer's served Sage (94/94 greedy, top-20 KL ≤ 7e-4).
  - JunkInfer on aux1 (2× RX 580, TP2): 65–70 t/s with MTP. That's the aux1 bar, and aux1 comes before cherry's gate. Cherry's bar (2× tuned llama.cpp with hot experts + q8 KV) is **not measured yet** (see Requests).

## Gap to the Strata target (honest read)

The owner's re-baseline of Strata on the official model is in (`vene:/mnt/chonker/projects/backends-ab/gsq-run-1`, 2026-11-06): W1 decode ~88–93 t/s (MTP drafting, ~88 % acceptance), prefill ~1,130–1,260 t/s at 4–8k tokens (earlier campaigns reach ~1,500–1,850 t/s at 32–64k). The goal is +20 % on every row.

**Bespoke on vene now (2026-11-07, evening):**
- Plain decode: 16.3 ms/token (61 t/s) on warm long text (gpu-depth design_4096, depth 3,000); on fresh generations
  (6 corpus cases, 256 tokens each) 54.9 t/s. A cache bug (decay clock = sequence position, reset per prompt) had held
  fresh-text hit rates at 51–58 %; fixed (cuda LOG L-025), now 84–89 %.
- Speculative decoding (MTP drafts, batched verify, exact-match acceptance) is in `bespoke serve`
  (BESPOKE_MTP=1, BESPOKE_SPEC_K=2 default). gpu-spec-eval over 6 cases: 66.6 t/s (1.22×), 2.5 tokens per round.
  Verify of 3 / 4 rows ≈ 1.7× / 2.1× a single step (tensor-core GEMV v11, L-025).
- The server now returns llama.cpp-style `timings` (incl. draft counts), honours `logit_bias` and
  `reasoning_effort: none`, so the owner's W1–W5 harness (`backends-ab`) runs against it unchanged.
- **W1 pass 1 (owner's harness, 4 × 7.3–8.8k prompts, 5,000 tokens, temp 1, EOS bias):** prefill 368–393 t/s (mean
  ~384), decode 48.9–55.3 t/s (mean ~51), draft acceptance 57–70 %. Strata on the same cases: ~1,260 / ~89 t/s, 77 %.
  Gap: decode 1.75×, prefill 3.3×. (Harness note: `bench_ab.py` imports `turnbench` from a path that no longer exists;
  run with PYTHONPATH pointing at a layout rebuilt from `backends-ab/xolotl-corpus-src` — same corpus, 2,486,463 chars.)
- **Prefill (8k-token prompt, gpu-forward): 406 → ~1,230 t/s** this evening (attention scores on tensor cores, L-032) (whole-prompt passes, tensor-core GEMMs
  that decode EXL3 tiles straight into mma fragments, dense f16 GEMM v3, an expert pool filled during the mixers;
  cuda LOG L-027, L-028).
- **W1, latest (owner's harness, server --ctx 65536, speculative sampling):** prefill 1,088–1,207 t/s (mean ~1,140;
  Strata ~1,260), decode 55.3–66.7 t/s (mean ~60.8; Strata ~89), draft acceptance 0.74–0.81 (Strata ~0.77).
  Prefill ~10 % short, decode ~1.46× short (miss-bound, see below).
- **W2 pass 1 (12 fresh 6–7.6k prompts, 512 tokens):** prefill ~647 t/s (Strata ~1,220) — 5–6.5 s per prompt of cold
  n-gram reads through ntfs-3g, see Requests; decode ~55.5 t/s (Strata ~83.3).
- **W4 pass 1 (8 short chat prompts, temp 1):** decode ~50.6 t/s (Strata ~81.0). Prefill t/s not comparable: our
  template gives 37–71 prompt tokens where Strata reports ~250; time to first token is similar (0.5–0.8 s vs ~0.66 s). Occasional slow prefills (640–820 t/s) seen in some W1 runs did not reproduce under
  per-phase timing; suspect: the 102 GB n-gram table read through ntfs-3g (FUSE) when other IO hits `/mnt/chonker`
  — **owner option:** put the n-gram table on a native filesystem (ext4/xfs, or the kernel ntfs3 driver). Next: prefill attention (SIMT, 1.6 s per 8k prompt) and the verify / draft cost.
- **Decode on W1-like text is bound by expert misses (honest read):** at 8k depth on fresh code the warm hit rate is
  85–87 % (VRAM holds ~32 % of the 24,576 experts), ~58 misses per token; a 3-row verify is ~33 ms of GPU time, of
  which ~5–6 ms is waiting for miss copies after each layer's routing. Ruled out this evening: next-layer prefetch
  (wasted PCIe on wrong guesses, L-029), more copy blocks, more staging slots, k = 3 drafts; CPU compute of misses
  (EXL3 decode on the 6-core i5 is ~5× slower than PCIe per expert). Strata's edge here is its 3.4 bpw dense weights
  (~1.6 GB more VRAM → ~700 more expert slots) plus CPU expert compute on IQ3_S. **For the owner:** reaching Strata
  +20 % on W1 decode probably needs a quant with lower-bit dense layers (frees VRAM for experts); I am not changing
  the pinned quant without you. Kernel work continues meanwhile (verify HC rows fusion, prefill attention).
- **W3 (multi-turn, base 4k):** turn prefill 2× Strata's (63 new tokens 1.13 s vs 0.66 s; 479 new 2.40 s vs 1.00 s):
  small batches still touch most experts, which we stream over PCIe; Strata computes low-count experts on the CPU.
  CPU expert compute for EXL3 measured (L-037): 5× slower than PCIe per expert on this CPU — deferred.
- **W5 (32k / 64k) not run yet:** a fresh 32k prompt means ~520K n-gram row reads through ntfs-3g (~25 s) — waiting on
  the filesystem request above to make the run meaningful.
- Working files on VENE live in `/mnt/chonker/bespoke-data/scratch/` (inputs, serve script, corpus shim, dumps).
- Strata (W1): ~88–93 t/s decode, ~1,250 t/s prefill. Remaining gap mostly: verify cost (expert GEMVs at 3.5 bit are
  ~500 GB/s, unique experts per verify ~2.5× a step), draft cost 2.2 ms, prefill ~2×.

### Decode risk: bytes per token (for the owner)

The pinned quant (`3.68bpw_h6_ng8`) keeps the dense layers at **7 bits**. Per token the engine reads ~5.2 GB: dense EXL3 ~2.5 GB, hyper-connection weights (f16) ~1.26 GB, experts ~1 GB, head ~0.5 GB. Strata's IQ3_S build reads roughly ~3.7 GB (≈ 3.4 bpw dense). At the 3090's 936 GB/s that caps plain decode near ~125 t/s even at 70 % efficiency (today: GEMV at ~45–50 % of peak, 17.4 ms per token warm at shallow depth). Beating Strata's ~90–110 t/s by 20 % therefore needs both near-roofline kernels *and* MTP speculation with a cheap verify. If that proves out of reach, the lever is a quant with lower-bit dense layers (better KL than Strata's IQ3_S is still plausible) — your call, not changed without you.

## Latest numbers

- **Decode 39.4 t/s** on the 1,025-token held-out case (36.4 on short cases), fidelity vs BF16 unchanged (KL 0.1157, better than the 3.05 bpw quant's 0.155 on the same case). cuda LOG L-004.
- Earlier: **decode 26.4 t/s** (en_prose_129, single stream, M0 target 50), bit-for-bit equal to the CPU reference. Round 1 log: cuda LOG L-003 (biggest wins: embedding row fix, pinned experts + VRAM cache at 85 % hits, parallel router top-k).
- **GPU engine v0 correct** (cuda LOG L-002): matches the CPU reference to KL 2e-12 (max logit diff 3e-5), same fidelity vs BF16 (KL 0.0415). Speed 1.77 t/s with plain kernels and cold experts: now optimizing toward M0's 50 t/s.

- **Model reading validated end to end** (model LOG L-001): CPU reference forward on the pinned quant vs the official BF16 references, KL 0.0189 (arithmetic_65) / 0.0511 (en_prose_129), top-1 0.82 / 0.87, EAR 0.94 / 0.91. That's lower than the published 3.05 bpw quant's 0.039 / 0.074 on the same cases. QSA selection is still untested (needs > 2048-token cases).

- **First CUDA kernels on `vene`:** EXL3 reconstruct bit-exact vs the CPU decoder (0 / 78.6 M mismatches), matvec rel. err ~3e-7 (cuda LOG L-001). `strata.service` is stopped (as agreed).
- **EXL3 CPU reference decoder verified** (exl3 LOG L-001): the same tensors decoded from the 3.68 and 6.05 bpw quants agree at cosine 0.9999 (7 vs 8 bit dense) and 0.995 (3.5 vs 6 bit experts, half-integer path). Finding: the pinned quant is 7-bit dense / 3.5-bit experts, so dense reads are ~3.2 GB per token (M0-PLAN §2 corrected).
- **Oracle (O2) verified:** `bespoke eval kl` matches the reference set's `compare.py` to ≤ 2.1e-12 per position, top-1 identical, 3.8× faster (9 short Flash-Next cases, XeStrata 3.05 bpw candidate: KL 0.1231, top-1 0.9011, EAR 0.9039, KL p99 2.15). LOG: `bespoke-infer/crates/oracle/LOG.md`.

## Next step

1. **vene: decode.** Done: MTP drafter (greedy acceptance ~0.65, 2 ms; cuda LOG L-007); graph-captured batched verify `step_multi2`, bit-identical to sequential steps, single step 17.4 ms warm, +10–15 ms per extra row (L-009). The extra row is mostly per-token expert traffic, so speculation alone tops out near 1.2× (L-010). Decode time tracks the expert-cache hit rate, not depth (66 % hits → 29.7 ms/token, 89 % → 23.1; L-012). Next: cache size (lend cache slots to prefill instead of a fixed 3 GB margin; KV f16), admission / eviction policy (adapt to a new text faster, profile seeding), then the speculative loop (batched MoE, GDN replay).
2. vene: decode base rate 40 → ≥ 50 (M0): expert-cache hit rate (profile-seeded placement), GEMV.
3. vene: prefill toward Strata (~1,200 t/s): EXL3 GEMMs on tensor cores; W1–W5 against our server.
4. aux1: GCN mat-vec (stripe-major), both cards per layer (TP/expert split), MTP — target JunkInfer's 65–70 t/s.
5. cherry: layer-major prefill (Vulkan), MTP.

## Requests to the owner

- **High value, owner action: put the n-gram (PLE) table on a native filesystem.** `/mnt/chonker` is ntfs-3g
  (FUSE): random 320-byte row reads run at ~20K rows/s regardless of threads, so a fresh 7–8k-token prompt spends
  **5–6.5 s just reading its ~120K n-gram rows** (W2 prefill ~650 t/s vs ~1,270 when the rows are in the page cache).
  Options: mount the drive with the kernel `ntfs3` driver, or move `bespoke-data/models/flash-next-ngram-bf16`
  (102 GB) to an ext4/xfs volume. I have not touched mounts. **Decode pays too:** each verify step reads its rows'
  n-gram entries (48 rows) on the host: 3.2–3.5 ms per call in serving (vs 0.09 ms when cached) ≈ 8 % of W1 decode.


- **GPU profiler access on vene (optional, speeds up kernel work):** Nsight Compute needs admin (`RmProfilingAdminOnly: 1`). Running `sudo ncu` on the small standalone probe (`bespoke cuda-gemv-probe`, ~30 MB of weights, not the 51 GB engine) was blocked by the harness's permission check. Either allow that command, or set the driver option `NVreg_RestrictProfilingToAdminUsers=0`. Without it, GEMV tuning is empirical.

- **`/mnt/chonker` (NTFS via ntfs-3g) took damage from the hard power-off.** One file written during the hang (`projects/bespoke/.../flashnext.cu`) read back as an I/O error; I replaced it from git. Other files written around 03:00 on 2026-11-07 may be affected too. When convenient: `chkdsk /f` from Windows, or `ntfsfix` (limited). Not urgent for Bespoke: its repo is intact (`git fsck` clean) and mirrored on cherry.

- **VENE is unresponsive (since ~2026-11-07 03:00):** pings answer, SSH times out at the banner. Cause: two engine processes pinned ~51 GB each (one was a hung `sudo -n ncu` wrapper). If it doesn't recover on its own it needs a **power cycle**. The engine now refuses to pin when MemAvailable is too low, so this can't recur from a second engine. Until it's back, commits accumulate on cherry and get pushed when it returns.

- **Permission: build and run exllamav3 on `vene` as an offline measuring tool** (M0-PLAN O3: per-layer parity dumps on our exact quant). The harness's auto-mode check blocked `git clone` + `pip install -e` of `turboderp-org/exllamav3` as external code (2026-11-06). If you want it, add a Bash permission rule for it, or run `bespoke-infer/tools/setup_exl3.sh` on VENE yourself. Meanwhile O3 is replaced by our own slow Rust CPU reference of each module (ported from the transformers / exllamav3 sources, read only), which is weaker: it shares our reading of the model.

- **Cherry baseline (llama.cpp):** measuring "tuned mainline llama.cpp + hot expert cache + q8 KV" needs a mainline llama.cpp build on cherry and a ~4 bpw GGUF of Sage A1.5. Building external code was blocked once by the auto-mode check (exllamav3). If you have a llama.cpp build or a Sage GGUF already, point me to them; otherwise I'll try the build when I get to the cherry gate.
- Re-baseline Strata 0.1.56 on the official model (`gsq-iq3s` pack): W1–W5 + KL run (owner agreed to run it).
- ~~Reference-logit search~~ done: report on cherry `/mnt/off/30-work/2026-11_kld-reference-datasets/`, folded into DESIGN §5.1 and M0-PLAN §3.

## Decisions changed on evidence (for review)

- The BF16 n-gram/PLE table on VENE (`Strata-data/ple/ple-bf16.gguf`) belongs to **Swift 1.5**, per its own notes. The official model needs its own table, so it's being fetched (`tools/fetch_ngram_table.py`, ~102 GB, to `bespoke-data/models/flash-next-ngram-bf16/`).

## Running in the background on VENE

- All downloads complete: pinned quant, official BF16 n-gram table (320 M rows, 102 GB), full reference set + XeStrata candidates.

- `fetch_refs.sh`: reference set + XeStrata candidates → `bespoke-data/refs/flash-next/`
- `fetch_quant.sh`: pinned quant → `bespoke-data/models/Qwen3.8-Flash-Next-exl3-3.68bpw_h6_ng8/`
- `fetch_ngram_table.py`: official BF16 n-gram table → `bespoke-data/models/flash-next-ngram-bf16/`
