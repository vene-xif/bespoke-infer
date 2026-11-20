# Bespoke workplan (from 2026-11-16)

The previous workplan (Phases 0-4, N, K, D, D.S, Q, G, S, C, P, 3) is archived at
`docs/archive/WORKPLAN-2026-11-16.md`; its LOG references stay valid. Plan here first, then a WORKLOG entry after
every finished step (see HANDOFF §3).

## Scope (owner, 2026-11-16)

- **VENE engine only** (`bespoke-infer/cores/vene-flashnext-cuda`). Cherry is built by a different agent: no cherry
  work here. Bespoke-Harness is out of scope. The web UI is an eventual goal after the core work — not on this plan.
- **Model fixed:** unsloth UD-IQ3_XXS GGUF (Qwen3.8 Flash Next) with the bundle `configs/shell-vene-gguf.toml`. No
  quant decisions on this plan.
- **Goal, every track:** parity with Strata on the same quant, then a stable, consistent **+10 %** — decode, prefill,
  and both at depth. Measured with the matched scripts, interleaved, ≥ 2-3 reps.

## Standing rules (details in HANDOFF §3)

- Copy Strata's **whole mechanism** (read its source first); a transplanted Strata setting that makes us slower means
  we copied it wrong. Ours may differ or be better.
- Quality gates: output-identical where the change claims it (pfab byte compare, unit tests); otherwise KL — 4-case
  prefill (sim/pfab.sh) and 21-case decode (sim/g1kl2.sh) — no regression beyond noise.
- Fixed constraints: KV q8 at 256k context; n-gram table lossless and on disk (only a ≤ 500 MiB hot set in memory);
  target sampling as the benchmarks run it (temperature 1.0), never greedy.
- Every optimization is a toggle with measured speed / memory / quality; defaults change only on a measured win.
- VENE: GPU work under `flock /mnt/barbara/bespoke/gpu.lock`; one engine at a time; build in your own worktree.

## P · Decode parity — TOP PRIORITY (2026-11-18, after cuda L-182..L-184)

**Standing 2026-11-18 evening (cuda L-186..L-190; depth.sh gate h2h, seeds 11 / 22 × 2, ms/token ours vs Strata):**
dec8k 10.98 vs 10.89 (parity, within noise); dec32k 11.52 vs 10.73 (+7.4 %; same-work pair 11.64 vs 10.44: ~2.5 ms
per round at 32k); pf8k ~2,260 vs ~2,380 tok/s, pf32k ~2,380 vs ~2,770 (−14 %). Remaining at 32k, ranked:
1. T3 / T4 verify windows (+1.1-2.4 ms in graph traces): expert staging over PCIe 9.1 vs 5.7 ms per T4 window
   (our split: 2 CPU per layer, rest PCIe; Strata's split and cap 3 re-tested — neutral / worse), QSA attention core
   +0.25 ms per window (P6).
2. Drafts: computed-then-dropped drafts ~0.6 per window (~0.8 ms); per-draft GPU 1.1 vs 0.73 ms (MTP experts staged,
   EXL3 projections; pinning and Strata's drafter re-tested — neutral).
3. Prefill (track B): first-pass n-gram stall now ~0.5 s (I/O depth 256), MoE combine 517 vs 228 ms (per-chunk
   re-reads of the outputs), dense GEMMs, HC +190 ms, GDN +100 ms.

Standing at L-184 (same session, ms/token ours vs Strata): sampled dec8k 11.3 vs 10.5, dec32k 12.5-13.2 vs 10.9-11.0;
greedy dec8k 10.4-10.7 vs 9.1-9.4, dec32k 11.1-11.7 vs 9.7-10.1. Per round at parity under nsys graph tracing. Build
with `cargo build --release -p vene-flashnext-cuda` (plain builds skip the CUDA crate); prove A/Bs with `spinctl`.

- [ ] **HC chain beyond parity (owner 2026-11-18, after L-205: "optimized further") — plans in [docs/plans/hc/](plans/hc/),
      written after reading the sources (ours, CUTLASS, FlashInfer norm.cuh, DeepSeek TileKernels mHC) and ncu byte
      counts.** Order:
      HC1 [x] (L-206: −9 %, identical; bytes were not the limit, latency was) [upmix raster order](plans/hc/hc1-upmix-raster.md): w_up re-read per token tile (dram read 85 MB vs ~50
      needed) — swap grid roles; bit-identical; est. −0.15 s pf32k.
      HC2 [x] (L-207: −27 %, KL 0.1541) [norm single read](plans/hc/hc2-norm-single-read.md): FlashInfer's fused add-RMSNorm design (float4,
      register-resident, no second global read); KL-gated; est. −0.1 s pf32k.
      HC3 [x] (L-208: closed — B net-negative after HC2 by accounting; A′ measured +59 ms, dropped) [norm folded into the down GEMM](plans/hc/hc3-norm-in-gemm.md): DeepSeek mHC structure (sqrsum with the
      split-K partials, norm weight merged, inject folded algebraically, upmix writes hs); value-range check first;
      staged A / B, KL-gated; est. −0.3 s pf32k (stage B). High effort.
      HC4 [ ] [decode HC weights pf3z](plans/hc/hc4-decode-hc-pack.md): measure first — L-115 found the decode HC
      kernels L2 / latency-bound (no gain from packing); proceed only if DRAM-bound.
- [ ] **Strata differences, in impact order — plan: [docs/plans/strata-diffs.md](plans/strata-diffs.md), one plan per item in [docs/plans/sd/](plans/sd/)** (2026-11-18):
      SD0 [x] (L-192) re-baseline with Strata on its bf16 PLE table, direct reads, same drive as ours;
      SD1 [x] (L-192: neutral in-run, ours stays) CPU / PCIe miss split;
      SD2 drafts (spin-wait on mapped results, propose the last computed draft on the sampled path, q8_0 drafter, MTP KV
      in the round graph; est. 0.8-1.2 ms per window); SD3 prefill dense GEMMs (f16 producers, hgemm per shape; est.
      0.55-0.85 s at pf32k); SD4 [x] (L-194) int8 KV window in VRAM + raw copies (est. 0.1-0.2 ms per window, ~400 MiB VRAM);
      SD5 prefill MoE combine once per layer (est. 0.29 s); SD6 HC projections + GDN norm fusion (est. ~0.6 s); SD7 first-pass
      n-gram gather (re-assess after SD0); SD8 QSA block scores.
- [x] P0a (cuda L-186: 69.0 GB, 0.025 % spill, gates passed; pk12 kept until P0b re-sources the hot set) **n-gram table in Huffman pages, 4 KiB-aligned** (was L1; owner 2026-11-18: before the reader, so the
      reader is written once for the final format; quant-study 06, R3p; lossless, replaces pk12 on disk). Packing
      reads / writes ~180 GB on the n-gram NVMe: run it in a quiet window, never during a benchmark.
      Layout: **19 rows per 4,096-byte page, page-aligned** — 19 u16 row offsets, the 19 rows' sign+mantissa bytes
      (19 × 160, fixed positions) and their exponent codes (per-table canonical Huffman, length-limited to 12 bits, one
      4096-entry decode table). A row read = exactly one 4 KiB block (pk12's unaligned 241-byte rows straddle two
      blocks ~6 % of the time). Pages over budget (0.18 % measured) spill: a page bitmap (~2 MB in RAM) + their rows
      as pk12 in a side file. Measured on the 128M-value sample (`bespoke-infer/tools/bf16pack/ng4k.py` on the `ngram` data set): **67.5 % of BF16,
      ~69 GB instead of 78 GB.** Decode on the gather thread (~160 table lookups per row, negligible next to the read).
      Work: packer + reader in `crates/model/src/ngram_pack.rs` (new format beside pk12, kept as the fallback), the
      engine's n-gram gather (cuda L-145 / L-160 / L-161 paths) and the hot set (L-161: its in-memory rows unchanged).
      Gates: every row decodes to the BF16 original (full pass, as the pk12 packer does); prefill outputs byte-identical
      (sim/pfab.sh) and decode fingerprints identical; fresh-prompt prefill (sim/fng.sh, interleaved ×2) no slower;
      disk size recorded. Delete the pk12 table only after the gates pass.
- [x] P0b (cuda L-187: default; cold prefill +2-8 %, decode neutral) **Strata-style on-drive n-gram (PLE) reader** (on the P0a format) — plan: [docs/plans/ngram-reader.md](plans/ngram-reader.md).
      One pinned I/O worker, O_DIRECT async reads (io_uring, 256 deep) with page dedupe, issue / collect timed to
      draft and PLE-flag points, a bounded row cache inside the 500 MiB rule, batched prefill gathers, SSD keep-alive;
      replaces today's thread-per-prefetch + rayon + page-cache reads (likely the cause of P3).
      Done when: collect wait ≈ 0 (decode and prefill), CPU tier at 32k sampled ≤ 82 µs / expert, no regression.
- [ ] P1 **What Strata gains untraced (~2.5 ms / round).** Under graph tracing both engines' rounds match; untraced
      Strata is ~2.5-2.9 ms per round faster, we are not. Measure both untraced at fixed widths with in-graph stamps only
      (per-round GPU busy vs idle, gaps between graphs); read Strata's verify.cpp window loop for cross-round overlap
      (draft beside commit, early next-window launch, side branches); port what we lack.
      Done when: untraced fixed-width windows within ±0.5 ms of Strata's (16.1 / 20.9 / 24.1 / 28.3 ms at T1..T4).
- [x] P1a (cuda L-185: candidates in the graph into mapped memory, 0.21 → 0.01 ms / round, token-exact) **Head pick inside the verify graph** (Strata `Verifier::run`: the head argmaxes / samples in the window graph
      and writes tokens to mapped memory; the host just reads them after the sync). Ours runs topk_rows after the graph
      (two launches, a D2H copy, another sync: ~0.2 ms / round). Capture the greedy pick (bias-aware) and the sampled
      path's top-32 candidates into the verify graph, written to mapped host memory.
      Done when: the post-graph candidate step ≈ 0 in BESPOKE_HOST_TIME; token-exact on dbench.
- [ ] P1b **Host work around the window down to Strata's ~0.2 ms / round** (ours ~0.4-0.5: flush / land / settle,
      input staging, spec_buffers before the launch; candidates and cache_update_deferred after the sync). Move what
      can run beside the GPU (cache_update_deferred during the next draft, as the late flush; staging before the
      previous sync returns where safe). Done when: host-side time outside the GPU span ≤ 0.25 ms / round.
- [x] P1c (cuda L-185: built, token-exact, no in-run gain on the 3090 → opt-in BESPOKE_GDN_SIDE=1) **GDN side branches** (Strata SIDE_MIXER=2, its sm_86 default; verify.cpp record_window GDN block): the a/b
      gates on one side stream beside the projections, the z (gate) projection on a second side stream beside qkv and
      the conv (z is read only after the recurrence). Ours runs qkv, z and ab in line: "G qkv/z proj" 2.34 + "G ab
      proj" 0.26 = 2.6 ms / T4 window vs Strata's visible 1.94. Done when: the GDN projection stages ≤ Strata's;
      bit-identical (dbench); in-run A/B wins.
- [x] P1d (cuda L-185: re-measured in-run 8k / 32k, neutral → stays opt-in) **QSA indexer branch** (Strata side_ branch: key, snapshot, append, query, select beside q / k / v). Ours is
      built (BESPOKE_QSA_BRANCH / feature qsabranch), opt-in since an A/B from before the harness was proven. Re-measure
      in-run; adopt if it wins. Done when: decided by a proven in-run A/B at 8k and 32k.
- [ ] P1e **MoE tail fusions** (Strata post(l)): hit rows added inside the combine, only the CPU rows copied from
      mapped memory with the wait fused into the copy, the PCIe group launched as a small striding grid instead of the
      full cap. ~0.1-0.2 ms / window. Done when: bit-identical; in-run A/B no worse.
- [x] P2 (cuda L-185: the MTP draft layer's pool = its 32,768-cell dense window + Strata's ring slack; overflow 619 → 0, evictions 207 → 119; dec32k sampled 12.5-13.2 → 11.6 ms/token) **32k KV-streaming overflow.** Per 1024 tokens at 32k: 765 MB re-copied from RAM, 207 evictions, overflow 619
      (masked pages — a correctness issue too). Size the pool for prompt + generation or match Strata's ring sizing.
      Done when: overflow and evictions 0 at 32k; in-run A/B + KL pass.
- [x] P3 (cuda L-185: fixed by P2 — 94 → 78 µs per expert at 32k sampled) **CPU tier at 32k sampled.** 94 µs per expert vs Strata 81 (32k greedy: 80 vs 80). Find what runs beside the
      CPU window only on the sampled path (n-gram prefetch I/O, sampler host work, KV copies); pin or defer it.
      Done when: ≤ 82 µs per expert at 32k sampled.
- [ ] P4 **Router + plan stage (~0.5 ms / window at T4).** Ours ~33 µs per layer vs ~21. Faster router GEMV (bf16
      512 × 2560, now a block per row, ~10 µs); the doorbell's activation copy to host on a side stream beside the
      router GEMV instead of one block inside the fused head.
      Done when: router + plan stamps ≤ 1.02 ms per window at T4; bit-identical or KL-passed; in-run A/B wins.
- [ ] P5 **GDN in_proj_ab (+0.18 ms / window).** The bf16 multi-row GEMV (block per output row, every block re-reads all
      T activation rows) → several output rows per block, as Strata's multi-row mmvf.
      Done when: "G ab proj" ≤ 0.1 ms per window at T4; token-exact on dbench.
- [ ] P6 **QSA attention core (+0.3-0.4 ms / window at T4).** Our indexer score / select / attention kernels vs
      Strata's block_scores_rows / block_topk_wide / attn_chunk at equal widths (its qsa_rows_bench + ours); port
      what loses. Done when: "Q attention core" at T4 within 0.1 ms of Strata's at 8k and 32k.
- [ ] P7 **Final served verification (gate).** Interleaved served A/B vs Strata — sampled (the target metric) and
      greedy, seeds 11 / 22, 8k and 32k, ≥ 2 reps; KL on every adopted non-identical change; LOG / STATUS updated.
      Parity = ours ≤ Strata on every point.

## 0 · Quick wins (do first)

- [x] Q1 **Grammar-constrained `tool_choice: auto`** (owner, 2026-11-16). Today only `required` / named tool choices and
      `response_format` are constrained (sdk/serve/src/constrain.rs); `auto` calls are parsed after the fact, so a
      malformed call (bad JSON, wrong argument types, unknown tool) can reach the client. Grammar: free text (and
      reasoning), then zero or more well-formed calls of the declared tools — the strict part entered on the model's
      tool-call opener (llama.cpp's "lazy grammar" idea), with llguidance and the per-request Lark grammar we already
      have. Gates: tools/serve_matrix.py (all 32 checks, on the GGUF bundle), a Pi session, unit tests in constrain.rs,
      no measurable speed cost (spec rows masked as today).

- [x] Q2 **Router and the other float tensors exactly as in the file — never rounded** (owner, 2026-11-16: the router
      must never be quantized in any way). Verified 2026-11-16 (`bespoke-infer/tools/gguf_float_check.py`): the GGUF
      stores the router (`ffn_gate_inp`, 48 × 512 × 2560), the shared-expert gate, GDN `ssm_alpha` / `ssm_beta` (our
      in_proj_a / b), HC inject and the conv1d weights as F32 holding **100 % BF16-exact** values; `gguf.rs`
      `dense_f` stores them as **F16** (the EXL3 checkpoint's dtype) **without an exactness check** — 0.030 % of router
      values change (the smallest flush toward zero), in_proj_a / b 0.09 / 0.04 %. The norm vectors (hc_norm, q / k
      norms, indexer norms) are genuine F32 (only 7–67 % BF16-exact) and are rounded to F16 / BF16 too. The MTP
      layer's router comes from the EXL3 checkpoint, already F16.
      Change: (1) store BF16-exact tensors as BF16 (exact, same size) and genuine-F32 vectors as F32 (KBs);
      `dense_f` refuses a lossy conversion of these names; (2) the MTP layer's router / gates from an exact source
      (the BF16 checkpoint or the MTP GGUF), not the EXL3 F16; (3) every reader accepts BF16: decode GEMVs already do
      (`ldw`); the merged router + shared-gate GEMV (D.S.W10 M3, requires wtype 0) and the merged in_proj_ab
      (D.S.W11 G2) must accept wtype 1; the prefill dense GEMM accepts only F16 / int8 (`dense_rows_w` ensure) and
      needs a BF16 path (the 3090 runs BF16 MMA at full rate with f32 accumulation) or an f32 path for these narrow
      matrices; (4) the activation side: ours multiplies f32 activations, Strata (copying the reference) rounds the
      activation to BF16 (`moe_route`: "the fp16 activation here … flips a selection") — A/B f32 vs BF16 activation.
      **Correction (2026-11-16, measured):** the norm vectors are not genuine F32 — the file stores 1 + w (llama.cpp's
      fold) and after the loader's −1 shift they are 100 % BF16-exact; so every float tensor is stored BF16 (no F32 path).
      Built: gguf.rs stores all of them BF16 and fails the load on a non-exact value (except HC → Q3 and the Q8_0 PLE
      key / value); merged GEMVs accept BF16; prefill `dense_gemm2_bf` (BF16 MMA). Toggle BESPOKE_EXACT_FLOATS=0.
      Result (WORKLOG 2026-11-16): KL equal, routing 100 % vs f64, speed equal; (4) f16 vs BF16 activations equal in KL
      (BF16 kept). Open: (2) the MTP router from an exact source (drafts only).
      Gates: routing agreement (top-10 sets per token) with a reference router computed in f64 from the file's
      weights on the 21 cases; 21-case decode KL and 4-case prefill KL not worse (expected: equal or better); speed
      within noise. Do before the S pass (it changes the baseline).
- [x] Q3 **HC matrices from the file's own Q8_0 bytes** (no dequantize-and-round at load). Verified 2026-11-16: the
      GGUF stores the four HC projections per layer (and output_hc) as Q8_0 (~0.64 GB); `gguf.rs` dequantizes them
      and stores **16-bit dense copies (~1.26 GB of VRAM, all read every forward)**, and the F16 rounding changes
      76–79 % of the values (relative error ≤ 4.9e-4) — we do not run the file's weights. Q8_0's numbers (int8 × one
      F16 scale per 32) are exactly our wtype 3 (int8 rows + F16 scale per 32, L-014 / L-034: load_w8, the fused HC
      kernels, dense_gemm3 read it) — so: load the Q8_0 blocks as wtype 3 byte-for-byte (re-laid out, no rounding).
      Check every HC reader added since (L-148 hc_norm16_rows / dense_gemm3h / hc_upmix2r, the verify and MTP
      paths) handles wtype 3, or extend it. Note: L-034's KL loss came from quantizing the *original* F16 HC to int8;
      here the file is already Q8_0, so this removes a rounding instead of adding one. Strata on NVIDIA reads a BF16
      dequantized copy by default; its `STRATA_HC_Q8` (the file's Q8_0) is default-on only on gfx12 / gfx1151
      (decode +2.5–10 %). Expected: ~−630 MB VRAM (~300 more expert-cache slots), HC reads halved.
      Gates: 21-case decode KL and 4-case prefill KL not worse beyond noise; decode / prefill matched benchmarks;
      VRAM and slot count recorded. Do before the S pass.

## Execution order (owner, 2026-11-16)

1. Q1 grammar-constrained `tool_choice: auto` (above), then Q2 (exact router / float tensors) and Q3 (HC from
   the file's Q8_0) — both change the baseline, so they precede the S pass.
2. **Current-state pass S** (owner: one pass — section S below): the A0 step map, the depth sweeps (M1 / C2), the
   drafter's matched-text test (A1.1) and the 200k reproduction (C1). Then the **decode plan:** A1 drafter (A1.1 matched-text test, then A1.2 / A1.3 as the result says) →
   A5 dense Q6_K GEMVs (Strata's MMVQ in-engine, launches) → A6 routing. Details in track A below.
3. **MTP parking during prefill** (Strata's "prompt room", moved into parity by the owner): B5 below — shares its
   work with A1.3 (all 512 MTP experts resident in decode, their VRAM lent to prefill).
4. Then the rest of A / B / C in their listed order; D only after parity + 10 %.

## S · Current-state pass (one pass, before the decode plan; owner 2026-11-16) — done 2026-11-16 (WORKLOG)

**Re-ordered by S5 (2026-11-16):** decode gap per round = staging +3.8 ms (8k) / +2.4 (128k), experts +1.4 / +0.7,
dense +0.6 / +1.3, routing +0.6, draft head +0.3; the drafter is better than Strata's (A1.1). Order: C1 → staging
(A2 / A3 and Strata's staging path) → A7 experts → A6 routing → A5 dense. Prefill: HC (B7 / B3, +0.9 s at pf32k),
host idle (B1 / B2, +1.2 s), dense (B4 incl. the Q2 dense_gemm2_bf, 879 ms), GDN (+0.16 s).

Goal: one consistent picture of both engines on current main — every point the plan targets, the per-round step maps,
the drafter on identical text, and the 200k crash. Nothing gets optimized in this pass.

- [x] S1 **Inputs** (no GPU): 32k = W5 code-1 32k, 64k = W5 code-1 64k (backends-ab/w5-prompts-rafid-clean.json);
      128k and 200k = `sim/deep200k.txt` truncated to exactly 131,072 / 204,800 prompt tokens by our tokenizer (both
      engines get the same text; check Strata's prompt_n matches within the template's few tokens). 8k / dec8k as
      prof_points. Every depth point is a cold prefill of a distinct prompt, then 512 decoded tokens on that prefix.
- [x] S2 **Tooling** (no GPU):
  - `tools/depth_points.py` (prof_points' protocol and sampling, temperature 1.0, owner's EOS bias): points
    pf/dec at 32k, 64k, 128k, 200k; MODE=greedy (temperature 0) for S4; per point prompt_n / prompt_ms, predicted_ms,
    rounds, drafts, accepted; beside it a 1 Hz `nvidia-smi` sampler (VRAM used, SM clock, power, throttle reasons) →
    peak VRAM per point and a drift record.
  - `sim/depth.sh` (ENGINE=bespoke|strata, SEED, MODE, R=tree, POINTS): ours with the bundle config, Strata with
    `parity/wrap/strata-ud3xxs.json` (or the dtime variant for its per-window timing); one engine at a time under the
    GPU lock; copies the engine log next to the points.
  - Engine instrumentation: `BESPOKE_VRAM_LOG=1` prints free / used VRAM at prefill start / end, before the first
    verify / draft graph, and on any allocation failure (with the requested size and site), so an OOM names its buffer.
- [x] S3 **Depth sweep** (GPU): both engines × seeds 11 and 22, all points, sampled. Our runs with BESPOKE_STAGE_STATS,
      BESPOKE_CPU_STATS, BESPOKE_PF_TIME, KV stats; Strata with decode timing.
- [x] S4 **Drafter on identical text (A1.1)**: MODE=greedy, both engines, dec8k / dec32k / 64k / 128k (same text up to
      numerical ties) → drafts / round, acceptance, tokens / round; plus sampled seeds 33 / 44 / 55 at dec8k / dec32k
      for the means. Decision rule as A1.1.
- [x] S5 **Step maps (A0)**: nsys node traces of dec8k and dec128k for both engines → catprof per category and per
      kernel (as A5 / A6); graph-level traces of pf32k and pf128k for both → catpf. Output: which categories grow with
      depth faster in ours than in Strata's (attention / QSA indexer + select, KV streaming, staging, MTP-layer
      attention, host gaps).
- [x] S6 **C1 reproduction**: the 200k point through the serving path with BESPOKE_VRAM_LOG=1. If it fails: the
      failing allocation (from the log), the VRAM budget at that moment (expert cache, prefill pool, KV window, MTP KV,
      graphs), and which of the suspects it is — a context-sized buffer at the prefill → decode switch (verify / draft
      graph capture, QSA score / select scratch, MTP-layer K/V) or KV growth past the 32k window. Fix in C1.
- [x] S7 **Report**: LOG entry + HANDOFF §5 table — per depth: prefill tok/s, decode ms/token, tokens / round, drafts /
      round, acceptance, peak VRAM, both engines, Δ %; step maps 8k vs 128k side by side; the drafter verdict; C1 status.
      Then re-order tracks A / B / C by the measured gaps. Expected GPU time ~3-4 h (load ~1.5 min per run; a 200k
      prefill ~80-90 s per engine).

## M · Measurement

- [x] Matched decode (sim/ds.sh vs sim/sds.sh, dec8k / dec32k) and prefill (sim/pfs.sh, pf8k / turn512 / pf32k).
- [ ] M1 Depth matrix script for both engines: the W5 depth prompts at **32k, 64k, 128k, 200k** — prefill tok/s and
      decode ms/token, same seeds and sampling; Strata's twin as sds.sh. (200k-ok implies 262k-ok — owner.)
- [ ] M2 Baseline table of all points for both engines (current main), recorded in HANDOFF §5 and LOG.

Current matched numbers (2026-11-16): decode ~12.2 ms/token vs Strata 10.65 (~13 % behind); pf8k ~2,350-2,440 vs
2,520; pf32k ~2,480-2,560 vs 2,817.

## A · Decode → parity → +10 %

Known per-round map (L-156, node traces of 2026-11-15, before L-163..L-167): staging 7.53 vs 3.05 ms · dense GEMVs 9.15
vs 6.85 · experts 6.80 vs 6.03 · routing 0.89 vs 0.25 · attention fixed (L-157) · HC ours faster. Strata dec8k (seed
not matched): 233 rounds, 1.58 drafts / round, 76 % accepted, 23.0 ms / round; ours 228 rounds, 1.89 drafts, 66 %,
27-29 ms. **Caveat (L-136):** draft statistics depend on the generated text, which differs between the engines (their
samplers draw differently); L-136 found dec8k favouring Strata and dec32k favouring us, and Q8_0 MTP dense weights
changed nothing (greedy 155 vs 157 drafts accepted). The drafter must be compared on identical text first (A1.1).

- [ ] A0 **Fresh step map** of current main for both engines (node traces, same seed, sim/ds.sh / sds.sh + catprof.py
      per kernel): the 2026-11-15 traces predate the CPU-tier, adapt and draft-rule work.
- [ ] A1 **Drafter** (owner: likely the biggest difference — prove it first).
  - [x] A1.1 Matched-text comparison, both engines (2026-11-16, S4: ours 6–14 % fewer rounds on identical greedy
        text; per-round cost +27–35 % — the drafter is not the gap; WORKLOG S entry): (i) greedy target on the same prompts (dec8k, dec32k, 4 W5
        documents) — same text, so drafts / round, acceptance and tokens / round compare directly; (ii) sampled at
        seeds 11 / 22 / 33 / 44 / 55, means. Decision: tokens per round within ~3 % → the drafter is not the gap; effort
        goes to per-round cost (A5 / A6 / staging).
  - [ ] A1.2 (if A1.1 shows a gap) Calibration on fixed text (teacher-forced, gpu-mtp-eval): acceptance vs draft p, and
        drafts per round under Strata's rule, for each drafter variant against ours:
        - draft head: our int4 subset head (BESPOKE_MTP_DHEAD) vs Strata's — the main head's own Q6_K rows of the 106k
          subset through MMVQ with q8_1 input (src/core/mtp.cpp record_rest: native_mmvq over dhead_, row_top_prob);
        - MTP dense: EXL3 3.18 checkpoint (bundle) vs unsloth's Q8_0 MTP GGUF (BESPOKE_GGUF_MTP, built, L-136) vs
          Strata's rt (q8_0 projections, bf16 HC / router, f32 norms; tools/mtp_rt.py from Strata-data/mtp/mtp-q2_0.gguf);
        - MTP experts: EXL3 through our cache (can miss) vs Strata's Q2_0 blobs, all 512 resident (707 MB).
        Strata's draft p is the softmax probability of the argmax over the subset logits — the same quantity as our
        greedy path's argmax_final (our sampled path's top-32 p overstated it; fixed in Strata mode, L-167).
  - [ ] A1.3 Port what A1.2 shows, in order of effect: Q6_K subset head (mmvq_q6k port, A5); Strata's MTP weights
        (load its rt files or our own q8_0 / Q2_0 repack of the BF16 MTP); all 512 MTP experts resident with Strata's
        "prompt room" (src/core/mtp.cpp experts_lend / experts_reclaim: their VRAM lent to prefill, restored after —
        the owner's MTP-parking idea is this Strata mechanism; D3); the window rule + argmax drafts (BESPOKE_SPEC_STRATA,
        built). Gate: tokens / round and ms / token, sampled seeds, both engines.
- [ ] A2 **Expert cache adaptation** (BESPOKE_ADAPT, built, L-166 pending: works — hits hold under a high CPU share —
      but neutral alone). Re-test with A1; tune swaps / gain / decay to Strata's.
- [ ] A3 **Miss split** (BESPOKE_PCIE_FRAC / cap, L-165): re-test on top of A1 + A2 (the CPU share only pays once
      misses fall to Strata's ~3 per layer).
- [ ] A4 **Bug:** CUDA OOM on the request after a decode (turn512 prefill) whenever the CPU cap > 2 (cap 3 / 8).
- [ ] A5 **Dense GEMVs** (9.15 vs 6.85 ms per round). Per kernel (2026-11-15 traces): our Q6_K GEMVs gq_gemv_q6_k /
      gq_gemv2_q6_k_16 / _32 take 6.08 ms in ~249 launches vs Strata's native_q6_k_mmvq + b6_mmvq_rows 3.64 ms in ~197;
      bf16 (HC weights): Strata bf16_f32_mmvf(_multi) 1.67 ms vs our gemv_rows_* / gg_gemv_bf16 ~1.1 ms; our int4 draft
      head gemv_q4_rows 0.53 ms (2.7 launches, ~196 µs each). Steps:
  - [ ] A5.1 Wire the ported Strata MMVQ (kernels/gguf.cu mm_q81_quant + mmvq_q6k_c1..8, L-156: equal in isolation)
        behind BESPOKE_MMVQ=1 for the Q6_K decode / verify GEMVs, the q8_1 input quantized once per activation and reused
        by every projection that reads it (Strata's QDEDUP); in-engine A/B — isolation was never the question.
  - [ ] A5.2 Launch count / shape: one multi-row launch per matrix for all verify rows (Strata's b6_mmvq_rows: 2 rows
        per block, 4 warps); fold same-input projections into one launch (descriptor tables, SPEC graph hygiene).
  - [ ] A5.3 Draft head: Strata's Q6_K subset rows through MMVQ (A1.3) vs our int4 head — speed and acceptance.
- [ ] A6 **Routing** (0.89 vs 0.25 ms per round): ours route_topk2 (8.4 µs × ~51) + gq_uplan2 (9.6 µs × 48, the
      per-layer unique-expert plan on the GPU); Strata route_multi (4.7 µs × 33) + route (× 17), its plan built on the
      host by the CPU pool (src/core/expert_source.cpp). Steps: read route_multi and port its kernel; fold the plan into
      the route kernel (one launch per layer) or build it on the host as Strata does; target ≤ 0.3 ms per round.
- [ ] A7 Expert kernels (6.80 vs 6.03 ms): Strata's MMVQ-style expert GEMV (G.7 in the archive).

### A-S · Strata's whole decode MoE pipeline, ported and verified stage by stage (owner, 2026-11-17)

Owner: port the pipeline as a unit (earlier single-piece ports lost because their supporting parts were missing), then
verify each stage against Strata's own per-stage numbers (`STRATA_VERIFY_PROFILE` + `STRATA_SPEC_T_CYCLE`, ours
`BESPOKE_LAYER_TS` at the same boundaries) before any end-to-end verdict. A stage slower than Strata's = a wrong port.
Strata's pipeline on VENE (verify.cpp pre / post, expert_source.cpp plan; G = 1, device plan off, PCIe mode "kernel",
pcie-frac fixed 0.35 → pcie_num 90):
- [x] A-S1 Split rule: misses in routing order; the last m = (nmiss · 90) >> 8 to PCIe, every other miss to the CPU (no
      cap); a PCIe expert without a staging slot stays on the CPU.
- [x] A-S2 Order on the main stream: route → plan → doorbell → (shared expert forked late, own stream) → quantize x →
      VRAM-hit experts → full-width fetch of the PCIe share (Strata's fetch_blobs: 384 × 256 threads, serial) → PCIe
      experts → wait + copy the CPU rows → join → combine.
- [x] A-S3 Stamps at Strata's boundaries (router+plan+bell, shared+quant, VRAM hits, fetch, PCIe grp, waitCPU,
      copy+combine) with a serial mode matching its profile mode; per-T comparison with its T-cycle profile.
- Deviation (stated): the plan is computed by the same rule on the GPU (planner) and by the CPU worker from the doorbell
  (as BESPOKE_CPU_EARLY, checked by BESPOKE_CPU_EARLY_CHECK) instead of on the host and published back (flag A: Strata
  waits ~6 µs per layer for it).
- [x] A-S4 Strata's decode cache policy (cuda L-173): profile fill, MTP pinned, no admissions, usage per routed entry,
      its swap rule + decay, copies landing at a window's start, no wait (its sm_86 default), lent slots refilled.
- [x] A-S5 Sized slots (L-174): 7,770 → 8,377 slots in the same VRAM.
- [ ] A-S6 Strata's sm_86 default switches (src/core/nv_defaults.cpp) are part of what it runs here: check each against
      our kernels — SIDE_MIXER=2 (mixer input work on graph branches), ATTN_DAILY (decode attention), GR_UP75 (HC read),
      GU_SWIGLU (grouped gate/up + SwiGLU + q8_1 in one kernel), QSA_ROWS (indexer block scores ≤ 4 queries),
      B6_MMVQ_ROWS; ADAPT_NOWAIT / LAG (done, A-S4), CPU_IQ_ALL_EXACT1 (CPU kernels still at parity, L-174).
      Already ours: GU_SWIGLU (gq_moe_guq, G.S), B6_MMVQ_ROWS (mmvq_q6k). Not yet audited, all outside the MoE (where
      ~6 ms of the T5 gap is): SIDE_MIXER=2, ATTN_DAILY, GR_UP75, QSA_ROWS.
- [ ] A-S7 Remaining stage gaps at T5 (L-174): fetch 9.86 vs 7.22 ms, VRAM hits 5.59 vs 4.60, shared 1.88 vs 1.40, PCIe
      grp 1.19 vs 0.60; outside the MoE ~18 vs ~12 ms per T5 window (draft, attention / GDN, head).
- [ ] A-S8 Cache comparisons in greedy mode (sampled text moves miss counts run to run; greedy does not hold our forced
      widths yet: T5 53 / T1 34 / T2 26 windows), both engines back to back (VENE drifts ~10 % within hours); MTP experts'
      storage (Strata Q2_0, 675 MiB; ours 512 slots).
- Served (×2): the full port is level with our default per round (dec8k 25.1 / 26.9 vs 24.9 / 25.8 ms); opt-in.
- Since (L-175..L-178): in-run A/B harness (BESPOKE_AB, per-arm graphs, per-arm acceptance); adopted 4-row expert
  chunks (T5 −2.5 / −5.8 %), route_warp (bit-identical), dense drafter window (8k −3.6 % ms/token); measured neutral
  or worse: 6th pool participant, one-thread CPU wait, PCIe share 0 / 0.6, QSA indexer branch, Strata's draft rule,
  full draft head.
- [ ] A-S9 Per-row verify cost: Strata ~3.7 ms per extra row (its fixed-width bench, verify only), ours ~4.9. Stamped
      vs its profile per row: 5.0 vs 4.6 — the rest is what its unprofiled mode overlaps (side mixer, shared stream).
- [ ] A-S10 Drafter calibration: ours passes the 0.70 gate more often at lower acceptance than Strata's (same rule);
      check the MTP weights / format against Strata-data/mtp/rt (tools/mtp_rt.py) and the draft head's precision
      (int4 vs its Q6_K / Q8_0) with ≥ 4,096-token in-run A/Bs.

## B · Prefill → parity → +10 %

Known pf32k gaps (L-158): n-gram waits, dense GEMM +620 ms, HC +200, GDN prep +170, routing +100, pass-start pool
mapping ~+130, host gaps ~170. Attention and experts at parity or better.

Code comparison (2026-11-16, Strata src/prefill/prefill.cpp vs our engine/src/prefill.rs; no new measurements):
Strata reads a prompt chunk-major in 8,192-token chunks with a persistent 384-slot expert ring; from that chunk size on
an issuer thread streams every non-resident expert of every layer in a fixed order (entry k into slot k % ring, issued
once entry k − ring is consumed), so copies run continuously through the attention halves. Ours is layer-major in
passes of up to 16k rows; each layer's non-resident set streams into a pool while that layer's mixers run (also
routing-independent), but the pool is allocated per pass and each layer's copies start only when the main stream
reaches the layer.

- [ ] B1 **Routing on the device** (routing +100 ms, most host gaps ~170 ms at pf32k): our MoE reads the routing back
      at every layer (`s.clone_dtoh(&idx)` in prefill.rs, a full sync, 48 per pass) to group tokens by expert on the
      host; Strata stays stream-ordered (`route` → `mmq::group` on the GPU → grouped expert GEMMs). Port: a GPU counting
      sort by expert (counts, offsets, token lists) feeding the grouped expert kernels from device-side lists (grid over
      all experts, empty ones exit), stats / traces read once per pass. Output-identical (same per-expert token order).
- [ ] B2 **Persistent ring + continuous issue** (pass start ~130 ms): we drain both streams, trim the memory pool,
      query free VRAM and allocate the pool synchronously at every pass start; Strata's ring is persistent (borrowed
      cache slots + the MTP experts' VRAM, B5). Port: allocate / borrow the ring once per prompt (or keep it), and issue
      copies one ring ahead across layer boundaries (slot reuse guarded by per-slot consumed events) instead of
      layer-start → layer-end.
- [ ] B3 **f16 producers** (dense GEMM input conversion, ~0.18 s per pf32k, and the GDN norm pass): Strata's HC writes
      the mixed activation in f32, bf16 and f16 at once (`gr_mix_r` / `gr_upmix` outputs mixed / mixed_bf / mixed_h) and
      its projections read f16 directly; its GDN recurrence applies the gated norm and writes f16 (`y_h`) for the out
      projection. Ours converts f32 → f16 in `hg4_rows` before every dense GEMM and runs the gated RMSNorm as its own
      pass writing f32. Port: HC / mixer kernels emit the f16 copy; the chunked GDN scan fuses the gated norm and
      writes f16; the GEMMs take f16 input directly.
- [ ] B4 **Dense GEMM** (+620 ms in L-158, before hg5 / hg7): served effect of hg7 (L-164) in S5; then the remaining
      shapes (narrow N / M tails; peer session's hg7 work).
- [ ] B6 **N-gram first pass**: the first pass's gather is exposed (later passes hidden by the double buffer, L-159);
      Strata's first chunk is ≤ 8,192 tokens (and its table is in RAM — not allowed for us). Port: a smaller first pass
      (e.g. 4,096 rows) so the exposed gather is short, then full passes; measure the extra pass's cost (L-152).
- [ ] B7 **HC / GDN kernels** (+200 / +170 ms in L-158): after B1-B3, compare per kernel with Strata's sequence (HC:
      gr_norm_rs → bf16 down GEMM → gr_silu → gr_upmix (up + mix fused) → inject GEMM → gr_mix_r; GDN: qkv / gate from
      f16, alpha / beta bf16 GEMMs, gdn_gates, gdn_conv, recurrence with fused norm) using S5's step map.
- [ ] B8 **Pass structure and turn-sized prefills**: Strata's prompt CPU share (on for chunks ≤ 3,072 tokens; its log:
      answers differ slightly, mean KL ~0.004-0.01) vs ours (G.S3 PfTask) — compare at turn sizes. turn512 is not like
      for like: Strata re-reads its own reply (checkpoint at the prompt's end: reused 7,687, read 1,032), we keep the
      decode state (reused 8,196, read 520) — compare at equal tokens read, and keep our advantage.
- [ ] B5 **MTP parking during prefill** (owner's idea 2026-11-08; Strata does it — src/core/mtp.cpp experts_lend /
      experts_reclaim, the prompt path's "room" slots are the MTP experts' bytes): release the MTP layer's experts
      (and draft head) VRAM to the prefill expert pool during long prefills, restore in place before decode (graphs
      keep their addresses); gate on pf8k / pf32k / turn512 and the first decode round's latency. D4 V4 later parks for any request
      with images too (the vision encode runs in this room).

## C · Long context → parity → +10 % (alongside A / B)

- [~] C1 **Show-stopper:** OOM after a ~200k-token prefill (S6, 2026-11-16: reproduced and diagnosed — the prefill
      pool reserve omitted the KV staging copy and the QSA scores (fixed); remaining: free VRAM drifts down over the
      passes and the pass size is fitted once per prompt → interim: 8k passes past 128k (200k prefills 2,044 tok/s and
      decodes, 2026-11-16); open: the root cause, to get 16k passes back at depth) (archive D.9, L-127; was gpu-spec-eval, KV streaming on).
      Reproduce on the GGUF bundle at 200k, fix.
- [ ] C2 Depth matrix (M1) both engines; find the steps that scale worse than Strata's (attention / QSA indexer and
      select, KV streaming, staging at depth).
- [ ] C3 Attention / QSA at depth: re-evaluate the archived W13 items on the GGUF core (QSA select at 128k-256k,
      single-pass verify scoring, f16 indexer keys) — port Strata's method where slower.
- [ ] C4 Prefill at depth (64k-200k) and decode at depth to parity, then +10 %.

## D · After parity + 10 % on A / B / C (owner, 2026-11-16: not before)

- [ ] D1 **Per-layer KV quantization** (RadianceMemory's autoquant, DESIGN §5.3, CARRYOVER R2): per attention layer,
      K and V separately, the cheapest layout whose KL stays within noise of q8 (tune / held-out split). Smaller KV →
      more cells in the VRAM window, less streaming at depth, more VRAM for the expert cache.
- [ ] D2 **KVarN as a candidate layout in D1's search** (arXiv 2606.03458: Hadamard rotation + dual-axis variance
      normalization, 2-4 bits; JunkInfer's KVarN-6 KL 0.00136). Slower per cell but smaller; per-layer KVarN inside an
      autoquant search is, as far as we know, new (research roundup 2026-11-07).
- [ ] D4 **Vision** (owner, 2026-11-16: after parity + 10 %) — plan below ("D4 · Vision plan").
- (D3 MTP parking moved into parity work as B5 — owner, 2026-11-16: it is a Strata mechanism.)
- [ ] D5 **Ideas mined from the Strata forks** (owner, 2026-11-17: after Strata parity — until then no new clever
      solutions, only our existing plumbing brought to Strata's level). Source: `bespoke-infer/tools/parity/forks/`
      (RESULTS-2026-11-17.md; both forks built on VENE under `/mnt/barbara/bespoke/forks/`).
  - [ ] D5.1 **Decode without PCIe staging** (adamant / Basalt): every cache miss goes to the CPU tier, `pcie=0.0%` on
        every decode request, 87-91 % cache hits; adamant decodes ~4 % faster than Strata at 32k on VENE. Our stamps show
        the PCIe stage copy slows the resident experts beside it by 44-55 % (cuda L-170).
  - [ ] D5.2 **Smaller expert-cache slots** (adamant): 8,518 slots in 16.21 GiB (1.95 MiB per slot) vs our 7,770 of
        2.08 MiB.
  - [ ] D5.3 **adamant's tuned MTP drafter** (`mtp/dense` of the official packs, a self-distilled draft layer; the
        Basalt repo's `convert/mtp/rt/dense.bin`, ~116 MB — ask before downloading).

### D4 · Vision plan (researched with the owner, 2026-11-16)

**Design in one line:** our own BF16 vision tower inside the engine, weights in pinned host RAM streamed block by block
through two VRAM slots with the copy hidden behind compute, the whole encode living in VRAM borrowed for its duration
(B5's parked MTP room first) — **no VRAM held for vision between images**, plus Strata's image-hash embedding cache
and per-cell (t, h, w) rotary table on the language-model side.

It merges the two designs discussed: Strata's on-demand / borrowed-VRAM pattern and hash cache, HyperQwen's streamed
tower. Strata's separate encoder process is not built (it is llama.cpp; our own encoder in a separate process could
not use the MTP room); it stays the **measured baseline** (V9).

**HyperQwen, read from source** (`syv-ai/HyperQwen` PR #36, `patches/vision-tower-cpu-offload.patch`, still in its
vLLM 0.33.0 series; vLLM v0.33.0 `model_executor/offloader/uva.py`): the tower's 27 blocks + merger go through a
dedicated `UVAOffloader` with `uva_offloading = False`. At load each parameter becomes `p.data.to("cpu").pin_memory()`
(weights are loaded straight into the pinned tensors). At forward a replaced `module.forward` copies the module's
`state_dict()` with `.to(cuda, non_blocking=True)` **on the compute stream**, runs `functional_call` on those copies
and drops them (caching allocator). **No prefetch, no copy stream:** 296 → 333 ms per 8,192-patch image, +37 ms =
870 MiB at ~24 GB/s, i.e. the full copy, serialized. Peak 308 MiB = 9 MiB resident weights + one block + **~270 MiB
of PyTorch activations** (the "~300 MB" is activations, not weights). UVA zero-copy: 3,327 ms (GEMMs re-read tiles
over PCIe). Bit-exact vs resident.

**Verified facts (2026-11-16, from files and code):**

| Item | Value | Source |
|---|---|---|
| Tower | 27 blocks, hidden 1152, FFN 4304, 16 heads (head_dim 72), patch 16, temporal patch 2, merge 2, out 2560 (= LM hidden), no deepstack (`deepstack_visual_indexes: []`), block act `gelu_pytorch_tanh`, merger act exact GELU, LayerNorm ε 1e-6 with bias | BF16 checkpoint `config.json` (`Qwen4ExpForConditionalGeneration`); vLLM `qwen3_vl.py` |
| Sizes (BF16) | blocks 785.6 MiB (29.1 MiB each), merger 63 MiB (fc1 4608² 40.5 + fc2 4608×2560 22.5), patch_embd 3.4, pos_embd 2304×1152 (10.1 MiB as F32 in the mmproj); total 865.5 MiB | `mmproj-Qwen3.8-Flash-Next-BF16.gguf` header (Strata-data); checkpoint has the same 333 `model.visual.*` tensors |
| Same tower as HyperQwen's 27B | yes, except the projector width (5120 there): their timings carry over | both configs |
| Lossless pk12 on the tower | exponent entropy 2.63 bits; 160-value rows with spread ≤ 15: 98.6 % (64-value: 99.5 %); pk12-style size **75.7 %** (entropy-coded bound 66.4 %) | `bf16_exp.py` on the mmproj, 444M values |
| LM rotary | interleaved M-RoPE, sections [11, 11, 10] over 32 rotated pairs (head_dim 256 × 0.25); pair i takes stream i % 3 (t, h, w) | `config.json` `rope_parameters`; Strata `mrope.hpp` (ggml IMROPE) |
| Image positions | image at prompt position p, merged grid gx × gy: cell (x, y) gets t = p, h = p + y, w = p + x; text after it continues at p + max(gx, gy) | Strata `generate.cpp` GENI path (mtmd's rule) |
| Image tokens | `<\|vision_start\|>` 248053, `<\|vision_end\|>` 248054, `<\|image_pad\|>` 248056; the template emits **one** pad per image (`Picture N: <\|vision_start\|><\|image_pad\|><\|vision_end\|>`) — the server expands it to (gh/2)·(gw/2) pads | `chat_template.jinja`, `tokenizer.json` |
| PLE / n-gram at image cells | Strata keeps token id 248056 in the n-gram hash for image cells | Strata `generate.cpp` (`qwen4exp.ple.image_token_id`) |
| Preprocessor | `Qwen2VLImageProcessorFast`, shortest_edge 65,536 px, longest_edge 16,777,216 px (up to 16,384 image tokens), mean = std = 0.5 | `preprocessor_config.json` |
| Token caps elsewhere | Strata GPU default 1,024 image tokens (#3690: unclamped became 93,700); HyperQwen 2,048 | Strata `server.py` `Vision.DEFAULT_MAX_TOKENS`; HyperQwen `launcher_common.sh` |
| Our engine today | rope angles from `prm[0]` (decode `attn_prep*`, flashnext.cu) and `rope_cs_rows(p0)` (prefill.cu:531) — the same value is the cell index for masks / QSA windows; BF16 m16n8k16 MMA already used (gdnc, prefill.cu:2303); dense GEMMs are f16 (hg5 / hg7); `request.rs` rejects media ("served text-only"); prompt cache keyed by `Vec<u32>` tokens only (prompt_cache.rs); expert-cache VRAM release used by prefill (`release_chunks`, prefill.rs:1131); MTP experts **not** pinned in the GGUF bundle (`BESPOKE_MTP_PIN` unset; 512 × 2.08 MiB EXL3 slots ≈ 1.04 GiB when pinned) | code at 6abdbf7 |

**Budgets (arithmetic, to be measured in V3 / V4):** workspace for N patches = f32 residual N·4.5 KiB + bf16 LN
out N·2.25 KiB + bf16 qkv N·6.75 KiB (the pixel input reuses it) + MLP in 2,048-row chunks 17 MiB + output rows
(N/4)·10 KiB + weight slots 64 MiB (2 × 29.1 for blocks; the merger's fc1 + fc2 = 63 MiB in the same region) + 8.5 MiB
patch / pos embeddings → **~154 MiB at 1,024 image tokens (4,096 patches), ~218 MiB at 2,048 (8,192)**. Compute
~5.4 / ~15.1 TFLOP → ~70-90 / ~190-250 ms at 60-80 TF; the copy is ~1.3 ms per block against ~2.6-9 ms of compute
per block, so it hides fully behind compute.

**Steps** (order: V0 → V1 ‖ V2 → V3 → V5 → V4 → V6 → V7 → V9; V8 last, opt-in). Depends on B5 (MTP parking) and A1.3
(MTP experts resident) for the preferred VRAM source, and reuses B2's ring pattern (copy stream, per-slot events).

- [ ] V0 **Reference and fixtures** (no GPU). CPU reference tower in `crates/model` (f32 math from BF16 weights): patch
      embedding (conv3d as a [1536 → 1152] linear), pos-embed bilinear interpolation of the 48×48 table to the grid,
      2-D vision rotary, 27 blocks, merger. Weights: check the mmproj's tensors equal the checkpoint's `model.visual.*`
      bit for bit (then the bundle reads the single mmproj GGUF through our reader). Fixtures: 6 images (photo, text
      screenshot, document scan, tiny, 1:8 aspect, > 16 MP); their `pixel_values` / grids from HF's processor once in a
      throwaway venv, and Strata's `strata-vision` embeddings as a second, independent cross-check (offline measuring
      tools, DESIGN §10).
- [ ] V1 **Preprocessing** (`sdk`, Rust, CPU): decode PNG / JPEG / WebP / GIF first frame (a permissive crate, pinned,
      `cargo deny`), EXIF orientation (Strata #1229), RGB; smart_resize to multiples of 32 within the token cap
      (`BESPOKE_VISION_MAX_TOKENS`, default 1,024 — Strata's; ≤ 2,048 allowed) and ≥ 65,536 px; bicubic resize as the
      HF processor does; (x/255 − 0.5)/0.5; frame doubled (temporal patch 2); patchify in merge-window order →
      [N, 1536] bf16. Gate: grids identical to HF's; pixel values within one uint8 step on every fixture.
- [ ] V2 **Tower kernels** (own CUDA): BF16 GEMM from the hg7 tile family with BF16 MMA and epilogues bias / bias +
      tanh-GELU / bias + residual add into f32; LayerNorm (f32 in, bf16 out); 2-D rotary on q / k in place; varlen
      bidirectional flash attention, head_dim 72 (padded to 80), one sequence per image; merger (LN, 2×2 gather, GEMM
      + exact GELU, GEMM). MLP in 2,048-row chunks. Gate: every block and the final rows vs V0's reference (cosine and
      max relative error recorded per fixture); resident weights for now.
- [ ] V3 **Streamed weights:** one pinned host allocation (blocks + merger, ~849 MiB), patch / pos embeddings resident
      in the workspace; two device slots in a 64 MiB region; a copy stream fetches block i+1 while block i computes
      (slot reuse waits on the slot's consumed event). Toggle `BESPOKE_VISION_STREAM` (1 default, 0 = whole tower
      resident, for the A/B only). Gates: output bit-identical to resident; encode time within +3 % of resident at
      1,024 and 2,048 tokens (HyperQwen's serialized copy: +12.5 %).
- [ ] V4 **VRAM source, nothing held between images:** the workspace is sized per image (budget above) and taken from
      (a) B5's parked MTP room (≈ 1.04 GiB in today's slots; 675 MiB if A1.3 adopts Strata's blob format) — B5's park
      trigger extended to any request with images, even with short text; else (b) `release_chunks` on the expert cache
      as prefill does, grown back after. Request order: encode (or cache hit) → free the workspace → prefill (the room
      goes to the prefill pool as B5 plans) → restore the MTP experts → decode. `BESPOKE_VRAM_LOG` lines at encode
      start / end. Gates: no OOM with an image on top of a 200k prompt; first decode round after an image prompt equal
      to a text prompt of the same length; text-only serving unchanged.
- [ ] V5 **Language-model side:** (1) the server expands each `<|image_pad|>` to the image's token count; (2) prefill
      scatters the encoder rows into the pad cells after the embedding gather (L-141); n-gram / PLE ids stay 248056
      (Strata) — and check what the PLE conv (`ple_conv_kernel_size` 4) reads at image cells against the reference;
      (3) **M-RoPE table:** device int32 [cells][3] (3 MiB at 262,144 cells), pointer fixed before graph capture, null =
      identity (text-only bit-identical); `rope_cs_rows`, decode `attn_prep` / `attn_prep_r`, the QSA indexer's rotary
      and the MTP layer's attention read the position of pair i from stream i % 3; masks, KV cells and QSA windows
      stay on cell indices; (4) the MTP layer's input at image cells: match Strata's choice, measure acceptance on
      image prompts. Gates: text-only byte compare (pfab) and decode fingerprints identical with the table path built
      in; one image case (~300 image tokens) KL vs the `crates/model` CPU reference LM fed V0's reference rows.
- [ ] V6 **Caches:** embedding disk cache keyed by sha256(normalized bytes, token cap, tower id), f32 rows (~10 MiB per
      1,024-token image), size-capped LRU — clients resend every image every turn, so only the first turn encodes.
      Prompt cache and live-sequence prefix match key on the image spans (start, length, hash) as well as tokens (two
      different images have identical pad runs; today's key is tokens only); checkpoints carry the spans so the
      rotary table is rebuilt on import.
- [ ] V7 **API:** accept `image_url` (data: URIs; http(s) with size / time limits), Responses `input_image`; per-request
      image count and byte limits; advertise vision in `/v1/models` and the llama.cpp-compatible props. Gates:
      `tools/serve_matrix.py` + new checks (OCR round-trip, two images in order, the same image twice, an image in a
      later turn hitting the cache, too many / too large refused cleanly), a Pi session with an image.
- [ ] V8 **Packed tower (opt-in, ledger) — format pf3z** (quant-study 06, R2; owner 2026-11-16: no reason not to):
      the host store in pf3z (measured on this tower: 70.3 %, ~849 → ~597 MiB; decode 452 GB/s on the 3090, bit-exact).
      Not huf (67.2 %, only ~27 MiB smaller, decodes at 209 GB/s) and not pk4 (76 %, no GPU advantage). Streaming:
      the copy stream moves packed blocks (~20.5 MiB) into one packed slot; a pf3z decode kernel writes the block into
      the BF16 slot the GEMMs read (~0.06 ms per block, ≤ 1.7 ms per image if not overlapped — overlap it on the copy
      stream); later, decoding inside the GEMM's B-operand load (ZipServ's fused GEMM) removes the BF16 slot. Variant:
      the whole packed tower resident in the MTP room for the encode (597 MiB + the ~154 MiB workspace ≈ 750 MiB ≤
      ≈ 1.04 GiB of today's MTP slots; not with a 675 MiB Strata-format MTP blob) — one bulk copy, no streaming.
      Gates: output bit-identical to the unpacked tower; encode time within noise at 1,024 / 2,048 tokens; host RAM,
      VRAM and copy bytes recorded.
- [ ] V9 **Measure and report** vs Strata's sidecar (`strata-vision`, elastic 2 GiB, 120 s idle): first-image latency
      (cold and repeat), VRAM held idle and during the encode, decode t/s after an image, text-only pf / ds unchanged
      (matched scripts), at 1,024 and 2,048 image tokens. LOG entries, HANDOFF §5, STATUS.

**Decided (owner, 2026-11-16):** the merged design above; image-token cap **default 1,024, configurable**
(`BESPOKE_VISION_MAX_TOKENS`). Encode speed is a priority — caps above 1,024 were slow in the owner's experience, so V2 /
V3 optimize the tower's speed at 1,024 and 2,048 tokens alike (attention grows with the square of the patch count).
Video (`<|video_pad|>`, temporal patches > 1) is out of scope until asked for.

## R · Research / viability checks (owner, 2026-11-16 — past main goals)

- [ ] **GPU simulator for tuning without blocking the 3090** (owner 2026-11-18: promising, later, its own work):
      Accel-Sim trace-driven (NVBit traces) per kernel at real shapes; validate against L-205..L-208's measured variants
      before trusting it for screening. Details: WORKLOG 2026-11-18 idea intake. Download needs the owner's OK.

- [ ] R1 **IndexCache cross-layer reuse on QSA** (research/viability, zero-cost first step). Flash Next has 12
      full-attention layers with QSA indexers. IndexCache (arXiv 2603.12201) shows top-k selections are 70-100%
      correlated across adjacent layers, so most indexer computations are redundant. Training-free greedy search:
      start all-12-F, flip layers to S one at a time keeping the flip that minimizes LM loss, until ~3 F remain.
      Cost: 66 forward passes, no weight updates, no training. Potential savings: eliminate 9 of 12 O(L²)
      indexer passes. Run on VENE with a representative calibration set (long-context prompts, 32k-256k).
      If loss-neutral, adopt the pattern. If not, try training-aware multi-layer distillation during the next
      training run. KB: docs/kb/sparse-attention-gates.md (QFN-specific section). This composes with the
      SeerAttention gate plan (fewer indexers to replace).

- [ ] R2 **Expert prefetching via RPP** (research/viability). Train a 7.21 MB routing path predictor for Sage
      35B-A3B that forecasts expert activations across all MoE layers before any MoE layer executes.
      Based on ExpertFlow (arXiv 2410.17954, v2 Apr 2026). Data collection: 10,000 sequences at 256 tokens
      (~3-6 hours GPU). RPP training: minutes to hours. 90%+ accuracy expected. Complements existing
      expert cache (Belady-style eviction). KB: docs/kb/expert-prefetching.md.

- [ ] R3 **AdaSD Gen-Only adaptive generation threshold** (research/viability, zero-cost). Entropy-based adaptive
      stopping for MTP candidate generation. Threshold = mean entropy of previously rejected tokens. No training,
      no model changes, no hyperparameters. Gen-Only variant keeps exact verification (lossless). 17-42% speedup
      expected. Zero-cost first step — try before SpecDec++ (which needs training). KB: docs/kb/speculative-decoding.md.

- [ ] R4 **MTP-router → main-routing correlation; draft-time expert prefetch** (owner 2026-11-18; next to R2 / R3).
      Idea: the MTP draft layer has its own MoE router; if its expert picks for a draft token predict the main model's
      picks for that token, the experts the verify will miss can be copied into VRAM while the drafts are computed
      (verify T4 windows stage ~9 ms of missed experts vs Strata's ~6, cuda L-185). Lossless (residency only).
      Step 1 (measurement, no behavior change): log per verify row the MTP layer's top-10 experts (when the token was
      drafted) and the main model's top-10 per layer (BESPOKE_INSTR_ROUTES-style dump), greedy + sampled, 8k / 32k.
      Report: per main layer the overlap |MTP ∩ main| / 10 and the share of the main layer's cache misses whose expert
      the MTP picked; also a cheap baseline predictor (the same layer's experts for the previous token). Step 2 only
      if a predictor covers a material share of misses: prefetch on the copy stream during drafting, measure staging
      ms per window. Related, separate: Strata's residency-biased routing (STRATA_ROUTE_RESIDENT ranks 6-9 /
      STRATA_ROUTE_PRIOR, verify.cpp) — lossy, would need the KL gate. Rejected variant: choosing draft tokens by
      residency (routing is per layer and hidden state, unknown before verify; a non-top draft is mostly rejected).

## L · Low priority — no blockers, do when convenient (owner, 2026-11-16)

Not on the parity path; CPU / disk work that may run between tracks, never during a benchmark (packing reads and
writes ~180 GB on the NVMe that serves the n-gram reads — quiet window only, as for pk12).
- L1 (n-gram Huffman pages) moved to WORKPLAN P0a (owner, 2026-11-18).

## Future: quantization track (owner, 2026-11-16 — after enough inference-time improvements; not before)

The owner's direction: Bespoke **will** move on to quantization once enough inference-time work is in. Lead idea:
**UD's bit allocation with a better coder** — keep unsloth UD-IQ3_XXS's per-tensor allocation (the reason it beats our
EXL3 3.18 on KL), replace the coder with EXL3-style trellis (fixed rate, fast GPU decode; −36 % weight error vs
IQ3_XXS at ~3 bpw) or fixed-group entropy-coded uniform (−15..−21 %). Two paths (owner, 2026-11-16): **GGUF** —
flip-refinement of the bundle in place (MACaQ-R's method; same formats, no engine change), lossless embedding / n-gram
table; **EXL3** — UD's allocation as a recipe, a post-LDLQ coordinate-descent pass over tiles, the vector trellis.
Idea, lineage and first experiments:
`docs/quant-study/08-ud-allocation-better-coder.md`; EXL3 quantizer internals: `docs/quant-study/09`.
- [ ] **Basalt's / adamant's own quant** (owner, 2026-11-17: look into after parity): the GSQ-RCO IQ3_S packs Basalt ships
      (`Qwen3.8-FN-GSQ-RCO-IQ3_S.basalt`) and its pack format (`docs/model-file.md` in nixcat-dev/adamant).

## Parked (not on this plan)

- Web UI (owner: after the core work). Harness (out of scope). Cherry (other agent). Quant kit / quant choice (until the
  quantization track above starts).
- Archived ideas not carried over (EXL3-era branch work, K.8 / K.9 stretch items): see the archive if needed.
