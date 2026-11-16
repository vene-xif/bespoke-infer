# WORKPLAN: Bespoke on VENE, from 2026-11-08

The ordered plan of work after the quant/prefetch brainstorm with the owner (2026-11-07/08).
**Any agent can pick this up**: read `docs/HANDOFF.md` first, then this file, then `docs/WORKLOG.md` (what was done and learned,
step by step), then the files listed under "Context".

## How to work this plan (owner's rules)

- **Document before doing, log after each step.** When a step finishes, append an entry to
  `docs/WORKLOG.md`: what was done, commits, measurements, what was learned, dead ends, exact
  commands to reproduce, and what's next. Leave nothing in conversation memory. Technical detail
  also goes into the module LOG (`bespoke-infer/crates/*/LOG.md`, L-numbered); `docs/STATUS.md`
  stays the owner-facing summary. Push to VENE after each step (`git push -q origin main`).
- **Update this plan** when a step changes scope, is reordered, is dropped, or a decision is made.
  Mark step status inline: `[ ]` todo, `[~]` in progress, `[x]` done, `[-]` dropped (with reason).
- Every optimization is a ledger toggle with measured speed / memory / quality effects (CLAUDE.md).
- Escalate to the owner only for money, accounts or publishing. Otherwise continue autonomously.
- VENE rules: never two bespoke GPU engine processes at once; no sudo-wrapped runs; never put the
  sudo password in scripts; Strata/llama-swap/ollama may be stopped
  (`systemctl --user stop strata.service`); no shared-/tmp bulk deletes; scratch lives in
  `/mnt/chonker/bespoke-data/scratch/` (or `/mnt/barbara/bespoke/`); don't change mounts or system
  config. Process checks use `/proc/$p/cmdline` (no `pkill -f` / `pgrep -f` self-matches).

## Context (read these)

- `CLAUDE.md`, `docs/DESIGN.md` (architecture), `docs/STATUS.md` (current numbers).
- `docs/MVP.md`: MVP scope, decisions, Pi/Strata audit and gap list.
- `docs/research/2026-11-08-plan-so-far.md`: pinned design decisions for prefetch, drafter, quant
  kit, calibration, tiers (the source of truth for Phases 2–3).
- `docs/research/2026-11-07-quant-prefetch-kv-roundup.md`: research behind it (sections 1–7).
- `bespoke-infer/cores/vene-flashnext-cuda/engine/LOG.md` (L-001..L-056; was crates/cuda): engine history and measurements.
- Build on VENE: `cd /mnt/chonker/projects/bespoke && source ~/.cargo/env && cargo build --release
  -p vene-flashnext-cuda -p bespoke-shell` (serve: `bespoke-infer/tools/vene-shell.sh start|stop|status`). Canonical git: VENE `/mnt/chonker/projects/bespoke`; cherry
  `/home/vene/Projects/Bespoke` is a working copy.
- Serve scripts and bench inputs: `/mnt/chonker/bespoke-data/scratch/` (`veneserve2.sh` retired → `bespoke-infer/tools/vene-shell.sh`, `inputs/`,
  xolotl corpus shim). Owner's W1–W5 harness: `vene:/mnt/chonker/projects/backends-ab`.
- Copies of the model and n-gram table on native btrfs NVMe: `/mnt/barbara/bespoke/models/`.
  BF16 checkpoint downloading to `/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-bf16`
  (log `/mnt/barbara/bespoke/bf16-download.log`).

## Targets

- MVP: Bespoke serves the model completely (Pi, coding agents, Strata's app with full parity).
- Speed: beat Strata by ≥ 20 % on every W1–W5 measure at equal or better KL (Strata W1: ~89 t/s
  decode, ~1,260 t/s prefill; ~2,000 t/s prefill at depth per the owner).
- Comparison config (owner, 2026-11-14): both engines at 256k native RoPE with 8-bit KV (ours q8 = Strata's kv_q8
  format, Strata `--kv int8`); the earlier "keep fp16 KV until +20 %" rule is superseded (WORKPLAN Q).

---

## Phase 0: housekeeping (short)

- [x] **0.1 STATUS refresh.** Remove the n-gram filesystem request (bf16 isn't the problem; the read
  path is ours to fix); point "Next step" at this plan.
- [x] **0.2 N-gram read-path test.** Point the server at `/mnt/barbara/bespoke/models/` and rerun the
  fresh-prompt W2 set. Record prefill per prompt and n-gram host time vs the FUSE copy. Decides
  whether 2.x needs read-path code (batched/async row reads, page-cache-friendly layout) or just
  the native copy.
- [x] **0.3 BF16 download complete and verified** (file count, sizes, safetensors headers parse).

## Phase 1: MVP, complete end-to-end serving

Scope and gap list: `docs/MVP.md`. Order chosen so quick wins land first and each item is testable.

- [x] **1.1 Request handling quick wins** (MVP gaps 2–6, 8):
  - thinking controls: map top-level `reasoning_effort` and `chat_template_kwargs` efforts
    (`none/off/minimal` → thinking off; `low`; `medium`; `high/max/xhigh` → `xhigh`);
  - `developer` → `system`; image/video parts → 400 "text only";
  - context overflow → 400 "Input length (N) exceeds model's maximum context length (M)." before
    any work; clamp `max_tokens` to the remaining context;
  - `usage.prompt_tokens_details.cached_tokens`;
  - sampler: `repeat_penalty` (llama.cpp semantics), `seed: -1` = random;
  - `/v1/models` context length (`meta.n_ctx`, `context_length`); `/health`.
  - Tests: unit tests in `crates/serve`; a request matrix script against a live server.
- [x] **1.2 Multi-conversation prompt cache** (gap 7): N cached prompt states (KV + GDN/MTP state)
  in host RAM, spilling to `/mnt/barbara`, chosen by longest token-prefix match, LRU eviction; a
  budget knob. Must stay correct with speculative decoding and the expert cache. Measure
  alternating-session re-prefill time before and after.
- [x] **1.3 Constrained decoding** (gap 1): `tool_choice` (`auto`/`none`/`required`/named),
  strict JSON-schema tool arguments (inside the Qwen3-Coder XML tool-call format), `response_format`
  (`json_object`, `json_schema`). Shape: grammar automaton on CPU (evaluate llguidance / XGrammar /
  own; Rust preferred), token mask applied on GPU before sampling, masks per draft row in verify;
  drafts that violate the mask are rejected. Grammar off = zero cost. Tests: schema matrix,
  malformed-call fuzz, speed with and without grammar.
- [x] **1.4 llama.cpp native endpoints for Pi** (gap 9): `/tokenize`, `/detokenize`,
  `/apply-template`, `/completion` (`n_predict`, `n_probs` pre-sampling top logprobs), `/props`
  (`chat_template`, `n_ctx`). Test with Pi's `models.classify()` path.
- [-] **1.5 Strata app full parity** — **removed 2026-11-14 (owner):** the bridge (`strata-engine`, `sdk/serve` strata
  module, `tools/strata-engine.sh`, `strata_proto_test.py`, the Strata-repo config and Control profile) is deleted;
  Bespoke's own web UI in the shell replaced the Strata app as the UI. History below. (gap 10; owner chose full parity). **Approach (decided 2026-11-08 after reading
  Strata's code):** the app manages engines through Strata Control, which always runs Strata's own Python server
  (`serve/server.py --engine strata --config <strata-*.json>`); that server spawns the config's `exe` as
  `exe --serve <args>` and drives it with a line protocol on stdin/stdout. So Bespoke gets full parity by speaking
  that protocol: `bespoke strata-engine` (launched through `bespoke-infer/tools/strata-engine.sh`) plus one config file
  `strata-bespoke-*.json` in the Strata repo root (additive; noted in STATUS). Strata's server then provides every
  endpoint the app uses (`/v1/status`, `/metrics`, Anthropic `/v1/messages`, conversation cache, monitor), and the app
  loads/unloads Bespoke like a native engine. Bespoke's own HTTP server stays the front end for Pi and agents.
  Protocol (from `serve/server.py` `StrataEngine`): handshake `INFO k=v ...` lines then `READY <ctx> stop`; request
  `GEN <max_new> [key=value ...] <id,id,...>` (keys: temperature, top_p, top_k, min_p, penalty_repeat,
  penalty_freq, penalty_present, penalty_last_n, seed, logprobs, plus tuning / cache keys to ignore); replies
  `RESUME <reused>`, `PP <read> <total> <ms> <rate>` (progress, also a heartbeat; the server declares an engine
  stuck after 90 s of silence), `T <id>`, `LP <logprob> [id:logprob ...]` after each T when logprobs were asked,
  `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered> <reused>
  <hits> <lookups> <ram_blobs> <file_blobs> <file_mb> <prompt_read> <offloaded>`, `ERR <msg>`; control lines `STOP`
  (mid-request), `QUIT`, `VRAM [reserve_mib]`, `SAVE/RESTORE <path>` (only with `--slot-save-path`). Batch commands
  (`BCO`, `BSTOP`, `BYIELD`) only with `--batch`: not supported.
- [x] **1.6 End-to-end validation.** (Strata app GUI click-through left for the owner)** Pi (coding session with tools, thinking levels, long prompt,
  compaction after overflow, classify), a third-party OpenAI coding agent, Strata's app (chat,
  agent with approvals, monitor). Regression: spec bit-identity check, W1 rerun (no speed loss).
  Write a client compatibility section in `docs/MVP.md`.

## Phase 2: speed (decode first, then prefill at depth)

Design source: plan-so-far sections A, C, D, E.

- [x] **2.1 Depth-sweep benchmark** (standing): single prompts at 8k/16k/32k/64k plus "long
  conversation, new turn appended", identical against Strata and Bespoke; reproduce Strata's
  ~2,000 t/s prefill at depth. Also W5 properly.
- [x] **2.2 Routing traces and drafter profiling**: record main and drafter expert routing on the
  calibration-like mix (serves Phases 2 and 3). Drafter usage histogram (skew, hot set size).
- [-] **2.3 Drafter: never stall** (REJECTED: acceptance drops, cuda LOG L-043) (skip non-resident drafter experts, renormalize), top-k sweep,
  pinning of the drafter's hot set. Oracle: accepted tokens/s over full rounds.
- [-] (superseded by D.S.W1 4a / 4b, 2026-11-14) **2.4 Host-free round loop**: device-side draft chain (one sync per round), async cache
  bookkeeping, GPU-side sampling and acceptance (must compose with 1.3 grammar masks).
- [-] (superseded by D.S.W3 cost-model window, 2026-11-14) **2.5 Draft length**: temperature-calibrated confidence cut, then a cost-aware cut using
  expected miss cost; then (if needed) a tiny acceptance predictor (inputs: drafter hidden state,
  draft probabilities, position, recent acceptance). Re-test k = 3/4.
- **Reprioritized 2026-11-08:** decode verify is PCIe-bandwidth-bound (cuda LOG L-029: ~175 misses × 2.36 MB per
  3-row verify keep the link busy; prefetch only moves copies earlier on a saturated link). Prefetch (2.6) and longer
  drafts wait; next is the CPU tier prototype (3.2), which adds a second path for misses (DDR4 in parallel with
  PCIe), as Strata does. 2.4 (host-free loop) follows.
- [-] (superseded: prefetch rejected L-029; post-prefill refill is D.S.W13 A5, policy study W10 M5) **2.6 Prefetch** (deferred: see above): draft-informed prefetch for verify; same-layer tiny-net expert predictor
  (optionally 2–3 layers ahead); router-score-aware eviction; token-ID tables for prefill planning;
  prompt-seeded cache and per-session cache scores (restore with prompt-cache states from 1.2).
- [-] (superseded by N.5d, done 2026-11-13) **2.7 Prefill gaps**: whatever 0.2 and 2.1 show (n-gram read path, prefill at depth vs
  Strata, W3 small-batch turns).
- [-] (merged into D.4) **2.8 Re-run W1–W5** against Strata; update STATUS.
- [ ] **2.9 Park the MTP head during prefill (owner's tip, 2026-11-08; untried, cheap):** move the MTP draft head's
  weights out of VRAM (to pinned RAM) while a long prefill runs, and bring them back before decode. Reported by
  someone else to give faster prefill: the freed VRAM goes to the chunked expert cache / prefill workspace (cuda
  L-042 area). Measure with the depth sweep (prefill t/s at 8k–60k) and the copy-back cost at the prefill→decode
  switch; ledger toggle. Becomes a technique-library entry (MoE / memory residency) once measured. Reference
  implementation: https://github.com/rafid-dev/Strata-32GB branch `amd-rdna2-flashnext` (a Strata fork).

### Step 0 · Port the VENE engine into the core/shell shape (owner, 2026-11-09)

Goal: Flash Next on VENE runs as a core behind the shell, with today's features and speed (no regression), so all
later work happens in the new shape. Mapping:
- [x] **P0.1 SDK serve v1** (done 2026-11-09, sdk/serve LOG L-010; also fixed streamed-request cancellation): merge the old server (`crates/serve`: speculative decoding loop, multi-conversation prompt
  cache with checkpoints / export / import, constrained decoding, n_probs, llama.cpp extras, timings / usage) into
  `sdk/serve`, plus the contract endpoints from the lean v0 (`/health` with loading stage, `/capabilities`,
  `/metrics`, cancellation) and canonical `reasoning_effort`. The engine-facing trait is the old `Backend` (defaults
  for everything optional). Migrate the skeleton core to it. `crates/serve` is removed.
- [x] **P0.2 Core crate (done 2026-11-09, commit f141b69) `cores/vene-flashnext-cuda`:** the engine library moves there (`crates/cuda` → `engine/`), and
  the binary `vene-flashnext-cuda` takes the CUDA commands from the `bespoke` CLI (`serve` = the contract endpoint,
  `gpu-forward`, `gpu-spec-eval`, `gpu-depth`, `gpu-stats`, `gpu-mtp-eval`, `gpu-multi-bench`, `gpu-selftest`,
  `cuda-check`, `cuda-gemv-probe`, `cuda-handoff-probe`; `strata-engine` until its removal on 2026-11-14) with `GpuBackend`. The `bespoke` CLI keeps
  the oracle / reference / Vulkan / text commands.
- [x] **P0.3 Shell on VENE (done 2026-11-09, commit 7d7da41):** `bespoke-infer/configs/shell-vene.toml` (core `qwen3.8-flash-next`, ctx 65536, model +
  n-gram on /mnt/barbara); `tools/veneserve` script → shell.
- [x] **P0.4 Verification (done 2026-11-09, WORKLOG "Step 0"):** identical KL (gpu-forward via the core), speculative identity, W1 through the shell vs
  the last W1 numbers, `tools/serve_matrix.py` through the shell, Pi through the shell, prompt-cache test. All pass;
  the shell needed pass-through for the llama.cpp extras / `/v1/completions` and context length in `/v1/models`.
- [x] **P0.5 Docs (done 2026-11-09):** HANDOFF / CLAUDE.md / DESIGN layout note, retire `veneserve2.sh`, recipe notes on porting.
Other crates (`exl3`, `model`, `oracle`, `quant`, `cpu`, `vulkan`) stay under `crates/` as shared libraries for now
(documented); they move into `sdk/` when a second core needs them.

### Phase V · Verify parity with Strata (owner, 2026-11-10)

Goal: our speculative round at or below Strata's cost by copying its methods as one-to-one as our weights allow
(`docs/research/2026-11-10-strata-decode.md`), plus fast, steady CPU experts. Protocol for every step: greedy
gpu-spec-eval, one case per process, interleaved arms, cases sql_code_1025 / wiki2_r3 / r5 / r7 / r9 (1,024-token
prompts); report verify, drafting and total ms per round, tokens per round, plain ms per token; W1 at milestones.
Strata's reference: ~23.9 ms per window, ~1.4 drafts per window (gsq log).
- [x] V.1 Baseline numbers on the protocol (done: 37.3 ms per round, 2.32 tokens, 16.5 ms/token); nsys of Strata's window (done later: prof/strata-1113dec).
- [-] V.2 (rejected as a default: no gain alone; kept opt-in) Copy-engine DMA for missed experts (built, opt-in; alone no gain: frees SMs −1.55 ms but lands later +3.8 ms at 23 GB/s; pays only as the PCIe leg of a CPU/DMA split) (Strata #1, DMA half): a host thread reads each layer's routing as soon
  as the GPU publishes it (doorbell in mapped memory), issues the misses as cuMemcpyAsync on the copy stream into
  staging slots and a landed flag after them; inside the graph the GPU computes resident experts first and waits on
  the flag before the staged ones. Replaces `moe_stage` (a copy kernel on the SMs).
- [x] (done: BESPOKE_SPEC_PMIN 0.70 from the first draft, L-068; window rule refinement is D.S.W3) V.3 Confidence-gated drafting (Strata #2: draft while the MTP is ≥ p, up to 3; Strata 0.70) — re-tuned on V.2.
- [-] (superseded: staged-only admission L-092, admission by relabelling D.S.W10 M4) V.4 Non-blocking cache refills (Strata #4): admissions on the copy stream, a window never waits for them, swaps
  used N windows later.
- [-] (rejected: CPU expert tier slower on VENE, L-059 / L-060; CPU share accepted as a format no-go by the owner 2026-11-13) V.5 CPU experts: pin the workers to physical cores away from the engine's host / n-gram threads; find the
  in-place slowdown (vs the 91 µs microbenchmark) and the variance (213–1,079 µs per post) with perf / per-phase
  timing; then the CPU share of misses (Strata: 65 %) through the same per-layer plan as V.2.
- [-] (closed with Phase V; integration continues in D.S / D.4) V.6 Integration, held-out check, W1; document.

### Open problems, priority order (owner review, 2026-11-09) — supersedes the 2.1x ordering below

0. [x] **Port the VENE engine into the new shape first** (owner; done 2026-11-09, step 0 above): Flash Next becomes a core behind the shell (DESIGN 1b),
   reusing the SDK where it fits. Everything built on the old engine before that is more porting later, so speed
   work waits for the port.
1. [x] **Expert-placement simulator** (done 2026-11-09: `tools/placement_sim.py`, params `cores/vene-flashnext-cuda/sim-params.json`; calibrated on 24 runs, leave-one-case-out 1–3 % error, verify prediction confirmed on held-out deterministic runs; first result adopted: decay 0.98, cuda LOG L-058, −3.5 % per round. WORKLOG "Step 1". Open: drafting/MTP-layer modelling, CPU-tier costs uncalibrated until step 3). Replay recorded routing traces (`BESPOKE_ROUTE_TRACE`, `tools/route_stats.py`)
   through a model of: pinned hot core, adaptive VRAM slice for travelling experts, CPU tier (Q4L), PCIe share of
   misses; costs from measurements (PCIe ~85 µs per expert, CPU per expert under the shared ~40–45 GB/s DDR4 budget,
   GPU compute per layer, 1–2 copies per layer before a decode layer computes). Output: decode time per token per
   configuration — sizes the tiers by calculation instead of inference runs.
1b. [x] **Bug: Xid 31 on a later prefill with elastic slots + prefill pool + borrowing** (FIXED 2026-11-10, L-057: prefill pool from a synchronous cuMemAlloc after drain + trim) (found 2026-11-09 by a
   multi-case eval; engine LOG L-057, evidence and bisection there). Fix before more serving-path work; workaround
   `BESPOKE_ELASTIC=0` or one case per eval process.
2. [x] **Hardware counters on VENE** (done 2026-11-09: modprobe option + initramfs, reboot approved by the owner; ncu works without sudo, WORKLOG "Step 2") (owner permission 2026-11-09): enable non-admin profiling for ncu; prerequisite for
   kernel work (prefill GEMMs, decode GEMVs).
3. [x] **Strata-style CPU miss path** — REJECTED for VENE now (2026-11-09, cuda LOG L-059 / L-060; reopen conditions there). Original item: **CPU miss path, keeping our CPU-format (Q4L) copy:** the CPU as the main path for misses, every miss
   split between CPU and PCIe (`--pcie-frac`-like share), computed in parallel with the GPU without blocking; RAM plan
   without double copies (experts in the CPU tier aren't also pinned as EXL3); sized with (1).
   **Plan (2026-11-09, from the simulator):** the existing tier (cuda L-046: phase-2 experts posted to spinning CPU
   workers, gathered before the combine; verify rows supported) lost ~10 ms per round on VENE (WORKLOG 2.16) though
   the CPU worked ~65 µs per post. Simulator (W1 trace, decay 0.98, CPU costs from microbenchmarks = upper bound):
   12,000 Q4L experts, per-layer balanced split, **only staged experts admitted** (CPU-computed ones would need serial
   H2D copies) → 72 t/s vs 65 without the tier; a fixed Strata-like 35 % PCIe share is worse than balanced.
   - [x] 3a Diagnose the 10 ms (L-059: empty posts, in-place CPU cost 150–700 µs): greedy deterministic A/B (one case per process; tier off / on, cap 1 / 2 / 4) with
     `BESPOKE_CPU_STATS=1` + per-layer gather-wait timing; DDR contention microbench (CPU expert kernel while H2D
     copies run).
   - [x] 3b Fix what 3a finds (empty-layer skip kept; many-block handoff reverted) (expected: GPU waiting on late CPU results, worker spin vs the host thread, DDR).
   - [x] 3c Balanced per-layer split (L-060, opt-in, REJECTED: no gain) (CPU takes misses while its estimated time ≤ the PCIe/GPU path) and
     staged-only admission; ledger toggles.
   - [-] 3d (dropped with 3c's result) Calibrate the simulator's CPU costs from 3a–3c, size the tier (RAM: 51 GB EXL3 + Q4L ≤ ~35 GB), held-out
     deterministic A/B, then W1.
4. [x] **Q4L quality, clean** (done 2026-11-09, WORKLOG "Step 4": forced 40 % tier ≈ 20 % of computations: +0.0032 KL int8 activations, +0.0010 f32; ~2/3 of the error is the int8 activations). Original: full-model KL with Q4L replacing EXL3 for every expert (f32 and int8 activations) — the
   current +0.003 is diluted (~3–4 % of expert computations).
5. [x] **Prefill vs Strata, measured on the same prompts** (done 2026-11-09: warm Strata 1.1–1.5× our single-prompt prefill, short turns PCIe-bound for both; ncu-guided L-061 / L-062 / L-063: 8k prefill −4 %. WORKLOG "Step 5") (depth sweep, both engines; Strata's 1,573–2,040 t/s comes only
   from its log). Then, with counters: grouped expert GEMM (~93 µs/token for ~1.5 µs of math), f16 dense GEMM (~26 % of
   peak), DeltaNet scan (chunked form).
6. [x] **Decode base step** (investigated 2026-11-09 with ncu, WORKLOG "Step 6": GEMVs 42 % at ~65 % DRAM / latency-bound small ones, PCIe staging 28 %; no kernel-shape win; levers = fewer launches, staging, host turnaround) (verify ~32 ms vs Strata's ~22 ms round): needs counters; quant format is the owner's call.
7. [x] **W1 per-request fixed costs** (2026-11-10: pinned prompt-cache arena — export ~120 → 15–18 ms, import 154–230 → 19–20 ms, cached turn 0.6–0.77 → 0.36–0.41 s; 2026-11-11: mid-pass checkpoints, one prefill pass per request — fresh ~6.5k prompt −0.3 to −0.8 s, cached turn −10 to −40 ms (L-065); WORKLOG "Step 7"). Open: cold first prefill after load 7.8 s. Original: prompt-cache export ~130 ms at the next request's start; first steps after a big
   prefill on an emptied expert cache (~100–194 ms).
8. [x] **Prefill pass-length dependence** (fixed 2026-11-09, cuda LOG L-064: combine order + dense split-K; positions identical across pass lengths) (L-055: KL 0.034 between pass lengths): find the op; exact checkpoints / caching.
9. **Park the MTP head during prefill** (2.9) — after reaching Strata levels without it.
10. **Expert prefetch / prediction** — future, hard (next-layer prefetch rejected, L-029).

### Phase 2 resumed (2026-11-08 evening, owner: autonomous until Strata +20 % on every row)

Baseline (code_4097, 512 tokens, k = 2, `BESPOKE_PROF=ev gpu-spec-eval`): plain 46.3 t/s, speculative 58.0 t/s,
2.42 tokens per round, **41.8 ms per round** (nsys: main stream busy 76 % — ~31.5 ms kernels, ~9 ms idle: misses 4.2, drafting host trips 2.6, round turnaround 1.8; the event profile counts idle as phase time). W1 target ≥ 107 t/s → a round of
≤ ~22 ms at this acceptance. GPU ms per round: expert GEMVs in verify 14.2 (gate/up 6.8, down 4.0, rotations 2.3, mid
1.1); DeltaNet mixer 6.1; attention projections 5.0; hyper-connections 3.5; attention core 4.2 (index 1.8, core 1.5,
QSA 0.9); visible miss wait 2.1; routing / descriptors / setup 2.7; drafter ~1.3 GPU (5.2 ms wall).
Order (biggest first, each: roofline % before / after, identity check, KL when numerics change):
- [x] (done: Phase D GEMV work L-108 – L-110; phase-1 relaunch is D.S.W10 M1) **2.10 Verify expert GEMVs** — analysed (WORKLOG): EXL3 decode is INT-ALU bound (~1 T weights/s burst) and the
  GPU is power-capped at 280 W (sustained −23 %); cost ∝ weights decoded. Remaining: phase-1 relaunch of full grids.
- [-] (superseded by D.S.W1 host gaps, L-113) **2.16 Main-stream idle (~9 ms per round):** miss waits 4.2 ms (overlap / CPU tier / prefetch), drafting host
  round trips 2.6 ms and round turnaround 1.8 ms (2.4 host-free round; n-gram rows for draft tokens are computed on
  the host — design needed).
- [-] **2.17 Draft lm_head over a pruned vocabulary** — REJECTED, neutral (L-054). (2 × 628 µs per round → ~1.1 ms saved; acceptance check).
- [-] (superseded: per-shape GEMVs L-110, same-input projections D.S.W11 G2) **2.11 Dense projections** (DeltaNet + attention, 11.1 ms incl. recurrence): roofline per projection; multi-row
  EXL3 GEMV efficiency at t = 3.
- [-] (superseded: HC now cheaper than Strata's; rows kernels D.S.W0e) **2.12 Hyper-connections** (3.5 ms): f16 bytes per round vs time; fusion.
- [-] (superseded by D.S.W13) **2.13 Attention core at depth** (4.2 ms at 4k; grows with depth).
- [-] (superseded by D.S.W10 / W12) **2.14 Small-kernel overhead** (routing, descriptors, setup, 2.7 ms): fuse / graph.
- [-] (superseded by D.S.W1 / W2) **2.15 Drafter wall time** (5.2 ms wall vs ~1.3 GPU: host sync between MTP calls).
- [-] (duplicate of the done 2.18 entry below, L-048) **2.18 Prefill rotations** (105 µs of ~590 µs kernel time per token at 4k): fuse expert (and dense) Hadamard
  input / output rotations into the EXL3 GEMMs; then the streaming-stall share at 16k.
- [x] **2.19 Prefill attention kernel** — done (L-052, prefill −8 % at 8k).** Was: `attn_rows3` = one block per (query, KV head):
  no K / V reuse across queries (~400 GB of traffic per 8k prefill) and P·V on CUDA cores; 104 µs/token at 8k
  (ceiling ~10 µs), growing with depth. Plan: flash-attention-style tiles of 16–64 consecutive queries per (tile, KV
  head): union of the tile's QSA-selected key blocks (+ causal / local), per-query masks for unselected blocks, QK and
  PV on mma (f16 in, f32 accumulate; keep the Q hi/lo split for score precision), online softmax per (query, head).
  Check: KL vs current at 4k / 8k / 18k (`gpu-forward --prefill` cases + c8k / c20k), then depth sweep vs Strata.
- [x] **2.20 Single-pass prefill with mid-pass checkpoints** — DONE 2026-11-11 (L-065, exact since L-064; first attempt REJECTED in L-055). Was: the server prefills in segments to take state
  checkpoints at the previous / last turn starts (crates/serve/src/server.rs run_job_cached): each big segment is a
  separate pass that re-streams all non-resident experts (W1 case 8,797 tokens: 3,693 + 5,097 → ~1 s extra), and the
  ≤ 8-token tail after the last checkpoint costs 124–194 ms on every request. Plan: `prefill` takes checkpoint
  positions; during the pass each GDN layer saves its conv state (last 3 conv-input rows before the position) and the
  scan kernel writes S when it crosses the position; PLE history likewise; the snapshots land in the existing
  `snaps` slots (pos, pinned host buffer) as if `state_snapshot` had run there. Server: one `prefill` call with both
  positions. Check: identical logits vs the segmented path where numerics allow (KL), checkpoint restore round trip
  (pcache test), W1.
- [x] 2.18 Prefill rotations — warp kernels −4.8 % (L-048); batched pool copies and 128-row GEMM tiles rejected (L-050).
- [-] 3.6b CPU tier serving A/B — REJECTED on VENE (slower: DDR4 shared with PCIe staging; WORKLOG) (v0g30-full, 26 GB fits beside the 51 GB store; RAM fix only for wider tiers) — after
  2.10, since misses are mostly hidden behind compute today.

## Phase N: Strata parity, profile-driven (owner, 2026-11-11)

Goal: parity or better with Strata (as installed on VENE) on decode AND prefill, every W1–W5 row and the depth sweep,
on the 3.18bpw_h6_ng8 quant, at our (better) KL. Supersedes the +20 % target for now. Owner's rules for this phase:
every lagging area is closed incrementally — profile, read what Strata does in its source, copy it or do better;
**before rejecting a copied Strata method, prove from Strata's source and active config that ours does the same thing**
(write the "Strata does / we do" table into the LOG entry). Every change is a ledger toggle, A/B'd interleaved, greedy
identity or unchanged KL, confirmed on held-out cases and full W1–W5 (no overfitting to the profiled prompt).

- [x] **N.1 Baseline table** (done 2026-11-12, WORKLOG "N.1": decode 0.61–0.79 everywhere; prefill behind at depth / W3 8k / mid appends / 7-token turn, ahead elsewhere; intermittent OOM open). `tools/parity_bench.sh` (the owner's `run_gsq_regime.sh` sequence: W1 p1+p2, W2 p1+p2,
  W3 4k/8k, W4 ×2, W5 32k/64k; summarizer with STRATA-BASELINE metrics) against Strata (`gsq-base-bench.json`, the
  owner's base-model config, installed version) and our shell (3.18); plus `depth_sweep.py` on both. Output: the gap
  table (row, Strata, ours, ratio).
- [x] **N.2 Profiles** (done 2026-11-12, WORKLOG "N.2"). nsys (CUDA + OS runtime + CPU sampling, `--cuda-graph-trace=graph`) of both engines at the same
  points: decode shallow (W1 prompt), decode deep (W5 32k), prefill 8k, prefill 32k+, cached follow-up turn (W3).
  Phase buckets: dense GEMV/GEMM, routed experts, attention/QSA, GDN, hyper-connections, head, sampling, MTP drafting,
  expert copies / cache swaps, host gaps (GPU idle). Per token and per round; % of bandwidth for weight kernels.
- [x] (worked through 2026-11-12/13: N.3c lookup exists opt-in → D.S.W4, N.3e / N.3g done, N.3a → D.S.W2, N.3b / N.3d / N.3f → N.5 and D.S) **N.3 Gap loop** — order from N.2 (decode first, largest first):
  - N.3a **Drafter fully resident** (Strata: dedicated 868 MiB draft layer, 0.6 ms per draft step, 2.1 ms per round;
    ours ~5.6 ms per round, draft experts compete in the shared cache, L-043 reopen condition): `BESPOKE_MTP_PIN=1`.
  - N.3b **Miss path**: our SM copy kernel `moe_stage` is 21 % of decode kernel time; Strata sends ~75 % of misses to
    the CPU (~85 µs per expert, same GGUF weights as the GPU, in parallel with the GPU's hits) and ~25 % by copy-engine
    DMA. First DMA (V.2 toggle) on 3.18, then the CPU share with method parity (same weights: an AVX2 EXL3 kernel —
    estimated ~150 µs per expert compute-bound — or an equal-quality CPU format; KL must not rise).
  - N.3c **Prompt-lookup (suffix) drafts** (Strata `--lookup-max-t 12`, windows up to 12 tokens; on by default).
  - N.3d **Decode attention / QSA** (ours 1.07 s vs 0.38 s per 512 tokens at 8k: `attn_partial_gqa` 0.34 vs
    `attn_chunk` 0.13, `qsa_select2` 0.19 vs `block_topk_wide` 0.13).
  - N.3e **Reply reuse across turns** (we re-prefill our own last reply each turn) and **in-prompt checkpoints every
    16,384 tokens** (Strata `--prompt-cache-every`).
  - N.3f **Prefill kernels**: GDN chunked tensor-core scan (1.81 → 0.50 s per 32k), QSA block scores (0.96 → 0.22 s),
    GEMMs (~10.7 vs ~7.5 s per 32k), our 16 % GPU idle. Target ~2,000–2,100 t/s (Strata kernel-bound).
  - N.3g (2026-11-12 evening, from ncu): prefill `exl3_gemm2` is latency-bound (long-scoreboard stalls on the
    synchronous activation-slab load, 0.77 eligible of 4.82 warps; 72 registers → 7 blocks/SM, so a 1k-token chunk's
    640 blocks run as 1.1 waves): cp.async double-buffered slabs (default) + a 64-register variant
    (BESPOKE_PF_G2LB=1) A/B (L-081 / L-082). Verify attention batched over the draft rows (one launch per kernel instead of ~6 per
    row; decode attention was 1.07 vs Strata 0.38 s per 512 tokens), BESPOKE_ATTN_ROWS=0 for the old loop (L-083).
  - Original N.3 text: Largest gap first: Strata-does / we-do table from source → change → A/B → re-profile. Includes
  revisiting DMA staging (V.2) on 3.18 (smaller experts, higher hit rate) with a method-parity check against Strata's
  copy-engine path, and re-checking the CPU-expert path's parity (L-060) before relying on its rejection.
- [~] (N.5a → D.S.W10, N.5b → D.S.W13, N.5c → D.S.W1 / W2, N.5d done, N.5e rejected L-111 / rotations stay separate, N.5g done as pk12; open: N.5f) **N.5 Remaining non-format gaps, biggest measured first** (owner, 2026-11-13: CPU expert share accepted as a
  format no-go; everything else to Strata parity):
  - N.5a **Miss path without the CPU share** (~25 % of decode by the STAGE_SKIP bound): per-round counters (staged
    misses, staging overflow, admissions D2D / H2D, copy throughput); admission cost and churn (BESPOKE_ADMIT);
    Strata's cache policy (static, routing-frequency ranked, no eviction) vs our LFU; copy speed (SM copy vs DMA —
    why V.2 did not help).
  - N.5b **Decode attention** (0.71 vs 0.38 s per 512 tokens at 8k): Strata's `attn_chunk` / `block_topk_wide`.
  - N.5c **Draft step** (3.5 vs 2.1 ms per round): its miss wait (N.5a) and ~70 small kernels.
  - N.5d **Prefill at depth:** host gaps between layers (~16 % idle), first-pass n-gram reads (~1.2 s per 16k),
    GDN prep / buffering (0.7 vs 0.5 s per 32k), GEMM latency.
    Done 2026-11-13: attention at depth (L-097, 64k 0.72 → 0.95 of Strata), GEMMs (L-094 – L-096), HC up-mix (L-098);
    GEMM tiling exhausted (L-099; tensor pipe ~61 % on the unlocked 3090).
  - N.5e Rotations (separate launches around every EXL3 linear).
  - N.5f Decode-then-f16-GEMM prefill path for the dense EXL3 projections (decode once per micro-batch, pure f16
    GEMM on the unlocked tensor cores; WORKLOG "Idea intake · lossless BF16 packing").
  - N.5g Entropy scan of the bf16 n-gram table; lossless 12-bit packing only if it pays (page-cache fit, not PCIe).
- [-] (merged into D.4) **N.4 Confirm** W1–W5 + depth sweep vs Strata, interleaved, after each landed group of changes; stop at parity on
  every row.

## Phase K: KV streaming (owner, 2026-11-13; cuda LOG L-101 / L-102)

Why: at the owner's 512k context our engine cannot start (all KV resident; KV + indexer 31.5 KiB/token crushes the
expert cache to 0). Strata streams KV: the full K/V in pinned device-mapped RAM, a VRAM pool of pages managed as a
cache. Method source: strata `include/strata/kernels/kv_stream.hpp`, `src/kernels/cuda/kv_stream.cu`,
`src/core/layer.cpp` (kv_plan, qsa_kv_resolve), `src/prefill/prefill.cpp` (staging pool, kv_prefetch_after),
`src/prefill/kernels.cu` (kv_append_kernel). Owner rule: every event measurable.

Strata's method (what we copy): page = 4 cells (one indexer block, both KV heads, K and V); host copy authoritative,
identity layout; VRAM pool of n_slots pages; page_table[block] = slot or -1 (residency map). Decode: after selection,
before attention, one 1,024-thread `resolve` kernel marks hits (epoch stamp + clock ref bit), claims each missing block
once (CAS -1 -> -2), picks victims by a CLOCK sweep that never takes a slot this call uses, re-points the table; a
`copy` kernel pulls missed blocks from the host copy (zero-copy). Appends write the host copy always and the slot only
if resident: nothing goes stale. Prefill: per streamed layer a full-layer identity staging pool gets cells [0, p0) from
host by DMA, prefetched for the next layer on a copy stream; appends write host + staging + resident slots. Min
window 4,096 cells; default 32,768. Counters in a device ctl array (epoch, hand, misses, overflow, u64 totals).

Ours differs in one place, on purpose: our decode attention kernels already read K/V through a selection list of
positions, so `resolve` also writes that list remapped to physical rows (slot * 4 + pos % 4) and the attention
kernels run unchanged. Bit-identical to the resident engine by construction (same values, same order).

- [x] K.1 Decode streaming (BESPOKE_KV_RESIDENT=N cells, 0 = off; done 2026-11-13, cuda LOG L-103): pinned mapped host copy per attention layer
  (incl. the MTP layer), slot pool, map arrays, `kv_resolve` + `kv_copy` kernels (capturable), remapped selection
  into the unchanged readers, attn_prep / attn_prep_r write host + resident slot. Gate: greedy decode and verify
  identical to the resident engine with a small window (forces misses).
- [x] K.2 Prefill streaming (done, L-103; prefetch on the copy stream = K.2b, open): staging buffer per layer, stage-in from host (prefetch next layer on the copy stream),
  publish the pass's cells to host + resident slots. Gate: gpu-forward --prefill logits bit-identical.
- [x] K.3 (done, L-104) Reset / checkpoints / prompt cache / snapshots on a streamed state (export from the host copy, import into
  it, map reset).
- [x] K.4 (done differently, L-104: raw keys of streamed layers in pinned RAM) Indexer raw keys as a tail window (only the last partial block + the pass are read; 512 B/token/layer f32 =
  3 GiB at 512k today). Gate: bit-identical.
- [x] K.5 (done, L-104: 512k → 15.3 GiB of experts) VRAM accounting: streamed layers allocate slots only; the expert cache gets the rest. Measure expert cache
  at 64k / 256k / 512k vs L-101.
- [x] K.6 RoPE at 512k (done 2026-11-13, L-105): YaRN ×2 implemented Strata-exact (`BESPOKE_ROPE_SCALING=yarn`); on at
  512k by owner choice, off since 2026-11-14 (256k native, WORKPLAN Q).
- [-] K.7 Re-baseline parity at matched context (512k) — superseded: context is 256k since 2026-11-14; D.4 recompares there.
- [ ] K.8 (stretch) **Dual Chunk Attention** (Qwen2.5-1M's method, ChunkLlama arXiv 2402.17463 / Qwen2.5-1M report
  2501.15383): training-free, exact below the native 262k (no short-text cost, unlike static YaRN), compatible with
  our rotated-key cache; needs the attention and QSA indexer to score far keys against a differently rotated query
  (only the 64 rotated dims; ~2k selected keys per query). Gate: KL at short context identical to native RoPE; long-
  context quality vs YaRN past 262k (needs > 262k eval data).
- [ ] K.9 (stretch) **LongRoPE2-style searched per-dimension RoPE factors** (arXiv 2502.20082): a per-model offline
  search against an oracle (fits the factory). Needs long-context eval data past 262k; the strongest published results
  also fine-tune. Compare with YaRN ×2 on short-text KL and long-context quality.

Measurability (every event): device counters per layer (calls, block lookups, misses / blocks copied, evictions,
overflow, prefill blocks staged / published); BESPOKE_PROF=ev marks `kv_resolve`, `kv_copy` (decode) and
`kv_stage_wait`, `kv_publish` (prefill); kernels named kv_* for nsys; `BESPOKE_KV_STATS=1` prints a per-request
summary (per layer hit rate, misses per step, MB copied, overflow) plus host-copy RAM and VRAM saved.

## Phase D: decode gap at matched 512k context (owner, 2026-11-13)

Corrections since (2026-11-14): the GEMV split below was wrong (round_cmp filed Strata's gr_* HC kernels as experts):
GEMV is +4.0 ms (15.7 vs 11.75) and our HC is cheaper than Strata's (3.05 vs 3.77 + 0.45 glue); rounds are not the same
(Strata 275 vs ours 212 for 512 tokens, D.S intro). Context is now 256k (WORKPLAN Q).

Measured (prof/{bespoke,strata}-1113dec, node trace, per verify round at 8k): same rounds for the same text (0.60
accepted drafts per output token both); ours 36.3 ms vs Strata 23.8 ms per round. GEMV work at parity (15.7 vs 15.1
ms); the gap is ~2,085 serial kernels per round (Strata ~1,200 on its main stream + concurrent side streams), their
gaps, and extra small-kernel work: EXL3 rotations +2.0 ms, hyper-connection rows +2.2, attention + QSA +1.2, draft
head + sampling +0.8, GDN / router / norms +1.3. Owner: do these three in sequence, then show new decode numbers.

- [-] D.1 (rejected, L-106: bit-identical, 2–3 % slower per round; opt-in BESPOKE_GEMV_OUT=1) Rotations: output rotation fused into the v11 GEMV (last block per 128-output chunk; bit-identical; input
  rotation fusion stays rejected, L-017: every block would redo it). Gate: fingerprints identical; ms per round.
- [-] D.2 (rejected, L-107: slower; premise was the categorization bug; rework planned as D.S.W0e) Hyper-connection row kernels near bandwidth (hc_up_mix_rows / hc_down_inj_rows run ~16 µs for ~7 µs of
  weights) + fused neighbours. Gate: identical outputs (or KL equal if the order must change).
- [-] (superseded by D.S.W10 – W12, 2026-11-14) D.3 Fewer launches + concurrency: fuse norms / routing glue / GDN conv+step; draft head on a side stream.
- [x] (2026-11-14, WORKLOG "D.4": decode 0.79–1.06 of Strata — W1 0.79, depth single 0.82–0.90, W2 / W4 / W5 0.92–1.06;
  prefill W1 / W2 1.46–1.55, ≥ 16k single prompts 0.76–0.87; our second round 10 % slower — page-cache hypothesis) D.4 Decode test: harness `sim/kd.sh` (greedy, fingerprints, ms per round) + W1 / W2 through the shell vs Strata.
- [x] (refuted, cuda L-127: cold == warm; the drift is something else — see D.8) D.5 (from D.4) n-gram table page-cache sensitivity: ks.sh cold (posix_fadvise DONTNEED on ngram-pk12.bin) vs warm
  (queued in sim/b10.sh); if it explains the 10 %, options: keep the hot rows pinned (frequency subset), async row
  reads off the critical path, or an fadvise WILLNEED warm-up of the prompt's rows.
- [ ] (owner: VENE was in desktop use during these runs — drift expected; re-check when VENE is idle) D.8 (from L-126 / L-127) Run-to-run drift: identical seeded text 12.1–16.4 ms per token across runs (same rounds
  and drafts). Log nvidia-smi dmon (SM / memory clocks, temperature, power, throttle reasons) and host CPU frequency
  during ks.sh runs; find the cause before trusting any non-interleaved number.
- [ ] D.9 (from L-127) Decode at 200k: gpu-spec-eval OOM after a 204,800-token prefill (KV streaming on). Reproduce
  through the shell (the serving path); fix; then W13 A4 (qsa_select cost at depth).
- [ ] D.6 (from D.4) Prefill vs a warm Strata. Checked: both engines reuse cached prefixes alike (depth sweep cache_n
  equal). Fresh prompts (cache_n 0, D.4 round a): Strata 8k / 16k / 32k / 61k 1,896 / 2,311 / 1,711 / 1,984 t/s, ours
  1,657 / 1,823 / 1,859 / 1,788 (0.87 / 0.79 / 1.09 / 0.90). Strata's first 8k prompt ran 925 t/s: L-122's "+60–70 %"
  compared against a cold Strata. Next: nsys pf16k on both engines warm; per-phase gap (MoE GEMMs, GDN scan,
  attention, n-gram gather).
- [ ] D.7 (from D.4) Decode W1 (0.79) and depth single prompts (0.82–0.90). Per request (W1, D.4 round a): Strata
  ~21 ms per round at ~1.2 drafts, ~24–27 at ~1.8–2.4, ~35 at ~3.8; ours ~30 at ~1.8 → +4–6 ms (≈ +20 %) per round at
  equal drafts; acceptance close (ours 0.70–0.87, Strata 0.69–0.96). The gap is the fixed per-round cost. Next: node-level
  nsys of dec8k / dec32k on both at today's defaults (sim/b11.sh, prof/{bespoke,strata}-d7-1114) → new per-phase table.

### Q · q8 KV cache, 256k context, n-gram packing, quant KL (owner, 2026-11-14)

Owner: KV cache fp16 → q8, context 512k → 256k, YaRN off at 256k (native 262,144; owner chose), Strata's parity
configs likewise (`--kv int8 --max-context 262144`, no rope scaling). Then the n-gram packing (D.S.W0a), then a proper
KL test of 3.68 and 5.05, and a decode test of 3.68.

- [x] Q.1 Configs: shell-vene*.toml `--ctx 262144`, YaRN env removed; sim scripts (kd.sh, ks.sh, q*.sh) likewise;
  Strata wrappers strata-nsys / strata-nsys-node / strata-vprof: `--kv int8`, `--max-context 262144`, no
  `--rope-scaling` (owner's start-strata.sh untouched).
- [x] Q.2 q8 KV, Strata's format (kv_q8.hpp): int8 codes + one fp16 scale per 64 values per cell per KV head;
  scale = fp16(max|x| / 127), code = clamp(rint(x / scale), -127, 127), x' = fp16(code · scale). Only storage changes.
  Ours: the authoritative host copy holds codes + scales (half the host RAM and PCIe bytes); the VRAM page pool and
  the prefill staging copy hold x' (dequantized fp16), so every attention kernel is unchanged and reads exactly
  Strata's values. Pieces: decode append (quantize the new cell; host gets codes, pool gets x'); kv_copy dequantizes
  host → pool; prefill stage-in DMAs codes into VRAM and dequantizes into the staging copy; right after a pass's append
  its new cells are round-tripped in place (x' in staging, codes for the host) so the pass's own attention reads x'
  too; publish DMAs the codes; checkpoint export / import of the host copy in the new layout. q8 requires KV
  streaming (all attention layers stream at 256k). Env BESPOKE_KV_Q8 (default on after the gates; 0 = fp16).
  Gates: KL vs BF16 (expect ≈ fp16's), greedy fingerprints plain = speculative, prefill-vs-decode consistency,
  W5 depth runs complete.
- [x] Q.3 N-gram packing: D.S.W0a below (done 2026-11-14).
- [x] Q.4 (done 2026-11-14, numbers in STATUS) KL test (all reference cases, prefill and decode paths) for 3.68 and 5.05 at the new config; decode test
  (greedy kd + sampled ks, 8k / 32k) for 3.68.

 (Strata study 01, 2026-11-14; plan in docs/strata-study/01-speculative-round.md)

Correction to the intro above: rounds are **not** the same — Strata 275 rounds / 1.23 drafts per round, ours 212 /
2.06 (equal acceptance 0.70). Per output token: ours 15.1 ms vs Strata 12.8 (+18 %), not +53 %. Our fixed cost per
round (~24 ms) makes long windows good for us, so Strata's window rule must not be copied before the fixed cost
drops. Biggest win first (expected ms per output token at 8k; all exact):

- [ ] **D.S.W0 Quick wins — do next (both exact, low effort; details docs/quant-study/02-ngram-table-packing.md):**
  - [x] W0a **done 2026-11-14: verify 1M rows bit-exact, kd fingerprints identical, ms/round and warm prefill within noise;
    configs + tools + kd.sh read /mnt/barbara/bespoke/models/flash-next-ngram-pk12 (78 GB vs 102).** N-gram (PLE) table packed losslessly (pk12): format, packer (`crates/model/src/bin/ngram_pack.rs`)
    and reader (`crates/model/src/ngram_pack.rs`) written and tested (2M real rows bit-exact, 76.2 % size → 102 →
    ~78 GB). To do: wire `PackedTable` into `NgramTable` (row / rows / prefetch / warm), run the full pass in a quiet
    window (no benchmark: it competes for the NVMe), gate on identical rows + fingerprints + sampled ms per token.
  - [x] (L-118: exact, neutral to −0.3 ms per round, default on) W0b **Embedding table pinned + GPU-mapped** (bf16 ~1.27 GB host RAM, no VRAM): a gather kernel reads the
    token's row on the device (bf16 → f32 exact, same values as `ck.row_f32`) from a device-side token id. Removes the
    host from token → embedding for the step, the verify rows and every MTP draft; prerequisite for the device-side
    draft chain (W1 4b) and a device-side round. Gate: fingerprints identical.
  - [x] W0c+W0d **gated 2026-11-14 (L-115): exact, no decode gain (+0.3 ms/round, −250 MB VRAM) → opt-in BESPOKE_HC_PACK=1;
    re-measure after W0e.** W0c **Hyper-connection weights packed losslessly (wtype 5, 13.25 bits, 83 %)**: all 659M HC values (1.32 GB
    read per forward) are bf16 values stored as f16 (verified exhaustively), every 32-group fits a 5-bit exponent
    offset → planes S (sign + 7-bit mantissa) / L+H (offset) / B (base per 32), decoded in `load_w8` (all decode HC
    paths use it), prefill > 8 rows decodes to an f16 scratch. Bit-identical by construction. Expected −0.3 … −0.5 ms
    per round, −230 MB VRAM. Design, measured stats and code sketch: docs/quant-study/03-hc-weight-packing.md.
  - [x] (shipped with W0c in 6e667ef, gated with it in L-115: exact, opt-in BESPOKE_HC_PACK=1) W0d **Router + PLE projections + small GDN gates in the W0c format**: `mlp.gate` (126 MB per forward + MTP),
    `ple.key_proj` / `value_proj` (65 MB), `linear_attn.in_proj_a/b` (18 MB), `shared_expert_gate` — all verified
    bf16-exact with 5-bit group spread; the W0c packer and `load_w8` decode cover them (check each consumer kernel
    loads through `load_w8`, else add the branch / decode-to-scratch there). ≈ −17 % of ~0.21 GB per forward.
  - [-] (L-118: rejected — new numerics and +1 ms per round; opt-in BESPOKE_HC_V3=1) W0e **HC verify-row kernels at single-row cost** (docs/quant-study/04-hc-rows-kernels.md): `hc_down_inj_rows`
    is L2-bound on activation re-reads (324 blocks × T × 40 KB), `hc_up_mix_rows` latency-bound (streams in sequence);
    rows × split-K tiles with a deterministic last-block reduce, and 4-streams-parallel warps with the activation in
    shared memory; one kernel family for every T (keeps plain-vs-speculative identity; KL-gated vs today). Harness +
    brackets first. Expected ≈ −0.8 ms per round.
  - [x] (gated 2026-11-14, L-116: KL identical, fingerprints identical, −0.3 … −0.8 ms per round → default on) W0f **GDN rows for verify + plain + rollback (L-114, opt-in BESPOKE_GDN_ROWS=1)**: built (pinned arithmetic,
    one kernel family for 1..T rows); gate on GPU: spec == plain identity, fingerprints, KL, ms per round (−0.5 … −0.7
    expected), then default on. Next: Strata-style verify without state writes + one multi-layer commit kernel
    (drops the in-graph snapshot and the restore copies).
- [~] (done 2026-11-14: host gaps, parallel n-gram rows, deferred cache update, greedy-draft option, lean draft host path, one-sync pick — L-113; 4b deferred: serving idle it would remove ~0.4–0.6 ms per round vs a persistent-buffer MTP refactor, L-121) D.S.W1 Cut the per-round fixed cost: host-gap measurement (BESPOKE_HOST_TIME), greedy drafts for sampled
  requests, lean draft chain (4a), graph chain with conditional nodes (4b). −0.6 … −1.2.
- [-] (L-118: BESPOKE_MTP_PIN=1 +1 ms per round — the pinned experts take cache from the main layers; rejected) D.S.W2 MTP-layer experts resident in VRAM (Strata parity). −0.2 … −0.5.
- [x] (L-122 / L-123: rules `pmin` / `cost` / `auto` implemented; seeded same-text A/B: cost +0.3 ms per token at 32k, equal at 8k → default stays `pmin`; calibrated a(p) map is the follow-up) D.S.W3 Cost-model window rule (cumulative Π p ≥ (c_row + c_draft) / ms per token), after a calibration check.
  −0.3 … −0.8.
- [-] (L-120: sampled A/B worse, 15.0–15.6 vs 11.5–14.3 ms per token — shorter windows; rejected) D.S.W4 Prompt-lookup on (Strata parity) — A/B on W1–W5.
- [-] (superseded by D.S.W11 G1) D.S.W5 Cheaper rollback (restore less / per-row GDN state ring). −0.3 … −0.5.
- [x] (L-120: 40.5k head neutral within noise, cannot draft CJK → config option, default stays 106k; tools/draft_vocab.py) D.S.W6 32k draft head (FR-Spec / VocabTrim). ≈ −0.15.
- [ ] (W7 built: BESPOKE_MTP_TOPK=m on cherry branch a3-qsa, fa5ad36; gate in sim/b10.sh) D.S.W7–W9 Drafter-only expert top-k; fused head GEMV + argmax / priority stream; MTP fine-tune (later).
Engine review (secondary session, 2026-11-14; sketches, evidence and research in docs/engine-review/, research notes
`research-2026-11-14.md`). Baseline 39.8–40.5 ms per round at 8k (L-115). All items exact (same per-row arithmetic).
Order: W0f gate → W11 G1 → W10 M1 → W10 M4 → W11 G2 → W10 M3 → W12 X1 → W10 M2 (after its profile) → W11 G3;
W10 M1b / M5 conditional. Together ≈ −3.5 … −5 ms per round (≈ −1.4 … −2 ms per output token).

- [~] (M3 / M4 landed, M1 / M2 / M1b closed; M5 simulator left, low priority) D.S.W10 **MoE glue in the verify round** (docs/engine-review/01-moe-glue.md). Expected −1.9 … −2.8 ms per round
  with M4.
  - [-] (L-117: exact, no measurable gain → opt-in BESPOKE_P1_COMPACT=1) M1 Compacted phase 1: `moe_desc_uniq` stages at most P1_MAX unique misses per layer (BESPOKE_P1_MAX, default 8;
    the rest take the existing zero-copy phase-0 path) and writes a compact slot map; the five phase-1 kernels get
    jmap entry points and launch over 2·P1_MAX tables instead of the full grid (today ~6,500 mostly-exiting blocks per
    rotation). Pre-check: nsys per-kernel `_p1` durations (profiling session). Gate: fingerprints, overflow rate,
    ms per round. −0.8 … −1.2.
  - [x] (L-117: exact; with M4 −0.85 ms per round; default on) M3 Tail: route / desc kernels write `route_all` / `rec_all` directly (−4 D2D nodes per layer); shared-expert
    gate as row 512 of a 513-row router (f16 concatenation since L-115; one launch fewer per layer; prefill keeps
    today's GEMM shapes via row views). −0.25 … −0.4.
  - [x] (L-117 / L-120: exact, with M3.2 −0.85 ms per round, long prompts with chunk borrowing clean; default on) M4 Admission by relabelling: staging slots are cache slots listed in a device `stage_tab`; admitting a staged
    expert makes its staging slot resident and hands the displaced slot to the staging set — no D2D copy (today 92
    expert copies, 0.72 ms per round on the main stream). Touches the 9 staging-base users (desc / stage kernels,
    admission, prefill chunk staging, DmaPump) and chunk release / elastic shrink (move staging indices out first).
    Gate: fingerprints, hit rate, W5 32k / 64k with chunk borrowing, no Xid. −0.6 … −0.7.
  - [-] (closed 2026-11-14: measured split route_topk2 8.2 µs (T blocks in parallel) + moe_desc_uniq 5.9 µs per layer; a fused single-block kernel would serialize the T rows' top-k (~T × 5 µs) and save only one launch — no net gain expected) M2 Routing + descriptor build (u_route_desc ~24 µs per layer): per-kernel nsys first; then `route_topk2` folded
    into `moe_desc_uniq` and/or its dependent loads batched. −0.2 … −0.5.
  - [-] (moot: M1 itself showed no gain, L-117) M1b (conditional, after M1) Graph IF node skips a layer's phase 1 when it staged nothing; microbenchmark the
    conditional node's cost first; only if M1's residual phase-1 cost is > 0.3 ms per round. −0.1 … −0.3.
  - [ ] M5 (simulator only, low priority) Cache-policy headroom: re-trace at the current config, Belady floor vs
    decayed-LFU (W1: 94.4 vs 87.7 %), add DALI- / SeqMoE-style policies to `tools/placement_sim.py`; engine work only if
    ≥ 2 points of the gap and ≥ 0.5 ms per round predicted.
- [x] (G1 / G2 landed, G3 closed; L-117 / L-118) D.S.W11 **GDN state in the verify round** (docs/engine-review/02-gdn-state.md). Today ≈ 2.0 ms per round of state
  work (gdn_step 1.2, snapshot / restore 0.4, conv and row copies 0.4). Supersedes D.S.W5 and W0f's "Next".
  - [x] (L-118: exact after the ple_conv_v fix, −0.8 … −1.4 ms per round, default on) G1 Verify without state writes + one commit kernel for all 36 layers: `conv4_rows_v` / `gdn_rows_v` keep the
    state, save per row decay / normalised key / delta / raw qkv rows (~21 MB); `gdn_commit(keep)` replays the kept
    rows element by element with the same two pinned operations (bit-identical state); conv state and PLE history
    shifted from the stored rows; always launched by `spec_rollback` (also keep == t); `gdn_pending` guard on
    snapshots / exports. Drops the 113 MB snapshot buffer. Prereq: W0f gated. Gate: spec == plain identity,
    fingerprints, KL, checkpoint round trip, ms per round. −1.2 … −1.5.
  - [x] (L-117: exact; qkv / z −0.3 ms per round, ab neutral; default on, used with G1 in the verify) G2 Same-input projections: `in_proj_qkv` + `in_proj_z` as one count-2 EXL3 launch (both splits 2, gemv16:
    bit-identical; z read at row stride 10,240); `in_proj_a` + `in_proj_b` as one 96-row dense GEMV (prefill keeps
    two row views). −0.3 … −0.5.
  - [-] (closed: the plan's estimate −0.05 … −0.1 ms is below run noise, its own skip criterion) G3 (optional, after G1) Stateless conv fused into `gdn_rows_v`; watch register spills (state in shared memory
    if needed); skip if below run noise. −0.05 … −0.1.
- [x] (M3 / M4 / G1 removed most copies; X1 closed) D.S.W12 **Copy nodes in the decode graphs** (docs/engine-review/03-graph-copies.md): 550 D2D copies and 2,350
  kernels per round today; W10 M3 / M4 and W11 G1 remove most copies.
  - [x] (rule written in engine/SPEC.md "Graph hygiene"; leftovers closed 2026-11-14: 3 copies per round, emb → hs, hs → hs_m_dev, logits t × vocab ≈ 4 MB, ~20–30 µs of ~36 ms — below run noise, the G3 criterion; removing them needs hs_m_dev ownership rework) X1 Rule in engine/SPEC.md (no new D2D nodes in decode / verify graphs; producers write their destinations) +
    leftovers: head writes `logits_dev` / `logits_m_dev` directly, `step_body_multi` works in `hs_m_dev` with the
    embedding rows H2D'd straight into it, `last_hs` handoff. PLE per-row loop left to the PLE review. −0.05 … −0.1.
- [ ] D.S.W13 **Attention / QSA and decode at depth** (owner: decode drops at depth, Strata's does not;
  docs/engine-review/04-attention-depth.md, research-2026-11-14b.md). Existing runs: our ms per round is ~flat with
  depth, our draft acceptance falls (W5: 0.77 at 8k → 0.66–0.72 at 32k; Strata flat 0.73–0.78); same-text 8k → 32k
  profile +2.0 ms per round = expert misses +1.46, QSA + KV paging +0.35. Strata's MTP drafter attends densely over its
  last 32,768 cells (`--mtp-window`, no indexer); ours runs QSA. Order: A2.1 + A1.1 → A1.2 → A5 → A3 → A4 → A6 → A7.
  - [~] (L-119: deep64k acceptance tracks content not depth — 0.71 / 0.63 / 0.85 / 0.76 at 1k / 8k / 32k / 57k; next: W5 documents, then arms only if depth hurts) A1 Drafter attention: `gpu-mtp-eval --from N --count M` (teacher-forced acceptance at 4k–64k on long docs);
    then BESPOKE_MTP_ATTN = qsa | window:W (Strata: dense over the last W cells; window kernel into the MTP row's
    selection + prm, MTP page pool W + 4·8 + 64 cells) | share (main model's selection; only if window loses). Outputs
    unchanged by construction; gate on acceptance by depth, then W5 tokens per round and t/s.
  - [~] (L-119: prefill-path NLL by depth flat-to-falling up to 61k on deep64k; next: same-positions prefill vs decode, more documents) A2 Correctness at depth (KL references stop at 4k): NLL by position, prefill and decode paths, 4k–64k (128k /
    256k where documents allow), books + code + W5 docs; red flags NLL rising with depth, prefill ≠ decode, steps at
    pass / GDN super-block boundaries; Strata cross-check (prompt logprobs or needles); read `gdnc_*` decay accumulation
    (a llama.cpp GDN decay-clamp bug broke Qwen3-Coder-Next near 80k). Becomes the gate for A3–A7.
  - [x] (L-124: on a warm core the transient is 16 rounds, 0.1–0.3 s per deep prompt → no refill policy; refill stays opt-in, L-123) A5 Expert cache after a deep prompt: miss curve over the first 512 rounds after 8k / 32k / 64k prompts;
    simulator: refill from history (L-093) vs prompt-tail routing vs a protected decode-hot reserve; winner as an
    asynchronous copy-stream refill that yields to demand misses. Cache only, exact. −0.5 … −1.5 in the first rounds.
  - [~] (built on cherry branch a3-qsa, d1282bc: BESPOKE_CACHE_PROFILE / _OUT; gate after D.4) A5b (from L-124) Cold start: the first reply after core load runs ~48 rounds at 2–10× round time (~+4 s). Preload
    the expert cache at load from a decode hotness profile (Strata: `--expert-profile`); gate: first-request ms per
    round vs a warmed core; cache only, exact.
  - [~] (qsa_score_g built on cherry branch a3-qsa, 8f462c6; BESPOKE_QSA_G=0 off-switch; gate after D.4) A3 Verify QSA scoring in one pass over the block keys for all T rows (`qsa_score_rows`, same per-score
    arithmetic); score grids independent of `kv_cap` (fixed grid, grid-stride over the live block count — today one
    deep request makes every later launch deep-sized). Exact.
  - [ ] (blocked by D.9: the 200k spec-eval OOMed after prefill, L-127) A4 QSA select at 128k–256k: measure; if costly, AIR / RadiK-style multi-block first histogram + candidate
    filter, then the single-block passes on the candidates; exact top-k with the same tie rule.
  - [x] (closed 2026-11-14, cuda LOG L-125: ours = exllamav3's reading — the BF16 reference engine — complete blocks scored, top budget/ratio = 512, query's incomplete tail as raw tokens; Strata's 2,051 cells is the outlier; no change) A6 Selection width parity: ours 512 blocks + tail vs ggml / Strata 2,051 cells (tail +1e9, partial next block);
    follow the HF reference; KL ≤ 4k + NLL at depth.
  - [~] (numerics probe BESPOKE_QSA_F16=1 on cherry branch a3-qsa, 033cfa3; KL / NLL gate in sim/b10.sh) A7 (optional, after A2) f16 indexer block keys (−215 MB VRAM at 256k, half the scoring traffic); KL + NLL gate.
- Not doing: tree drafting; verify-pass expert capping (changes the target's output).

## Phase G: GGUF weights in the VENE core (owner, 2026-11-14 evening — pivot)

Owner: beat Strata on speed *and* quality; EXL3's decode cost (trellis + Hadamard rotations, ~2 ms per round in
rotations alone) is the suspected main handicap. Run GGUF quants in the same core so EXL3 vs GGUF can be A/B'd with
everything else identical, and Strata's GGUF-side methods can be copied directly.

Decision: extend `cores/vene-flashnext-cuda` (no fork): GGUF formats become more weight types behind the existing
descriptor / wtype seam, chosen per tensor at load; GDN, QSA, KV streaming, expert cache, MTP, HC, PLE / n-gram,
graphs and serving stay shared. Guard: EXL3 kd.sh fingerprints unchanged by every Phase G change.

**First target (owner): Strata's GSQ-RCO IQ3_S** (`/mnt/chonker/projects/Strata-data/models/gsq-iq3s/`, the same file
Strata serves), then unsloth `UD-IQ3_XXS` = 54.83 GB of weights without the n-gram shard (Strata's GSQ-RCO IQ3_S: 54.82 GB), at
`/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-UD-IQ3_XXS-gguf` (shards 1–3; shard 4 = IQ4_NL n-gram table, not
downloaded: we keep the lossless pk12 table) + `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`. Tensor types (gguf_types.py):
experts IQ4_NL 21.2 GB / IQ2_S 14.0 / IQ3_XXS 13.5 / IQ4_XS 0.9; dense Q6_K 3.3 (attention, GDN out, embeddings /
head), Q8_0 0.8 (HC matrices, shared-expert down), BF16 (indexer), F32 (router, norms, GDN small tensors). Strata's GSQ
file adds IQ3_S. Format definitions (block layouts, IQ grids) follow the GGUF spec; ggml (MIT) is the format
reference, not a code base (bespoke-infer CLAUDE.md: from-scratch engine).

- [x] (2026-11-14: `sdk/weights/src/gguf.rs`, unit test; unknown types open as `Other`) G.1 GGUF reader (shared crate): header, KV metadata, tensor infos across splits, mmap / pinned copies; name map
  `qwen4exp` (blk.N.attn_q …, stacked `*_exps` [in, out, 512]) → our layer / tensor names; per-expert slices.
- [x] (2026-11-14: `gguf_dequant.rs` + generated `gguf_tables.rs`; bit-exact vs gguf-py on real tensors of the unsloth
  file — IQ2_S / IQ4_NL / IQ3_XXS / IQ4_XS experts — and Strata's GSQ file — Q6_K, BF16, IQ4_XS, IQ4_NL, IQ3_XXS, IQ2_S,
  IQ3_S, Q8_0; the end-to-end KL check moves to G.6. Strata's GSQ also uses Q2_0 / Q4_K / Q5_K: not implemented) G.2 CPU reference dequant for IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q6_K, Q8_0, BF16 (Rust, unit-tested against
  the format spec / known vectors); CPU forward check vs our BF16 references on a short case (KL at quant level).
- [x] (2026-11-14: `engine/src/gguf.rs` + ExpertStore GGUF layers; BESPOKE_GGUF=<file>; config / tokenizer / MTP / n-gram from the EXL3 checkpoint; GSQ IQ3_S loads: 46.8 GiB expert store, 313 linears, 753 dense) G.3 Loader: GGUF dense tensors → device descriptors (new wtypes), routed experts → the pinned expert store (one
  slot = gate + up + down of one expert, same slot API), n-gram from pk12, MTP layer from EXL3 first (GGUF MTP later).
- [~] (cuda L-128: decode + verify rows run on the GSQ file, greedy spec == plain exact; correctness-first kernels, 34.8 t/s served at 8k; next: speed — tiled / vectorized GEMVs, staged expert misses, Strata's MMVQ method) G.4 Decode GEMV kernels per format (T = 1..8 rows, expert and dense variants), correctness vs the CPU reference,
  roofline per shape; then the batched expert GEMV in the verify step.
- [~] (first cut L-128: f16 dequant + dense GEMM for linears, per-expert dequant + GEMM for the MoE; 424 t/s at 4k; real dequant-GEMM kernels next) G.5 Prefill GEMM kernels per format (tensor cores; dequant to f16 tiles).
- [~] (GSQ 0.184, unsloth UD-IQ3_XXS 0.131, EXL3 3.18 0.166 on 21 cases; spec == plain exact) G.6 Gates: KL vs BF16 on 21 cases (target: well below Strata's IQ3_S 0.1428 on the 9-case set, near or below our
  3.18's 0.166 on 21 cases), kd.sh-style greedy fingerprints spec == plain, ms per round vs EXL3 3.18; then D.4 vs
  Strata at the same size.
- [ ] G.S **Speed to Strata parity on unsloth UD-IQ3_XXS (owner, 2026-11-14 night; don't stop before parity).** Target:
  Strata's served decode (D.4: W1 96.5 t/s, depth single 77–89, W5 78–84) and prefill (fresh 1,700–2,300 t/s). Order:
  profile a GGUF verify round; staged expert misses (reuse moe_stage / relabel admission); Strata's GGUF kernel methods
  (MMVQ-style int8 activations + dp4a, per-type tuned GEMVs); fused / batched expert GEMVs for verify rows; prefill
  dequant-GEMM kernels; then D.4-style comparison.
  - [x] G.S1 (cuda L-131: 8,200 slots, served dec8k 66.8 → 74.8 t/s, KL identical) Slot size: one layer's experts (IQ4_XS gate/up + IQ4_NL down, 2.54 MiB) force 2.54 MiB slots;
    the rest are ≤ 2.08 MiB. Oversize layers keep their down matrices in a static VRAM array (470 MB) and cache gate + up
    only → 2.08 MiB slots, ~+19 % slots net (Strata: 8,270 slots in the same VRAM). Gate: KL identical, served misses
    per round and ms per token.
  - [x] G.S2 (cuda L-132: kernel 230 → 89 µs per cold expert = DRAM limit; in the engine still slower and KL +0.007 → stays off) CPU tier ≤ 100 µs per expert (cold, in the engine): per-256 activation scales with integer
    accumulation, one pool barrier, prefetch; then served A/B with BESPOKE_GQ_CPU 1 / 2.
  - [ ] G.S3 (owner 2026-11-15: work until parity, decode AND prefill; copy Strata's design for a bottleneck)
    - [ ] P1 Prefill: measure pf8k / pf32k / turn512 vs Strata (2,642 tok/s at 8k on the same quant); copy Strata's
      prefill design (its CPU share for prompt chunks, chunking, grouped expert GEMMs) where it is the bottleneck.
    - [ ] D1 Decode: CPU tier to ~60 µs per expert in the engine; expert kernels beside the staging copy; small kernels.
  - [ ] G.S4 (owner 2026-11-15: stable, consistent +10 % over Strata on prefill AND decode; targets pf8k >= 2,850,
    turn512 >= 726, pf32k >= 3,035 tok/s, decode >= ~102 t/s multi-seed; KL gated). Order:
    Owner method (2026-11-15): step maps of both engines; every step >= Strata's, else port Strata's method (read its
    source first). Lossless n-gram table only.
    - [x] P2 int8 prefill attention on the q8 KV store (cuda L-154; KL +0.0025 on 4k cases).
    - [x] Step maps (L-156 decode, L-158 prefill); decode attention on Strata's kernel (L-157).
    - [x] N-gram: double buffer done (L-159). Owner: no n-gram table in RAM (preload removed, L-160); the drive is at its
      IOPS limit already, so Direct I/O buys nothing. Remaining lever: overlap (first gather vs early layers).
    - [x] P3a hg5 in gg_hgemm4 (L-162, bit-identical, +5-9 % isolated). Open: narrow-N wave quantization, f16 producers.
    - [x] P3b hg7 tile family (L-164): beats cuBLAS on 6 / 7 real shapes isolated, 516-row tail −5 %; served within noise.
    - [ ] P3 dense GEMM (rest): hg5 (CUTLASS features: precomputed iterators, split cp.async issue, vector epilogue) vs hgemm4 /
      cuBLAS, wire in; f16 producers for the dense inputs (0.18 s per pf32k).
    - [x] D2a CPU tier: Strata's dealt pool split + gathered IQ3_XXS decode (L-163). Miss split rule (L-165): opt-in,
      worse alone — it rests on D2b / D2c.
    - [ ] D2b Strata's expert-cache adaptation (decayed usage, swaps per step, background; CPU-served experts count).
    - [ ] D2c Strata's draft-stop / depth rule (we verify ~1.9 drafts / round vs ~1.5).
    - [ ] D2d miss split re-test on top of D2b / D2c; dense GEMV in-engine gap; routing.
    - (old) D2 decode: port Strata's verify orchestration (row-group pipelining, host-planned CPU / PCIe split, flat fast
      PCIe fetch) — staging is +4.5 ms per round.
    - [ ] P4 smaller prefill gaps: HC, GDN prep, routing host time, pass-start pool mapping, per-chunk host gaps.
    - [ ] Re-measure both engines (ds / sds, pfs), then +10 %.
- [ ] G.7 Then: copy Strata's GGUF-side methods directly (its MMVQ-style expert GEMV, its draft layer), GGUF MTP.

## Phase 3: quant kit (reusable tool) and tiers

Design source: plan-so-far section F (decisions pinned 2026-11-08). The kit is a proper tool with a
CLI and docs, not one-off scripts. exllamav3 may be built and used. The existing SC-EXL3 quant is
the GPU-tier encoding (too expensive to reproduce on VENE).

- [x] **3.0 Size-parity quant (owner, 2026-11-11; done: 3.18 KL 0.0948 vs IQ3_S 0.1428 vs 3.68 0.0714, decode −5 % ms/tok greedy, W1 decode 67.6 vs 61.7, prefill equal; WORKLOG "3.0"; owner switched to 3.18 the same day; sim-params refit open):** test and improve on an EXL3 quant about the size of Strata's
  GSQ-RCO IQ3_S. Sizes without the n-gram table: IQ3_S 54.8 GB (experts 50.3 GB at 3.33 bpw, dense 3.5 GB); ours
  (turboderp 3.68bpw_h6_ng8) 62.2 GB (experts 55.7 GB, 3.5/4 bpw). Pick: turboderp `3.18bpw_h6_ng8` (54.5 GB; same
  producer, exllamav3 1.6.3, calibration and head bits; experts 3/3.5 bpw, dense 7 bits as before). Steps:
  (1) download without `ngram_embedding.safetensors` (we use flash-next-ngram-bf16) to
  `/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8`; (2) KL, owner's method (9 kl-ds cases,
  decode path, `quant_quality.py compare` top-64) for 3.18, 3.68 (same build) and gsq IQ3_S; (3) speed: gpu-spec-eval
  greedy 5 cases (verify_ab protocol) and W1 through the shell (`configs/shell-vene-318.toml`), 3.68 interleaved;
  (4) WORKLOG + STATUS; the owner decides whether 3.18 becomes the working quant.

- [ ] **3.1 Hot/cold profiling** from 2.2 traces: global hotness distribution, per-session
  settling, VRAM coverage. Decide two vs three tiers with data.
- [x] **3.2 CPU tier prototype** (done 2026-11-08: viable, 89 µs/expert + 16 µs handoff): AVX2/VNNI kernel (4–5-bit non-uniform codes, `pshufb` lookup,
  int8 activations, row-interleaved, pinned spin pool, huge pages) and the GPU↔CPU handoff (mapped
  host memory, flags, busy-poll worker, `cuStreamWaitValue32` in graphs). Measure µs per expert at
  T = 1..5 and handoff latency. Viable at ≤ 100 µs per 4-bit expert end to end. Decides tier 3.
- [ ] **3.3 Calibration corpus builder** (kit component): public HF corpora (code, agentic/tool
  use, reasoning traces, chat, long documents, general web, small multilingual), rendered through
  the chat template, disjoint tuning/judging halves, hashed. Plus self-generated text for thin
  expert coverage.
- [ ] **3.4 Statistics collection** (kit): stream the BF16 checkpoint layer by layer; per-layer
  diagonal (or diagonal + low-rank) input statistics; per-expert counts; pooled statistics for
  cold experts; stored on `/mnt/barbara`.
- [ ] **3.5 Encoders** (kit): CPU-tier format (any4-style per-row codebooks vs IQ4_K-style grids,
  SINQ dual scales, optional Hadamard; chosen by KL/bit and CPU µs/expert); compact streamed format
  if 3.1 says three tiers; matching GPU kernels for every format (promotion without re-encoding).
  Encode every expert once per format; store all sets on `/mnt/barbara`.
- [ ] **3.6 Sensitivity and allocator** (kit): perturbation runs with the engine to fit error → KL
  per tensor class and layer; additivity test first; cache/CPU simulator replaying routing traces;
  multiple-choice knapsack (predicted KL + speed penalty, VRAM/RAM budgets); finalists validated
  with real KL and speed.
- [~] **3.6b CPU tier in the engine (design, 2026-11-08):** (1) `bespoke-quant encode-q4l`: chosen experts from BF16 +
  statistics (pooled for cold experts) → per-layer Q4L files on `/mnt/barbara`; (2) engine loads them into host RAM
  (plain memory; the EXL3 store stays as is for the prototype: ~51 GB pinned + ~27 GB Q4L for the coldest 40 % fits
  125 GB); a device table `cpu_tier[l][e]`; (3) decode MoE: after routing, a kernel moves CPU-tier selections and the
  row's input into mapped host memory and raises a flag; the GPU computes its resident / staged experts meanwhile; the
  CPU spin pool computes the listed experts (bespoke-cpu) and writes outputs + flag; the stream waits
  (`cuStreamWaitValue32`) and a kernel adds the CPU outputs with their routing weights. Verify rows (T ≤ 8) the same
  per row. Prefill keeps streaming everything to the GPU. (4) Which experts are CPU-tier: lowest long-run hotness
  (routing traces), sized by measured CPU throughput; organic promotion later (needs a GPU Q4L kernel).
  Measure: W1 decode, hit rates, KL vs BF16 refs.
- [ ] **3.7 Bundle assembly and runtime**: per-expert format selection → RAM image; engine loads
  mixed formats; organic residency across GPU / streamed / CPU locations with one score.
- [ ] **3.8 Drafter quant sweeps** (lossy allowed; oracle = accepted tokens/s): per-importance
  bits, aggressive formats, approximations for missing drafter experts.

## Phase S: new program shape — skeleton core first (owner, 2026-11-08; DESIGN 1b–1b.3, docs/recipe/PLAYBOOK.md)

Order agreed with the owner: (1) shell internals design [x] → (2) build a skeleton core on cherry step by step with the
owner in the loop, writing the recipe + technique library as we go → (3) port the existing code into the new shape.
Phase C items are re-done inside the new shape (the old `vk-serve` engine is only cribbed from). Phases 2–3 (VENE speed,
quant kit) continue only as unattended long jobs until the port.

- [x] **S.1 Reference set** Qwen3.5-0.8B (`refs/qwen35-0.8b/`; data cherry `/mnt/off/bespoke/refs/qwen35-0.8b`, VENE
  `/mnt/barbara/bespoke/refs/qwen35-0.8b`).
- [x] **S.2 `core forward`** (Vulkan): new crates `bespoke-infer/sdk/{tokenize,weights,vk}` + core
  `bespoke-infer/cores/skeleton-qwen35-vulkan`. Order: Vulkan runtime (crib `crates/vulkan/rt.rs` + glslc build.rs) →
  weights (safetensors → f16) → baseline blocks one at a time, each checked against per-layer f32 hidden states from
  transformers → full forward, KL vs reference (target ≤ ~1e-4 class). Old crates untouched.
- [x] **S.3 `core generate`**: decode with KV + recurrent state, CPU sampling; greedy matches `continuations.json`.
- [x] **S.4 `core serve`**: contract endpoint (`/v1/chat/completions`, `/health`, `/capabilities`), chat template in
  the SDK; curl + Pi.
- [-] **S.7 Sage core on cherry** — PAUSED 2026-11-08 by the owner (VENE speed work first); resume at S.7.1 (first
  question pending: do the defaults quality-first / Q4-class / 64k / Q8 KV apply to Sage, or a larger context?). (second core; follows docs/recipe/PLAYBOOK.md v2, building the S.6 tooling as it's
  needed). Sage A1.5 35B-A3B (Qwen3.6-family hybrid MoE) EXL3 4.0 bpw ≈ 17.5 GB > 16 GB VRAM → experts partly in RAM.
  - [~] S.7.0 Machine profile: `bespoke-profile` (SDK Vulkan + CPU micro-benchmarks: VRAM read BW, GPU f32 / f16
    FMA, host↔GPU DMA copy and zero-copy GPU read of host RAM, submit latency; CPU single / all-thread memory BW and
    FMA; device facts) → `machines/cherry.toml`.
  - [ ] S.7.1 Decisions sheet with the owner (numbers from S.7.0: expert placement CPU vs PCIe streaming, RAM budget).
  - [ ] S.7.2 Reference set v2 for Sage (logits + hidden + rendered prompts / ids + continuations).
  - [ ] S.7.3 Bootstrap (forward / generate / serve / batched prefill) with new SDK blocks (MoE, expert residency).
  - [ ] S.7.4 Gates: Pi task, depth sweep at the context target; then optimisation under the standard bench.
- [ ] **S.6 Recipe tooling (PLAYBOOK v2):** reference-set generator v2 (logits + per-layer hidden + rendered prompts /
  token ids + continuations in one run); `bespoke-sdk-bench` standard bench (prefill / decode at 2k, 8k, target; TTFT;
  % of roofline); machine profile tool (measured GPU / PCIe / CPU bandwidth and compute, device facts →
  `machines/<name>.toml`); decisions sheet template (`decisions.toml`, defaults: quality-first, Q4-class weights, 64k
  context, Q8 KV); pinned Pi gate (pinned Pi version, fixed multi-turn tool task, pass criteria, runner script).
- [x] **S.5 Shell v0** speaking to the skeleton core; then Sage as the second core (MoE + expert offload).

## Phase C: cherry MVP (owner, 2026-11-08; details docs/MVP.md "Cherry") — DEFERRED (owner, 2026-11-14: VENE only for now)

- [ ] **C.1 q8 KV cache in the Vulkan engine** (today f32; required for 262k context on the 16 GB card).
- [ ] **C.2 Verification:** request matrix + Pi session against `vk-serve`; check Sage's template vs the grammar /
  tool-call assumptions.
- [ ] **C.3 Multi-conversation prompt cache** for the Vulkan backend (checkpoint export/import).
- [ ] **C.4 Web UI** via Phase P.2.

## Phase P: platform (scope added by the owner, 2026-11-08; DESIGN §1a)

Not started; to be sequenced against Phases 2–3 (speed stays first order). Steps:

- [ ] **P.1 Engine boundary.** Formalize the `Backend` trait as the one per-machine seam: everything an engine must
  provide (step/verify/prefill, checkpoints, drafting, routing traces/stats hooks, metrics) vs everything the shared
  backend provides. Make all serving features engine-independent (today prompt-cache export / import is CUDA-only).
- [ ] **P.2 Bespoke web UI with Strata parity**, served by Bespoke itself, working with any engine: chat (thinking,
  tools, markdown/code/math), agent with approvals, monitor (speed, cache, VRAM), model/engine management, settings.
  (The Strata app bridge was removed 2026-11-14; Bespoke's own UI is the only front end.)
- [~] (seeded 2026-11-14: docs/kb/ index + 9 area files from the cuda, serve, cpu, quant, exl3 and vulkan LOGs; next: the research roundups; each new verdict updates its entry) **P.3 Knowledge base** (`docs/kb/`): one entry per technique — mechanism, when it pays, measured results per
  machine/model, pitfalls, implementation pointers (crate/module, reusable or not). Seed it from the module LOGs
  (cuda L-001…, serve, cpu, quant) and the research roundups; every future LOG verdict adds or updates an entry.
- [ ] **P.4 Reusable building blocks:** move what generalizes out of engine crates into shared crates (sampler,
  prompt cache, grammar, CPU expert kernels, quant kit, n-gram/PLE readers, expert-cache policy), with the
  engine-specific kernels as the only per-machine code.

## Phase 4: later

- KV cache: per-layer layout search (RadianceMemory AutoQuant) with KVarN as a candidate; drafter
  acceptance in the oracle. Only after +20 % on the current quant.
- Parallel decoding (several sequences), vision, service deployment (systemd), kit's own EXL3 path
  via exllamav3 YAML recipes for other models.

## Dropped (with reasons)

- GGUF reading / Strata-quant parity: no time.
- Base-plus-residual expert encodings: only pays with quality-varies-by-location, which conflicts
  with quality first.
- Main-model pruning / merging / skipping / compression: too lossy (owner's tests).
- Replacing the MTP drafter with a newly trained network: can't beat its training with our
  resources.
