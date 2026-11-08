# HANDOFF — read this first

For the next agent picking up Bespoke. Kept current by the agent working on it (last update at the bottom). If
something here disagrees with `docs/WORKPLAN.md` / `docs/WORKLOG.md`, the newer entry wins; say so in the log.

## 1. What Bespoke is, in one paragraph

A model-optimization factory for the owner's homelab. The active track is **Bespoke-Infer**, a from-scratch Rust +
CUDA inference engine for **Qwen3.8 Flash Next** (48 layers: 36 Gated DeltaNet + 12 attention, 512 experts top-10 +
shared expert, hyper-connections with 4 streams, MTP draft head, n-gram/PLE table) on **VENE** (RTX 3090 24 GB,
i5-12400F 6P/12T AVX2+VNNI, 128 GB DDR4-3200, PCIe 4.0). Goal set by the owner: **beat Strata (the owner's other
engine) by ≥ 20 % on every workload W1–W5 at equal or better KL**, with quality first. Read `CLAUDE.md`,
`bespoke-infer/CLAUDE.md`, `docs/DESIGN.md` for principles.

## 2. Documents (in reading order)

| File | What it holds |
|---|---|
| `docs/HANDOFF.md` | this file: current activity, why, next steps, state of machines |
| `docs/WORKPLAN.md` | the ordered plan, step status `[ ] [~] [x] [-]`, decided approaches |
| `docs/WORKLOG.md` | one entry per finished step: done / measured (with reproduce commands) / learned / next |
| `docs/STATUS.md` | owner-facing summary and requests to the owner |
| `docs/MVP.md` | MVP serving scope, client audit (Pi, Strata app), compatibility table |
| `docs/research/2026-11-08-plan-so-far.md` | design decisions pinned with the owner (prefetch, drafter, quant kit, tiers, calibration) |
| `docs/research/2026-11-07-quant-prefetch-kv-roundup.md` | literature research behind those decisions |
| `bespoke-infer/crates/*/LOG.md` | technical L-numbered entries per module (cuda L-001..L-047, serve L-001..L-009, cpu L-001, quant L-001..) |

## 3. Owner's rules (must follow)

- Work autonomously; don't ask. Escalate only for money, accounts, publishing. Report via `docs/STATUS.md`.
- **Plan before doing; after every finished step append a handoff-grade WORKLOG entry**; keep this file updated.
- Every optimization is an opt-in/ledger toggle with measured speed / memory / quality. Quality first.
- VENE: never two bespoke GPU engine processes at once (each pins ~51 GB); no sudo-wrapped engine runs; never put
  the sudo password anywhere; don't change mounts/system config; may stop strata.service / llama-swap / ollama; don't
  bulk-delete shared /tmp. Scratch: `/mnt/chonker/bespoke-data/scratch/` (ntfs-3g, slow) and `/mnt/barbara/bespoke/`
  (native btrfs NVMe, fast, 2.8 TB free).
- **Never `pkill -f` / `pgrep -f` / raw `/proc` loops with a pattern that appears in your own command line** (it has
  killed the agent's own shell three times). Use `scratch/kill_matching.sh GLOB` on VENE (skips itself and its
  caller), or script files on cherry.
- exllamav3 may be built and used. Quant tooling must be a reusable kit (`bespoke-quant`), not one-off scripts.
- Keep fp16 KV and the current EXL3 quant for the apples-to-apples comparison until +20 % is met.

## 4. Machines, repo, build, run

- Canonical git: VENE `/mnt/chonker/projects/bespoke` (push from cherry with `git push -q origin main`; the VENE
  checkout updates in place — commit `Cargo.lock` with dependency changes or the push is rejected). Working copy on
  cherry: `/home/vene/Projects/Bespoke`. Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Build on VENE: `cd /mnt/chonker/projects/bespoke && source ~/.cargo/env && cargo build --release -p bespoke --features cuda`.
  On cherry: `BESPOKE_SKIP_NVCC=1 cargo check -p bespoke --features cuda` type-checks CUDA code without nvcc;
  `cargo test -p bespoke-serve`, `-p bespoke-cpu`, `cargo build --release -p bespoke-quant` work locally.
- Serve on VENE: `BESPOKE_CTX=65536 bash /mnt/chonker/bespoke-data/scratch/veneserve2.sh start|stop` (port 8095,
  model + n-gram from `/mnt/barbara/bespoke/models/`, prompt-cache spill `/mnt/barbara/bespoke/pcache`; env knobs pass
  through). Log: `scratch/bserve.log`.
- Data on VENE: EXL3 quant `/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-exl3-3.68bpw_h6_ng8`; n-gram table
  `.../flash-next-ngram-bf16`; BF16 checkpoint `.../Qwen3.8-Flash-Next-bf16` (336 GB); KL references
  `/mnt/chonker/bespoke-data/refs/flash-next/` (reference logits, corpus, vocab); calibration text
  `scratch/calib-v0.txt`; statistics `/mnt/barbara/bespoke/stats/calib-v0` (diag) and `calib-v0h` (+ pooled
  per-layer Hessians); CPU-tier encodings `/mnt/barbara/bespoke/cpu-tier/v0` (RTN 40 %), `v1` (RTN 60 %), `v0g` (GPTQ,
  in progress).
- Benchmarks: owner's harness `vene:/mnt/chonker/projects/backends-ab` (`bench_ab.py` needs
  `PYTHONPATH=scratch/xolotl/tools`; W1 = `--limit 5000 --bias --warm`); `bespoke-infer/tools/depth_sweep.py`
  (manifest `scratch/inputs/depth-sweep.json`); `tools/serve_matrix.py` (32-check API matrix); KL:
  `bespoke gpu-forward --cases ... --out DIR` then `bespoke eval kl --reference refs/flash-next/reference
  --candidate DIR --inputs refs/flash-next/corpus/all-cases.json --vocab refs/flash-next/vocab.json`.
- Strata baseline: official-model config `cd /mnt/chonker/projects/strata && .venv/bin/python -m serve.server
  --engine strata --config strata-gsq-iq3s-512k-plebf16-kvfp16-cc40.json --port 8642 --no-api-key` (~13 min to load).

- **Launching any server (generic):** `bespoke-infer/tools/bespoke-serve.sh <config>` with plain `KEY=value` configs in
  `bespoke-infer/configs/` (env vars override the file). Generic settings: `BESPOKE_ENGINE` (vulkan|cuda),
  `BESPOKE_MODEL`, `BESPOKE_NAME`, `BESPOKE_HOST`, `BESPOKE_PORT`, `BESPOKE_CTX` (default 65536),
  `BESPOKE_MAX_TOKENS` (default 65536 — the owner considers small reply limits nonsense; the CLI default is 65536 too,
  clamped to the context left), `BESPOKE_THINKING`, `BESPOKE_EXPERT_VRAM_GB` / `BESPOKE_EXPERT_COUNTS` (vulkan),
  `BESPOKE_NGRAM` (cuda). Owner's rule: launcher settings must be generic inference config, never model-specific names;
  the web UI will become the primary interface later, but the text/terminal config must make sense on its own.
- **Cherry (Sage A1.5, Vulkan, RX 6900 XT 16 GB, 31 GB RAM):** `bespoke-infer/tools/bespoke-serve.sh cherry-sage.conf`
  (`tools/sage-serve.sh` is a shortcut). ~5 min silent load; OpenAI API on 8091. **The Vulkan engine keeps the KV cache
  in f32** (q8 KV is an MVP item, see docs/MVP.md "Cherry"), so the config is at ctx 65536 / expert VRAM 10 GiB; 262k
  does not fit yet (a test ran cherry out of RAM). **Cherry has only 31 GB RAM and the owner runs their own servers and
  apps there: always check for a running bespoke process first and never start a second one** (one start of a second
  copy got the owner's Claude app OOM-killed on 2026-11-08). VENE and cherry work don't conflict.

## 5. Where things stand (numbers)

- **MVP serving on VENE: done.** OpenAI API with thinking dialects, constrained decoding (llguidance), multi-conversation
  prompt cache, llama.cpp endpoints, Strata-app parity via the Strata engine protocol (`bespoke strata-engine`).
- **MVP on cherry: NOT done** (owner: cherry is in the MVP). Gaps in docs/MVP.md "Cherry": q8 KV (today f32!),
  verification (request matrix + Pi against `vk-serve`), multi-conversation prompt cache for the Vulkan backend, web UI.
- **W1 (owner's harness):** decode ~63 t/s (Strata ~89), prefill ~1,180 t/s warm (Strata ~1,260).
- **Depth sweep:** Bespoke prefill flat ~1,020–1,270 t/s from 8k to 60k; Strata 1,040–2,040. Decode at depth
  Bespoke 45–58, Strata 80–98.
- **Decode is PCIe-bound** (verify misses saturate the link; prefetch can't help — cuda L-029). Drafter tricks
  (skip non-resident experts, longer drafts with confidence cut) measured and rejected for now (cuda L-043, WORKLOG 2.5).

## 6. What I'm doing right now, and why

**Activity: making the CPU expert tier pay (WORKPLAN 3.6b).** The idea (owner-approved design): experts that miss the
GPU cache are computed on the CPU in a 4.5-bit format (Q4L) instead of being copied over PCIe, adding a second path
for misses (as Strata does). Status:

- Kernel and handoff are fast enough: 89 µs/expert on 6 cores, 16 µs GPU↔CPU round trip (cpu L-001, cuda L-044).
- Integrated in the engine (single-row decode and verify), opt-in `BESPOKE_CPU_TIER=<dir>`, cap `BESPOKE_CPU_CAP`
  (default 1), stats `BESPOKE_CPU_STATS=1` (cuda L-046). Plain decode +6–10 %; **in serving it doesn't pay yet and
  it costs KL** (0.0784 → 0.0856 on 4 reference cases).
- Diagnosis: ~0.003 KL from int8 activations in the CPU kernel, ~0.0044 from the rounding-only (RTN) Q4L weights,
  which lose to EXL3's full-Hessian encoding in output terms. Also RAM: 51 GB pinned EXL3 + 38 GB Q4L swaps.
- **Current step:** finding an encoder whose CPU-tier experts don't raise KL (quality first). KL (4 reference cases,
  decode path, CPU tier on layers 0–11 only, cap 1): no tier 0.0784 (top-1 0.9285); RTN 0.0877; GPTQ pooled Hessian 1 %
  damping 0.0907; 10 % 0.0829; per-expert scaled correlation 0.0874; **30 % damping 0.0799 (top-1 0.9292) — first
  near-neutral result** (quant LOG L-003 addenda). Still running at handoff: `scratch/kl_chain2.sh` on VENE is encoding
  100 % damping (`cpu-tier/v0g100`) then runs its KL; result appended to `scratch/kl-chain2.out` (ends "done", ~13:55
  VENE time). The chain uses the GPU at the end, so the Bespoke server on VENE stays stopped until "done".

## 7. Concrete next plans (in order)

1. Read `scratch/kl-chain2.out` (100 % damping). Take the best damping (30 % so far) and encode **all 48 layers** of
   the 40 % tier with it (`bespoke-quant encode-q4l --gptq --damp 0.3 --stats /mnt/barbara/bespoke/stats/calib-v0h
   --out /mnt/barbara/bespoke/cpu-tier/v0g30-full`, ~235 s/layer ≈ 3 h, CPU only), then KL with the full tier vs 0.0784.
2. Close the remaining KL gap: better activation precision in the CPU kernel (Hadamard-rotated int8 or int16
   activations; `BESPOKE_CPU_REF=1` measures the f32 ceiling).
3. RAM: stop pinning CPU-tier experts in the EXL3 store (ExpertStore::build skips them) so the tier fits beside it; then
   serving A/B (W1 2 cases × 1,000 tokens, `BESPOKE_CPU_TIER`, cap 1). Previous serving runs were hurt by swapping.
4. If the CPU tier wins in serving at ~neutral KL: default on, log, full W1–W4 + depth sweep.
5. Cherry MVP gaps (docs/MVP.md "Cherry"): **q8 KV first**, then verification, Vulkan prompt cache. Independent of VENE.
6. WORKPLAN 2.4 host-free round loop; prefill at depth (fuse Hadamard rotations into GEMMs, faster attention; cuda L-042).
7. Quant kit remainder (3.3 HF calibration corpus builder, 3.6 allocator, 3.7 bundles, 3.8 drafter quant); sequence
   Phase P (platform) against speed work.

8. **Scope added by the owner (2026-11-08, DESIGN §1a, WORKPLAN Phase P):** Bespoke = feature-complete shared
   backend (APIs, caching, grammar, metrics, oracle, quant kit, **own Strata-parity web UI**) + a modular per-machine
   inference core + a growing knowledge base (`docs/kb/`) so new engines reuse past research and code. Not started;
   sequence it against the speed work and record the order in WORKPLAN.

## 8. Open items for the owner (also in STATUS)

- Click through the Strata app once: load "bespoke-flashnext" (added `strata-bespoke-flashnext.json` + Control profile
  `bespoke-test` in the Strata repo — additive).

## 9. Machine state right now

- **Current track (owner, 2026-11-08): VENE speed in the old engine, autonomously, until Strata +20 % on every row.**
  Done this session: decode round breakdown (graph-level nsys; verify ~32 ms of a ~38 ms round; EXL3 GEMV decode-bound
  under the 280 W cap), CPU tier rejected on VENE, k × min-p sweep (noise), prefill warp rotations −4.8 % (L-048),
  undisturbed prefill timing (`BESPOKE_PF_TIME=total`: 4k ~1,330 t/s, 8k ~1,500 t/s), two prefill ideas rejected
  (L-050). **Next: WORKPLAN 2.19 prefill attention kernel** (analysis there). Decode +20 % with the pinned quant looks
  out of reach — owner decision recorded in STATUS.
- Tools: `gpu-spec-eval` (`BESPOKE_PROF=ev` phases, `BESPOKE_CUPROF=1` capture of the spec loop), `BESPOKE_CUPROF_PREFILL=N`
  (capture one prefill), `BESPOKE_PF_TIME=total`, `BESPOKE_LAUNCH_TIME=1`; nsys at /usr/local/bin/nsys (use
  `--cuda-graph-trace=graph`; node tracing inflates graph launches); traces in /mnt/barbara/bespoke/prof.
  Identity check: `gpu-forward --prefill --cases code_4097,agent_code_513 --out DIR` + `cmp` against
  /mnt/barbara/bespoke/prof/rot0 (reference outputs of the current code).
- **VENE:** idle; Bespoke server stopped; Strata inactive; GPU free for the agent. **cherry:** nothing running.
- Uncommitted changes: none.

_Last updated: 2026-11-08 ~23:30._
