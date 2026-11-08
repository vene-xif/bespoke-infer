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

- **Cherry track (Sage A1.5, Vulkan, RX 6900 XT)** — paused, but runnable:
  `cargo build --release -p bespoke --features vulkan` then
  `./target/release/bespoke vk-serve --model /mnt/off/30-work/2026-11_bespoke-data/models/Sage-A1.5-exl3-4.0bpw --addr 0.0.0.0:8091 --expert-counts /mnt/off/30-work/2026-11_bespoke-data/calib/sage-route-counts-calib12x192.json`
  (defaults: ctx 16384, max_tokens 4096, expert VRAM 12.25 GB; ~124 t/s decode short, 650–750 t/s prefill; serve LOG L-003/L-004).

## 5. Where things stand (numbers)

- **MVP serving: done.** OpenAI API with thinking dialects, constrained decoding (llguidance), multi-conversation
  prompt cache, llama.cpp endpoints, Strata-app parity via the Strata engine protocol (`bespoke strata-engine`).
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
- **Current step:** finding an encoder whose CPU-tier experts don't raise KL. Results so far (KL, 4 reference cases,
  decode path; CPU tier only on layers 0–11): no tier 0.0784; RTN Q4L 0.0877; GPTQ with pooled per-layer Hessian, 1 %
  damping 0.0907 (worse, although `bespoke-quant gptq-check` confirms GPTQ cuts error under its own Hessian 8× for
  gate) — the pooled Hessian misrepresents cold experts' inputs (quant LOG L-003). **Running now:** GPTQ with 10 %
  damping on L0–L11 → `/mnt/barbara/bespoke/cpu-tier/v0g10` (log `scratch/encode-v0g10.log`, started ~11:00 VENE time).
  A chain script `scratch/kl_chain.sh` (running) then encodes the per-expert scaled-correlation variant
  (`encode-q4l --gptq --scaled` → `cpu-tier/v0gs`, H_e = D_e C D_e) and appends KL for v0g10 and v0gs to
  `scratch/kl-chain.out` (ends with "done"; expected ~12:55 VENE time). Compare against: no tier 0.0784, RTN 0.0877, GPTQ 1 % 0.0907.
  Note: even RTN on 12 layers costs +0.009 KL; quality first means the CPU tier can't ship until it's ~neutral.

## 7. Concrete next plans (in order)

1. GPTQ CPU tier: encode `v0g`, KL check vs `v0` (0.0856) and no tier (0.0784). If KL still worse: Hadamard-rotated
   int8 activations or int16 activations in the CPU kernel; per-expert Hessians for warmer experts.
2. RAM: stop pinning CPU-tier experts in the EXL3 store (ExpertStore::build skips them) so a wider tier fits; then
   retest v1-width tier in serving (W1, 2 cases × 1,000 tokens, cap 1).
3. If the CPU tier wins in serving at ≤ no-tier KL: make it default, log, run full W1–W4 and the depth sweep.
4. Otherwise / in parallel: WORKPLAN 2.4 host-free round loop (device draft chain, GPU sampling, async cache
   bookkeeping) — ~2–3 ms per round.
5. Prefill at depth (Strata 1.5–1.9× ahead at 32–60k): nsys showed exl3_gemm2 1.8 s, attn_rows3 1.8 s, grouped GEMM
   1.4 s, Hadamard rotations 1.8 s per 16k prompt (cuda L-042) — fuse rotations into GEMMs, faster attention.
6. Quant kit remainder (WORKPLAN 3.3 HF calibration corpus builder, 3.6 allocator, 3.7 bundles, 3.8 drafter quant).

## 8. Open items for the owner (also in STATUS)

- Click through the Strata app once: load "bespoke-flashnext" (added `strata-bespoke-flashnext.json` + Control profile
  `bespoke-test` in the Strata repo — additive).

## 9. Machine state right now

- Bespoke HTTP server on VENE: may be stopped during GPU experiments — check `nvidia-smi` and
  `scratch/bserve.log`; restart with `veneserve2.sh start` when the GPU is free.
- Running: v0g10 encode, then `scratch/kl_chain.sh` (encode v0gs + two gpu-forward KL runs; uses the GPU). Bespoke server is STOPPED until the chain prints "done" (then `veneserve2.sh start`).

_Last updated: 2026-11-08 11:40 VENE time (encoder comparison chain running; results ~12:55 in scratch/kl-chain.out)._
