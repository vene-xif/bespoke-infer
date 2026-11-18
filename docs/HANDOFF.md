# HANDOFF — read this first

For the next agent picking up Bespoke. Kept current by the agent working on it (last update at the bottom). If
something here disagrees with `docs/WORKPLAN.md` / `docs/WORKLOG.md`, the newer entry wins; say so in the log.

## 1. What Bespoke is, in one paragraph

A model-optimization factory for the owner's homelab. The active track is **Bespoke-Infer**, a from-scratch Rust +
CUDA inference engine for **Qwen3.8 Flash Next** (48 layers: 36 Gated DeltaNet + 12 attention, 512 experts top-10 +
shared expert, hyper-connections with 4 streams, MTP draft head, n-gram/PLE table) on **VENE** (RTX 3090 24 GB,
i5-12400F 6P/12T AVX2+VNNI, 128 GB DDR4-3200, PCIe 4.0), running the **unsloth UD-IQ3_XXS GGUF** in our own kernels.
Goal (owner, 2026-11-16): **parity with Strata (the owner's other engine) on the same quant, then a stable +10 %, on
decode, prefill and both at depth (32k-200k)**, quality first. Scope: the VENE engine only — cherry is built by a
different agent, Bespoke-Harness is out of scope, the web UI comes after the core work. Read `CLAUDE.md`,
`bespoke-infer/CLAUDE.md`, `docs/DESIGN.md` (its top box lists the current decisions) for principles.

## 2. Documents (in reading order)

| File | What it holds |
|---|---|
| `docs/HANDOFF.md` | this file: current activity, why, next steps, state of machines |
| `docs/WORKPLAN.md` | the plan since 2026-11-16 (tracks M / A / B / C), step status `[ ] [~] [x] [-]`; the old plan: `docs/archive/WORKPLAN-2026-11-16.md` |
| `docs/WORKLOG.md` | one entry per finished step: done / measured (with reproduce commands) / learned / next |
| `docs/STATUS.md` | owner-facing summary and requests to the owner |
| `docs/MVP.md` | MVP serving scope, client audit (Pi, OpenAI SDK), compatibility table (its cherry part: other agent) |
| `docs/research/2026-11-08-plan-so-far.md` | design decisions pinned with the owner (prefetch, drafter, quant kit, tiers, calibration) |
| `docs/research/2026-11-07-quant-prefetch-kv-roundup.md` | literature research behind those decisions |
| `bespoke-infer/*/LOG.md` | technical L-numbered entries per module: VENE engine `cores/vene-flashnext-cuda/engine/LOG.md` (L-001..L-167), `sdk/serve/LOG.md` (L-001..L-010), `crates/{cpu,exl3,model,oracle,quant,vulkan}/LOG.md` |

## 3. Owner's rules (must follow)

- Work autonomously; don't ask. Escalate only for money, accounts, publishing. Report via `docs/STATUS.md`.
- **Plan before doing; after every finished step append a handoff-grade WORKLOG entry**; keep this file updated.
- Every optimization is an opt-in/ledger toggle with measured speed / memory / quality. Quality first.
- VENE: never two bespoke GPU engine processes at once (each pins ~51 GB); no sudo-wrapped engine runs; never put
  the sudo password anywhere; don't change mounts/system config; may stop strata.service / llama-swap / ollama; don't
  bulk-delete shared /tmp. Scratch: `/mnt/chonker/bespoke-data/scratch/` (ntfs-3g, slow) and `/mnt/barbara/bespoke/`
  (native btrfs NVMe, fast, ~1.3 TB free on 2026-11-14).
- **Never `pkill -f` / `pgrep -f` / raw `/proc` loops with a pattern that appears in your own command line** (it has
  killed the agent's own shell three times). Use `scratch/kill_matching.sh GLOB` on VENE (skips itself and its
  caller), or script files on cherry.
- **Model fixed: unsloth UD-IQ3_XXS GGUF** (owner, 2026-11-16: no quant decisions for the foreseeable future).
- KV is q8 (Strata's kv_q8 format) at 256k native RoPE since 2026-11-14 (owner); Strata's comparison configs match
  (`--kv int8 --max-context 262144`). The n-gram table stays lossless and on disk (≤ 500 MiB hot set in memory).
  The target is sampled as the benchmarks run it (temperature 1.0), never greedy; drafts may be argmax like Strata's.
- Other sessions: the cherry agent works in its own clone (`/home/vene/sagework/Bespoke`, merged into main when it
  hands work over); VENE sessions build in their own worktrees. Stage only your own paths (`git add <files>`); check
  `pgrep -x vene-flashnext-` and take the GPU lock before any GPU run.
- **Copy Strata's whole mechanism, not one knob of it (owner, 2026-11-16).** A Strata setting with the same name in our
  engine is not Strata's method: its parts depend on each other (the miss split relies on its cache adaptation and its
  draft policy). Before calling a Strata method slower for us, port what it rests on. Ours may differ or be better —
  but theirs demonstrably works, so "theirs is slower here" is a sign we copied it wrong.
- GPU lock: every GPU run on VENE (benches, engines, nsys, CUDA builds) under `flock /mnt/barbara/bespoke/gpu.lock` —
  other sessions run on VENE too.

## 4. Machines, repo, build, run

- Canonical git: VENE `/mnt/chonker/projects/bespoke` (push from cherry with `git push -q origin main`; the VENE
  checkout updates in place — commit `Cargo.lock` with dependency changes or the push is rejected). Working copy on
  cherry: `/home/vene/Projects/Bespoke`. Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Layout (since step 0, 2026-11-09; DESIGN §1b):** `bespoke-infer/shell/` (binary `bespoke-shell`: web UI, API,
  core lifecycle), `sdk/` (serve = contract endpoint + server, sample, tokenize), `cores/vene-flashnext-cuda/` (the
  VENE engine: library `engine/` = crate `bespoke-cuda`, binary `vene-flashnext-cuda` with `serve` and all CUDA
  commands `gpu-forward`, `gpu-spec-eval`, `gpu-depth`, `gpu-stats`, `gpu-mtp-eval`, `gpu-multi-bench`,
  `gpu-selftest`, `cuda-*`, `ngram-ids`), `cores/cherry-sage-vulkan/` (cherry; other agent). The `bespoke` CLI
  (`crates/cli`) keeps oracle / reference / eval / Vulkan / text commands. `crates/{exl3,model,oracle,quant,cpu,vulkan}`
  stay as shared libraries until a second core needs them.
- Build on VENE: `cd /mnt/chonker/projects/bespoke && source ~/.cargo/env && cargo build --release -p vene-flashnext-cuda
  -p bespoke-shell` (and `-p bespoke` for eval). On cherry: `BESPOKE_SKIP_NVCC=1 cargo check -p vene-flashnext-cuda`
  type-checks CUDA code without nvcc; `cargo test -p bespoke-sdk-serve`, `-p bespoke-cpu` work locally.
- Serve on VENE: `bespoke-infer/tools/vene-shell.sh start|stop|status` — builds, starts the shell on :8095 (the
  GGUF bundle: `BESPOKE_SHELL_CONFIG=bespoke-infer/configs/shell-vene-gguf.toml`; the default `configs/shell-vene.toml`
  is the older EXL3 bundle: core `qwen3.8-flash-next` on 127.0.0.1:8096, ctx 262144 (native RoPE, q8 KV,
  KV streaming), `BESPOKE_MTP=1`, prompt-cache spill `/mnt/barbara/bespoke/pcache-q8`; engine env knobs go in the config's `env`) and loads the core
  (~1 min). Logs: `/mnt/barbara/bespoke/shell-logs/` (`shell.log`, `core-qwen3.8-flash-next.log`, `requests.jsonl`).
  `scratch/veneserve2.sh` is retired (forwards to vene-shell.sh).
- Data on VENE: **GGUF `/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-UD-IQ3_XXS-gguf/UD-IQ3_XXS`** (the bundle's
  model; Strata's copy of the same files in `.../strata-set/`); older EXL3 quants `.../Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8`
  and `...-3.68bpw_h6_ng8` (the GGUF bundle still reads its tokenizer / config from the 3.18 directory); n-gram table
  `.../flash-next-ngram-pk12` (directory name kept; holds the 4 KiB Huffman pages `ngram-pg*.bin`, 69 GB, and the hot set in
  the same coding `ngram-pg-hot.bin`, 455 MiB, cuda L-186 / L-191 — the pk12 files were deleted 2026-11-18; the bf16 original
  is `/mnt/chonker/bespoke-data/models/flash-next-ngram-bf16`, Strata's bf16 PLE GGUF `.../models/strata-ple/`); BF16 checkpoint `.../Qwen3.8-Flash-Next-bf16` (336 GB); KL references
  `/mnt/chonker/bespoke-data/refs/flash-next/` (reference logits, corpus, vocab); calibration text
  `scratch/calib-v0.txt`; statistics `/mnt/barbara/bespoke/stats/calib-v0` (diag) and `calib-v0h` (+ pooled
  per-layer Hessians); CPU-tier encodings `/mnt/barbara/bespoke/cpu-tier/v0` (RTN 40 %), `v1` (RTN 60 %), `v0g` (GPTQ,
  in progress).
- Benchmarks: owner's harness `vene:/mnt/chonker/projects/backends-ab` (`bench_ab.py` needs
  `PYTHONPATH=scratch/xolotl/tools`; W1 = `--limit 5000 --bias --warm`); `bespoke-infer/tools/depth_sweep.py`
  (manifest `scratch/inputs/depth-sweep.json`); `tools/serve_matrix.py` (32-check API matrix); KL:
  `vene-flashnext-cuda gpu-forward --cases ... --out DIR` (shell stopped first) then `bespoke eval kl --reference refs/flash-next/reference
  --candidate DIR --inputs refs/flash-next/corpus/all-cases.json --vocab refs/flash-next/vocab.json`.
- Strata baseline for parity (since 2026-11-15): `sim/sds.sh` with `parity/wrap/strata-ud3xxs.json` (same UD-IQ3_XXS
  quant, `--kv int8 --max-context 262144`, its parity flags); `strata-dtime-ud3xxs.json` adds decode timing and the
  verify profiler. Older: official-model config `cd /mnt/chonker/projects/strata && .venv/bin/python -m serve.server
  --engine strata --config strata-gsq-iq3s-512k-plebf16-kvfp16-cc40.json --port 8642 --no-api-key` (~1.5–3 min to load; one cold start through ntfs-3g once took ~13 min).
  That is the owner's own 512k / fp16 server config; parity and profiling runs use the wrapper configs
  `/mnt/barbara/bespoke/parity/wrap/strata-nsys.json`, `strata-nsys-node.json`, `strata-vprof.json`, at `--kv int8
  --max-context 262144` without rope scaling since 2026-11-14 (`.bak-1114` = the previous 512k versions).

- **Launching any server (generic):** `bespoke-infer/tools/bespoke-serve.sh <config>` with plain `KEY=value` configs in
  `bespoke-infer/configs/` (env vars override the file). Generic settings: `BESPOKE_ENGINE` (vulkan|cuda),
  `BESPOKE_MODEL`, `BESPOKE_NAME`, `BESPOKE_HOST`, `BESPOKE_PORT`, `BESPOKE_CTX` (default 65536),
  `BESPOKE_MAX_TOKENS` (default 65536 — the owner considers small reply limits nonsense; the CLI default is 65536 too,
  clamped to the context left), `BESPOKE_THINKING`, `BESPOKE_EXPERT_VRAM_GB` / `BESPOKE_EXPERT_COUNTS` (vulkan),
  `BESPOKE_NGRAM` (cuda). Owner's rule: launcher settings must be generic inference config, never model-specific names;
  the web UI will become the primary interface later, but the text/terminal config must make sense on its own.
- **Cherry:** built by a different agent (own clone `/home/vene/sagework/Bespoke`); not this plan. If you ever touch
  it: cherry has only 31 GB RAM and the owner runs their own apps there — never start a second engine process.

## 5. Where things stand (numbers, 2026-11-16, GGUF bundle `configs/shell-vene-gguf.toml`)

**Current state after Q1–Q3 + the S pass (2026-11-16, branch `wip/vene-plan`, WORKLOG "S · Current-state pass"):**

| Point | Ours | Strata | Gap |
|---|---|---|---|
| dec8k ms/token (4–5 seeds) | 11.12 ± 0.17 | 10.33 ± 0.13 | +7.6 % |
| dec32k ms/token | 12.42 ± 0.43 | 10.68 ± 0.13 | +16 % |
| pf8k / pf32k tok/s | 2,366 / 2,401 | 2,506 / 2,744 | −6 / −12 % |
| pf64k / pf128k tok/s (1 run) | 2,303 / 2,218 | 2,789 / 2,555 | −17 / −13 % |
| dec64k / dec128k ms/token (2–3 runs, noisy) | ~12.3 / ~13.0 | ~11.3 / ~11.9 | ~+9 % |
| 200k | prefill OOM (C1, partly fixed) | 2,418 tok/s, ~12.0 ms | — |
| tokens per round (greedy, identical text) | 2.49 / 2.49 / 2.15 | 2.35 / 2.14 / 2.03 | ours better |
| peak VRAM | ~24.2 GB | 23.4 GB | |

Decode gap = per-round cost (staging, experts, routing, dense; see WORKLOG S5); the drafter is better than Strata's.
**2026-11-16 night:** decode work in progress — see WORKLOG "Decode gap map and next step": the expert GEMVs are ~2x
slower per expert than Strata's (next: port its native_gu_swiglu / native_down_multi and compare); benchmark decode
changes with `sim/dbench.sh` (deterministic greedy gpu-spec-eval, arms interleaved; served A/Bs are ±1 ms noisy).
The older numbers below predate Q1–Q3 and the S pass.

- Main model: unsloth UD-IQ3_XXS GGUF in our core (Phase G). Bundle: CPU tier cap 2 on 5 pinned workers (2,4,6,8,10),
  MTP, KV q8 (stored; streamed, 32k cells resident), n-gram table pk12 (**lossless; on disk** — only a ≤500 MiB hot set
  in memory, BESPOKE_NG_HOT_MIB, L-161).
- **Matched vs Strata (same quant, seeds, points; sim/ds.sh + sim/sds.sh, sim/pfs.sh):** decode ~12.2 ms/token (~82 t/s)
  vs Strata 10.65 (~94), **~13 % behind**; pf8k ~2,350-2,440 vs 2,520; pf32k ~2,480-2,560 vs 2,817; turn512 ~620-650
  vs ~676 (Strata's turn512 prefills ~1,030 tokens, ours ~520 — not like for like). Not at parity on either.
- Prefill KL (4 cases, sim/pfab.sh) 0.149291 (f16 KV path) / 0.151767 with the q8 store's int8 attention (L-154).
  21-case decode KL (no CPU tier) 0.1334.
- Served runs swing ±5 % (machine shared with the owner's desktop and other sessions; load average ~9 at times):
  interleave A/Bs, ≥ 2-3 reps, discard the first run after a build.

## 6. What I'm doing right now, and why

**Planning session with the owner (2026-11-16), paused for usage — nothing is being executed.** The owner rewrote the
plan with me (`docs/WORKPLAN.md`, read it top to bottom) and **explicitly wants to keep discussing before execution
starts** — open the next session by resuming the discussion, not by running Q1. Topics already settled and written down:
scope (VENE engine only), execution order (Q1 tool-call grammar → S current-state pass → decode plan A → MTP parking
B5 → rest of A / B / C → D after parity + 10 %), the concrete decode plan (A0 / A1 / A5 / A6), the concrete prefill
plan (B1-B8, from a code comparison with Strata), the S pass (inputs, tooling, depth sweep 32k-200k, drafter on
identical text, step maps, 200k OOM reproduction), and the post-parity track D (per-layer KV autoquant + KVarN, vision
with two designs). Last open thread: the owner asked about Strata's image generation (answered: serve/images.py,
sd-cli + Qwen-Image-2.1-Turbo, a side feature) and added the HyperQwen-style second vision design (D4). Then (same day, later session) the vision design was researched
and written as WORKPLAN "D4 · Vision plan" (V0-V9): HyperQwen's tower offload read from source, all model / Strata /
engine facts verified; one merged design (own streamed BF16 tower, encode in borrowed VRAM, nothing held between
images). Still after parity + 10 %.

Key facts from the session: L-136 already showed draft statistics are text-dependent and Q8_0 MTP weights changed
nothing — prove a drafter gap on identical text (S4 / A1.1) before porting Strata's MTP; Strata parks its MTP experts
during prefill ("prompt room"); Strata's prefill keeps routing on the GPU (ours syncs to the host 48× per pass);
Strata re-reads its own reply on follow-up turns (we keep decode state — an advantage); Strata's vision encoder is an
on-demand llama.cpp process with 2 GiB borrowed from its expert cache.

## 7. Concrete next plans

`docs/WORKPLAN.md` "Execution order" is the plan. Built and opt-in from this session (not defaults): BESPOKE_ADAPT
(L-166), BESPOKE_SPEC_STRATA (L-167), BESPOKE_PCIE_FRAC (L-165). Known bug: CUDA OOM on the next prefill when the CPU
cap > 2 (A4).

## 8. Open items for the owner (also in STATUS)

- Out of scope (owner 2026-11-16): cherry (another agent builds it), Bespoke-Harness, quant choice; web UI later.
- Other sessions: a forked session did the dense GEMM work (hg5 / hg7, L-162 / L-164); session [5a6994] does read-only
  studies (docs/strata-study, docs/quant-study). A session on cherry (cherry-sage-vulkan) commits with a broad `git add`
  (swept files into d0a343e, b964fe0) — stage only your own paths.
- One unexplained CUDA OOM in a served decode run on 2026-11-15 ~23:5x (not reproduced; the serving VRAM margin is thin).

## 9. Machine state right now

- **VENE:** nothing of ours running; Strata inactive. The shared checkout /mnt/chonker/projects/bespoke is main (clean);
  my worktree /mnt/chonker/projects/bespoke-ef42a0 (detached, own target/) is where I build — ds.sh / pfs.sh take
  `R=<tree>`. Push refuses while the shared checkout is dirty (updateInstead); then push a side branch or
  `git merge --ff-only` from the worktree commit inside the shared checkout. Untracked, not ours:
  `bespoke-infer/configs/shell-vene-a8.toml`, `docs/bw1-p1.jsonl`. Never `pkill -f` / `pgrep -f` with a pattern from
  your own command line, nor `pkill -x b6` (other sessions' benches).
- Data: `/mnt/barbara/bespoke/ngstat/` = hot-set training texts + hot-ids.u32. Cleanup 2026-11-18: experiment outputs
  (sim dumps, cpu-tier packs, prof captures, chonker runs / prof / scratch outputs), the Q8 / pk12 / duplicate bf16 n-gram
  tables and the EXL3 5.05 bpw quant deleted; sim/ keeps only the harness scripts, its .cu tests, cpubench/ and the
  three inputs (depth-inputs.json, deep-cases.json, deep200k.txt).
- Scripts (`/mnt/barbara/bespoke/sim/`): pfs.sh (served prefill points), ds.sh (served decode, SEED=), sds.sh (Strata,
  same protocol; CFG= wrapper config), pfab.sh (4-case prefill KL A/B + byte compare), fng.sh + fresh.py (fresh-prompt
  prefill, table evicted), ngcold.sh, g1kl.sh / g1kl2.sh (21-case KL), tasksab.sh / capab.sh / splitab.sh (the L-163 /
  L-165 A/Bs), catprof.py / catpf.py (also in bespoke-infer/tools). EXTRA="K=V" replaces bundle keys. Engine stats:
  BESPOKE_STAGE_STATS (hits / misses / staged per round), BESPOKE_CPU_STATS + BESPOKE_POOL_STATS (CPU tier per post and
  per participant), BESPOKE_CPU_PHASES. CPU bench: `target/release/cpu_gguf_bench`.
- nsys configs: `/mnt/barbara/bespoke/prof/gguf-nsys.toml` (graph), `gguf-nsys-node.toml` (node). Strata configs in
  `/mnt/barbara/bespoke/parity/wrap/` (strata-ud3xxs.json; strata-dtime-ud3xxs.json = decode timing + verify profile).
- **cherry:** nothing of ours running. /tmp is a 16 GB tmpfs. Docs worktree: /home/vene/Projects/Bespoke-wt.

_Last updated: 2026-11-16 late (planning session with the owner, paused; L-160..L-167)._
