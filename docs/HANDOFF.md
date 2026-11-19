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

## 5. Where things stand (2026-11-19, gate g14, LOG L-223)

| Point | Strata | Ours | Gap |
|---|---|---|---|
| Prefill 8k / 32k / 128k / 256k tok/s | 2,006 / 2,547 / 2,428 / 2,246 | 2,675 / 2,973 / 2,797 / 2,607 | **+33 / +17 / +15 / +16 %** |
| Decode sampled ms/token 8k / 32k / 128k / 256k | 10.71 / 10.40 / 11.46 / 12.49 | 10.50 / 10.77 / 12.74 / 12.40 | +2.0 / −3.4 / −10.1 / +0.8 % |
| Decode greedy ms/token | 9.24 / 9.90 / 11.14 / 10.80 | 10.10 / 10.78 / 11.55 / 12.54 | −8.5 / −8.1 / −3.5 / −13.9 % |

(Gap = how much faster ours is; negative = behind.)
Prefill is done for now (owner). Decode is the open target: per-round / per-row verify cost (CPU-tier wait, PCIe
staging, kernels) — the drafter itself is at parity or better.

**Draft-policy calibration (2026-11-19, LOG L-224..L-229): finished, today's default stays.** Sampled drafts beat
argmax drafts; content (code vs prose) matters far more than depth; top-32 vs full-softmax confidence is a wash; miss
split cap 2 is best; DMA vs copy staging ±2 %. The replay's best policy (K 7, cut 0.96 / 0.98) raced at +0.2 % (CI ±2.8 %)
— the replay under-priced wide windows (real windows cost 10-30 % more than fixed-width curves). Re-run log + race
after per-row verify cost drops. Tooling: tools/calib_{inputs,run,replay,cost}.py, sim/calib.sh, sim/gate2.sh;
deterministic same-text arms: BESPOKE_NO_REUSE=1 + request field `bespoke_ab_arm` (L-226/L-227).

## 6. What I'm doing right now, and why

**Owner (2026-11-19): implement `docs/plans/neon-improvements.md` (audit, ranked #1-#20), correctness bugs first.**
Its numbers are unverified static estimates; residency-changing items are NOT byte-identical (expert residency
decides CPU-tier vs GPU numerics, L-226) → KL gate + served A/B.

- Done (main, commit after L-229): #20 YaRN fix in qsa_index2 / qsa_index2_r (identical with YaRN off, latent bug);
  #6.1 trim pool before the prefill-end chunk restore (BESPOKE_PF_TRIM=0: old); #6.2 regrow the elastic pool after a
  decode-time KV growth (BESPOKE_KV_REGROW=0: old). Served greedy A/B neutral within noise, kept (L-230).
- Rejected: #11.1 (skip the early flush in mtp_run) — crashed; the early flush protects the staging slots the draft
  reuses (L-231, reverted). Lesson: audit items are static reading; check each claim against the LOG and run it.
- #1 decode kernels (L-232): ported from neon/opts, byte-identical; drafted bundle no faster, regressions reverted;
  IQ2_S guq still +3.8 % — bisect next. Tools sim/dfab.sh, sim/ncutd.sh, dabl.sh BIN=; binaries in /mnt/barbara/bespoke/bin.
- #2.1 QSA_G adopted in the bundle (L-233, byte-identical, −1.9 % mean at 128k / 256k); refined #1 kernels ≈ −1 % served.
- Nothing running on VENE after the L-233 runs; next: #2.2 qsa_select rewrite, IQ2_S bisect, Batch A.
- A draft implementation of much of the audit sits on branch `neon/opts` (worktree `/home/vene/Projects/Bespoke-neon`,
  4 commits on top of L-228 by another agent, unmeasured, no LOG entries): proof suite tools/neon_prove.cpp, CPU tier
  overhaul (#3), VRAM + host (#6, #11), GGUF decode kernels (#1, #10 parts, #20 parts). Treat as drafts: port item by
  item into main with a toggle, gate, measure — do not merge wholesale.
- Known issue: a cold first 256k request right after short ones ran out of VRAM mid-prefill (elastic pool granted
  after the KV growth, then a prefill pass's 320 MB buffer; sim/depth/calib-race1-oom). Progressive depths work.

## 7. Concrete next plans

1. Finish the correctness items (#6 A/B result → keep / revert; #6.3 is the opt-in strata policy only).
2. Batch A of the audit (byte-identical decode wins: #11 host, #5 graph hygiene, #8 mtp_kv_rows, #1A/1C, #2), each
   toggle + gate + measure; use neon/opts as reference code.
3. Batch B (#3 CPU tier, then re-test miss share > cap 2; #7 GDN; #4 HC; ...), then re-run the draft calibration.

## 8. Open items for the owner (also in STATUS)

- Out of scope (owner 2026-11-16): cherry (another agent builds it), Bespoke-Harness, quant choice; web UI later.
- VENE now runs headless (2026-11-19); the strata user service auto-starts at boot — stop it before GPU runs.
- `docs/WORKPLAN.md` has an uncommitted edit and `docs/plans/neon-improvements.md` is untracked (another session's) —
  not staged by me.

## 9. Machine state right now

- **VENE:** build/bench worktree `/mnt/barbara/bespoke/wt-plan` (branch wip/vene-plan): push main from cherry, then
  `git -c user.email=kszmit24@gmail.com merge main` there; build `cargo build --release -p vene-flashnext-cuda -p
  bespoke-shell` under `flock /mnt/barbara/bespoke/gpu.lock` (`source ~/.cargo/env` first). Served A/Bs:
  `sim/dabl.sh TAG "arm:VAR=v,..."` (POINTS, SEEDS, MODE), results `sim/abres.py`; calibration `sim/calib.sh`;
  Strata head-to-head `sim/gate.sh` / `sim/gate2.sh` (candidate config). Never `pgrep -f`/`pkill -f` with a pattern
  from your own command line (killed my ssh twice on 2026-11-19).
- **cherry:** nothing of ours running. Worktrees: /home/vene/Projects/Bespoke-neon (neon/opts), Bespoke-wt (docs).

_Last updated: 2026-11-20 (L-233: QSA_G in the bundle; refined #1 kernels kept)._
