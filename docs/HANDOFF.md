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
| `docs/MVP.md` | MVP serving scope, client audit (Pi, OpenAI SDK, owner's harness), compatibility table |
| `docs/research/2026-11-08-plan-so-far.md` | design decisions pinned with the owner (prefetch, drafter, quant kit, tiers, calibration) |
| `docs/research/2026-11-07-quant-prefetch-kv-roundup.md` | literature research behind those decisions |
| `bespoke-infer/*/LOG.md` | technical L-numbered entries per module: VENE engine `cores/vene-flashnext-cuda/engine/LOG.md` (L-001..L-115), `sdk/serve/LOG.md` (L-001..L-010), `crates/{cpu,exl3,model,oracle,quant,vulkan}/LOG.md` |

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
- exllamav3 may be built and used. Quant tooling must be a reusable kit (`bespoke-quant`), not one-off scripts.
- KV is q8 (Strata's kv_q8 format) at 256k native RoPE since 2026-11-14 (owner); Strata's comparison configs match
  (`--kv int8 --max-context 262144`). Working quant 3.18 bpw; 3.68 is the measured sweet spot (Q.4 decides).
- A secondary agent session may share this working copy: stage only your own paths (`git add <files>`), never
  `git add bespoke-infer`; check `pgrep -x vene-flashnext-` before any GPU run.

## 4. Machines, repo, build, run

- Canonical git: VENE `/mnt/chonker/projects/bespoke` (push from cherry with `git push -q origin main`; the VENE
  checkout updates in place — commit `Cargo.lock` with dependency changes or the push is rejected). Working copy on
  cherry: `/home/vene/Projects/Bespoke`. Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Layout (since step 0, 2026-11-09; DESIGN §1b):** `bespoke-infer/shell/` (binary `bespoke-shell`: web UI, API,
  core lifecycle), `sdk/` (serve = contract endpoint + server, sample, tokenize), `cores/vene-flashnext-cuda/` (the
  VENE engine: library `engine/` = crate `bespoke-cuda`, binary `vene-flashnext-cuda` with `serve` and all CUDA
  commands `gpu-forward`, `gpu-spec-eval`, `gpu-depth`, `gpu-stats`, `gpu-mtp-eval`, `gpu-multi-bench`,
  `gpu-selftest`, `cuda-*`), `cores/skeleton-qwen35-vulkan/` (cherry). The `bespoke` CLI
  (`crates/cli`) keeps oracle / reference / eval / Vulkan / text commands. `crates/{exl3,model,oracle,quant,cpu,vulkan}`
  stay as shared libraries until a second core needs them.
- Build on VENE: `cd /mnt/chonker/projects/bespoke && source ~/.cargo/env && cargo build --release -p vene-flashnext-cuda
  -p bespoke-shell` (and `-p bespoke` for eval). On cherry: `BESPOKE_SKIP_NVCC=1 cargo check -p vene-flashnext-cuda`
  type-checks CUDA code without nvcc; `cargo test -p bespoke-sdk-serve`, `-p bespoke-cpu` work locally.
- Serve on VENE: `bespoke-infer/tools/vene-shell.sh start|stop|status` — builds, starts the shell on :8095 (config
  `bespoke-infer/configs/shell-vene.toml`: core `qwen3.8-flash-next` on 127.0.0.1:8096, ctx 262144 (native RoPE, q8 KV,
  KV streaming), `BESPOKE_MTP=1`, prompt-cache spill `/mnt/barbara/bespoke/pcache-q8`; engine env knobs go in the config's `env`) and loads the core
  (~1 min). Logs: `/mnt/barbara/bespoke/shell-logs/` (`shell.log`, `core-qwen3.8-flash-next.log`, `requests.jsonl`).
  `scratch/veneserve2.sh` is retired (forwards to vene-shell.sh).
- Data on VENE: EXL3 quant `/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8` (working quant since
  2026-11-11; the previous `...-3.68bpw_h6_ng8` is beside it, shell config `configs/shell-vene-368.toml`); n-gram table
  `.../flash-next-ngram-pk12` (lossless pk12, 78 GB / 73 GiB; the bf16 original `.../flash-next-ngram-bf16` stays as reference); BF16 checkpoint `.../Qwen3.8-Flash-Next-bf16` (336 GB); KL references
  `/mnt/chonker/bespoke-data/refs/flash-next/` (reference logits, corpus, vocab); calibration text
  `scratch/calib-v0.txt`; statistics `/mnt/barbara/bespoke/stats/calib-v0` (diag) and `calib-v0h` (+ pooled
  per-layer Hessians); CPU-tier encodings `/mnt/barbara/bespoke/cpu-tier/v0` (RTN 40 %), `v1` (RTN 60 %), `v0g` (GPTQ,
  in progress).
- Benchmarks: owner's harness `vene:/mnt/chonker/projects/backends-ab` (`bench_ab.py` needs
  `PYTHONPATH=scratch/xolotl/tools`; W1 = `--limit 5000 --bias --warm`); `bespoke-infer/tools/depth_sweep.py`
  (manifest `scratch/inputs/depth-sweep.json`); `tools/serve_matrix.py` (32-check API matrix); KL:
  `vene-flashnext-cuda gpu-forward --cases ... --out DIR` (shell stopped first) then `bespoke eval kl --reference refs/flash-next/reference
  --candidate DIR --inputs refs/flash-next/corpus/all-cases.json --vocab refs/flash-next/vocab.json`.
- Strata baseline: official-model config `cd /mnt/chonker/projects/strata && .venv/bin/python -m serve.server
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
- **Cherry (Sage A1.5, Vulkan, RX 6900 XT 16 GB, 31 GB RAM):** `bespoke-infer/tools/bespoke-serve.sh cherry-sage.conf`
  (`tools/sage-serve.sh` is a shortcut). ~5 min silent load; OpenAI API on 8091. **The Vulkan engine keeps the KV cache
  in f32** (q8 KV is an MVP item, see docs/MVP.md "Cherry"), so the config is at ctx 65536 / expert VRAM 10 GiB; 262k
  does not fit yet (a test ran cherry out of RAM). **Cherry has only 31 GB RAM and the owner runs their own servers and
  apps there: always check for a running bespoke process first and never start a second one** (one start of a second
  copy got the owner's Claude app OOM-killed on 2026-11-08). VENE and cherry work don't conflict.

## 5. Where things stand (numbers, 2026-11-14)

- **MVP serving on VENE: done** (OpenAI API, thinking dialects, llguidance constrained decoding, multi-conversation
  prompt cache, llama.cpp endpoints; the Strata-app bridge was removed 2026-11-14). **Cherry MVP: not done** (docs/MVP.md
  "Cherry": q8 KV first — Vulkan KV is f32 —, verification, Vulkan prompt cache, web UI).
- Serving config: 256k ctx, native RoPE, q8 KV with KV streaming (32k cells resident per attention layer, full KV in
  pinned RAM), MTP k=4 with confidence cut 0.70, n-gram table pk12.
- Prefill at depth ≈ Strata (ahead at 32k, ~0.95× at 64k). Sampled decode through the shell (sim/ks.sh, 3.18):
  8k 13.1–13.8 ms/token, 32k 14.0–14.8 (pk12, warm runs; Strata 12.8 at 8k measured at the old 512k/fp16 config —
  recompare).
  Greedy kd.sh: ~40 ms per verify round (8k and 32k).
- Decode gap analysis: WORKPLAN Phase D / D.S (per-round fixed cost: ~2,340 kernels and ~550 D2D copies per round, not GEMV bandwidth).
- KL vs BF16, all 21 cases (decode / prefill): 3.18 0.166 / 0.158, 3.68 0.088 / 0.086, 5.05 0.052 / 0.051.

## 6. What I'm doing right now, and why

**Owner, 2026-11-14 late: VENE GPU released; work the WORKPLAN queue autonomously, VENE only (cherry Phase C / S
deferred); close finished WORKPLAN boxes as they land; keep HANDOFF current at every step.**

Status of the D.S queue (all exact; each behind an env switch with the old path one flag away):
- **W0f GDN rows — DONE, default on** (L-116: KL identical, fingerprints identical, −0.3 … −0.8 ms per round).
- **Built, gate running** (`/mnt/barbara/bespoke/sim/b1gate.sh` → `sim/b1gate-1114.log`, build f93eab9; arms isolate
  each change; fingerprints must equal the base arm, identical prefix 384/384 everywhere):
  - W11 G1 GDN verify without state writes + commit kernel (d0220c5; opt-in `BESPOKE_GDN_COMMIT=1`, needs rows);
  - W10 M1 compacted MoE phase 1 (1a46b8d; `BESPOKE_P1_COMPACT=0` off, `BESPOKE_P1_MAX` default 8);
  - W10 M3.1 records straight into route_all / rec_all (07dcca2; `BESPOKE_REC_DIRECT=0` off);
  - W11 G2.2 merged in_proj_ab GEMV (88a8d2f; `BESPOKE_GDN_AB=0` off) and G2.1 merged qkv / z launch (d5cffbd;
    `BESPOKE_GDN_QZ=0` off; both used by the G1 verify, AB / QZ also by plain decode);
  - W10 M4 admission by relabelling staging slots (`BESPOKE_STAGE_RELABEL=0` off);
  - W10 M3.2 router + shared-expert gate as one 513-row GEMV in the verify (`BESPOKE_ROUTER_SG=0` off).
- Built after the batch started (not in its binary; gated by `/mnt/barbara/bespoke/sim/b2gate.sh`, prepared): W0e HC
  v3 kernels (opt-in `BESPOKE_HC_V3=1`, KL-gated), W0b device-side embedding gather (default on, `BESPOKE_EMB_GPU=0`
  off; fingerprint arm `emb0`), W1 4a one-sync MTP pick read (exact).
- Also built: W12 X1 rule in engine/SPEC.md; W3 calibration logging (`BESPOKE_SPEC_CALIB=file`); W13 tools
  (`gpu-nll`, `gpu-mtp-eval --from N`); W6 40.5k int4 draft head from Strata's `draft_vocab_en.bin`
  (`/mnt/barbara/bespoke/draft-head/strata-en40k-q4.bdh`) and `tools/draft_vocab.py`.

## 7. Concrete next plans (in order)

1. Read `sim/b1gate-1114.log`: per arm fingerprints / identical prefix / ms per round; flip each passing change to
   default, LOG entry each, close its WORKPLAN box; anything that fails → opt-in or reverted with the reason.
2. Gate the remaining risk of M4 under prefill chunk borrowing (W5 32k / 64k through the shell, `dmesg | grep Xid`).
3. Profile one 8k verify round (nsys node trace) after the batch: remaining copies / kernels; then W10 M2 (routing +
   descriptor build, per-kernel split first) and W11 G3 (conv fused into the verify kernel).
4. W13: `gpu-nll --case deep64k` (NLL by position, A2.1) and `gpu-mtp-eval --from 8192/32768/57344` (A1.1); then the
   drafter-attention arms (A1.2) if acceptance falls with depth.
5. W2 MTP experts resident (`BESPOKE_MTP_PIN=1` A/B), W4 prompt-lookup A/B, W6 40k head A/B (sampled ks.sh, acceptance
   + ms per token), W3 calibration from `BESPOKE_SPEC_CALIB` data, W0b + W1 4b device draft chain, W0e HC rows kernels.
6. D.4 decode vs Strata at 256k / int8 KV (W1 / W2 through the shell); owner's quant decision (STATUS).

## 8. Open items for the owner (also in STATUS)

- Quant decision (3.18 vs 3.68); release of VENE's GPU; cherry MVP route (see STATUS).

## 9. Machine state right now

- **VENE:** GPU in use by the batch gate (`sim/b1gate.sh`, kd.sh greedy runs, one engine at a time); shell / core
  stopped; Strata inactive.
  Untracked, not ours: `bespoke-infer/configs/shell-vene-a8.toml`, `docs/bw1-p1.jsonl`, `target-ab/`;
  `scratch/harness-untracked-1114/` holds the pre-commit copies of the harness docs (identical to 764eb71).
  Installed binaries: f93eab9 (built 2026-11-14 for the batch gate; later commits are docs / defaults).
- Scripts: `/mnt/barbara/bespoke/sim/` (kd.sh greedy fingerprints + ms/round, arms may set `NGRAM=dir`; ks.sh sampled
  through the shell; q4.sh KL all cases; q8g.sh q8 gates).
- **cherry:** nothing running.

_Last updated: 2026-11-14 late (GPU released; W0f done; batch gate G1 / M1 / M3 / G2 / M4 running)._
