# HANDOFF — read this first

For the next agent picking up Bespoke. Kept current by the agent working on it (last update at the bottom). If
something here disagrees with `docs/WORKPLAN.md` / `docs/WORKLOG.md`, the newer entry wins; say so in the log.

> **Now (2026-11-23): Ling-3.2-air core is the first-priority track** (owner). Plan, decisions D1-D8, standing table
> and ordered P3 steps: `docs/plans/ling32-core.md`. Core `bespoke-infer/cores/vene-ling32-cuda` (LOG A-001…A-004):
> correct (KL 0.007 / 0.013 vs the quant kit harness on the same GGUF), decode 56-57 tok/s, prefill 69 tok/s. Bundle
> `/mnt/barbara/bespoke/models/Ling-3.2-air-Q4_K_M/` (BF16 embedding, softplus KDA gate D7). Build in the VENE worktree
> `/mnt/barbara/bespoke/wt-plan` (`cargo build --release -p vene-ling32-cuda`); check `tools/ling32/engine_kl.py`.
> Next: P3.1 CPU tier for misses (Q4_K / Q6_K in crates/cpu), P3.2 graphs, P3.3 prompt path.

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
| `docs/QUANT-DESIGN.md` | **quantization design log** (constraints, current design, accepted / rejected decisions) — read before any quant work |
| `docs/quant-study/10-sage-experiment-plan.md` | **Sage-first quantization experiment plan** (zero-context, step by step; start here for quant work; §13 = results and the pause / resume note) |
| `bespoke-infer/tools/quantkit/README.md` | the quant kit: modules, commands, VENE setup, validation status |
| `docs/KV-QUANT-DESIGN.md` | **KV-cache quantization design log** (same style; folds DESIGN §5.3, CARRYOVER J8 / R2-R6, WORKPLAN D1 / D2) |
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

## 5. Where things stand (2026-11-20, gate g15, LOG L-240; vs g14 L-223)

| Point | Strata (g15) | Ours (g15) | Gap (g15) | Ours (g14) |
|---|---|---|---|---|
| Prefill 8k / 32k / 128k / 256k tok/s | 1,904 / 2,596 / 2,543 / 2,344 | **2,645 / 3,052 / 2,829 / 2,834** | **+38.9 / +17.6 / +11.2 / +20.9 %** | 2,675 / 2,973 / 2,797 / 2,607 |
| Decode sampled ms/token 8k / 32k / 128k / 256k | 10.08 / 10.20 / 11.62 / 11.73 | **10.24 / 10.74 / 12.70 / 11.67** | **−1.6 / −5.1 / −8.5 / +0.5 %** | 10.50 / 10.77 / 12.74 / 12.40 |
| Decode greedy ms/token (g14 baseline; g15 dabl 128k/256k: ~10.96 / 11.44) | 9.24 / 9.90 / 11.14 / 10.80 | 10.10 / 10.78 / 11.55 / 12.54 (g14) | −8.5 / −8.1 / −3.5 / −13.9 % (g14) | — |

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

**2026-11-20 (owner, MANDATORY: run the Hy4 plan to completion autonomously, no pauses).** Hy4-Flash core
`bespoke-infer/cores/vene-hy4-cuda`, plan `docs/plans/hy4-core.md`, log `cores/vene-hy4-cuda/engine/LOG.md` (H-001..H-010),
kernel records `bespoke-infer/kernel-kb/`. Build worktree on VENE `/mnt/barbara/bespoke/wt-hy4` (rsync working files from
cherry, `cargo build --release -p vene-hy4-cuda`). Model + Engram table on `/mnt/barbara/bespoke/models/Hy4-Flash-Maya-M`.
**State (last commit f6b965c):** P0 / P1 done except serving; KL vs Maya at its noise floor (0.26 vs 0.25-0.27).
Prompt 1,181-1,213 tok/s at 8k, 1,092 at 32k (Maya 148); decode 25-29 tok/s (Maya ~13 with MTP).
**Next, in order:** (1) P1.6 serving: add a Hy4 dialect to `sdk/serve/src/parse.rs` (markers `<think:opensource>`,
`<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v
</arg_value:opensource></tool_call:opensource>`; Qwen default unchanged), server `in_reasoning` check for
`<think:opensource>`, a `serve` subcommand implementing `bespoke_serve::Backend` (see vene-flashnext-cuda main.rs `serve`),
`configs/shell-vene-hy4.toml`; (2) P0.2 Maya baseline (MTP off) + head-to-head gate; (3) decode ≥ 50: misses are a
~40 GB/s host-DRAM budget (H-006) — more slots (lend the prompt ring), prefetch predicted experts, then DFly2 (P4);
(4) prefill ≥ 1,500 at depth: indexer scores as a GEMM at 128k-256k, fewer glue kernels, deq hoisting.

**2026-11-20 (owner): new active track — the Hy4-Flash core on VENE.** A new core `vene-hy4-cuda` for Tencent's
Hy4-Flash with Project Maya's Maya-M GGUF (`/mnt/chonker/projects/Maya-data/models/Hy4-Flash-Maya-M/`), served by a
new shell config. Targets ≥ 50 tok/s decode, ≥ 1,500 tok/s prefill at 8k-256k (Maya on VENE: ~13 / ~150). Plan, written
from Maya's source, the GGUF tensor list, the BF16 checkpoint and vLLM / AngelSpec's DFly2 code:
**`docs/plans/hy4-core.md`** (P0 measurements → P1 correct core with KL vs Maya's `--kld-save`, no MTP → P2 parity with
Maya → P3 big wins → P4 DFly2 drafter → P5 Flash Next features). Status: plan written, nothing built yet; start at P0.
The Flash Next bundle is at tag `checkpoint-g15` and must stay byte-identical when shared code moves.

**2026-11-20: this agent pivoted to the Sage A1.5 core on CHERRY (owner); the neon items below are Gemini's now.**
Sage work: branch `sage/core`, worktree `/home/vene/Projects/Bespoke-sage` (cherry agent's `cherry-sage-prefill` +
main); assessment and proposed architecture in `docs/SAGE-REBUILD.md` on that branch; the cherry agent's uncommitted
shader edits saved in `/home/vene/Projects/sage-notes/`. Status: code read, plan proposed, design questions open.


**Owner (2026-11-19/20): implement `docs/plans/neon-improvements.md`, most valuable first.** Paused between items;
nothing running. Results so far (engine LOG L-230..L-233):

| Item | Result | Status |
|---|---|---|
| #20 YaRN block-key angle (qsa_index2 / _r) | latent bug (YaRN off in the bundle), identical with YaRN off | kept |
| #6.1 pool trim before chunk restore, #6.2 elastic regrow after decode KV growth | served greedy A/B neutral (−2.3..+0.8 %) | kept (toggles BESPOKE_PF_TRIM / BESPOKE_KV_REGROW) |
| #11.1 skip early flush in mtp_run | crashed: the flush protects staging slots the draft reuses | rejected, reverted (L-231) |
| #1 GGUF decode kernels (neon/opts 285e738) | byte-identical; as drafted no faster, several kernels 6-18 % slower (ncu); refined: route_plan −14 %, cpu_gather −6 %, IQ2_S guq still +3.8 %; served ≈ −1 % (noise) | refined version kept (L-232/233) |
| #2.1 BESPOKE_QSA_G=1 at depth | byte-identical; 128k −4.5 / −0.2 %, 256k −2.0 / −0.8 % | **on in the bundle** (L-233) |
| Cold-256k prefill OOM fix (`4887389`, `a828d86`) | drop `pend`/`logits`/`ng_all` before MoE + `ensure_kv_inner(..., false)` in prefill; cold 8k→256k passes (`pf256k` 2,771 tok/s, peak 24,049 MiB, 6,831 residents) | **kept, on** (`vfc-oomfix`, L-234) |
| #3 CPU-tier overhaul (`62871c1`, `1e51b97`, `68daa64`) | bisected `neon/opts` on i5-12400F (hard DDR4-3200 floor ~58 µs/expert); kept lock-free `SpinPool`, zero-alloc doorbell, `CpuScratch`, `quantize_fast`, 2-row L1d `dot2_sb_n1` (`N==1`). `cpu_gguf_bench` 66.2→64.4 / 71.1→70.7 / 81.8→81.1 µs; `dfab.sh` byte-identical; served greedy 128k 11.90→11.72 ms/t (−1.5%) | **kept, on** (`BESPOKE_CPU_FAST=0` off, `vfc-cpu3`, L-235) |
| #2.2 QSA select rewrite (`c725839`, `a6372ea`) | 2-pass coalesced `float4` radix + SMEM bitonic sort (`qsa_select3`); `dfab.sh` byte-identical; served greedy 128k/256k s11/s22 identical text in all 4 pairs; **dec256k 11.85→11.45 (−3.3%) & 12.46→12.12 ms/t (−2.7%) = −0.81 ms/round mean** | **kept, on** (`BESPOKE_QSA_SEL=2` old, `vfc-qsa4`, L-236) |
| #2.1b fp16 `block_keys` storage (`5ee3d81`) | real `half` storage (`BESPOKE_QSA_F16=0` off; −192 MiB VRAM at 256k + 2× less `qsa_score_*` DRAM); KL on 4097-tok cases `0.15140→0.15194` (+0.00054, `top1` 0.9094→0.9102), byte-identical vs probe; served greedy **dec128k 11.58→10.96 ms/t (−5.3%)**, **dec256k 11.67→11.44 ms/t (−2.0%)** | **kept, on** (`BESPOKE_QSA_F16=0` off, `vfc-qsaf16`, L-237) |
| #7 deferred GDN commit + `gdn_rows` barrier cut | deferred `S` commit bit-exact (64/64 spec==plain) but **+0.9–2.3 ms/r SLOWER** (`gdn_commit` is already 0.1 ms at 1,152 CTAs/40 regs; fusing into 36×32-CTA `gdn_rows` hit `REG:255, STACK:112` spills); reverted defer, **kept `gdn_rows` 13→3 barrier cut** (`12.10→11.05 µs/launch`, **−8.7%**, byte-identical) | defer **rejected**, barrier cut **kept** (L-238/L-239) |
| #5 Graph Hygiene (`3069fff`) | wired `.mlp.gate_sg.weight` + dropped 48 dup tensors (**+62 base resident experts**, `8,382→8,444` / `8,089→8,151` served, −48 `shared_expert_gate` launches/r); fixed dead `lins()` `gq_quant` + shared `(&xq,&xd)` (**−48 `gq_quant`/r**); fused MTP HC + skipped dead MTP indexer (`mw>0`). GPU-only **byte-identical** (`dfab.sh` KL improved `0.1518→0.1501`); served greedy `dec8k` −0.32 ms/r, `dec256k` **12.08→11.59 ms/t (−4.1%)** | **kept, on** (`vfc-hygiene`, L-239) |
| #6 `gq_moe_guq` MLP fix (`035eb64`) | restored back-to-back `wg[8], wu[8]` for all types + deduplicated `phase>=16`/`else` body; GPU-only **byte-identical**; clock-locked `ncu` `gq_moe_guq_iq3_xxs_1_lb3` **18.52→17.87 µs (−3.5%, beats pre-L232's 18.00 µs)** | **kept, on** (`vfc-guqfix`, L-240) |

Earlier the same day: draft-policy calibration closed — default policy kept (L-229; WORKLOG entry).
neon/opts (worktree /home/vene/Projects/Bespoke-neon) holds another agent's unmeasured drafts: use as reference
code, port item by item; never merge wholesale.

## 7. Concrete next plans (agreed order, 2026-11-20)

The audit's estimates run high (#1 was billed 1.2-2.2 ms / round and delivered ≈ 0.1 ms / token, L-232); rank by our
own measurements. The open gap is decode at depth (128k −10 % sampled, g14) and greedy; about half of it is per-row
verify cost (CPU-tier wait + PCIe staging; CPU forward per post ~145 µs at 8k → ~195 µs at 128k).

1. **[x] Cold-256k OOM fix (L-234, `4887389`/`a828d86`, `vfc-oomfix`).** Done & verified: dropped `pend`/`logits`/`ng_all` before MoE + `ensure_kv_inner(..., false)` in prefill; cold 8k→256k completes cleanly (`pf256k` 2,771 tok/s, peak 24,049 MiB, 6,831 residents).
2. **[x] #3 CPU-tier overhaul (L-235, `62871c1`/`1e51b97`/`68daa64`, `vfc-cpu3`).** Done & verified: bisected `neon/opts` on live i5-12400F; DDR4-3200 physical floor for 2.08 MiB/expert at ~36–38 GB/s is ~58 µs/expert (`~195 µs/post` at 128k is DDR4 contention with KV/PCIe, so raising CPU cap > 2 won't help). Kept exact wins (`SpinPool`, zero-alloc doorbell, `CpuScratch`, `quantize_fast`, 2-row L1d `dot2_sb_n1` for `N==1`): `cpu_gguf_bench` 66.2→64.4 / 71.1→70.7 / 81.8→81.1 µs, `dfab.sh` byte-identical, served greedy 128k 11.90→11.72 ms/t (−1.5%).
3. **[x] #2.2 QSA select rewrite + #2.1b fp16 block keys at depth (L-236 / L-237).**
   - `[x]` `qsa_select3` 2-pass coalesced `float4` radix + SMEM bitonic sort (L-236, `a6372ea`, `vfc-qsa4`): **100% bit-exact** (`same_text=True` all 4 pairs at 128k/256k), **dec256k −3.3% / −2.7% (−0.81 ms/round mean)**. Kept on (`BESPOKE_QSA_SEL=2` old).
   - `[x]` `#2.1b` real fp16 `block_keys` storage (L-237, `5ee3d81`, `vfc-qsaf16`): KL `0.15140 → 0.15194` (+0.00054, `top1` +0.08%), served greedy **dec128k −5.3% (11.58→10.96 ms/t)**, **dec256k −2.0% (11.67→11.44 ms/t)**. Default on (`BESPOKE_QSA_F16=0` off) and enabled in `configs/shell-vene-gguf.toml` (owner).
4. **[x] #7 deferred GDN commit + `gdn_rows` barrier cut (L-238).** Done: deferred `S` commit verified bit-exact (64/64) but **rejected** (+0.9 ms/r slower: `gdn_commit` is already 0.1 ms at 1,152 CTAs/40 regs, while fusing into 36×32-CTA `gdn_rows` spilled `REG:255/STACK:112`). Reverted defer; kept clean `gdn_rows` 13→3 barrier cut (`dfab.sh` byte-identical).
5. **[x] #5 graph hygiene (L-239, `3069fff`, `vfc-hygiene`):** Done & verified GPU-only byte-identical (`dfab.sh` KL `0.1518→0.1501` with +62 base resident experts, `8,382→8,444`). Clock-locked `ncu`: `gdn_rows` `12.10→11.05 µs` (−8.7%), `gq_quant` `5.01→4.02`/layer (−48/r), zero overhead on `gq_route_plan`/`gg_combine_rows`; served `dec256k` `12.08→11.59 ms/t` (−4.1%).
6. **[x] Loose ends (L-240, `035eb64`, `vfc-guqfix`):** Restored back-to-back `wg[8], wu[8]` for all types in `gq_moe_gu(q)` + deduplicated `phase >= 16`/`else` body (`gq_moe_guq_iq3_xxs_1_lb3` `18.52 → 17.87 µs`, −3.5%, faster than pre-L232's `18.00 µs`, GPU-only byte-identical). (128k/256k text differences between builds confirmed to be free VRAM → elastic slot count → residency hash → CPU/GPU split.)
7. **[x] Strata head-to-head gate `g15` (`sim/gate.sh g15 sampled 1`, L-240):** Prefill **+38.9 / +17.6 / +11.2 / +20.9%** ahead of Strata (`pf256k` `2,607 → 2,834` tok/s); decode sampled `10.24 / 10.74 / 12.70 / 11.67` ms/t (improved at every depth vs `g14`'s `10.50 / 10.77 / 12.74 / 12.40`, `dec256k` **−5.9% faster** and ahead of Strata by **+0.5%**; at 128k `s11` is `12.29` [−4.4%], while `s22` sampled a wide `2.04 d/r` window vs Strata's `1.21 d/r`). Next: re-run draft-policy calibration on the new verify cost curve (wide `2.0+ d/r` windows at 128k still cost `33.9 ms/r` vs `24.5 ms/r` at `1.6 d/r`).

Method (keep): every change a toggle or an A/B between builds (BIN= in sim/dabl.sh, binaries in
/mnt/barbara/bespoke/bin); exactness via sim/dfab.sh; kernel time via sim/ncutd.sh (clock-locked); served greedy A/B on
same-text pairs only (text can differ run to run at 32k+); write what was tried and its result in WORKLOG + LOG.

## 8. Open items for the owner (also in STATUS)

- Out of scope (owner 2026-11-16): cherry (another agent builds it), Bespoke-Harness, quant choice; web UI later.
- VENE now runs headless (2026-11-19); the strata user service auto-starts at boot — stop it before GPU runs.
- `docs/WORKPLAN.md` has an uncommitted edit and `docs/plans/neon-improvements.md` is untracked (another session's) —
  not staged by me.

## 9. Machine state right now

- **VENE:** `maya.service` and `strata.service` stopped; GPU free for benchmarking. Saved binaries in `/mnt/barbara/bespoke/bin/`: `vfc-b5a8cf0`, `vfc-neon1`, `vfc-neon2`, `vfc-oomfix`, `vfc-cpu3`, `vfc-qsa3`, `vfc-qsa4`, `vfc-qsaf16`, `vfc-hygiene`, `vfc-guqfix`. Build/bench worktree `/mnt/barbara/bespoke/wt-plan` (branch wip/vene-plan): push main from cherry, then `git -c user.email=kszmit24@gmail.com merge main` there; build `cargo build --release -p vene-flashnext-cuda` under `flock /mnt/barbara/bespoke/gpu.lock` (`source ~/.cargo/env` first). Served A/Bs: `sim/dabl.sh TAG "arm:VAR=v,..."` (POINTS, SEEDS, MODE — note `POINTS` comma-separated, `SEEDS` space-separated, and `dabl.sh` takes `gpu.lock` internally so do NOT wrap it in outer `flock`!), results `sim/abres.py`; calibration `sim/calib.sh`; Strata head-to-head `sim/gate.sh` / `sim/gate2.sh`. Never `pgrep -f`/`pkill -f` with a pattern from your own command line.
- **cherry:** nothing of ours running. Worktrees: `/home/vene/Projects/Bespoke-neon` (`neon/opts`), `Bespoke-wt` (docs).

_Last updated: 2026-11-20 05:13 (Gemini: Priorities #1–#6 and Strata head-to-head gate g15 completed & logged as L-234..L-240; paused for owner review)._
