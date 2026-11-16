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

## 5. Where things stand (numbers, 2026-11-16, GGUF bundle `configs/shell-vene-gguf.toml`)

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

**G.S4 (owner): parity, then stable +10 %, prefill AND decode, by copying Strata's methods (read its source first).**
**Current focus (owner 2026-11-16): the decode gap's two Strata mechanisms we never ported — reach parity there:**

1. **Expert cache adaptation.** Strata re-ranks its VRAM expert cache every step by decayed usage and swaps in the
   background (parity config: `--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97`; ~30 swaps per window), whoever
   computed the expert. Ours admits only experts staged over PCIe, so CPU-served experts never get cached: giving the
   CPU Strata's share (L-165, BESPOKE_PCIE_FRAC=0.35) dropped hits 17.3 → 16.0 per layer and the CPU drowned
   (4.8 experts / layer vs Strata's 2.3). Our earlier "background promotions" rejection was never checked against
   Strata's adaptation — it does not stand.
2. **Draft policy.** We verify ~1.9 drafts per round (~2.9 rows; 25 % of rounds at 5 rows) vs Strata ~1.5 (~2.5 rows)
   with nominally the same `--spec 4 --spec-min-p 0.70`. Our draft-stop rule is our own, never compared with Strata's
   loop (src/core/mtp.cpp, src/program/generate.cpp). More rows → more distinct experts → more misses → ~2× PCIe staging.

Then Strata's miss split (floor(M · pcie_frac) to PCIe, the rest to the CPU, uncapped; src/core/expert_source.cpp)
makes sense on top. Known per-round decode map (L-156): staging 7.53 vs 3.05 ms, dense GEMVs 9.15 vs 6.85 (kernels equal
in isolation), attention 2.23 → fixed (L-157), experts 6.80 vs 6.03, routing 0.89 vs 0.25, HC ours faster.

Corrections on record: Strata does NOT pipeline row groups in the parity config (`--spec-split` is opt-in, G = 1; L-163).
Our CPU tier now uses Strata's dealt pool split and gathered IQ3_XXS decode (L-163: ~98 µs per expert in-engine at cap 3,
was ~170).

Facts that matter: the 3090 is power-capped (280 W); node-level nsys traces inflate graph launches (L-151); Strata's
verify profiler stamps only its first row group.

## 7. Concrete next plans (in order)

1. Decode: Strata's expert-cache adaptation (read its adapter: decayed usage, swap budget per step, background copies;
   then ours — may be better, e.g. admitting CPU-served experts too).
2. Decode: Strata's draft-stop / depth rule (exact semantics of --spec-min-p and how many drafts it proposes).
3. Re-test the miss split (cap / BESPOKE_PCIE_FRAC) on top of 1-2; then the dense GEMV in-engine gap and routing.
4. Prefill: served effect of hg7 (L-164); smaller gaps (HC, GDN prep, routing host time, pass-start mapping, host gaps);
   n-gram: table on disk, NV2 at its IOPS limit — only overlap left (fresh-prompt bench sim/fng.sh).
5. Re-measure both engines; then +10 %. Later: GGUF prefill pass-length dependence (L-152), D.8 / D.9, G.7.

## 8. Open items for the owner (also in STATUS)

- Quant decision (3.18 vs 3.68); cherry MVP route later (see STATUS).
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
- Data: `/mnt/barbara/bespoke/models/flash-next-ngram-q8/` (54.4 GB, rejected Q8_0 table) can be deleted;
  `/mnt/barbara/bespoke/ngstat/` = hot-set training texts + hot-ids.u32.
- Scripts (`/mnt/barbara/bespoke/sim/`): pfs.sh (served prefill points), ds.sh (served decode, SEED=), sds.sh (Strata,
  same protocol; CFG= wrapper config), pfab.sh (4-case prefill KL A/B + byte compare), fng.sh + fresh.py (fresh-prompt
  prefill, table evicted), ngcold.sh, g1kl.sh / g1kl2.sh (21-case KL), tasksab.sh / capab.sh / splitab.sh (the L-163 /
  L-165 A/Bs), catprof.py / catpf.py (also in bespoke-infer/tools). EXTRA="K=V" replaces bundle keys. Engine stats:
  BESPOKE_STAGE_STATS (hits / misses / staged per round), BESPOKE_CPU_STATS + BESPOKE_POOL_STATS (CPU tier per post and
  per participant), BESPOKE_CPU_PHASES. CPU bench: `target/release/cpu_gguf_bench`.
- nsys configs: `/mnt/barbara/bespoke/prof/gguf-nsys.toml` (graph), `gguf-nsys-node.toml` (node). Strata configs in
  `/mnt/barbara/bespoke/parity/wrap/` (strata-ud3xxs.json; strata-dtime-ud3xxs.json = decode timing + verify profile).
- **cherry:** nothing of ours running. /tmp is a 16 GB tmpfs. Docs worktree: /home/vene/Projects/Bespoke-wt.

_Last updated: 2026-11-16 (G.S4 L-160..L-165; focus: cache adaptation + draft policy)._
