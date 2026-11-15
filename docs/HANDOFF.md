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

## 5. Where things stand (numbers, 2026-11-15 evening, GGUF bundle `configs/shell-vene-gguf.toml`)

- Main model: unsloth UD-IQ3_XXS GGUF in our core (Phase G). Bundle: CPU tier cap 2 on 5 pinned workers, MTP, KV q8
  (stored; streamed, 32k cells resident), n-gram table pk12 (**lossless only — owner**; IQ4_NL +0.0092 and Q8_0 +0.0034
  21-case KL both rejected).
- **Matched vs Strata (same quant, seeds, points; sim/ds.sh + sim/sds.sh, sim/pfs.sh):** decode ~12.2 ms/token (~82 t/s)
  vs Strata 10.65 (~94); pf8k ~2,380-2,440 vs 2,520; pf32k ~2,450-2,520 vs 2,817; turn512 ~620-650 vs ~676 (NB Strata's
  turn512 prefills ~1,030 tokens, ours ~520 — not like for like).
- Prefill KL (4 cases, sim/pfab.sh) 0.149291 (f16 KV path) / 0.151767 with the q8 store's int8 attention (L-154).
  21-case decode KL (no CPU tier) 0.1334.

## 6. What I'm doing right now, and why

**G.S4 (owner 2026-11-15): parity, then stable +10 %, on prefill AND decode. Method (owner, firm): profile both engines
step by step; wherever ours is slower, read Strata's source and port its method — never report a gap without having
checked how Strata does it.** Step maps: decode `tools/catprof.py` (cuda L-156), prefill `tools/catpf.py` (L-158).

At or ahead of Strata: prefill attention (int8 on the q8 records, L-154), prefill experts, decode attention (Strata's
kernel, L-157), decode HC, GDN in decode, CPU wait. Behind: decode PCIe staging (+4.5 ms per round: we stage ~2× the
experts; Strata pipelines row groups so one group's PCIe / CPU wait overlaps the other's compute, plans the CPU / PCIe
split on the host, fetches the PCIe share in one flat fast copy), decode dense GEMVs (+2.3 ms in-engine; equal in
isolation), prefill n-gram waits, dense GEMM (+620 ms; Strata = cuBLAS cutlass 256x128_32x3 at ~100 TF, ours ~82 TF
in-engine), HC +200, GDN +170, routing +100, pass-start pool mapping ~+130 ms.

Facts that matter: the 3090 is power-capped (280 W, ~1.2 GHz under tensor GEMMs); served A/Bs drift ±2-5 % and the
first run after a build is slow (cold n-gram table) — interleave and discard it; node-level nsys traces inflate graph
launches (L-151); Strata's verify profiler stamps only its first row group.

## 7. Concrete next plans (in order)

1. N-gram: **owner — no part of the table in RAM** (preload removed, no hot store, no Q8; cuda L-160). The NV2 drive is
   at its random-read limit (~200k/s), which our gather reaches; only overlap is left. Fresh-prompt bench: sim/fng.sh.
   Exception the owner allowed: a ≤500 MiB hot set (BESPOKE_NG_HOT_MIB, ngram-hot.bin, cuda L-161): −2 % on fresh prompts.
2. Dense GEMM: hg7 is in (cuda L-164: 6 / 7 shapes ahead of cuBLAS isolated, served within noise; bench method: 3 s
   warm-up + round-robin median under `flock /mnt/barbara/bespoke/gpu.lock`). Before: hg5 (cuda L-162: beats cuBLAS on wide N, trails at N = 1024); next the narrow-N case and f16
   producers. (Old note: benchmark hg5 (session scratchpad `hg5.h` / `hgcb2.h`, /tmp/ggcu on VENE; CUTLASS reference headers in
   the syvai-vllm venv's flashinfer package) vs gg_hgemm4 and cuBLAS — done.)
3. Decode: port Strata's verify orchestration (src/core/verify.cpp around the experts layer: flags A / B / CPU, groups,
   fetch_blobs; src/program/generate.cpp pcie_frac).
4. Smaller prefill gaps (HC, GDN prep, routing host time, pass-start mapping, per-chunk host gaps).
5. Re-measure both engines; then +10 %. Later: GGUF prefill pass-length dependence (L-152), D.8 / D.9, G.7.

## 8. Open items for the owner (also in STATUS)

- Quant decision (3.18 vs 3.68); cherry MVP route later (see STATUS).
- GPU lock: every GPU run (bench, engine, nsys, builds) under `flock /mnt/barbara/bespoke/gpu.lock` — a forked session
  (ef42a0) works on decode on VENE in parallel.
- A second Claude session works on cherry (cherry-sage-vulkan) and commits with a broad `git add` — it has swept this
  session's uncommitted files into its commits twice (d0a343e, b964fe0) and does not push.

## 9. Machine state right now

- **VENE:** nothing of ours running; Strata inactive. A stray `crates/vulkan/shaders/p_gemm.comp` edit was stashed
  there (`git stash list`, "stray p_gemm.comp change …"). Untracked, not ours: `bespoke-infer/configs/shell-vene-a8.toml`,
  `docs/bw1-p1.jsonl`. Never `pkill -f` / `pgrep -f` with a pattern from your own command line.
- Data: `/mnt/barbara/bespoke/models/flash-next-ngram-q8/` (54.4 GB, rejected Q8_0 table) can be deleted.
- Scripts (`/mnt/barbara/bespoke/sim/`): pfs.sh (served prefill points), ds.sh (served decode, SEED=), sds.sh (Strata,
  same protocol; CFG= wrapper config), pfab.sh (4-case prefill KL A/B + byte compare; pass BESPOKE_KV_RESIDENT=1024 to
  exercise the q8 store), ngcold.sh (evict the n-gram table, then pfs), g1kl.sh / g1kl2.sh (21-case KL; G= unsloth dir,
  NGD= table dir), catprof.py / catpf.py (also in bespoke-infer/tools). EXTRA="K=V" replaces bundle keys. gs.sh is the
  old GSQ script, not the bundle.
- nsys configs: `/mnt/barbara/bespoke/prof/gguf-nsys.toml` (graph), `gguf-nsys-node.toml` (node). Strata configs in
  `/mnt/barbara/bespoke/parity/wrap/` (strata-ud3xxs.json; strata-dtime-ud3xxs.json = decode timing + verify profile).
- **cherry:** nothing of ours running. /tmp is a 16 GB tmpfs (other sessions' files use ~12 GB).

_Last updated: 2026-11-15 evening (G.S4 L-154..L-159)._
