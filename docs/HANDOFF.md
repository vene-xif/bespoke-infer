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

**PIVOT (owner, 2026-11-14 evening): GGUF weights in the VENE core — WORKPLAN Phase G.** After D.4 (decode 0.79–1.06
of Strata, fixed per-round cost +4–6 ms, EXL3 rotations ~2 ms of it) the owner chose to run GGUF quants in our core.
Decision: extend `cores/vene-flashnext-cuda` (no fork), new weight types behind the descriptor seam, EXL3 fingerprints
must stay identical. Quant: unsloth UD-IQ3_XXS (54.83 GB of weights = Strata's IQ3_S 54.82 GB; the 28.8 GB shard in
every unsloth / Strata split is the IQ4_NL n-gram table, skipped — we use pk12), downloading to
`/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-UD-IQ3_XXS-gguf` (logs download*.log there; `download-final.log` ends
with DLDONE). Types: `tools/gguf_types.py`. **G.1 + G.2 done:** reader `sdk/weights/src/gguf.rs`, CPU dequant
`gguf_dequant.rs` (+ `gguf_tables.rs` generated from ggml-common.h, MIT), bit-exact vs gguf-py on real tensors (check:
`cargo run --release -p bespoke-sdk-weights --example gguf_dump DIR TENSOR ROWS OUT [EXPERT]` vs
`gguf.quants.dequantize`, gguf-py at `strata/third_party/llama.cpp/gguf-py`, numpy in strata/.venv). Layout notes:
GDN qkv / gate = `blk.N.attn_qkv` / `attn_gate`; HC = `hc_{attn,ffn}_{up,down,norm,inject}`; mixer = `output_hc_*`;
PLE = `blk.1.ple_*`; experts stacked `blk.N.ffn_{gate,up,down}_exps` [in, out, 512]; MTP file = `blk.48.*` + `nextn.*`.
Download complete (DLDONE): shards 1–3 + `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`.
GGUF tensor map with every transform (+1 norms, −exp(A_log), GDN V-head tiling incl. `ssm_out` input columns) is in
engine SPEC.md "GGUF weights". Next: G.3 loader — G.3a dense (Q8_0 → wtype 3 lossless, BF16 → wtype 1, Q6_K native),
G.3b expert store from GGUF slices; GDN tiled-order handling decided at G.3a.
**Owner (2026-11-14 night): focus on GGUF running in the core until it does; first target Strata's GSQ-RCO IQ3_S.**
**Milestone: the GSQ GGUF decodes end to end in our core** (`BESPOKE_GGUF=<gsq split 1> BESPOKE_MTP=0 gpu-forward …`):
en_prose_129 KL 0.109 (our EXL3 3.18: 0.084, 3.68: 0.047), 0 non-finite, 23 t/s (correctness-first kernels: one warp per
row; experts read from cache slots or zero-copy from the pinned store; admissions by H2D copies — staged-only admission
is forced off in GGUF mode). Code: `engine/src/gguf.rs` (loader / name map), `kernels/gguf.cu` (+ generated
`gguf_tables.cuh`), `Engine::{gg_apply, moe_gg, gg_emb_into}` at the end of flashnext.rs, dispatch in `lin` / `moe` /
`emb_stage_into`. Running: `sim/g1kl.sh` (21-case KL, decode path; log sim/g1kl-gsq.log). Next: verify rows (T ≤ 8)
for speculative decoding, then prefill (G.5: dequant-GEMM kernels; the prefill path is all EXL3 GEMMs today), then speed.
b11–b13 were wrecked by an orphaned engine from b11's nsys run (killed); W7 / A7 / A5b-held-out / D.7 profiles deferred.
**GGUF RUNS (cuda L-128):** decode, exact speculative verify (greedy spec == plain), prefill (f16 dequant + dense GEMM;
per-expert dequant for the MoE) and serving through the shell (temp config = shell-vene.toml + `BESPOKE_GGUF = "…"` in
[core.env]; script `sim/gs.sh`). GSQ IQ3_S: KL 0.184 / 21 cases (EXL3 3.18: 0.166), served 34.8 t/s at 8k (EXL3 ~80,
Strata ~96), prefill 424 t/s at 4k. Unsloth UD-IQ3_XXS: point BESPOKE_GGUF at the shard *directory* (metadata is in
shard 1); its Q8_0 HC / PLE matrices are dequantized on the CPU at load; 21-case KL running (`sim/g1kl-ud3xxs.log`).
Scripts: `sim/g1kl.sh` (KL, G= TAG=), `sim/g2.sh` (prefill KL + spec identity), `sim/gs.sh` (shell + speed).
**Speed (G.S, owner: don't stop before Strata parity; cuda L-129):** unsloth UD-IQ3_XXS served 65.7 t/s at 8k (Strata
~88–92): gq int8 kernels (BESPOKE_GQ, default on), unique-expert MoE with staged misses + relabel admission (run with
BESPOKE_ADMIT_STAGED=1, as shell-vene.toml does), CPU tier built but off (BESPOKE_GQ_CPU=0; too slow in the engine).
**Round 3 (cuda L-130): served 67.9 t/s at 8k; the verify round is PCIe-bound on misses** (~150 per round, ~25 GB/s
saturated, staging copy 350 µs per layer > its overlap window). GGUF defaults now: 320 staging slots. Next: CPU tier
≤ 100 µs per expert (now 330-350 in the engine), more cache slots (2.54 MiB slots forced by one IQ4_XS layer), profile
preload.
**G.S1 (cuda L-131): served 74.8 t/s at 8k, 70 at 32k** — the oversized IQ4_XS layer (47) keeps its downs static in
VRAM, slots 2.54 → 2.07 MiB (6,242 → 8,200; Strata 8,270); KL identical; BESPOKE_GG_DN_STATIC=0 reverts. gs.sh EXTRA
now reaches the core's env. Next: G.S2 CPU tier, profile preload, then the dense Q6_K cost.
**cuda L-139..L-142 (prefill, current): served pf8k ~2,000-2,100 / turn512 ~600 / pf32k ~2,000-2,080 tok/s** (Strata 2,593 / 660 /
2,758): grouped expert GEMMs, gg_hgemm, prompt CPU share. `sim/pfs.sh` measures them with the bundle config.
**Decode (L-140): greedy deterministic A/Bs now (gpu-spec-eval, CPU tier off) — served multi-seed is too noisy for
<3 % effects. Done: two-rows GEMV, parallel uplan, split staging copy (+1.5 % each-ish). Gap: staging copy on the
critical path (~5.5 ms per round vs Strata ~1.5 ms), CPU tier compute-bound at ~87 µs per expert in the engine.
Prefill gap: GEMMs (~1.8 s vs Strata's ~0.86 s int8 MMQ at 8k; our int8 MMQ study parked at 60 TOPS, L-141), HC,
gather / combine, the start gap.**
**cuda L-138 (current): GGUF bundle = configs/shell-vene-gguf.toml** (unsloth UD-IQ3_XXS, fused gate/up kernel, CPU tier
cap 2 on Strata's CPU arithmetic and core pinning; 21-case KL 0.1338). Multi-seed served mean ~79 t/s (12.66 ms per token) vs
Strata ~93 t/s on the same quant; seed-1234 numbers alone are misleading (68-84 t/s spread). Gap: ~5 ms per verify
round at equal drafts. Next: per-round work (expert kernels beside the staging copy, CPU tier speed toward ~60 µs per
expert in the engine, small kernels).
**cuda L-135: CPU tier handoff fixed (gather polled stale mapped memory, ~100 µs per layer) but the tier still loses served (host DRAM shared with DMA staging; KL +0.005 at cap 2) — off.**
**cuda L-134: served 81.5 / 76.5 t/s** (staging copy on 4 blocks per expert; per-round budget vs Strata in L-134:
expert kernels, gq_quant count and speed, moe_stage volume are the gaps). `sim/gen_prof.py` reads prof_points captures.
**cuda L-133: Strata runs the same unsloth quant at 94.8 / 96.4 t/s (dec8k / dec32k)** — the real target. Ours 77.7 / 72.9
after the expert kernels lost L-130's shared tile (KL identical). Our round grows ~9 ms per verify row vs Strata's ~5:
the per-row work (expert kernels ~65 % of read ceiling, small kernels, dense Q6_K) is the gap, not PCIe (CPU-tier fake
test). Next: expert kernels toward the ceiling, fewer small kernels (gq_quant / uplan / route ~4 ms per round), dense
Q6_K GEMV, then the drafter (Strata drafts 2.12 at 0.83 vs our 1.76 at 0.76 on dec8k).
Tools: `sim/gk.sh` (quick KL + t/s, CASES= EXTRA=), `sim/gp.sh` (nsys of spec-eval), `sim/gs.sh` (shell + served
points), scratch `unit_check.cu` (unpacker exactness).

**Owner, 2026-11-14 late: VENE GPU released; work the WORKPLAN queue autonomously, VENE only (cherry Phase C / S
deferred); close finished WORKPLAN boxes as they land; keep HANDOFF current at every step.**

Status of the D.S queue (all exact; each behind an env switch with the old path one flag away):
- **Done, default on:** W0f GDN rows (L-116), W10 M3 + M4 (L-117 / L-120), W11 G2 (L-117), W11 G1 GDN commit (L-118),
  W0b device embedding gather (L-118). Greedy gate text: ~39.6 → ~37.0 ms per verify round at 8k / 32k today.
- **Rejected / opt-in:** W10 M1 (no gain), W0e HC v3 (+1 ms, new numerics), W2 MTP pin (+1 ms), W4 lookup (worse);
  W6 40k head neutral → config option only.
- **W13 first measurements** (L-119): NLL by depth flat on deep64k; drafter acceptance tracks content, not depth.
- **Batch 3 (L-121):** defaults fingerprint-verified at 36.3–37.0 ms per round; between-verify profile → W1 4b deferred
  (~0.4–0.6 ms serving idle vs a persistent-buffer MTP refactor); A2 prefill vs decode agree (NLL 1.79 vs 1.81).
- **Batch 4 (L-122):** W3 depth window rule (default `auto`: cost rule from 24k context, pmin below); D.4-lite vs
  Strata at 256k / 8-bit KV: decode 8k ≈ parity, 32k ~5 % behind with the rule; prefill +60–70 % (superseded by D.4: texts differed and Strata
  was cold). Strata comparison
  config without nsys: `parity/wrap/strata-plain.json` (run via `POINTS="dec8k dec32k" PROF_NO_NSYS=1
  STRATA_CFG=… tools/prof_run.sh TAG strata`).
- **Sampled A/Bs were too noisy** (unseeded requests → a different text per run, ±10 %): `prof_points.py` now takes
  `PROF_SEED` and `sim/ks.sh` sets 1234 by default — exact speculative sampling with a counter-based RNG gives the same
  text in every arm. Closed with reasons: W10 M2 / M1b, W11 G3 (WORKPLAN).
- **Batch 6 (L-123):** seeded same-text A/B → window rule default back to `pmin` (the cost rule is +0.3 ms per token at
  32k, equal at 8k; L-122's win was text noise); post-prompt refill neutral, stays opt-in. Cross-engine rows from L-122
  compared different texts: D.4 must average several seeds per engine.
- **pmin-default build installed** (db278fc; serve-only change).
- **W13 A5 closed (L-124):** post-prompt cache transient is 16 rounds / 0.1–0.3 s per deep prompt → no refill policy.
  The cold start after core load costs ~4 s on the first reply → new item A5b (preload from a hotness profile).
  `BESPOKE_STAGE_STATS=N` = window of N rounds, flushed at prefill, with ms per round.
- **D.4 done (WORKLOG "D.4"):** decode 0.79 (W1) … 1.06 (W4) of Strata, depth single 0.82–0.90; prefill W1 / W2
  +46–55 %, ≥ 16k single 0.76–0.87. Our round b 10 % slower than round a everywhere; page cache ruled out (L-127) → unexplained run-to-run drift (D.8).
  WORKPLAN items D.5 (page cache, refuted), D.6 (prefill vs warm Strata), D.7 (per-round gap), D.8 (drift), D.9 (200k OOM).
- **Branch a3-qsa merged into main (108892b), all opt-in:** A3 `BESPOKE_QSA_G=1`, A5b `BESPOKE_CACHE_PROFILE[_OUT]`,
  W7 `BESPOKE_MTP_TOPK=m`, A7 probe `BESPOKE_QSA_F16=1`. Built on VENE with nvcc (clean).
- **Running: `sim/b10.sh`** (log `sim/b10-1114.log`, started ~20:25): kd.sh A3 old/new; ks.sh ×2 MTP_TOPK 10/8/6;
  a5b prof / cold / pre; A7 KL (21 cases ×2 paths ×2 arms) + deep64k NLL; nsys at 200k (deep200k) QSA_G off / on;
  page-cache cold / warm ks.sh ×2. Expect ~2 h.
- **b10 so far (cuda LOG L-126):** A3 exact but slower → stays opt-in. W7 arms crashed on a cache bug with repeated
  routes → fixed (391230d). A5b in-sample: first-reply rounds 1–48 312.6 / 77.3 / 45.9 → 215.3 / 31.3 / 29.8 ms (−2.5 s),
  preload 7,863 experts in 661 ms. A7 section failed (quoting) → re-queued as `sim/a7.sh`. Seeded baseline 36 vs 26.5 ms
  per round vs b6. b10 done: page cache refuted, 200k spec-eval OOM (L-127).
- **Queued after b11:** `sim/b12.sh` (W7 MTP_TOPK 10/8/6 + MTP_SKIP re-check, ks.sh ×2; log b12-1114.log), then
  `sim/b13.sh` (`a7.sh` KL + NLL f32 vs f16 keys; `a5h.sh` held-out A5b: profile from W2 p1, cold vs preloaded a5b).
- **Queued: `sim/b11.sh`** (waits for B10DONE; log `sim/b11-1114.log`): node-level nsys dec8k / dec32k, ours vs Strata
  (`prof/{bespoke,strata}-d7-1114/`) for the D.7 per-phase gap (W1: +4–6 ms per round at equal drafts).

## 7. Concrete next plans (in order)

1. Read b10 per section: A3 fingerprints + ms per round (flip default if exact and faster; A3 at 200k from the nsys
   qsa kernel sums), W7 ms per token / acceptance, A5b first-reply rounds, A7 KL / NLL deltas (if neutral: real f16
   storage), A4 qsa_select2 cost at 200k, D.5 cold vs warm. LOG L-126+ per item, WORKPLAN boxes, KB entries.
2. D.6: Strata prefix reuse check in the D.4 request logs, then fresh pf16k / pf60k profiles on both engines.
3. D.7: W1 / depth-single decode per request vs Strata (acceptance 0.76 vs 0.83 on W1).
4. W3 calibrated a(p); W10 M5 simulator; then Phase 3 (quant kit) / P items on VENE; owner's quant decision (STATUS).

## 8. Open items for the owner (also in STATUS)

- Quant decision (3.18 vs 3.68); cherry MVP route later (see STATUS).

## 9. Machine state right now

- **VENE:** GPU in use by `sim/b10.sh` (our engine via the shell and the CLI); Strata inactive. To stop a batch use `scratch/kill_matching.sh`, never
  `pkill -f` / `pgrep -f` with a pattern in your own command line (it killed the agent's shell again on 2026-11-14).
  Untracked, not ours: `bespoke-infer/configs/shell-vene-a8.toml`, `docs/bw1-p1.jsonl`, `target-ab/`;
  `scratch/harness-untracked-1114/` holds the pre-commit copies of the harness docs (identical to 764eb71).
  Installed binaries: 108892b.
- Scripts: `/mnt/barbara/bespoke/sim/` (kd.sh greedy fingerprints + ms/round, arms may set `NGRAM=dir`; ks.sh sampled
  through the shell; q4.sh KL all cases; q8g.sh q8 gates).
- **cherry:** nothing running.

_Last updated: 2026-11-14 (b2 applied: G1 / W0b on; HC v3, MTP pin, lookup rejected; batch 3 running)._
