# Manifest — L-008 expedition (per-slot KV AutoQuant & named recipes, cherry-inkling2-vulkan, 2026-11-25/26)

Every file created or changed. Paths relative to `bespoke-infer/`.

## Tools — created

- `cores/cherry-inkling2-vulkan/tools/kv_autoquant.py` — forward+paired-KL scoring harness (bf16-KV refs,
  dump delete-after-score, rc retry + dump-size poll), JSON-lines records into `tools/autoquant_results.json`
- `cores/cherry-inkling2-vulkan/tools/sweep.sh` — batch runner (name|kv|rot|tail|tokens|chunk rows)
- `cores/cherry-inkling2-vulkan/tools/sens_table.py`, `gen_sens_sweep.py` — sensitivity table + axis list
- `cores/cherry-inkling2-vulkan/tools/kv_knapsack.py` — byte-knapsack over alpha-scaled axis KL
- `cores/cherry-inkling2-vulkan/tools/k2_gate.sh` (spec-check acceptance), `k3_gate.sh` (bench-depth + pool)

## Engine — changed

- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` — `NEAR_LOSSLESS` / `BALANCED` / `COMPACT` consts +
  recipe names in `KvCfg::from_env`; `CHERRY_KV_GAUGE` toggle consumed in `seal_after`
- `cores/cherry-inkling2-vulkan/engine/shaders/kvarn_seal.comp` — `gauge` push field: Sinkhorn gauge
  renorm before the f16 axis casts (off by default; measured artifact of the KVarN re-check)
- `cores/cherry-inkling2-vulkan/src/main.rs` — serve `--kv` default `k6v6` -> `balanced`
- `configs/kv-recipes/{near-lossless,balanced,compact}.kv` + `README.md` — recipe specs
- `configs/shell-cherry-inkling2.toml` — serve `--kv balanced`
- `cores/cherry-inkling2-vulkan/engine/LOG.md` — L-008 entry

## kernel-kb

- `kernel-kb/records/2026-11-25_kv-autoquant-per-slot_attempt01.md` (new)
- `kernel-kb/records/2026-11-25_kvarn-tile-balanced-quantizer_deadend01.md` (postscript: rot+gauge re-test)
- `kernel-kb/deadends.md` (KVarN line: PS do-not-reopen)
- `kernel-kb/index.md` (+1 line)
- `kernel-kb/manifest.md` (this file)

## L-009 sparse attention at depth (2026-11-26)

new:
- records/2026-11-26_sparse-attention-metadata_attempt01.md (metadata kernel, adopted machinery)
- records/2026-11-26_sparse-score-topk-apply_attempt01.md (score/select/apply, rejected by speed)
- cores/cherry-inkling2-vulkan/engine/shaders/sparse.glsl (sparse constants + method ids)
- cores/cherry-inkling2-vulkan/engine/shaders/attn_meta.comp
- cores/cherry-inkling2-vulkan/engine/shaders/attn_score.comp
- cores/cherry-inkling2-vulkan/engine/shaders/attn_topk.comp
- cores/cherry-inkling2-vulkan/engine/shaders/attn_bg.comp
- cores/cherry-inkling2-vulkan/tools/sparse_eval.py
- cores/cherry-inkling2-vulkan/tools/sparse_screen.sh

changed:
- cores/cherry-inkling2-vulkan/engine/src/engine.rs (Sparse buffers/envs, sparse_meta_after, visit dispatch, set_sparse/probe APIs, checker slice-size clamp)
- cores/cherry-inkling2-vulkan/engine/src/kv.rs (meta_end clamps on truncate/attach)
- cores/cherry-inkling2-vulkan/engine/shaders/attn3.comp (spm mask/mass fields, chunk skip, V-phase skips, mass dump)
- cores/cherry-inkling2-vulkan/engine/shaders/attn_merge.comp (bg virtual chunk)
- cores/cherry-inkling2-vulkan/src/main.rs (sparse-probe subcommand, oracle mask, dumps)
- kernel-kb/index.md, kernel-kb/deadends.md (L-009 lines)
