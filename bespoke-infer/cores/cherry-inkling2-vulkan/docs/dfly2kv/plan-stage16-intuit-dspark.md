# Stage 16 (`L-016`): Graft & Head-to-Head Benchmark `intuit/Inkling-2-Mini-dspark` vs. Stock DSpark

## Objective
Download `intuit/Inkling-2-Mini-dspark` from HuggingFace, convert it to the exact GGUF (`Q8_0`) format consumed by `cherry-inkling2-vulkan`'s `dspark.rs`, verify bit-exact speculative decoding (`0 mismatches`, `max |dlogit| 0.00e0`), benchmark it head-to-head against stock `/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf` across `W=3, 5, 7` on both offline corpora and live multi-turn prompts, and adopt the winning drafter + optimal width `W` in `shell-cherry-inkling2.toml`.

## Ground Rules
- LKG snapshot is at `/mnt/dura/inkling/lkg-L013/` and git tag `lkg-L013` (do not touch it).
- Store all downloaded/converted model files under `/mnt/dura/models/inkling2/` (NEVER in `/tmp` or `/`).
- Stop `inkling2_bespoke` cleanly before standalone GPU benchmarks/tests; restart cleanly after any `deploy/install.sh` once all gates pass.
- Always build and test with `--release`, pinning `CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_TUNE_DIR=/home/vene/.cache/cherry-inkling2 CHERRY_RESERVE_MIB=768`.
- Preserve exact `1088` KV pages (with drafter) and `768 MiB` desktop VRAM reserve.
- Avoid emitting raw Qwen special tokens in prose. Do NOT yield while waiting on background jobs — wait for them to finish or run synchronously.

## Phase 1: Inspect & Convert `intuit/Inkling-2-Mini-dspark`
1. Inspect existing DSpark GGUF metadata & tensor names in `/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf` and check `dspark.rs` (plus any existing DSpark converter scripts in the repo or `/mnt/dura/models/inkling2/`).
2. Download `intuit/Inkling-2-Mini-dspark` from HuggingFace into `/mnt/dura/models/inkling2/intuit-dspark/` (using `huggingface-cli` / `python3` `huggingface_hub` / `curl`).
3. Inspect its `config.json` and safetensors tensor names/shapes. Verify architecture compatibility with `dspark.rs` (3-layer block drafter, hidden 2304, 24 Q / 8 KV heads, SWA 1024, block size 8, RNN/linear layer layout). If any minor metadata or weight-layout difference exists, handle it cleanly in the converter (or in `dspark.rs` without breaking stock DSpark!).
4. Convert to `/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf` (Q8_0 matching stock). Keep stock `/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf` untouched.

## Phase 2: Correctness Verification
- Run on `dspark-Inkling-2-Mini-intuit-Q8_0.gguf`:
  - `spec-check` on `long.tokens` and `deep131072.tokens` with `--widths 0,3,5,7` → assert **0 mismatches**, `max |dlogit| 0.00e0`, bit-identical greedy streams!
  - `spec-mt` on `long.tokens` and `deep131072.tokens` → assert all 6 multi-turn scenarios (fresh, hot, snapshot, fork-ckpt, interleave) **bit-identical**!
  - Verify VRAM usage and exact **1,088 KV pages** preserved.

## Phase 3: Head-to-Head A/B Benchmark (Stock vs. Intuit, `W=3, 5, 7`)
Run apples-to-apples benchmarks on the exact same prompts and hardware state:
1. **Offline corpora (`spec-check`)**: `long.tokens` and `deep131072.tokens` at `W=0, 3, 5, 7` — report acceptance %, mean accepted tokens/round, ms/step, and tok/s for both drafters.
2. **Live `:8088` realistic workload benchmark** (fresh + multi-turn cached prompts across 4 domains: coding/Python, math/reasoning, prose/explanation, and JSON/tool-like output, `temperature=0`, `max_tokens=256`):
   - Compare **Stock (`W=3`, `W=5`, `W=7`)** vs **Intuit (`W=3`, `W=5`, `W=7`)** on:
     - Acceptance rate (`draft_acc / draft_n`)
     - Effective wall `tok/s` (both Turn 1 fresh and Turn 2 cached!)
     - Zero mismatches / identical outputs (sanity-check greedy outputs match across `W=0`, stock, and intuit!).

## Phase 4: Adopt Winner, Log & Deploy
- Pick the empirically faster drafter + optimal width `W` (if Intuit wins clearly, update `shell-cherry-inkling2.toml` and/or default drafter path/width cleanly; if Stock wins or ties, keep Stock and document why in `LOG.md` + `kernel-kb`).
- If any Rust code or config changed, run `deploy/install.sh` and re-run full gates (`selftest` + vision 6/6, `decode-check` ×2, `multi-check`, `state-check`, `park-check`, `spec-check`, `spec-mt`).
- Log `L-016` in `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` with the complete A/B table.
- Commit cleanly on `inkling/aux`, restart `inkling2_bespoke`, verify live `:8088` health + Turn 1/Turn 2 cached speculation tok/s.
- Return a concise final report with the full Stock vs. Intuit comparison table and verdict.
