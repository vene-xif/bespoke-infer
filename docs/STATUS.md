# STATUS

> Live state of Bespoke development (DESIGN §9a). Updated and pushed at every meaningful step. History lives in git
> and in module LOG.md files; this file shows only the current state.

**Updated:** 2026-11-07

## Now

- **Written, waiting for VENE to test:** batched prefill engine (`crates/cuda/src/prefill.rs`, `kernels/prefill.cu`: WMMA EXL3 + dense GEMMs, GDN scan, batched attention with per-query QSA selection, grouped MoE with staged experts); OpenAI server (`crates/serve`: chat completions with streaming / `reasoning_content` / XML tool calls, completions, models, prefix reuse) and `bespoke serve`. Verified offline: chat template byte-identical to HF jinja2 on 4 cases, tokenizer identical to published ids (serve LOG L-001), parser/sampler/server unit tests.

Design interview finished. M0 plan written (`docs/M0-PLAN.md`). Steps 1–2: Rust workspace, oracle verified, `cargo deny` licence check in place, EXL3 CPU decoder + checkpoint loader verified. Tune / held-out split fixed (`bespoke-infer/oracle-sets/flash-next.json`). The full reference set + XeStrata candidates (~127 GB) are downloading to `vene:/mnt/chonker/bespoke-data/refs/flash-next` in the background.

## Latest numbers

- **Decode 39.4 t/s** on the 1,025-token held-out case (36.4 on short cases), fidelity vs BF16 unchanged (KL 0.1157, better than the 3.05 bpw quant's 0.155 on the same case). cuda LOG L-004.
- Earlier: **decode 26.4 t/s** (en_prose_129, single stream, M0 target 50), bit-for-bit equal to the CPU reference. Round 1 log: cuda LOG L-003 (biggest wins: embedding row fix, pinned experts + VRAM cache at 85 % hits, parallel router top-k).
- **GPU engine v0 correct** (cuda LOG L-002): matches the CPU reference to KL 2e-12 (max logit diff 3e-5), same fidelity vs BF16 (KL 0.0415). Speed 1.77 t/s with plain kernels and cold experts: now optimizing toward M0's 50 t/s.

- **Model reading validated end to end** (model LOG L-001): CPU reference forward on the pinned quant vs the official BF16 references, KL 0.0189 (arithmetic_65) / 0.0511 (en_prose_129), top-1 0.82 / 0.87, EAR 0.94 / 0.91. That's lower than the published 3.05 bpw quant's 0.039 / 0.074 on the same cases. QSA selection is still untested (needs > 2048-token cases).

- **First CUDA kernels on `vene`:** EXL3 reconstruct bit-exact vs the CPU decoder (0 / 78.6 M mismatches), matvec rel. err ~3e-7 (cuda LOG L-001). `strata.service` is stopped (as agreed).
- **EXL3 CPU reference decoder verified** (exl3 LOG L-001): the same tensors decoded from the 3.68 and 6.05 bpw quants agree at cosine 0.9999 (7 vs 8 bit dense) and 0.995 (3.5 vs 6 bit experts, half-integer path). Finding: the pinned quant is 7-bit dense / 3.5-bit experts, so dense reads are ~3.2 GB per token (M0-PLAN §2 corrected).
- **Oracle (O2) verified:** `bespoke eval kl` matches the reference set's `compare.py` to ≤ 2.1e-12 per position, top-1 identical, 3.8× faster (9 short Flash-Next cases, XeStrata 3.05 bpw candidate: KL 0.1231, top-1 0.9011, EAR 0.9039, KL p99 2.15). LOG: `bespoke-infer/crates/oracle/LOG.md`.

## Next step

Speed toward M0 (50 t/s): CUDA graph of the decode step (host gaps ~6 ms/token), dense f16 GEMV, GDN/HC fusion. Then prefill path (batched GEMM) for the 500 t/s prefill bar.

## Requests to the owner

- **VENE is unresponsive (since ~2026-11-07 03:00):** pings answer, SSH times out at the banner. Cause: two engine processes pinned ~51 GB each (one was a hung `sudo -n ncu` wrapper). If it doesn't recover on its own it needs a **power cycle**. The engine now refuses to pin when MemAvailable is too low, so this can't recur from a second engine. Until it's back, commits accumulate on cherry and get pushed when it returns.

- **Permission: build and run exllamav3 on `vene` as an offline measuring tool** (M0-PLAN O3: per-layer parity dumps on our exact quant). The harness's auto-mode check blocked `git clone` + `pip install -e` of `turboderp-org/exllamav3` as external code (2026-11-06). If you want it, add a Bash permission rule for it, or run `bespoke-infer/tools/setup_exl3.sh` on VENE yourself. Meanwhile O3 is replaced by our own slow Rust CPU reference of each module (ported from the transformers / exllamav3 sources, read only), which is weaker: it shares our reading of the model.

- Re-baseline Strata 0.1.56 on the official model (`gsq-iq3s` pack): W1–W5 + KL run (owner agreed to run it).
- ~~Reference-logit search~~ done: report on cherry `/mnt/off/30-work/2026-11_kld-reference-datasets/`, folded into DESIGN §5.1 and M0-PLAN §3.

## Decisions changed on evidence (for review)

- The BF16 n-gram/PLE table on VENE (`Strata-data/ple/ple-bf16.gguf`) belongs to **Swift 1.5**, per its own notes. The official model needs its own table, so it's being fetched (`tools/fetch_ngram_table.py`, ~102 GB, to `bespoke-data/models/flash-next-ngram-bf16/`).

## Running in the background on VENE

- All downloads complete: pinned quant, official BF16 n-gram table (320 M rows, 102 GB), full reference set + XeStrata candidates.

- `fetch_refs.sh`: reference set + XeStrata candidates → `bespoke-data/refs/flash-next/`
- `fetch_quant.sh`: pinned quant → `bespoke-data/models/Qwen3.8-Flash-Next-exl3-3.68bpw_h6_ng8/`
- `fetch_ngram_table.py`: official BF16 n-gram table → `bespoke-data/models/flash-next-ngram-bf16/`
