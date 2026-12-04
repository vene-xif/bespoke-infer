# Stage 17 (`L-017`): 64 MiB HTTP Body Limit Fix + Trained QSA Indexer (`Inkling-2-Mini-QSA-Indexer`) & RAM-Resident Full KV

## Ground Rules
- LKG snapshot is at `/mnt/dura/inkling/lkg-L013/` and git tag `lkg-L013` (do not touch it).
- Store downloaded QSA model files under `/mnt/dura/models/inkling2/qsa-indexer/` (never `/tmp` or `/`).
- Always build and test with `--release`, pinning `CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_TUNE_DIR=/home/vene/.cache/cherry-inkling2 CHERRY_RESERVE_MIB=768`.
- Keep QSA strictly opt-in (`--qsa <path>` / `CHERRY_QSA=<path>`) until it passes KL and speed gates; default dense path must remain 100% bit-identical with exact `1088` KV pages (with drafter) and `768 MiB` desktop reserve.
- Avoid emitting raw Qwen special tokens in prose. Do NOT yield while waiting on background jobs — wait for them to finish or run synchronously.

---

## Part 0: Immediate 64 MiB Body Limit Fix (Large Screenshot 413 Bug)
1. In `bespoke-infer/shell/src/main.rs` and `bespoke-infer/sdk/serve/src/server.rs`, add `.layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))` to both `Router`s (axum's default is 2 MiB, which rejects any >1.5 MiB PNG screenshot with HTTP 413!).
2. Build `--release`, run `cargo test -p bespoke-sdk-serve`, deploy via `deploy/install.sh`, restart `inkling2_bespoke`, and verify a `>3.5 MB` base64 PNG sent mid-chat (after a text turn) returns **200 OK** with `cached_tokens > 0` and coherent output.
3. Commit this fix cleanly as its own small commit before starting Part 1!

---

## Part 1: Download & Reverse-Engineer `tamanekokoro/Inkling-2-Mini-QSA-Indexer`
1. Download `tamanekokoro/Inkling-2-Mini-QSA-Indexer` (README, `inkling2-qsa-indexer-v3.bin`, and any config/docs) into `/mnt/dura/models/inkling2/qsa-indexer/`.
2. Use `web_search` and binary inspection to determine the exact `QSAW v1` file format, tensor layout, quantization/dtypes, and QSA forward math (from `tamanekokoro/Inkling-2-Mini-QSA-Indexer` README and `Tamanekko/Strata` / `strata-inkling2` if public):
   - Exact header fields, layer mapping (which 8 full-attention virtual layers), indexer Q/K projection dimensions, RoPE/norm/activation, 4-token block pooling/scoring formula, and top-K + sink + local window selection parameters.
3. Document the exact format and math in `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md`.

---

## Part 2: Implement QSA Indexer + RAM-Resident Full KV (Opt-In `--qsa <path>`)
1. **QSA Indexer Loader & Forward Pass** (`engine/src/qsa.rs` + shaders):
   - Load `inkling2-qsa-indexer-v3.bin` (~22.51 MiB) into VRAM.
   - Maintain per-slot compact indexer K-block cache in VRAM (4-token blocks × tiny indexer head dim — verify exact VRAM cost at 256k / 512k / 1M tokens!).
   - Before each of the 8 full-attention slots, run the QSA indexer to score all 4-token blocks and select top-K remote blocks + sink tokens + local window tokens.
2. **Phase A — Accuracy & Speed Gate (VRAM KV + QSA sparse attention)**:
   - Measure exact KL vs. dense baseline (`CHERRY_KV=balanced`, `deep131072.tokens` at 32k and 131k, plus `long.tokens`) across top-K budgets (e.g., `K = 256, 512, 1024` blocks = `1024, 2048, 4096` remote tokens + sink + local).
   - Measure exact decode ms/step at `32k`, `131k`, `250k`.
3. **Phase B — RAM-Resident Full KV + VRAM QSA Indexer**:
   - Place the 8 full-attention KV slots in pinned host RAM (`Place::Host`, while keeping the 40 SWA slots as tiny fixed rings in VRAM and the QSA indexer + block keys in VRAM).
   - Fetch only the QSA-selected blocks (top-K + sink + local) over PCIe 3.0 ×16 (either direct host-memory gather in attention shader or batched DMA gather into a small VRAM staging buffer — benchmark whichever is faster!).
   - Measure:
     - VRAM freed (~3.3 GiB!) and maximum supported context length in 31 GiB host RAM (e.g. 512k / 1M tokens!).
     - Decode ms/step at `32k`, `131k`, `256k`, and `512k` (if corpus/synth allows).
     - Exact KL vs. dense baseline (verify bit-identical or matching Phase A).

## Part 3: Verification, Logging & Clean Service State
- Verify default path (`--qsa` omitted) is **100% unchanged** (G1 `selftest` + vision 6/6, G3 `decode-check` ×2 + `multi-check`, G4 `state-check` + `park-check`, `spec-check` + `spec-mt`, exact `1088` KV pages with drafter).
- Log `L-017` in `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` + `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md`.
- Commit cleanly on `inkling/aux`, ensure `inkling2_bespoke` is running cleanly on `:8088` with the verified production config (plus the 64 MiB body limit fix), and return a concise final report with all measurements.
