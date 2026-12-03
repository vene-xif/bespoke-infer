# Stage 19a (`L-019a`): Root-Cause & Fix `spec-mt` Prefix-Reuse Drafter Divergence

**Target duration**: ~20–25 minutes. Run ALL commands synchronously in foreground (NEVER use `bg_*` background jobs). Always build with `--release`. Avoid emitting raw Qwen special tokens in prose.

## Repro Command (~10 seconds!)
```bash
cd /mnt/dura/models/inkling2
CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_KV_TUNE_DIR=/home/vene/.cache/cherry-inkling2 CHERRY_RESERVE_MIB=768 \
  /mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan \
  --model Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf \
  spec-mt g2/deep131072.tokens --steps 64 --draft /mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf
```
(Evidence logs from L-018b are in `/mnt/dura/l018_evidence/`.)

## Observed Failure Signature
- Fresh turns (`A1`, `B1`, `reused=0`): **0 mismatches** (exact).
- Prefix-reused turns (`A2` hot resume at `363/404`, `A3` snapshot restore at `467/508`, `A4` fork+restore at `404/476`): **diverge** (`A2` first divergence at generated pos 43 of 64; `A3` at 43; `A4` at 28).
- `B2` (snapshot restore at `363/404`): `0` mismatches, but acceptance drops to `24.1%` (vs `40.5%` fresh — below the `70%` floor `28.3%`).
- `spec-check` on the same corpus (`g2/deep131072.tokens`): `0` mismatches, `max |dlogit| 0.00e0`.
- Reproduces bit-identically on HEAD `b410afb` and with both Intuit and stock drafters.

## Root-Cause Investigation Plan
1. Inspect `spec-mt` implementation (`src/main.rs` / `src/serve.rs`) and the `L-014` hot-resume / `DraftSnap` / `conv_rewind` / `spec_flush_rewind` / target-model KV-page & conv-checkpoint logic (`engine/src/engine.rs`, `engine/src/kv.rs`, `src/serve.rs`).
2. Add a temporary per-step `max |dlogit|` comparison in `A2` (between plain run and spec run, starting right at prefill end / gen-pos 0 through gen-pos 43) to determine:
   - Does `max |dlogit|` start at `0.00e0` at gen-pos 0 and jump at a specific verify/accept/reject step, OR is there already a non-zero `|dlogit|` at gen-pos 0 (meaning the target model's prefix-reused KV / conv / recurrent state was already slightly different at the end of `A1` before `A2` even started!)?
   - Check BOTH:
     (a) **Target-model state contamination** (e.g., at the end of `A1`, did `A1`'s speculative decode leave a stale KV entry / conv tap / SWA ring entry / hidden-state / checkpoint at pos `363` or `364` that `A2`'s `reused=363` picks up, or did `spec_verify` vs plain `decode` differ slightly due to `mmv7` vs `mmv` / batch-size / `spec=2` grouped-MOE / SWA ring rewind?), AND
     (b) **Why `B2`'s drafter acceptance dropped** from `40.5%` to `24.1%` on snapshot restore (e.g., `DraftSnap` missing a drafter state buffer, wrong `drafter_state` position, or off-by-one token fed to drafter on resume/restore!).
3. Once root-caused, implement the **clean, exact fix** (no workarounds, no loosened tolerances!).
4. Remove any temporary instrumentation, rebuild `--release`, and verify:
   - `spec-mt g2/deep131072.tokens --steps 64 --draft .../dspark-Inkling-2-Mini-intuit-Q8_0.gguf` → **0 mismatches on A1/A2/B1/A3/A4/B2, ALL acceptance floors PASS!**
   - `spec-mt g2/deep131072.tokens --steps 64 --draft .../dspark-Inkling-2-Mini-Q8_0.gguf` (stock drafter) → **PASS!**
   - `spec-mt ref/long.tokens --draft .../dspark-Inkling-2-Mini-intuit-Q8_0.gguf` → **PASS!**
   - `spec-check ref/long.tokens` & `spec-check g2/deep131072.tokens` → **0 mismatches, `max |dlogit| 0.00e0`!**
   - Exact **`1,088` KV pages** unchanged.
5. **Commit cleanly** on `inkling/aux` with an `L-019a` entry in `engine/LOG.md` (and clean up `/mnt/dura/l018_evidence/` once fixed & verified). Do NOT deploy yet (we'll deploy after `L-019b`). Return a concise root-cause + fix + verification report.
