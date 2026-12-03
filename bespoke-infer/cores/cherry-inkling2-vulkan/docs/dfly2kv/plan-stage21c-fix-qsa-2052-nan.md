# Stage 21c (L-021c — P0 Hotfix): Fix QSA `pos >= 2052` NaN / `-3.402e38` Logit Corruption

## Exact Root Cause (Found in `qsa_sel.comp` & `attn_qsa.comp`)
Crossing `pos = 2051..2052` (`nblk_g = 513 > K = 512`) triggers `qsa_sel.comp`'s histogram path for the first time and hits **two compounding bugs** that poison logits to `NaN` (`topk.comp` returns `SENT = -3.402e38`), causing live generations past ~2,052 tokens to collapse into repetition (`!!!`) or stall until `max_tokens`:

1. **`engine/shaders/qsa_sel.comp` (tail-quad OOB bugs, lines 57–143):**
   - When `nblk_g` is not a multiple of 4 (e.g. `nblk_g = 513` at `pos = 2052`), for the last quad `b = 4 * b4`:
     - Pass 1 (lines 66–69) and Pass 2 (lines 96–99) unconditionally add `v.y`, `v.z`, `v.w` (`0.0`) into `hist[wave][0]` even when `b+1`, `b+2`, `b+3 >= nblk_g`.
     - Pass 3 & Pass 4 (lines 124–127, 139–142) unconditionally emit `b+1`, `b+2`, `b+3` when `key16(0.0) == thresh` (`0 == 0`), writing **out-of-bounds block IDs (`>= nblk_g`, i.e., `key > pos`)** into `sel[]`!
   - **Fix:** Guard every lane element `b`, `b+1`, `b+2`, `b+3` with `< nblk_g` in ALL four passes (Pass 1, Pass 2, Pass 3, Pass 4), and after Pass 4 if `s_out < K` fill remaining `selb[i] = -1` (defensive).

2. **`engine/shaders/attn_qsa.comp` (empty-split `exp(0)=1` + invalid-key V-load `NaN`, lines 217–289):**
   - **Bug A (line 222):** When ALL keys in a 512-key split `c` are skipped (`gs < 4*n_sel && key >= kme`, which happens when `qsa_sel` clusters the `1e6`-scored local blocks together!), every slot has `S[h][slot] = -1e30` and `m[h] = -1e30`. Line 222 then computes `exp(-1e30 - (-1e30)) = exp(0.0) = 1.0` for all 512 skipped keys instead of `0.0`!
     - **Fix:** `float e = (valid && m[h] > -1e29 && S[h][slot] > -1e29) ? exp(S[h][slot] - m[h]) : 0.0;`
   - **Bug B (lines 235–289):** Phase 3 (`VAD`/`VSC` staging and V accumulation) NEVER checks whether `gs < 4*n_sel && key >= kme` (or `key > pos`, e.g., `sel == -1`)! For any invalid/skipped key with `key >= base`, `idx = r0 + (key - base)` reads **out-of-bounds past `bkv`** (which holds `NaN`), and `0.0 * NaN = NaN` (or `1.0 * NaN = NaN`) poisons the entire attention output!
     - **Fix:** In `VAD`/`VSC` staging (lines 235–261), compute `bool vkey = !(gs < 4u * n_sel && key >= kme) && key <= pos;` — if `!vkey`, set `VSC[j] = 0xFFFFFFFFu` (sentinel invalid mode) and skip the `VAD`/`VSC` address calculation completely; in Phase 3 (lines 268–289), if `VSC[j] == 0xFFFFFFFFu` (invalid key), `continue;` without loading V or accumulating!
   - Also check `attn_qsa.comp` line 215: if `m[h] <= -1e29`, `lsum[h]` will naturally be `0.0` and `a[h][e]` will be `0.0`, which `attn_qsa_merge.comp` weights by `exp(-1e30 - M) = 0.0` (exact!).

## Step 1: Reproduce BEFORE Fixing (Confirm the Exact Repro)
Stop `inkling2_bespoke` cleanly, then run the exact failing repro from `L-021b` on the current binary:
```bash
CHERRY_QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin \
CHERRY_RAM_KV=1 CHERRY_RESERVE_MIB=384 CHERRY_TUNE_DIR="$HOME/.cache/cherry-inkling2" \
CHERRY_KV='full=q6_0:q6_0,q6_0:q6_0,q6_0:q6_0,q5_0:q4_0,q5_0:q5_0,q5_0:q4_0,q5_0:q4_0,q4_1:q4_0;swa=bf16:bf16' \
/mnt/dura/inkling/bin/cherry-inkling2-vulkan spec-check /mnt/dura/models/inkling2/ref/long.tokens \
  --prompt 2040 --steps 64 --widths 0,3 \
  --draft /mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf
```
Confirm it reproduces the `-3.402e38` / NaN failure! (Also check if `qsa_score.comp` or `qsa_q.comp` has any bug at `pos >= 2052` if the fix above doesn't 100% eliminate it!)

## Step 2: Apply Both Fixes, Rebuild, and Verify Thoroughly
1. Apply the fixes to `engine/shaders/qsa_sel.comp` and `engine/shaders/attn_qsa.comp`.
2. Add a `selftest` regression case in `engine/src/selftest.rs` specifically testing `attn_qsa` with an **all-skipped split (`key >= kme`)** and `sel[] == -1` / OOB tail!
3. Rebuild `--release` and run:
   - `selftest` (0 FAIL)
   - `spec-check ref/long.tokens --prompt 2040 --steps 64 --widths 0,1,3` (must be **0 mismatches, 0.00e0, 0 `-3.402e38`**!)
   - `spec-check ref/long.tokens --prompt 2060 --steps 64 --widths 0,1,3` (must be **0 mismatches, 0.00e0**!)
   - `spec-check ref/long.tokens --prompt 300 --steps 64 --widths 0,3` (0 mismatches, 0.00e0!)
   - `spec-mt g2/deep131072.tokens --steps 64 --width 3 --draft /mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf` (6/6 PASS, 0 mismatches!)
   - `state-check` (8/8) + `park-check` (12/12).

## Step 3: Deploy & Verify Live Long Generation Crossing Token `2,052` on `:8088`
1. Deploy via `deploy/install.sh` (NEVER touch `/mnt/dura/inkling/lkg-L013/` or git tag `lkg-L013`!), restart `/home/vene/.local/bin/inkling2_bespoke`.
2. Run a live long-generation check on `:8088` with a ~2,000-token prompt generating 256+ tokens (crossing `2,048`–`2,256`!) AND a multi-paragraph explanation prompt (like quantum mechanics, `max_tokens=3000`):
   - Confirm coherent text, clean EOS (`finish_reason: "stop"`), zero repetition collapse, zero NaNs, healthy acceptance rate, and `e2e_stress.py --only 11` **10/10 PASS**.
3. Log `L-021c` in `engine/LOG.md`, commit cleanly on `inkling/aux`, and return the commit hash + before/after repro & live verification results!
