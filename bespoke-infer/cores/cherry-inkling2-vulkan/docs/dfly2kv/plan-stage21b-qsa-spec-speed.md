# Stage 21b (L-021b): Recover 90–100+ tok/s Speculative Decode Speed Under `--qsa --ram-kv`

## Problem Statement (Measured Live on `:8088`)
- Plain `n=1` decode under `L-021` (`--qsa --ram-kv` + `p0`) has **zero regression** (`75.4 tok/s` = `13.3 ms/tok` at short depth, `14.4 ms` at 32k, `17.45 ms` at 131k).
- **Speculative `W=3` (`n=4` verify)** regressed:
  - At 298 tokens (Rust code prompt, `159/288` accepted = `2.67 tok/round`): **`81.2 tok/s` (`32.8 ms/round`)** vs **`~92 tok/s` (`~29.0 ms/round`)** before `--qsa` (**`+3.8 ms/round`**).
  - At 32k live (`20/28` accepted): **`43.5 tok/s` (`~67 ms/round`)**!

## Step 1: 10-Second `AUX_PROF=1` Breakdown (Measure First — Don't Guess!)
Stop `inkling2_bespoke` cleanly, then run a quick `AUX_PROF=1` profile comparing `spec-check --widths 3` with and without `--qsa --ram-kv` at short (`ref/long.tokens`, `--prompt 300`) and deep (`g2/deep32768.tokens`, `--prompt 32000`) to see the EXACT per-kernel ms delta in `spec=2` (`n=4`) verify!

## Step 2: Implement Both Clean Fixes
1. **Fix 1 — Short-Context QSA Attention Bypass (`max_pos <= 4 * kblk`, i.e. `<= 2,048` tokens) — 100% Lossless & `--ram-kv` Safe:**
   - **CRITICAL invariant for `--ram-kv` + QSA:** `qsa_k` (indexer key-cache append) **MUST STILL RUN** on committed passes so `qs.kc` and `qsa_frontier` stay 100% populated when context crosses `2,048` tokens! (Note: on `spec=2` verify, `qsa_frontier` does NOT advance — check if `qsa_k` can also be skipped on `spec=2` when `attn_qsa` doesn't read verify rows from `qs.kc`!)
   - When `max_pos <= 4 * qs.cfg.kblk` (`<= 2,048` tokens — all blocks fit inside the `K=512` budget anyway!), **skip `qsa_q` + `qsa_score` + `qsa_sel` + `attn_qsa`** and run **plain `attn3`** directly!
   - Update `segment_cb`'s `ram_kv` dense-refusal check so dense `attn3` is allowed ONLY when `qsa` is armed AND `max_pos <= 4 * qs.cfg.kblk` (still hard-refusing dense `attn3` on host-RAM pools above `2,048` tokens — at `<= 2,048` tokens, all 8 slots are only `~34 MiB` total / `~4.2 MiB` per slot, hitting Infinity Cache!).
   - Verify `selftest` and `spec-check` (`0.00e0`) at prompts crossing `2,048` (e.g. `--prompt 300`, `--prompt 2040`, `--prompt 2060`).
2. **Fix 2 — Eliminate the `spec=2` (`n=4`) Verify Bottleneck at 32k–131k (Guided by Step 1 `AUX_PROF=1`):**
   - Look at what Step 1 `AUX_PROF=1` reveals for `spec=2` at 32k!
   - Specifically check:
     - Does `qsa_score` / `qsa_sel` / `attn_qsa` or `qsa_k` scale 4× at `n=4`?
     - If `qsa_q` / `qsa_score` / `qsa_sel` is the culprit at 32k: check whether `qsa_k` is redundant on `spec=2` (rows `p..p+3` are in the forced local window), AND whether sharing row-0's `sel[]` across `spec=2` rows `1..3` (with local window covering all 4 rows) OR fixing any `attn_qsa` `n=4` grid/split/host-RAM bottleneck recovers `>75–90 tok/s` at 32k while keeping `spec-mt deep131072` & `spec-check` clean!
     - **Quality / Exactness rule:** Prefer 100% bit-exact (`spec-check 0.00e0`) if possible; if sharing row-0's `sel[]` on `spec=2` is needed for a big 32k+ win, check its exact `spec-check` / KL impact first and document clearly (do NOT silently break `spec-check`!).

## Step 3: Gate, Deploy, and Benchmark Live `:8088`
1. Rebuild `--release`, run:
   - `selftest` (0 FAIL)
   - `spec-check` on `ref/long` (`--prompt 300` and `--prompt 2040`, crossing the `2,048` QSA threshold!)
   - `spec-mt g2/deep131072 --steps 64 --width 3 --draft /mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf` (0 mismatches 6/6)
   - `state-check` (8/8) + `park-check` (12/12)
2. Deploy via `deploy/install.sh` (NEVER touch `/mnt/dura/inkling/lkg-L013/` or git tag `lkg-L013`!), restart `/home/vene/.local/bin/inkling2_bespoke`.
3. Verify live on `:8088`:
   - Re-run the exact 298-token Rust code prompt (`max_tokens=256, temperature=0.0`) and report before (`81.2 tok/s`) vs after (`tok/s`, `ms/round`)!
   - Re-run live 32k decode (`32`–`64` tokens) and report before (`43.5 tok/s`) vs after (`tok/s`)!
   - Run `tools/e2e_stress.py --only 11` (all S11 `--l021` checks PASS, 0 QSA-disarm errors, VRAM > 3.4 GiB free).
4. Log `L-021b` in `engine/LOG.md`, commit cleanly on `inkling/aux`, and return the commit hash + before/after speed table!
