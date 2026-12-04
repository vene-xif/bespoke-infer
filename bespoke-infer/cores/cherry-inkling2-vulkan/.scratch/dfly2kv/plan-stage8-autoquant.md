# Stage 8 (`L-008`): Per-Slot KV AutoQuant Search & Named Recipes

## Context & Goal

In `bespoke-infer/cores/cherry-inkling2-vulkan`, execute the **Per-Slot KV AutoQuant Search (`L-008`)** designed in `docs/KV-QUANT-DESIGN.md` §4.1 using the per-slot `(K_fmt, V_fmt)` + `bf16` tail infrastructure built in Stage 7 (`L-007`).

Inkling-2 Mini has **8 full-attention slots** (`Full(0..8)`: physical layers `5, 11, 17` across 3 passes + layer `23` coda) and **40 SWA slots** (`Swa(0..40)`). Uniform quantization wastes bits on insensitive slots/sides and under-allocates sensitive ones. AutoQuant measures exact per-slot K and V sensitivity independently and solves for Pareto-optimal named KV recipes (`near-lossless`, `balanced`, `compact`).

## Hard Constraints & Standing Rules

1. **Always build and test with `--release`**. Always pin `CHERRY_KV`, `CHERRY_KV_TAIL`, `CHERRY_KV_ROT`, and `CHERRY_TUNE_DIR` explicitly on every command (no persistent-shell env leakage).
2. **Disk Space**: Store temporary `.f32` logit dumps ONLY in `/mnt/off/bespoke/g2/` and delete all temporary `.f32` files before finishing.
3. **Desktop VRAM Reserve**: Verify `CHERRY_RESERVE_MIB=768` is respected across all recipes.
4. **Gates (`docs/KV-QUANT-DESIGN.md` §3 + `CLAUDE.md`)**:
   - **K1 (Quality)**: Paired per-position KL vs `bf16`-KV reference, judged against measured chunk-order noise floor, validated on both search corpus (`long.tokens`) and held-out text (`short.tokens` + a second held-out prompt tokenized from repo docs/code).
   - **K2 (Drafter Acceptance)**: `spec-check --widths 0,3` on `short.tokens` and `long.tokens` — DSpark acceptance rate must not degrade beyond noise (and 0 greedy mismatches).
   - **K3 (Decode Speed at Depth)**: `bench-depth --depths 0,8192,32768,131072,250000` must match or beat `k6v6` (and report KV pool pages / VRAM saved).
   - **G1–G4**: `selftest`, `cmp_logits.py`, `multi-check`, `decode-check`, `state-check`.

---

## Step-by-Step Plan

### Step 1: Search Harness (`tools/kv_autoquant.py`) & Noise-Floor Calibration
1. Write a clean, reproducible Python search driver `bespoke-infer/cores/cherry-inkling2-vulkan/tools/kv_autoquant.py` that invokes the `--release` `cherry-inkling2-vulkan forward` binary with explicit `CHERRY_KV`, `CHERRY_KV_TAIL`, `CHERRY_KV_ROT`, computes paired per-position KL divergence, ΔNLL, and top-1 agreement against the `bf16`-KV reference logits in `/mnt/off/bespoke/g2/`, and deletes each candidate `.f32` dump immediately after scoring.
2. Build a held-out evaluation token file (e.g. ~2,000–3,000 tokens of real code/prose from the repo, tokenized with `/mnt/dura/models/inkling2/hf/tokenizer.json` into `/mnt/off/bespoke/g2/heldout.tokens`) in addition to `/mnt/dura/models/inkling2/ref/short.tokens` (181 tok) and `/mnt/dura/models/inkling2/ref/long.tokens` (3,372 tok).
3. Measure the **chunk-order noise floor**: run `bf16`-KV on `long.tokens` at `--chunk 512` (reference) vs `--chunk 64` (noise floor).

### Step 2: Uniform Candidate Screening
1. Screen the L-007 block-32 formats uniformly on `long.tokens` (`--chunk 512`) vs `bf16`-KV:
   - `q8_0`, `q6_0`, `q5_0` (rot=1 and rot=0), `q4_0` (rot=1 and rot=0), `q4_1` (rot=1 and rot=0), `iq4_nl` (rot=1).
   - Note: KVarN was rejected in L-007 (KL ~0.47 plateau) — exclude from search. Also check whether `iq4_nl` is too slow at 250k (`31.5 ms/step` LUT-bound in L-007) — if dominated on both speed and KL by `q4_0`/`q4_1`/`q5_0`, exclude `iq4_nl` from the search set and document why.
2. Record the non-dominated candidate set `C` (expected: `q8_0`, `q6_0`, `q5_0`, `q4_1`, `q4_0` with the winning rotation flag per format).

### Step 3: One-Slot-At-A-Time Sensitivity Sweep (18 Axes)
1. Starting from `bf16` everywhere (`full=bf16:bf16×8, swa=bf16:bf16, tail=0`):
   - For each full-attention slot `s in 0..8`:
     - Sweep **K** across `C` (with V fixed at `bf16` and all other slots `bf16`).
     - Sweep **V** across `C` (with K fixed at `bf16` and all other slots `bf16`).
   - Sweep **SWA K** across `C` (all 40 SWA slots together, V fixed at `bf16`).
   - Sweep **SWA V** across `C` (all 40 SWA slots together, K fixed at `bf16`).
2. Save the full 18-axis sensitivity table `(slot, side, fmt) -> (KL_vs_bf16, delta_NLL, bytes_per_token)` to JSON (`tools/autoquant_results.json`) and summarize which slots/sides are most sensitive (e.g. prelude layer 5 vs pass 2/3 vs coda layer 23, K vs V).

### Step 4: Knapsack + On-Device Refit + Tail Sweep + Drafter Check
1. Solve the discrete knapsack over the 8 full slots (K and V separate; SWA fixed at the best cheap format from Step 3, e.g. `q6_0` or `q5_0` or `q4_0`, since SWA rings are fixed size `40 * 1056` and do not grow with context!) to produce 3 candidate recipes:
   - **`near-lossless`**: target KL vs `bf16` ≤ `q8_0` (`~0.002–0.004`) while minimizing bytes/token.
   - **`balanced`** (`q8-equiv` / `k6-equiv`): target KL vs `bf16` ≤ `k6v6` (`~0.005–0.006`) with minimum bytes/token and faster 250k decode.
   - **`compact`**: target KL vs `bf16` ≤ `0.012` (top-1 ≥ 95%) with minimum bytes/token (aiming for ~4.2–4.8 bits/elem avg, 1,450+ VRAM pages = 370k+ tokens in VRAM!).
2. **On-device verification & coordinate refit**:
   - Evaluate each knapsack solution on `long.tokens` (real combined KL, since per-slot errors are non-additive).
   - Run 1–2 greedy coordinate refit rounds (upgrade the highest-KL-per-byte slot if over budget; downgrade the lowest-KL-per-byte slot if under budget).
   - Test `CHERRY_KV_TAIL` in `{0, 128, 256}` on `balanced` and `compact` to see if adding a small `bf16` tail allows dropping another 0.5–1.0 bit/elem across the paged full slots for a net win!
3. **Held-out generalization check**: Evaluate all 3 final recipes + `k8v8` + `k6v6` + `k4v4` on `short.tokens`, `long.tokens`, and `heldout.tokens` (vs `bf16`-KV and vs golden).
4. **K2 Drafter Acceptance Gate**: Run `spec-check --widths 0,3` on `short.tokens` and `long.tokens` for all 3 recipes vs `k6v6`.
5. **K3 Speed & VRAM Gate**: Run `bench-depth --depths 0,8192,32768,131072,250000` (1 seq) for all 3 recipes vs `k6v6` and `k4v4`.

### Step 5: Ship Built-In Named Recipes, Gates, Logging & Install
1. Add the 3 named recipes as built-in shorthands in `KvCfg::from_env()` (`near-lossless`, `balanced`, `compact`) AND save them in `bespoke-infer/configs/kv-recipes/{near-lossless,balanced,compact}.kv` (or `.json`).
2. **Default selection**: If `balanced` beats uniform `k6v6` on **VRAM pages/bytes AND 250k decode speed** while matching or beating `k6v6` on **KL (both `long` and `heldout`) AND DSpark acceptance**, make `balanced` the new default for `--kv` in `src/main.rs` (keeping `k6v6` selectable via `--kv k6v6`). Otherwise keep `k6v6` default and expose all 3 recipes cleanly.
3. Run full gates on the final binary: G1 (`selftest`), G2 (`cmp_logits.py` on `short`/`long` for the default), G3 (`multi-check`, `decode-check`), G4 (`state-check` on the default recipe), and `spec-check`.
4. Delete all temporary `.f32` and `heldout.tokens` files in `/mnt/off/bespoke/g2/`.
5. Append `L-008` (sensitivity heatmap/table, 3 recipes, Pareto curve, held-out KL, DSpark acceptance, 250k decode speed, VRAM pages) to `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`, write a `kernel-kb` record in `bespoke-infer/kernel-kb/records/2026-11-25_kv-autoquant-per-slot_attempt01.md` + update `index.md`, and run `deploy/install.sh`. Return a concise final report.
