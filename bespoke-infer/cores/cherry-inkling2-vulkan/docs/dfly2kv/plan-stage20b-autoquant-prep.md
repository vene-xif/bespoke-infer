# Stage 20b Prep: Upgrade AutoQuant Driver & Solver (Pure Python, Zero GPU)

## Strict Isolation Rules
- **DO NOT touch the GPU** (do NOT run `cherry-inkling2-vulkan`, `cargo build`, or any Vulkan binary — `omp-worker` is actively using the RX 6900 XT for `L-020a3`).
- **DO NOT edit any files outside** `bespoke-infer/cores/cherry-inkling2-vulkan/tools/`. (You MAY read `engine/src/kv.rs` and `src/main.rs` read-only to verify exact byte formulas and CLI flags.)
- **DO NOT run `git commit` or `git add`** — leave the working tree clean of commits so `omp-worker` can commit `L-020a3` cleanly first.
- Run all commands synchronously in foreground.

## Context
We are preparing the `L-020b` AutoQuant sweep over both block-32 integer formats (`bf16`, `q8_0`, `q6_0`, `q5_0`, `q4_0`, `q4_1`, `iq4_nl`) and KVarN formats (`kvarn8`, `kvarn6`, `kvarn5`, `kvarn4`) on the 8 full-attention slots, plus `swa=bf16` vs `swa=q8_0` on the 40 SWA rings.

Before editing, read (read-only):
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/kv.rs` (exact `FMT` IDs, `pool_plane_bytes`, `kv_tail` ring VRAM allocation per KVarN slot, SWA ring sizing, and `CHERRY_KV` parsing).
- `bespoke-infer/cores/cherry-inkling2-vulkan/src/main.rs` (exact `forward --stride` and `bench-depth` CLI flags & output format).
- `bespoke-infer/cores/cherry-inkling2-vulkan/tools/kv_autoquant.py`
- `bespoke-infer/cores/cherry-inkling2-vulkan/tools/kv_knapsack.py`

## Task 1: Upgrade `bespoke-infer/cores/cherry-inkling2-vulkan/tools/kv_autoquant.py`
1. **Add `kvarn8` (`id=18, data=128, scale=8`)** to `FMT` (verify exact id/bytes against `engine/src/kv.rs`). Reject `kvarn*` on `swa=` in `parse_spec` with a clear error message.
2. **Add `--stride N` (default `1`)** to `run`:
   - Pass `--stride N` to `cherry-inkling2-vulkan forward` when `stride > 1`.
   - Compute expected dump size accurately for strided dumps (`n_out = (ntok + stride - 1) // stride` — verify exact formula in `src/main.rs`!).
   - Update `score(ref_path, cand_path, tokens_path, stride=1, block=64)` so NLL token lookup uses `tok_idx = p * stride + 1` (matching the strided logit positions).
3. **Add `--seal-lag N` (optional int)** to `run` / `env_for`: sets `CHERRY_KV_SEAL_LAG` when provided, unsets it otherwise.
4. **Disk safety**: default dump directory to `/mnt/dura/tmp-aq` (auto-mkdir, overridable via `--tmp-dir`), never `/tmp` or `/mnt/off` by default.
5. **Exact VRAM / usable KV page model**:
   - Add `kvarn_tail_bytes(spec)` matching `engine/src/kv.rs` exactly (per-slot `bf16` tail ring + any fixed KVarN buffers when any full slot uses `kvarn*`).
   - Add `usable_pages(spec, kv_budget_mib=..., seqs=1)` returning estimated usable KV pages after subtracting SWA rings (`ring_bytes(spec) * seqs`) and KVarN tail VRAM (`kvarn_tail_bytes(spec)`). Calibrate/check against `L-020a2` measured page counts (no drafter, `CHERRY_RESERVE_MIB=768`): `balanced ~1310`, `q6_0 ~1147`, `q8_0 ~892`, `kvarn4 ~1748`, `kvarn5 ~1430`, `kvarn6 ~1210`, `kvarn8 ~925`.
6. **Tail-aware objective helper**:
   - `tail_objective(rec, lam=0.15) -> float`: `rec["kl"] + lam * rec["kl_p99"]`.
   - `passes_guardrails(rec, min_top1=0.98, max_kl=0.5) -> bool`: checks `nonfinite == 0`, `top1 >= min_top1`, `kl_max <= max_kl`.
7. **Add `bench` subcommand** (implementation + output parser, DO NOT run on GPU now):
   - Runs `cherry-inkling2-vulkan bench-depth --depths 32768,131072` with pinned env, parses median `ms/step` at 32k and 131k + `KV pages`, and appends a JSON record to `--record`.
   - Expose a pure helper `parse_bench_depth_output(stdout, stderr) -> dict` so it can be unit-tested offline.

## Task 2: Upgrade `bespoke-infer/cores/cherry-inkling2-vulkan/tools/kv_knapsack.py`
Keep backward compatibility with existing `--records` / `--targets` flags while adding:
1. **Full candidate pool**: `["bf16", "kvarn8", "q8_0", "kvarn6", "q6_0", "kvarn5", "q5_0", "kvarn4", "q4_0", "q4_1", "iq4_nl"]` (dynamically filtered to formats present in the sensitivity records), plus SWA sweep over `["bf16", "q8_0"]` (and any other SWA format present in records).
2. **Tail-aware objective**: `--objective kl|tail` (default `tail`) and `--lam 0.15`, scoring each axis via `kl + lam * kl_p99` (falling back to `kl` if `kl_p99` is absent in older records).
3. **Honest VRAM / usable-page accounting**:
   - Price recipes by **real usable KV pages** (via `kv_autoquant.usable_pages`), accounting for both SWA ring size (`swa=bf16` vs `swa=q8_0`) and KVarN `kv_tail` ring overhead.
   - Solve both **block-32-only** and **mixed block-32 + KVarN** pools cleanly, then merge into the true non-dominated Pareto frontier.
4. **3D Pareto frontier (`pareto_3d`)**:
   - Given a list of candidate records/recipes with `(objective, usable_pages, speed_131k_ms)` (where `speed_131k_ms` can come from measured `bench` records or a per-format bandwidth/speed table fallback), compute and print the non-dominated 3D Pareto frontier (minimizing `objective`, maximizing `usable_pages`, minimizing `speed_131k_ms`).
5. **Greedy coordinate refinement helper (`--neighbors SPEC`)**:
   - Given an anchor KV spec, emit the 1-coordinate neighbor specs (upgrading or downgrading one full-slot side by 1 step in the format ladder, plus toggling `swa=bf16` <-> `swa=q8_0`) as JSON/text so the `L-020b` sweep script can run empirical greedy refinement from a real quantized anchor.
6. **Multi-domain summary (`--summary`)**:
   - Group records by recipe name across multiple token sets (e.g. `short`, `code`, `deep32768`), compute tail-aware score & guardrail status per domain, and print a clean markdown comparison table.

## Task 3: Unit Tests (`bespoke-infer/cores/cherry-inkling2-vulkan/tools/test_kv_autoquant.py`)
Write a thorough `unittest` suite covering:
1. `FMT` / `parse_spec` / `bytes_per_token` / `page_bytes` / `ring_bytes` / `kvarn_tail_bytes` / `usable_pages` (including rejection of `swa=kvarn*` and calibration check against `L-020a2` page counts within ±2%).
2. `score()` with `stride=1` and `stride=8` on synthetic temporary `.f32` + `.tokens` files (verifying exact KL, `kl_p99`, `top1`, and strided `nll_delta`).
3. `parse_bench_depth_output()` on realistic sample output from `cherry-inkling2-vulkan bench-depth`.
4. `kv_knapsack.py`: tail-aware DP, `swa=bf16` vs `swa=q8_0` comparison, block-32-only vs KVarN-enabled Pareto union, 3D Pareto dominance filtering, `--neighbors` generation, and `--summary` multi-domain table formatting.

## Verification
Run:
```bash
python3 -m py_compile bespoke-infer/cores/cherry-inkling2-vulkan/tools/kv_autoquant.py bespoke-infer/cores/cherry-inkling2-vulkan/tools/kv_knapsack.py bespoke-infer/cores/cherry-inkling2-vulkan/tools/test_kv_autoquant.py && \
python3 -m unittest -v bespoke-infer/cores/cherry-inkling2-vulkan/tools/test_kv_autoquant.py
```
Return a concise summary of files modified/added and test results.
