# Plan: Decode Wave 1 — `mmv6` P4 Candidate Expansion (`WAVES=16`, `XLDS=0/2`, `UNR=0/1`, `SITU=1` Tuning) & P1 Grouped Copies

## Context & Baseline (RX 6900 XT)
- Current W=0 decode (`bench-depth --depths 0 --seqs 1 --steps 20`): **`14.8 ms/step`** (`67.7 tok/s`), `n=4`: `40.8 ms/step`, `n=8`: `43.9 ms/step`.
- `mmv6.comp` already supports `UNR` (spec id 6), `XLDS` (spec id 8), `TLDS` (spec id 3), `WAVES` (spec id 4, up to 16 = 1024 threads), and `SITU` (spec id 12), but `gpu.rs:mmv6_spec_tl` hardcoded `UNR=0`, `XLDS=2`, and `tune.rs` only explored `WAVES ∈ {1,2,4,8}` and never tuned `SITU=1` separately (so `gate_up` `SITU=1` inherited a non-SITU `WAVES` choice).
- All `WAVES`/`XLDS`/`UNR`/`TLDS` variations preserve the exact per-row FMA reduction order (**100% bit-exact**).

## Files to Modify (in `/home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan`)
1. `engine/src/gpu.rs`
2. `engine/src/tune.rs`
3. `engine/src/engine.rs`

## Exact Specification

### 1. `engine/src/gpu.rs`
- Add helper `mmv6_spec_full(fmt: u32, moe: bool, k: usize, waves: u32, tlds: Option<bool>, unr: u32, xlds: u32, sorted: bool, situ: bool) -> Vec<u32>`:
  - Sets spec constants:
    `[fmt, moe as u32, (k / 32) as u32, tlds.unwrap_or((6..=11).contains(&fmt)) as u32, waves, 64 * waves, unr, 0, xlds, 0, mmv6_rpw(fmt, moe, k), sorted as u32, situ as u32]`
  - Keep `mmv6_spec` and `mmv6_spec_tl` forwarding to `mmv6_spec_full` (`unr=0, xlds=2, situ=false`) so no existing callers break!
- **P1 (Grouped copies)**:
  - Check `Rec::copy` and `Rec::copy_at` in `gpu.rs` (around lines 855-876).
  - Respect `self.in_group` (same pattern as `Rec::dispatch`: call `self.sync(g)` before the copy, and only set `self.pending = true` when `!self.in_group`!).
  - Wait: double-check if ANY existing `group_begin..group_end` in `engine.rs` calls `copy` or `copy_at` with a dependency on a prior dispatch inside the same group! Grep `rec.copy` inside `engine.rs` to verify safety! If any group had an implicit barrier from `copy`, keep `copy` safe or add `copy_noguard` / only skip `self.pending = true` when `self.in_group` is verified safe.

### 2. `engine/src/tune.rs`
- Bump `CANDIDATES_VERSION` from `19` to `20`.
- Extend `Choice` encoding for `mmv6` (`3000..3799`):
  - `wv = c % 100` (`wv ∈ {1, 2, 4, 8, 16}`)
  - `flags = (c - 3000) / 100`:
    - `tlds_off = (flags & 1) != 0` (if true, `tlds = Some(false)`, else `None`)
    - `xlds = if (flags & 2) != 0 { 0 } else { 2 }`
    - `unr = if (flags & 4) != 0 { 1 } else { 0 }`
  - Update `mmv6_choice(t: &Tensor, moe: bool, c: Choice, pairs: u32, sorted: bool)` (and add `mmv6_choice_situ(..., situ: bool)`) to decode `(wv, tlds, unr, xlds)` via `gpu::mmv6_spec_full`!
  - Note: when `situ == true`, remember `mmv6` `SITU=1` halves the rows per wave (`RPP = RPW / 2`), so grid.x uses `m / 2` (or `rpp * wv`, check how `engine.rs` computes grid.x for `SITU=1` and match it EXACTLY!).
- In `tune_one` (add optional `situ: bool` or `tune_one_situ` / pass `situ: bool` to `key` and `tune_one`):
  - For `mmv6_cand`:
    - Explore `wv ∈ [1, 2, 4, 8, 16]` (skip `wv == 16` only if `64 * 16 > maxComputeWorkGroupSize[0]`, on RX 6900 XT max is 1024 so `wv=16` is legal!).
    - Explore `xlds ∈ [2, 0]` (`flags` bit 1 = 0 or 1).
    - Explore `unr ∈ [0, 1]` (`flags` bit 2 = 0 or 1).
    - For IQ2/IQ3 formats `(6..=9).contains(&t.fmt)`: also explore `tlds_off ∈ [false, true]` (`flags` bit 0 = 0 or 1).
  - When `situ == true` (MoE `gate_up` with SiTU fusion):
    - Only evaluate `mmv6_cand` choices (since `mmv3`/`mmv4`/`mmv` don't support `SITU=1`!), using `situ = true` in `mmv6_spec_full` and the exact `SITU=1` grid & output buffer size (`m / 2`)!
    - Key suffix: append `"-situ"` to `tune::key` when `situ == true` so `gate_up` `SITU=1` gets its own optimal `(WAVES, XLDS, UNR, TLDS)` choice!
  - Keep `mmv3`/`mmv4` candidates intact for non-SITU (do NOT remove them, per L-004).

### 3. `engine/src/engine.rs`
- Where `SITU=1` is dispatched for MoE `gate_up`, look up the `"-situ"` tune key (or call `tune.get_or_tune(..., situ=true)`) and pass the tuned `mmv6_choice_situ` spec & grid!
- Check if any `copy` / `copy_at` calls in `forward_layer` are independent (e.g. saving residual / bank copies) and can safely be grouped inside `group_begin..group_end` with `P1`. Keep every change 100% bit-preserving!

## Verification Steps (in worker before finishing)
1. `cargo build --release --bin cherry-inkling2-vulkan`.
2. Run `selftest --device 03:00.0 --filter mmv6` (or `selftest --device llvmpipe --filter situ` / `mmv6`) to confirm `mmv6` with `WAVES=16`, `XLDS=0`, `UNR=1`, and `SITU=1` all pass bit-exact!
3. Do NOT touch `inkling2-bespoke.service` or run `bench-depth` (Architect will run `bench-depth` `n=1`/`n=4`/`n=8` + `spec-check` to verify bit-exactness and wall speedup!).
