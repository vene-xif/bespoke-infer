# Spec: fold conv mode-1 state commit into conv mode-0 (CHERRY_PF_CONV_FOLD)

Status: implementation-ready. Scope: cherry-inkling2-vulkan, prefill only (`spec != 2`). Default OFF until GPU gate.

## 1. Goal

Eliminate the separate mode-1 conv state-commit dispatch by making the mode-0 dispatch also commit state. Saves ~6 tiny dispatches/visit × 384 visits (~2300 dispatches) and up to 18k idle workgroups on the legacy path, projected -10 to -15 ms. Bit-exact vs current mode-0 + mode-1.

## 2. Why a naive in-place fold is racy

In `conv.comp` mode 0, a row at relative index `i` (within its sequence, `r0`) reads old conv state when `i < 3`:

- `i == 0`: `conv_out` reads taps 0, 1, 2 (all three).
- `i == 1`: reads taps 1, 2.
- `i == 2`: reads tap 2.
- `i >= 3`: reads no state.

`commit(seq, ns)` writes taps 0..2. For `ns >= 3` it reads only `x` inputs; for `ns < 3` it also reads old state (wrap case). A commit issued by the `i == 0` workgroup writes the same state words that `i == 1` and `i == 2` workgroups may still read. Vulkan provides no cross-workgroup barrier inside one dispatch, and workgroups may execute in any order, so an in-place write can land before those reads. Therefore the brief's "commit after row 0's output, no new barrier" is **not** race-free for `n >= 2`. Any correct single-dispatch fold must remove the read/write overlap in memory.

## 3. Race-free design: read-old / write-new generations

Allocate conv state as **two generations** per card:

- `conv` buffer size `2 * 48 * nres * 3 * CONV_C * 4` bytes.
- Generation `g ∈ {0,1}` selects the read (old) state: `read_base = conv.addr + g * (48*nres*3*CONV_C*4) + v.conv * nres * 3 * CONV_C * 4`.
- Mode-0 reads from `read_base` and commits to `write_base = conv.addr + (1-g) * (48*nres*3*CONV_C*4) + v.conv * nres * 3 * CONV_C * 4`.
- Readers and the commit never touch the same generation, so no cross-workgroup ordering is required.
- Generation flip happens once per pass, after `host_barrier` (end of `record_into`), only when the fold was actually used. Decode/speculative paths (`spec == 2`) keep `g` unchanged and commit in place to the current generation (fold never active there).

Memory cost: ~2× conv state (~61 MiB at nres=8). Acceptable.

## 4. Shader changes

### `engine/shaders/conv.comp`

Push block: add `uint64_t statew;` (write/commit base) immediately after `state`. New size 120 B? (existing 112 + 8 = 120) ≤ 256. Add constant:

```glsl
layout(constant_id = 1) const uint FOLD = 0u;
```

`commit()` target becomes `p.statew` when `FOLD != 0` (the engine sets `statew = write_base` in folded mode and `statew = 0` otherwise). In `main()`, mode 0:

```glsl
if (p.mode == 0u) {
    conv_out(r, r0, seq, i, c);
    if (FOLD != 0u && i == 0) commit(r0, seq, ns, c);  // reads x/state read base, writes statew
}
```

Mode 1 and mode 2 bodies unchanged. `state` (read base) is used by `past()`.

### `engine/shaders/conv_kv_fused.comp`

Same change: add `statew` after `state` in push block; add `FOLD` constant; in mode 0, after `conv_row(...)`, when `FOLD != 0u && i == 0` run both streams' `commit(...)` to `statew` (K then V, disjoint channel ranges, unchanged order).

Pipe specialization changes from `&[rungrid]` to `&[rungrid, fold]`.

## 5. Engine changes (`engine/src/engine.rs`)

### Arms / replay bit

```rust
const ARM_PF_CONV_FOLD: u32 = 1 << 29;
```

```rust
fn pf_conv_fold() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| cfg01_default("CHERRY_PF_CONV_FOLD", false));
    *ON
}
```

Default `0` (false) until GPU gate; strict 0/1 like other flags.

In `arms_for`, add (prefill only):

```rust
if pf_visit(k) && k.spec != 2 && pf_conv_fold() {
    a |= ARM_PF_CONV_FOLD;
}
```

This prevents a CB recorded under the fold from replaying when the toggle flips.

### Card state

Add to `Card`:

```rust
pub conv_gen: usize,  // 0 or 1, read generation
```

Initialize `0`. Allocate `conv` as `2 * 48 * nres * 3 * CONV_C * 4`.

`conv_state(v)`:

```rust
let total = 48 * self.c.nres * 3 * CONV_C * 4;
self.c.conv.addr + (self.conv_gen as u64) * (total as u64)
    + (v.conv * self.c.nres * 3 * CONV_C * 4) as u64
```

Add `conv_gen_flip()` toggling `0 ↔ 1`.

### Fold predicate

```rust
fn pf_conv_fold_active(k: &K) -> bool {
    pf_visit(k) && k.spec != 2 && pf_conv_fold() && !k.emu && !k.prof
}
```

(`spec != 2` is the parity gate.)

### `conv()` and `conv_kv_fused_mode` paths

In `conv()` (prefill large-`n` branch), after the optional precombine block:

- If `pf_conv_fold_active(k)`:
  - dispatch mode 0 only with `FOLD=1`, `statew = write_base` (i.e. `conv_state` of the *other* generation; compute before flip).
  - set `self.fold_used_this_pass = true`.
- Else: current `conv_mode(...,0,...)` + `conv_mode(...,1,...)`.

In `conv_kv_fused_mode` (called with `only`), the engine calls it twice today (mode 0 then mode 1) via `conv_kv_fused_mode(..., 0, ...)` and `(..., 1, ...)`. Folded path: call once with `only = 0`, `FOLD=1`, `statew = write_base`; set flag. Legacy: keep two calls.

`conv_mode`/`conv_kv_fused_mode` push `statew`:
- folded mode-0 call: `statew = other_generation_base(v)` (read base of generation `1 - conv_gen`).
- all other calls (mode 1, mode 2, non-fold): `statew = 0` (mode-0 commit disabled; mode-1/2 commit to `state`).

`conv_rungrid` / `conv_rungrid_y` unchanged; folded path does not use rungrid for commit (mode 0's grid is `n`), and `ARM_CONV_RUNGRID` still applies to legacy mode-1 dispatches when fold is off.

### Generation flip

Add `fold_used_this_pass: bool` to `Engine`, reset at start of `run()`. At end of `record_into`'s `host_barrier` (or in `run()` after the pass completes), if `fold_used_this_pass && pf_conv_fold()`, call `conv_gen_flip()`. Only flip on prefill passes; `spec == 2` never sets the flag.

### Push layout assertions

Update `assert_eq!(push.0.len(), ...)`:
- conv.comp: 112 → 120.
- conv_kv_fused.comp: 144 → 152.

## 6. Parity / gating

- `spec == 2` (speculative verify) never folds: state commit stays in mode 1/2, preserving rewind (`conv_hist`, `conv_rewind.comp`) and rollback. `spec != 2` is a hard gate in both the predicate and `arms_for`.
- `CHERRY_PF_CONV_FOLD` defaults to 0; enabling requires a GPU gate (selftest + spec-check + paired bench) before default flip, matching the repo's ROI adoption rule.
- When fold is off, no behavior change: same dispatches, same state layout, generation 0 only.

## 7. Non-vacuous bit-exact selftest

New filter `conv_pf_fold` in `engine/src/selftest.rs`, mirroring `conv_commit_check` but comparing **folded mode-0-only** vs **reference mode-0 + mode-1**.

Coverage (single sequence unless noted):
- `n ∈ {1, 2, 3, 4, 5, 64, 2048}`.
- State history wrap/commit: include `ns < 3` runs so `commit` exercises `past()` (wrap), and `ns >= 3` runs (normal commit). For `n <= 8`, also compare the L-006 `hist` block (commit + history) bit-for-bit.
- Multi-run layouts for `n = 5, 12` (2–3 runs) to cover run boundaries.
- K/V fused twin for `n ∈ {1, 4, 64}` via `conv_kv_fused`.

Assertions:
- `y` (mode-0 output) bit-identical.
- `state` (all `3 * CONV_C` taps per resident slot) bit-identical.
- `hist` (when captured) bit-identical.
- Non-vacuity: a folded run with the commit skipped (or a short grid) must change `state`, proving the fixture detects a missing commit. (Mirror `conv_commit_check`'s `short_ok`.)

Failure if any bit differs or the non-vacuity check passes silently.

## 8. Acceptance

- `cargo build --release` clean.
- `selftest --filter conv_pf_fold` → 0 bit diffs for all listed `n`.
- `spec-check` KL unchanged vs pre-fold binary on prefill widths.
- Paired fresh-process `bench-ram 32768` A/B shows -10 to -15 ms when `CHERRY_PF_CONV_FOLD=1`.
- No change to `spec == 2` outputs (rewind still restores state).