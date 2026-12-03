# Plan: Wire `mix_a_conv.comp` into `engine.rs` & `selftest.rs` (Decode + Verify P0: −93 Dispatches & −93 Barrier Epochs)

## Context & Verified Shader
`engine/shaders/mix_a_conv.comp` (already committed on `main @ dd0efb1`) has been verified **0 bit-differences** across `b.x[0..n]`, full conv state, L-006 `hist`, and all `n * 540` `mix_a` partials on the RX 6900 XT for `n = 1, 4, 8` (both post-attn `flags=1` and post-FFN `flags=3` routed-expert combine).

## Files to Modify (ONLY `.rs` files — do NOT touch any shader files or the service!)
1. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs`

## Exact Specification (Read `engine/shaders/mix_a_conv.comp` push-constant layout — 176 bytes — and `decode_non_gemv_plan.md` lines 67-126 first!)
1. **`engine/src/engine.rs`**:
   - Add toggle `fn mix_conv_fuse() -> bool { std::env::var("CHERRY_NO_MIX_CONV").is_err() }` (ON by default for `n == 1` AND single-sequence `n <= 8` verify when `!k.pf() && !dump` and static taps `hd == 0`; opt-out `CHERRY_NO_MIX_CONV=1` for clean A/B!).
   - Define a small struct `PendingConv` holding the deferred post-attn or post-FFN conv parameters (layer/slot, `cx`, `cy`, `cw`, `dn`, `rw`, `state`, `hist`, `coff`, `norm`, `flags`, `k_exp`).
   - Add helper `K::mix_a_conv(...)` dispatching `g.pipe("mix_a_conv", &[])` with grid `(1, 9, 1)` (exact 176-byte scalar push matching `mix_a_conv.comp`!).
   - Gate the fusion strictly on the shader's exact caller contract:
     - `mix_conv_fuse() && !k.pf() && !dump && k.n <= 8 && single_seq` (where `single_seq` means `k.n == 1` OR `spec == 2 && runs1` — i.e., guaranteed single sequence where `tick_n == row_nseq(tick, 0)`! For `n == 1`, `tick_n == 1` is ALWAYS single-sequence; for `n = 2..8`, gate on `k.spec == 2 && runs1` just like `conv_mode`'s `grid.y = 1` fast path!).
   - **Post-attn conv → FFN depth mix (`48` visits)**:
     - Instead of dispatching `conv` at the post-attn site, pass `PendingConv` into the immediately following FFN `mixes(...)` call (remember: if `start` is true, the `b.x -> mbb.b[...]` copy STILL runs before the conv, and `PendingConv` has `flags = 0` no-acc, matching `conv`!).
     - Inside `mixes(...)`, when `pending_conv` is `Some(pc)` and `mix_a` runs on the slot reading `b.x` (`cy`), dispatch `mix_a_conv` instead of `mix_a` (note: if `mixes(...)` has 2 items `[msg_mix, am]`, `msg_mix` reads only `bank_*` while `am` reads `b.x`, so ONLY `am` uses `mix_a_conv` — check exact state slots!).
   - **Post-FFN conv → next visit's attention depth mix (or final depth mix) (`45` visits)**:
     - Thread `pending_conv: Option<PendingConv>` across visits in `record_into`:
     - **MANDATORY FLUSHES** (flush `pending_conv` with the old `self.conv(...)` dispatch BEFORE any reader of `b.x` that is NOT `mix_a_conv`!):
       1. Before `tap_cap` (`tap_cap` reads `b.x` on tap layers when drafting is active — check exact slot list `[5, 29, 47]` or whenever `tap_cap` fires!).
       2. Before `pre_out` copy (slot 5) and bank saves (slots 17 and 35)!
       3. At the start of any visit whose `attn_res_query.weight` is absent (`rq.is_none()`), because the `rmsnorm` branch reads `b.x` directly!
       4. Before the final mix if final mix doesn't consume it (or let the final mix consume it — flushing before final mix only costs 1 dispatch out of 93 and is super clean!).
     - Whenever `pending_conv` is consumed by `mix_a_conv`, set `pending_conv = None`!
     - Assert `pending_conv.is_none()` at the end of `record_into` so a deferred conv can NEVER be silently dropped!
2. **`engine/src/selftest.rs`**:
   - Add `--filter mix_a_conv` selftest comparing `mix_a_conv` vs `conv` + `mix_a` on `n = 1` and `n = 4` (post-attn `flags=1` and post-FFN `flags=3`), asserting **0 bit-differences** on `b.x`, `state`, `hist`, and all partials!

## Verification (in worker)
1. `cargo build --release --bin cherry-inkling2-vulkan`.
2. Run `selftest --device 03:00.0 --filter mix_a_conv` (0 bit-differences!).
3. Do NOT stop `inkling2-bespoke.service` or run `bench-depth` / `spec-check` (Architect will run `bench-depth` A/B + `spec-check`!).
