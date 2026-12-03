# Plan: Wire `conv_kv_fused.comp` into `engine.rs` & `selftest.rs` (Decode P2.1)

## Context
`engine/shaders/conv_kv_fused.comp` has already been written and verified **bit-identical** against `conv.comp` on the RX 6900 XT across all 6 cases (`SWA static`, `full-attn dynamic`, `mode 0/1/2`, `hist`, `C=1024`, `C=2304`).
Do NOT touch `mmv6_moe_dedup.comp`, `router_dedup.comp`, or `mmv6_ksplit.comp` (owned by other concurrent workers).

## Files to Modify
1. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs`

## Exact Specification
1. Read the push-constant layout at the top of `engine/shaders/conv_kv_fused.comp` (exact 128-byte scalar layout: `xk, yk, wk, dynk, xv, yv, wv, dynv, state, tick, hist` u64s, `C, coffk, coffv, sstride, ld, ldd, hd, mode` u32s, `normk, normv` f32s).
2. In `engine.rs`:
   - Add toggle `fn conv_kv_fuse() -> bool { std::env::var("CHERRY_NO_CONV_FUSE").is_err() }` (ON by default, opt-out via `CHERRY_NO_CONV_FUSE=1`).
   - Add helper `conv_kv_fused_mode(...)` dispatching `g.pipe("conv_kv_fused", &[])` with grid `(2 * C.div_ceil(64), k.n, 1)` (verify exact grid dimensions in `conv_kv_fused.comp`!).
   - At the K/V short-conv call site (`L1088` in `forward_layer`, around lines 2223-2231 where `conv_mode` is called twice for K and V with `ConvIn::default()`):
     - When `conv_kv_fuse()` is true, replace the `group_begin_t("L1088")` + 2 `conv_mode` calls + `group_end` with ONE `conv_kv_fused_mode` dispatch!
     - Keep the `CHERRY_NO_CONV_FUSE=1` fallback path calling the original 2 `conv_mode` dispatches for clean A/B benchmarking!
3. In `selftest.rs`:
   - Add a `conv_kv_fused` selftest (matching `--filter conv_kv_fused`) that runs `conv_kv_fused` vs two `conv` dispatches (both SWA `hd=0` and full-attn `hd=128`, `mode=2`) and asserts `0` bit-differences on `yk`, `yv`, `state`, and `hist`!

## Verification (in worker)
1. `cargo build --release --bin cherry-inkling2-vulkan`.
2. Run `selftest --device llvmpipe --filter conv_kv_fused` (or `--device 03:00.0 --filter conv_kv_fused` — note: do NOT stop `inkling2-bespoke.service`).
3. Do NOT run full-model `bench-depth` (Architect will run `bench-depth` A/B with `CHERRY_NO_CONV_FUSE=1` vs default!).
