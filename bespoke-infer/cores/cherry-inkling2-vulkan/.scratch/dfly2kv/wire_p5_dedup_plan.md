# Plan: Wire P5 Bit-Exact MoE Dedup (`router_dedup.comp` + `mmv6_moe_dedup.comp` for `NVFP4` `gemm_down`, `n=2..8`)

## Context & Verified Micro-Benchmarks (RX 6900 XT)
- `engine/shaders/router_dedup.comp`: passed 576/576 RX 6900 XT GPU differential dispatches bit-identical to `router.comp` (and cleared adversarial audit `shader_audit.md`).
- `engine/shaders/mmv6_moe_dedup.comp`: passed 66/66 RX 6900 XT GPU differential cases `0 bit-different` (`0` VGPR spills), and on cold DRAM (`365 MB > 128 MB IC`) beat production `mmv6` (`3001`) by **2.17×** (32 pairs, `n=4`: `0.260 → 0.120 ms`) and **2.23×** (64 pairs, `n=8`: `0.506 → 0.227 ms`) on **`NVFP4` (`FMT=11`, `gemm_down`)** with `MAXR=4, WAVES=2`! (`IQ3_XXS` `FMT=9` was 1.00× parity, so route ONLY `FMT=11` `gemm_down` — or opt-in `CHERRY_MOE_DEDUP_GU=1` for `gate_up` A/B!).

## Files to Modify (ONLY `.rs` files — do NOT touch other workers' shader files!)
1. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs`

## Exact Specification

### 1. `engine/src/engine.rs`
- Read the exact push-constant layouts at the top of `engine/shaders/router_dedup.comp` (100 bytes) and `engine/shaders/mmv6_moe_dedup.comp` (128 bytes) before coding!
- Add toggles:
  - `fn moe_dedup_on() -> bool { std::env::var("CHERRY_NO_MOE_DEDUP").is_err() }` (ON by default for `2 <= self.n <= 8` on `NVFP4` `gemm_down`!)
  - `fn moe_dedup_gu() -> bool { std::env::var("CHERRY_MOE_DEDUP_GU").is_ok_and(|v| v == "1") }` (opt-in for `gate_up` A/B).
- Allocate dedicated small scratch buffers in `Bufs` (with `rdone_dedup` explicitly zero-initialized ONCE at boot, NEVER shared with `router_fused`'s `rdone`!):
  - `dedup_rdone`: 4 bytes (`u32`, zeroed at boot)
  - `dedup_items`: `(4 + 3 * 128) * 4 = 1,552` bytes (rounded up to 2048 bytes)
  - `dedup_items_dn`: `4 * 4 = 16` bytes (rounded up to 64 bytes)
  - `dedup_list`: `64 * 4 = 256` bytes
- At the router call site (when `2 <= self.n <= 8 && moe_dedup_on()` and `!self.pf()` and `!router_fused` — i.e., speculative verify / batched decode `n = 2..8`!):
  - Assert host invariants from `shader_audit.md`: `self.hp.n_exp == 128`, `self.hp.top_k <= 16`, `self.n * self.hp.top_k <= 64`, `maxr = 4`.
  - Compute `gx_dn = D.div_ceil(mmv6_rpw(11, true, ff) * 2)` (since `FMT=11, MAXR=4, WAVES=2` is the verified fastest config: `RPW=16`, `WAVES=2`, `16*2=32` rows/WG → `2304 / 32 = 72` WGs!) and `gx_gu = ff.div_ceil((mmv6_rpw(9, true, D) / 2) * 4)` (`WAVES=4`, `SITU=1`).
  - Dispatch `router_dedup` with grid `(self.n as u32, 1, 1)` (exact 1D grid, `y=1, z=1` per `shader_audit.md`!) in place of `router.comp`!
  - Ensure a full compute + indirect-command barrier (`rec.barrier(g)` — `Rec::sync` already includes `VK_ACCESS_INDIRECT_COMMAND_READ_BIT`!) stands between `router_dedup` and `mmv6_moe_dedup`.
- At the `gemm_down` (`ffn_down_exps`) MoE decode/verify call site:
  - When `dedup_active && t.fmt == 11` (i.e. `router_dedup` ran for this layer and `t.fmt == FMT_NVFP4`):
    - Dispatch `mmv6_moe_dedup` with spec `[11, (t.k()/32) as u32, 1, 2, 128, mmv6_rpw(11, true, t.k()), 0, 4, 0]` (`FMT=11, G, TLDS=1, WAVES=2, WG=128, RPW=16, SITU=0, MAXR=4, UNR=0`), using `rec.dispatch_indirect(g, &p, &push, &b.dedup_items_dn.sub(4, 12))`!
    - Push constants: exact 128-byte layout of `mmv6_moe_dedup.comp` (`items = b.dedup_items.addr`, `list = b.dedup_list.addr`, `xdiv = 1`, `acc = 0` or matching `mmv_moe`!).
  - If `dedup_active && moe_dedup_gu() && t.fmt == 9`: similarly allow opt-in `gate_up` `SITU=1` (`WAVES=4, MAXR=4, UNR=1`) via `b.dedup_items.sub(4, 12)`!
  - Note: for `n == 1` or `n > 8` or `CHERRY_NO_MOE_DEDUP=1`, keep the existing `router.comp` + `mmv6` path 100% untouched!

### 2. `engine/src/selftest.rs`
- Add `--filter moe_dedup` selftest running `router_dedup` + `mmv6_moe_dedup` (`FMT=11`, `n=4` and `n=8`) vs `router` + `mmv6`, asserting **0 bit-differences** on `ids`, `rw`, AND every float of `gemm_down` output!

## Verification (in worker)
1. `cargo build --release --bin cherry-inkling2-vulkan`.
2. Run `selftest --device 03:00.0 --filter moe_dedup` (0 bit-differences!).
3. Do NOT stop `inkling2-bespoke.service` or run `bench-depth` / `spec-check` (Architect will run `bench-depth` `n=4`/`n=8` A/B + `spec-check`!).
