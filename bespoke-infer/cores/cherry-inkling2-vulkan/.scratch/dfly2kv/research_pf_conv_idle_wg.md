# conv idle-WG headroom (cherry-inkling2-vulkan, prefill)

Shader: `engine/shaders/conv.comp` (local_size_x=256) + `conv_kv_fused.comp` (local_size_x=64). Dispatch site: `Engine::conv` / `conv_mode` / `conv_kv_fused_mode` in `engine/src/engine.rs`.

## Geometry
- conv.comp: grid `(ceil(ch/256), n, 1)`. ch=D=2304 -> 9 WG/channel-tile x n rows; ch=1024 -> 4 WGs x n.
- conv_kv_fused.comp: grid `(2*ceil(C/128)=16, n, 1)`, 64 lanes, 128 ch/WG (K+V streams).
- Mode 0 (compute out) uses grid.y=n (every row produces output) -> well utilized.
- Mode 1 (commit state) with `conv_rungrid` (default on, prefill) uses grid.y=nrun (<=64); legacy path grid.y=n with `if (i != 0) return` -> `(n-nrun)*ceil(ch/256)` WGs do nothing.

## Bytes (n=2048, single sequence, top_k=8)
Per visit (K/V fused + post-attn + post-FFN, mode0+mode1):
- mode0 dominates: post-FFN MoE-combine path `(4n-6)*ch*2*k*4` for dn+rw = 1.21 GB; +post-attn 0.17 GB + K/V 0.15 GB.
- Total per visit ~1.62 GB; mode1 adds ~0.57 MB.
- 384 visits (8 rounds x 48 slots) => ~623 GB mode0 traffic.
- Implied throughput 623 GB / 49.7 ms = 12.6 TB/s >> 512 GB/s roofline: conv is cache/dispatch bound, not DRAM bound (Infinity Cache absorbs dn/rw; state/weight working sets are small). DRAM tuning will not help.

## Idle-WG waste
- Separate mode1 commit dispatches launch nrun*ceil(ch/256) WGs (e.g. 9-18 WGs) -> very low occupancy + per-dispatch launch overhead; ~6 such dispatches/visit.
- Legacy/non-prefill mode1 launches n WGs but only nrun commit -> `(n-nrun)*ceil(ch/256)` idle WGs (up to 18k for n=2048).
- This overhead is the 10-15 ms headroom; not raw bytes.

## Proposed minimal, bit-exact optimization
Fold the state commit into mode0: augment `conv.comp` (and `conv_kv_fused.comp`) mode0 so the workgroup handling row 0 of a sequence (`i == 0`) performs the commit for that sequence after computing its output (commit reads the same x/state taps; accumulation order of y unchanged). Then in `engine.rs`:
- `Engine::conv`: dispatch mode0 only, drop the `conv_mode(..., 1, ...)` call.
- `conv_kv_fused_mode`: dispatch mode0 only, drop mode1.
- Remove/ignore `conv_rungrid_y` for mode1 (no separate commit dispatch).
Bit-exact: commit is the same function, same inputs, same state layout; only dispatch scheduling changes. No change to xs[] accumulation or output. Saves ~6 dispatches/visit x 384 visits (~2300 tiny dispatches) -> realistic 10-15 ms.

VGPR/LDS budget: commit needs `h[3]` + loop locals, already present; no additional LDS; mode0 already holds xs[4]/o; peak VGPRs rise slightly (a few scalars) but stay within the existing wave32 occupancy (conv.comp has no LDS and is register-light). No new barriers needed because commit reads x/state, not y.

Do NOT revive `CHERRY_CONV_PRECOMBINE_N` / `conv_pf_fused.comp` (dead end, +200 ms: serializes the 256-channel walk into one WG per run). Keep `conv_precombine.comp` for n<=1024 MoE-combine convs.

## Files
- `engine/shaders/conv.comp`: mode0 commit-when-i==0.
- `engine/shaders/conv_kv_fused.comp`: same in `conv_row`/commit path.
- `engine/src/engine.rs`: `conv`, `conv_mode` loop, `conv_kv_fused_mode` drop mode1 dispatch.