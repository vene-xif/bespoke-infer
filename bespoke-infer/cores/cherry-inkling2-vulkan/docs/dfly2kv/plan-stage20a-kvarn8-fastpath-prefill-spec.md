# Stage 20a (`L-020a`): `N==4` Nibble Fast-Path, `kvarn8` (`N==8`), `attn_pf` LDS Axis Hoisting & DSpark Tail-Ring Support

**Target duration**: ~25–30 minutes. Run ALL commands synchronously in foreground (NEVER use `bg_*` background jobs). Always build with `--release`. Avoid emitting raw Qwen special tokens in prose.

## Scope & Exact Design

### 1. `kvarn8` (`f = 18u`, `N = 8`) + Fixed-Width `N == 4` / `N == 8` Fast Paths
- **`engine/shaders/kv.glsl`**:
  - Extend `kvn_fmt(uint f)` to `f >= 12u && f <= 18u` (`kv_nbits(f) = f - 10u`, so `18 -> 8` bits, `kvarn8`).
  - In `kvn_unpack8` (and `kvn_codes8`):
    - **`N == 4` fast path**: 8 nibbles = 1 single `u32` at `tile + row * 64 + l * 4` (`(lo >> (4u * j)) & 15u`). Zero bit-offset math, zero cross-dword branches!
    - **`N == 8` fast path**: 8 bytes = 2 `u32`s (`uvec2` at `tile + row * 128 + l * 8`, `(w0 >> (8u * j)) & 255u` for `j=0..3` and `(w1 >> (8u * (j-4))) & 255u` for `j=4..7`). Zero bit-offset math, zero cross-dword branches!
    - Keep the generic `kvn_codes8`/`kvn_unpack8` path for `N = 2, 3, 5, 6, 7`.
- **`engine/shaders/kvarn_seal.comp`**:
  - Verify packing loop handles `N = 8` cleanly (`mask = 255u`, `N*16 = 128 B/row`, `2048*8 = 16384 B` codes + `1024 B` axes = `17408 B` tile, exact same bytes/tok as `q8_0`!). Check any hardcoded `N <= 6` loop bounds or shift widths (e.g. `mask = (1u << N) - 1u` is fine for `N = 8`).
- **Rust format plumbing (`engine/src/kv.rs`, `engine/src/engine.rs`, `engine/src/selftest.rs`)**:
  - Add `KVarN8` (`18`, name `"kvarn8"`) wherever `KVarN6` (`16`, `"kvarn6"`) is parsed/mapped/sized.
  - Extend `selftest.rs` `kvarn_rt` and KVarN attention tests (`attn2`, `attn3`, `attn_pf`) to cover `fmt 18` (`kvarn8`) alongside `12, 14, 15, 16`! Verify `kvarn q8` round-trip SNR (dB) and 0 mismatches.

### 2. `attn_pf.comp` Per-Tile LDS Axis Hoisting (Fix 131k `--chunk 512` TDR)
- Currently `attn_pf.comp` calls `kvn_row8` per key without hoisting `Ak`/`Bk`/`Cv`, causing 131k KVarN prefill with `--chunk 512` to exceed `amdgpu`'s 10s TDR timeout (482s vs 335s for `q6_0`).
- Optimize KVarN reads in `attn_pf.comp` by caching/staging the 128-token tile's per-channel axes (`Ak`/`Bk` for K, `Cv` for V) once per 128-key tile in LDS (or per-tile register cache, matching `attn3.comp`), plus using the new `N==4`/`N==8` fast paths.
- Verify `selftest --filter kv` (`attn_pf kvarn fmt 12, 14, 15, 16, 18`: 0 mismatches) AND verify 131k `kvarn6` & `kvarn4` prefill succeeds with `--chunk 512` (no TDR!) and measure prefill time + 32k/131k decode latency for `kvarn4`, `kvarn8`, `kvarn6`!

### 3. DSpark Speculation Compatibility with KVarN (`kv_tail` Ring & `sealed` Safety)
- Audit how `spec_draft`, `spec_verify`, `spec_commit`, `seal_after`, `kv_tail`, and `DraftSnap` interact when one or more full-attention slots use KVarN:
  - Check whether `spec-check` and `spec-mt` already work with `CHERRY_KV='full=kvarn6'` and `CHERRY_KV='s0:q6_0/q6_0,s3:kvarn5/kvarn4,s4:kvarn5/kvarn5,s5:kvarn5/kvarn4,s6:kvarn5/kvarn4,s7:kvarn4/kvarn4,swa:q8_0/q8_0'` (mixed block-32 + KVarN!).
  - Fix any issue where speculative draft/verify overwrites unsealed `kv_tail` entries, prematurely advances `sealed` on rejected tokens, or breaks `spec-check` / `spec-mt` losslessness (`max |dlogit| 0.00e0`, 0 mismatches)!
  - Also verify `state-check` and `park-check` (detaching/parking/unparking/forking) with a KVarN slot active (if `park`/`unpark` needs to preserve the unsealed `kv_tail` window or only supports `tail_cap` cleanly, ensure it's bit-exact!).

### 4. Verification & Commit
- Build `--release` and run:
  1. `selftest` (full, incl. `kvarn_rt` q4/q6/q8 and `attn2`/`attn3`/`attn_pf` fmt `12,14,15,16,18` — 0 mismatches).
  2. Quick KL check (`short` + `long`) for `kvarn8` vs `q8_0` vs `bf16` ref (delete `.f32` dumps after comparing!).
  3. 32k & 131k decode speed check (`--chunk 512`!) for `kvarn4` (verify `N==4` fast-path speedup!) and `kvarn8` vs `q8_0` / `balanced`.
  4. `spec-check ref/long.tokens` + `spec-mt ref/long.tokens` + `state-check` + `park-check` with BOTH default `balanced` (1,088 pages) AND a mixed KVarN recipe (`0` mismatches, `max |dlogit| 0.00e0`).
- Log `L-020a` in `engine/LOG.md` and commit cleanly on `inkling/aux` (do NOT deploy yet — `L-020b` AutoQuant sweep comes next!).
- Return a concise report with `kvarn8` SNR/KL, `kvarn4` fast-path 32k/131k speed, `attn_pf` `--chunk 512` 131k prefill result, and KVarN `spec-check`/`spec-mt` verification.
