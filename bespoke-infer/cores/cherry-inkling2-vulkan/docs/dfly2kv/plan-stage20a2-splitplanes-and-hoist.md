# Stage 20a2 (`L-020a2`): Split Bitplanes (`kvarn5`/`kvarn6`) + Algebraic Axis Hoist in `attn3.comp`

**Target duration**: ~20–25 minutes. Run ALL commands synchronously in foreground (NEVER use `bg_*` background jobs). Always build with `--release`. Avoid emitting raw Qwen special tokens in prose.

## Goal
Bring **`kvarn5`, `kvarn6`, `kvarn4`, and `kvarn8`** to full decode speed parity with (or faster than!) equivalent block-32 integer quants (`q4_0`, `q5_0`, `q6_0`, `q8_0`, `balanced`) before running the `L-020b` AutoQuant sweep.

## Two Exact Optimizations to Implement & Benchmark

### 1. Split Bitplanes for `kvarn5` (`N=5`) and `kvarn6` (`N=6`)
The tile code payload is `2048 * N` bytes (`128 rows × 16*N bytes/row`), 100% internal to `kvarn_seal.comp` and `kv.glsl`.
- **`kvarn5` (`80 B/row`)**:
  - Low plane (bytes `[0, 64)` of row): 128 × 4-bit low nibbles (`q & 15u`), packed identically to `N=4` (1 `u32` per 8 dims at `row_base + l * 4u`).
  - High plane (bytes `[64, 80)` of row): 128 × 1-bit high bits (`(q >> 4u) & 1u`), packed as 4 `u32`s (`1 byte` per 8 dims, i.e., `(U32(row_base + 64u + (l >> 2u) * 4u).v[0] >> ((l & 3u) * 8u)) & 0xFFu`).
  - Unpack 8 dims: 1 nibble `u32` + 1 byte of high bits → `q_j = ((lo >> (4*j)) & 15u) | (((hi >> j) & 1u) << 4u)`. Zero cross-dword shifts, zero dynamic indexing, exact 80 B/row!
- **`kvarn6` (`96 B/row`)**:
  - Low plane (bytes `[0, 64)` of row): 128 × 4-bit low nibbles (`q & 15u`), 1 `u32` per 8 dims at `row_base + l * 4u`.
  - High plane (bytes `[64, 96)` of row): 128 × 2-bit high pairs (`(q >> 4u) & 3u`), packed as 8 `u32`s (`2 bytes` per 8 dims, i.e., `(U32(row_base + 64u + (l >> 1u) * 4u).v[0] >> ((l & 1u) * 16u)) & 0xFFFFu`).
  - Unpack 8 dims: 1 nibble `u32` + 1 `u16` of 2-bit pairs → `q_j = ((lo >> (4*j)) & 15u) | (((hi >> (2*j)) & 3u) << 4u)`. Zero cross-dword shifts, zero dynamic indexing, exact 96 B/row!
- Update BOTH `engine/shaders/kvarn_seal.comp` (pack path for `N == 5` and `N == 6`) AND `engine/shaders/kv.glsl` (unpack path for `N == 5` and `N == 6`, plus update any CPU reference unpacker in `engine/src/selftest.rs` if `selftest.rs` unpacks `kvarn5`/`kvarn6` directly!). Keep `N == 2, 3, 7` on the generic bit-packer.

### 2. Algebraic Axis Hoist in `engine/shaders/attn3.comp` (Applies to ALL KVarN `N = 2..8`)
- **Phase 1 (K dot product)**:
  - Currently per key `t`: `v[j] = ck * (Ak[j] * q[j] + Bk[j])`, then `d0 += dot(v, Q0)`, `d1 += dot(v, Q1)`, `d2 += dot(v, Q2)`.
  - Factor out `Ak`, `Bk`, and `Ck` per 128-token tile `h`:
    - When staging `KAK[h][c]` and `KBK[h][c]` in LDS for each `u`-iteration (2 tiles `h = 0, 1`), compute:
      - `Q_AK[h][qh][c] = QS[qh][c] * Ak[c]` (or store `KAK[h][c]` and scale `Q` into registers per tile — check LDS budget first! Note `Q` has 3 heads × 128 floats = 384 floats; `2 × 384 = 768` floats = 3 KiB LDS, tiny on RDNA2's 64 KiB LDS!)
      - `Q_BK_SUM[h][qh] = sum_{c=0..127} QS[qh][c] * Bk[c]` (just 6 floats in LDS! Computed via subgroup/tree reduction across the 128 threads loading tile `h`!).
    - Inside the `l = 0..15` inner loop per key: unpack raw unsigned codes `float qf[8]` ONLY (no `Ak` multiply, no `Bk` add, no `Ck` multiply!), accumulate `d0 += dot(qf_a, Q_AK[h][0][2l]) + dot(qf_b, Q_AK[h][0][2l+1])` (and `d1`, `d2`).
    - After `l = 0..15`: ONE multiply-add per head: `s[qh] = ck * (d_qh + Q_BK_SUM[h][qh])`!
- **Phase 3 (V accumulation)**:
  - Currently per key `j`: `vf[i] = cvc[i] * (av * q[i] + bv)`, then `acc[i] += w * vf[i]`.
  - Factor out `Cv[c]` per 128-token tile:
    - Maintain per-tile register accumulators `float t_acc[8]` (zeroed on tile boundary) and `float t_wb = 0.0`.
    - For each key in the tile: `float wa = w * av; t_wb += w * bv;` and `t_acc[i] += wa * qf[i]` (pure raw-code FMA!).
    - When crossing into a new 128-token tile (or at the end of the chunk): flush `acc[i] += prev_cvc[i] * (t_acc[i] + t_wb)` ONCE per 128 keys, then reload `prev_cvc[0..7]` and reset `t_acc = 0, t_wb = 0`!

## Verification & Benchmarking
1. Build `--release` and run `selftest --filter kv` (and full `selftest`):
   - Confirm **0 failures**, `kvarn_rt` q4/q6/q8 SNR unchanged, and all `attn2`/`attn3`/`attn_pf` KVarN checks (`fmt 12, 14, 15, 16, 18`) have **0 mismatches**!
2. Run paired **32k & 131k dense decode speed benchmarks** (`CHERRY_RESERVE_MIB=768`, `--chunk 512`, 12 decode steps) for:
   - `balanced`, `q6_0`, `q8_0`, `kvarn4`, `kvarn5`, `kvarn6`, `kvarn8`.
   - Compare every KVarN format against its integer equivalent (`kvarn4` vs `balanced`, `kvarn5` vs `balanced`/`q6_0`, `kvarn6` vs `q6_0`, `kvarn8` vs `q8_0`) and against `L-018`/`L-020a` baselines!
3. Quick KL sanity check on `short.tokens` for `kvarn5` and `kvarn6` (confirming split bitplanes + algebraic hoist produce identical KL to `L-018`: `kvarn6` ~`0.00479`, `kvarn5` ~`0.00581`; delete `.f32` dumps after).
4. Verify default `balanced` regression gates (`decode-check`, `spec-check ref/long.tokens` 0 mismatches `0.00e0`).
5. Log `L-020a2` in `engine/LOG.md` + `kernel-kb`, commit cleanly on `inkling/aux` (do NOT deploy yet — `L-020b` AutoQuant sweep comes next!), and return the full before/after speed table.
