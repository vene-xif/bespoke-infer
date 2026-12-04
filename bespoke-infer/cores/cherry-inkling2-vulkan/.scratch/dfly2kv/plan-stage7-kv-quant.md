# Stage 7 (`L-007`): Full KV Cache Quantization Suite (Normal Block-32 + Beellama KVarN 2–6 bit + Variable-Length BF16 Tail + Per-Slot Config)

## Context & Goal

In `bespoke-infer/cores/cherry-inkling2-vulkan`, build the complete **KV Cache Quantization Suite (`L-007`)** on CHERRY (`RX 6900 XT`, `gfx1030`, 16 GiB VRAM), supporting both:
1. **Normal block-32 KV quantization schemas** (`± Hadamard` rotation): `bf16`, `q8_0`, `q6_0` (existing `k6`), `q5_0`, `q4_0`, `q4_1` (asymmetric), `iq4_nl` (non-linear 16-entry Gaussian LUT).
2. **Beellama KVarN family** (`kvarn6`, `kvarn5`, `kvarn4`, `kvarn3`, `kvarn2` — Sinkhorn dual-axis variance balancing over 128-token × 128-channel tiles) **plus Beellama's variable-length high-precision `bf16` recent-token tail** (`--kv-tail <T>` / `CHERRY_KV_TAIL=<T>`).
3. **Per-slot `(K_fmt, V_fmt)` configuration** across Inkling-2's **8 full-attention slots** (`Full(0..8)`) and **40 SWA slots** (`Swa(0..40)`), with exact heterogeneous byte offsets inside each 256-token pool page so **Stage 8 (`L-008` AutoQuant)** can search per-slot K/V formats with zero architectural rework.

## Hard Constraints & Standing Rules

1. **Always build and test with `--release`** (never unoptimized debug builds for inference/benchmarking). Use minimal repros when debugging.
2. **Desktop VRAM Reserve**: Preserve `CHERRY_RESERVE_MIB=768` at all times; include any `bf16` tail buffer in `Card::new` `ours` before sizing the KV pool.
3. **Disk Space**: Never write multi-GB `.f32` logit dumps to `/tmp` or `/`. Use `/mnt/off/bespoke/g2/` and delete temporary `.f32` files immediately after `cmp_logits.py`.
4. **Bespoke-Infer Rules (`CLAUDE.md`)**:
   - Every new kernel/format gets a G1 self-test in `selftest.rs`.
   - Pass G1 (`selftest`), G2 (`cmp_logits.py` vs golden & vs `bf16`-KV reference), G3 (`multi-check`, `decode-check`), G4 (`state-check` with `bf16` tail + KVarN sealed/unsealed rollback/park/unpark), and `spec-check`.
   - Record attempts in `bespoke-infer/kernel-kb/records/2026-11-25_*.md`, update `index.md` / `deadends.md`, append `L-007` to `engine/LOG.md`, and run `deploy/install.sh`.

---

## Architecture & Implementation Specification

### 1. Per-Slot `KvCfg` & Heterogeneous Page Layout (`engine/src/engine.rs`, `engine/src/kv.rs`)
- Define `KvFmtId` enum (u32 spec constant values):
  - `0 = Bf16` (256 B/head-token: 128 × u16, no scales)
  - `1 = Q8_0` (136 B/head-token: 128 B i8 + 8 B f16 scales)
  - `2 = Q6_0` (104 B/head-token: 96 B packed 6-bit + 8 B f16 scales)
  - `3 = Q5_0` (88 B/head-token: 64 B lo4 + 16 B hi1 + 8 B f16 scales, `d = amax / 15.0`, signed `q in [-15, 15]`)
  - `4 = Q4_0` (72 B/head-token: 64 B packed 4-bit + 8 B f16 scales, `d = amax / 7.0`, signed `q in [-7, 7]`)
  - `5 = Q4_1` (80 B/head-token: 64 B unsigned 4-bit `[0..15]` + 8 B f16 scales `d = (max-min)/15.0` + 8 B f16 mins `m = min`)
  - `6 = Iq4Nl` (72 B/head-token: 64 B packed 4-bit indices into `T_IQ4NL` + 8 B f16 scales, `d = amax / 127.0` using standard ggml `iq4_nl` values `[-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]`)
  - `12 = KVarN2` (40 B/head-token avg: per 128-token tile, 4096 B 2-bit codes + 1024 B axes = 5120 B)
  - `13 = KVarN3` (56 B/head-token avg: per 128-token tile, 6144 B 3-bit codes + 1024 B axes = 7168 B)
  - `14 = KVarN4` (72 B/head-token avg: per 128-token tile, 8192 B 4-bit codes + 1024 B axes = 9216 B)
  - `15 = KVarN5` (88 B/head-token avg: per 128-token tile, 10240 B 5-bit codes + 1024 B axes = 11264 B)
  - `16 = KVarN6` (104 B/head-token avg: per 128-token tile, 12288 B 6-bit codes + 1024 B axes = 13312 B)
- Define `KvCfg`:
  - `full: [(KvFmtId, KvFmtId); 8]` (K, V per full-attention slot `0..8`)
  - `swa: (KvFmtId, KvFmtId)` (K, V for the 40 SWA ring slots; SWA rings always use block-32 formats, never KVarN tiles — if a uniform KVarN shorthand like `kvarn6` is passed, full slots use `KVarN6` and SWA rings default to `Q6_0` or `Q8_0` unless overridden)
  - `rot_full: [u32; 8]` and `rot_swa: u32` (3-bit Hadamard mask: bit 0 = Q, bit 1 = K, bit 2 = V; Note: Q and K must agree on bit 0/1! Default: Hadamard ON for `Q6_0/Q5_0/Q4_0/Q4_1/Iq4Nl`, OFF for `Bf16/Q8_0/KVarN*`, overridable via `CHERRY_KV_ROT` / `AUX_KV_ROT`).
  - `tail: usize` (variable-length `bf16` recent-token tail length for full-attention slots, default `0` for pure block-32 and `256` when any full slot uses KVarN, overridable via `--kv-tail <T>` / `CHERRY_KV_TAIL=<T>`). Must be `0` or a multiple of `128` (or any `T >= 16` for block-32; for KVarN, `T >= 144` so a full 128-token tile + 16-token rollback slack always fits in the tail!).
- **Heterogeneous page layout**:
  - For each full slot `s in 0..8`, compute `slot_off[s]` (16-byte aligned) and `slot_bytes[s] = pair_bytes(full[s], PAGE)`.
  - `page_bytes = sum_{s=0..8} slot_bytes[s]`.
  - Pass `slot_off[s]` and `page_bytes` to `kv_commit`, `attn3`, `attn2`, `attn_pf`, and `kvarn_seal` (e.g. via push constants or a tiny 16-word constant buffer in BAR) instead of assuming uniform `slot * pair_bytes(PAGE)`!
- **CLI / Env Parsing (`CHERRY_KV` / `--kv`)**:
  - Uniform shorthands: `bf16`, `k8v8`, `k6v6`, `k8v6`, `k6v8`, `k5v5`, `k4v4`, `k4_1v4_1`, `kiq4viq4`, `k8v4`, `k6v4`, `kvarn6`, `kvarn5`, `kvarn4`, `kvarn3`, `kvarn2`, plus `k<K>v<V>` general parser (e.g. `kvarn4_v4`, `kiq4_vq4_0`, `k6_v5`, etc.).
  - Per-slot spec / JSON recipe: `@path/to/recipe.json` or `full=f0k:f0v,...,f7k:f7v;swa=sk:sv;tail=256`.

### 2. Normal Block-32 KV Kernels (`kv.glsl`, `kvq.comp`, `kv_commit.comp`, `attn3.comp`, `attn2.comp`, `attn_pf.comp`)
- Extend `kv.glsl` specialization constants `KQ` and `VQ` to support `Bf16 (0)`, `Q8_0 (1)`, `Q6_0 (2)`, `Q5_0 (3)`, `Q4_0 (4)`, `Q4_1 (5)`, `Iq4Nl (6)`.
- For `Iq4Nl`, embed the 16-entry `const float IQ4NL_TAB[16]` directly in `kv.glsl` (or pass `tabs`), and quantize in `kvq.comp` by nearest codebook lookup (`d = amax / 127.0`, binary search or unrolled 16-way compare).
- For `Q4_1`, store 8 B of f16 scales (`d`) and 8 B of f16 mins (`m`) in the 16-byte scale area (`kv_scale` stride = 16 B for `Q4_1`, 8 B for `Q8_0/Q6_0/Q5_0/Q4_0/Iq4Nl`, 0 B for `Bf16`). Dequantize as `q * d + m`.
- For `Q5_0`, store 64 B low nibbles + 16 B high bits (1 bit per dim, packed as 4 dwords per 128 dims) + 8 B f16 scales.
- Update `kvq.comp`, `kv_commit.comp`, `attn3.comp`, `attn2.comp`, and `attn_pf.comp` so every normal block-32 format works in both prefill and decode (and SWA rings).
- Ensure `attn3.comp` keeps fast vectorized 16-byte / 8-byte loads for `Q4_0`, `Q4_1`, `Q5_0`, `Iq4Nl`, `Bf16` (not scalar byte loops).

### 3. Variable-Length High-Precision `bf16` Recent-Token Tail (`engine.rs`, `kv.rs`, `kv_tail.comp`, `attn3.comp`, `attn_pf.comp`)
- Reference: Beellama's variable-length BF16 recent-token tail + JunkInfer's ring-window design.
- When `cfg.tail > 0`:
  - Allocate `tail_buf` per resident sequence slot: `[nres][8 full slots][2 planes (K,V)][tail_cap][8 heads][128 bf16]` where `tail_cap = (cfg.tail + 128 + 16).next_multiple_of(128)` (the extra slack holds a pending 128-token tile being accumulated before sealing plus rollback margin!).
  - Track per-resident sequence `sealed_end[res]: usize` (always a multiple of 128 when KVarN is used, or `pos_len.saturating_sub(cfg.tail)` for block-32 formats).
  - **Write path**: Every full-attention token at position `pos` is written into `tail_buf` at ring index `pos % tail_cap` as exact `bf16` (after `qkvr`, before quantization).
  - **Seal path**:
    - For **block-32 formats with `tail > 0`**: `kv_commit` can still write the quantized cell into the pool page at `pos` immediately (or seal on exit from tail), while attention reads `[0, tail_start)` from the quantized pool pages and `[tail_start, base)` from `tail_buf` (exact `bf16`)! Writing the quantized cell at commit time means `rollback` / `park` / `unpark` is trivial and zero-overhead for block-32 + tail!
    - For **KVarN formats**: KVarN requires a complete 128-token tile `[128*t, 128*(t+1))`. After a committed pass (or verify commit), whenever `committed_len >= sealed_end + 128 + cfg.tail.max(16)`, dispatch `kvarn_seal.comp` for every newly sealable 128-token tile `[128*t, 128*(t+1))`, reading the 128 × 128 `bf16` rows from `tail_buf` and writing the sealed KVarN tile into the pool page (tile `t & 1` of page `t >> 1`).
  - **Attention read path** (`attn3`, `attn2`, `attn_pf`):
    - Pass `tail_buf`, `tail_cap`, and `sealed_end` (per row in tick or per-sequence) to attention.
    - For `key < sealed_end`: read from the quantized pool page (block-32 or KVarN).
    - For `sealed_end <= key < base`: read exact `bf16` from `tail_buf` at `key % tail_cap`!
    - For `key >= base`: read from the current batch `bkv` (or `bf16` batch buffer).
  - **State save / restore / rollback / fork (`kv.rs`)**:
    - Include `tail_buf` (and `sealed_end`) in `state_bytes()` / `copy_state()` so `park`, `unpark`, `checkpoint`, `rollback`, and `fork` are **100% bit-exact** (verified by G4 `state-check`)!
    - On rollback to `pos < sealed_end`: if KVarN is used, either unseal (`kvarn_unseal.comp`) the affected tiles back into `tail_buf` or ensure checkpoints record `sealed_end` and restore `tail_buf` cleanly (note: full pool pages `< pos / 256` are already immutable!).

### 4. Beellama KVarN Family (`kvarn6`, `kvarn5`, `kvarn4`, `kvarn3`, `kvarn2`)
- Reference: `/mnt/off/30-work/2026-10_aux1-gfx803-inference/github/junkinfer/engineering-SIREN/current/features/kvarn6-kv-cache.md` and Beellama (`Anbeeld/beellama.cpp`).
- **Tile layout** (128 tokens × 128 channels, 1 KV head; 2 tiles per 256-token page):
  - `codes`: `128 rows × (128 * N / 32) u32 words` (bit-packed `N`-bit unsigned integers `[0 .. (1<<N)-1]`):
    - `N = 6`: 24 u32/row (96 B/row, 12,288 B/tile)
    - `N = 5`: 20 u32/row (80 B/row, 10,240 B/tile)
    - `N = 4`: 16 u32/row (64 B/row, 8,192 B/tile)
    - `N = 3`: 12 u32/row (48 B/row, 6,144 B/tile)
    - `N = 2`: 8 u32/row (32 B/row, 4,096 B/tile)
  - `axes` (1,024 B/tile, immediately following `codes`):
    - **K tile**: `Ak f32[128]` (512 B) + `Bk f16[128]` (256 B) + `Ck f16[128]` (256 B), reconstructing `K[t][c] = Ck[t] * (Ak[c] * x + Bk[c])`.
    - **V tile**: `Cv f32[128]` (512 B) + `Av f16[128]` (256 B) + `Bv f16[128]` (256 B), reconstructing `V[t][c] = Cv[c] * (Av[t] * x + Bv[t])`.
- **`kvarn_seal.comp`** (one workgroup of 256 threads per `(tile, kv_head, K/V)`):
  1. Load `128 × 128` `bf16` values from `tail_buf` into `shared float16_t mat[128][129]` (odd stride avoids LDS bank conflicts; 33,024 B fits RDNA2 64 KiB LDS easily). Initialize `row_s[128] = 1.0`, `col_s[128] = 1.0`.
  2. Run `16` Sinkhorn dual-axis RMS balancing iterations:
     - Equalize column RMS (`c = 0..127`): compute `rms_c = sqrt(mean_t mat[t][c]^2 + 1e-8)`, divide column by `rms_c`, multiply `col_s[c] *= rms_c`.
     - Equalize row RMS (`t = 0..127`): compute `rms_t = sqrt(mean_c mat[t][c]^2 + 1e-8)`, divide row by `rms_t`, multiply `row_s[t] *= rms_t`.
  3. Per-column (for K) or per-row (for V) affine `N`-bit quantization over the balanced matrix:
     - For **K** (per-channel min/max across the 128 tokens, matching `K[t][c] = Ck[t] * (Ak[c] * q + Bk[c])`):
       - `mn = min_t mat[t][c]`, `mx = max_t mat[t][c]`, `step = (mx - mn) / float((1<<N) - 1)`.
       - `q[t][c] = clamp(round((mat[t][c] - mn) / step), 0, (1<<N)-1)`.
       - Store `Ak[c] = col_s[c] * step` (f32), `Bk[c] = col_s[c] * mn` (f16), `Ck[t] = row_s[t]` (f16).
     - For **V** (per-token min/max across the 128 channels, matching `V[t][c] = Cv[c] * (Av[t] * q + Bv[t])`):
       - `mn = min_c mat[t][c]`, `mx = max_c mat[t][c]`, `step = (mx - mn) / float((1<<N) - 1)`.
       - `q[t][c] = clamp(round((mat[t][c] - mn) / step), 0, (1<<N)-1)`.
       - Store `Cv[c] = col_s[c]` (f32), `Av[t] = row_s[t] * step` (f16), `Bv[t] = row_s[t] * mn` (f16).
  4. Pack `q[t][c]` into `codes` at `N` bits per value.
- **Decode & Prefill Attention for KVarN (`attn3_kvarn.comp` or integrated into `attn3.comp` + `attn_pf_kvarn.comp` or `kvarn_mat` materialize)**:
  - **Decode (`attn3_kvarn.comp`)**: Each workgroup processes 1..4 tiles (128..512 keys) of KVarN:
    - Loads `Ak[0..128]` and `Bk[0..128]` once per tile into LDS, pre-multiplies `QA[h][c] = Q[h][c] * Ak[c]` and computes `bqt[h] = sum_c Q[h][c] * Bk[c]` once per tile!
    - Phase 1: Unpacks `N`-bit codes for each key `t in 0..128`, dots with `QA[h]`, adds `bqt[h]`, multiplies by `Ck[t]`, adds `rel_bias`!
    - Phase 2: Standard softmax over the tile's keys.
    - Phase 3: Accumulates `sum_t p[t] * (Av[t] * q[t][c] + Bv[t])` and multiplies by `Cv[c]` once per tile!
    - Notice how fast this is: `QA` and `bqt` are computed **once per 128 keys**, and `Cv[c]` is applied **once per 128 keys**!
    - Support mixed K/V (e.g. K = `KVarN4`, V = `Q4_0` or K = `Q6_0`, V = `KVarN4`) cleanly so Stage 8 can mix KVarN and block-32 freely!
  - **Prefill**: For KVarN slots during prefill (when `sealed_end > 0`), either read KVarN tiles directly in `attn_pf` OR materialize sealed KVarN tiles into a small scratch `bf16`/`q8_0` buffer (or tile-wise in `attn_pf`) — pick whichever is cleaner and faster, and test with `cmp_logits.py`!

---

## Verification & Benchmark Plan

1. **G1 (`selftest`)**:
   - Add unit tests in `selftest.rs` comparing GPU vs CPU reference for:
     - Every block-32 format (`bf16`, `q8_0`, `q6_0`, `q5_0`, `q4_0`, `q4_1`, `iq4_nl`) quantize + attention (`attn3` & `attn_pf`).
     - Every KVarN bit-width (`kvarn6`, `kvarn5`, `kvarn4`, `kvarn3`, `kvarn2`): `kvarn_seal` Sinkhorn balancing + bit-packing + `attn3_kvarn` decode attention + prefill attention.
     - `bf16` recent-token tail (mixed sealed + tail + batch attention).
     - Heterogeneous per-slot page layout (e.g. mixed `bf16`, `q8_0`, `q5_0`, `q4_1`, `iq4_nl`, `kvarn6`, `kvarn4`, `kvarn2` across the 8 full slots in one run).
2. **G2 (Quality Sweep vs `bf16`-KV reference and golden)**:
   - Generate `bf16`-KV logits on `short.tokens` (181 tok) and `long.tokens` (3,372 tok) into `/mnt/off/bespoke/g2/` as the exact `bf16`-KV baseline (and compare against golden).
   - Measure KL vs `bf16`-KV, ΔNLL, and top-1 agreement for every uniform format:
     - `bf16`, `q8_0`, `q6_0` (rot), `q5_0` (rot & no-rot), `q4_0` (rot & no-rot), `q4_1` (rot & no-rot), `iq4_nl` (rot & no-rot)
     - `kvarn6`, `kvarn5`, `kvarn4`, `kvarn3`, `kvarn2` (with `tail = 256` and `tail = 128`)
     - Spot-check `q4_0 + tail 256` and `iq4_nl + tail 256` to measure the `bf16` tail's KL improvement on block-32 formats.
   - Delete temporary `.f32` files in `/mnt/off/bespoke/g2/` after recording metrics.
3. **Speed Benchmarks (`bench-depth`)**:
   - Measure `bench-depth --depths 0,8192,32768,131072,250000` (1 seq) for `k8v8`, `k6v6`, `k5v5`, `k4v4`, `kiq4viq4`, `kvarn6`, `kvarn4`, `kvarn3` (plus `max_pages` / VRAM used at each format, verifying `CHERRY_RESERVE_MIB=768`).
4. **G3, G4, & Speculation Check**:
   - `multi-check`, `decode-check` (finite + bit-identical).
   - `state-check` on `k6v6` (default), `k4v4 --kv-tail 256`, and `kvarn6 --kv-tail 256` (verifying park/unpark, checkpoint/rollback, and fork are 100% bit-identical!).
   - `spec-check` on `k6v6` and `kvarn6` (0 greedy mismatches).
5. **Logging & Install**:
   - Append `L-007` with the full quality + speed + VRAM table to `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`.
   - Write kernel-kb record(s) in `bespoke-infer/kernel-kb/records/2026-11-25_*.md` and update `index.md` / `deadends.md`.
   - Run `deploy/install.sh` (keeping `k6v6` as default until Stage 8 AutoQuant selects the optimal per-slot recipes).
