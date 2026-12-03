# Stage 22 (L-022): Eliminate Live 56k–131k HTTP Prefill TDR (`attn_pf` Key-Split + Depth-Aware Chunk Cap)

## Root Cause (Verified in `report-prefill-wedge-and-deep-decode.md` & `plan-dspark-deep-speed-and-tdr.md`)
1. `src/serve.rs:445` sets `pf_cap = NMAX` (`1024`), which trips the 10s `amdgpu` compute-ring TDR between `48k` and `56k` (`forward --chunk 512` is 100% clean through `131k`).
2. `engine/src/engine.rs:2071–2075` & `engine/shaders/attn_pf.comp:110` gate `attn_pf`'s `grid.z` key-split on `kvn_fmt(KQ)` (`sp[0] >= 12`), so block-32 recipes (`p0` / `balanced`) run completely unsplit (`gz = 1`) across the entire 131k key range.

## Exact Changes
1. **`src/serve.rs` (`pf_cap` depth-aware cap):**
   - Keep `pf_cap = NMAX` (`1024`) while the sequence's current prefill frontier `pos <= 32768` (preserving 32k's fast `~44s` / `~810 tok/s` speed!).
   - Cap `pf_cap = 512` once `pos > 32768` (proven 0-TDR through 131k, and matches `PART_BYTES` + KVarN tail/seal bounds).
2. **`engine/shaders/attn_pf.comp` & `engine/src/engine.rs` (unconditional `grid.z` key-split):**
   - Remove the `kvn_fmt(KQ)` gate on `ksplit` in `attn_pf.comp` (`bool ksplit = gl_NumWorkGroups.z > 1u;` or `nch > 1u`), keeping tile-axis LDS staging gated strictly on `kvn_fmt(KQ)`!
   - In `engine/src/engine.rs:2071–2075`, compute `gz` via `attn_chunk` unconditionally for ALL formats (block-32 and KVarN), and include `gz` in the replay-cache key (`engine.rs:2426–2430`) for ALL formats!
   - Verify `PART_BYTES` (64 MiB) is never exceeded at `n=512` (10 splits × 6.4 MB = 64 MB; cap `gz` safely within `PART_BYTES`!).

## Verification & Deploy Gates
1. Rebuild `--release`, run `selftest` (0 FAIL — including `attn_pf` across block-32 and KVarN formats!).
2. Verify `forward --chunk 512 --last-only` on `g2/deep32768.tokens` matches pre-change logits (`max |dlogit| < 1e-4` or bit-identical) and check 32k wall time.
3. Deploy via `deploy/install.sh` (NEVER touch `/mnt/dura/inkling/lkg-L013/` or git tag `lkg-L013`!), restart `/home/vene/.local/bin/inkling2_bespoke`.
4. **Live single-shot 100k–131k HTTP prefill gate on `:8088`:**
   - Send a live single-shot ~105k–120k token HTTP prompt to `http://127.0.0.1:8088/v1/chat/completions` (`max_tokens=32`).
   - Confirm **HTTP 200, 0 Vulkan device losses / 0 new `amdgpu` ring timeouts in `journalctl`, coherent response, and report exact prefill tok/s & wall time!**
   - Also verify live 32k HTTP prefill stays fast (~39–44s) and `e2e_stress.py --only 11` passes **10/10**.
5. Log `L-022` in `engine/LOG.md`, commit ONLY the `L-022` files cleanly on `inkling/aux`, and return the commit hash + live 32k & 105k–120k prefill results!
