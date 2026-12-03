# Read-Only Deep Audit (Zero GPU): `dspark_attn.comp` & `dspark.rs` at 32k–131k (Decode Speed + Prefill TDR)

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-cc-worker` owns the GPU right now).
- Read `engine/shaders/dspark_attn.comp`, `engine/shaders/dspark_merge.comp`, `engine/src/dspark.rs`, and `engine/shaders/attn_pf.comp` **read-only**.
- Write ONLY one new ready-to-execute blueprint:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-dspark-deep-speed-and-tdr.md`

## What to Audit & Design
1. **Prefill 10s TDR Risk in `dspark_attn.comp` / `attn_pf.comp`:**
   - How does `dspark.rs` run `dspark_attn` during `spec=1` prefill (chunk 512 / 1024) at depth 64k–131k? Does `dspark_attn` split keys along `grid.z`, or does one workgroup walk all `0..pos` keys sequentially?
   - Check `attn_pf.comp` + `engine.rs` `attn_pf` `grid.z` key-split: does `L-020a`'s key-split trigger for block-32 recipes (`p0` / `balanced`), or ONLY for KVarN?
   - Calculate exact work-per-workgroup at 100k–131k and specify the exact `grid.z` split or chunk cap needed to keep every single Vulkan submit safely `< 2 seconds` (5× below the 10s `amdgpu` TDR)!
2. **Decode Speed of `dspark_attn.comp` at 32k–131k (3 draft steps per round):**
   - Inspect `dspark_attn.comp`'s memory access pattern, KV precision (BF16/F16 vs Q8_0), split-K occupancy on RX 6900 XT (80 CUs), and bandwidth roofline at 32k and 131k (272 MiB @ 131k → 3 draft steps = up to 816 MiB!).
   - Design concrete, bit-exact (or KL-safe) optimizations for `dspark_attn.comp` / `dspark.rs` if it is under-utilizing RX 6900 XT's 507 GB/s bandwidth or bottlenecking 32k–131k spec rounds.

Return a concise summary of exact findings (with line numbers) and proposed fixes.
