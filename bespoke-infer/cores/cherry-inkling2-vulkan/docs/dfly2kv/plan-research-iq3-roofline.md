# Deep Roofline Brainstorm (Zero GPU): `IQ3_XXS` `dq16.glsl` Prefill Dequant + `mmv6`/`mmv7` Decode Bandwidth on RDNA2 (`gfx1030`)

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-cc-worker` owns the GPU for `L-022`).
- Read `engine/shaders/dq.glsl`, `engine/shaders/dq16.glsl`, `engine/shaders/gemm2.comp`, `engine/shaders/mmv6.comp`, `engine/shaders/mmv7.comp` **read-only**.
- Write ONLY one new scratch research note:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/research-iq3-rdna2-roofline.md`

## Two Concrete Roofline Questions
1. **Prefill `IQ3_XXS` Dequant (`dq16.glsl` + `gemm2.comp`):**
   - Once `L-023` (`v_pk_fmac_f16`) doubles FMA throughput in `gemm2.comp`, `IQ3_XXS` dequant (`dq16r` / `dq_grid8` in `gemm2.comp` & `dq16.glsl`) becomes the #1 prefill ALU bottleneck!
   - Inspect `dq16.glsl` and `gemm2.comp` lines 39–76:
     - Can `WT[]` (the staged `iq3xxs_grid` table in LDS) be staged as **`f16vec2` / `uvec2`** (or `int8`/`uint8` byte-packed) so `dq_grid8` produces `f16vec4` **directly** without `float`→`float16_t` conversion (`v_cvt_pkrtz_f16_f32`)?
     - Are there LDS bank conflicts in `WT[2u * gi]` / `RW[r * RWW]` or unnecessary integer ops in `rb8`/`rb16`/`rb32`?
     - Quantify exact ALU instruction reduction per 16-weight block!
2. **Decode `n=1` & `n=4` Bandwidth (`mmv6.comp` & `mmv7.comp` on RX 6900 XT, 507 GB/s DRAM):**
   - Current `n=1` decode is `13.3 ms` (~75 tok/s) for `5.5B` active `IQ3_XXS` params (~2.2–2.5 GB/step? Wait — verify exact active bytes/step vs 507 GB/s!).
   - Inspect `mmv6.comp` and `mmv7.comp`: why are we at `13.3 ms` instead of `~8–10 ms`? Is it `IQ3_XXS` LUT latency, uncoalesced loads, `WAVES`/VGPR occupancy, dispatch latency across 48 visits, or `lm_head` (`2.6 ms`)?
   - Rank the top 3 concrete, measurable kernel wins for decode & prefill `IQ3_XXS` on `gfx1030`.

Return a concise summary of the top 3 ranked ideas.
