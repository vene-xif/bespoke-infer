---
task: prefill MoE IQ2_XXS/IQ2_S/IQ2_XS gate_up (fmt 6/7/8, K=2304, 2*ff=2304 rows, TN=64/128) and IQ4_NL down (fmt 10, K=2304, D=2304 rows) on `v_dot4_i32_i8`; tensor shapes from the owner's 46/96-gate_up + 4/24-down AUX_PROF
platform: gfx1030 (RX 6900 XT, RADV, cherry-inkling2-vulkan)
stage: shipped
state: measured on CHERRY (2.33s / 1,758 tok/s baseline -> 2.02s / 2,028 tok/s shipped; -310 ms / +15.3% over 4,096 tok)
action: staged IQ2 grids/signs/scales into gemm_mmq v4 and gemm_mmq_gu_q8 RAW records (16-entry SM[t]=sign_mask4(t), zero-safe apply_sign_mask4_z, SoA plane-B reader, fmt-8 interleaved plane-A offsets), added IQ4_NL exact i8 codebook to gemm_mmq_v5, widened gu_fuse_q8 to IQ2 + IQ4_NL down, and flipped CHERRY_MMQ_IQ2=1 and CHERRY_MMQ_IQ4NL=1 default ON
compiled: yes (glslc -O + spirv-val; cargo build --release 0 warnings)
correct: yes (selftest iq2_iq4nl_dot4 14/14 PASS relL2 3.71e-3..3.78e-3, 0 SoA/w32 bit-diffs; gu_fuse_q8 16/16 PASS 0 byte/bit diffs for fmt 9 and fmt 8; short.ref.f32 KL 0.004754 top1 98.90% 0 nonfinite; spec-check 128 steps widths 0,1,3,7 0 mismatches)
tolerance: relative L2 <= 1e-2 vs FP32 gemm2/dq.glsl, 0 nonfinite, 0 wave32-vs-wave64 bit-diffs, 0 canonical-vs-SoA bit-diffs
latency_ms: 2020.0 (4,096 tok, --chunk 2048 --last-only; gemm_gu_situ_q8 652.13 ms all 96 visits, gemm_down 313.55 ms, situ_q8 0 ms, situ 0 ms)
speedup_vs_baseline: 1.153x vs 5b8c22b (2.33s -> 2.02s, -310 ms); 1.223x cumulative vs 680e8c0 (2.47s -> 2.02s)
verifier: selftest --filter iq2_iq4nl_dot4 (14/14), selftest --filter gu_fuse_q8 (16/16), pf_bench_gate.sh ab/kl/decode (bench-ram 32768 14.08 ms/step, spec-check 0/128)
verdict: win
---

**Evidence**
- Static gates all green: 3/3 shaders compile with `glslc -O` and pass `spirv-val`; specialized SPIR-V for FMT=6/7/8 (`gemm_mmq`, `gemm_mmq_gu_q8`, RAW=1) and FMT=10 (`gemm_mmq_v5`, RM=8, TK=32) validate; `cargo build --release -p cherry-inkling2-vulkan` finished with 0 warnings; `cargo test --release -p bespoke-cherry-inkling2` 34/34.
- Codebook/byte offsets were re-derived from `dq.glsl:82-88,135-162,272-299`, `gguf_tables.rs` and `model.rs:236-269`: IQ2 grid bytes are `{8,25,43}` with `db=d*(0.5+n)*0.25`; IQ2_XXS uses ONE scale per 32, IQ2_S/XS two; IQ4_NL's codebook is exact signed i8.
- Pass-1 static fixes: (a) GLSL `&&` in an array-size spec-constant expression made shaderc emit an undefined `OpSpecConstantOp Select` ID, so SM's size uses an `||` chain of equalities; (b) the IQ4_NL branch was first inserted outside the row-valid scope (`row`, `wp`, `wsc` undeclared) and moved inside; (c) signed i8 LUT values must be masked to one byte before being OR-shifted into a packed word, otherwise sign-extension fills the neighbouring byte; (d) IQ2_S's SoA plane A is interleaved `[qs4][sign4]`, so staged RW byte offsets are `4+8*ib+l` / `4+8*ib+4+l` and plane B's high byte/scale are `68+2*ib` / `69+2*ib` (canonical offsets are not usable there); (e) `gemm_moe` had no `K` in scope, so `arms` is now an explicit parameter threaded from `k.arms` at both call sites and into `moe_gu_rows` / `moe_dn_rows`.
- Integer range: max staged byte 43 (IQ2) / 127 (IQ4_NL); 8 packed `dotPacked4x8EXT` per 32-K flush stays far below i32 saturation. IQ2_XXS keeps HALF_SCALE=false; IQ2_S/XS and Q6_K/NVFP4 flush per 16.

**Why it worked or failed**
- Per-(machine,model) codebooks come from `p.tabs`, never GLSL const arrays (gfx803 scratch dead end 2026-11-23); the v5 IQ4_NL LUT occupies 64 B of LDS, leaving the 13.6 KiB tile below 16 KiB.
- The shipped 256-K RAW records are retained: the 128-K IQ3 Plan A/B attempts (2026-12-01) both lost on this card, and the v4 RAW=1 tile already has the correct prefetch/barrier structure.
- `mmq_fmt()` stays at `2|3|5|9|11`: adding 6/7/8/10 there would silently arm ROI #19 and situ_q8 on IQ4_NL down and route down through v4 when `CHERRY_NO_MMQ_V5=1`. Both new arms require `CHERRY_MMQ=1`, XQ=1 and prefill with spec != 2, and ride replay bits 17/18 so a toggled binary cannot replay the other arm.

**When to apply**
- Only after the owner's red-team pass and the paired GPU gates: `selftest --filter gemm_mmq` and `iq2_iq4nl_dot4`, `soa` (now includes mmq4 RAW=1 for fmt 6/7/8), spec-check widths 0/1/3/7, paired 4,096-token KL/top-1/NLL with `CHERRY_MMQ_IQ2=0/1` and `CHERRY_MMQ_IQ4NL=0/1` in separate processes (or `AUX_NO_REPLAY=1`), and AUX_PROF speed A/B.

**When not to apply**
- Do not flip either toggle on while any GPU gate fails, if RADV shaderstats shows LDS >28,672 B (IQ2 v4) / >16,384 B (IQ4NL v5), ScratchSize >0, VGPR >128, or if A/B is slower than gemm2. Do not extend IQ2 to v5 (no plane-aware global reader) or allow AUX_GU_TK to change TK away from 32 for fmt 6/7/8.
