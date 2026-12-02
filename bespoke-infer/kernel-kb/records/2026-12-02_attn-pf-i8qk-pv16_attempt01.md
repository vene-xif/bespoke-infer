---
task: cherry gfx1030 prefill attention `attn_pf`, signed int8 QK (per-32 amax/127, `v_dot4_i32_i8`) stacked on the shipped packed-f16 PV accumulator (`CHERRY_ATTN_PF_F16=6`, spec id 4 = 6)
platform: gfx1030
stage: refine
state: unknown (no shaderstats / ABBA / KL run in this pass; projection only)
action: Add spec 6 with int8 q/K staging (Ki8 + KSi8 LDS), quantize q once per segment, score with 8 `dotPacked4x8EXT` per 32-dim slice and keep arm 5's f16 PV accumulator; wire strict env parse, replay bit 29 and a wave32 quantization-aware selftest including zero/large-scale edges
compiled: yes (99/99 `.comp`: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; arm 0/1/2/5/6 specializations also validate; cargo build --release --bin cherry-inkling2-vulkan clean)
correct: unknown on GPU (host tests 38/38; GPU `i8qk` selftest, spec-check and KL not run in this pass)
tolerance: selftest dm <= 2e-2, dl <= 8e-2, rel_l2 <= 2e-2 vs arm 5; vs quantization-aware CPU mirror acc rel_l2 <= 2e-4 and |dm| <= 1e-2*|m|; zero/4096 K edges finite only
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc + spirv-val 99/99; `cargo build --release --bin cherry-inkling2-vulkan`; `cargo test --release -p bespoke-cherry-inkling2` 38/38; GPU gate: `cherry-inkling2-vulkan selftest --filter kv` (filter name: kv)
verdict: inconclusive (strict opt-in, default stays 0; no deploy, no service touched)
---

**Evidence:** `attn_pf.comp` declares `GL_EXT_integer_dot_product`, stages K into `Ki8[KB][36]` + one `KSi8[KB][4]` scale per 32 dims, quantizes `q8[8]` once per segment, and scores with `dotPacked4x8EXT` before folding the four slice lanes with the shipped XOR-1/XOR-2 shuffles. All zero-scale divisions are guarded (`mx > 0 ? mx/127 : 0`, `if (sc > 0)`), K stores are gated by `kpos < khi`, and the XOR shuffle sits in `FP16 == 6 && kv == 0` with `kv = t/256` uniform per subgroup (wave32 or wave64). V staging and PV accumulation stay arm 5's packed-f16 path; no KVarN code-domain fold, push or grid change. Host: strict `"6"` parse and `eff_word(6,2) == 1` unit tests pass; PV16 replay bit 28 is now set for arm 5 or 6 and the new bit 29 (`ARM_ATTN_PF_I8QK`) only for `pf_visit(k) && spec != 2 && arm == 6`. gpu.rs rejects an explicit `=6` without `shaderFloat16`. Selftest adds `pf_i8_block_dot` (i32 dot before scales; GLSL `round()` and Rust `f32::round()` both break ties away from zero) and `pf_i8qk_case` under `--filter kv`, on fmt 1/1 and KVarN fmt 16 (whose 500-key window covers the 16-key blocks kb=112/240 at the 128/256 tile boundaries), plus SRC32 `kfix = 0.0` and `4096.0` finiteness edges.

**Why it should work:** the f16 PV path was already shipped in arm 5; replacing the eight packed-f16 QK accumulations with eight signed i8 dots removes per-key convert/float FMA work without touching the PV f16 accumulator. Analytic LDS for arm 6 with dead `Ks16` specialized away: 11,456 B true SWA and 14,528 B true KVarN, i.e. 11,264 / 14,336 B when RADV floors to 1 KiB blocks — the two figures in the plan. The earlier DOT4 red-team note's 172/240 VGPR warning was explicitly retracted as a different recipe (erratum line in `deadends.md`); the current occupancy bound must still be measured cold-cache.

**When to apply:** cherry prefill visits with `spec != 2`, only after cold-cache shaderstats confirms 112 / 128 VGPR, 0 spills and >=2 WG/CU at spec 7,7,7,7,6,0 and 16,16,7,7,6,0, and after the GPU selftest, spec-check, KL and paired ABBA gates pass. `CHERRY_ATTN_PF_F16=6` is a strict opt-in; bits 28 and 29 isolate the CB cache from arms 0/1/2/5.

**When not to apply:** decode, `spec == 2` verify (clamped to arm 1), wave64 twin, hardware without `shaderFloat16` or `shaderIntegerDotProduct`, and any bundle recorded without bits 28/29. Default stays 0 (FP32).

**Pending owner evidence:** no shaderstats table, GPU selftest output, ABBA timing, KL or logit parity was measured here. The plan's speed projection is not a measured result; the earlier attn_pf DOT4 rejection and its erratum both require a cold-cache VGPR/occupancy check before any default flip.
