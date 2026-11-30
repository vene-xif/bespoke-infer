---
task: MoE prefill GEMM shapes at TN=128 - gemm_mmq_v5 arm TM=64 x TN=128 x TK=32 (spec RM=4, RN=8, TX=16, KS=1, RAW=1), IQ3_XXS (FMT=9) gate_up (N=2*3584) and ffn_down (K=2*3584), 128 experts, n = 181..2048 rows
platform: gfx1030 (RX 6900 XT NAVI21, cherry)
stage: refine
state: unknown
action: dispatch arm `gemm_moe` -> `gemm_mmq_v5` with RM=4/RN=8 when TN=128 (opt-in `CHERRY_MOE_TN128=1`, requires MMQ + v5), with `moe_route` pushed the matching row-tile heights (`moe_gu_rows`/`moe_dn_rows` mirror the tile gate 1:1)
compiled: yes
correct: yes
tolerance: 0 (bit-exact byte comparison of sampled logits)
latency_ms: unknown (every in-situ A/B overlapped a co-resident IQ4_NL benchmark saturating the compute ring; single noisy point 13.20 s TN128 vs 9.44 s TN64 @ chunk-1024 deep - not trusted)
speedup_vs_baseline: unknown
verifier: cd bespoke-infer/cores/cherry-inkling2-vulkan && cargo build --release --bin cherry-inkling2-vulkan; ./target/release/cherry-inkling2-vulkan selftest --device 03:00.0 --filter gemm_mmq (0 FAIL); forward bit-parity: CHERRY_KV="full=kvarn6:..;swa=f16:f16" CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=1 forward ref/deep.tokens --chunk 1024 vs same + CHERRY_MOE_TN128=1 -> cmp byte-identical; ref/short.tokens and head -c 8192 long.tokens --chunk 2048 --stride 32 -> byte-identical (single 2048-row MoE passes)
verdict: inconclusive
---

**Evidence** selftest `--filter gemm_mmq` clean on device 03:00.0. Forward bit-parity vs the shipped TN=64 path at 181, 1024 and 2048 rows (the last exercises the RM=4 tile's full row-tile height in `moe_route`'s indirect args). The v5 gate became `mmq && mmq_v5() && (t.fmt != 9 || a256 || tn == 128)`: TN=128 forces v5 even for IQ3_XXS, where the default arm is v4+LUT (the wave-7 reasoning there is specific to the RM=8 tile).

**Why it worked or failed** The RM=4 tile is 128 VGPRs over 8 subgroups/SIMD; LDS ~16 KiB (RM4/RN8/RAW1/TK32, BUF=1). TN=128 halves the number of row-tile waves per expert segment vs TN=64 while keeping the accumulator budget per lane identical; `moe_route` needs the true tile heights or the indirect grid under-covers rows past `row_tiles * tm`.

**When to apply** MoE prefill on MMQ+v5 boxes; flip `CHERRY_MOE_TN128=1` after a quiet-card latency A/B (the correctness half is done).

**When not to apply** non-MMQ (gemm2 contract - see deadends, TDRs at 2048-row passes) and `CHERRY_NO_MMQ_V5=1` (then TN=128 env is ignored by `moe_tn128()`; an explicit `AUX_GU=128,..` override would route to v4 TM=128 consistently).
