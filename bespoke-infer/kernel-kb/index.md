# kernel-kb index

<path> | <platform> | <stage or hardware> | <one-line summary>

hardware/sm86/tensor-throughput.md | sm86 | hardware | measured MMA peaks on VENE's unlocked 3090: int8 283.6 TOPS, f16→f32 141.9 TF
hardware/sm86/memory-bandwidth.md | sm86 | hardware | 936 GB/s DRAM spec; big Q8/IQ GEMVs reach ~85-90 %; PCIe gen4 x16 ~25 GB/s H2D measured
hardware/sm86/host-cpu-memory.md | sm86 | hardware | VENE host i5-12400F + DDR4-3200: CPU expert dot floor ~58 µs per 2.08 MiB expert (~36-38 GB/s)
records/2026-11-20_hy4-token-path_attempt01.md | sm86 | draft | Hy4 token-path kernel set ported from Maya; end-to-end KL at Maya's own noise floor
records/2026-11-20_hy4-expert-cache_attempt01.md | sm86 | refine | adaptive GPU expert cache + coalesced fetch kernel vs zero-copy misses: decode 2.8x
hardware/sm86/host-dram-shared-budget.md | sm86 | hardware | PCIe reads of host memory and CPU compute share ~40 GB/s of DDR4 on VENE
records/2026-11-20_hy4-prompt-path_attempt01.md | sm86 | draft | Hy4 GEMM prompt path from Flash Next hg7/hg8 + streamed experts: 372-392 tok/s, KL at Maya's floor
records/2026-11-20_hy4-prompt-attention_attempt01.md | sm86 | refine | MLA prompt attention as two tensor-core GEMMs + masked softmax: 17x vs per-token CUDA-core kernel
records/2026-11-20_hy4-engram-reads_attempt01.md | sm86 | refine | on-disk n-gram table reads: dedup + 128 threads + background: 3.3 s -> 0.08 s per 3.8k-token prompt
records/2026-11-20_hy4-expert-prefetch_attempt01.md | sm86 | draft | pre-gating expert prefetch (next layer's router on this layer's input): rejected, 0.97x
records/2026-11-20_hy4-vram-lending_attempt01.md | sm86 | refine | prompt arena lent to the expert cache between prompts: hit 0.741 -> 0.789, 1.10x decode
records/2026-11-20_hy4-fetch-kernel_attempt02.md | sm86 | refine | fetch kernel grid / ILP variants: no change, PCIe-bound at ~22 GB/s
hardware/sm86/host-cpu-smt-pinning.md | sm86 | hardware | spinning CPU-tier threads must be pinned one per physical core (SMT siblings: +30-50 % per expert)
records/2026-11-23_ling32-token-path_attempt01.md | sm86 | draft | Ling-3.2 token path (KDA step, grouped router, clamped expert gate/up, absorbed gated MLA): correct, KL 0.005-0.011 vs harness
hardware/gfx803/device.md | gfx803 | hardware | aux1 RX 580: 36 CU wave64, 6.17 TF fp32, 256 GB/s, full BAR, 4 GiB alloc cap, x16 + x4 links, 120 s lockup reboots
hardware/gfx803/memory-hazards.md | gfx803 | hardware | VRAM overcommit evicts silently (and crawls past the lockup); sysfs undercounts; chunk tails count
hardware/gfx803/compiler-scratch.md | gfx803 | hardware | dynamically indexed const / private arrays go to scratch (450x / 3x slower); keep loops unrollable
hardware/gfx803/launch-overhead.md | gfx803 | hardware | ~13 µs idle per dispatch+barrier; 1,400 dispatches/token = ~18 ms of 73
records/2026-11-23_inkling2-mmv-naive_attempt01.md | gfx803 | draft | one wave per row, global byte loads: 37-55 GB/s, 121 GB/s for Q8_0 3072-wide
records/2026-11-23_inkling2-mmv2-tiled-lds_attempt01.md | gfx803 | refine | tile-by-tile LDS staging: rejected, 3x slower (barriers, occupancy)
records/2026-11-23_inkling2-mmv3-row-staging_attempt01.md | gfx803 | refine | whole-row LDS staging: 38-68 GB/s; staging ceiling 140 GB/s, decode loop is the limit
records/2026-11-23_inkling2-mmv-autotune_attempt01.md | gfx803 | refine | per-shape mmv vs mmv3 choice timed on the card: decode 84 -> 73 ms/token
records/2026-11-23_inkling2-gemm-prefill_attempt01.md | gfx803 | draft | 64x64 dequant-in-LDS GEMM + grouped experts: prefill 20 -> 95 tok/s, ~0.9 TFLOPS
records/2026-11-23_inkling2-mmv5-iq-group_attempt01.md | gfx803 | refine | lane per 32-weight IQ group, unpadded x in LDS: rejected, 0.5x (LDS bank conflicts)
records/2026-11-23_inkling2-mmv6-iq-group-padded_attempt01.md | gfx803 | refine | lane per 32-weight group, x padded in LDS: expert mat-vecs 1.9-2.2x, decode 63 -> 51 ms/token
hardware/gfx803/aux1-power.md | gfx803 | aux1 | card B compute-ring hangs under heavy prefill at 100 W: power (shared PCIe cable, low-voltage BIOS curve); 85 W cap
hardware/gfx803/submit-cost.md | gfx803 | aux1 | userptr imports cost ~14 us/MB per submit; shared dma-buf serializes devices; host-copy hand-off instead; grid barrier only 0.5 us cheaper than a dispatch
records/2026-11-25_gfx803-fma-vs-mac-peak_attempt01.md | gfx803 | refine | GLSL fma()/acc*x+y lower to v_mul+v_add (3.04 TFLOPS); acc += a*b emits v_mac_f32 (5.39 TFLOPS, 87.3 %)
records/2026-11-25_iq4xs-mmv6_attempt01.md | gfx803 | draft | IQ4_XS batch-1 decode mat-vec in mmv6: CPU-oracle PASS (1.22e-7), 92.0 GB/s = 40.07 % of ceiling; weighted average 47.48 %
records/2026-11-25_gdn-single-token_attempt01.md | gfx803 | draft | single-token GDN attention vs fork dumps: 24 tensors x 24 positions x layers 0-2 PASS, worst rel_l2 1.08e-5
records/2026-11-26_gfx803-attn-decode_attempt01.md | gfx803 | draft | single-token q8_0 KV full-attention decode vs fork dumps: 17 tensors x 24 positions, 10/10 fresh runs PASS, worst rel_l2 1.573e-3
records/2026-11-26_gfx803-full-forward_attempt01.md | gfx803 | draft | 56-execution decode + head vs fork logits: chain 0-55 PASS (worst rel_l2 3.05e-3), gate KL/top-1 in engine/kl-gate.md, ~122 ms/token
records/2026-11-26_gfx803-prefill-gemm_attempt01.md | gfx803 | draft | prefill GEMM Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS: 15/15 shapes PASS in 3/3 fresh runs, 43.23 % of 5.39 TFLOPS at T=512, 1024 v_mac_f32 in hot loop
records/2026-11-26_gfx803-prefill-full_attempt01.md | gfx803 | draft | full batched prefill (GEMM projections + batch shaders, token-ordered recurrence) vs decode logits
hardware/gfx1030/vram_and_desktop_budget.md | gfx1030 | cherry | RX 6900 XT 16,368 MiB total, desktop ~380 MiB, 768 MiB engine reserve; 256k-token KV pool (1,260 k6v6 pages) fits with weights
hardware/gfx1030/membw_and_matvec_baseline.md | gfx1030 | hardware | streaming read 507 GB/s, mmv6 head 492, cached tensors 771 GB/s (Infinity Cache); mmv3 LDS staging loses on RDNA2
hardware/gfx1030/packhalf_rounding.md | gfx1030 | hardware | RADV packHalf2x16 rounds f32 -> f16 toward zero (pkrtk), not RNE: CPU models for byte-exact scale tests must truncate
records/2026-11-25_moe-router-topk-gather_attempt01.md | gfx1030 | refine | parallel top-8 rank-scatter in the MoE router: router stage 1.23 -> 0.63 ms/token, bit-identical
records/2026-11-25_logit-softcap-head-fusion_attempt01.md | gfx1030 | refine | softcap fused into the head mat-vec epilogue: kills the 800 KB PCIe readback round trip, 0.13 ms GPU
records/2026-11-25_mmv6-f32-bf16-k64_attempt01.md | gfx1030 | refine | mmv6 + F32/BF16 decode and 32-rows-per-wave path at K = 64: neutral on this card (tuner takes it only for ctrl_gain/forget), kept behind a toggle
records/2026-11-25_attn-merge-parallel-chunks_attempt01.md | gfx1030 | refine | parallel chunk max/sum reduction in attn_merge: 2.23 -> 1.25 ms/step at 250k depth
records/2026-11-25_attn3-v-accumulation-page-planes_attempt01.md | gfx1030 | refine | attn3 phase 3: 8 dims per thread x 16 keys, page-plane lookup replaces the 6 KiB LDS address tables: 9.45 -> 9.04 at 250k
records/2026-11-25_depth-mix-single-pass_attempt01.md | gfx1030 | refine | single-pass fused depth mix REJECTED: 2.22 vs 0.98 ms/step, 1 workgroup per row at batch 1
records/2026-11-25_mmv6-g36-lane-alignment_attempt01.md | gfx1030 | refine | mmv6 16-rows-per-wave at G % 8 != 0 (K = 1152 experts): moe_down 0.17 -> 0.11 ms/step, step neutral
records/2026-11-25_tune-cold-cache-candidate-filter_attempt01.md | gfx1030 | refine | REJECTED: dropping mmv3/mmv4 candidates for a warm-cache story is 0.2-0.3 ms/step slower; k/v stage asymmetry is bubble attribution, not kernel choice; kept mmv6 TLDS-through-cache candidates
records/2026-11-25_ctrl-post-gate-fusion_attempt01.md | gfx1030 | refine | fused gain/forget/tanh loop-control post kernel + parallel norm pre-stage: control stages 2.32 -> 1.41 ms/step, 192 fewer dispatches/token
records/2026-11-25_attn3-short-chunk-2group-phase3_attempt01.md | gfx1030 | refine | attn3 phase 3 branch nk <= 64 (2 dims-halves, per-key LDS addressing): 0.47 -> 0.41 ms/step at depth 0, deep-context path untouched
records/2026-11-25_ctrl-batch-pre-norm_attempt01.md | gfx1030 | refine | one ctrl dispatch for all three attention controls with a shared pre-norm: ctrl 0.31 -> 0.17 ms/token, 94 fewer dispatches/token, step-neutral
records/2026-11-25_mmv-f32-vec4-stride_attempt01.md | gfx1030 | refine | REJECTED: vec4-strided F32 dense mmv ties the dword unit loop on-engine and loses in the warm tuner loop, handing the key to a slower mmv6 choice
records/2026-11-25_topk-ondevice-candidates_attempt01.md | gfx1030 | refine | exact two-stage top-32 vocab reduction in VRAM after the head: 8-seq decode +7.7 %, removes the per-row 800 KB PCIe logits readback
records/2026-11-25_splitk-prefill-gemm-tiles_attempt01.md | gfx1030 | tune | REJECTED: split_k caps inert at <= 1k chunks; the only tile win (down tx 64) wrote past the 256-row LDS budget (NaN rows) - valid space already optimal
records/2026-11-25_dspark-block-attn_attempt01.md | gfx1030 | draft | DSpark block attention: 32-lane subgroup assumption + q8 scale-clobber layout both zeroed the drafter; fix took W=1 acceptance 8.5 -> 93.9 %
records/2026-11-25_topk-row-stride_attempt01.md | gfx1030 | draft | topk stage-1 row stride != slice width: rows >= 1 silently misaligned; multi-row selftest pins every push-site drift
records/2026-11-25_specverify-nb1-chunks-bit-invariance_attempt01.md | gfx1030 | draft | speculative verify must run decode-shaped nb=1 GEMM chunks to stay bit-exact vs the serial stream; batching win traded for acceptance
hardware/gfx1030/subgroups.md | gfx1030 | hardware | RADV/RDNA1 subgroups are 64 lanes: 256-thread groups have 4 subgroups, never hardcode 8 or 32-lane lane strides
hardware/gfx1030/coherency_reads.md | gfx1030 | hardware | hostarena (host-mapped) GPU writes read STALE from the CPU after wait; BAR/device-local mirrors are coherent - dump through BAR copies
records/2026-11-25_2dsd-backbone-drafter_attempt01.md | gfx1030 | draft | 2DSD 5-layer backbone + vanilla bias head ported and measured: loses to the stock chain drafter on acceptance AND cost on the fixed-schedule target; bias-head loop is the reusable piece
records/2026-11-25_kv-cache-format-suite_attempt01.md | gfx1030 | adopted | full KV format suite (7 block fmts per (K,V) slot + bf16 tail + KVarN tiles) with byte-exact CPU-model selftest; bugs caught: plane sizing, q5_0 db, iq4 divisor, tail ring offset, radv strided-plane-loop miscompile (second loop half never executes); ring-staged cache is speculation-incompatible (ghost rows)
records/2026-11-25_kvarn-tile-balanced-quantizer_deadend01.md | gfx1030 | deadend | KVarN tile quantizer (Sinkhorn RMS + per-column minmax affine): bit-width-independent error floor - range pricing, not second-moment balancing, kills it on outlier channels; engine verified faithful
records/2026-11-25_kv-autoquant-per-slot_attempt01.md | gfx1030 | adopted | per-slot KV AutoQuant search (uniform screen + 18-axis sensitivity + alpha-knapsack + device refit): SWA rings + slot0 dominate KV error, slots 3-8 free, KL sub-additive ~4x; 3 named recipes shipped, balanced promoted to serve default; global-rot override on mixed cards fabricates a KL floor
records/2026-11-26_sparse-attention-metadata_attempt01.md | gfx1030 | adopted | frontier-driven per-32-key KV block metadata (mean/var/minmax/muV + 8-key centroids, f16 tables) written once per block, rollback-safe via meta_end clamping; alias-buffer writer-gating lesson
records/2026-11-26_sparse-score-topk-apply_attempt01.md | gfx1030 | rejected | block-sparse decode attention (4 estimators, deterministic histogram top-K, masked attn3 reads): oracle shows KL 0 at 25 % keep but weak concentration (90 % mass in 45 % blocks) + per-step score bandwidth make it 0.83x of dense at depth; only viable with cross-step score reuse
records/2026-11-26_vit-vision-tower-streamed_attempt01.md | gfx1030 | adopted | 23-block Inkling-2 vision tower as 12 compute kernels streamed from pinned host RAM (zero extra VRAM); parity vs pure-f32 oracle cos>=0.99999, golden floors 0.9975-0.9998; bugs found: NORMAL-vs-NeoX rope pairing, 4096-float unshuffle rows, chunk-local q clobber (stage-A/B split)
records/2026-11-26_mmv7-batched-decode-cherry_attempt01.md | gfx1030 | adopted | mmv7 batched dense + grouped-MOE decode re-tested after the aux1 in-engine nondeterminism: bitwise deterministic and bit-clean across 10+ fresh processes on the 6900 XT (stress 200 reps x all shapes, decode/multi/mixed/spec campaigns); default ON for cherry, `CHERRY_MMV7=0`/`CHERRY_MOE7=0` opt-out; aux1 rejection stands
records/2026-11-26_mmv7-moe-spec-verify-exemption_attempt02.md | gfx1030 | adopted | speculative verify batches exempted from grouped-MOE decode: restores spec bit-fidelity (2/64 greedy flips -> 0) and is the faster arm at 2..4 verify rows (16.2 -> 14.1 ms/step)
records/2026-11-26_dspark-intuit-drafter-ab_attempt01.md | gfx1030 | adopted | intuit/Inkling-2-Mini-dspark (instruction/finance-tuned DSpark) converted to stock dflash Q8_0 GGUF and adopted as the live bundle drafter at W=3: bit-exact everywhere, live chat accept 61.7% vs 54.9%, T1 69.5 vs 63.7 tok/s; stock keeps the document-continuation corpora
