---
task: SenseNova-Loop full-attention half, batch-1 decode, physical layer 3 — attn_norm [4096], joint Q+gate projection [8192], K/V [1024], per-head RMSNorm [256], MRoPE/YaRN 64 dims, quantized-KV Hadamard rotations H256/H64, q8_0 KV store (4 kv heads x 256 dims, 1088 B/token), 16 q-head x 4 kv-head GQA causal attention, H64 unrotate, sigmoid gate and 4096x4096 output projection
platform: gfx803
stage: draft
state: unknown (correctness bring-up against the fork's activation dumps; no timing or profiler counters collected)
action: added nine f32 wave64 shaders (norm, per-head norm, Q/gate split, rope, Hadamard, q8_0 KV quantize/store, decode attention, gate, residual) with all intermediates in device-local VRAM, plus a 24-position layer-check harness
compiled: yes
correct: yes
tolerance: relative L2 ||ours-ref||/||ref|| <= 5e-3 for every tensor at every position; non-finite values count as failure
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: `layer-check --device 06:00.0 --model ~/sensenova/models/SenseNova-Loop-9B-8GB-v3.gguf --refs ~/sensenova/refs/layers --layers 3 --part attn` on AUX1 card A, 10 fresh processes
verdict: adopted
---

## Evidence
Clean `cargo build --release -p aux-sensenova-vulkan` (no warnings). Ten fresh `layer-check --part attn` processes on
AUX1 card A (RX 580, RADV POLARIS10, 06:00.0): **10/10 PASS**, 24 positions and 17 tensors each, worst relative L2
over all ten runs **1.573e-3** (`attn_gated-3`); attention output before the gate is 1.18e-3, residual 3.23e-4.
The fork's per-position f32 dumps are the reference, not a recomputation. The GDN regression on the same binary
(`--layers 0,1,2 --part gdn`) still passes at 3.081e-6. No GPU hang.

## Why it worked or failed
Three semantics were not obvious from the layer builder alone and each produced a distinct error signature:

1. The fork's `llama-context.cpp` cancels `get_mscale(2)` in `cparams.yarn_attn_factor`; applying both factors makes
   rotated Q/K 5% too large. Only `1 + 0.1*ln(2)` from `rope_yarn` remains. Q/K use NEOX pairs `(i, i+32)` over the
   first 64 dims, contiguous MRoPE sections `[11,11,10]`, one text position for all sections, `base=1e7`,
   freq_scale=0.5, corr dims `[14,22]`, `kq_scale=1/sqrt(256)`, GQA head `h/4`.
2. With a q8_0 KV cache the fork enables `attn_rot`: Q and K are multiplied by an orthonormal 256x256 Walsh-Hadamard
   matrix before quantization, V by four independent 64x64 blocks, and the attention result is multiplied by the V
   matrix again before gating. H is symmetric with `H*H=I`. Skipping it leaves ~1e-2 on `attn_pregate`; rotating only
   the first 64 dims per head gives ~1.5e0.
3. Every per-token scratch buffer needs an explicit token stride. The KV quantizer's *source* offsets were originally
   missing the position, so slot p was filled with token 0's rotated K/V and every decode step attended to token 0 —
   an error equal to comparing against V0 alone (0.49 at position 1, growing to 1.57 at position 23).

The decode kernel assigns one key per lane for the QK dot (4 dims per loop step), reduces max and sum across the
wave, then assigns 4 output dims per lane for the V accumulation. The q8_0 dequantization is f16 scale times i8;
quantization uses `d=amax/127` (f16 storage) and `roundf(x/d)`, matching `quantize_row_q8_0_ref`.

## When to apply
Correctness oracle for a single-token full-attention sublayer with q8_0 KV on gfx803, and the kernel template for a
one-slot causal decode over a short prefix. The intermediate buffers are `Place::Device` (VRAM) because GTT scratch
hand-offs are intermittently stale on gfx803 (see the GDN record); host memory is used only for upload/readback.

## When not to apply
Prefill or batched decode, loop/mHC layers 4..55, FFN, and performance claims: none of these paths are built and no
timing was collected. Do not use the `kqv_out-3` dump as the attention reference: it differs from `attn_pregate-3`
by rel_l2 ~1.4 and matches no computed tensor; the cause is still unknown.
