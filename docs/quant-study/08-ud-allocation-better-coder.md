# Idea: UD's bit allocation with a better coder

2026-11-16, owner. **Status: idea, recorded for the quantization track** — the owner's direction: Bespoke *will* move
on to quantization once enough inference-time improvements are in (WORKPLAN "Future: quantization track"). Nothing
here is scheduled before that.

## The idea in one paragraph

A quantized model's quality depends on two separable things: **how many bits each tensor gets** (allocation) and
**how well each tensor is coded at its bits** (the coder). Unsloth's UD-IQ3_XXS has the better allocation — down
projections at 4.5 bpw, gate / up at 2.56–3.06 bpw, dense tensors at Q6_K / Q8_0 — which is why it beats our EXL3
3.18 on model KL (0.131 vs 0.166 at the same size) even though its per-weight coding is clearly worse. Keep UD's
allocation (or a measured refinement of it) and replace the coder with a better one: **trellis (EXL3 / QTIP-style)**
where a fast fixed-rate GPU decode is needed, **entropy-coded uniform in fixed-size groups** where it is not. Expected:
lower KL than UD-IQ3_XXS at equal size, or equal KL at fewer bytes (fewer bytes = less PCIe staging, more expert
cache slots).

## Lineage (how we got here, all 2026-11-16)

1. **pk12** (cuda L-115, quant-study 02): the n-gram table packed losslessly — a group base exponent + 4-bit offsets.
2. **Lossless float ladder** (quant-study 05 / 06): why BF16 exponents carry ~2.6 of their 8 bits; pk4 → pf3z →
   Huffman, tested bit-exact on 1.55B values; entropy coding is within 0.03–0.04 bits of the entropy, the real cost is
   random access.
3. **Float inventory of the bundle** (WORKPLAN Q2 / Q3): the bundle is 99 % quantized; lossless float packing has
   little to grab there — the owner asked whether the packing ideas could found a quantization scheme instead.
4. **Entropy-coded quantization probe** (quant-study 07): on the same BF16 experts, uniform quantization + Huffman beats
   unsloth's IQ formats at equal bits by 22–28 % (2.5–3 bpw) and 23–45 % (4–4.5 bpw) in importance-weighted weight
   error (≈ 0.2 bits per weight); a fixed-width window + escapes cannot carry it at these rates.
5. **Follow-up** (quant-study 07): EXL3's trellis code beats both (−36 % vs IQ3_XXS at ~3 bpw); entropy coding in
   rate-controlled fixed-size groups keeps ~2/3 of its gain with fixed addresses; the IQ4_NL gain was partly IQ4_NL's
   0.5-bpw scales (vs IQ4_XS: −23 to −25 %). And the observation that turned it into this idea: EXL3 3.18 is the
   better coder but the worse model, because of allocation.

## What we know and what we do not

| Known (measured) | Not known |
|---|---|
| Per weight, at ~3 bpw: EXL3 trellis −36 %, ecsq −22..−28 %, ecsq fixed groups −15..−21 % vs IQ3_XXS | Model KL of any of these at UD's allocation |
| The gain is ~0.2 bits per weight at every rate tested (2.56–4.5) vs a good same-rate format | Whether UD's allocation is optimal for a different coder (it was tuned for IQ formats) |
| Down projections at 3 bpw have 3–5× the error of IQ4_NL at 4.5 | Allocation sensitivity per tensor kind (KL per bit) |
| EXL3 decodes at GEMV speed on our GPU (the EXL3-era engine) | Decode cost of fixed-group entropy coding inside a GEMV |

## Lossless parts of a quant (owner, 2026-11-16)

Whatever coder the quantized tensors get, the parts a quant leaves at 16 bits — or quantizes lossily today — take
the **lossless BF16 ladder** (quant-study 06) instead:

- **Token embedding** (248,320 × 2,560 BF16 ≈ 1.27 GB; EXL3 keeps it at 16 bits by default, `--embed_bits`, or
  trellis-codes it lossily): read one row per token, the n-gram table's access pattern — pk4 (~76 %, any row, no
  index, the cheapest decode) or 4 KiB Huffman row pages (~67 %, L1's layout) when it lives on disk / in RAM;
  exact, so no calibration effect on the layers after it.
- **N-gram (PLE) table**: lossless (pk12 / L1's Huffman pages), never EXL3's default lossy `--ngram_bits`.
- **Vision tower** (BF16 by default): pf3z, as D4 V8.
- **MTP layers when kept unquantized** (`--mtp_bits 16`), and any other BF16 tensor kept exact: the ladder applies.
- **Router and float vectors**: exact BF16 / F32 (WORKPLAN Q2) — EXL3 stores the router F16, the same rounding.
- Not worth it: the trellis bits themselves (fixed-rate codes use their bits fully, ~uniform) and the F16 `suh` /
  `svh` scales (~1 % of a tensor, mantissas incompressible: ~0.1–0.2 % saving).

## Faster-decoding trellis: the vector trellis (2026-11-16)

Goal: EXL3's coding quality at IQ-format decode speed on the GPU and better than IQ on the CPU.

**Where EXL3 decode loses today** (our logs): every weight needs its own decode — a 16-bit window at an unaligned bit
offset, a 32-bit multiply, a byte sum, a convert. IQ formats amortize one grid lookup over 4–8 weights.
- GPU: at ~3 bpw the 3090's bandwidth leaves ~3 integer ops per weight; IQ3 needs ~1–1.5, mul1 ~3–4 on the integer
  path (more with float decode) → EXL3-era expert GEMVs at 260–400 GB/s vs 600–770 for dense shapes (cuda L-020
  era), prefill GEMMs latency-bound on the decode (L-081). Back-of-envelope op counts, not measured per format.
- CPU: the integer mul1 kernel (L-090: Σw·x from byte sums of `state · 0x83DCD12D` × int8 activations, one
  vpdpbusd per 8 weights) already **matches Strata's IQ3_S per core** (437 vs ≈ 510 µs per expert); the engine loss
  came from half-integer experts on a ~600 µs fallback, ~30 µs serial rotation / prep per expert and hand-off costs.

**Same quants, no quality change (engineering):** transcode the trellis to a SIMD-friendly layout at load (lossless,
same size — removes L-090's per-tile vpermd / blend); integer rates only where the CPU computes (an allocation
constraint); parallel Hadamard / input prep.

**The vector trellis (needs re-quantization):** each trellis step emits **2 weights** (QTIP's "HYB" idea is the
lookup-table variant; reported on par with scalar codes — as recalled, not re-checked). With a mul1-style hash, one
32-bit product gives weight A from bytes 0–1 and weight B from bytes 2–3:
- decode: half the window extracts and multiplies per weight — ~2 int ops per weight on the GPU (inside the ~3-op
  budget → bandwidth-bound like IQ, at fewer bytes than IQ3_XXS / IQ3_S); on the CPU one vpdpbusd lane serves 2
  weights → 16 weights per instruction, one vpmulld per 16 weights → ~2× today's kernel, i.e. ~2× IQ per core;
- **encode time ≈ unchanged:** EXL3's Viterbi already evaluates exactly 2^16 states per step for any K (it tracks
  2^(16−K) edges, each minimizing over the 2^K new bits — `quantize_tiles_kernel.cuh`); a 2-weight step tracks
  2^(16−2K) edges over 2^(2K) choices = still 2^16 evaluations (each ~1.5× the work: two values, two errors) over
  half as many steps → ~0.75–1× today's encode cost (an early estimate of 4× here was wrong — corrected the same day
  against the kernel). At K = 4 the inner minimum (256-way) must be split across threads — implementation only;
- **quality risks (unmeasured):** (1) values are sums of 2 bytes — a triangular, not near-Gaussian, marginal;
  (2) the trellis keeps 16 − 2K state bits between steps instead of 16 − K (10 vs 13 at K = 3) — a weaker code;
  (3) it degenerates as 2K approaches 16, so it is a **low-rate** code (≤ ~4 bpw); higher-rate tensors stay scalar;
  a larger state restores memory but costs 4× evaluations per 2 bits.
- **First test (offline, no engine):** our own Viterbi over the same regularized tiles (EXL3's regularize + LDLQ
  inputs), scalar mul1 vs the 2-weight hash vs a 2-weight 512-entry LUT, at 2, 2.5, 3 bpw: error vs rate. Then a GPU
  GEMV prototype for the op count, then an AVX-VNNI CPU kernel.

## MACaQ (huawei-csl/MACaQ, arXiv 2611.10649 — read 2026-11-16, owner's pointer)

Apache-2.0. Two separable pieces: (1) an **activation basis change** — per-channel scales + block-Hadamard (block 64)
applied to activations at runtime, the inverse folded into the weights, every linear independent (needs its own
runtime; their llama.cpp fork); (2) **flip-refinement** — Hessian-aware coordinate descent that moves single codes to
an *adjacent* representable value (a neighbouring level, a sign flip, a neighbouring grid point; for IQ3_XXS a
parity-coupled pair of sign flips) when `tr(E H Eᵀ)` drops, block scales and formats unchanged. **MACaQ-R** is (2)
alone on an existing GGUF: standard llama.cpp reads the result. Reported: Qwen3.6-35B-A3B unsloth UD-Q4_K_XL KL
0.01573 → 0.01337 (−15 %) at the same 22.36 GB. Their Flash-Next recipe (full MACaQ) is uniform IQ4_XS ≈ 125 GB with
unsloth's UD-IQ4_XS GGUF as the calibration teacher.

**GGUF path — the cheapest quality win we know of:** flip-refine our own UD-IQ3_XXS bundle in place. Same formats,
same block scales, same basis → **our GGUF core reads it with no engine change**; only the codes improve. Coverage
from MACaQ's codec library (`llamacpp/refine/gguf_codecs.py`): IQ3_XXS (grid + parity-coupled signs,
`block_refine.py`), IQ4_NL / IQ4_XS (product VQ, `product_refine.py`), Q6_K (dense tensors, embed / head) — **not
IQ2_S** (gate / up of ~half the layers; the library has IQ2_XXS / IQ2_XS only) and not the type-42 down projections of
layers 8 / 10 / 13. The released MACaQ-R command enables only Q4_K / Q5_K / Q6_K, so the IQ refiners need wiring (or
our own port, Apache-2.0 with attribution). Needs per-layer Hessians from calibration (BF16 checkpoint on VENE + a
teacher for the activations) and the 21-case KL gate. Composes with WORKPLAN Q2 / Q3 (router / HC exactness).
- Full MACaQ on GGUF (activation transforms) would need a runtime transform per linear in our core (we have
  Hadamard kernels from the EXL3 era) and a re-quantization — larger change, unclear win over refinement alone.

**EXL3 path:** (1) the basis change adds little — EXL3 already rotates both sides (input / output sign flips +
Hadamard, input-channel scales); (2) flip-refinement does not transfer directly: a trellis code's bits are coupled
(changing one weight's bits changes the states of the following weights). The analogue would be a post-LDLQ
**block coordinate descent over tiles** — re-run each tile's Viterbi against a target corrected by the *final* errors
of all other tiles (LDLQ only feeds back errors of rows already done, in one direction), iterated; EXL3 today
polishes only the scales afterwards (`refit_scales`). Speculative; measurable with the same offline Viterbi as the
vector-trellis test.
- Not relevant here: MACaQ's MXFP4 W4A4 mode (4-bit activations; no FP4 tensor cores on the 3090).

## First experiments (when the track starts)

Two paths, decided by the owner 2026-11-16; both end at the 21-case decode KL and 4-case prefill KL vs the current
bundle at equal size.

**GGUF path** (the bundle's own formats; no engine change unless noted)

- G1. **Allocation readout:** the exact per-tensor formats / bpw of UD-IQ3_XXS (`tools/gguf_inventory.py`).
- G2. **Flip-refinement of the bundle in place (MACaQ-R method, owner 2026-11-16):** Hessian-aware coordinate
  descent over single codes (adjacent level / sign / grid point; IQ3_XXS parity-coupled sign pairs), block scales and
  formats unchanged — the engine reads the result as is. Covers IQ3_XXS, IQ4_NL, IQ4_XS, Q6_K via MACaQ's codec
  library (Apache-2.0; wire its IQ refiners or port them, with attribution); **IQ2_S needs a refiner of our own**
  (MACaQ has IQ2_XXS / IQ2_XS only), and the type-42 tensors of layers 8 / 10 / 13 too. Inputs: per-layer Hessians
  from calibration (BF16 checkpoint + a teacher for the activations; MACaQ used unsloth's UD-IQ4_XS as teacher for
  Flash Next), our calibration corpus; WORKPLAN Q2 / Q3 (router / HC exact) first. Measure per tensor: Hessian
  objective before / after; per model: KL.
- G3. **Lossless parts** of the GGUF (embedding, n-gram table) per "Lossless parts of a quant" above.

**EXL3 path** (our own trellis quants)

- E1. **EXL3 at UD's allocation:** quantize with the EXL3 pipeline at per-tensor bitrates matching UD (recipe file:
  down ~4.5, gate / up ~2.5–3.1, dense ~6 / 8) — 21-case KL vs UD-IQ3_XXS at equal size. Needs quant-study 09's
  pipeline and calibration (Hessians) on our corpus.
- E2. **Post-LDLQ pass over tiles (owner 2026-11-16):** after LDLQ, iterate block coordinate descent over the 16 × 16
  tiles — re-run each tile's Viterbi against its target corrected by the **final** errors of all other tiles in the
  Hessian metric (LDLQ feeds back only the errors of rows already quantized, in one direction), keep a tile's new
  path only when `tr(E H Eᵀ)` drops; then refit the scales as EXL3 does. Offline first: our own Viterbi on real
  regularized tiles + Hessians of a few tensors — proxy error per sweep, then encode time per sweep (each sweep
  costs about one more trellis encode of the tensor).
- E3. **Vector trellis** (above): offline codebook test (scalar mul1 vs 2-weight hash vs 2-weight LUT at 2 / 2.5 /
  3 bpw), then a GPU GEMV prototype, then an AVX-VNNI CPU kernel.
- E4. **Allocation search:** KL sensitivity per tensor kind and layer (EXL3's sc_measure / sc_optimize method,
  untested on MoE upstream), then re-allocate at constant size.
- E5. Engine: the expert path reads the chosen coder (EXL3 kernels exist from the EXL3 era; mixed per-tensor rates,
  half-integer K and any new codebook need checking); SIMD-friendly trellis layout transcoded at load.

**Either path:** entropy-coded uniform only where neither applies (CPU-tier encodings, storage / transfer formats).

Pointers: quant-study 06 / 07, tools `ecsq_test.py`, `ecsq_test2.py`, `bespoke exl3 dump`.
