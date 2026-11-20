# Bespoke KV-cache quantization — design log

Living document, started 2026-11-20 (owner + agent). **This is the single place for the KV-cache quantization
design**: the constraints, the current planned design, and every decision taken or rejected with its reason. It folds
in the KV-quant material previously spread over DESIGN §4.3 / §5.3, CARRYOVER (J8, R2-R4, R6), WORKPLAN §6 (D1, D2),
the research roundup of 2026-11-07 §4 and the paper survey of 2026-11-16. Weight quantization has its own log:
[QUANT-DESIGN.md](QUANT-DESIGN.md).

**Scope:** the *format* of the attention KV cache (bits, grouping, transforms, per-layer choice) and how it is chosen.
Out of scope here: KV residency / streaming / sparse attention (DESIGN §4.3, CARRYOVER R1, J7) except where they
constrain the format; the Gated DeltaNet recurrent state (a separate problem, §7).

**Rules for editing** (as in QUANT-DESIGN)
- Update §4 whenever a decision changes it; never leave it describing a design we no longer hold.
- Every accepted, rejected or deferred idea gets a row in §6 with date, reason, evidence and a *reopen if* condition.
  Do not delete rows; mark them superseded.
- Before proposing a KV-quant idea, search §6.
- Numbers carry their source (LOG entry, CARRYOVER item, paper, or "estimate").

---

## 1. Goal

Per resident model, a few named KV recipes (near-lossless, q8-equivalent, compact) that minimise KV bytes per token at
a KL cost within the noise of today's q8 KV. Fewer bytes buy: more cells in the VRAM window, less host ↔ GPU streaming
at depth, VRAM returned to the expert cache, and on small cards (cherry, aux1) context that would otherwise come out of
the expert cache.

**Timing (owner, 2026-11-16):** after parity + 10 % on the VENE engine (WORKPLAN §6). Until then KV stays q8.

## 2. Context

### 2.1 Models and KV shape

| Model | Attention layers | KV heads × head dim | KV per token | Source |
|---|---|---|---|---|
| Qwen3.8 Flash Next (VENE) | 12 of 48 (rest Gated DeltaNet) | 2 × 256 | bf16 24 KiB; our q8 records 12.4 KiB (528 B per layer per K or V) | config; L-194; ~4.8 GiB / 200k (RadianceMemory) |
| Sage A1.5 (CHERRY) | 10 of 40 | 2 × 256 | f16 20 KiB, q8_0 10.6 KiB, KVarN-6 8.1 KiB | DESIGN §1 budget |

Both are GQA with only 2 KV heads: the cache is already compressed along heads, which makes very low bit widths riskier
(KIVI's multi-query Falcon case, K-008). Flash Next has QSA, a trained query-aware sparse attention (top 512 four-token
blocks), which makes window residency possible (CARRYOVER R1).

### 2.2 Today (VENE engine)

- **q8 KV, 256k native RoPE** (WORKPLAN fixed constraint; Strata's `--kv int8` format). Record per cell per K or V:
  512 int8 codes + 8 fp16 scales (one per 64 values) = 528 B vs 1,024 B fp16 (L-154, L-194).
- KV streaming: host copy of the records; a VRAM window (32k cells) whose pages hold the q8 records since SD4 (L-194:
  832 → ~430 MiB VRAM, +185 expert slots, −3.6 % ms/token). Attention rebuilds x' = fp16(code · scale) on load,
  bit-identical to the fp16 path.
- Prefill attention reads the q8 records directly (L-154, Strata's prompt_attn_i8v3 method).
- The MTP drafter's K / V are INT8 too (as Strata's mtp.cpp, L-179).

### 2.3 Prior results we start from

- **q8 KV vs f16 costs KL ~0.001-0.0015** (Sage sparse-port precision floor, SPARSE-PORT.md).
- **JunkInfer KVarN-6** (CARRYOVER J8): 128 × 128 tiles, Sinkhorn-style dual-axis variance balancing, 6-bit affine
  codes, 208 B/cell vs q8_0's 272 (−23.5 %), exact q8_0 ring for the newest cells; KL 0.00136 at 130k; 200k decode
  33.1 → 34.5 t/s. Default there since 2026-10-31.
- **RadianceMemory AutoQuant on Flash Next** (CARRYOVER R2): seven layouts (i8h, fp8, fp8_v4, k6_v4, k5_v4, k4h_v4,
  …), three zero-bit transforms (Hadamard rotation, V-mean centring, V predicted from K by a calibrated affine map);
  near-lossless 9.56 KiB/token at KL 0.0065, fp8-equivalent 5.28 vs 6.75 KiB (−22 %), compact 3.76 KiB (−44 %, ΔNLL
  +0.0008).
- **Noise floor** (CARRYOVER R3): re-running the bf16-cache model with only the prefill chunk size changed (64 vs 2048)
  costs KL 0.0243 ± 0.0026 on Flash Next (accumulation order flips MoE routing, then saturates).
- **Drafter sensitivity** (CARRYOVER R4): the MTP head shares the last attention layer's cache; 2-bit V there cut
  acceptance 0.63 → 0.41 with the trunk's KL unchanged.

## 3. Requirements

- **K1 Quality:** each recipe's KL vs a bf16-cache reference within the stated tier (near-lossless ≈ q8's ~0.001-0.0015;
  q8-equivalent ≤ q8 + noise), judged against the measured noise floor with paired per-position differences.
- **K2 MTP acceptance** must not drop beyond noise (R4).
- **K3 Decode speed at depth** ≥ today's q8 (bytes saved must not be eaten by dequant cost in attention).
- **K4 Prefill:** the int8 prefill attention path (L-154) or an equivalent must exist for each layout used.
- **K5 Streaming-compatible:** fixed-size records per cell (or per small cell group), so the host copy, VRAM pages and
  raw miss copies (SD4) keep working; appends must not rewrite old records except at group seals.
- **K6 Determinism:** byte-exact records whatever the prefill chunking / batch (DESIGN §4.7).
- **K7 Per-resident, measured once:** the recipe is a property of the model; the machine only limits which layouts
  have fast kernels.

## 4. Current planned design (v0, 2026-11-20)

### 4.1 Search (from DESIGN §5.3, RadianceMemory's `rad-autoquant`)
1. Measure the noise floor first (R3); fix prefill chunking in every reference and candidate run.
2. Run each candidate layout uniformly against the bf16-cache reference; screen out dominated layouts.
3. Per-layer costs (one layer changed at a time), K and V separately; knapsack for the fewest bits under the KL limit.
4. Verify and refit on the device: per-layer costs are not additive; a second pass on the lower hull of the uniform
   layouts (removed 0.25-1.87 bits per element there).
5. Score MTP acceptance (R4) alongside KL.
6. Tune / held-out split of the evaluation texts.
Output: named recipes per bundle (near-lossless, q8-equivalent, compact).

### 4.2 Candidate layout family
- **Baseline:** q8 records (today).
- **RadianceMemory layouts:** i8h, fp8, k6_v4, k5_v4, k4h_v4 (fp8_v4 excluded, K-006).
- **KVarN** (arXiv 2606.03458; JunkInfer KVarN-6): Hadamard + dual-axis variance normalisation, 2-6 bits (K-005).
- **KIVI-style** (K-008): K quantized **per channel** (scale + zero per channel over token groups of 32), V **per
  token**, asymmetric INT4 / INT2.
- **Zero-bit transforms:** Hadamard rotation of K (alternative to per-channel K for outlier channels — test both per
  layer), V-mean centring, V predicted from K (affine).
- **Global knob:** a full-precision (or q8) recent window R ∈ {0, 64, 128} tokens (KIVI; JunkInfer's q8_0 ring). It
  also lets per-channel K seal a group only when 32 tokens are complete.

### 4.3 Expectations (estimates)
4-bit-class K / V viable on most layers; 2-bit V not in VRAM (R6) and not on the drafter's layer (R4); 2-bit K only
where the search shows it. Gains are in streaming / window bytes, not capacity: KV is small here (12 of 48 layers).

## 5. Evaluation protocol
- KL vs bf16-cache reference at 32k / 128k / 256k contexts (code + natural text), paired per position, block bootstrap.
- MTP acceptance on the same texts. Decode t/s at depth (dbench / served A/B) and prefill (pfab) for the chosen recipe.
- Noise floor re-measured per resident (R3).

## 6. Decision log

| ID | Date | Idea | Status | Reason | Evidence | Reopen if |
|---|---|---|---|---|---|---|
| K-001 | 2026-11-06 | Per-layer, K / V-separate layout search (autoquant) | ACCEPTED (after parity + 10 %) | A per-layer choice beats one uniform format; the result is a property of the model | CARRYOVER R2; DESIGN §5.3; WORKPLAN D1 | — |
| K-002 | 2026-11-06 | Judge recipes against the measured noise floor, paired per position; fixed prefill chunking | ACCEPTED | Chunk order alone costs KL 0.0243 on Flash Next | CARRYOVER R3 | — |
| K-003 | 2026-11-06 | MTP acceptance as a search gate | ACCEPTED | 2-bit V on the shared last layer cut acceptance 0.63 → 0.41 at unchanged trunk KL | CARRYOVER R4 | — |
| K-004 | 2026-11-14 | q8 KV records at 256k (Strata's kv_q8 format) as the standing format until the search runs | ACCEPTED (standing) | Parity with Strata; q8 vs f16 ≈ KL 0.001-0.0015; VRAM pages hold records (SD4, −3.6 % ms/token) | DESIGN §1.2; L-154; L-194 | — |
| K-005 | 2026-11-07 | KVarN (Hadamard + dual-axis variance normalisation, 2-6 bits) as one candidate layout | ACCEPTED (candidate) | JunkInfer KVarN-6: −23.5 % bytes vs q8_0, KL 0.00136 at 130k, +4 % decode at 200k; per-layer KVarN inside autoquant is new as far as we know | CARRYOVER J8; research roundup 2026-11-07 §4; WORKPLAN D2 | — |
| K-006 | 2026-11-07 | RadianceMemory's negative results: 2-bit V in VRAM, fp8_v4, FP4, learned and data-adaptive rotations, outlier retention, importance-driven demotion | REJECTED (by their measurement) | Measured negative on Flash Next | CARRYOVER R6 (read their paper §8 before reopening) | Our measurement contradicts theirs on a layout they did not test with our kernels |
| K-007 | 2026-11-16 | EvolKV (evolutionary per-layer KV *budget* allocation) | REVIEWED, not adopted | Searches token budget (eviction), not precision; the search principle is already in K-001 | Paper survey 2026-11-16 | — |
| K-008 | 2026-11-20 | KIVI (Liu et al., ICML 2024, arXiv 2402.02750): K per channel (token groups of 32), V per token, asymmetric INT2 / INT4, tuning-free; full-precision recent window R = 128 | REVIEWED — layouts and the recent-window knob ADDED to §4.2 | K has fixed outlier channels; V error must stay inside a token because attention is sparse. Llama-2-13B 2-bit CoQA: K-T/V-T 52.9, K-C/V-T 63.5, K-C/V-C 2.9 (fp16 66.4). Recent window carries hard tasks: GSM8K 2-bit 12.2 → 20.8 with it (fp16 22.7). Group 32-64 fine, 128 worse. Caveats for us: GQA with 2 KV heads is already compressed (KIVI's multi-query Falcon-7B needed 4 bits) → expect 4-bit viable, 2-bit doubtful; per-channel K is an alternative to Hadamard for K outliers; KIVI caches post-RoPE keys (KVQuant quantizes pre-RoPE) — test post-RoPE first | KIVI paper | — |

## 7. Open questions
1. Per-channel K vs Hadamard-rotated K per layer: which wins on Flash Next's 12 layers (and do they combine)?
2. Post-RoPE vs pre-RoPE K quantization (KVQuant): accuracy vs the cost of applying RoPE at read time.
3. Recent-window size and precision (fp16 vs q8 ring) — global or per layer?
4. Kernel cost of sub-8-bit layouts in attn_partial_gqa3 / the int8 prefill attention (K3, K4) on the 3090 and RDNA2.
5. The Gated DeltaNet recurrent state (~63 MB per sequence on Sage, f32): quantizable? No GDN-specific source found yet
   (research roundup 2026-11-07).
6. Literature not yet reviewed: KVTuner (2502.04420, layer-wise mixed K/V precision), KVQuant (2401.18079),
   TurboQuant / PolarQuant, KVLinC (2510.05373), OTT (2505.10938), SKVQ, GEAR, ZipCache, IntactKV.

## 8. References
- [DESIGN.md](DESIGN.md) §4.3 (KV subsystem), §5.3 (KV autoquant), §1 (KV budgets).
- [CARRYOVER.md](CARRYOVER.md) J7, J8 (JunkInfer), R1-R6 (RadianceMemory).
- [research/2026-11-07-quant-prefetch-kv-roundup.md](research/2026-11-07-quant-prefetch-kv-roundup.md) §4.
- [research/2026-11-16-paper-survey.md](research/2026-11-16-paper-survey.md) (EvolKV).
- [plans/sd/sd4-int8-kv-window.md](plans/sd/sd4-int8-kv-window.md); engine LOG L-154, L-194.
- RadianceMemory paper `docs/paper/Infinite_KV_Cache.pdf` (layouts, AutoQuant, noise floor, 22 negative results).
