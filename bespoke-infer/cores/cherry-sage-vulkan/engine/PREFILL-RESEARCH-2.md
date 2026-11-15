# Prefill research, round 2: structural options

Written 2026-11-16. Complements `PREFILL-PLAN.md`. Everything here is either measured on this machine or arithmetic
from measured numbers. Section 1 lists what is already settled so it does not get re-proposed.

---

## 1. Explicitly excluded — already tried, measured, or decided

| Excluded | Reason, and where it is recorded |
|---|---|
| `v_dot2_f32_f16` inner loop | Not reachable from GLSL; 0 instructions emitted (PREFILL-PLAN §2) |
| wave64 workgroups | +5 % f32 / −4 % packed f16, measured |
| f32 accumulation to dodge precision | 21.7 TFLOP/s peak vs 19.8 needed = 91 % of peak |
| Wider tiles by adding **rows** | 128 rows measured 7.46 s vs 6.13 s, 22/24 |
| 128-column tiles (at the old blocking) | 6.34-6.58 s vs 5.49-5.81 s, measured twice |
| >64 KiB LDS per workgroup | 72 KiB kills the process |
| Power-of-two LDS strides | 4-way 1.9×, 8-way 3.8×, 32-way 14.8× |
| f16 flush-cadence tuning | Summation-order noise (L-016) |
| Adaptive ubatch from free-VRAM accounting | Does not predict the driver's cliff |
| MoE on `p_gemv_rows` instead of the tiled GEMM | 9.87 s vs 7.95 s, measured |
| Ubatch sweep beyond 3584 | VRAM cliff; 4096 = 8.52 s at gib 11 |
| Expert residency sweep | gib 11 optimal (10.26 s vs 10.94 at gib 7) |
| Host routing micro-optimisation | Zero wall-clock change; hides behind the GPU queue |
| int8/int4 requantisation of weights | Quality constraint: EXL3 4.0 bpw by decision |
| MTP speculation | Verify row 15.9 ms vs decode 19-25 ms |
| Output caching, layer skipping, precision trimming | Parity constraint |
| llama.cpp as a calibration target | Excluded by user decision; the requirement is to beat it, not match it |
| Attention block-triangular skipping | **Already implemented**: `p_attn.comp` caps the key loop at `n = pos0 + row + 1` per row |

Also excluded because it does not apply at prefill sizes:

- **Persistent megakernel / dispatch fusion.** Prefill issues about 6 kernels × 40 layers × 4 ubatches ≈ 960
  dispatches plus rotate passes. At a measured 3.11 µs per launch that is **~3 ms, or 0.05 % of 6.17 s.** The vLLM
  profile that found 26 % idle from launch overhead was measuring *decode* (2,553 kernels per token). Irrelevant here;
  do not spend time on it.
- **Split-K for the dense GEMMs.** At M = 2,048 and N up to 9,216 there is already more parallelism than the GPU can
  hold. Split-K applies to the MoE shape only (kept in the plan as S5).

## 2. The headline: the GEMM is LDS-bandwidth-bound, and the fix is columns, not rows

Count the inner loop of the shipped kernel (`p_gemm.comp`, k-step 64, 64×64 tile, 256 threads). Per thread, per
k-pair group of 4 k values:

    4 shared loads of weights  (Ws[q*2][cp], Ws[q*2+1][cp], Ws[q*2][cp+32], Ws[q*2+1][cp+32])
    16 shared loads of inputs  (RPT=8 rows x 2 k-pairs)
    32 packed FMAs             (8 rows x 4)
    => 20 shared loads per 32 FMAs = 0.625 loads per FMA

Now the hardware budget, measured (PREFILL-PLAN §2 and the same-card profile): **LDS serves 32 banks × 4 B =
128 B per cycle per CU**, which is exactly one wave-wide 4-byte load per CU cycle. A CU has **4 SIMD32s**, each able
to issue 1 instruction per cycle. So per CU cycle: 4 arithmetic issues possible, but only **1 shared-memory load**.

For the loop above, per 52 instructions: issuance needs 52/4 = **13 cycles**, LDS needs **20 cycles**.
**LDS is the binding constraint at 65 % over budget**, which is why the kernel sits at 25 % of packed peak and why
every attempt to add rows made it worse — a wider row tile adds accumulator registers and *no* improvement in the
load:FMA ratio, because the column count per thread stayed at 2.

**The fix is more output columns per thread (register blocking), giving each loaded weight more reuse:**

| Blocking | Outputs/thread | LDS loads/FMA | LDS demand vs 25 % budget |
|---|---|---|---|
| 8 rows × 2 cols (today) | 16 | 0.625 | 38 % — over budget |
| 8 × 4 | 32 | 0.375 | 23 % — at budget |
| **8 × 8** | **64** | **0.250** | **15 % — under budget, FMA-bound** |

8×8 at 256 threads means a **128 × 128 tile** (16 thread-rows × 8, 16 thread-cols × 8). LDS per k-step of 8 k-pairs:
`Xs[128][8]` = 4 KB and `Ws[8][128]` = 4 KB = 8 KB total, well inside the 64 KiB cap, leaving room for double
buffering.

Register cost: 64 outputs. Held as packed f16 accumulators along k plus an f32 flush pair, that is 32 HV2 + 32 f32
≈ 64-96 VGPRs, which lands in the **8-16 wave/SIMD** occupancy band — the same band the current kernel occupies.

**Measured three ways.** Isolated (`micro mix`, shader `ml_mix`), then with realistic traffic (`micro real`, shader
`ml_real`: 32 B of global weight streaming per thread per iteration plus trellis-shaped nibble extraction).

Isolated:

| Mode | LDS loads/FMA | Achieved FMA rate | vs no-load peak |
|---|---|---|---|
| 0 | 0.625 (today) | **4,215 GFMA/s** | 41 % |
| 1 | 0.250 (8×8) | **9,689 GFMA/s** | **95 %** |
| 2 | 0 (reference) | 10,224 GFMA/s | 100 % |

**2.30× from register blocking alone, at 95 % of the arithmetic peak.**

With realistic traffic (`micro real`):

| Mode | LDS loads/FMA | Achieved | vs mode 0 |
|---|---|---|---|
| 0 | 0.625 (today) | 2,120 GFMA/s | 1.00× |
| 1 | 0.250 (8×8) | 4,196 GFMA/s | **1.98×** |

So the gain degrades from 2.30× to **1.98×** once global weight streaming and decode work are in the loop — still
essentially double, and above the 1.5× floor the projection assumed. Use **2×** for planning. On the GEMM path that is
2.54 s → 1.28 s, and it remains the single largest lever.

**Rejected on integrity grounds:** an 8×16 blocking variant reported 16,588 GFMA/s, which is **1.5× the card's own
measured f32 peak** and above even the no-load reference in the same run. That cannot be real; the counting or the
compiler's output is wrong and I have not isolated which. Do not use it, and do not conclude anything about blockings
beyond 8×8 from it.

## 3. Lazy KV allocation frees 4.3 GB of VRAM for experts

Measured in `sage.rs` (lines 419-421, 536-538): the KV cache is allocated at `max_ctx = 262,144` for every attention
layer, up front, regardless of the prompt.

| Buffer | Per layer | × 10 layers |
|---|---|---|
| K (f16) | 268 MB | 2.68 GB |
| V (int8) | 134 MB | 1.34 GB |
| V scales (f32/32 dims) | 17 MB | 0.17 GB |
| Sparse metadata | 12.6 MB | 0.13 GB |
| **Total** | **432 MB** | **4.32 GB** |

At the 7,183-token prompt those buffers need **115 MB**. So **4.2 GB of the 15.35 GiB card sits unused during the
whole prefill** — 27 % of VRAM. At 1.57 MB per expert, that is **2,672 experts**, on top of the ~4,876 resident at
`expert-gib 11` out of 7,680.

**Measured, and it makes this lever more urgent than written** (`micro bw`): VRAM reads at **519.2 GB/s**, GTT
(host memory over PCIe) at **12.4 GB/s** — a **42× penalty** for every host-resident expert the GEMM touches. The
external profile quoted 7.1 GB/s on an x8 root port; this card's port is Gen4 x16 and reaches 12.4.
Empirical anchor for the payoff: moving 2,704 experts from GTT to VRAM (`expert-gib 7` -> `11`) bought **0.68 s**.
Lazy KV moves a comparable 2,672, so expect **~0.65 s, about 10 %**.

Consequence: host-resident experts drop from 37 % toward ~2 %. The gib-7 → gib-11 experiment (5,508 → 2,804 host)
bought 0.68 s; freeing another 2,672 should buy at least as much again, and possibly the removal of the ubatch-4096
cliff (which is a VRAM-pressure cliff).

**Implementation:** size KV from the actual sequence plus a growth margin, and reallocate-and-copy when a decode
extends past it. Growth is rare and cheap (115 MB copy). Trade-off: a reallocation during decode must not fragment the
arena, so allocate a growth-doubling policy with headroom.

## 4. Layer-major scheduling — REVERSED: it is a 3.5x traffic reduction, not a trap

Earlier I rejected inverting the loop on the grounds that a bigger batch activates more distinct experts. **That premise
was wrong, and the routing data says so.** Counted from `calib/sage-route-counts-junkinfer-26k.json` (26,281 tokens,
40 layers, 256 experts, 8 slots per token), using the per-layer expert frequencies to compute the expected number of
distinct experts touched:

| Batch | Distinct experts per layer, mean (min-max) |
|---|---|
| 2,048 tokens | **206** (185-249) |
| 7,183 tokens | **233** (213-255) |

Routing is close to uniform, so a 3.5x larger batch raises diversity by only 13 %. Meanwhile the current chunk-major
schedule re-reads that near-identical set once per chunk:

| Schedule | Expert weight bytes per layer | Per prompt (30 MoE layers) |
|---|---|---|
| chunk-major, 4 x 2,048 (today) | 4 x 206 x 1.57 MB = **1.29 GB** | **38.8 GB** |
| layer-major, 1 x 7,183 | 233 x 1.57 MB = **0.37 GB** | **11.0 GB** |

**3.5x less expert traffic.** And the traffic model finally agrees with the measurement: at `expert-gib 11`, 37 % of
experts sit in host memory, so 0.37 x 38.8 GB = 14.4 GB crosses PCIe at the measured 12.4 GB/s = **1.16 s**. Reducing
the host fraction from 72 % (`gib 7`) to 37 % (`gib 11`) predicts a 0.56 s saving; the measured saving was 0.68 s.
Consistent.

**Revised verdict: layer-major is a first-order lever (~0.8 s, 13 %), second only to the GEMM retile.** Cost: all
tokens' activations must be live across a layer (7,183 x 2,048 x 2 B = 29 MB per tensor) and the MoE gather becomes
57,464 slots (235 MB at f16). Both are affordable; both must be budgeted against the 15.35 GiB card.

Combined with section 3 this is the same lever twice: layer-major cuts expert *passes* by 3.5x, lazy KV cuts the
*fraction* that crosses PCIe from 37 % toward 2 %. Together they take expert traffic from 14.4 GB per prompt to well
under 1 GB.

## 5. Attention sits at 8 % of peak — the constraint is the key loop, not the registers alone

`p_attn` does 4.2 TFLOP (already causal — the key loop is capped per row) in 1.09 s = **3.9 TFLOP/s = 8 % of packed
peak.**

**The reduction-amortisation mechanism I proposed here is falsified** (`micro red`). Two variants, same shapes:
one 32-lane reduction per score, versus four scores reduced together as a `vec4`:

| Variant | scores/s | relative |
|---|---|---|
| 1 reduction per score (today) | **3.20e12** | 1.00× |
| 4 scores per vec4 reduction | 9.29e11 | **0.29× — 3.4× worse** |

The score path with 8 dims per lane already runs at **~22 TFLOP/s, i.e. the f32 arithmetic peak** (3.2e12 scores/s ×
7 flops). So the reduction is *not* 40 % of the arithmetic, and packing reductions into a vec4 costs more than it
saves — a vec4 subgroup add is four shuffle sequences, not one. Both halves of the original claim were wrong.

**The real limit is K/V re-reads from memory.** Per (row, key) pair the kernel reads 1,024 B of K (2 kv heads × 256
dims × f16) and 512 B of V (int8). The triangular sum over 7,183 rows is 25.8e6 pairs per layer:

    25.8e6 pairs x 1,536 B x 10 layers = 396 GB of K/V traffic per prefill

Against L3 at ~1,890 GB/s that is a floor of **210 ms**, and against DRAM at 519 GB/s it is **763 ms**. Measured
attention time is 1,090 ms, so the kernel is memory-bound, as those numbers say, with latency and the two barriers
per key chunk on top.

**The fix is the same retile, for a different reason: reuse, not reductions. Measured** (`micro kv`, shader
`ml_kvreuse`, T=4,096, 2 kv heads, keys staged 64 at a time in shared, R query rows per workgroup):

| Rows per workgroup | K bytes read | ms | GB/s | speedup |
|---|---|---|---|---|
| 1 (today) | 8.59 GB | 29.59 | 290 | 1.00× |
| 2 | 4.30 GB | 16.48 | 261 | 1.79× |
| 4 | 2.15 GB | 15.30 | 141 | **1.93×** |
| 8 | 1.08 GB | 15.36 | 70 | 1.93× (no further gain) |

The traffic does fall by 4×, but time falls only **1.93×**, because at R=4 the workgroup becomes arithmetic-bound
(achieved bandwidth halves to 141 GB/s). R=8 halves traffic again and changes nothing. **Plan on 1.9× on attention, not
2-3×**, and stop at 4 rows: extra rows cost shared memory and buy nothing. Keep one reduction per score — that part is
already optimal.

## 6. Chunked (parallel) GDN scan — estimate WITHDRAWN, the microbenchmark cannot represent it

Built it anyway (`micro gdn`, shader `ml_gdn`): h_t = a_t h_{t-1} + b_t per feature, T = 7,183, F = 2,048, layout
[feature][token], four passes (sequential baseline, per-chunk product/local, chunk-state scan, replay).

| Form | Time | Per layer (30 layers) |
|---|---|---|
| sequential, C = 1 | 5.49 ms | 183 us |
| chunked, C = 64 (3 passes) | **11.00 ms** | 367 us |

Two things follow, and both cut against the original claim:

1. **Chunking a plain recurrence is 2x slower**, not faster — the prefix passes add a second walk over the same data plus
   a serial scan over 64 chunk states, and the sequential version was never latency-bound at this shape.
2. **The modelled recurrence is ~80x cheaper than the real `p_gdn`**, which costs 15 ms per layer against the 183 us
   measured here. So `p_gdn` is dominated by work this benchmark does not contain — the convolution, the gates and the
   per-token matrix operations — and no conclusion about chunking the real kernel can be drawn from it.

**Verdict: the 0.2-0.3 s estimate in the earlier version of this document was unfounded. Withdrawn.** The real kernel
has to be read before anything is claimed about it, and the "sequential scan" framing was probably wrong about why it
costs 447 ms.

## 7b. Queue overlap — not testable in the current harness

`rt.rs` creates a single device queue, so two command buffers cannot be in flight at once and concurrency cannot be
measured. Testing it needs a second queue at device creation (a small change to `lib.rs`, but it touches core setup) plus
semaphore dependencies in the recorder. Until then the 0.2-0.4 s estimate is unsupported rather than verified.

## 7. Overlap the memory-bound passes with the compute-bound ones

`p_moe` (elementwise rotates) is 764 ms and 13 % of the prompt; it moves bytes and does almost no arithmetic. The GEMM
path is the opposite. RDNA2 exposes two async compute queues, and Vulkan can submit the rotate chain for layer *l+1*
concurrently with the GEMMs of layer *l* on a second queue with semaphore dependencies.

Expected **0.2-0.4 s** if the queues interleave well; risk that they do not, because both compete for the same LDS and
L2. Cheap to prototype (one extra queue and two semaphores), and it is the only idea here that reduces wall-clock
without reducing work. Tell-tale to check first: run the rotate pass alone and confirm it is memory-bound.

## 8. Check the trellis read pattern against the 128-byte fetch granularity

The same-card profile measures **128 B fetch granularity**, with a fully proportional penalty for sparse access.

**Closed by inspection, no change needed.** A trellis tile is `tile_u32 = d.words >> 1` words, and one tile holds 16
rows × 16 columns of 4-bit weights = 256 weights = 128 bytes = exactly one fetch granule. Consecutive `n` tiles are
contiguous, and the eight subgroups in a workgroup each read one `dn`-offset tile, so a wave covers 8 × 128 B = 1 KB of
contiguous weight memory. The decode path already matches the hardware's granularity; re-laying the checkpoint out
would buy nothing.

## 9. Revised arithmetic

Full budget for 4,000 tok/s is 1.80 s: GEMM ≤ 1.0 s (31 TFLOP/s = 63 % of packed peak), attention ≤ 0.30 s
(14 TFLOP/s = 28 % of peak), everything else ≤ 0.5 s.

| Lever | Section | Expected | New total |
|---|---|---|---|
| today | — | — | 6.17 s |
| 8×8 register blocking | §2 | **1.98× measured with realistic traffic** (2.30× isolated) | 3.6-4.5 s |
| Lazy KV | §3 | **~1.0 s** (host expert traffic 14.4 GB at 12.4 GB/s) | 2.8-3.4 s |
| Layer-major scheduling | §4 | **~0.8 s** (expert passes x4 -> x1, 3.5x less traffic) | 2.0-2.6 s |
| Attention retile (K/V reuse, 4 rows) | §5 | **1.93× measured** | 2.7-3.9 s |
| Rotate overlap | §7 | 0.2-0.4 s, **untestable in this harness** | — |
| Chunked GDN | §6 | **WITHDAWN** — microbenchmark cannot represent the kernel | — |
| Trellis layout | §8 | unknown, 0-10 % | 2.2-3.5 s |

Order by leverage per unit effort: **§2 (register blocking) → §3 (lazy KV) → §7 (overlap) → §5 (attention retile) →
§6 (GDN) → §8**. Sections 2 and 3 together are probably enough to pass 2,000 tok/s; 4,000 needs all six and the GEMM
at the top of its range.

Note what is *not* on this list: nothing here changes the semantics of the model, the quantisation, or the features.
Every item is a scheduling, tiling, or allocation change.
