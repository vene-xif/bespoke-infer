# Prefill audit — qkvr / router_mrow / mix_fused (cherry-inkling2-vulkan, gfx1030)

Read-only audit. No repo edits, no GPU runs. Sources read: `engine/shaders/{qkvr,router_mrow,mix_fused}.comp`,
`engine/src/engine.rs` (qkvr dispatch 4351-4381, `mixes()` 3643-3730, router dispatch 5097-5104),
`engine/LOG.md` L-058, prior `research_pf_qkvr.md` / `prefill_audit_non_gemm.md`.
Shape: D = 2304, 24 layers, n_head 24, n_kv 8, hd 128, n_exp 128, top_k 8, n = 2048 rows/chunk.

**Measurement basis.** The three timings come with per-shader dispatch counts. Everything below is derived from
those counts plus the per-dispatch byte count from the shader source; the only unknown is rows/dispatch, taken as
2048 (the chunk size every prior audit used, and the value that reproduces `8.15 GB / 31.64 ms` in
`research_pf_qkvr.md` exactly at KV=0). If the recorded n is m rows, divide every GB/s by m/2048 and multiply the
per-call µs by n/m. Conclusions do not depend on n.

---

## 1. qkvr.comp — 31.9 ms, 96 calls (332 µs/call)

### Bytes and achieved bandwidth
Default profile: KV=0 (`conv_kv_fused` owns K/V), rot=0, emu=0, qrows=1, untrimmed gy=64.

| per row | bytes | note |
|---|---|---|
| Q arm (24 heads x 128 d) | 24.6 KB | 12.3 read + 12.3 write |
| qclip reload (24x128 f32) | 12.3 KB | same 12 KB array every row → L2 hit |
| R arm (24 heads x 16 d) | 3.1 KB | r+w |
| rclip reload | 1.5 KB | L2 |
| **total logical** | **41.5 KB** | |
| of which true DRAM | 27.7 KB | Q+R only |

Per call: 85.0 MB logical, 56.7 MB DRAM. 96 calls: **8.16 GB logical** (matches the 8.15 GB research figure) and
5.44 GB DRAM.

- **Logical: 8.16 GB / 31.9 ms = 256 GB/s = 50 % of 512 GB/s.**
- **True DRAM: 5.44 GB / 31.9 ms = 170 GB/s = 33 % of 512 GB/s.**
- 131,072 WGs/dispatch (2048 rows x 64 heads) x 96 = 12.6 M 64-thread WGs, each moving 1.5 KB.

### Exact bottleneck: workgroup granularity, not memory
Per-WG budget: 131,072 WGs / 332 µs = 395 WGs/µs. With 40,960 lane-slots/ns of issue capacity the kernel uses
~0.03 % of issue; each WG is a load → 6-step shuffle reduce → store dependency chain of ~1.5 KB. 24 VGPR, 0 spills,
0 LDS, 32 waves/SIMD (RADV shaderstats, from `research_pf_qkvr.md`), so **occupancy and VGPRs are not the limit** —
the WG count and per-WG serial latency are. DRAM floor for the same work is 56.7 MB / 512 GB/s = 0.11 ms/call =
**10.6 ms total**: qkvr is 3x off its own DRAM floor.

Secondary, exact costs:
1. 16 of 64 grid.y planes are no-op K/V WGs under KV=0 (25 % of WGs, zero traffic).
2. R arm: 24 WGs/row with 16 active lanes each (75 % lane waste) and 64 B transactions.
3. Vectorization is **impossible** for the Q arm: `clip_head`/`fwht` pair dims (t, t+64) and the RMS sum
   `ss = row_sum(x0²+x1²)` is a 64-lane tree over exactly that pairing. A vec2/vec4 layout (2t, 2t+1) changes the
   addition tree → not bitwise. Scalar loads are forced, not a defect. (Also why the qclip reload cannot be folded
   into a vec4 load.)
4. 0 barriers on the default path (rot=0, emu=0). Barrier count is not a factor.

### Exact (bitwise) optimizations
| # | change | basis | est. saving |
|---|---|---|---|
| A | ROWS 4 → **8 or 16** (`constant_id 1` = 512/1024); engine grid.x = `n.div_ceil(qrows)`; shader already generalized (`ROWS = WGS>>6`, `row = wgid.x*ROWS + tid>>6`, `wg_sum` only at WGS=64) | WGs/dispatch 131,072 → 16,384 / 8,192; WG count is the measured limit | **7-12 ms** (4-row alone 5-8, 8/16-row adds 2-4) |
| B | trim gy 64 → 48 with the KV=0 remap (already coded, `CHERRY_PF_QKVR_OPT` + `qkvr_trim_arm`, default off) | kills 25 % of WGs at zero traffic | **6-8 ms** |
| C | pack 4 R heads per wave: grid.y 48 → 30 (24 Q + 6 R), lane = head_in_group*16 + dim; reduce with `subgroupShuffleXor` strides 8,4,2,1 (xor 8/4/2/1 stays inside the 16-lane group, no mask) | R is 3.1 KB/row + 24 WGs/row of 64; 24 → 6 WGs. Bitwise iff `subgroupAdd`'s tree is descending-stride; it is (the 4-row selftest already proves `wg_sum` == `subgroupAdd` byte-exact for the same row). New spec word (3rd constant) + replay bit | **2-3 ms** |
| D | keep qclip hot in LDS per WG (12.3 KB, loaded once, 8/16 rows reuse) | saves ~3 of 4 VMEM clauses/head | **0 to −2 ms**; 12.3 KB LDS/WG caps WGs/CU — measure, do not assume |

A+B combined: 31.9 → ~16-19 ms. A+B+C: **~14-17 ms**, against a hard 10.6 ms DRAM floor. Do not promise below 13 ms.

**Do not do:** fold the Q clip / FWHT into `mix_fused`'s phase-3 store (the natural next step, removes the whole Q
arm). Phase 3 writes vec4 of 4 consecutive channels; `clip_head`'s `ss` needs the (t, t+64) tree. Different rounding
→ not bitwise. Also do not vectorize the Q arm (reason 3 above).

Verification: `selftest --filter qkvr_rows` (n 2/4/5 x KV 1/0 x rot 0/1/2/4/6 x emu 0/1, raw-u32 compares) extended
with qrows 8/16 and the R-packed grid; then spec-check + ABBA `bench-ram 32768`.

---

## 2. router_mrow.comp — 20.3 ms, 288 calls (70.5 µs/call)

### Bytes and achieved bandwidth
Per row: logits 128 f32 = 512 B, bias 128 f32 = 512 B (same 512 B array → L2), ids 8 u32 + w 8 f32 = 64 B.
**1088 B/row logical**; 2048 rows → 2.23 MB/call, 642 MB over 288 calls.

- **642 MB / 20.3 ms = 31.6 GB/s = 6.2 % of 512 GB/s** (logits alone: 302 MB → 14.9 GB/s).
- Memory roofline for the whole 288-dispatch set is **1.3 ms**. The shader is **~16x off**, matching the older
  "router is 90x off roofline" note (that measured a different, 1-WG/row build).

### Exact bottleneck: 8 serialized wave-wide top-k rounds
Per rank the code runs a dependent chain `subgroupMax(6 shfl) → subgroupMin(6 shfl) → subgroupBallot → findLSB →
subgroupShuffle`, i.e. ~40-50 cycles x 8 ranks ≈ 320-400 cycles/row of pure latency, with only 2 candidate experts
per lane. The 4-rows/WG layout does not help: rows are independent but *within* a row the 8 rounds cannot overlap,
and occupancy already exceeds the WG count's need. Grid `ceil(n/4)` = 512 WGs is 6.4x the 80 CUs. Shared-mem use is
512 B; VGPRs small. Nothing here is bandwidth-, LDS- or barrier-bound (one `barrier()` at the end).

### Exact (bitwise) optimizations
| # | change | basis | est. saving |
|---|---|---|---|
| A | **one-pass rank selection.** Write (v, pv, id) for the 128 experts to 1.5 KB LDS, one barrier; each lane computes `rank = Σ_{all 128} [(v_j > v_mine) or (v_j == v_mine and id_j < id_mine)]` over its 2 experts (128 independent LDS reads + compares, no serialization); lanes with rank < k store `ids[rank]=id`, `w[rank]=pv*inv*wscale` directly | (v desc, id asc) is a total order, so the *set* and *rank order* are identical by construction; `s = Σ_{i<k} top_pr[i]` is still summed in rank order (read the k stored pv back from LDS) → identical bits. NaN already folded to −3e38 and invalid to −inf, so tie-break is unchanged. Keep the legacy "empty ballot parks on lane 0" branch for k > ne | **8-12 ms** (16x → ~2-3x off roofline) |
| B | if A is deferred: skip `subgroupMin` when the max is unique (ballot count == 1, deterministic) | removes 6 shfl+min from the common path, 8 ranks | **3-4 ms** |
| C | hoist the bias array into LDS (512 B) per WG | bias is already L2-resident; LDS removes 4 VMEM clauses/thread | ~0.5 ms |

Note the vectorization angle is dead: 2 experts/lane at 8 B stride is already fully coalesced; the cost is the
reduction chain, not loads.

Verification: `selftest --filter pf_router_mrow` (currently 8/8 green) extended with random ties, all-equal logits,
k > ne, and rows 1/2/3 (sentinel rows) compared raw-u32 against `router.comp`; then spec-check, ABBA.

---

## 3. mix_fused.comp — ~65 ms, 240 calls (271 µs/call)

### Bytes and achieved bandwidth
Per row, per mix (ns states, nq queries, D = 2304 = 9 x 256; phase 1 reads, phase 3 re-reads + writes):

| mix kind | ns | nq | norm | bytes/row |
|---|---|---|---|---|
| msg (`loop_msg_query`) | 2 | 4 | no | 110.6 KB |
| attn (full pass) | 5 | 3 | yes (+3 nw) | ~175 KB |
| ffn | 5 | 1 | yes | ~147 KB |

Weighted ≈ 140 KB/row → 287 MB/call, 68.8 GB over 240 calls.

- **68.8 GB / 65 ms = 1.06 TB/s = 207 % of 512 GB/s.** The kernel is *above* DRAM peak, i.e. states/outputs are
  served from the 128 MB Infinity Cache (the per-row reuse window is 140 KB, fully L2-resident). **The DRAM roofline
  does not apply here**; the relevant ceiling is L2/IC (~2 TB/s) → ~53 %.
- LDS: 8,992 B static (ps 9x4x60 f32 + tot + coef + osc).

### Exact bottleneck: 540 dependent shuffle-reduce trees per row, most of them provably dead
Phase 1, per 256-channel slice: each lane builds `a[60]` and calls `subgroupAdd` on **all 60**. That is 60 trees x 6
butterfly steps = 360 shuffle+add per lane per slice → **3,240 dependent shuffle ops per lane per row**, plus 60 LDS
stores/slice. Phase 2 is 45 adds on 60 lanes; phase 3 is 64 lanes x vec4 (6 loads + 4 stores) = 1/4 the instructions
of phase 1 for the same bytes. Phase 1 is ~90 % of the kernel; it is issue/latency bound on the shuffle pipe, with
60 live accumulators inflating VGPR pressure. Scalar vs vec4 is forced: a vec4 channel load would change the
256-channel reduction tree.

Wasted work inside those 60 reductions:
1. **15 of 60 slots are always zero and never read.** `a[s*6+s2]` is written 0 for s2 < s; every read site uses
   `tot[min(s,s2)*6+max(s,s2)]` (upper triangle) or `tot[s*7]` (diagonal) — indices with s > s2 appear nowhere.
2. **Slots for s ≥ ns and qi ≥ nq are zero and never read** (`rr[s]`/`coef[s]`/`osc` only touch s, s2 < ns < nq).
   This is a uniform (push-constant) branch.

Live slots = ns(ns+1)/2 + ns*nq:

| ns, nq | live / 60 | dead shuffle work removed |
|---|---|---|
| 2, 4 (msg) | 3 + 8 = 11 | 82 % |
| 5, 3 (attn) | 15 + 15 = 30 | 50 % |
| 5, 1 (ffn) | 15 + 5 = 20 | 67 % |
| 6, 4 (worst) | 21 + 24 = 45 | 25 % |

### Exact (bitwise) optimizations
| # | change | basis | est. saving |
|---|---|---|---|
| A | **skip the dead `subgroupAdd` trees** (`a[k]` for s2<s, s ≥ ns, qi ≥ nq) and restrict the phase-2 fold `for t<60` to the same live index set | a value that is exactly 0.0 added into a tree of non-negative squares is bit-neutral, and those `tot[]` slots have no reader. Keep the full 60-slot `ps` layout (the debug `WRITE_PART` path must stay gated on its own `constant_id != 0` branch, which is never armed by the engine) | **20-30 ms** (65 → ~35-45) |
| B | merge the independent mixes of one `mixes()` call (`[msg, am]`) into one dispatch, grid.y = 2 | 96 paired launches x ~3 µs | **0.3-0.5 ms** |
| C | LDS-stage the states (55.3 KB for 6) so phase 3 stops re-reading global; requires folding `tot` per slice (9 extra barriers) to free `ps` | exactness holds (per-slice fold reproduces `Σ_sl (Σ_w ps)` in slice order), but 56.6 KB LDS/WG drops occupancy to ~1 WG/CU and phase 3 already runs at vec4 width | **reject** — LDS occupancy loss exceeds the ~18 KB/row L2 saving. Only revisit if a phase-3 gap survives A |

A is the item. It also shrinks phase-2 (fold 60 → live) and cuts VGPR pressure (fewer live accumulators → LLVM can
interleave the remaining chains). Floor: phase 3's bytes (55 KB/row read + 37 KB written at L2 speed) ≈ 8-10 ms;
phase 1 after the cut ≈ 900-2,000 shuffle ops/row → **~35 ms is a realistic landing point, 30 ms optimistic**.

Verification: `selftest --filter pf_mix_fused` (n 1/4/8/64/256, ns 1..6, nq 1..4, eps 0/1) comparing raw u32 against
`mix_b`, plus a `WRITE_PART` parity run against `mix_a`; then spec-check widths and ABBA.

---

## Combined
| shader | now | DRAM-relevant floor | realistic after | saving |
|---|---|---|---|---|
| qkvr (A+B+C) | 31.9 ms | 10.6 ms | 14-17 ms | 15-18 ms |
| router_mrow (A) | 20.3 ms | 1.3 ms | 8-10 ms | 10-12 ms |
| mix_fused (A+B) | 65 ms | ~10 ms (L2-bound) | 35-40 ms | 25-30 ms |
| **total** | **117.2 ms** | | **57-67 ms** | **50-60 ms** |

All items are bitwise-exact by construction (zero KL, raw-u32 selftests) and prefill-gated. Replay-bit and pipe-key
changes required for qkvr C only; A/B of all three reuse existing specs/structure except qkvr's WGS constant value
and mix's live-index loop bound.
