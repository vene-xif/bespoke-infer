# Decode roofline audit — Inkling-2-Mini UD-IQ3_XXS, n=1, cherry (RX 6900 XT / gfx1030)

Date: 2026-11-28. **Read-only:** no GPU, no `cargo`, no `git`, no repo file edited. Sources: GGUF header
`/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf` (parsed in Python, GGUF v3: 63 KV, 744 tensors),
`bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/model.rs`, `engine.rs`, `gpu.rs`, `tune.rs`,
`engine/shaders/{mmv6,mmv7}.comp`, `kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md`, `engine/LOG.md`
(L-001..L-021b), and the deployed tune cache `~/.cache/cherry-inkling2/tune-03-00.0.json` (`CANDIDATES_VERSION=19`).
[T] = measured/traced in those sources, [D] = derived by arithmetic from the header + read map, [I] = inference.

## 0. Bottom line

| quantity | value |
|---|---|
| exact active weight bytes per decoded token | **3,216,277,520 B = 3,067.28 MiB = 2.9954 GiB** [D] |
| active parameters actually read per token | **4.887 B** (not 5.5 B) [D] |
| effective bit width of that read set | **5.265 bpw** [D] |
| DRAM floor at 507.1 GB/s (measured dword peak) | **6.342 ms** [D] |
| floor at 490 GB/s (best measured large mat-vec) | 6.564 ms [D] |
| measured n=1 decode | **13.3 ms** [T: LOG L-007/L-008; L-021b W=0 @300 = 13.04 no-QSA / 13.62 with QSA] |
| achieved bandwidth | **241.8 GB/s = 47.7 % of 507.1 GB/s** (49.4 % of 490) [D] |
| unexplained gap | **≈ 6.7 ms** [D] |

The "5.5 B × IQ3_XXS 3.0625 bpw = 1.96 GiB → 4.15 ms" estimate is wrong: this GGUF is a **per-tensor UD
allocation**, not a uniform IQ3_XXS file. Its per-token read set is dominated by Q8_0 dense projections (34.6 %),
NVFP4 / IQ4_NL expert-down (17.8 %), Q5_K head (11.3 %) and F32 loop controls (9.2 %); only 14.7 % of the bytes
are IQ3_XXS. The independent kb note "decode's per-step weight set ~3.1 GB" and LOG L-002's "~6.9 ms at 450 GB/s"
corroborate the derived 3.216 GB / 6.34 ms.

## 1. Header facts and the 48-visit read map [D]

`Hp::from_gguf` (`model.rs:57-100`) asserts: `block_count=24`, `embedding_length=2304`, `head_count=24`,
`head_count_kv=8`, `key_length=128`, `expert_count=128`, `expert_used_count=8`, `expert_feed_forward_length=1152`,
`window=1024`, `n_rel=16`, `block=6`, `loop.start=6`, `loop.end=18`, `loop.count=3`, `loop.gate_rank=64`,
`vocab=201024` (200058 used). `sliding_window_pattern` makes layers 5/11/17/23 full, the other 20 SWA.

`slot_layer()` (`engine.rs:552-560`) and `Card::new` (`engine.rs:819-837`): slots 0-23 = layers 0-23 pass 1;
slots 24-35 = layers 6-17 pass 2; slots 36-47 = layers 6-17 pass 3; `record_into` (`engine.rs:2585-2613`) runs
them in order 0-17, 24-35, 36-47, 18-23. So **layers 6-17 are visited 3× and the other 12 layers 1× = 48 visits**.
`messages = v.pass > 1`, so only the 24 core-pass-2/3 visits read loop messages/controls.

Per visit, `visit()` (`engine.rs:1737-2231`) reads `attn_q`, `attn_rel`, `attn_gate`, `attn_sink_proj`, `attn_k`,
`attn_v`, `attn_output`; full layers add `attn_{k,v}_conv_proj` and `attn_{q,k,v}_inp_norm`; SWA layers read
`attn_norm`. Also read every visit: short-conv gains, clip/rel-bias tables, depth-mix queries, norms,
`ffn_gate_inp` (router), `exp_probs_b.bias`, **8 of 128 `ffn_gate_up_exps` and the same 8 `ffn_down_exps`**
(`top_k=8`; `mmv_moe` grid.z = pairs = n·top_k, `engine.rs:1393-1419`), plus MoE scales where present.
Messages visits add `loop_msg_query` and the four `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` F32 matrices
(`engine.rs:2251-2359`). Once per token: `output.weight` (lm_head, `engine.rs:2634`), output norm/query and one
`token_embd` row. Embedding weights are mapped but only one Q4_K row is consumed on the host.

### Active bytes by family [D]

| family | MiB/token | params M | floor @507 ms | per-token dispatch shape |
|---|---:|---:|---:|---|
| `ffn_gate_up_exps` (8/128 × 48) | 692.30 | 2038.4 | 1.432 | 48 indirect mmv6 dispatches, grid.z=8 |
| `ffn_down_exps` (8/128 × 48) | 546.75 | 1019.2 | 1.131 | 48 indirect mmv6 dispatches, grid.z=8 |
| `attn_output` (o) | 336.08 | 339.7 | 0.695 | 48 mmv_l dispatches, grid ≈ 72 WGs |
| `attn_gate` | 329.96 | 339.7 | 0.682 | 48 dispatches |
| `attn_q` | 306.91 | 339.7 | 0.635 | 48 dispatches |
| `output.weight` (head) | 303.67 | 463.2 | 0.628 | 1 mmv6 dispatch, ≈12.5k WGs |
| loop controls (F32, 24 msg visits) | 216.00 | 56.6 | 0.447 | 288 tiny F32 GEMVs |
| `attn_v` / `attn_k` | 112.57 / 110.58 | 113.2 / 113.2 | 0.233 / 0.229 | 96 mmv4 dispatches |
| router + biases | 54.02 | 14.4 | 0.112 | 48 F32 GEMVs |
| `attn_rel` | 39.74 | 42.5 | 0.082 | 48 dispatches |
| conv/misc, sink, conv_proj, norms, loop_msg, scales, globals, embed row | 36.5 | 10.3 | 0.075 | hundreds of small kernels |
| **total** | **3067.28** | **4886.6** | **6.342** | **1,621 dispatches/token** [T: LOG L-005] |

Active bytes by GGML type: Q8_0 1059.94 MiB, NVFP4 501.19, IQ3_XXS 449.61, Q5_K 346.60, F32 281.40,
IQ2_S 220.54, Q6_K 121.59, IQ4_NL 45.56, IQ2_XS 11.71, Q4_K 11.39, IQ2_XXS 10.44, BF16 7.31.
Gate-up expert allocation is 13 layers IQ3_XXS (248 MiB/L), 9 IQ2_S (208 MiB/L), 1 IQ2_XS, 1 IQ2_XXS;
expert-down is 20 layers NVFP4 and 4 IQ4_NL (both 182.25 MiB/L).

## 2. Where the remaining ~6.7 ms go — dispatch structure audit

`mmv6.comp` (`engine.rs` dispatch sites 1188-1234, 1393-1419; `gpu.rs:587-634`): one wave = 8 output rows ×
8 lanes/row, one lane per 32-weight group (`G=72` for K=2304 → 9 loop iterations; `G=36` for expert-down K=1152
→ `RPW=16` special case). Grid.x = `rows/(RPW·WAVES)`; grid.z = expert pairs for MoE. `TLDS` defaults to **1**
for IQ formats (`gpu.rs:625`, fmt 6..=11) and every v19 IQ tune entry is `3002/3004/3008` (i.e. 3000+ = LDS
codebook); only 3100+ disables it. **The "stage the IQ3 codebook in LDS" idea is already shipped** — it is not an
open win. `mmv7.comp` (batched, `NB=4`, activations staged in `XC[NB*136]`, weights decoded once per group for all
rows) is gated by `grouped = !prefill && k.n >= 2 ...` (`engine.rs:2201`) and by `nb>1` choices; the v19 table has
no 4000+ entry for any `nb=1` shape. **mmv7 runs zero dispatches at n=1** and cannot explain this gap; it is the
right kernel for n≥2 verify.

Ranked attribution (measured family times are from AUX_PROF and carry an inflated absolute scale — L-021b W=0
@300 GPU sum 13.04/13.62 vs wall 13.3; use the ratios, not the sums):

| rank | family | floor → observed | structural cause |
|---|---|---|---|
| 1 | MoE gate_up + down | 2.56 ms → 3.79 ms (L-002: 2.17 + 1.62) | 48 visits × 8 randomly routed experts × 2 matvecs = **768 cold expert reads/token** from 167-248 MiB tensors; `grid.z=pair` means each workgroup jumps to `e=ids[pair]`, no coalescing/reuse across experts, and the 3.2 GB/token set misses the 128 MB Infinity Cache [T+I] |
| 2 | dense q / o / gate / k / v / rel | ≈2.56 ms → q 1.66 + o 1.06 + peers (L-002) | 48 separate dispatches per tensor; grid.x often below or barely above 80 CUs (o: 72 WGs at WAVES=4; q: 48 WGs at WAVES=8; gate: 192 WGs), so each dispatch is latency/occupancy-bound far below the 490 GB/s achieved on a single large tensor [T+I] |
| 3 | router + loop controls + conv/norm/topk | ≈0.63 ms → router 1.29 (0.60 after L-003), ctrl 1.38 (0.61+0.50+0.18 after L-005), conv 0.80, topk 0.06 | F32 router runs at 77.5 GB/s and loop-control GEMVs at 88 GB/s in `bench-mmv`; 1,621 dispatches/token with dependent barriers make launch bubbles a first-order cost. L-005's dispatch cut (1,715→1,621) was step-neutral at 1 seq but paid at stage level [T] |
| 4 | `attn3` at depth 0 | — → 0.36 ms | KV, not weights; excluded from the weight roofline [T: L-002] |

**Exonerated:** `output.weight` head = 303.67 MiB, bench 491.8 GB/s on mmv6 w4 (`bench-mmv`), measured 0.64 ms
(L-005) vs 0.628 ms floor — already at roofline. The "2.6 ms head" figure is a **4-row verify round**, i.e.
~0.65 ms/row, not an n=1 defect. Re-quantizing the head or adding a dedicated path buys ~0 ms.

## 3. Ranked, measurable wins (do not change defaults without gates)

1. **MoE expert dispatch (bound ≈1.0-1.5 ms/token, highest priority).** Make the 8 routed experts a single
   contiguous, coalesced stream per visit (expert-major staging or a persistent per-visit kernel that reads all
   8 selected superblocks with adjacent lanes), instead of 8 disjoint `grid.z` slices; then verify that gate_up
   and down keep their byte-exact summation order. Measure: `AUX_PROF=1 bench-depth --depths 0,32768 --seqs 1`,
   paired A/B; success = `moe_gate_up + moe_down` moving from 3.79 ms toward the 2.56 ms byte floor.
   Alternative with a hard bound: reuse expert reads across the three visits of core layers 6-17 (same weights,
   different routing) via a small device-resident LRU of selected expert slots; measure hit rate + byte traffic.
2. **Dense projection occupancy (bound ≈0.5-1.0 ms).** The tuner optimizes one dispatch in isolation and picks
   3008/3004 for q/o, leaving 48/72 workgroups on an 80-CU card. Fuse the three same-input projections
   (`attn_q`, `attn_rel`, `attn_gate`, all from `nrm[0]`, `engine.rs:1810-1812`) into one dispatch with three weight
   blocks, and/or force lower `WAVES` (more workgroups) for `attn_output`. Measure per-stage with `AUX_PROF` and
   whole-step with paired `bench-depth`; gate on bit-identical logits (G2/G3).
3. **Small-stage dispatch bubbles (bound ≈0.3-0.8 ms).** 1,621 dispatches/token; router (48), loop controls (288),
   conv/norm/topk stages are the remaining latency-bound tail. Fuse `conv_mode`'s output+commit stages and the
   router+top-8 gather (already partly done in L-003/L-005), and keep the existing `ctrl mode 2` / batched
   rmsnorm. Measure stage-level first (L-005 showed step-level invisibility at 1 seq, so only paired stage
   attribution can prove a win).
4. **Do not spend time on:** head dispatch (at roofline), IQ3 LUT staging (already `TLDS=1`), mmv7 at n=1
   (never dispatched), or a uniform-IQ3 re-quant to shrink the 3.2 GB set (would undo UD's measured KL advantage,
   `docs/QUANT-DESIGN.md` D-009; needs the full quality gate before any byte-traffic argument).

**Verification limits:** all bandwidth/floor numbers are arithmetic from the header and the kb's measured 507.1 /
490 GB/s; no kernel was run and no new timing was produced. Tune choices were read from the existing cache; a
different cache or driver revision can change the occupancy ranking. The attribution table mixes L-002
(pre-tuning) and L-005 (post-tuning) traces; treat the ranking as structural, the ms figures as measured
upper bounds with inflated AUX_PROF scale. Any adopted change must pass the existing G1 selftest, G2 KL,
G3 bit-identical and G4 state gates.
