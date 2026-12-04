# Quick audit: Q5_K dense GEMMs vs `gemm_mmq_v5` (CHERRY / gfx1030)

2026-12-01. Read-only: **no repo file edited, no GPU binary run**. GGUF header parsed with a throwaway Python struct reader (GGUF v3, 744 tensors, metadata end 11,931,796 B, tensor-table end 11,979,954 B) using the repo's ggml ID map (`bespoke-infer/sdk/weights/src/gguf.rs:41-61`: 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K, 30=BF16), **not** the legacy enum. Counts independently reproduce `spec_pf_dense_gemm.md:71-84`. **[M]** = read from source/header, **[I]** = arithmetic projection.

## 1. Every dense projection, per 24 layers [M]

| tensor (rows × K) | Q8_0 fmt2 | Q4_K fmt3 | Q5_K fmt4 | Q6_K fmt5 | BF16 fmt1 |
|---|---:|---:|---:|---:|---:|
| `attn_q.weight` 3072×2304 | 12 | 3 | **3** | 6 | — |
| `attn_gate.weight` 3072×2304 | 18 | — | **5** | 1 | — |
| `attn_output.weight` (o) 2304×3072 | 19 | — | — | 5 | — |
| `attn_k.weight` 1024×2304 | 18 | — | **3** | 3 | — |
| `attn_v.weight` 1024×2304 | 20 | — | — | 4 | — |
| `attn_rel.weight` 384×2304 | 13 | — | **2** | 9 | — |
| `attn_sink_proj.weight` 24×2304 | — | — | — | — | 24 |
| `attn_k_conv_proj.weight` 32×2304 | — | — | — | — | 4 |
| `attn_v_conv_proj.weight` 32×2304 | — | — | — | — | 4 |

Also: head `output.weight` (201024×2304) is Q5_K (decode matvec, **outside** the prefill bucket); `token_embd.weight` Q4_K; `ffn_gate_inp.weight` F32; MoE experts use IQ3_XXS / IQ4_NL / IQ4_XS / IQ2_S / NVFP4. Whole-file dtype counts cross-check: Q8_0 100, Q6_K 28, Q5_K 14 (11 bucket + 2 rel + head), Q4_K 4 (3 q + embeddings), BF16 32 (24 sink + 8 conv).

**Q5_K FLOP share of the 195.41 ms bucket (gate+q+o+k+v):** weighting each tensor by `2·rows·K` over 24 layers, Q8_0 872,939,520 (70.076 %), Q6_K 202,899,456 (16.288 %), **Q5_K 127,401,984 (10.227 %)**, Q4_K 42,467,328 (3.409 %); total 1,245,708,288 → 2.551×10¹² FLOPs per 2048-token chunk, of which Q5_K is 2.609×10¹¹. At n=2048, 11 of 120 bucket visits (3 q + 5 gate + 3 k) are Q5_K; +2 `rel` = 13/144 including rel. Inclusive of rel/sink/kdyn/vdyn the share is 10.135 %. If cost were proportional to FLOPs, Q5_K is ≈20.0 ms/chunk [I]; gemm2 may cost more per FLOP, so the true share is unknown — not measured. Every Q5_K dense visit currently falls to `gemm2`.

## 2. Does v5 already implement Q5_K? No.

- `rg 'FMT_Q5_K|Q5_K' gemm_mmq_v5.comp` → **0 hits**. `stage32()` (`:228-346`) has Q8_0 (`:232-243`), Q6_K (`:244-263`), NVFP4 (`:264-278`), then an `else` (`:279-343`) that is Q4_K (144 B block, `:290-301`) plus the IQ3_XXS/NVFP4 98 B RAW/SoA path. No 176 B block, no high-bit byte, no Q5_K decode. The spec's "Q5_K-shaped else branch" means Q4_K/IQ-shaped, not Q5_K-capable.
- Q5_K reference decoders exist in `dq.glsl:106-120` and `:381-396`; `mmv7_q5_q6_dot4.comp` is a **separate decode matvec** kernel (L-038). Neither is reachable from v5.
- `engine.rs:605-609`: `mmq_fmt = matches!(fmt, 2|3|5|9|11)` — doc comment explicitly says Q5_K stays on gemm2. `gemm_inner()` `:2640-2667` therefore gives fmt 4 the gemm2 spec `[4,0,16,8,16,ks,0,0,RM,wskip(),0,1]` (RM=8 for rows≥512, 4 for ≤64) instead of v5's `[fmt,0,16,8,TK,ks,...,4]`. `mmq_fmt` is also consulted by the MoE paths (`:865,877,2812,4668`), but adding fmt 4 does not change their formats.
- **Wiring size [I]:** `engine.rs` +1 token (`| 4`) plus doc-comment update. Shader: ~10-20 lines for a Q5_K `stage32` branch (d/dmin at `blk`/`blk+2`, `scale_min_k4(2g+hi, blk+4)`, low nibbles `blk+48+32g+l0 >> 4hi`, high bits `blk+16+l0` masked by `1<<(2g+hi)`, value = low + 16·bit), and ~10 predicate widenings from `FMT == FMT_Q4_K` to include `FMT_Q5_K` (Wm/Xsum arrays `:33,36`, Xsum staging `:172,186,222`, min term `:290,301,334,400,474`). No new LDS array: Q5_K inherits Q4_K's `Ws+Wm+Xsum` sizing (~30,736 B declared at TK64/RN8 → 2 WGs/CU), still needing shaderstats/VGPR/spill and bit-exact gates. `selftest.rs:48` dense fmt matrix `(2,5,3)` would gain `4`. Small but not a no-op; payoff unmeasured.

## 3. Dead-end check

`rg -i 'q5.?k|mmq_v5|mmq-fmt|fmt.?4' bespoke-infer/kernel-kb/deadends.md` → **no match**: Q5_K on mmq_v5 is not a recorded dead end. Nearest cautions (neither blocks a static `FMT=4` specialization): 2026-11-28 packed-f16 LDS staging — ACO emits zero packed-f16 instructions (`deadends.md:58`); 2026-11-30 runtime `fmt` branch in `group_dot` changed FMA contraction on ~60 % of outputs (`deadends.md:73`). Ground rule 0 still requires opening a kernel-kb record before any shader edit.

**Verdict:** hypothesis confirmed — Q5_K is 10.23 % of the 195.41 ms bucket's FLOPs, all on gemm2; v5 has no Q5_K path; enabling it is a small, unrecorded-as-dead-end change, with correctness/occupancy gates still owed.
