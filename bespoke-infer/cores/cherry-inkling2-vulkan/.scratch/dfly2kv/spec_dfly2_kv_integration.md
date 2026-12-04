# Design spec — DFly2-KV drafter integration into `cherry-inkling2-vulkan` (Phase 2)

Status: **read-only architecture design** (2026-12-02). No repo file was edited and no GPU was touched to produce this document. This is a proposal for the owner-approved Phase 2 implementation, not a shipped SPEC.md.

## Source material (fetched, verified this session)

| Artifact | URL | Local copy | Notes |
|---|---|---|---|
| `config.json` | `https://huggingface.co/shisuiki/Inkling-2-Mini-DFly2/raw/main/config.json` | `/tmp/dfly2_upstream/config.json` | 1,164 B |
| `tensor_inventory.json` | `…/raw/main/tensor_inventory.json` | `/tmp/dfly2_upstream/tensor_inventory.json` | 71 tensors, 320,368,336 params |
| `HANDOFF.md` | `…/raw/main/HANDOFF.md` | `/tmp/dfly2_upstream/HANDOFF.md` | serving/kernel contract + held-out acceptance |
| `reference_model.py` | `…/raw/main/reference_model.py` | `/tmp/dfly2_upstream/reference_model.py` | 994-line forward-contract oracle |
| `reference_kernels.py` (extra, for exact math) | `…/raw/main/reference_kernels.py` | `/tmp/dfly2_upstream/reference_kernels.py` | 36,482 B; RMS/clip/tau/gate definitions |

Checkpoint identity: `model.safetensors` SHA256 `48a60f271a7eb7cad3458b7d84bc9332c2b7e7ccb74fc67bea7ba9cc9eec0dbc`, all 71 tensors BF16, on `endmin:/data/models/Inkling-2-Mini-DFly2-Pilot/`. `config.json` records the same SHA and `step = 956`, `tokens_seen = 2,004,877,312`. Any future WSD cooldown exports the same 71 names/shapes, so this spec's converter is a drop-in re-run.

Governing repo rules consulted: `docs/DESIGN.md` §4/§5 (from-scratch engine, KV as central subsystem, oracles, toggle ledger, SPEC+LOG+code), `engine/SPEC.md` D1–D10, `bespoke-infer/kernel-kb/README.md`, `index.md`, `deadends.md`, `hardware/gfx1030/{membw_and_matvec_baseline,subgroups,coherency_reads,packhalf_rounding,vram_and_desktop_budget,occupancy}.md`.

---

## 1. Upstream artifact: exact contract

### 1.1 Hyperparameters and tensor inventory

`config.json`: `hidden_size=2304`, `intermediate_size=8192`, `num_hidden_layers=3`, `num_attention_heads=24`, `num_key_value_heads=8`, `head_dim=128` (GQA 3:1), `d_rel=16`, `rel_extent=1024`, `sliding_window_size=1024`, `qk_l2_clip_threshold=16*sqrt(2)=22.627416997969522`, `rel_l2_clip_threshold=8`, `rms_norm_eps=1e-6`, `log_scaling_n_floor=8192`, `log_scaling_alpha=0.1`, `final_logit_softcapping=30`, `vocab_size=200058`/`padded=201024`, `block_size=8` (1 anchor + γ=7), `target_kv_layers=[20,23,22]`, `local_layer_ids=[0,2]`, `causal_draft_attn=false`, MTP fusion + hidden correction + AttentiveCorrection all on, `attentive_correction_is_local=true`.

| Tensor group | Count | Params | Shape pattern (source BF16) |
|---|---:|---:|---|
| `mask_embedding` | 1 | 2,304 | `[2304]` |
| `mtp_fusion.{enorm,hnorm}.weight`, `.gate`, `.eh_proj.weight` | 4 | 10,623,744 | `[2304]`, `[2304,4608]` |
| 3 backbone layers × 11 attn tensors | 33 | 80,321,280 | `wq_du/gate_attn/wo_ud [3072,2304]`, `wr_du [384,2304]`, `wk_dv/wv_dv [1024,2304]`, `attn_sink_proj [24,2304]`, `q_scale [24,128]`, `r_scale [24,16]`, `rel_logits_proj [16,1024]`, `intra_rel_bias [24,31]` |
| 3 backbone MLPs + 2 norms each | 15 | 169,869,312 | `gate/up [8192,2304]`, `down [2304,8192]`, norms `[2304]` |
| `norm.weight` | 1 | 2,304 | `[2304]` |
| correction SwiGLU + norms | 6 | 26,546,688 | `gate/up [2304,4608]`, `down [2304,2304]`, norms `[2304]` |
| correction attention (L22 SWA) | 16 | 32,571,544 | `q_in [3072,4608]`, `r_in [384,4608]`, `o_proj [2304,3072]`, `k_blk_proj/v_blk_proj [1024,4608]`, `block_gate [24,4608]`, scales `[24,128]`/`[24,16]`, `rel_logits_proj [16,1024]`, `block_sink [24]`, `block_rel_bias/block_gate_bias [24,16]` |

`71 tensors, 320,368,336 params` (640.7 MB BF16). **Not** in the safetensors, by design: target `embed_tokens` and target `lm_head` (`[200058,2304]`). The drafter must use the target's `token_embd_norm.weight` path (RMS + per-channel gain) and `output.weight` head with softcap 30.

### 1.2 Layer pairing and state ownership

`target_kv_layers=[20,23,22]` are the **engine execution slot ids** used by this core; `HANDOFF.md` calls the same layers "unlooped epilogue visits 44,47,46" in chronological visit numbering. `dspark::v2s` maps chron 44→slot 20, 47→23, 46→22. Physical target layers are confirmed from the resident target GGUF metadata (`inkling2_loop.attention.sliding_window_pattern`): physical L20 = SWA, L23 = global, L22 = SWA.

| Draft layer | is_local | Reads target slot | Engine visit / physical layer | Storage read | Ring index / full index |
|---|---|---|---|---|---|
| `layers.0` | yes (SWA-1024) | 20 | chron 44 → engine slot 20 → physical L20 | SWA ring, format `KVB/VVB` (shipped recipe `swa=f16:f16`) | SWA ring index **37** |
| `layers.1` | no (global) | 23 | chron 47 → engine slot 23 → physical L23 | paged pool via QSA-selected blocks + f16 tail window | full-attention slot **7** |
| `layers.2` | yes (SWA-1024) | 22 | chron 46 → engine slot 22 → physical L22 | SWA ring index **39** |
| `hidden_correction.attention` | yes (SWA-1024) | 22 | same L22 | same ring, `c_start = max(0, ctx_len+slot-1023)` | SWA ring index **39** |

Derived from the resident target GGUF: full slots are physical L5, L11, L17 (pass 1), L11, L17 (pass 2), L11, L17 (pass 3), L23 (coda) → L23 is full slot 7; SWA rings count 40, with L20 = ring 37 and L22 = ring 39. These ids must be asserted at load from `target_kv_layers` and the target `sliding_window_pattern`, never hardcoded without a check.

**Zero state:** no drafter KV writes, no drafter conv/short-conv state, no QSA indexer appends, no seal updates. Rejection needs no drafter rollback. The 8 intra-block `k_d/v_d` and correction `blk_k/blk_v` rows are **ephemeral scratch for one round** (2 × 8 × 8 × 128 f32 = 64 KiB total), not a cache. The target's 48-layer conv history remains engine-owned and must still be rewound for partial verify batches — "0 B draft conv" does not mean "0 B speculation rollback".

### 1.3 Exact layer equations (from `reference_model.py` + `reference_kernels.py`)

Notation: `p = pos0 = ctx_len` (anchor position, anchor token not yet run by target), `s ∈ 0..7`, `qh=24`, `kvh=8`, `G=3`, `D=128`, `eps=1e-6`, `clip_q=22.627417`, `clip_r=8`, `scale=128^-0.5`.

**Common kernels** (`reference_kernels.py:260–393`):

- RMSNorm with weight: `y = x * rsqrt(mean(x²)+eps) * w` — standard Inkling-2-Mini form, **no Qwen `1+x`**. Our `rmsnorm.comp` implements exactly this (`y = x*rsqrt(mean(x²)+eps)*w`), so it is reusable as-is.
- Unit V norm: same with `w = None`.
- L2 clip: `x' = x*s`; `n = ||x'||₂`; `y = x' * min(clip/(n+eps), 1)`; `tau` multiplies **after** clipping: `y *= tau`.
- Log scaling (important divergence from the prose in HANDOFF): `tau(pos) = 1 + 0.1 * ln(max((pos+1)/8192, 1))` — the kernel uses **`pos+1`**, not `pos`.
- Gate/sink: `ao_gated = ao * sigmoid(gate) * sigmoid(lse - sink)`, with `lse` in **natural log**.

**Stage A — input construction (once per round).** `e0 = embed_normalized(anchor_tok)` (target normalized embedding: RMSNorm + `token_embd_norm.weight` gain). `h[:,0] = e0 + mtp_fusion.eh_proj(concat(enorm(e0), hnorm(prev_hidden_normed))) * mtp_fusion.gate`, where `prev_hidden_normed` is the target final-normed hidden at position `p-1` (engine tap plane 3 row `frow`). Norms on the two halves are again standard RMSNorm with their own learned weights — the embedding is normalized twice (once by `embed_normalized`, once by `mtp_fusion.enorm`). Slots 1..7 start at `mask_embedding` (a drafter tensor, not a mask-token lookup). `tau[p+s]` computed for all 8 slots.

**Stage B — 3-layer parallel pass over 8 rows.** For `i=0,1,2`, `K_ctx/V_ctx` from target slot `[20,23,22]`, `is_local = i∈{0,2}`:

1. `x = rmsnorm(h, input_layernorm.w)`.
2. Project `q_raw [8,24,128]`, `r_raw [8,24,16]`, `gate [8,24,128]`, `sink [8,24]`, `k_d/v_d [8,8,128]`.
3. `q = clip(q_raw*q_scale, 22.627417, eps, tau if i==1 else none)`, `r = clip(r_raw*r_scale, 8, eps, tau if i==1 else none)`, `k_d = clip(k_d, none, 22.627417)`, `v_d = rmsnorm(v_d, none)`. `rel_all[h,s,d] = dot(r[h,s], rel_logits_proj[:,d])` → `[24,8,1024]`.
4. Non-causal (both directions) block attention over `[K_ctx | k_d]` / `[V_ctx | v_d]`, scale `128^-0.5`, GQA 3:1:
   - context key `j < p`: visible iff `j < p+s` and, when local, `p+s-j < 1024`; add `rel_all[h,s,d]` only when `0 <= d < 1024`;
   - intra key `t ∈ 0..7`: add `rel_all[h,s,s-t]` when `s>=t` plus `intra_rel_bias[h,(s-t)+15]` (`[24,31]`, center 15; only indices 8..22 used);
   - exact online-softmax merge of `(ao_ctx,lse_ctx)` and `(ao_blk,lse_blk)`; `k_d/v_d` discarded.
5. `ao_gated` as above; residual `h += wo_ud(ao_gated)`; `h += mlp(rmsnorm(h, post_attention_layernorm.w))` with SwiGLU width 8192.
6. After layer 2, `h = rmsnorm(h, norm.weight)`.

**Stage C — 7 sequential TreeFlash correction slots, reading L22 SWA.** Slot 0 runs first with `h[:,0]`, `e0`; its corrected hidden is discarded but it seeds `blk_k/blk_v`. For `s=1..7`, `prev_tok = anchor` at s=1, else the previous drafted id:

- `h_n = hidden_norm(h[:,s])`, `e_n = embed_norm(embed_normalized(prev_tok))` (normalized twice), `inp = cat([h_n,e_n])` (4608).
- `delta = down_proj(silu(gate_proj(inp)) * up_proj(inp))`.
- context read over L22: `c_start = max(0, p+s-1023)`, at most 1024 keys; `q=clip(q_in(inp)*q_scale,22.627417)`, `r=clip(r_in(inp)*r_scale,8)`, `rel_row = r @ rel_logits_proj`, sheared bias only for `0 <= d < 1024`; plain softmax (no output gate, no sink on the context read).
- causal block read: append `kb=clip(k_blk_proj(inp),22.627417)`, `vb=rmsnorm(v_blk_proj(inp),none)` to the ephemeral `blk_k/blk_v` (length `s+1`); logits `q@k^T * scale + block_rel_bias[h,s-t]` for `t<=s`; sink-normalize `p_blk = exp(logit - logaddexp(lse(logit), block_sink[h]))`; `read *= tanh(block_gate(inp) + block_gate_bias[h,s])`.
- `h_corr = h[:,s] + delta + o_proj(ctx_out + read)`; logits `30*tanh((h_corr @ lm_head.T)/30)`, argmax/sample → `d_s`.

### 1.4 Upstream acceptance (reference γ=7, 48-visit BF16 teacher, 15 prompts)

| Drafter | Draft KV | T=0 mean τ | T=0.6 mean τ | 12–30k (T=0 / 0.6) |
|---|---|---:|---:|---:|
| Native DSpark7 | own 3-layer KV | 3.050 | 3.228 | 3.871 / 3.729 |
| DFly2-KV step 956 (2-epoch on-policy) | **0 B** | **3.645** | **3.722** | **4.486 / 4.549** |

Long-context gain over DSpark7 is +0.62..+0.82 τ; zero rollback state. This is the quality target to preserve when we substitute QSA-selected global reads for the reference's full-context read.

---

## 2. Cherry engine mapping and constraints

### 2.1 Existing drafter implementation (what is reused, what is not)

`engine/src/dspark.rs` contains three kinds behind GGUF `general.architecture = dflash`, `dflash.variant ∈ {dspark,2dsd,dflash2}`. `Draft::new` (lines 265–534) validates metadata, uploads all GGUF tensors into a device `Arena`, allocates scratch/taps/rings, and exposes `record()` (host CB), `inject()` (committed-pass context-KV append), `rewind()` (target conv history), `sampled_pairs()`/`slot_confs()` (top-32 + adaptive W). `engine/src/engine.rs` wires `spec_attach/spec_note_pass/spec_after_round/spec_draft/spec_round_begin/spec_round_end`, `write_draft_ctl`, `spec_rows_cap`, and the CB replay cache (`Card::dcache`). `src/main.rs::SpecCheck` compares greedy W=0 against W=1..7 in the same process; `src/serve.rs` runs the device handoff path.

| Existing piece | Reuse for DFly2-KV? | Reason / change |
|---|---|---|
| `K::mmv` / tuned `mmv6` mat-vec | **yes** | All linears (incl. K=4608 correction projections) fit the generic shape path; formats IQ4_NL/F32 supported (`model::fmt_of` IDs 10/0). Autotune per exact shape, no hand-picked tile. |
| `K::rmsnorm`, `K::ew`, `K::copy`, `topk` | **yes** | Standard RMSNorm, residual add, anchor/embedding copy, on-device top-32. |
| `dspark_handoff` H0/H1/H2 | **partial** | H0 (normalized anchor embedding) and H1/H2 (verify rows, greedy accept) are exact. H3 must be replaced by a DFly2 prep that writes `mask_embedding` to rows 1..7. |
| `dspark_nr` / `dspark_attn` / `dspark_merge` | **no** | They assume Qwen-style norm+RoPE, q8_0 *draft* KV rings, 4 heads/KV head, no relative bias, no gate/sink, no tau and 2DSD/DFlash2 clip constants. Reusing them would silently drop the learned Inkling-2 sheared-bias path. |
| `dflash2_select` | **partial** | Its top-k sampling + T=1 confidence skeleton is reusable, but it applies a **rank-256 edge correction** that DFly2-KV does not have. New `dfly2kv_sample` applies only softcap + top-k sampling/confidence. |
| `dspark_mix`, `dflash2_conv`, `fc.weight`, `selector.*`, `conv_delta` | **no** | DFly2-KV has no tap-mix, no dynamic conv, no selector codebooks. |
| Drafter `kv[]`, `dctx`, rings | **no** | Must be absent (0 B persistent draft KV, `dctx = usize::MAX`). |
| `conv_hist` + `conv_rewind` | **yes** | This is the *target* model's conv rollback state, required for every speculative kind. |
| `ctx_len-1` final-norm tap (plane 3) | **yes** | Already captured at `spec!=0` into `d.taps.sub(3*NMAX*D*4, …)` from `b.hn`. This is exactly `prev_hidden_normed`. |
| QSA block keys, `sel[]`, tail ring, seal frontier | **yes (read-only)** | Target L23's pool is reached via the existing QSA chain; draft must not append/advance/select-write. |

### 2.2 KV addresses the new shaders must use

From `engine/src/kv.glsl` + `engine/src/engine.rs:4541–4546`:

- SWA rings for resident slot `r`: `base = c.rings.addr + r * 40 * pair_bytes(RING)`; layer cell `layer_idx` (37/39), `Cache{base, page_bytes, slot_off=0, kind=1, slot=layer_idx, nsw=40, ring=RING=2080}`; `cache_loc(..., pt=0, ringset=r, kv, pos=j)` returns plane, `cap=RING`, `idx=pos%RING`. `kv_row32(KVB/VVB, data, sc, b, v[32])` decodes any shipped SWA format; shipped recipe is `f16` (fmt 7, 256 B/row, no scale area) so the fast path is two `U4` loads per 8 dims.
- Global pool for full slot 7: `base = c.pool_base()` (VRAM pool or, under `--ram-kv`, the **pinned host arena address**, still read by the GPU through BDA), `slot_off[7]`, page table `c.pt.addr + r*MAXPAGES*4`. `cache_loc(kind=0, page=U32(pt)[pos>>8], idx=pos&255)`; KVarN tiles via `kvn_tile` (8 heads × 2 half-tiles of 128 tokens, `tile_bytes = 2048*N + 1024`, N=bits-10), decoded by `kvn_codes8` + `kvn_kaxes8`. KVarN recent tokens come from the f16 tail ring `c.tail + r*tres + tslot[7]*(2*tail_cap*2048) + kv*(tail_cap*2048) + tail_idx(pos,tail_cap)*2048 + kvh*256`; `tail_idx` pins positions <128 and cycles the rest.
- Selected blocks: `qs.sel.addr + row*cfg.kblk*4` contains `ki` block ids then `-1`; block size `QSA_BLK=4` tokens. `qsa_score/qsa_sel` are run by the target L23 visit on committed passes with `EXQW=1` (blocks below the exact QW window boundary are skipped). `sealed[r*8+7]` gives the KVarN frontier; `qsa_frontier[r]` is advanced by `spec_after_round` only for the accepted prefix.
- Under `--ram-kv`, `segment_cb` refuses dense passes over a host pool (boot guard `CHERRY_RAM_KV needs --qsa`); the new draft global shader **must not** fall back to a dense scan. It reads only `sel[]` blocks + the exact QW window, exactly like `attn_qsa`, and writes nothing. This is a correctness constraint, not merely a speed preference (KB dead-end: host-pool dense reads are O(depth·PCIe)).

### 2.3 Hard constraints from the kernel KB / engine history

- gfx1030 RADV subgroups are **64 lanes**; any 256-thread workgroup has 4 subgroups. Never hardcode 8/32-lane strides (`hardware/gfx1030/subgroups.md`, KB `dspark-block-attn`).
- `packHalf2x16` truncates toward zero on RADV; CPU quantizer models must truncate (`hardware/gfx1030/packhalf_rounding.md`).
- Host-mapped GPU-written buffers read stale from the CPU; debug dumps must copy into the BAR mirror (`hardware/gfx1030/coherency_reads.md`).
- Anything that changes per tick must ride a tick word / BAR control block, not a frozen push constant of a replayed CB (`deadends.md` 2026-12-01 QSA cache wiring).
- Spec verify must stay decode-shaped and bit-invariant; grouped MoE was exempted from `spec=2` for this reason (`mmv7-moe-spec-verify-exemption`, `specverify-nb1-chunks-bit-invariance`). The new draft path runs before verify and must not change the target's dispatch shape.
- KVarN verify drift requires `spec_rows_cap` / `seal_grid` and `drain_seal("draft")` before the draft CB; DFly2-KV inherits these unchanged.
- Never share row-0 `sel[]` across verify rows (`deadends.md` 2026-11-28 QSA spec selection). For drafting there is no per-slot target `sel[]` yet; see the quality risk in §7.
- VRAM budget: 16,368 MiB total, desktop + driver reserve ≥768 MiB (`CHERRY_RESERVE_MIB`, shipped 384 with `--ram-kv`), weights ~10.9 GiB; measure every added MiB (`hardware/gfx1030/vram_and_desktop_budget.md`).

---

## 3. Offline converter: safetensors → drafter GGUF

### 3.1 New tool

Copy `engine/tools/todflash2_gguf.py` to `engine/tools/todfly2kv_gguf.py`. Keep its GGUF header writer, `SafeTensors` BF16 reader, `quant_q8_0`, `quant_iq4_nl`, imatrix path, `read_gguf`, `rel_err`, `check`, `--verify-quant`, `--check`, 64-byte alignment and push the same conventions: **GGUF dims fastest-first** (`[K,rows]` for linears), F32 for all norms/scales/biases, Q8_0 only where selected.

CLI: `todfly2kv_gguf.py <dir> <out.gguf> --quant iq4_nl [--imatrix dfly2kv.imatrix.npz] [--check] [--verify-quant]`. Optional `--dynamic high` keeps the correction/mtp linears in Q8_0; this is the shipped default proposal.

### 3.2 Tensor map (all 71 tensors; source name → GGUF name/dims/dtype)

| Source pattern | GGUF name | Dims (fastest-first) | Dtype |
|---|---|---|---|
| `mask_embedding` | `mask_embedding` | `[2304]` | F32 |
| `mtp_fusion.enorm.weight` / `.hnorm.weight` / `.gate` / `.eh_proj.weight` | `mtp.enorm.weight` / `mtp.hnorm.weight` / `mtp.gate.weight` / `mtp.eh_proj.weight` | `[2304]` ×3, `[4608,2304]` | F32/F32/F32/Q8_0 |
| `layers.{i}.input_layernorm.weight` / `post_attention_layernorm.weight` | `blk.{i}.attn_norm.weight` / `blk.{i}.ffn_norm.weight` | `[2304]` | F32 |
| `layers.{i}.self_attn.wq_du.weight` / `wr_du` / `gate_attn` / `attn_sink_proj` / `wk_dv` / `wv_dv` / `wo_ud` | `blk.{i}.attn_q.weight` / `attn_r.weight` / `attn_gate.weight` / `attn_sink.weight` / `attn_k.weight` / `attn_v.weight` / `attn_output.weight` | `[2304,3072]`, `[2304,384]`, `[2304,3072]`, `[2304,24]`, `[2304,1024]`, `[2304,1024]`, `[3072,2304]` | IQ4_NL |
| `layers.{i}.self_attn.{q_scale,r_scale,rel_logits_proj,intra_rel_bias}` | `blk.{i}.attn_q_scale.weight`, `attn_r_scale.weight`, `attn_rel_proj.weight`, `intra_rel_bias.weight` | `[24,128]`, `[24,16]`, `[16,1024]`, `[24,31]` | F32 |
| `layers.{i}.mlp.{gate_proj,up_proj,down_proj}.weight` | `blk.{i}.ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight` | `[2304,8192]` ×2, `[8192,2304]` | IQ4_NL |
| `norm.weight` | `output_norm.weight` | `[2304]` | F32 |
| `hidden_correction.{hidden_norm,embed_norm}.weight` | `corr.hidden_norm.weight`, `corr.embed_norm.weight` | `[2304]` | F32 |
| `hidden_correction.{gate_proj,up_proj,down_proj}.weight` | `corr.gate_proj.weight`, `corr.up_proj.weight`, `corr.down_proj.weight` | `[2304,4608]` ×2, `[2304,2304]` | Q8_0 |
| `hidden_correction.attention.{q_in,r_in,o_proj,k_blk_proj,v_blk_proj,block_gate}.weight` | `corr.attn_q_in.weight`, `attn_r_in.weight`, `attn_o.weight`, `attn_k_blk.weight`, `attn_v_blk.weight`, `block_gate.weight` | `[4608,3072]`, `[4608,384]`, `[3072,2304]`, `[4608,1024]` ×2, `[4608,24]` | Q8_0 |
| `hidden_correction.attention.{q_scale,r_scale,rel_logits_proj,block_sink,block_rel_bias,block_gate_bias}` | `corr.attn_q_scale.weight`, `attn_r_scale.weight`, `attn_rel_proj.weight`, `block_sink.weight`, `block_rel_bias.weight`, `block_gate_bias.weight` | `[24,128]`, `[24,16]`, `[16,1024]`, `[24]`, `[24,16]`, `[24,16]` | F32 |

Do **not** emit `embed_tokens` or `lm_head`. Do not emit a mask-token embedding (the mask vector is trained and stored in `mask_embedding`).

### 3.3 Metadata (`general.architecture = dflash`, `dflash.variant = dfly2kv`)

Keeping the existing arch string avoids touching `Hp::from_gguf` (target model loader). All keys are `dflash.<key>`:

`variant=dfly2kv`, `block_count=3`, `feed_forward_length=8192`, `embedding_length=2304`, `attention.head_count=24`, `attention.head_count_kv=8`, `attention.key_length=128`, `attention.value_length=128`, `attention.sliding_window=1024`, `attention.sliding_window_pattern=[true,false,true]`, `attention.layer_norm_rms_epsilon=1e-6`, `block_size=8`, `vocab_size=201024`, `vocab_size_unpadded=200058`, `final_logit_softcapping=30.0`, `target_layers=[20,23,22]`, `local_layers=[0,2]`, `d_rel=16`, `rel_extent=1024`, `qk_clip=16*sqrt(2)`, `rel_clip=8.0`, `log_scale_alpha=0.1`, `log_scale_n_floor=8192`, `mtp_fusion=1`, `hidden_correction=1`, `attentive_correction=1`, `block_gated=1`, `correction_is_local=1`, `causal_draft=0`.

### 3.4 Size arithmetic and accept gates

- All 320.37M params at IQ4_NL (18 B/32) = 180.2 MB = **171.9 MiB** plus ~1 MiB F32 scales/norms; this is the floor.
- All at Q8_0 (34 B/32) = 340.4 MB ≈ 325 MiB — above target.
- Proposed "high" tier: backbone (≈219.3M params) IQ4_NL = 123.3 MiB; mtp + correction (≈69.7M) Q8_0 = 74.0 MiB; scales/norms/biases ≈1.1 MiB → **≈198 MiB** inside the requested 180–220 MiB. A fully-IQ4_NL variant is ≈173 MiB for an A/B.
- Use `quant_iq4_nl` with imatrix (mean(x²) per input channel, +1e-8, `ntry=7`) for backbone linears; keep Q8_0 for the 4608-wide correction/mtp inputs (they are concatenations of two normalized vectors, the most outlier-sensitive tensors).
- `--check` gates: reuse existing `FORMAT_TOL`/`SELFTEST_GATE` (Q8_0 5e-3/8e-3, IQ4_NL 4e-2/9e-2 relative L2) and assert all 71 names/shapes plus the BF16 source SHA256 from `config.json`. `--verify-quant` must pass before any GPU work.

---

## 4. Rust integration design

### 4.1 New drafter kind and loader

`engine/src/dspark.rs`:

- Add `DraftKind::Dfly2Kv`, parsed from `dflash.variant == "dfly2kv"`.
- Extend `DraftHp` with `d_rel`, `rel_extent`, `qk_clip`, `rel_clip`, `log_alpha`, `log_floor`, `local_layers`, `target_layers` already present; add `tau` is derived from `log_*`, `correction_intermediate=2304`, `block_gated=true`. `qh=24/8=3`, `ff=8192`, `n_layer=3`, `ring_cells=0`, `dctx=usize::MAX`.
- Validation: assert exact values from §1.1, `target_layers == [20,23,22]`, `local_layers == [0,2]`, `block_size==8`, `softcap==30`, 71 tensor names from §3.2 present with expected dims/formats. Refuse wrong shape loudly (existing `ensure!` style).
- `tap_slots` for this kind: empty (no pre-visit residual taps needed); final-norm tap plane 3 stays captured by `record_into`, which must change its `d.hp.kind != TwoDsd` check to include Dfly2Kv. Optionally allocate only one tap plane (18.9 MiB instead of 75.5 MiB) — phase 2 keeps the 4-plane layout for minimal churn, phase 3 may trim it behind a measured A/B.
- `d.kv` is empty (`Vec::new()` of length 0), never allocated; `kvk/kvv` must be unreachable for this kind. `load_mask_emb` is replaced by `load_mask_emb` reading the trained F32 `mask_embedding` into `cur[1..8]` (H0 still writes `cur[0]`).
- `draft_ctx()` returns `usize::MAX`; `Engine::drafter_snap/snap_regions` must return a zero-byte snapshot for this kind (there is no drafter state to checkpoint), and serve's `a.reused < e.draft_ctx()` gate becomes unconditional for this kind. `spec_attach` remains valid for a resumed hot prefix (no snapshot restore needed).

### 4.2 Control block and replay

Reuse `SPEC_WORDS` (`anchor, frow, pos0, rewind, keep, nch_full, nch_swa, res`) and `SEL_WORDS` (temperature/greedy/7 draws/anchor). `write_draft_ctl` for Dfly2Kv writes:

- `ctl[0]=anchor`, `[1]=frow` (tap row of `p-1`), `[2]=pos0`, `[3..7]` as today, `[7]=res`.
- `dtick[0]=8`, `dtick[2]=8` (topk needs 8 output rows), `dtick[8..10]` = full-attention chunk counts derived from `pos0` for the *exact window only*, `dtick[12..14]` = SWA chunk counts (1024-window), because the new attention shaders take indirect grids from these words just like `dspark_attn`.
- `sel_ctl` gets temperature/greedy/draws/anchor; `d.sel` mirror must be written every round, as for DFlash-2.
- Replay key: DFlash-2 uses `(0, dev)` (one CB for all widths) because its selector walks 7 slots; DFly2-KV likewise records all 7 correction slots and truncates output at `w`, so use one host CB `(0,0)` / one device CB `(0,1)` per boot per (depth bucket, QSA arming, format recipe). If W-adaptive pruning changes the number of correction slots actually needed, the CB still computes all 7 and only the host/sampler truncates — cheap relative to the target verify, and avoids extra replay keys.

### 4.3 Scratch / VRAM footprint

`Draft::new` allocations (device scratch except where noted), with `D=2304`, `DBLOCK=8`, `NMAX=2048`:

| Buffer | DFly2-KV | Bytes (approx) | Note |
|---|---|---:|---|
| weights (`warena`) | 71 tensors, proposal "high" | ~198 MiB | no `markov_w1`, no selector codebooks |
| `taps` | 4×NMAX×D f32 (phase 2) | 75.5 MiB | only plane 3 used; trimmable to 18.9 MiB |
| `cur` (BAR) / `xn`, `opre`, `hcorr` | 4×8×D f32 | 0.30 MiB | stage A/B/C residuals |
| backbone q/r/k/v/gate/sink/rel | 8×(3072+384+1024+1024+3072+24+24576) f32 | ~2.55 MiB | `rel_all` dominates (0.75 MiB) |
| MLP `gu/gup/act` | 3×8×8192 f32 | 0.75 MiB | reused across 3 layers and correction |
| correction inputs/q/r/blk_kv | 8×(4608×3 + 3072+384+2×1024) f32 | ~1.5 MiB | ephemeral intra-block `blk_k/v` included |
| `part` attention partials | chunks×8×24×130 f32 | ≤ existing 513×8×24×130=51.2 MiB | reuse existing arena sizing; DFly2 needs ≤8 chunks/layer at 1024 keys, so can shrink after measurement |
| `dids`, `cand`, `out_q`, `out_idx` + readbacks | as DFlash-2 | ~0.1 MiB | top-32 candidate path |
| `d.kv` rings / linear planes | **none** | **0 B** | `dctx=usize::MAX` |
| draft short-conv / `conv_delta` / `tapcat` / `hsel` | **none** | **0 B** | no conv, no fc tap mix, no selector |
| `conv_hist` (target rollback, shared) | 48×nres×11×6656 f32 | 27.9 MiB at nres=2 | unchanged, required for verify rollback |

Net: drafter state (KV + conv) = **0 B**; total drafter device footprint ≈ 198 MiB weights + ~3.3 MiB active scratch (plus the 75.5 MiB compatibility tap arena and a shared partial arena that can be trimmed). Against the current DFlash-2 bundle (346 MiB weights + 21.9 MiB draft rings) this frees ≈170 MiB of VRAM even before tap trimming, which returns to the KV pool under `--ram-kv` / expert cache.

### 4.4 Spec lifecycle changes

- `spec_draft_round`: keep, but for Dfly2Kv skip `ensure!(pos0 < d.dctx)` (already gated on `dflash2` today; extend to `dctx==usize::MAX`).
- `spec_after_round`: unchanged; QSA frontier advances only for accepted positions, seal logic unchanged.
- `spec_off`, `spec_flush_rewind`, `spec_handoff`: unchanged (target conv rewind still needed; H1/H2 unchanged).
- `warmup` (`src/serve.rs`): warm the new draft pipelines at depth 0 and at `pos≥8192` (tau arm) and with QSA armed/unarmed, since tau changes push values, not shader code.
- `spec-check`: no width ceiling change (γ=7); assert `dc==usize::MAX` path accepted as today.

---

## 5. Shader plan and dispatch sequence

### 5.1 Reuse decisions

`kv.glsl` is the single source of KV dequant and addressing; include it in every new attention shader. `common.glsl` gives `GU32`, `row_seq`, `row_ring`, `f16_at`. `topk.comp`, `rmsnorm.comp`, `ew.comp`, `dspark_handoff` (H0/H1/H2), `conv_rewind.comp` are reused unchanged. `dspark_handoff` needs a new `MODE 4` (or a small `dfly2kv_prep.comp`) writing `cur[1..7]` from the trained F32 `mask_embedding`; H0 already produces the exact normalized `e0` into `cur[0]`.

### 5.2 New shaders (one file per kernel; template params as specialization constants, tuned per exact shape)

| Shader | Job | Key inputs / outputs |
|---|---|---|
| `dfly2kv_prep.comp` | H0 anchor via existing `dspark_handoff(MODE 0)` + trained mask rows; compute `tau[p+s]` for 8 slots into a BAR word block | `emb_tab`, `token_embd_norm.weight`, `mask_embedding`, `ctl`; writes `cur[8,D]`, `tau[8]` f32 |
| `dfly2kv_mtp.comp` | Slot-0 fusion: two RMSNorms (`enorm(e0)`, `hnorm(tap3[frow])`), concat 4608, `mmv` via `mtp.eh_proj`, multiply by `mtp.gate`, add into `cur[0]` | `cur`, `taps[3]`, `ctl`, weights; in-place `cur[0]` |
| `dfly2kv_qk.comp` | Per (row, head): L2 clip + scale + tau (global layer 1 only) for q/r; clip k_d; unit RMSNorm v_d; no RoPE | `q/r/k/v` scratch, `*_scale`, F32 hyperparams in push, `tau` from BAR |
| `dfly2kv_rel.comp` | `rel_all[h,s,d] = dot(r[h,s,0..16], rel_logits_proj[:,d])` for 8 rows ×24 heads ×1024 offsets | `r`, `rel_logits_proj`, `rel_all` |
| `dfly2kv_attn.comp` | Stage B context + intra attention. Workgroup per (chunk, kvhead); reuse `Cache`/`kv_row32`/`kvn_codes8` for SWA and QSA global reads; sheared bias; 8×8 bidirectional intra-block scores with `intra_rel_bias`; online-softmax partials `[m,l,acc128]` in the existing 130-float layout | `q`, `kd/vd` scratch, `rel_all`, `intra_rel_bias`, `part`, `c.rings`/`c.pool_base()`/`c.pt`/`c.sealed`/`c.tail`/`qs.sel`, `ctl`, `dtick` |
| `dfly2kv_merge.comp` | Merge ctx+intra partials, natural-log `lse`, apply `sigmoid(gate)*sigmoid(lse-sink)`, feed `wo_ud`, residual add into `cur`; then MLP via `K::mmv` + `dspark_act`-style SiLU (8192) | `part`, `q` (gate/sink payload), `cur`, `wo_ud`, MLP weights |
| `dfly2kv_corr.comp` | Stage C per slot: h_n/e_n norms, q/r/k/v_blk clip+norm, SWA context read with `rel_row`, causal gated block read with `block_rel_bias/sink/gate_bias`, SwiGLU delta, write `h_corr` | `cur`, `prev_tok` (anchor or previous did), `emb_tab`, correction weights, `blk_k/v` scratch, L22 ring |
| `dfly2kv_sample.comp` | Softcap `30*tanh(logit/30)` on top-32 candidate values, greedy or temperature sampling with 7 draws, T=1 confidence for adaptive W, per-slot chosen id | `topk` ids/values, `sel_ctl`, `dids_dev`, `out_q`, `out_idx` |

`dfly2kv_attn` has two modes selected by a specialization constant (not a runtime branch in a hot loop — KB `proj-uber` showed runtime format branches break FMA contraction/bit-parity): `MODE_SWA` reads `Cache(kind=1)` at ring index derived from `target_layers[i]`, stride `pair_bytes(RING)`, format `KVB/VVB`; `MODE_QSA` reads `Cache(kind=0)` full slot 7 with `sel[]` block ids (stride `cfg.kblk`) plus the exact `[p+s-QW, p+s)` window. Both modes use the same 130-float partial layout so one merge shader works. Formats are specialization constants (`KQ/VQ/KVB/VVB`, `KVarN` bits), as in `attn_qsa`.

### 5.3 Dispatch order for one draft round (single cached command buffer)

1. `conv_rewind` guarded by `ctl[3]` (target state).
2. `dfly2kv_prep`/H0: normalized anchor embedding → `cur[0]`, trained mask → `cur[1..7]`; compute `tau`.
3. `dfly2kv_mtp`: `cur[0] += mtp.eh_proj(cat(enorm(e0), hnorm(tap3[frow]))) * gate`.
4. For each of 3 layers: `rmsnorm(cur→xn)`; `mmv` q/r/gate/sink/k_d/v_d; `dfly2kv_qk`; `dfly2kv_rel`; `dfly2kv_attn` (SWA for i=0/2, QSA for i=1) via indirect grid; `dfly2kv_merge` (+ `mmv` `wo_ud`, residual, MLP gate/up/act/down).
5. Final `rmsnorm(cur → hcorr)` into `[8,D]`.
6. Correction slot 0: `dfly2kv_corr(slot=0, e0)`, output discarded, `blk_k/v[0]` seeded.
7. For slot 1..w (or all 1..7 for a single replay key): `dfly2kv_corr`, target `output.weight` `mmv` into one logit row, `topk` stage 0/1, `dfly2kv_sample`. `prev_tok` for slot s comes from the previous `dids_dev` word, exactly as the reference walk.
8. Copy `dids`, candidates, `out_q` into readback/BAR as DFlash-2 does; handoff H2 consumes `cands` against `dids` in the verify batch.

No `kv_commit`, `kv_tail`, `qsa_k`, `qsa_score`, `qsa_sel`, `qsa_cache_*`, `seal_*`, or `kvq` dispatch appears in this CB. That is the structural zero-state proof.

### 5.4 Global L23 read semantics (the `--ram-kv` case)

For query slot `s` at absolute position `p+s`:

- Exact window: all positions `j ∈ [max(0,p+s-1024), p)`. For KVarN slot 7, `j < sealed[7]` is decoded from pool tiles; `sealed[7] <= j < base` from the f16 tail ring. This is the same source split as `attn_qsa`, so verify/plain/draft agree on values.
- Selected history: for each `k < ki` with `sel[0,k] >= 0`, read its 4-token block from the same pool/tail sources, skipping blocks already inside the window (`EXQW` semantics). Block ids from **row 0** (the anchor's target selection) are used for all 8 draft slots; relative bias uses `d = p+s-j` and is applied only when `d < 1024`, exactly as the reference.
- `q`/`r` for layer 1 are scaled by `tau(p+s)` from §1.3 (the `pos+1` form), while L20/L22 and correction stay unscaled. This is the most common porting bug in this architecture.
- QSA block cache: initially **not read** by the draft shader (no enq/fill, no epoch dependency); gather directly from the host pool exactly like the pre-cache `attn_qsa`. Measure; only then consider a read-only cache lookup behind a toggle with the epoch in `RowDesc` word 8.

---

## 6. Correctness and verification plan

### 6.1 Offline / CPU gates (before any GPU)

1. `python engine/tools/todfly2kv_gguf.py --verify-quant --check`: all 71 dequant relative-L2 gates pass, metadata exact, source SHA matches `config.json`. Report per-tensor worst case and total MiB.
2. `engine/tools/dfly2kv_ref.py`: import upstream `reference_model.py`/`reference_kernels.py` (pinned repo/HF revision), load the 71 BF16 tensors, and run `draft_one_block` against frozen target KVs for a small matrix of shapes (`ctx_len ∈ {0, 7, 255, 1023, 1024, 8191, 8192, 32768}`, prompt lengths 0/1/7, `T=0` and `T=1` with fixed draws). Emit golden `h` after each layer, `rel_all`, `ao/lse` after merge, correction `h_corr` per slot, logits and draft ids. This is the oracle; it must not call engine code.
3. Byte-exact fixtures for `rmsnorm`, `l2_clip` (with and without scale/tau), `gate_sink`, `tau(pos)` including the `pos+1` off-by-one case, `intra_rel_bias` index `s-t+15`, and natural-log `lse`. Tolerances: fp32 rel-L2 ≤1e-5 for scalar kernels; BF16-output stages ≤4e-3; quantized GEMV ≤ the format gates above. NaN/Inf checks on every stage.

### 6.2 On-device gates (GPU owner runs after design approval; none run for this spec)

1. `selftest --filter dfly2kv`: CPU-model byte comparisons for every new shader with the exact push layout, including wave64 subgroup partition (4 subgroups per 256 threads), QSA `sel[]` tail `-1` guards, KVarN tile/tail decode, and the zero-state assertion (no KV/tail/seal/qsa writes in the recorded CB).
2. `spec-check --draft <dfly2kv.gguf> --widths 0,1,3,7 --prompt 300 --gen 128` and deep 32k/131k token files: **0 greedy mismatches** vs W=0 and finite max |dlogit|; accepted length and ms/step reported per width. Any mismatch is a target-verify/state bug, since draft ids cannot change committed tokens.
3. Quality oracle: compare acceptance length and per-slot acceptance against (a) DFlash-2 baseline in the same bundle and (b) upstream held-out numbers (§1.4) on the 15 balanced prompts / short/mid/long buckets. Gate proposal: ≥ DFlash-2 mean τ +0.3 at 12–30k, no >5 % relative regression at 4–12k, and zero spec-check mismatches. Treat the QSA approximation (§7) as the primary thing this gate measures.
4. Portability/KL: run the existing backend KL gate on the target model with the drafter loaded but speculation off (`CHERRY_NO_SPEC=1`) — must be bit-identical KL 0. Drafter load may not perturb target numerics.
5. Measurement discipline: warm up, medians, round-robin ABBA DFlash-2 vs DFly2-KV at the same power limit, report roofline %: streaming 507 GB/s / cached 771 GB/s (`hardware/gfx1030/membw_and_matvec_baseline.md`), plus dispatch count and draft ms/step. Report selected-block + window bytes explicitly (KVarN4 tile 9,216 B per head/half-tile; f16 tail 256 B per head row) and draft weight bytes.

### 6.3 Required artifacts for the implementation phase

- `engine/SPEC.md` version bump with D10 replaced/added: DFly2-KV scope, interface, correctness, performance, constraints, out-of-scope, version history (DESIGN §5.4a).
- `engine/LOG.md`: one append-only entry per attempt with hypothesis/setup/result/verdict/why/reopen-if/commit.
- `bespoke-infer/kernel-kb/records/YYYY-MM-DD_<op>_attemptNN.md` per kernel attempt (header fields per README), `index.md` line, `deadends.md` lines for rejected variants, `manifest.md` at expedition end. No speedup claim without a measured baseline and verifier command.
- `README.md` "Best Known Default Config" and `--draft` row updated only after the owner's A/B promotion; keep DFlash-2 as rollback until then.

---

## 7. Risks, tradeoffs, and explicit non-goals

1. **QSA selection is target-query-driven.** `qsa_score` uses the target's normalized hidden, not draft q. Row-0 `sel[]` is an approximation for slots 1..7 and for draft q/r warm-started from L23; upstream's full-context read is the exact reference. Mitigations, in order: (a) ship row-0 selection + QW window and measure acceptance; (b) if long-context τ drops, add a draft-specific `qsa_score/sel` variant over the same `qs.kc` block keys using draft q for 8 rows (new kernels, no indexer writes), gated by a toggle and A/B; (c) never silently widen to a dense host-pool scan.
2. **Softcap placement.** DFlash-2 applies softcap *after* the learned selector correction. DFly2-KV has no selector: apply `30*tanh(logit/30)` to the target-head output before top-k/argmax. Using the fused target-head softcap path is acceptable only if the sampled logits are the softcapped ones; verify against `dfly2kv_ref.py`.
3. **Tau off-by-one.** `reference_kernels.compute_log_scaling_tau` uses `pos+1`; HANDOFF prose says `pos`. Implement the kernel form and pin a fixture at `pos=8191/8192`.
4. **Double embedding norm.** `embed_normalized` then `enorm`/`embed_norm` again is intentional in MTP fusion and correction. Dropping one layer is a silent acceptance killer.
5. **Tap provenance.** `prev_hidden_normed` must be the final-normed hidden at `p-1` from the last committed pass (`b.hn` tap row `frow`), not a pre-visit residual and not the anchor's own state. `slot 0` of correction must run before slots 1..7 even though its hidden is discarded.
6. **Replay-freezing.** Per-tick values (pos0, anchor, res, frow, tau inputs, QSA arming/frontier) must come from `ctl`/ticks/BAR, not pushed constants frozen in a replayed CB. Boot-stable addresses (pool base, qcache handles) may be pushed.
7. **KVarN seal boundaries.** Keep `drain_seal("draft")`, `spec_rows_cap`, and verify-shaped chunks; the new draft shader reads `sealed[]` but never writes it.
8. **No new persistent state** means no `DraftSnap` bytes, no hot-prefix restore data, no per-sequence drafter parking; do not add one "just in case".
9. Not in scope: retraining/re-exporting a new checkpoint; TP4/V100 serving from HANDOFF §5; GGUF weight formats beyond Q8_0/IQ4_NL/F32; changes to target attention, MoE, KV recipes, or the harness; porting the upstream Triton kernels verbatim (they are the oracle, not engine code).

---

## 8. Phase checklist (implementation order, sequential)

1. Converter `tools/todfly2kv_gguf.py` + `--verify-quant --check`; produce Q8_0/IQ4_NL/high variants and record sizes/SHA.
2. CPU oracle `tools/dfly2kv_ref.py` + golden fixtures (no GPU).
3. Loader/kind/VRAM changes in `dspark.rs`, `engine.rs`, `src/main.rs`, `src/serve.rs`; boot-time shape assertions and zero-state guards.
4. New shaders + `build.rs` pipeline entries; `selftest --filter dfly2kv` CPU byte fixtures.
5. Host CB recording (`record_dfly2kv`) with read-only target KV/QSA loads and no state writes; `spec-check` greedy parity.
6. Quality/acceptance A/B vs DFlash-2 at short/mid/long; enable owner-gated promotion in README/config; SPEC/LOG/KB records.
