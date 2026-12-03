# Parked blueprint — `incoai/Inkling-2-Mini-DFlash2` integration (CHERRY)

Status: **PARKED — do NOT auto-start after `L-021`; explicit owner go-ahead required** (`docs/WORKPLAN.md:203-206`). No GPU, no `cargo`, no repo edits during blueprinting.

Sources: HF [`config.json`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/raw/main/config.json), [`model.safetensors` header](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/resolve/main/model.safetensors) (81 tensors), reference [`dflash/model.py`](https://raw.githubusercontent.com/z-lab/dflash/main/dflash/model.py) and HF [`sglang_inkling_dflash2.py`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/raw/main/sglang_inkling_dflash2.py); repo `engine/src/dspark.rs`, `engine/src/engine.rs`, `engine/tools/todsd_gguf.py`, `engine/shaders/{conv,conv_rewind,topk}.comp`.

## 0. Pinned model facts and repo deltas

| Fact | Value | Repo consequence |
|---|---|---|
| Architecture | 5-layer Qwen3 block-diffusion, `is_causal=false`, all layers `sliding_attention` | Existing `dspark_attn` non-causal ctx+block path fits; do not add a causal mask |
| `hidden_size / head_dim` | 2304 / 128 | Matches `D` |
| q / kv heads | **32 / 8** | `q` scratch `DBLOCK*3072` (`dspark.rs:274`) and `part` 24-pair layout (`dspark.rs:284`) must become `hp.q_heads=32` (4096 q dims, 32 pairs) |
| FFN width | **6912** (not 9216) | `DFF` constant (`dspark.rs:27`) → `hp.ff`; `dspark_act` grid (`dspark.rs:544`) uses `hp.ff` |
| `sliding_window` | **2048** on all 5 layers | New ring size 2048 for `dflash2` (stock `RING=1056`, `engine.rs:111`); fixed ~40 MiB KV budget in WORKPLAN (our 8-KV-head q8_0 planes compute to ~22 MiB — reconcile scratch/conv share at bring-up) |
| RoPE | `rope_theta=10000`, default type | Stock DSpark uses NeoX 1e6; inject correct rope in `dspark_nrq`, do not reuse stock constant |
| Block | `block_size=8` (7 drafts), optional `6` (5 drafts) chat knob | Generalize `DBLOCK` → `hp.block` incl. `spec_attach` clamp (`engine.rs:3380`) |
| Conv | `conv_kernel_size=2`, `conv_group_size=16` → 144 groups; `base_kernel [2,2,2304]`, `kernel_projection [2304,576]` | New 2-tap conv shader; history stride `11` (`conv.comp:85`, `conv_rewind.comp:34`) → `2+B` (10 at B=8) |
| Selector | rank 256, `top_k=16`, `hidden_projection [256,2304]`, pred/succ codebooks `[201024,256]`, `selector_softcap_mode=after_correction`, `final_logit_softcapping=30` | Stage 3 below; cap is applied **after** edge correction |
| Vocab | padded 201024, target valid 200058 | Reuse target `vocab_used`; `mask_token_id=200056` = target embedding row |
| Taps | `target_layer_ids=[5,23,41,48]`, `48` = final norm (HF patch validates `ids[-1] == num_layer_visits`) | See tap mapping below |
| Weight size | 944 MiB BF16 / ~500 MiB Q8_0 | Fits after `--qsa --ram-kv`; no context-plane growth (all layers SWA) |

**Tap mapping is exact and easy to get wrong.** `dspark.rs:173-181` maps chronological visit → engine slot: `5→5`, `23→29`, `41→47`; visit `48` is the final-norm output captured separately at `engine.rs:2553-2559` into taps plane 3. **Do not pass `CHERRY_TAPS=5,23,41,48`** — that env is raw slot ids. Use a new `dflash.variant="dflash2"` with `ntap=4`, `fc` input `4*D = 9216` (matches `fc.weight [2304,9216]`), 2DSD-style `tapcat` + `dspark_mix` MODE 2 + `hidden_norm` (`dspark.rs:398-421`). The 5-tap 2DSD path (`[2,31,36,41,46]`) is a different drafter.

## Stage 1 — `safetensors` → Q8_0/Q6_K GGUF

New `engine/tools/todflash2_gguf.py`, modelled on `todsd_gguf.py` (BF16→F32, `q8_0_row`, GGUF dims `[in,out]`, `ALIGN=64`):

- Per layer `i`: `input_layernorm→blk.i.attn_norm.weight` F32; `self_attn.{q,k,v,o}_proj→blk.i.attn_{q,k,v,output}.weight` Q8_0; `self_attn.{q,k}_norm` F32; `post_attention_layernorm→blk.i.ffn_norm.weight` F32; `mlp.{gate,up,down}_proj→blk.i.ffn_{gate,up,down}.weight` Q8_0.
- Conv: `attention_conv.base_kernel [2,2,D]` and `kernel_projection [D,576]` → `blk.i.attn_conv.{base,proj}`, same for `mlp_conv` → `blk.i.mlp_conv.{base,proj}` (base F32, proj Q8_0).
- Fusion/head: `fc.weight [2304,9216]` → `fc.weight` Q8_0 dims `[9216,2304]`; `hidden_norm`, `norm` → F32. **No embedded `token_embd` or `lm_head` in this repo** — reuse the target's `token_embd` (row 200056 for mask, `token_embd_norm.weight` gain for anchor) and `output.weight`, as DSpark already does (`engine.rs:3516-3526`, `dspark.rs:559/582`).
- Selector: `candidate_selector.hidden_projection.weight → selector.hidden_proj.weight` Q8_0 dims `[2304,256]`; `predecessor_codebook` / `successor_codebook` → `selector.pred.weight` / `selector.succ.weight` Q8_0 dims `[256,201024]`. Keep codebooks Q8_0 first (~52 MiB each); Q6_K is optional second output using the 256→210 B block from `bespoke-infer/sdk/weights/src/gguf.rs:75`, only if Q8_0 ever fails the VRAM gate.
- Metadata: `general.architecture=dflash`, `dflash.variant=dflash2`, `block_count=5`, `embedding_length=2304`, `feed_forward_length=6912`, `head_count=32`, `head_count_kv=8`, `key_length=128`, `layer_norm_rms_epsilon=1e-6`, `block_size=8`, `vocab_size=201024`, `vocab_size_unpadded=200058`, `dspark.markov_rank=0` (no Markov chain), `attention.sliding_window=2048`, `attention.sliding_window_pattern=[true]*5`, `target_layers=[5,23,41,48]`, `rope_theta=10000`, `conv_kernel_size=2`, `conv_group_size=16`, `selector_rank=256`, `selector_top_k=16`, `final_logit_softcapping=30`, `selector_softcap_mode=after_correction`, `mask_token_id=200056`.
- Gate: dequantised tensor check vs safetensors (Q8_0 error only), metadata assertions in `Draft::new`, `spec-check W=0` unchanged. No source-text/tautology tests.

## Stage 2 — 5-layer non-causal SWA + target-feature KV injection + 2-tap conv

- Generalise `Draft::new` shape checks (`dspark.rs:157-169`) to a third variant; allocate `hp.ff`, `hp.q_heads*128`, `hp.block`, `RING2=2048` and `conv_hist` stride `2+block` (`dspark.rs:262-311`); keep `>=1024` KV-page floor (`engine.rs:982-984`).
- Context injection: per committed `spec=1` pass, capture 4 taps at slots `[5,29,47]` + final-norm (`engine.rs:2505-2560`), `dspark_mix` MODE 2 builds `tapcat [NMAX][4][D]`, `fc + hidden_norm` produces the one context row; per layer `attn_k/v_proj` inject K/V for both ctx and noise rows into its 2048-cell ring with `dspark_nrq` (`dspark.rs:398-421` generalized to 5 SWA layers / 2048). No linear planes, no `dctx` window fallthrough for this variant.
- Block forward: anchor = target `embed_row(200056 or actual first token) * token_embd_norm` semantics follow reference (`noise_embedding = target embedding of `[anchor, mask...]`, scaled by `input_embedding_scale`, default 1); rows 0..7, non-causal attention over 2048 ctx cells + all 8 block keys; no causal mask, RoPE theta 10000. Existing `dspark_attn` / `dspark_merge` / `dspark_nr` / `dspark_act` reused with widened q/part grids.
- New `dspark_conv2.comp`: `_grouped_dynamic_convolve` from reference: `groups=D/16=144`; for lag `0,1`, `out[t][c] = Σ_lag (base[lag][c] + dyn[lag][group(c)]) * x[t-lag]`, where `dyn = kernel_projection(x)` viewed `[row][2][2][144]`. Apply `attention_conv.prepare` before attn, `finish` after attn+o_proj; `mlp_conv.prepare` before FFN, `finish` after down_proj. Extend `conv.comp` history capture and `conv_rewind.comp` to stride `2+B`; keep the guarded `spec_ctl[3]/[4]/[7]` semantics (`dspark.rs:29-39`, `conv_rewind.comp:16-35`).
- Gate: `selftest` fixture + reference check for conv/tapcat/rope (new `d2_check`); `spec-check` widths 1,3,7 greedy: 0 mismatches, max |dlogit| 0.00e0. Record every new kernel/GEMM attempt in `bespoke-infer/kernel-kb/` (ground rule 0).

## Stage 3 — rank-256 `top_k=16` path selector + `n=8` verify loop

- Unary logits: `mmv` target `output.weight` over the 8 block rows (`dspark.rs:557-571` pattern). Target head already applies `final_logit_softcapping`; because `selector_softcap_mode=after_correction`, **skip any pre-cap** on unary and cap only the final selector scores — avoids double tanh.
- Exact selector math (reference `CandidateSelector.select`):
  1. `unary[p][0..16], cand[p][0..16] = top16(logits_p)` — top-16 is the prefix of our existing exact top-32, so reuse `topk` output, no new reduction.
  2. `h[p] = selector.hidden_proj(hidden_p)` ∈ R^256; `prev` = anchor id at p=0, else chosen candidate at p-1.
  3. `scores[p][k] = unary[p][k] + dot(selector.pred[prev] * h[p], selector.succ[cand[p][k]])` on device (rank-256, 16 candidates × 8 positions).
  4. `scores = 30 * tanh(scores / 30)` **after** correction; greedy: argmax; sampled: `softmax(scores/T)` and draw, retaining `q[p]` over the 16 candidates.
  5. `prev = cand[p][index]`; emit positions 1..7 as drafts.
- Sampled path must hand `q[p]` to `spec_accept` as the draft distribution (today `serve.rs:788` passes a point mass `[(draft,1.0)]`, correct only for DSpark argmax drafts). Residual sampling stays the target's; do not relax acceptance.
- Verify: one `run_cands_spec(rows = anchor + 7 drafts, outs = 0..7, spec=2)` (`serve.rs:757-762`), then existing greedy/sampled accept loop, `spec_after_round(8, accepted)` (`engine.rs:3406`), guarded conv rewind on partial acceptance. `serve::warmup` already compiles the `n=8` MoE bucket (`serve.rs:236-250`). `block_size=6` knob → 5 drafts / `n=6`, A/B on chat; expected RX 6900 XT cost `n=8 ~38-42 ms` vs `n=4 ~28 ms` **[INFERENCE]**, so chat may need the smaller block.
- Gates before any default change: `spec-check` widths 0,3,7 vs W=0, greedy + seeded sampled, 0 mismatches / max |dlogit| 0; `spec-mt` long + deep131072 all turns; no KVarN; owner go-ahead. Record toggle and measured accept-length/tok-s effects in `engine/LOG.md` / `docs/WORKPLAN.md` only after gates pass.
