# sense-nova-loop graph names (fork cd78d55)

Names come from `llm_graph_context::cb(cur, name, il)` (`fork/src/llama-graph.cpp:1520`) via
`llama_context::graph_get_cb()` (`llama-context.cpp:2872`): for `il >= 0` ggml formats
`"<name>-<il>"`, for `il == -1` the plain name. Helpers in `llama-graph.cpp` also name
nodes (`norm`, `ffn_up`, `ffn_gate`, `ffn_swiglu`, `qkv_mixed_transposed`, `conv_*`,
`kqv_out`, `new_state`, ...), so the lists below are the **observed** dump order for
24 tokens (`refs/layers/index.tsv`), not just the explicit `cb()` calls in
`sensenova-loop.cpp`. `#2`, `#3` = repeated name on a different tensor, in execution order.
All shapes below are `[ne0, ne1, ne2, ne3]`; `d = n_embd = 4096`, `T = 24`, `n_seq = 1`,
`n_vocab = 248320`.

## Weights / execution indices

GGUF holds trunk `blk.0..27` and `blk.52..55` plus `blk.56` (MTP); logical `il = 0..55`
are executed, `il = 56` only by the spec-decode MTP graph (absent in this dump).
`mhc_loop_start2 = 28`, `mhc_loop_shift = 24`: `load_arch_tensors()` skips loading
`il 28..51` and aliases `layers[i] = layers[i-24]`, so both visits 4..27 and 28..51
use physical `blk.4..27` byte-for-byte. The GGUF array `sensenova_loop.mhc.layer_kinds` (57 entries) is 0 for
`il 0..3, 52..56` (plain residual), 1 at `il 4, 28` (enter/reset 2 streams), **2 at `il 27, 51` (leave: average
the two streams)**, and 4 for the remaining loop executions. **Correction (2026-11-26):** an earlier version of this
note said "no kind 2"; the dumps disagree — `l_out-27` and `l_out-51` equal `0.5*(stream a + stream b)` of their
`mhc_ffn_merged`, while `l_out-N` elsewhere equals stream a. The `mhc_leave` dump itself is excluded by the dump
regex used for `refs/layers`.

## GDN / linear-attention layer, plain residual (`il=0`; same branch inside mHC at `il=4`)

1. `norm-0` [4096,24] raw RMSNorm before weight multiply (from `build_norm`).
2. `attn_norm-0` [4096,24] RMSNorm input to the GDN attention.
3. `linear_attn_qkv_mixed-0` [8192,24] fused Q/K/V projection (`wqkv`).
4. `qkv_mixed_transposed-0` [24,8192] transposed QKV for the 1D convolution.
5. `conv_states-0` [24576] recurrent conv state (input); `conv_states_reshaped-0` [3,8192] its 3-tap view.
6. `conv_input-0` [27,8192] conv state + new QKV window; `conv_state_last-0` [3,8192] last window.
7. `conv_state_update-0` [24576] next conv state (recurrent output).
8. `conv_output_raw-0` [8192,24] depthwise conv output; `conv_output_silu-0` [8192,24] after SiLU.
9. `q_conv-0`, `k_conv-0` [128,16,24] convolved Q/K heads; `v_conv_predelta-0` [128,32,24] convolved V heads.
10. `alpha-0` [32,24] per-head decay logits; `beta-0` [1,32,24] per-head update gate logits.
11. `state_predelta-0` [128,128,32] recurrent SSM state before delta update.
12. `q_conv_predelta-0`, `k_conv_predelta-0` [128,16,24] L2-normalized Q/K for delta rule.
13. `a_softplus-0` [32,24] softplus(alpha + ssm_dt); `gate-0` [32,24] decay = -exp(A_log)*softplus.
14. `beta_sigmoid-0` [1,32,24] sigmoid(beta); `z-0` [4096,24] output gate projection.
15. `new_state-0` [128,128,32] SSM state after delta update.
16. `attn_output-0` [128,32,24] recurrent-attention core output.
17. `norm-0#2` [128,32,24] gated norm of core output before z; `final_output-0` [4096,24] flattened head output.
18. `linear_attn_out-0` [4096,24] `ssm_out` projection.
19. `attn_residual-0` [4096,24] `linear_attn_out + inpL`.
20. `norm-0#3` [4096,24] raw post-attention RMSNorm; `attn_post_norm-0` [4096,24] weighted norm.
21. `ffn_gate-0`, `ffn_up-0`, `ffn_swiglu-0` [12288,24] gate, up and SwiGLU product.
22. `ffn_out-0` [4096,24] `ffn_down` result; `l_out-0` [4096,24] final residual for the next layer.

## Full-attention layer, plain residual (`il=3`; same branch inside mHC at `il=27`)

1. `norm-3` [4096,24] raw RMSNorm; `attn_norm-3` [4096,24] weighted attention input norm.
2. `Qcur_full-3` [8192,24] joint Q+gate projection; `Vcur-3` [1024,24] V projection; `Kcur-3` [1024,24] K projection.
3. `Qcur_reshaped-3` [256,16,24] Q view of `Qcur_full`; `Vcur-3#2` [256,4,24] V reshaped to heads.
4. `norm-3#2` [256,16,24] raw Q RMSNorm; `Qcur_normed-3` [256,16,24] weighted Q norm; `Qcur-3` [256,16,24] after MRoPE.
5. `norm-3#3` [256,4,24] raw K RMSNorm; `Kcur_normed-3` [256,4,24] weighted K norm; `Kcur-3#2` [256,4,24] after MRoPE.
6. `gate_reshaped-3` [4096,24] gate half of `Qcur_full` flattened.
7. `kqv_out-3` [4096,24] flash-attention output (16 heads x 256).
8. `gate_sigmoid-3` [4096,24] sigmoid(gate); `attn_pregate-3` [4096,24] attention output before gating.
9. `attn_gated-3` [4096,24] attention * gate; `attn_output-3` [4096,24] `wo` projection.
10. `attn_residual-3` [4096,24] `attn_output + inpSA`.
11. `norm-3#4` [4096,24] raw post-attention RMSNorm; `attn_post_norm-3` [4096,24] weighted norm.
12. `ffn_gate-3`, `ffn_up-3`, `ffn_swiglu-3` [12288,24]; `ffn_out-3` [4096,24] down projection; `l_out-3` [4096,24] final residual.

## mHC sublayers (`il=4..27`, `28..51`)

`build_mhc_sublayer()` (`sensenova-loop.cpp:228`): `packed = ggml_mhc_route(a, b, w, bias)`,
branch = rows `0..d-1` of packed; run norm + (GDN or full attn) or FFN on that branch;
`merged = ggml_mhc_merge(a, b, x, packed)`; next streams are views of merged rows
`0..d-1` (a) and `d..2d-1` (b). Order for `il=4` (GDN) / `il=27` (full attn):

1. `mhc_attn_packed-*` [4102,24] = `[d+6,T]`: routed branch, 2 output gates (rows d,d+1), 2x2 mix matrix (rows d+2..d+5).
2. `norm-*` [4096,24] raw norm of routed branch; `mhc_attn_norm-*` [4096,24] weighted norm; then the GDN or full-attention list above (without its `attn_norm`/`attn_residual`/post-FFN steps).
3. `mhc_attn_out-*` [4096,24] sublayer output; `mhc_attn_merged-*` [8192,24] = `[2d,T]` both updated streams.
4. `mhc_ffn_packed-*` [4102,24] second router; `norm-*` [4096,24] raw norm; `mhc_ffn_norm-*` [4096,24] weighted norm.
5. `ffn_gate-*`, `ffn_up-*`, `ffn_swiglu-*` [12288,24]; `mhc_ffn_out-*` [4096,24]; `mhc_ffn_merged-*` [8192,24] final two streams.
6. `l_out-*` [4096,24] = stream a except at `il=27,51` (`kind=2`) where it is the mean of both streams (`mhc_leave`). At `il=28` (`kind=1`) both streams are reset to `l_out-27` before the second loop visit; execution 52 takes `l_out-51` as its plain residual input.

## Head (`il=-1`)

1. `model.input_embed` [4096,24] token embedding (named, excluded by the default dump regex).
2. `h_nextn` [4096,24] final RMSNorm / nextn input (named, excluded by default regex).
3. `result_norm` [4096,24] final embedding fed to the LM head.
4. `result_output` [248320,24] LM-head logits; flattened in ggml order = `[T][vocab]`, directly comparable to `refs/ref/t_prose_01.f32`.

`result_embd_proj` would appear only if `cls_out` exists; it does not in this GGUF.
MTP-only names (`mtp_*-56`, second `result_output` from the draft graph) are absent
from a plain prompt decode.
