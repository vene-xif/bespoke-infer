# QSA reference math vs the Vulkan implementation

Read-only research report, 2026-11-30. No repository files were edited and no GPU command was run.
Target implementation: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/`
(`src/qsa.rs`, `shaders/qsa_k.comp`, `qsa_q.comp`, `qsa_score.comp`, `qsa_sel.comp`,
`qsa_union.comp`, `attn_qsa.comp`, `attn_qsa_u.comp`, `attn_qsa_merge.comp`, `src/engine.rs`).

---

## TL;DR

1. **QSA means Qwen Sparse Attention**, introduced in Qwen3.8-Flash-Next. It is a
   DSA-inspired, *block-compressed* indexer, not a DeepSeek model.
2. The official QSA geometry is: compression ratio `r = 4`, **4 query heads + 1 shared key
   head**, `d = 128`, **partial RoPE on 64 of 128 dims**, score
   `(1/sqrt(128)) * Σ_h ReLU(q_h · k_b)`, `K = 2048` tokens = **512 blocks**, plus the
   **0–3 tokens of the current incomplete block**. The official selection set has **no sink
   and no local window**; `K` is purely remote (the tail is extra). SGLang states the final
   sparse read sees at most **2051** positions.
3. The Inkling-2-Mini v3 artifact is **not** official Qwen QSA. It keeps the 4×128 block
   indexer shape but adds a learned per-head weight `w_head = softplus(raw)`, uses **NoPE**
   (`rope_theta = 0`), and forces **4 sink + 64 local blocks**. Its budget is *total*:
   `2048 tokens = 444 remote + 256 local + 16 sink`. The published metric is **remote-attention
   mass recall**: `rem@444 = 61.89–84.30 %` per layer, not 99.8 % top-1.
4. **No primary source I found claims 99.8 % top-1 agreement or < 0.02 KL.** The closest
   `99.8` is Qwen's **RULER score**: 99.84 (full attention) / 99.89 (QSA) at ≤128K. That is a
   benchmark score, not top-1 logit agreement. The closest `< 0.02` is the **median** KL of our
   own 131K, K=1024 probe (0.007), not a mean and not at 32K. At 32K, K=512 our own probe is
   top-1 15/16 = 0.938, KL mean 0.115 / median 0.062.
5. Our Vulkan implementation is **faithful to the Inkling v3 / Strata reference math** in every
   detail that affects the score and the selected set: block size, projections, mean-before-
   project, RMSNorm + learned gains, NoPE, ReLU, `w_head`, `1/sqrt(128)`, block-causal
   `nblk_g`, sink/local `+1e6`, `K` including sink+local, the 16-bit two-pass histogram, and
   exact-tail attention. The offline checks (qi bit-exact, kc ≤ 0.0019, score ≤ 2e-5,
   selection 441/444 with the rest at ties) support that.
6. The quality gap to 99.8 % is therefore **not primarily an implementation bug**. It is the
   artifact's 62–84 % remote recall, plus a **default budget of 444 remote blocks** where
   Strata recommends 4096 total tokens (956 remote) and official QSA uses 512 remote blocks.
   Our own 131K probe gives K=256 → 512 → 1024 KL mean 0.0709 → 0.0817 → 0.0545 and
   median 0.015 → 0.013 → 0.007; **K=1024 is clearly best, but the curve is not monotone**
   (K=512 is slightly worse than K=256 on that corpus).
7. The remaining implementation deviations that can move quality are:
   - the always-read **1024-token exact local window** (reference reads selected blocks + tail
     only);
   - `qsa_ctx` silently shrinking below `ctx` under VRAM pressure;
   - the 16-bit histogram threshold (matches the reference, but is not exact f32 top-K);
   - documentation/layout drift (`wq` is row-major, not in-dim-major).
   None of these is a smoking gun for a 0.1 top-1 loss; the budget/recall ceiling is.

### Direct answers

- **What does QSA stand for?** Qwen Sparse Attention (Qwen3.8-Flash-Next). It is DSA-inspired
  but block-compressed (4-token micro-blocks), not a DeepSeek model.
- **Is K purely remote or does it include sink + local?**
  - **Official QSA: purely remote.** `K = 2048` tokens = 512 blocks; no sink, no local
    window; the only extra is the 0–3 tokens of the current incomplete block (max 2051).
  - **Inkling v3 artifact/Strata: K is total.** `budget_tokens/4` blocks include 4 sink + 64
    local, leaving 444 remote at the default `budget=2048`.
- **What K/local/sink produced 99.8 % top-1 / <0.02 KL?** No primary source reports that
  metric. Official Qwen reports RULER 99.89 at ≤128K with `K=2048` remote, no local/sink.
  Inkling v3 reports `rem@444 = 61.89–84.30 %` with 444 remote + 64 local + 4 sink. Strata's
  recommended run uses 956 remote + 64 local + 4 sink (`budget=4096`). Our own 131K/K=1024
  probe is 16/16 top-1 with median KL 0.007 but mean KL 0.0545; the 32K/K=512 probe is 15/16
  with median KL 0.062. `<0.02` is a median at 131K, not a mean and not at 32K.
- **Does the Vulkan implementation have a bug that explains the gap?** No single bug was
  found. The score/select/apply path is faithful to the artifact; the dominant gap is the
  artifact's 62–84 % remote recall and the 444-remote default. The 1024-token window and
  `qsa_ctx` shrink are the two code/config deviations worth testing.

---

## 0. Sources and terminology

Primary sources used:

| Source | What it establishes |
|---|---|
| Qwen3.8-Next architecture report, <https://arxiv.org/abs/2608.30320>, §2.1.2, Eq. 12–20 | QSA's exact math: 4 query heads, one shared key head, `r=4`, AvgPool → RMSNorm, partial RoPE 64/128, block-causal score, `K_B = ceil(K/r)`, tail tokens, Stage-1/Stage-2 training. |
| SGLang day-0 post, <https://www.lmsys.org/blog/2026-08-26-qwen-flash-next> | Implementation-level formula with `1/sqrt(128)`, `K=512` blocks, max 2051 positions, no sink/local, IndexShare MTP. |
| DeepSeek-V3.2 report, <https://arxiv.org/abs/2512.02556>, §2.1, Eq. 1–4 | DSA/lightning-indexer lineage: token-level `top-k=2048`, query-dependent head weights `w_{t,j}`, ReLU, dense warm-up then sparse training. |
| `deepseek-ai/DeepSeek-V3.2-Exp` inference config | `index_n_heads=64`, `index_head_dim=128`, `index_topk=2048`. |
| Inkling-2-Mini QSA Indexer v3 model card, <https://huggingface.co/tamanekokoro/Inkling-2-Mini-QSA-Indexer> | Artifact geometry, file layout, distillation summary, **rem@444 recall table**, benchmark config `--qsa-budget 4096 --qsa-local 256 --qsa-sink 16`. |
| `Tamanekokko/Strata` repository, `tools/qsa/train_qsa_modal_v3.py`, `engine/src/inkling2/inkling2_kernels.cuh`, `engine/src/inkling2/inkling2_engine.cu`, `README.md` | The exact reference implementation used to produce and run the artifact: `w_head = softplus`, NoPE, sink/local forcing, group scoring, 16-bit histogram top-K, selected-blocks-only attention. |
| `thinkingmachines/Inkling-2-Mini` `config.json` | Text config has no `rope_theta`; full attention uses relative bias (`d_rel=16`, `rel_extent=1024`). The v3 artifact's NoPE is model-appropriate. |
| Local plan `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md`, engine `LOG.md`, kernel-kb records | Our implementation, integration, measured quality, and known fixed bugs. |

Terminology:

- **DSA**: DeepSeek Sparse Attention. Token-level lightning indexer + top-k tokens.
- **QSA**: Qwen Sparse Attention. Block-level (4-token micro-block) compressed indexer + top-k
  blocks. Inspired by DSA but not the same selection unit.
- **Inkling v3 indexer**: a *distilled, post-hoc* QSA-style indexer for Inkling-2-Mini. It is
  trained against the frozen dense model's attention mass; the Inkling backbone is **not**
  trained to adapt to sparse attention (contrast Qwen's Stage 2).

---

## 1. Official QSA math (Qwen3.8-Flash-Next)

### 1.1 Formulas

From the Qwen3.8-Next report, §2.1.2 (Eq. 12–19), with implementation details from the SGLang
post:

For token `i`, hidden state `x_i`:

```
q̂_i^h = RMSNorm(W_Q^h x_i)                 h = 1..H,  H = 4
k_i   = W_K x_i                             one shared key head
k̄_b   = RMSNorm( AvgPool(k_{p_b .. p_b+r-1}) )   r = 4, p_b = b*r
q_i^h = PRoPE(q̂_i^h, i)                     partial RoPE, 64 of 128 dims
k̄_b   = PRoPE(k̄_b, p_b)                     block start position
I_{i,b} = (1/sqrt(128)) * Σ_h ReLU( q_i^h · k̄_b )     if p_b+r-1 <= i
        = -inf                                          otherwise
B_i = TopK_{K_B}(I_{i,:})                   K_B = ceil(K/r)
S_i = Expand(B_i) ∪ {final incomplete block tokens}
```

Notes:

- The report's Eq. 15 omits the `1/sqrt(128)`; the SGLang implementation formula includes it.
  It is a positive constant, so it does **not** change top-k ordering. It does change score
  magnitudes and any KL/softmax computed on them; the Inkling trainer used it, so our engine
  must too.
- The official QSA score has **no learned per-head scalar**; it is a plain sum over the four
  ReLU'd head dots. DSA (Eq. 1) *does* have query-dependent weights `w_{t,j}`; QSA drops them.
- `H = 4`, `d = 128`, `r = 4` are the shipped Qwen3.8-Flash-Next values. The report also
  ablates `r` and the number of indexer heads.
- The block key is formed **before** positional encoding: average the raw projected keys, then
  RMSNorm, then apply RoPE at the block's first position. This avoids averaging different
  rotary phases. For a linear `W_K` with no bias, `AvgPool(W_K x) = W_K AvgPool(x)`, so
  averaging hidden states first (as Inkling does) is mathematically equivalent.

### 1.2 Budget semantics — the direct answer

Official QSA:

- `K = 2048` **tokens**.
- `r = 4`, so `K_B = 512` **blocks**.
- The selected blocks are expanded to token indices and truncated to the token budget `K`.
  With `K` divisible by `r`, that is exactly 2048 selected tokens.
- The **0–3 tokens of the current incomplete block are always appended**, so the maximum
  sparse read is **2051** positions (SGLang states this explicitly).
- **No sink blocks and no local window are part of the indexer's selection set.** The
  selection is purely remote. (The core attention may still have its own sink logit; that is a
  separate mechanism. One Qwen3.8-27B *adaptation* also forces the query's own group; that is
  not in the Flash-Next paper/SGLang description and is model-specific.)
- Official Qwen config: `K=2048`, `r=4`, no `--qsa-local`/`--qsa-sink` equivalent.

Inkling v3 artifact (different semantics):

- `budget_tokens = 2048`, `local_tokens = 256`, `sink_tokens = 16` are **total** tokens.
- `K_blocks = budget_tokens / 4 = 512`, `local_blk = 64`, `sink_blk = 4`.
- The top-K is over **all** blocks, with sink/local forced by `+1e6`. Result:
  **444 remote + 64 local + 4 sink = 512 blocks = 2048 tokens**.
- This is what `rem@444` in the model card means. It is **not** 512 remote blocks.
- Strata's README calls `--qsa-budget` a **total KV token budget** and recommends **4096**
  (not 2048) for real long-context use: 1024 blocks total = **956 remote + 64 local + 4 sink**.

This is the single most important semantic distinction:

| System | K unit | K value | Remote | Local | Sink | Tail |
|---|---|---:|---:|---:|---:|---|
| Official Qwen QSA | tokens | 2048 | 512 blocks (2048 tok) | 0 | 0 | 0–3 tok |
| Inkling v3 model card / Strata default | total tokens | 2048 | 444 blocks (1776 tok) | 64 blocks (256 tok) | 4 blocks (16 tok) | exact tail |
| Strata README recommendation | total tokens | 4096 | 956 blocks (3824 tok) | 64 blocks (256 tok) | 4 blocks (16 tok) | exact tail |
| Our engine default | **blocks** | `CHERRY_QSA_K=512` | 444 blocks | 64 blocks | 4 blocks | exact 1024-token window |

### 1.3 Training and the origin of the quality claim

Official Qwen QSA training (report §2.1.2):

1. **Dense distillation / warm-up:** teacher token-level distribution = sum of softmax attention
   over all teacher heads, L1-normalized; **max-pooled** to blocks; KL between the pooled
   teacher and `softmax(I_i)`. Indexer only, 1000 steps, 8×256K sequences (~2B tokens).
2. **Sparse training:** top-`K_B` blocks selected, expanded, plus tail; the backbone **and**
   indexer are jointly trained for 8000 steps, 96×256K sequences (~200B tokens), with KL only
   over the selected blocks (Eq. 20).

This joint Stage 2 is why official QSA can claim near-parity: the **backbone adapts** to the
sparse pattern. The report's quality evidence is:

- Stage-2 loss tracks full attention with an overall difference on the order of `1e-4`.
- RULER: full attention 99.84 / 99.81 / 97.65 / 90.08 at ≤128K / 128–256K / 256–512K /
  512K–1M; QSA 99.89 / 99.62 / 98.95 / 93.00.
- MRCR 128K: 97.14 full vs 95.98 QSA; 256K: 94.20 vs 93.00; 512K: 30.66 vs 40.53;
  1M: 20.71 vs 26.44.
- Short benchmarks: QSA matches or beats full attention on 7 of 8, average 76.8 vs 75.9.

**There is no top-1-agreement or KL-vs-dense claim in the QSA paper.** The `99.84/99.89`
numbers are RULER scores. The Inkling model card's quality table is `rem@444`, not top-1. The
`99.8 %` in the task prompt is therefore most plausibly a conflation of Qwen's RULER 99.84/99.89
with an indexer top-1 metric.

---

## 2. DSA / lightning indexer (lineage, for contrast)

DeepSeek-V3.2 report, Eq. 1:

```
I_{t,s} = Σ_{j=1}^{H^I} w_{t,j}^I * ReLU( q_{t,j}^I · k_s^I )
```

- `H^I = 64`, `d^I = 128`, `index_topk = 2048` (inference config).
- **Token-level** selection: top-2048 individual key-value entries per query. No 4-token
  blocks, no block tail rule.
- `w_{t,j}` is **query-dependent** (derived from `h_t`), unlike QSA's uniform sum and unlike the
  Inkling artifact's static per-head `w_head`.
- Training: dense warm-up (KL over all tokens), then sparse training with KL over the selected
  token set; 2048 selected tokens per query.

QSA is the block-compressed descendant: coarser selection unit (4 tokens), shared key head,
fewer query heads, no query-dependent head weights, block-level RoPE position, and a tail rule.
The Inkling artifact is a further variant: static `w_head`, NoPE, forced sink/local, and
post-hoc distillation.

---

## 3. Inkling-2-Mini v3 artifact

### 3.1 File and geometry

From the model card and `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §1:

- `inkling2-qsa-indexer-v3.bin`, 23,601,344 B, SHA-256
  `b1d68173617821a7ce4a110c3ce3a4335fdce331b8d217f1d17517302c2725f7`.
- QSAW v1 header: `n_full=8`, `n_embd=2304`, `h_idx=4`, `d_idx=128`, `blk_sz=4`,
  `rope_theta=0.0` (NoPE), full layers `vl = 5, 11, 17, 23, 29, 35, 41, 47`.
- Per indexer: `wq` f16 `[512, 2304]` row-major, `wk` f16 `[128, 2304]`, `q_norm_w` f32[128],
  `k_norm_w` f32[128], `w_head` f32[4] **post-softplus**.
- Distilled on 64×16,384-token sequences, remote-only block KL (sink/local excluded), sharpened
  auxiliary KL (`sharp_weight=0.30`), 100 epochs per layer, on an A100.
- The teacher is the **frozen dense** `Inkling-2-Mini-UD-Q4_K_M --kv-q8` model. There is no
  Stage-2 joint sparse training of the backbone.

### 3.2 Reference forward math (training script + Strata kernels)

From `tools/qsa/train_qsa_modal_v3.py` and `engine/src/inkling2/inkling2_kernels.cuh`
(`k_qsa_k_norm_rope`, `k_qsa_q_norm_rope`, `k_qsa_score_groups`, `k_qsa_select_topk`):

```
# key, once per completed 4-token block b:
xm      = 0.25 * (x[4b] + x[4b+1] + x[4b+2] + x[4b+3])       # hidden space, n_embd=2304
k_raw   = wk @ xm                                             # 128 dims
k_comp  = RMSNorm(k_raw; k_norm_w, eps=1e-6)                 # NoPE at theta=0
k_comp  = f16(k_comp)                                         # stored f16

# query, per token:
q_raw   = wq @ x                                              # 4×128
q_norm  = RMSNorm(q_raw; q_norm_w, eps=1e-6)                 # f32
q_norm  = NoPE(q_norm)                                        # identity at theta=0

# score, per query, per completed block:
score   = (1/sqrt(128)) * Σ_h w_head[h] * ReLU(q_norm[h] · k_comp)
w_head  = softplus(w_head_raw)                                # stored post-softplus
```

Selection:

- `n_valid_b = (pos + 1) // 4` (only blocks fully observed by the query).
- `sink_loc = (b < 4) | (b >= n_valid_b - 64)` forced to `1e6`.
- `remote_ok = causal & ~sink_loc`; remote-only KL during training.
- `TopK` over `K = 512` blocks with `sink_loc` winning via `1e6`.
- Deterministic 2-pass 8+8-bit histogram over the upper 16 bits of the non-negative float
  score; strictly-above threshold first, then ties, capped at `K`.

Reference attention (`k_attn_q8_gqa3_qsa_split` / `_qsa_pp_wmma`):

- Reads exactly `n_sel_blk = min(K_blocks, n_full_blk)` selected blocks (4 tokens each), then
  the `n_tail_tok` tokens of the incomplete block.
- **No separate local window.** The forced 64 local blocks are part of the selected 512.
- A core-attention sink logit is initialized (`has_sink`), separate from the forced sink blocks.

### 3.3 Published quality

Model card, `rem@444` (remote-only attention mass recall, sink+local excluded), per full layer:

| vl | rem@128 | rem@256 | rem@444 |
|---|---:|---:|---:|
| 5 | 38.18 % | 50.27 % | 61.89 % |
| 11 | 61.89 % | 74.00 % | 83.06 % |
| 17 | 55.75 % | 67.72 % | 77.46 % |
| 23 | 64.07 % | 75.69 % | 84.21 % |
| 29 | 55.95 % | 68.11 % | 77.86 % |
| 35 | 64.66 % | 76.00 % | 84.30 % |
| 41 | 55.49 % | 67.86 % | 77.85 % |
| 47 | 43.90 % | 57.00 % | 68.70 % |

This is the honest ceiling of the artifact at `budget=2048` total. A post-hoc indexer with
62–84 % remote recall cannot produce 99.8 % next-token top-1 agreement on arbitrary text,
regardless of how exact the Vulkan kernels are. The model card's "exact match" rows are
**single-needle NIAH probes**, not general top-1/KL.

---

## 4. Our Vulkan implementation

### 4.1 Flow

Per full-attention slot visit, for an armed decode/verify batch (`k.qsa`, `!pf`,
`k.n <= SPARSE_ROWS=8`):

1. `qsa_k` (KB/KBs): compute this pass's completed block keys from `nrm[1]` (the k_proj input
   norm) and the previous 16-row tail; store `kc` f16. `KT` appends the run's last 16 rows to
   the raw tail.
2. `qsa_q`: project `nrm[0]` (the q_proj input norm) with `wq`, store **raw** `qi` f32.
3. `qsa_score`: per row, per block, derive q's per-head RMS, fold it into `w_head`, apply
   ReLU + `1/sqrt(128)`, force sink/local to `1e6`, write `score`.
4. `qsa_sel`: 2-pass 8+8-bit histogram top-K over `[0, nblk_g)`, write `sel` block ids.
5. `attn_qsa` (nrow=1 or >4/mixed) or `qsa_union` + `attn_qsa_u` (2–4 same-sequence verify
   rows): gather selected blocks + the exact recent window, write attention partials.
6. `attn_qsa_merge`: fold partials with the sink logit, optional Hadamard, sigmoid gate.

Prefill (`pf`) runs dense attention; QSA is decode/verify-only. `qsa_k` still runs during
prefill so `kc` is seamless for the first decode.

### 4.2 Loader and layout (`src/qsa.rs`)

- Requires the **QSAT v2** transposed repack (`magic 0x51534154`, `ver=2`); rejects the
  published QSAW v1 and `rope_theta != 0` (`qsa.rs:82-95`). `engine/tools/qsa_transpose.py`
  transposes only `wk` to `[2304,128]`; `wq` stays row-major `[512,2304]`.
- Constants: `QSA_NFULL=8`, `QSA_NEMBD=2304`, `QSA_HIDX=4`, `QSA_DIDX=128`, `QSA_BLK=4`,
  `QSA_TAIL=16`, `QSA_LAYER_BYTES=2_950_160` (`qsa.rs:25-39`).
- Defaults: `kblk=512`, `local=64`, `sink=4` (`qsa.rs:161-163`). **These are blocks, not
  tokens**; the model-card/Strata `--qsa-budget` is tokens.
- `Qsa::new` rejects `kblk <= local+sink` (`qsa.rs:102`), so a budget must leave at least one
  remote slot.
- `w_head` is validated as `0 < v < 100` (post-softplus) (`qsa.rs:110-116`).

**Documentation bug:** the `qsa.rs:11` comment says `wq f16[2304 x 512]` and calls both
projections in-dim-major. The actual QSAT v2 layout is `wq [512,2304]` row-major and
`wk [2304,128]` in-dim-major, exactly as `qsa_q.comp` and `qsa_k.comp` read them and as
`qsa_transpose.py` writes them. No runtime effect; a maintenance trap.

### 4.3 `qsa_k.comp` — block keys

- Input `p.x = nrm[1]`, the **k_proj input norm** (`engine.rs:2982`, `:3009`). This matches the
  reference `run_qsa_indexer(..., r_ink, ...)`, which feeds the k_proj source.
- Per completed block `b`, four source rows `src[0..3]` are read either from the current
  batch's `x` (positions `>= pos0`) or from the 16-slot raw tail (older positions)
  (`qsa_k.comp:60-75`).
- Mean in hidden space first, then dot with `wk` (in-dim-major), then RMSNorm with `k_norm_w`
  and `eps=1e-6`, then store f16 (`qsa_k.comp:85-130`). No RoPE (NoPE).
- Three dispatch shapes: prefill KB (2 blocks/workgroup), decode KBs (8-way 2304-dot split
  into `kps` partials), decode KBf (sum 8 partials, RMS, pack f16), and KT (tail append).
  These are performance shapes; the math is identical.
- `act` requires `4b+3 <= pos_end` and `b >= pos0>>2`; blocks fully below the run start are
  never recomputed. This matches the reference's block-completion rule.

### 4.4 `qsa_q.comp` — query projection

- Input `p.x = nrm[0]`, the **q_proj input norm** (`engine.rs:3022`, `:3151`). Reference
  `run_qsa_indexer` feeds `r_inq`.
- `slot = 0..511` maps to `wq` row `slot`, row-major; 16 lanes per slot, each lane streams 8
  input dims with 16-byte f16x8 loads; 18 iterations cover 2304 dims; fold with 4 xor shuffles.
- Stores **raw** q f32 in `qi`. The per-head RMS and `q_norm_w` are applied in `qsa_score`.
  This is exact because `relu(c*x) = c*relu(x)` for `c > 0`: the RMS scale is uniform per
  (row, head), so it can be folded into `w_head`.
- `qsa_q` does **not** apply NoPE/RoPE because the artifact is NoPE. It would be wrong for an
  official Qwen QSA indexer with partial RoPE.

### 4.5 `qsa_score.comp` — block scores

- `nblk_g = min((pos+1)>>2, nblk)` (`qsa_score.comp:95`): only fully observed blocks are
  scored. This matches the reference `n_valid_b = (qp+1)//4`.
- Per row, the 512 raw q values are staged in shared memory; per-head squared sums are computed
  and reduced across the four waves; `wh_h *= rsqrt(sum(q_h^2)/128 + 1e-6)`
  (`qsa_score.comp:50-90`). This is the folded RMS.
- `q_norm_w` is applied per dim before the dot; `k_norm_w` was already applied in `qsa_k`.
- Score: `(wh0*max(d0,0) + wh1*max(d1,0) + wh2*max(d2,0) + wh3*max(d3,0)) / sqrt(128)`
  (`qsa_score.comp:130`). This is exactly the artifact formula.
- Sink/local: `if (b < sink || b + local >= nblk_g) sc = 1e6` (`qsa_score.comp:127-129`).
  This forces the first `sink` and last `local` **complete** blocks. The incomplete tail block
  is not scored; the attention window reads it exactly.
- Blocks at/past `nblk_g` are never scanned (ascending `b` early return), so they cannot
  contribute stale scores.

### 4.6 `qsa_sel.comp` — top-K

- `nblk_g <= K`: select every block `0..nblk_g-1`, pad `-1` (`qsa_sel.comp:49-51`). This is the
  dense/no-skip case; `attn_qsa` then reads all keys.
- Otherwise: two-pass 8+8-bit histogram over `key16(v) = floatBitsToUint(v) >> 16`
  (`qsa_sel.comp:37`). Non-negative float bits are order-isomorphic, so this is a monotone
  16-bit quantization of the score. Pass 1 finds the high byte of the K-th largest; pass 2 finds
  the low byte; pass 3 emits strictly above the 16-bit threshold; pass 4 fills ties at the
  threshold, ascending block id, capped at K (`qsa_sel.comp:59-200`).
- This is the **same algorithm as Strata's `k_qsa_select_topk`**, including the 16-bit
  truncation. Our version adds L-024d deterministic tie ordering (ascending) and L-021c
  tail-quad guards; the reference uses `atomicAdd`, so its tie order is nondeterministic.
- Scores are non-negative, and the forced `1e6` has key `0x4974`, inside 16 bits.

### 4.7 `attn_qsa.comp`, `qsa_union.comp`, `attn_qsa_u.comp`, `attn_qsa_merge.comp`

- `attn_qsa` reads:
  `n_sel = min(nblk_g, kstride)` selected blocks (4 keys each) **whose keys are below
  `kme`**, then the **exact window `[kme, pos]`**, where
  `kme = (pos+1 > 1024) ? (pos+1-1024) & ~31 : 0` (`attn_qsa.comp:75-78`).
  Selected keys at/past `kme` are skipped because the window reads them; each key is read
  exactly once.
- The window is **1024 tokens, always read**, independent of `local=64`. `attn_qsa.comp:36`
  defines `QW=1024`; it is the same `SP_WRECENT` window as the dense `attn3` masked path.
- `qsa_union` merges 2–4 same-sequence verify rows' selected block lists into ascending block
  ids with a 4-bit row mask; `attn_qsa_u` decodes each union K/V key once and applies it only to
  the rows whose mask includes it, using each row's own `kme` for causality
  (`attn_qsa_u.comp` phase 1). The per-row window pass remains exact.
- `attn_qsa_merge` folds the split partials with the dense-attention sink logit, optional
  inverse Hadamard, and sigmoid gate, exactly like `attn_merge`.

### 4.8 Engine gating

- QSA is opt-in (`--qsa` / `CHERRY_QSA`), mutually exclusive with `CHERRY_SPARSE`
  (`engine.rs:1527-1532`).
- `qsa_chain` requires an armed batch, `!pf`, and `k.n <= SPARSE_ROWS` (`engine.rs:2997`,
  `:3134-3142`). Prefill stays dense.
- `short_dense` skips the score/select/gather chain when `maxkeys.0 <= 4*kblk`
  (`engine.rs:4566-4568`); `qsa_k` still appends so the stream stays seamless.
- The QSA stream is armed only for contiguous runs starting at the per-slot frontier; any
  dense pass that appends disarms the slot until a reset/checkpoint restore
  (`engine.rs:4550-4625`). This is a correctness mechanism, not a quality knob.
- The KVarN/block-format gather gate is shared (`qsa_slot_ok` / `qsa_all_ok`); a slot the
  gather cannot decode disarms the whole batch rather than producing a partial `sel`
  (`engine.rs:478-482`, `:2985-2993`).

---

## 5. Detail-by-detail comparison

Legend: **match artifact** = faithful to the Inkling v3/Strata reference; **official diff** =
differs from official Qwen QSA but is intentional for this artifact.

| Detail | Official Qwen QSA | Inkling v3 / Strata reference | Our Vulkan | Verdict |
|---|---|---|---|---|
| Selection unit | 4-token block | 4-token block | 4-token block (`QSA_BLK=4`) | match |
| Indexer heads | 4 query, 1 shared key | 4 query, 1 shared key | 4 query (`h_idx=4`), 1 key (`wk` 128) | match |
| Head dim | 128 | 128 | 128 | match |
| q projection | `W_Q^h x_i` (paper; implementations may fuse q/k) | `wq[512,2304]` | `wq` row-major, `qsa_q` | match artifact; official fused layout is equivalent |
| k projection | `W_K x_i` (paper; implementations may fuse q/k) | `wk[128,2304]` | `wk` transposed `[2304,128]` | match |
| Input hidden | same `x_i` for q and k | q input norm for q, k input norm for k | `nrm[0]` for q, `nrm[1]` for k | match artifact; **official diff** (Inkling has separate q/k input norms) |
| Key compression | AvgPool projected keys, then RMSNorm | mean4 hidden, then `wk`, then RMSNorm | mean4 hidden, then `wk`, then RMSNorm | equivalent for linear no-bias `W_K`; match artifact |
| Key norm | RMSNorm, eps 1e-6 | `k_norm_w`, eps 1e-6 | same | match |
| Query norm | RMSNorm, `q_norm_w` | same | RMS folded into `w_head` in `qsa_score` | mathematically exact; match |
| Positional encoding | partial RoPE 64/128; q at token, k at block start | **NoPE** (`rope_theta=0`) | NoPE only; rejects `theta != 0` | match artifact; **official diff**; correct for Inkling (no text rope_theta) |
| Score | `(1/sqrt128) Σ_h ReLU(q·k)` (SGLang); paper omits scale | `(1/sqrt128) Σ_h w_head[h] ReLU(q·k)` | same | match artifact; **official diff** (`w_head`) |
| `w_head` | none | `softplus(raw)`, stored f32 | applied | match artifact |
| Block causal | `p_b+r-1 <= i` | `n_valid_b=(pos+1)//4` | `nblk_g=(pos+1)>>2` | match |
| Sink | none in indexer selection | 4 blocks forced `1e6` | same | match artifact; **official diff** |
| Local | none in indexer selection | 64 blocks forced `1e6` | same | match artifact; **official diff** |
| Budget unit | tokens | total tokens (`budget_tokens`) | **blocks** (`CHERRY_QSA_K`) | match value at 512; unit footgun |
| Remote blocks at K=512 | 512 (official) | 444 (512 total) | 444 (512 total) | match artifact |
| Budget recommendation | 2048 remote tok | Strata README: 4096 total (956 remote) | default 512 total | **quality-relevant default gap** |
| Tail | current incomplete block always added | same | exact 1024 window includes tail | match (superset) |
| Selection algorithm | exact TopK | 2-pass 8+8-bit histogram over 16-bit key, ties arbitrary | same, deterministic ascending ties | match algorithm; tie order differs |
| Prefill selection | per query | 16-query group, max over sampled queries | dense prefill (no QSA) | quality-positive; differs |
| Decode selection | per query | per query (T=1) | per row | match |
| Verify rows | MTP reuses top-k | per group / per row | union of per-row selections, per-row masks | quality-positive (superset of each row) |
| Attention read set | selected blocks + tail | selected blocks + tail only | selected blocks below 1024 window + 1024 window | **superset; differs** |
| Sink logit | core attention sink | core attention sink | `attn_qsa_merge` sink logit | match |
| KV precision | BF16/FP8, implementation-dependent | kc f16, q f32 | kc f16, q f32 | match artifact |
| Output attention | sparse GQA over original K/V | same | `attn_qsa` over original K/V | match |
| Prefill | QSA sparse prefill | QSA sparse prefill | dense prefill | quality-positive; speed worse |
| Decode-only gate | no | `p0 >= budget_tokens` skip | `short_dense` at `maxkeys <= 4*kblk` | equivalent intent |

---

## 6. Discrepancies that can move quality

Ordered by expected effect at 32K–128K. “Drop” means “can make our output worse than the
reference/official behavior”; “shift” means “changes the output but is not obviously worse.”

### 6.1 The 99.8 % / 0.02 KL target is not supported by the primary sources

This is not an implementation discrepancy, but it dominates the interpretation.

- Official Qwen QSA reports **RULER 99.89 at ≤128K**, loss tracking within ~1e-4 during Stage 2,
  and benchmark parity. It does **not** report top-1 logit agreement or KL vs dense.
- The Inkling v3 model card reports **rem@444 61.89–84.30 %** remote attention-mass recall.
  It does not report top-1 or KL.
- Our own engine's `top-1` is **next-token argmax agreement** (`tools/sparse_eval.py:40`), a
  different metric from block top-1 and from `rem@444`.
- Our logs:
  - 32K, K=512: top-1 **0.938** (15/16), KL mean 0.1154, median 0.062, p90 0.190
    (`bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §3 table).
  - 131K, K=256/512/1024: top-1 **1.000** (16/16), KL mean 0.0709/0.0817/0.0545,
    median 0.015/0.013/0.007 (same table).
  - 131K deploy probe (`deep131072 --prompt 8192`, K=512): KL mean 0.02535, median 0.01104,
    p90 0.06577, top-1 **0.875** (`LOG.md:1844`).
  - L-017b table on a different corpus: 32K and 131K top-1 **0.938**, KL mean 0.660/0.246
    (`LOG.md:1095-1099`).
- The `< 0.02` numbers we have are **medians**: 0.01104 at 131K/K=512 (deploy probe) and 0.007
  at 131K/K=1024 (16 steps). They are not means, and there is no `< 0.02` mean at 32K. The only
  `99.8` number is a RULER score. There is no run in the repo that reports “99.8 % top-1 and
  <0.02 mean KL” at both 32K and 128K.

**Conclusion:** do not use 99.8 % top-1 / <0.02 mean KL as a gate for this artifact. The
artifact's published recall makes that unattainable; 0.94–1.00 top-1 on small probes and
median KL ~0.01–0.06 is the realistic band.

### 6.2 Default budget: 444 remote blocks, not 512 (official) and not 956 (Strata recommended)

- Our `CHERRY_QSA_K=512` is **blocks**; it includes 4 sink + 64 local, so only **444 remote**
  blocks = 1776 tokens.
- Official QSA uses **512 remote blocks** = 2048 tokens (no sink/local).
- Strata's README recommends `--qsa-budget 4096` total = **956 remote blocks** = 3824 tokens,
  and its published benchmarks use that.
- The artifact's own `rem@444` table is the 444-remote case; `rem@128/256/444` rises steeply
  with budget (e.g. vl=5: 38.18 → 50.27 → 61.89 %). A larger budget should continue that trend.
- Our engine's own 131K sweep confirms it: K=256 → 512 → 1024 improves KL mean
  0.0709 → 0.0817 → 0.0545 and median 0.015 → 0.013 → 0.007 (the 512 mean is slightly worse
  than 256 on that corpus, but 1024 is clearly best; top-1 is 16/16 in all three).
- **Effect:** direct recall loss at 32K–128K. The cheapest quality lever is `CHERRY_QSA_K=1024`
  (4096 total, 956 remote), then `2048` if memory/attention cost allows. It is a configuration
  change, not a kernel change.

Caveat: K is in **blocks** in our engine. Do not pass Strata's token budgets directly. The
mapping is `CHERRY_QSA_K = budget_tokens / 4`.

### 6.3 Always-read 1024-token window vs reference selected-only

- Our `attn_qsa` always reads `[kme, pos]` with `QW=1024` (`attn_qsa.comp:36,75-78`), in
  addition to selected remote blocks below `kme`.
- The reference `k_attn_q8_gqa3_qsa_split` / `_qsa_pp_wmma` reads **selected blocks + tail
  only**. Its selected set contains 64 local blocks = 256 tokens; it has no 1024-token window.
- Consequences:
  - Our effective read set is ~444 remote + 1024 local + 4 sink + tail ≈ 2.8K tokens, not the
    nominal 2048. This invalidates direct comparison with the model card's `rem@444` and
    Strata's 2048/4096 budget numbers.
  - Quality-wise it is a **superset** of the reference read set, so it should not reduce
    information. It does change the softmax denominator and the distribution seen by a backbone
    that was **not** trained for sparse attention; whether that helps or hurts next-token
    agreement is an empirical question.
  - The extra local keys are all true dense keys within the relative-bias extent
    (`rel_extent=1024`), so they are not out-of-distribution positions; the model's dense
    attention would see them.
- **Effect:** shift, not a clear drop. A/B is needed: compile `QW=256` (or make it a constant
  id) and compare teacher-forced top-1/KL at 32K/128K against the current 1024. Until then, do
  not attribute a 32K regression to the indexer alone.

### 6.4 Official-vs-artifact math: `w_head`, NoPE, sink/local, K semantics

These are intentional for Inkling v3, but they mean our engine is **not** a drop-in official
Qwen QSA implementation:

- **`w_head`:** official QSA sums the four ReLU dots uniformly; the artifact multiplies by a
  learned `softplus` scalar per head. Ours applies `w_head`. Correct for the artifact, wrong
  for official Qwen weights.
- **NoPE vs partial RoPE:** official QSA applies partial RoPE to 64/128 dims (q at token, k at
  block start). Inkling's text config has no `rope_theta` and uses a 16-dim relative bias with
  extent 1024; the v3 artifact is NoPE. Ours is NoPE and **rejects `rope_theta != 0`**. Correct
  for Inkling, incompatible with official Qwen QSA indexers.
- **Sink/local:** official QSA has no forced sink/local blocks; the artifact forces 4+64. Ours
  forces 4+64. Correct for the artifact, not official.
- **K semantics:** official K is remote tokens; the artifact's K is total tokens including
  sink+local. Ours uses total blocks. Correct for the artifact, not official.
- **Head weights:** DSA has query-dependent `w_{t,j}`; QSA drops them; the artifact uses static
  `w_head`. Ours uses static. Correct for the artifact.

**Effect:** if the target is “official QSA behavior,” these are real mismatches. If the target
is the Inkling v3 artifact (the only weights we have), they are required.

### 6.5 Post-hoc distillation vs joint Stage 2 (the architectural ceiling)

Official Qwen QSA's near-parity comes from **Stage 2 joint sparse training**: the backbone is
trained for 8000 steps / ~200B tokens with the sparse pattern, so it learns to live with 2048
selected tokens. The Inkling v3 artifact is distilled **after** training, against the frozen
dense model's attention mass, with no backbone adaptation. The model card's 62–84 % remote
recall is the direct consequence.

**Effect:** this is the dominant reason a post-hoc indexer cannot reach official QSA's
benchmark parity, and it cannot be fixed by a Vulkan kernel change. The only routes are a
larger budget, a better distillation target (e.g. include the local window in the training
target), or fine-tuning the backbone for sparse attention.

### 6.6 `qsa_ctx < ctx` silently truncates the middle of the context

In `Engine::new` (`engine.rs:1541-1546`):

```rust
let want_qsa_ctx = target_ctx.map_or(QSA_MAX_CTX, |c| c.next_multiple_of(PAGE).min(QSA_MAX_CTX));
let qsa_ctx = if ram_kv { want_qsa_ctx } else { fit_pre.min(want_qsa_ctx / PAGE) * PAGE };
```

`qsa_ctx` is the block-key cache capacity. If VRAM fit shrinks it below the actual context:

- `qsa_score` / `qsa_sel` clamp `nblk_g` to `p.nblk` (`qsa_score.comp:95`,
  `qsa_sel.comp:46`), so blocks beyond `qsa_ctx` are **never scored or selected**.
- `attn_qsa` still reads the last 1024-token window. The middle
  `[qsa_ctx, pos-1024]` is dropped entirely.
- There is no warning beyond the boot line; the model silently loses remote context.

At the measured 131K/262K configs the boot line reports `262144 tok cache: 301 MiB`, so
`qsa_ctx = 262144` and this is not active. The engine also rejects `--ctx > QSA_MAX_CTX =
262144` when QSA is on (`engine.rs:1532`), so this is a within-cap risk, not a >262K risk.
**Action:** assert `qsa_ctx >= ctx` (or at least log a loud warning) and check the boot line
`qsa: ... N tok cache` against `--ctx`.

### 6.7 16-bit histogram / tie truncation

- Both the reference and our `qsa_sel` quantize the f32 score to its upper 16 bits
  (`key16 = floatBitsToUint(v) >> 16`). For non-negative floats this is order-preserving, but
  it has ~7 mantissa bits: scores within ~0.8 % relative are treated as ties.
- At 32K there are 8192 blocks; near the 512-block threshold many scores can be within 0.8 %.
  The tie order determines which blocks are selected. The reference uses `atomicAdd`
  (nondeterministic); ours uses deterministic ascending block id (L-024d), so the *set* can
  differ from a given reference run.
- The plan's offline check reports selection matching 441/444 mid blocks, with the rest at
  score ties. That is consistent with the algorithm, not a bug.
- **Effect:** small. It can flip a few borderline blocks, not 6 % of tokens. But it is a ceiling
  on “exact top-K” fidelity; an exact f32 selection would be a different algorithm.

### 6.8 Numeric-order differences (not drops)

- Reference prefill `k_qsa_mean4_f32_to_f16` rounds the 4-token mean to **f16** before the
  `wk` GEMM; our `qsa_k` keeps the mean **f32** and accumulates f32. Ours is more precise.
- Reference T>1 q projection converts the q input to **f16** and runs an f16 GEMM; our
  `qsa_q` uses f32 input with f16 weights and f32 accumulation. Ours is more precise.
- Reference q RMS is computed after the projection and stored f32; ours folds the RMS into
  `w_head`. Exact for positive scale, different rounding.
- Reference score reduction is 32 lanes × 4 dims; ours is 16 lanes × 8 dims. Different
  summation order, negligible.
- Reference top-K ties are atomic; ours deterministic. Quality-neutral; determinism is better
  for reproducibility.

**Effect:** none of these plausibly explains a 0.1 top-1 gap.

### 6.9 Documentation / layout drift

- `qsa.rs:11` claims `wq f16[2304 x 512]` in-dim-major. Actual QSAT v2: `wq [512,2304]`
  row-major, `wk [2304,128]` in-dim-major. The shaders and `qsa_transpose.py` agree with the
  actual layout; only the comment is wrong.
- `attn_qsa.comp:7-8` mentions a `kwin = max(kme, 4*nblk_g)` variable that the code does not
  use; the actual window starts at `kme` and the selected list is capped at `n_sel`. Comment
  drift only.

### 6.10 Quality-positive deviations

- **Prefill is dense.** Official/Strata run QSA sparse prefill; we run dense prefill and only
  use QSA for decode/verify. This is higher quality, slower prefill.
- **Per-row decode selection.** Strata's prefill groups 16 queries and uses the max score over
  sampled queries; our decode selection is per row. For spec verify, our `qsa_union` keeps a
  per-row 4-bit mask and per-row `kme`, so each row reads only its own selected blocks (plus
  its own exact window). This avoids the reference group's approximation and any cross-row
  causal leak.
- **All-selected replay is exact.** `CHERRY_QSA_K=512` with every block selected gives KL
  4.34e-9 and top-1 1.000 (`LOG.md:1846`); q8_0 gives KL 1.8e-5 and top-1 16/16
  (`LOG.md:1510`). The gather/merge path is bit-tight modulo summation order, so the apply
  machinery is not the quality problem.

---

## 7. What is verified faithful / ruled out as a quality bug

From the plan §2.1, the L-017/L-017b records, and the code inspection:

- `qi` (raw q) matches a numpy reference bit-exactly; `kc` blocks match to f16 quantization
  (≤0.0019); scores match to ≤2e-5.
- Sink/local forcing and the deterministic top-K match the reference; 441/444 mid blocks match,
  the rest at score ties.
- All-selected replay is KL 4.34e-9 / top-1 1.000 (or 1.8e-5 / 16/16 with q8_0), proving the
  attention apply, window/tail merge, sink logit, Hadamard and gate are correct.
- The old NaN scorer bug (`SQR[t >> 6 * 4]` precedence and `Q[e+256]` OOB) was fixed; it made
  every non-forced score NaN and dropped 32K top-1 to ~0.75. Current code computes the RMS
  correctly (`qsa_score.comp:50-90`).
- The `qsa_k` KBf per-lane `red[t>>6]` race was fixed to `subgroupAdd`.
- The `qsa_sel` tail-quad padding bug (keys > pos in `sel`, `-3.4e38`/NaN logits) was fixed by
  L-021c: guards on `bx/by/bz/bw`, invalid sentinel `VSC=0xFFFFFFFF`, and a real-score guard
  before `exp`.
- The `QSA_TAIL=16` rollback proof (`T > 2W-1` for W≤8) is sound; the tail is not poisoned by
  rejected drafts.
- QSA-off/dense paths are byte-identical; QSA cannot regress the dense default.

So the score-producing and attention-applying machinery is not where a 0.1 top-1 gap comes
from. The gap is the artifact's recall/budget, plus the deviations above.

---

## 8. Measured evidence (what the engine actually reports)

| Probe | Depth | K (blocks) | KL mean | KL med / p90 | top-1 | Source |
|---|---:|---:|---:|---|---:|---|
| plan §3, deep corpus | 32K | 512 | 0.1154 | 0.062 / 0.190 | 0.938 | `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §3 |
| plan §3, deep corpus | 131K | 256 | 0.0709 | 0.015 / 0.215 | 1.000 | same |
| plan §3, deep corpus | 131K | 512 | 0.0817 | 0.013 / 0.257 | 1.000 | same |
| plan §3, deep corpus | 131K | 1024 | 0.0545 | 0.007 / 0.159 | 1.000 | same |
| L-017b, rebuilt corpus | 32K | 512 | 0.660 | 0.147 / 0.857 | 0.938 | `LOG.md:1095` |
| L-017b, rebuilt corpus | 131K | 512 | 0.246 | 0.050 / 0.484 | 0.938 | `LOG.md:1098` |
| deploy probe, `deep131072 --prompt 8192` | 131K | 512 | 0.02535 | 0.01104 / 0.06577 | 0.875 | `LOG.md:1844` |
| all-selected replay | 512-token prompt | 512 | 4.34e-9 | — | 1.000 | `LOG.md:1846` |
| q8_0 all-selected | ~13.2K | 4096 | 1.8e-5 | — | 16/16 | `LOG.md:1510` |

Reading:

- The `top-1` metric is next-token argmax agreement, not block selection and not `rem@444`.
- Results are corpus- and sample-size-dependent: 16-step probes at 131K can hit 16/16 while a
  different 32K corpus is 15/16.
- `mean KL` is inflated by early/tail steps; median/p90 are the more stable picture.
- No row is 99.8 % / <0.02 mean.

---

## 9. Recommended checks (not run; read-only report)

If the goal is to maximize quality at 32K–128K within this artifact:

1. **Budget sweep.** Teacher-forced top-1/KL at 32K, 64K, 128K for
   `CHERRY_QSA_K = 512, 1024, 2048` with `local=64`, `sink=4`. Expect 131K to improve
   monotonically; the 32K K=512 point is the weakest in the current table. Use enough scored
   tokens (thousands, not 16) to make top-1 meaningful.
2. **Window A/B.** Compare the current `QW=1024` with `QW=256` (selected-only-equivalent) and
   `QW=0` (selected blocks + tail only). This isolates whether the extra local window helps or
   hurts at 32K/128K. It requires changing `attn_qsa.comp:36` / `attn_qsa_u.comp` `QW` (or
   making it a spec constant).
3. **`qsa_ctx` guard.** Add an assertion or loud warning when `qsa_ctx < ctx`; otherwise a
   tight-VRAM boot silently drops the middle of the context.
4. **Compare to the Strata reference** on identical dumped inputs: score rows, `sel` sets, and
   attention partials. The offline qi/kc/score checks are already strong; a full sel/attention
   diff at 32K/128K would close the loop.
5. **Do not chase 99.8 % top-1 / <0.02 mean KL** with this post-hoc artifact. If that target is
   mandatory, the options are a much larger budget, a distillation target that includes the
   local window, or backbone sparse fine-tuning — none of which is a Vulkan kernel fix.

---

## Appendix A — constants and formulas in our code

| Quantity | Value | Where |
|---|---|---|
| Block size | 4 | `qsa.rs:30` |
| Indexer heads / dim | 4 / 128 | `qsa.rs:26-29` |
| Full layers | 8 (`vl=5..47`) | `qsa.rs:27`, `qsa.rs:95` |
| Tail slots | 16 | `qsa.rs:35` |
| Per-layer bytes | 2,950,160 | `qsa.rs:37` |
| Default K/local/sink | 512 / 64 / 4 **blocks** | `qsa.rs:161-163` |
| `w_head` offset | 2,950,144 | `qsa.rs:39` |
| k norm offset | 2,949,632 | `qsa_k.comp` `KNOFF` |
| q norm offset | 2,949,120 | `qsa_score.comp` `QN_OFF` |
| Score | `(Σ_h w_head[h] max(q_h·k,0)) / sqrt(128)` | `qsa_score.comp:130` |
| Sink/local | `b < sink || b + local >= nblk_g → 1e6` | `qsa_score.comp:127` |
| Block causal | `nblk_g = min((pos+1)>>2, nblk)` | `qsa_score.comp:95`, `qsa_sel.comp:46` |
| Histogram key | `floatBitsToUint(v) >> 16` | `qsa_sel.comp:37` |
| Exact window | `QW = 1024`, `kme = (pos+1-1024)&~31` | `attn_qsa.comp:36,77` |
| Window + selected total | `4*n_sel + (pos+1-kme)` | `attn_qsa.comp:78` |
| Union entries cap | `4*K + 64` | `qsa_union.comp:20` |
| Union chunk | `UC = 32`, `NK = 128` keys | `qsa_union.comp`, `attn_qsa_u.comp` |
| Sink logit | `exp(-M)` in merge | `attn_qsa_merge.comp` |

## Appendix B — exact citations

- Qwen3.8-Next report: <https://arxiv.org/abs/2608.30320>, §2.1.2, Eq. 12–20. Key text:
  “With a token budget of K=2048 and a compression ratio of r=4, QSA selects up to 512 complete
  blocks for each query and additionally includes the tail tokens in the final incomplete
  block.”
- SGLang Qwen3.8-Flash-Next post: <https://www.lmsys.org/blog/2026-08-26-qwen-flash-next>.
  Key text: score formula with `1/sqrt(128)`, “keeps the best 512 blocks, expands them back to
  2048 logical token positions, and appends the zero-to-three tokens in the current incomplete
  block. The final sparse attention therefore sees at most 2051 positions.”
- DeepSeek-V3.2 report: <https://arxiv.org/abs/2512.02556>, §2.1, Eq. 1–4; “select 2048
  key-value tokens for each query token.”
- DeepSeek-V3.2-Exp inference config:
  <https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/raw/main/inference/config_671B_v3.2.json>
  (`index_n_heads=64`, `index_head_dim=128`, `index_topk=2048`).
- Inkling-2-Mini QSA Indexer v3:
  <https://huggingface.co/tamanekokoro/Inkling-2-Mini-QSA-Indexer> (geometry, QSAW layout,
  `rem@444` table, `--qsa-budget 4096 --qsa-local 256 --qsa-sink 16`).
- Strata reference:
  <https://github.com/Tamanekokko/Strata>, `README.md` (“Total KV token budget”, default 2048,
  recommended 4096), `tools/qsa/train_qsa_modal_v3.py`, `engine/src/inkling2/inkling2_kernels.cuh`
  (`k_qsa_k_norm_rope`, `k_qsa_q_norm_rope`, `k_qsa_score_groups`, `k_qsa_select_topk`,
  `k_attn_q8_gqa3_qsa_split`), `engine/src/inkling2/inkling2_engine.cu` (`run_qsa_indexer`,
  `K_blocks = budget_tokens/4`, `sink_blk/local_blk`, `p0 >= budget_tokens` decode-only gate).
- Inkling-2-Mini config:
  <https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/config.json> (text config has
  no `rope_theta`; `d_rel=16`, `rel_extent=1024`, `sliding_window_size=1024`).
- Local: `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §1–§3; `engine/LOG.md` L-017/L-017b and :1844;
  `kernel-kb/records/2026-11-28_qsa-depth-tail-exp-nan-fix_attempt01.md`;
  `kernel-kb/records/2026-11-28_qsa-spec2-short-bypass_attempt01.md`;
  `engine/src/qsa.rs`; `engine/shaders/qsa_*.comp`, `attn_qsa*.comp`; `engine/src/engine.rs`.
