# Stage 6 (`L-006`): Speculative Decoding — Stock `DSpark` (`6A`) & Research `2DSD` (`6B`)

## Context & Goal

In `bespoke-infer/cores/cherry-inkling2-vulkan`, implement, verify, and benchmark **Speculative Decoding (`L-006`)** for **Inkling 2 Mini** (`UD-IQ3_XXS`) on CHERRY (`AMD Radeon RX 6900 XT`, `gfx1030`, 16 GiB VRAM):

1. **Stage 6A — Stock Inkling-2 DSpark Drafter**:
   - Drafter file: `/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf` (384 MB, 54 tensors, `dflash` arch with `dspark.markov_rank = 256`).
   - Exact reference semantics: `llama_model_dflash::graph_inkling2` in `/mnt/off/build/llama-inkling2-pr32694` (commits `d7bf0425f` and `386b6a7d5`, `src/models/dflash.cpp`).
2. **Stage 6B — Research 2DSD DSpark Drafter**:
   - HuggingFace repo: `minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter` (`config.json`, `model.safetensors`, `mask_embedding.pt`).
   - Download into `/mnt/dura/models/inkling2/2dsd-drafter/`, inspect/convert/load into the drafter runner, and benchmark its acceptance rate and wall-clock tok/s head-to-head against Stock `DSpark` on base `Inkling-2-Mini`.

---

## Ground Rules & Hard Constraints

1. **Disk Space Safety**:
   - Never write multi-GB `.f32` logit dumps to `/tmp` or `/`. Always use `/mnt/off/bespoke/g2/` for temporary `.f32` dumps and delete them immediately after `cmp_logits.py`.
   - Store the downloaded 2DSD drafter files in `/mnt/dura/models/inkling2/2dsd-drafter/` (33 GiB free on `/mnt/dura`).
2. **Desktop VRAM Reserve**:
   - Maintain the 768 MiB desktop VRAM reserve (`CHERRY_RESERVE_MIB=768`).
   - Ensure the KV page pool sizes itself *after* drafter weights and drafter scratch/KV are allocated (or account for drafter VRAM in `Card::new` / `Engine::new` before sizing `npages`), so `npages >= 1024` (full 256k context at `k6v6`) is preserved or gracefully adjusted without exceeding the 768 MiB reserve.
   - Check `/sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used` during runs.
3. **Bespoke-Infer Rules (`CLAUDE.md`)**:
   - Every new kernel/optimization must have a self-test in `selftest.rs` (G1), pass G2 (`cmp_logits.py`), G3 (`multi-check`, `decode-check`), and G4 (`state-check`).
   - Speculative decoding must be **lossless**: greedy (`temp = 0`) and seeded sampling (`temp > 0`) with speculation enabled must produce the exact valid target distribution (for greedy, the **exact same token ID sequence** as `W = 0` non-speculative decoding!).
   - Gate speculation with a ledger toggle / CLI flag (`--draft <path>`, `--draft-max <W>`, or `CHERRY_NO_SPEC=1` to disable).
   - Record kernel/module attempts in `bespoke-infer/kernel-kb/records/2026-11-25_*.md`, update `bespoke-infer/kernel-kb/index.md` (and `deadends.md` if any variant is rejected), and append `L-006` to `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`.

---

## Part 1: Exact Mathematical & Architectural Specification of Stock `DSpark` (`Stage 6A`)

### 1.1 GGUF Tensors & Metadata (`/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf`)
- `general.architecture = "dflash"`
- `dflash.block_count = 3` (`il = 0, 1, 2`)
- `dflash.embedding_length = 2304`, `dflash.feed_forward_length = 9216`
- `dflash.attention.head_count = 24`, `dflash.attention.head_count_kv = 8`, `key_length = value_length = 128`
- `dflash.rope.freq_base = 1000000.0`, `dflash.rope.dimension_count = 128` (**NeoX half-split RoPE**: pairs `(d, d + 64)` for `d in 0..64`, `inv_freq[d] = 1.0 / (1e6 ** (2*d / 128.0))`)
- `dflash.attention.layer_norm_rms_epsilon = 1e-6`
- `dflash.attention.sliding_window = 1024` (in `dflash.cpp`: `n_swa = 1024 + 1 = 1025`, `sliding_window_pattern = [true, false, true]` — layers 0 and 2 are SWA, layer 1 is full attention)
- `dflash.block_size = 8`, `dflash.target_layers = [5, 23, 41, 48]`, `dflash.dspark.markov_rank = 256`
- `dflash.final_logit_softcapping = 30.0`, `vocab_size = 201024`, `vocab_size_unpadded = 200058`

**Global Tensors in `dspark-Inkling-2-Mini-Q8_0.gguf`**:
- `dspark_fuse.weight`: `F32 [4, 4]` (4 target taps × 4 mixture rows: rows `0, 1, 2` for draft layers `0..3`, row `3` for `f_rnn`)
- `dspark_norm.weight`: `F32 [2304]` (RMSNorm weight for row `3` -> `f_rnn`)
- `mask_embd.weight`: `F32 [2304]` (learned mask embedding for block slots `1..block`)
- `output_norm.weight`: `F32 [2304]` (final RMSNorm after draft layer 2)
- `markov_w1.weight`: `BF16 [256, 201024]` (`rank = 256` embedding per token ID `0..201024`; row `prev` is `256` BF16 values = `512` bytes)
- `joint_proj.weight`: `BF16 [5120, 768]` and `joint_proj.bias`: `F32 [768]` (`2*256 + 2*2304 = 5120 -> 3*256 = 768`)
- `dspark_hidden_out.weight`: `BF16 [256, 2304]` and `dspark_hidden_out.bias`: `F32 [2304]`

**Per-Layer Tensors (`blk.{0,1,2}.*`)**:
- `dflare_norm.weight`: `F32 [2304]` (RMSNorm weight for feature mixture `row = il`)
- `attn_k_ctx.weight`: `Q8_0 [2304, 1024]` (projects `context[il]` to context K)
- `attn_v_ctx.weight`: `Q8_0 [2304, 1024]` (projects `context[il]` to context V)
- `attn_k_ctx_norm.weight`: `F32 [128]` (per-head RMSNorm on context K before RoPE)
- `attn_norm.weight`: `F32 [2304]` (pre-attention RMSNorm on draft block hidden state)
- `attn_q.weight`: `Q8_0 [2304, 3072]`, `attn_k.weight`: `Q8_0 [2304, 1024]`, `attn_v.weight`: `Q8_0 [2304, 1024]`
- `attn_q_norm.weight`: `F32 [128]`, `attn_k_norm.weight`: `F32 [128]` (per-head RMSNorm on block Q and block K before RoPE)
- `attn_output.weight`: `Q8_0 [3072, 2304]`
- `ffn_norm.weight`: `F32 [2304]`
- `ffn_gate.weight`: `Q8_0 [2304, 9216]`, `ffn_up.weight`: `Q8_0 [2304, 9216]`, `ffn_down.weight`: `Q8_0 [9216, 2304]` (standard SwiGLU: `silu(gate) * up`, where `silu(x) = x * sigmoid(x)`)

### 1.2 Target Feature Taps (`target_layers = [5, 23, 41, 48]`)
Let's check carefully how `target_layers = [5, 23, 41, 48]` are indexed!
In `cherry-inkling2-vulkan`, the 48 slot visits run in chronological execution order:
1. Prelude (`visits(0, 6)`): `v.slot = 0, 1, 2, 3, 4, 5` (physical layers `0..5`).
2. Core Pass 1 (`visits(6, 18)`): `v.slot = 6..17` (physical layers `6..17`, pass 1).
3. Core Pass 2 (`visits(24, 36)`): `v.slot = 24..35` (physical layers `6..17`, pass 2).
4. Core Pass 3 (`visits(36, 48)`): `v.slot = 36..47` (physical layers `6..17`, pass 3).
5. Coda (`visits(18, 24)`): `v.slot = 18..23` (physical layers `18..23`).
6. Final output norm: `b.hn` (after final `mix` with `output_res_query.weight` and `output_norm.weight`).

Note the two possible conventions in `llama.cpp` vs `vLLM`:
- **Convention A (Chronological visit index `0..47`, plus `48 = b.hn`)**:
  - Visit `5` = start of prelude physical layer `5` (`v.slot == 5`, `ip == 5`, pass 1).
  - Visit `23` = start of 18thcore visit (`ip == 11`, pass 2, which has `v.slot == 29` in `slot_layer`!).
  - Visit `41` = start of 36thcore visit (`ip == 17`, pass 3, which has `v.slot == 47` in `slot_layer`!).
  - Visit `48` = `b.hn` (final normed hidden state after Coda layer 23 and `output_norm`).
  - Wait: look at why `[5, 23, 41, 48]` are spaced by `18, 18, 7`:
    - `5` is after 6 layers (end of Block 0 / Prelude, entering layer 5, which is the 6th layer `0..5`)!
    - `5 + 18 = 23` is 18 visits later (entering the last layer of Block 2 in Pass 2, or after 24 visits `0..23`)!
    - `23 + 18 = 41` is 18 visits later (entering the last layer of Block 2 in Pass 3, or after 42 visits `0..41`)!
    - `41 + 7 = 48` is after the 6 Coda visits (`42..47`) = final output norm (`48`)!
    - Look at `inkling2_reference.py:110-112` from 2DSD:
      `6 + 3 * 12 + 6 = 48 layer visits on Mini, visit ids 0-5, 6-17 / 18-29 / 30-41 and 42-47, with 48 standing for the final-norm output.`
      In that chronological visit numbering (`0..5` prelude, `6..17` pass 1, `18..29` pass 2, `30..41` pass 3, `42..47` coda, `48` final-norm):
      - Visit `5` is `(ip = 5, pass = 1)` (the full-attention layer at the end of prelude: `v.slot == 5`)!
      - Visit `23` is `18 + 5 = 23` -> `(ip = 11, pass = 2)` (the full-attention layer in the middle of pass 2: `v.slot == 29`)!
      - Visit `41` is `30 + 11 = 41` -> `(ip = 17, pass = 3)` (the full-attention layer at the end of pass 3: `v.slot == 47`)!
      - Visit `48` is the final-norm output `b.hn`!
- **Convention B (`llama.cpp` `il` index where Coda is `18..23` and Pass 3 is `36..47`)**:
  - In `llama.cpp` `inkling2-loop.cpp`, `il` is `0..5` (prelude), `6..17` (pass 1), `24..35` (pass 2), `36..47` (pass 3), `18..23` (coda).
  - Under Convention B, `il = 5` is `(ip = 5, pass = 1)`, `il = 23` is `(ip = 23, coda)`, `il = 41` is `(ip = 11, pass = 3)`.
- **How to be 100% certain between Convention A and Convention B**:
  - Notice that in Convention A, visits `5, 23, 41` are `(ip=5, pass=1)`, `(ip=11, pass=2)`, `(ip=17, pass=3)` — every 18th chronological layer visit (all three are full-attention block-boundary layers `5, 11, 17` across the 3 passes, plus `48` after coda layer 23)!
  - Even better: we can test **both** Convention A (`v.slot in [5, 29, 47]` + `b.hn`) and Convention B (`v.slot in [5, 23, 41]` + `b.hn`) on `/mnt/dura/models/inkling2/ref/short.tokens` in a quick diagnostic test and compare the drafter's greedy acceptance rate against the target model! The one that matches training will have a dramatically higher acceptance rate (e.g. ~60–80% vs ~20%), and we can also check `dspark_fuse.weight` (where tap 2 has weight `0.69–0.75`!).

### 1.3 Feature Mixture & Context KV Injection (`graph_inkling2` embd batch)
When the target model runs a forward pass over `n` rows and commits `n_commit` tokens (during prefill: all `n` prompt tokens; during decode/verify: the `keep` accepted tokens at positions `pos[0..keep]`):
1. For each committed token row `r` at sequence position `pos`:
   - We have the 4 target tap vectors `F[0..4]` (each `f32[2304]`):
     - `F[0]`, `F[1]`, `F[2]` are `b.x` captured at the **start** of the 3 target tap visits (before `attn_res_query` mix).
     - `F[3]` is `b.hn` (after final `output_res_query` mix + `output_norm`).
   - Precompute at load time the 4 softmaxed mixture rows `W_fuse[row][0..4] = softmax(dspark_fuse.weight[row, 0..4])` for `row in 0..4`.
   - For each draft layer `il in 0..3`:
     - `mixed[d] = sum_{t=0..3} W_fuse[il][t] * F[t][d]` for `d in 0..2304`.
     - `context = rmsnorm(mixed, blk.{il}.dflare_norm.weight, eps=1e-6)`.
     - Project context K and V:
       `k_ctx = blk.{il}.attn_k_ctx.weight * context` (`[2304 -> 1024]`, 8 heads × 128 dims)
       `v_ctx = blk.{il}.attn_v_ctx.weight * context` (`[2304 -> 1024]`, 8 heads × 128 dims)
     - Per-head RMSNorm on `k_ctx`:
       For each KV head `h in 0..8`, `k_ctx[h] = rmsnorm(k_ctx[h], blk.{il}.attn_k_ctx_norm.weight, eps=1e-6)` (`128` dims).
     - Apply NeoX RoPE at position `pos` (`freq_base = 1e6`, `hd = 128`) to each head of `k_ctx`:
       For `d in 0..64`:
       `theta = pos * (1e6 ** (-2.0 * d / 128.0))`
       `(x0, x1) = (k_ctx[h][d], k_ctx[h][d + 64])`
       `k_ctx[h][d]      = x0 * cos(theta) - x1 * sin(theta)`
       `k_ctx[h][d + 64] = x0 * sin(theta) + x1 * cos(theta)`
     - Write `(k_ctx, v_ctx)` into the draft KV cache for layer `il` at `pos`!
   - For the last committed token (at `pos_last`, which produced the newly sampled anchor token `id_last`):
     - Compute `row = 3`:
       `mixed3[d] = sum_{t=0..3} W_fuse[3][t] * F[t][d]`
       `f_rnn = rmsnorm(mixed3, dspark_norm.weight, eps=1e-6)` (`f32[2304]`)
     - Store `f_rnn` for this sequence slot (used by the RNN Markov head when drafting from `id_last` at `pos0 = pos_last + 1`).

### 1.4 Block Drafting (`graph_inkling2` token batch, `block = 8` or `1 + W`)
To draft up to `W` tokens (`1 <= W <= 7`, full block `B = 8` rows at positions `pos0, pos0 + 1, ..., pos0 + 7` where `pos0` is the position of the anchor token `id_last` just sampled from the target):
1. **Input Embeddings (`cur` of shape `[8, 2304]`)**:
   - Row `0` (at `pos0`):
     De-quantize `target.token_embd.weight[id_last]` (`[2304]`) and normalize with `target.token_embd_norm.weight` (`eps = 1e-6`):
     `cur[0] = rmsnorm(embed(id_last), target.token_embd_norm.weight, eps=1e-6)`.
   - Rows `1..8` (at `pos0 + 1 .. pos0 + 7`):
     Copy `mask_embd.weight` (`f32[2304]`) directly into `cur[1..8]` (note: `mask_embd.weight` is **not** passed through `token_embd_norm`; see `dflash.cpp:427-433`).
2. **3 Dense Transformer Layers (`il = 0, 1, 2`)**:
   For each layer `il in 0..3` over the 8 block rows (`i in 0..8`, at positions `pos = pos0 + i`):
   - `residual = cur`
   - `xn = rmsnorm(cur, blk.{il}.attn_norm.weight, eps=1e-6)` (`[8, 2304]`)
   - Project Q, K, V for the 8 block rows:
     `q = blk.{il}.attn_q.weight * xn` (`[8, 3072]`, 24 heads × 128 dims)
     `k = blk.{il}.attn_k.weight * xn` (`[8, 1024]`, 8 heads × 128 dims)
     `v = blk.{il}.attn_v.weight * xn` (`[8, 1024]`, 8 heads × 128 dims)
   - Per-head RMSNorm + NeoX RoPE (`freq_base = 1e6`) at `pos0 + i`:
     - For each query head `h in 0..24`: `q[i, h] = rope_neox(rmsnorm(q[i, h], blk.{il}.attn_q_norm.weight, 1e-6), pos0 + i)`
     - For each KV head `g in 0..8`: `k[i, g] = rope_neox(rmsnorm(k[i, g], blk.{il}.attn_k_norm.weight, 1e-6), pos0 + i)`
   - **Non-Causal Block + Context Attention** (`scale = 1.0 / sqrt(128.0)`):
     - Every query row `i in 0..8` (head `h`, KV head `g = h / 3`) attends over:
       1. **Committed Context KV** in layer `il`'s draft KV cache at positions `kpos in lo .. pos0`, where:
          - For SWA layers (`il == 0` or `il == 2`, `n_swa = 1025`): `lo = pos0.saturating_sub(1024)` (since `block_uniform = true` in `dflash.cpp:435` and `n_swa = 1024 + 1`, the anchor at `pos0` plus the `1024` committed positions before `pos0` are in the window!).
          - For full-attention layer (`il == 1`): `lo = 0 .. pos0`.
       2. **All 8 In-Block KV rows** `k[j, g], v[j, g]` for `j in 0..8` (**bidirectional / non-causal** within the 8-token block!).
       - Note: The 8 in-block `k, v` rows are **never** committed to the persistent draft KV cache (only target feature context KV is committed to the draft KV cache!).
   - Output projection + residual:
     `cur = residual + blk.{il}.attn_output.weight * att` (`[8, 2304]`)
   - FFN (dense SwiGLU, `2304 -> 9216 -> 2304`):
     `residual = cur`
     `fn = rmsnorm(cur, blk.{il}.ffn_norm.weight, eps=1e-6)`
     `gate = blk.{il}.ffn_gate.weight * fn` (`[8, 9216]`)
     `up   = blk.{il}.ffn_up.weight * fn` (`[8, 9216]`)
     `act  = silu(gate) * up` (`[8, 9216]`)
     `cur  = residual + blk.{il}.ffn_down.weight * act` (`[8, 2304]`)
3. **Final Draft Norm**:
   - `cur = rmsnorm(cur, dspark.output_norm.weight, eps=1e-6)` (`[8, 2304]`).
4. **Recurrent RNN Markov Head (`i = 1..=W`, where `W <= 7`) & Linearity Optimization**:
   - Let `state = zeros(256)` (`f32[256]`), `prev = id_last`, and `context = f_rnn` (`f32[2304]` from `pos0 - 1`).
   - For `i = 1..=W`:
     - Look up `w1_prev = markov_w1.weight[:, prev]` (`f32[256]`, converted from BF16 row `prev`).
     - Form `joint_in = concat(state [256], w1_prev [256], cur[i] [2304], context [2304])` (`f32[5120]`).
     - Compute `joint = joint_proj.weight * joint_in + joint_proj.bias` (`f32[768]`).
     - Split `joint` into 3 chunks of 256:
       - `gate = sigmoid(joint[0..256])`
       - `cand = tanh(joint[256..512])`
       - `latent = tanh(joint[512..768])`
     - Update recurrent state:
       `state = cand + gate * (state - cand)`
     - Compute hidden correction:
       `correction = dspark_hidden_out.weight * latent + dspark_hidden_out.bias` (`f32[2304]`).
     - **Linearity Optimization for `target.output.weight`**:
       In `dflash.cpp:486-490`, `base_i = target.output.weight * cur[i]`, `bias = target.output.weight * correction`, and `col = softcap(base_i + bias, 30.0)`.
       By linearity of matrix multiplication:
       $$W_{\text{out}} \cdot \text{cur}[i] + W_{\text{out}} \cdot \text{correction} = W_{\text{out}} \cdot (\text{cur}[i] + \text{correction})$$
       Therefore, instead of running the 316 MB `target.output.weight` (`[2304 -> 201024]`) 8 times for `base` plus `W` times for `bias` (`8 + W` mat-vecs = 3.5–4.7 GB of weight reads!), we simply form:
       $$h_{\text{corr}}[i] = \text{cur}[i] + \text{correction} \quad (\text{f32}[2304])$$
       and run `target.output.weight * h_corr[i]` with fused `softcap(30.0)` + `topk.comp` (or argmax) **once** per draft step `i = 1..=W` (`W` mat-vecs total)!
       (Verify in selftest that `W_out * (cur[i] + correction)` matches `W_out * cur[i] + W_out * correction` to within F32 rounding `< 1e-5` and 100% top-1 agreement!)
     - Select `prev = argmax(col[0..200058])` (ties broken by lowest token ID, which `topk.comp` stage 1 `cands[0].0` already guarantees!) and append `prev` to `draft_tokens`.
     - (For probabilistic drafting or rejection sampling: `DSpark` in `llama.cpp` uses greedy draft conditioning `q(d) = 1` by default, or temperature sampling from `col`; when greedy drafting is used with target `temp == 0`, target verification accepts `d_j` iff `target_argmax[j] == d_j`; when target `temp > 0` and greedy draft `q` is a point mass `[(d_j, 1.0)]`, `bespoke_serve::sampler::spec_accept(&pd, &[(d_j, 1.0)], d_j, u, ur)` is provably exact and already tested in `sdk/sample/src/lib.rs:360`!)

---

## Part 2: Target Verification (`1 + W` Tokens) & Fast State Rollback

### 2.1 How `1 + W` Target Verification Works
At the start of a speculative decode step for sequence `s` (resident slot `res`):
- Sequence `s` has `pos0` tokens already committed in the target KV cache (`0..pos0`).
- We have the newly sampled token `tok0 = id_last` (which belongs at position `pos0`), and the drafter's `f_rnn` from `pos0 - 1` (and draft context KV committed for `0..pos0`).
- **Step 1 (Draft)**:
  Run the drafter with anchor `tok0` at `pos0` to produce `W` draft tokens `[d_1, d_2, ..., d_W]` at positions `[pos0 + 1, ..., pos0 + W]`.
- **Step 2 (Target Verify `1 + W` rows in one microbatch)**:
  Run the target `Engine` on a `Batch` of `1 + W` rows for resident slot `res`:
  `rows = [(res, pos0, tok0), (res, pos0 + 1, d_1), ..., (res, pos0 + W, d_W)]`, `outs = [0, 1, ..., W]`.
  - Target outputs `1 + W` candidate lists (or logit rows) `L[0..=W]` AND captures the target feature taps `F[0..4]` for all `1 + W` rows!
- **Step 3 (Accept / Reject Prefix)**:
  - Row `0` (at `pos0`, input `tok0`) predicts the distribution for position `pos0 + 1`.
  - For `j = 0..W`:
    - Compare target's draw/argmax at row `j` against `d_{j+1}` (using `spec_accept` for `temp > 0` or `pick == d_{j+1}` for greedy).
    - If accepted (`keep` increments, up to `1 + W`), emit `d_{j+1}` (unless it's a stop token or hits `max_tokens`).
    - If rejected at `j`, the target's residual draw (or greedy pick) at row `j` gives the **bonus / replacement token** `tok_next` at position `pos0 + 1 + j`! Stop checking further `j`.
  - If all `W` drafts were accepted (`keep == 1 + W`), sample the **bonus token** `tok_next` from row `W` (`L[W]`) at position `pos0 + 1 + W`!
  - Thus, every speculative round commits `keep` tokens (`1 <= keep <= 1 + W`) into the target KV cache at positions `pos0 .. pos0 + keep`, and produces `tok_next` (the new pending anchor token at `pos0 + keep`)!
- **Step 4 (Commit Target Feature Taps to Drafter)**:
  - Only the first `keep` rows (`0..keep`, at positions `pos0 .. pos0 + keep`) of the target's feature taps `F[0..4]` were accepted!
  - Run the drafter's **Context KV Injection** on those `keep` rows (`pos0 .. pos0 + keep`), updating the drafter's KV cache for `pos0 .. pos0 + keep` and updating `f_rnn` from row `keep - 1` (at `pos0 + keep - 1`)!

### 2.2 Critical Detail: Target State Rollback on Draft Rejection (`keep < 1 + W`)
Wait: when the target runs `1 + W` rows (`pos0 .. pos0 + W`), what target state is mutated by the rejected rows `keep .. 1 + W`?
Let's check every persistent buffer in `Card`:
1. **Full-attention KV pages (`c.pool`)**:
   - `kv_commit` wrote positions `pos0 + keep .. pos0 + W` into `c.pool`.
   - On the next step, the sequence's length is `pos0 + keep`, so future attention queries only read keys `< base` and future `kv_commit` simply overwrites `pos0 + keep ..`! No rollback needed for `c.pool` (just don't advance `seq.tokens` past `pos0 + keep`).
2. **SWA KV rings (`c.rings`)**:
   - `kv_commit` wrote positions `pos0 + keep .. pos0 + W` into `idx = pos % RING`.
   - Since `RING = 1056` and `window = 1024` (`1 + W <= 8 <= 32 = RING - window`), positions `pos0 + keep .. pos0 + W` do **not** overwrite any live window entry `[pos0 + keep - 1024 .. pos0 + keep)`, and on the next step `pos0 + keep ..` will be overwritten before they are ever read!
3. **Short-Convolution State (`c.conv`, 48 slots × 3 taps × `CONV_C = 6656` floats = `3.83 MiB` per resident slot)**:
   - **LOOK AT `conv.comp`!**
   - In `conv.comp`, `commit(r0, seq, ns, c)` updates `c.conv` with the last 3 inputs ending at `r0 + ns - 1` (i.e. after all `ns = 1 + W` rows, including the rejected draft tokens)!
   - If `keep < 1 + W`, `c.conv` would contain the conv history from the **rejected** tokens `pos0 + keep .. pos0 + W`, which would corrupt the next step!
   - **How to handle `c.conv` cleanly and at near-zero cost**:
     - **Option 1 (Fast Device-to-Device Conv Snapshot before Verify, or Selective Restore)**:
       One resident slot's conv state across all 48 slots is only `48 * 3 * 6656 * 4 = 3,833,856` bytes (`3.66 MiB`)!
       Wait: copying `3.66 MiB` in VRAM at `500 GB/s` takes only **`7 microseconds` (`0.007 ms`)**!
       Or even better: if `c.conv` is backed up before the verify step, wait — if `keep > 1` (say `keep = 3` out of `1 + W = 5`), restoring the pre-verify conv snapshot would restore the conv state at `pos0`, NOT at `pos0 + keep`!
     - **Aha! Caught that!** Look at why:
       During the verify batch of `ns = 1 + W` rows (`r = 0 .. 1 + W`), `conv.comp` computes `xin(r0 + j, c)` for every row `j in 0 .. 1 + W`!
       And what should the conv state be after `keep` rows (`0 .. keep`) are accepted?
       It should be the 3 taps ending at `j = keep - 1`:
       For `k in 0..3`: `j = int(keep) - 3 + int(k)`: if `j >= 0`, it is `xin(r0 + j, c)` from the verify batch; if `j < 0`, it is `past(seq, 3 + j, c)` from before the verify batch!
     - **Look how clean that is**:
       If `conv.comp` saves all `1 + W` rows' conv inputs (or saves the 3 pre-batch taps `past[0..3]` + the batch's `xin[0..ns]` into a tiny per-slot verify history buffer `conv_hist` of size `48 * (3 + 8) * 6656 * 4 = 14.0 MiB` in VRAM during the verify pass), then:
       - If `keep == ns` (all `W` drafts accepted): `c.conv` is **already** at `ns`, 0 work needed!
       - If `keep < ns`: a tiny 1-dispatch kernel `conv_rewind.comp` (or `conv.comp` mode 3) copies the 3 taps `[keep .. keep + 3]` from `conv_hist` (`past[0..3]` concatenated with `xin[0..ns]`) into `c.conv` for all 48 slots in **`< 10 microseconds`**!
       - Let's double check this!
         Suppose `conv_hist` holds `[48 slots][11][CONV_C]` floats (`14.05 MiB` total in `scratch`):
         - Before overwriting `c.conv` in `conv.comp` (mode 2, when `ns <= 8` and speculation is active), `conv.comp` writes `hist[0..3] = past(0..3)` and `hist[3 + j] = xin(r0 + j)` for `j in 0..ns`!
         - Then `commit` writes `c.conv` for `ns` as usual.
         - After the verify batch finishes and the CPU determines `keep` (`1 <= keep <= ns`):
           - If `keep == ns`: `c.conv` is already exact!
           - If `keep < ns`: `conv_rewind` copies `hist[keep + k]` (`k = 0, 1, 2`) into `c.conv[k]` (`3.66 MiB` copy in VRAM = **7 µs**)!
       - Verify this mathematically:
         - At `keep = 1`: `hist[1 + 0..3] = [past[1], past[2], xin[0]]`.
         - At `keep = 2`: `hist[2 + 0..3] = [past[2], xin[0], xin[1]]`.
         - At `keep = 3`: `hist[3 + 0..3] = [xin[0], xin[1], xin[2]]`.
         - At `keep = m`: `hist[m + 0..3] = [xin[m-3], xin[m-2], xin[m-1]]`.
         It is **100% bit-exact** for any `keep in 1..=ns` and takes **0 µs when all drafts are accepted** and **7 µs on partial acceptance**, with zero recomputation!

### 2.3 Target Performance Optimization for `1 + W` Verify Batches (`2..=8` rows of 1 sequence)
Look at `Engine::run_cb` (`engine.rs:1722`) and `K::pf` (`engine.rs:527`):
Currently:
`let multi = batch.rows.windows(2).any(|w| w[0].0 == w[1].0) && std::env::var("AUX_NO_MULTI_PF").is_err();`
Because `multi = true` when 1 sequence has `2..=8` rows, `K::pf()` returns `true`!
Wait: what happens when `K::pf()` is `true` for a verify batch of `n = 4` or `n = 5` rows?
- Every projection and every MoE expert runs `gemm2` (the prefill GEMM with 64-token tiles `TN = 64`), where a 4-row batch leaves `60/64 = 93.75%` of every GEMM tile empty, AND disables `ctrl_post` and `batch_norm`!
- Why was `multi` added on `aux1` (dual RX 580 Polaris)? Because on `aux1` (`LOG L-019`), two interleaved microbatches across two Polaris cards had a race.
- On CHERRY (single RX 6900 XT, `NMB = 1`), let's check how fast a `1 + W` batch (`n = 2, 3, 4, 5, 8` rows of sequence 0) runs with:
  1. `multi = true` (prefill `gemm2` kernels), vs
  2. `AUX_NO_MULTI_PF=1` (decode kernels `mmv` / `mmv3` / `attn3` / `ctrl_post` / `batch_norm`), vs
  3. `AUX_NO_MULTI_PF=1` + `mmv7` / `mmv7_moe` (batched decode mat-vecs where each weight row is decoded once for all `1 + W` verify rows!).
- **Crucial Bug Discovery in `mmv7.comp` on RDNA2 (`wave32`)**:
  Look at `engine/shaders/mmv7.comp` lines `12, 107, 124, 131`:
  - `mmv7.comp` hardcodes `uint lane = t & 63u, wave = t >> 6;` (assuming 64 threads per subgroup) and then uses `subgroupShuffleXor(a, 4u/2u/1u)`!
  - Wait: on RDNA2 (`gfx1030`), `gpu.rs:206` sets `wave64 = false` (RDNA2 is `wave32`, `gl_SubgroupSize = 32`)!
  - In `mmv6.comp`, why did `mmv6` work on RDNA2? Let's check how `mmv6.comp` computes `lane` and `wave`, and why `mmv7.comp` had issues in `L-020/L-021`!
  - Also look at `mmv7.comp:145`:
    `for (uint idx = t; idx < NB * 64u; idx += WGS)`
    When `WAVES = 1` (`WGS = 64`) or `WAVES = 2` (`WGS = 128`), `dq16_tables(p.tabs, t, WGS)` is called at line 135 **before** the `for (uint c = 0..)` loop, relying on the `barrier()` at line 143.
    AND in `MOE != 0` mode (`mmv7_moe`), look at `engine.rs:1285`:
    `k.moe_route_dec(rec, (2 * hp.ff).div_ceil(32) as u32, MOE7_ROWS)?;`
    In `moe_route_dec`, `row_tiles = (2 * 1152) / 32 = 72`, and `row_tiles2` (last push constant of `moe_route_dec` at `engine.rs:686`) is ALSO passed as `row_tiles` (`72`), even though `ffn_down_exps` has `D = 2304` rows (`2304 / 32 = 72` — happens to be equal because `2 * 1152 == 2304`), whereas `mmv7_moe` launches `WAVES = 4` (`4 * 8 = 32` rows per workgroup)!
    Wait: why did `mmv7_moe` fail in `L-020`?
    Look at `moe_route.comp:17`:
    `for (uint i = t; i < np; i += 1024u) atomicAdd(cnt[U32(p.ids).v[i]], 1u);`
    `U32(p.ids)` is NON-coherent (`U32` instead of `GU32`) in `moe_route.comp`! When `router.comp` just wrote `p.ids` in the previous dispatch, `moe_route.comp` reads `U32(p.ids)` through the scalar/L1 cache without `coherent` (`GU32`)!
    Look at `common.glsl:19-22`:
    `// Data written by an earlier dispatch of the same submission and read with a workgroup-uniform index (routing ids, weights, work items): coherent, so ACO emits vector glc loads instead of scalar loads, which can hit stale scalar-cache lines across dispatches (pipelined decode read old routing: wrong logits, intermittently).`
    In `moe_route.comp`, `p.ids`, `p.items`, `p.items2`, `p.list` were declared as `U32` instead of `GU32`!
  - Let's test `AUX_NO_MULTI_PF=1` (and check if fixing `GU32` in `moe_route.comp` + testing `mmv7` / `mmv7_moe` on CHERRY makes `n = 2..8` verify batches both 100% deterministic and much faster than `gemm2`!).
  - Regardless, even before touching `mmv7`, test the verify batch (`n = 2..=8` rows of 1 sequence) with `multi = true` vs `multi = false`, verify G3/G2 exactness, and use the fastest bit-exact / G2-passing path for `1 + W` verification!

---

## Part 3: Stage 6B — Research 2DSD Drafter (`minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter`)

### 3.1 Architecture of the 2DSD Drafter
From `config.json` and `model.safetensors` of `minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter`:
- **Backbone**: 5-layer `DFlashDraftModel` (`qwen3` full-attention layers `0..4`, `hidden_size = 2304`, `intermediate_size = 9216`, `num_attention_heads = 24`, `num_key_value_heads = 8`, `head_dim = 128`, `rms_norm_eps = 1e-6`, `rope_theta = 1e6`, `block_size = 8`, non-causal).
- **Target Feature Taps (`target_layer_ids = [2, 31, 36, 41, 46]`, `feature_layers_per_loop = [2, 7, 12, 17, 22]`)**:
  - At final loop `R = 3` (1D speculative decoding on the full 48-visit forward pass):
    The 5 feature taps are the hidden states (`b.x`) entering:
    1. Prelude physical layer `2` (`v.slot == 2`, chronological visit `2`)
    2. Core pass 3 physical layer `7` (`v.slot == 37`, chronological visit `31`)
    3. Core pass 3 physical layer `12` (`v.slot == 42`, chronological visit `36`)
    4. Core pass 3 physical layer `17` (`v.slot == 47`, chronological visit `41`)
    5. Coda physical layer `22` (`v.slot == 22`, chronological visit `46`)
- **Feature Fusion (`fc.weight` + `hidden_norm.weight`)**:
  - Concatenates the 5 tapped vectors `[F_0, F_1, F_2, F_3, F_4]` into `ctx_raw` of width `5 * 2304 = 11520`.
  - Projects `ctx = rmsnorm(fc.weight * ctx_raw, hidden_norm.weight, eps=1e-6)` (`[11520 -> 2304]`).
  - Unlike stock `DSpark` (which has separate `attn_k_ctx / attn_v_ctx` per layer), 2DSD uses standard `Qwen3DFlashDecoderLayer` where each layer `il in 0..5` projects context K/V using its own `layers.{il}.self_attn.k_proj.weight` (`[2304 -> 1024]`) and `v_proj.weight` (`[2304 -> 1024]`), applies `k_norm.weight` (`[128]`) and NeoX RoPE (`theta = 1e6`) at `pos`, and caches `(k_ctx, v_ctx)` in layer `il`'s full-attention draft KV cache!
- **Query Block Forward (`8` rows: anchor at `0`, `mask_embedding.pt` at `1..7`)**:
  - Row `0`: `rmsnorm(target.token_embd[id_last], target.token_embd_norm, 1e-6)`.
  - Rows `1..7`: `mask_embedding.pt` (`embedding` tensor of shape `[2304]` BF16).
  - Runs through `layers.0..4` (`input_layernorm` -> `q_proj, k_proj, v_proj` -> `q_norm, k_norm` + NeoX RoPE -> non-causal attention over `[committed_ctx_KV(0..pos0), block_KV(pos0..pos0+8)]` -> `o_proj` + residual -> `post_attention_layernorm` -> SwiGLU `gate_proj, up_proj, down_proj` + residual) -> final `norm.weight` (`[2304]`).
- **Vanilla Markov Head (`markov_head_type = "vanilla"`, `markov_rank = 256`) + Confidence Head**:
  - `markov_head.markov_w1.weight`: `BF16 [200058, 256]`
  - `markov_head.markov_w2.weight`: `BF16 [200058, 256]`
  - `confidence_head.proj.weight`: `BF16 [1, 2560]` (`2304 + 256`), `confidence_head.proj.bias`: `BF16 [1]`
  - For slot `i = 1..=W` (with `prev` starting at `id_last`):
    - `emb = markov_w1[prev]` (`[256]`)
    - `base_i = target.output.weight * hidden[i]` (`[200058]`, raw un-softcapped logits)
    - `bias_i = markov_w2 * emb` (`[200058]`)
    - `logits_i = softcap(base_i + bias_i, 30.0)`
    - `conf_i = sigmoid(dot(confidence_head.proj.weight, concat(hidden[i], emb)) + confidence_head.proj.bias)`
    - `prev = argmax(logits_i)`
    - Optional confidence threshold `p_min`: if `conf_i < p_min`, stop drafting further slots early so the target verify batch only runs high-confidence tokens!

### 3.2 Evaluating Stage 6B vs Stage 6A
- Note that `minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter` was trained on `thinkingmachines/TML-d24-varloop-research` (the variable-loop research cousin of `Inkling-2-Mini`), whereas our target model is `thinkingmachines/Inkling-2-Mini` (`UD-IQ3_XXS`).
- Download `minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter` to `/mnt/dura/models/inkling2/2dsd-drafter/`.
- Write a clean conversion script (or direct loader) to convert `2dsd-drafter` into a GGUF `/mnt/dura/models/inkling2/2dsd-Inkling-2-Mini-Q8_0.gguf` (or load its safetensors directly) and run a head-to-head acceptance rate benchmark on `short.tokens`, `long.tokens`, and coding/math prompts against Stock `dspark-Inkling-2-Mini-Q8_0.gguf`!
- Keep whichever drafter (or both via `--draft <path>`) achieves the higher net wall-clock tok/s on `Inkling-2-Mini`, and document the exact comparison table in `engine/LOG.md` (`L-006`).

---

## Part 4: Step-by-Step Implementation & Verification Plan

### Step 1: Reference Check & Tap Convention Verification (Stock `DSpark`)
1. Implement ` engine/src/dspark.rs` (or `draft.rs`) and necessary GPU kernels to load `/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf`.
2. Reuse existing Vulkan kernels wherever possible (`mmv`/`mmv6`/`gemm2` for Q8_0 / BF16 / F32 mat-vecs, `rmsnorm`, `ew`, `topk`) and add small focused shaders only where needed:
   - `dspark_mix.comp` (or fused 4-tap linear combination + `rmsnorm` for the 4 rows of `dspark_fuse.weight`, or `head_rmsnorm_rope.comp` for per-head 128-dim RMSNorm + NeoX RoPE `theta = 1e6`).
   - `dspark_attn.comp`: non-causal attention for the 8-row draft block attending over `[context_KV(lo..pos0), block_KV(0..8)]` (8 KV heads, 24 Q heads, GQA 3:1, `hd = 128`, `scale = 1/sqrt(128)`, no relative bias, standard softmax).
   - `dspark_rnn.comp` (or host/GPU hybrid): note that in the RNN Markov head, `markov_w1[prev]` is a single 256-dim row lookup, `joint_proj` is `[5120 -> 768]` BF16 (`7.8 MB`), and `dspark_hidden_out` is `[256 -> 2304]` BF16 (`1.18 MB`), followed by `h_corr = cur[i] + correction` and `target.output.weight * h_corr` + `topk.comp`! Running the entire RNN step on the GPU in one small command buffer per draft step (or unrolled for `W` steps using the device argmax `cands[0].0` directly on the GPU!) avoids host-GPU sync inside the `1..=W` loop!
   - **Wait — think about that!**
     In `topk.comp` Stage 1, `cands[0]` (`U32(p.ids).v[0]`) is written to buffer memory by the GPU!
     If `dspark_rnn.comp` reads `prev` from a device buffer (`U32(p.prev_buf).v[0]`, initialized to `id_last` for `i = 1`, and updated to `cands.ids[0]` after each step `i`!), then **all `W` steps of the RNN Markov head + `target.output.weight` + `topk.comp` can be recorded into a SINGLE command buffer submission** with **zero host-GPU round trips** between draft steps `i = 1..=W`!
     Let's verify that!
     - At `i = 1`: `prev_buf[0] = id_last`.
     - Loop `i = 1..=W` inside **one** recorded command buffer:
       1. `dspark_rnn_prep.comp` (1 workgroup): reads `prev = prev_buf[0]`, dequants `markov_w1[:, prev]` (`256` BF16), concatenates `[state, w1_prev, cur[i], f_rnn]` into `joint_in[5120]`.
       2. `mmv6` on `joint_proj.weight` (`[5120 -> 768]` BF16).
       3. `dspark_rnn_gate.comp` (1 workgroup): adds `joint_proj.bias`, updates `state = cand + gate * (state - cand)`, writes `latent = tanh(chunk(2))` (`[256]`).
       4. `mmv6` on `dspark_hidden_out.weight` (`[256 -> 2304]` BF16).
       5. `dspark_rnn_add.comp` (9 workgroups): adds `dspark_hidden_out.bias` + `cur[i]` -> `h_corr` (`[2304]`).
       6. `mmv6` on `target.output.weight` (`[2304 -> 201024]` Q5_K, fused `softcap(30.0)`) -> `logits_dev`.
       7. `topk.comp` Stage 0 + Stage 1 -> writes top-32 `(id, val)` for step `i` into `draft_cands[i - 1]` AND writes the winning argmax `id[0]` into `prev_buf[0]` (or `dspark_rnn_prep` for step `i + 1` reads `draft_cands_ids[(i - 1) * 32]` directly via `GU32`!).
     - Then the entire draft pass (context KV injection of the previous round's `keep` tokens + 8-row 3-layer backbone + `W`-step RNN Markov chain + `W` LM head evaluations) runs in **ONE `vkQueueSubmit` + ONE fence wait**!
     - Let's estimate the GPU time of that single submission on RX 6900 XT:
       - 3-layer draft backbone (8 rows, ~275 MB Q8_0 weights, fits partially in 128 MB Infinity Cache): **~0.8–1.1 ms**!
       - Per draft step `i = 1..=W`: `joint_proj` (7.8 MB) + `hidden_out` (1.2 MB) + `target.output.weight` (316 MB at 492 GB/s = `0.64 ms`) + `topk` (`0.06 ms`) = **~0.75 ms per drafted token**!
       - Total draft time for `W = 3`: `~1.0 + 3 * 0.75 = ~3.25 ms`!
       - Total draft time for `W = 4`: `~1.0 + 4 * 0.75 = ~4.0 ms`!

### Step 2: Optimize `1 + W` Target Verify Batch (`n = 2..=8` rows of 1 sequence)
1. Measure `1 + W` target verify time (`n = 2, 3, 4, 5, 8` rows of 1 sequence) on RX 6900 XT.
2. Check pourquoi `multi = true` forces `gemm2` (prefill kernels) at `n = 2..8`, and test `multi = false` (decode kernels) and `mmv7` / `mmv7_moe` (after fixing `GU32` in `moe_route.comp` and wave32 lane indexing in `mmv7.comp` if needed) on `multi-check`, `decode-check`, and G2 `cmp_logits.py`.
3. Ensure `1 + W` verification runs as fast as possible while remaining 100% deterministic and passing G2/G3!
4. Implement the `conv_hist` + `conv_rewind` mechanism so rejecting draft tokens (`keep < 1 + W`) restores all 48 slots' 3-tap short-conv states to the exact position `pos0 + keep` in `< 10 µs`.
5. Add a self-test in `selftest.rs` and/or a CLI subcommand `spec-check` that runs 64 tokens of greedy generation on `short.tokens` and `long.tokens` with `W = 0` (baseline) vs `W = 1, 2, 3, 4, 7` (speculative) and asserts **100% bit-identical generated token IDs** and **bit-identical final logits/state**!

### Step 3: Download, Inspect & Benchmark Stage 6B (`2dsd-inkling-2-mini-varloop-dspark-drafter`)
1. Download `config.json`, `mask_embedding.pt`, and `model.safetensors` from `https://huggingface.co/minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter` into `/mnt/dura/models/inkling2/2dsd-drafter/`.
2. Support loading the 2DSD drafter (either directly from `/mnt/dura/models/inkling2/2dsd-drafter/` or converted to GGUF in `/mnt/dura/models/inkling2/2dsd-Inkling-2-Mini-Q8_0.gguf`) with its 5-layer full-attention backbone, `[2, 37, 42, 47, 22]` `v.slot` taps (`fc.weight` `[11520 -> 2304]` + `hidden_norm.weight`), vanilla Markov head (`markov_w1`, `markov_w2`), and `confidence_head`.
3. Benchmark acceptance rate (`accepted / drafted` and mean accepted tokens per round `keep`) and net wall-clock tok/s for **both** Stage 6A (Stock `DSpark`) and Stage 6B (`2DSD`) across `W in {1, 2, 3, 4, 7}` (and confidence threshold `p_min` for 2DSD) on:
   - `short.tokens` continuation (128 tokens)
   - `long.tokens` continuation (128 tokens at depth ~3.5k)
   - Coding / math prompt continuation (128 tokens)
   - Deep context (`32k` / `131k`)

### Step 4: Wire Speculative Decoding into `serve` & CLI
1. Add `--draft <path>` (defaulting to `/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf` when present, or disabled via `--no-draft` / `CHERRY_NO_SPEC=1`) and `--draft-max <W>` (defaulting to the empirically fastest `W` from Step 3) to `cherry-inkling2-vulkan`.
2. In `src/serve.rs`:
   - When `active.len() == 1` (single decoding sequence, no concurrent prefill chunk in the same tick) and speculation is enabled for that job, use the speculative decode step (`draft` + `1 + W` target verify + `spec_accept` / greedy verify + `draft.commit_ctx`) and populate `JobStats { draft_n, draft_accepted, .. }`!
   - Set `"speculation": true` in `CoreInfo.features` when a drafter is loaded.
   - Ensure checkpoints (`kv.checkpoint`), rollback (`kv.rollback`), and park/unpark (`kv.park` / `kv.unpark`) properly sync or reset/re-populate the drafter state (or invalidate drafter prefix beyond rolled-back position).
3. Run all verification gates:
   - **G1**: `selftest` (including new drafter kernel & conv-rewind tests)
   - **G2**: `forward` + `tools/cmp_logits.py` on `short` and `long` (`k8v8` and `k6v6`) using `/mnt/off/bespoke/g2/` (delete `.f32` dumps after compare!)
   - **G3**: `multi-check` and `decode-check`
   - **G4**: `state-check`
   - **Speculative Exactness Check**: `spec-check` verifying greedy token sequence with speculation (`W = 3, 4`) is 100% identical to `W = 0`!
4. Log all findings, kernel records, and `L-006` in `engine/LOG.md` and `bespoke-infer/kernel-kb/`, and install the updated binary via `deploy/install.sh` to `/mnt/dura/inkling/bin/cherry-inkling2-vulkan`.
