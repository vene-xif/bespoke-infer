# Hy4-Flash core on VENE (`vene-hy4-cuda`): plan

Owner: 2026-11-20. Written from Maya's source (`vene:/mnt/chonker/projects/project-maya/src/hy4/`), the GGUF tensor list
(`Maya-data/models/Hy4-Flash-Maya-M/maya-hy4/tensors.txt`, `hy4.txt`), Tencent's checkpoint
(`/mnt/chonker/gguf/Hy4-flash/bf16`, `config.json`, `README.md`, safetensors headers), vLLM's Hy4 model and DFly code
(`vllm/models/hy_v4/`, `vllm/models/hy_v4_flash/`, main branch, 2026-11-20), and Tencent's AngelSpec
(`angelspec/config/dfly2_hy_v4_flash_draft_config.json`, `angelspec/models/dflash.py`, v0.2.0).

**Goal:** a new VENE core for Tencent's Hy4-Flash with Project Maya's **Maya-M** GGUF, served by a new shell config.
Targets on the RTX 3090 (24 GB) + i5-12400F + 125 GB RAM: **≥ 50 tok/s sampled decode** and **≥ 1,500 tok/s prefill**,
at 8k, 32k, 128k and 256k context. Maya today does ~13 tok/s decode (with its MTP drafts) and ~150 tok/s prefill on
the same machine and quant.

**Phases (owner's order):** P0 measurements → P1 a correct core (KL vs Maya, no MTP) → P2 parity with Maya → P3 the
big speed wins → P4 the DFly2 drafter → P5 the Flash Next core's features, one at a time.

Context: 256k for now (owner). The model's native maximum is 1M; nothing here should rule that out later.

---

## 1. What we know

### 1.1 The files (VENE)

| What | Where | Size | Content |
|---|---|---|---|
| Model (Maya-M) | `/mnt/chonker/projects/Maya-data/models/Hy4-Flash-Maya-M/Hy4-Flash-Maya-M-IQ3_XXS-00001-of-00002.gguf` | 68.4 GB | Routed experts IQ3_XXS (34 layers) and IQ4_XS (7 layers); attention, shared expert, latent projections, head, embedding in Q8_0; norms, HC, router, indexer in F32 |
| Engram table | `…-00002-of-00002.gguf` (hard link, also the XS file's shard 2) | 63.4 GB | `per_layer_token_embd.weight`, F8_E4M3, 96 × 660,006,416 rows: Tencent's table value for value |
| MTP block | `Hy4-Flash-mtp-BF16.gguf` | 7.5 GB | `blk.42.*` (nextn), its own 512 experts in BF16. **Not used** (owner: no MTP; DFly2 replaces it in P4) |
| Vision tower | `mmproj-Hy4-Flash-Maya-M.gguf` | 0.8 GB | SigLIP2-derived tower, 27 layers. Later (P5) |
| Maya's pack | `…/maya-hy4/` | — | `tensors.txt` (tensor index), `hy4.txt` (geometry), `engram.bin` (the Engram hash: multipliers, primes, offsets, token map), `tokenizer/` (tokenizer.json, chat_template.jinja) |
| BF16 checkpoint | `/mnt/chonker/gguf/Hy4-flash/bf16/` | 411 GB | 148 safetensors; includes `model.dfly_layers.*` (DFly2, 87 tensors, 1.69 GB) and the confidence head |
| Other GGUFs | `/mnt/chonker/gguf/Hy4-flash/{Q3_K_M,Q4_K_M}` | 101 / 119 GB | Not used |

Disks: `/mnt/chonker` is the WD SN850X (fast NVMe) but mounted through ntfs-3g (FUSE); `/mnt/barbara` is the Kingston
NV2 on btrfs (450 GB free; our Flash Next n-gram table lives there; random reads cap at ~200k/s, L-197).

### 1.2 The architecture (`hy_v4_flash`)

From `hy4.txt`, the tensor list, `config.json` and the model card:

- **Backbone:** 42 layers, hidden 3,072, vocab 120,832, RMSNorm eps 1e-5. Layer 0 has a dense SwiGLU FFN (13,824);
  layers 1-41 are MoE.
- **Residual: identity hyper-connections (iHC), 4 streams.** Per layer two HC "pre" blocks (`hc_attn_*`, `hc_ffn_*`:
  `fn` 12,288 → 8, `base` 8, `scale` 2), no per-layer post/res matrices; final `output_hc_{fn,base,scale}`
  (12,288 → 4). Reference: vLLM `hy_v4/nvidia/hc.py`, `triton_ihc.py`; Maya `hy4_model.cu`.
- **Attention: MLA on every layer**, q_lora 1,024, kv_lora 512, qk 192 (nope) + 64 (rope), v 256; an elementwise
  sigmoid output gate (`attn_gate`, 3,072 → heads × 256); learnable per-head attention sinks (`attn_sinks`);
  `post_attention_norm`. Pattern `2 × sparse → 10 × (3 × SWA → sparse)`:
  - **12 sparse layers** (0, 1, 5, 9, …, 41): 32 heads, RoPE base 1e7, a **compressed indexer** ("IndexPool": token key
    projection 3,072 → 128 + norm; a compressor with value / gate 128 × 128, an intra-group APE and norm over groups of
    `kpool` = 4 positions; query projection 1,024 → 16 × 128; head weights 3,072 → 16) that picks **up to 2,048
    positions by group-level selection** (`ix_select_tail` 1). Indexer weights are F32 in the GGUF.
  - **30 SWA layers**: 64 heads, RoPE base 1e4, a 512-token causal window.
  - Text positions use plain 1-D RoPE (interleaved MRoPE reduces to it for text).
- **MoE ("LatentMoE"):** router 3,072 → 512, sigmoid scores (`expert_gating_func` 2) with a selection bias
  (`exp_probs_b`), top-16, weights normalized and scaled by 3.998. Routed experts run in a **1,536-wide latent**:
  `ffn_routed_down` 3,072 → 1,536, then each expert gate / up 1,536 → 1,536 (SwiGLU, clamp `swiglu_limit` 10), down
  1,536 → 1,536, weighted sum, `ffn_routed_up` 1,536 → 3,072. One shared expert (3,072 → 1,536 → 3,072).
  The BF16 checkpoint also has `mlp.combine_output_norm` — check whether the GGUF folds or drops it (P0.6).
- **Engram (n-gram memory)** on layers 1, 11, 21, 31: bigram + trigram, 8 hash heads each, 96-dim FP8 rows from the
  63.4 GB table (16 rows per token per layer → 1,536 values), `engram_lookup_norm` (96 × 16), `engram_kv` (Q8_0,
  1,536 → 15,360 = 5 × 3,072), `engram_kv_b`, `engram_gate` (3,072 × 4), `engram_hc_scale`, `engram_pre_gamma`.
  References: vLLM `hy_v4_flash/nvidia/engram.py`; Maya's `hy4_pack.hpp` (hash) and `hy4_model.cu`.
- **Head:** `output.weight` Q8_0 (3,072 × 120,832), `output_norm`.
- **Chat:** Tencent's template (`tokenizer/chat_template.jinja`); BOS 120000, EOS 120025; thinking levels `high` /
  `no_think` (`chat_template_kwargs.reasoning_effort`); Tencent's defaults temperature 0.9, top-p 1.0, no top-k,
  thinking budget 32,768 (Maya's `docs/SETTINGS.md#hy4-flash`). vLLM serves it with `--tool-call-parser hy_v4
  --reasoning-parser hy_v4`.

Source dtypes (safetensors headers): the router (`mlp.gate.weight`), the indexer's query and token-key projections and
head weights are **BF16** in the checkpoint; the GGUF stores them as F32. Storing them back as BF16 is lossless.

### 1.3 The byte budget (decode, one token)

Computed from `tensors.txt` (the script is in WORKLOG 2026-11-20):

| Item | Bytes per token |
|---|---|
| Dense weights read every token (attention 5.1 GB, of which `attn_gate` + `attn_output` 3.85 GB; shared expert + latent projections 1.03 GB; router 0.26 GB F32; head 0.39 GB; indexer 0.12 GB F32; Engram projections 0.10 GB) | **7.35 GB** (7.16 GB with BF16 router / indexer) |
| Routed experts: 16 per layer × 41 layers = 656 expert uses; 2.71 MB each (IQ3_XXS), 3.76 MB (IQ4_XS), mean 2.89 MB | **1.90 GB** if every one is read |
| Attention at 256k: indexer over 65,536 pooled keys × 12 layers (~0.2 GB) + 2,048 selected latent rows (~16 MB) | ~0.2 GB (small at every depth) |
| Engram: 4 layers × 16 rows of 96 B, random in the table | 64 random reads (≤ 4 KiB each) |

All 60.6 GB of routed experts cannot fit in 24 GB. With no MTP block and no vision reservation:
24 GB − 0.4 driver − 7.16 dense − 2.32 KV (q8, 256k: 12 layers × 262,144 × 672 B + pooled indexer keys) − ~0.9
scratch ≈ **12.8 GB for experts ≈ 4,400 of 20,992 (21 %)**. Short contexts can lend KV room to experts (+~2 GB).

### 1.4 Why Maya is slow on this machine

From Maya's log on VENE (`project-maya/maya-hy4-flash-maya-m.log`) and `hy4_model.cu`:

- **Only 1,148 of 20,992 routed experts in VRAM (5 %)** at 256k with MTP; 1,681-1,886 (8-9 %) in other configs. Every
  other expert runs on the **CPU lane (6 threads) from the model file**, every token. The MTP block takes ~3.9 GB of VRAM
  (its BF16 rounded to Q8_0, every expert resident, `hy4_model.cu:207`, `:997`), plus 0.83 GB kept free for pictures.
- **Prefill:** 4,096-token chunks; non-resident experts either streamed through a 128-slot staging buffer
  (`kStage = 128`) or run on the CPU lane, whichever its measured rates favour; dense GEMMs through cuBLAS over F16
  bands. Measured: 15,175 tokens in 102 s = **148.5 tok/s**.
- **Decode:** **13.4 tok/s** with MTP drafts (687 of 1,048 kept), ~10-12 tok/s without.
- The Engram table is read from the ntfs-3g mount one row at a time on the host.

So Maya is bound by the CPU lane in both phases. The headroom is in VRAM residency, PCIe streaming and GPU compute.

### 1.5 What the targets need

Decode, one token, plain (no drafts), as a function of the hit rate h (share of expert uses served from VRAM).
Dense at ~880 GB/s effective, hits at ~85 % of that, misses split over PCIe (~24 GB/s) and the CPU tier (~34 GB/s of
DDR4 for IQ3_XXS dots, L-235) ≈ 58 GB/s together:

| h | GPU work | misses | serial | t/s serial | t/s with half the misses hidden |
|---|---|---|---|---|---|
| 0.6 | 9.5 ms | 262 (0.76 GB) 13.1 ms | 22.5 ms | 44 | 62 |
| 0.7 | 9.7 ms | 196 (0.57 GB) 9.8 ms | 19.5 ms | 51 | 69 |
| 0.8 | 9.9 ms | 131 (0.38 GB) 6.5 ms | 16.5 ms | 61 | 76 |
| 0.9 | 10.1 ms | 65 (0.19 GB) 3.3 ms | 13.4 ms | 75 | 85 |

- The dense floor (7.16 GB) caps plain decode at ~110-120 tok/s even at 100 % hits.
- **50 tok/s plain needs h ≳ 0.65-0.7 at 21 % residency.** Flash Next reaches 87-91 % hits per route at ~33 %
  residency (L-185, L-218); Hy4's skew is unknown until P0.4 measures it. If it is flat, the drafter (P4) carries the
  target; if it is Flash-Next-like, plain decode alone clears 50.
- With DFly2 (P4) a round costs the dense pass once for up to 6 rows plus the union of their experts; the confidence head
  keeps verify windows narrow. Expected 80-120 tok/s if acceptance is like Flash Next's MTP (to be measured).

Prefill: ~11.3 B active parameters per token (model card) → ~22.6 GFLOP of GEMMs + ~3.8 GFLOP of attention per token:

| Sustained tensor throughput | 40 TF | 55 TF | 70 TF |
|---|---|---|---|
| Prefill ceiling | 1,515 tok/s | 2,083 tok/s | 2,652 tok/s |

Our Flash Next expert GEMMs (hg8m) run at ~55 TF on the unlocked tensor cores (L-212). Streaming the ~48 GB of
non-resident experts once per pass takes ~2.0 s at 24 GB/s, hidden behind compute when a pass holds ≥ ~6k tokens.
**1,500 tok/s needs ~40 TF sustained; the Flash Next machinery gets 55+.** Short prompts (< 4k) are PCIe-bound
(every expert gets picked by ~1k tokens); that is acceptable.

---

## 2. Rules for this track

- New core `bespoke-infer/cores/vene-hy4-cuda` (library crate `bespoke-hy4-cuda`, binary `vene-hy4-cuda` with `serve`,
  `gpu-forward`, `gpu-kld`), its own `engine/SPEC.md` and `engine/LOG.md` (H-001…). Shell config
  `bespoke-infer/configs/shell-vene-hy4.toml` (shell port 8095, core name `hy4-flash`, core port 8097).
- **Shared code:** reuse the Flash Next core's generic parts (GGUF kernels `gguf.cu`, expert cache, staging / DMA pump,
  CPU tier `gg_cpu.rs` / `crates/cpu`, upload, prefill ring, n-gram pager in `crates/model`, `sdk/serve`). Move code into
  a shared crate only when the Hy4 core needs it, one module at a time; **every move must leave the Flash Next bundle
  byte-identical** (`sim/dfab.sh`, `sim/pfab-wt.sh`).
- Copy Maya's mechanism where it is right (read its source first), copy Strata-proven Flash Next mechanisms where Maya is
  weak; for a kernel gap, port the reference design (CUTLASS / FlashMLA) before inventing.
- Every optimization is a toggle with a LOG entry; a default changes only on a measured win.
- **Quality gate:** KL vs Maya's log-probabilities on the same tokens (P0.3), within Maya's own noise floor ×1.5 for a
  "faithful" change; byte-identical where claimed. We have no BF16 logits for now (owner).
- **Benchmarks:** interleaved head-to-head vs Maya (MTP off on both until P4), seeds 11 / 22, points 8k / 32k / 128k /
  256k, sampled at Tencent's defaults (temperature 0.9, top-p 1.0) on both, ≥ 2 reps. One engine on VENE at a time,
  under `flock /mnt/barbara/bespoke/gpu.lock`. Never build during a benchmark.
- **Kernel records (owner, 2026-11-20; applies to all kernel work in Bespoke):** every kernel / GEMM written for this core is recorded in
  `bespoke-infer/kernel-kb/` per its README: one record per attempt (failed ones too) with the draft / refine stage and
  the measured bottleneck state, hardware facts under `hardware/sm86/`, dead ends one line each, the index updated,
  and a manifest at the end of each expedition. In addition to the LOG, not instead of it.
- Engram table: on disk, read page by page; a configurable hot set of at most 500 MB in RAM (the Flash Next rule,
  `ngram-no-ram`).

---

## 3. P0 — measurements and inputs (no engine code)

**P0.1 File placement.** Measure sequential read (model load) and 4 KiB random reads (Engram) on the ntfs-3g mount vs
`/mnt/barbara` (btrfs, NV2) with a small reader (our `crates/model` page reader, O_DIRECT where allowed). If ntfs-3g
random reads are below ~100k/s or load takes over a minute, copy shard 1 (68.4 GB) and the table (63.4 GB) to
`/mnt/barbara/bespoke/models/Hy4-Flash-Maya-M/` (450 GB free → ~320 GB). Same file names; Maya keeps its copy.

**P0.2 Maya baseline (MTP off).**
- Maya speaks the StrataEngine protocol (`hy4_main.cpp` header); its server is `serve/server.py` (the Strata fork).
  Write `parity/wrap/maya-hy4-nomtp.json`: Maya-M, `--max-context 262144 --kv q8`, no `--mtp`, `--vision off`, the
  sampling defaults. A second config with `--mtp` for reference only.
- Generalize `sim/sds.sh` / `sim/gate.sh` to take the reference engine's wrapper config (Strata or Maya).
- Inputs: `tools/depth_inputs.py` re-tokenized with the Hy4 tokenizer (8k / 32k / 128k / 256k points; the 256k point
  from deep200k + turnbench as now). 512 decoded tokens per point.
- Record per point: prefill tok/s, sampled decode ms/token, VRAM, experts in VRAM, Maya's CPU-lane stats. → LOG H-001.

**P0.3 KL reference from Maya.**
- `maya-hy4 --kld ref.kld --kld-save OUT` scores a llama.cpp `--kl-divergence-base` file and writes its own
  log-probabilities in the same format (`hy4_main.cpp` `run_kld`: the prompt path up to the first scored position, then
  windows of `kMaxWin` rows on the token path, so both paths are covered).
- Write `tools/hy4/kld_base.py`: build a tokens-only base file (llama.cpp layout: `_logits_`, n_ctx, n_vocab, n_chunk,
  tokens, placeholder log-probs) from a corpus tokenized with the Hy4 tokenizer — 4 chunks × 4,096 tokens: code, prose,
  a templated chat with thinking, a tool-call transcript.
- Run Maya with `--kld-save` (MTP off) → `/mnt/chonker/bespoke-data/refs/hy4-flash/maya-m/` (≈ 16k positions × 240 KB).
- **Noise floor:** the same with `--chunk 1024` and `--chunk 2048` vs 4096; Maya's KL against itself is the floor our
  core is judged against.
- Our side: `vene-hy4-cuda gpu-kld` reads the same base file and writes the same format; `bespoke eval kl` (or a small
  reader) compares. → LOG H-002.

**P0.4 Routing profile.** `maya-hy4 --profile-out` counts routings per (layer, expert). Run it over ~100k tokens of
mixed text (W1 coding transcripts, prose, chat with thinking, tool calls). From the counts:
- hit-rate curve: share of routes covered by the top-N experts per layer, for N = 5 %…40 % of experts;
- the static residency set for P1 (top experts per layer by count, sized to the VRAM left);
- per-layer skew (which layers need more slots).
This decides which row of the §1.5 table we are on. → LOG H-003.

**P0.5 Engram I/O.** Rows per token (64), how many distinct pages per prompt chunk, cold random-read rate on the chosen
disk, and the share of lookups a ≤ 500 MB hot set covers (rank rows by frequency over the P0.4 corpus, as
`tools/ngram_hot.py` does for Flash Next). → LOG H-004.

**P0.6 Read the references and write `engine/SPEC.md`.** For every op in §1.2: shapes, formulas, and Maya's numerics
(where it quantizes activations to int8 for GEMVs — "GEMVs over int8 inputs" — where it keeps F16 / F32, how it rounds
the q8 latent cache: int8 in blocks of 32 + F16 scale for the 512 latent values, the 64 rope values F16, 672 B a row).
Matching Maya's numerics first keeps the KL gate tight; better numerics come later as KL-gated toggles.
Sources: `hy4_model.cu` (4,061 lines), `hy4_kernels.cu`, `hy4_pack.hpp`, `hy4_plan.hpp`; vLLM `hy_v4_flash/nvidia/
{model,attention,compressed_indexer,indexpool_*,swa,engram,moe}.py`, `hy_v4/nvidia/{hc,triton_ihc,attention,
flashmla_sparse}.py`. Open questions to settle here: the exact group selection (`ix_select_tail`), the compressor's
pooling and APE, `combine_output_norm`, the Engram hash and its HC injection, the sink formula.

**P0 gate:** Maya's baseline numbers, the KL reference + noise floor, the routing curve, the Engram I/O numbers and
SPEC v1 are in the LOG. The §1.5 decode estimate is redone with the measured curve.

---

## 4. P1 — a correct core (no MTP, KL vs Maya)

Build the token path first (simplest kernels, easiest to check), then the prompt path.

**P1.0 Skeleton.** Crates, `Cargo.toml` members (the CUDA crate builds on VENE only, like `vene-flashnext-cuda`),
shell config, `gpu-forward` / `gpu-kld` / `serve` subcommands, the core LOG and SPEC.

**P1.1 Loader.** Two-shard GGUF index (reuse `engine/src/gguf.rs`); tensor types Q8_0, IQ3_XXS, IQ4_XS, F32, F8_E4M3
(table rows only); per-layer geometry from GGUF metadata (heads, SWA / sparse / indexer flags as in `hy4.txt`). Dense
weights and the static expert set uploaded to VRAM; the Engram table mapped page-wise, never loaded whole. Toggle
`BESPOKE_HY4_BF16_SMALL=1`: router and indexer projections stored as BF16 (lossless, §1.2).

**P1.2 Tokenizer and template.** The pack's `tokenizer.json` through `sdk/tokenize`; `chat_template.jinja` through the
serve template engine; thinking `high` / `no_think`; stop on EOS 120025 and the template's end tokens. Tool-call and
reasoning parsing per vLLM's `hy_v4` parsers (`vllm/tool_parsers/`, `vllm/reasoning/`) — read and port.

**P1.3 Token-path kernels** (decode, m = 1…6 rows; each tested against a NumPy reference of one layer on real weights,
`tools/hy4/ref_layer.py`, built from the GGUF with gguf-py dequantization):
1. embedding gather (Q8_0) → 4 HC streams;
2. iHC pre (12,288 → 8 projection, base, scale) and the stream mix; RMSNorm;
3. MLA projections: `q_a` and `kv_a_mqa` as one GEMV over the same input (3,072 → 1,024 + 576), norms, `q_b`
   (1,024 → heads × 256), RoPE (base by layer type);
4. absorbed MLA attention: q_nope · W_kb → a 512-wide latent query per head; scores = q_lat · c + q_pe · k_pe; sinks in
   the softmax denominator; output latent · W_vb (512 → 256 per head);
   - SWA layers: the last 512 positions from a ring;
   - sparse layers: the compressed indexer (token key + compressor → pooled keys in a ring of groups; query and head
     weights; scores over pooled keys; top-2,048 selection — reuse `qsa_select3`, the Flash Next 2-pass radix select) then
     attention over the selected rows;
5. output gate (sigmoid of `attn_gate` · x, elementwise) ⊙ attention, `attn_output`, `post_attention_norm`, HC;
6. Engram (layers 1, 11, 21, 31): hash (Maya's `engram.bin` parameters) → 16 row reads → norm → `engram_kv` → gate /
   HC injection. Rows are fetched by the host page reader and staged into pinned memory;
7. MoE: router (sigmoid + bias for selection, top-16, normalize, × 3.998) fused with `ffn_routed_down` (same input);
   expert GEMVs in the 1,536 latent (reuse `gq_moe_gu(q)` / `dn` kernels; new shapes 1,536 × 1,536), SwiGLU with clamp
   10, weighted sum, `ffn_routed_up`; the shared expert in the same launch window; layer 0's dense FFN;
8. `post_ffw_norm`, the final HC collapse (`output_hc_*`), `output_norm`, head (Q8_0 MMVQ), sampling (`sdk/sample`).

Experts: the static resident set from P0.4 in VRAM; misses through the Flash Next staging path (PCIe copy into a stage
slot, then the GPU GEMV). No CPU tier yet, no CUDA graphs yet.

**P1.4 KV caches.** Sparse layers: latent rows in Maya's q8 layout (672 B) + pooled indexer keys (F16); SWA layers:
512-row rings (+ slack for rollback). Allocated for 262,144 positions. Prompt reuse: shared-prefix detection as Maya
does (the SWA rings must still hold the window before the reuse point); full prompt-cache checkpoints come in P5.

**P1.5 Prompt path.** Chunked prefill with the Flash Next design: chunk-major passes, every non-resident expert streamed
once per pass through the persistent staging ring, routing grouped on the device, expert GEMMs with hg8m (IQ3_XXS /
IQ4_XS at K = 1,536), dense GEMMs with the hg7 family (Q8_0), attention:
- SWA: a flash-attention kernel over the 512-window in latent form (f16 MMA);
- sparse: the indexer as a GEMM over pooled keys + per-row top-2,048, then sparse MLA over the selected rows
  (port FlashMLA's sparse prefill design, vLLM `FLASHMLA_SPARSE`).
Chunk size from VRAM: start at 8k tokens, borrow low-score expert slots during the pass (Flash Next L-188).

**P1.6 Serving.** `serve` subcommand under `bespoke-shell`; `tools/serve_matrix.py` (32-check API matrix) adapted to
Hy4's template and tool format; thinking on/off; a cold 256k prompt + decode without OOM.

**P1 gate (G1):**
- KL vs Maya (P0.3 corpus) ≤ 1.5 × Maya's own noise floor, top-1 agreement ≥ 99 %, on both paths;
- the serve matrix passes; tool calls and both thinking levels work;
- cold 256k prefill + 512-token decode, twice in a row, no OOM;
- Flash Next bundle still byte-identical.

---

## 5. P2 — parity with Maya

Run the P0.2 head-to-head (MTP off both). With 4× the experts in VRAM and GPU streaming for prompts, P1 should already
be ahead; P2 is the formal gate and the first standing table in STATUS (H-…). If a point is behind, profile both
(nsys), find the step that is slower and copy Maya's method for it.

---

## 6. P3 — the big wins (ranked by expected gain)

Each step: toggle, LOG entry, KL check where not byte-identical, interleaved A/B.

**Decode**
1. **VRAM for experts (largest lever).** No MTP block (+3.9 GB vs Maya), no idle vision reservation (+0.83 GB), BF16
   router / indexer (+0.19 GB), KV allocated as the context grows with experts taking the rest (Flash Next
   `BESPOKE_KV_REGROW` idea: +~2 GB at short contexts), minimal decode scratch, prefill borrowing expert slots and giving
   them back with their residents (L-188). Target: ≥ 4,400 resident experts at 256k, more at short contexts.
2. **Adaptive expert cache.** Static set from the profile at start, then Strata's adaptive swaps (`BESPOKE_ADAPT`,
   min count 2, gain 1.5, decay 0.97, copies on their own stream) and decayed-frequency admission (L-012).
3. **Miss split PCIe / CPU.** Strata's `--pcie-frac` rule (`BESPOKE_PCIE_FRAC`, L-165); the CPU tier on 5 cores
   (`crates/cpu`: gathered IQ3_XXS decode, dealt pool split, `SpinPool`, zero-alloc doorbell; add IQ4_XS and the
   1,536 × 1,536 shapes to `cpu_gguf_bench`); misses issued as soon as the router's picks land, overlapped with the
   shared expert and resident experts.
4. **One CUDA graph per step**, launches fused: HC + norm, `q_a` + `kv_a`, router + `routed_down`, shared + routed
   experts concurrent, gate + `attn_output` epilogue; graph hygiene rules of the Flash Next SPEC (no D2D copy nodes).
5. **Dense GEMVs at ≥ 90 % of DRAM bandwidth.** 7.16 GB a token is the floor; `attn_gate` / `attn_output` (16,384-wide
   on SWA layers) dominate. ncu each Q8_0 shape; int8 dot (dp4a) MMVQ with the activation quantized once per layer.
6. **Engram reads hidden.** Lookups for all four Engram layers are known when the token is sampled: issue them at once
   (io_uring / the Flash Next direct reader), hot set ≤ 500 MB, rows staged to pinned memory before layer 1.

**Prefill**
7. **Big passes.** 16k-32k-token passes (Flash Next L-211 / L-214) so the ~2 s expert stream hides behind compute;
   chunk-major order; the persistent ring.
8. **Expert GEMMs** with hg8m (warp-specialized decode, SwiGLU in the gate / up epilogue, L-212 / L-213) at the
   1,536 × 1,536 shapes; latent projections and the shared expert as dense GEMMs.
9. **Attention kernels at depth:** indexer GEMM on tensor cores, `qsa_select3`-style top-k, sparse MLA prefill;
   SWA flash attention. Per-kernel traces at 32k and 256k against the §1.5 budget.
10. **Engram in prefill:** dedup the chunk's hashes, batch page reads, overlap with the first layers.

**P3 gate:** decode ≥ 50 tok/s sampled and prefill ≥ 1,500 tok/s at 8k / 32k / 128k / 256k, KL within the G1 bound.
Expected from §1.5: decode 55-75 tok/s plain (depending on the P0.4 curve), prefill 1,800-2,600 tok/s.

---

## 7. P4 — the DFly2 drafter

**What it is** (vLLM `hy_v4/nvidia/dfly.py`, `dfly_speculator.py`, `dfly_inputs.py`, `dfly_target_reuse.py`;
`hy_v4_flash/dfly_config.py`; AngelSpec `dfly2_hy_v4_flash_draft_config.json`, `models/dflash.py`):
- A 5-layer block-parallel drafter (0.85 B parameters, 1.69 GB BF16) shipped in the checkpoint as `model.dfly_layers.*`.
  Each layer: MLA like the target's sparse layers (32 heads, q_lora 1,024, kv_lora 512, qk 192 + 64, v 256), gated
  (`linear_gate`), learnable sinks, `post_proj_norm`; a dense SwiGLU FFN (9,216). Plus `mtp_fusion` (enorm, hnorm,
  `eh_proj` 6,144 → 3,072, `gate`), `hidden_correction` (hidden / embed norms, gate / up 6,144 → width, down),
  `final_norm`, and a `confidence_head` (proj + bias) that vLLM ignores. It uses the **target's** embedding and head.
- **KV Share + Index Share:** draft layer i attends to the latent cache of target sparse layer 25 / 29 / 33 / 37 / 41,
  at the positions that layer's indexer selected (≤ 2,048) plus the causal query block. No KV cache of its own; the
  query block's K / V are written into those layers' slots at the query positions (`write_dfly_query_slots`) and are
  overwritten by the verify.
- **One round:** a query block of `1 + num_speculative` rows (Tencent's recipes: 5 drafts, block 6). Row 0 = the last
  sampled token's embedding fused with the target's final hidden state at the previous position
  (`anchors + gate · eh_proj([enorm(anchors), hnorm(hidden)])`); rows 1-5 = the mask token 120009. One forward through
  the 5 layers. Then, sequentially per row k = 1…5: `hidden_correction(hidden[k], embed(prev))` → target head → sample
  (or argmax) → prev. vLLM samples drafts with Gumbel noise keyed by position at the request temperature.
- Verification: the target runs the anchor + drafts as one window; standard lossless acceptance (the Flash Next sampled
  loop).

**Steps**
1. Extract the 87 tensors from the BF16 safetensors into a drafter GGUF (`tools/hy4/dfly_gguf.py`): attention and FFN
   matrices Q8_0 (≈ 0.9 GB; lower if acceptance does not move), norms / gates F32.
2. Implement the drafter forward on the token-path kernels (MLA with external top-k indices, dense FFN), the fusion,
   the correction loop, Gumbel or argmax drafting; check against a PyTorch run of AngelSpec / vLLM's module on a few
   positions (BF16 weights, CPU) for the draft tokens.
3. Wire it into the verify loop: window of up to 6 rows; the confidence head (and/or Strata's min-p rule, L-162) ends a
   block early so the verify stays narrow — the expert union of a 6-row window is ~5× a single row's (~80 distinct
   experts per layer vs 16), so width costs misses.
4. Costs to watch: drafter dense ~0.9 GB + five head GEMVs (0.39 GB each, Q8_0) ≈ 3 ms a round. Levers: a low-bit head
   copy for drafts only (argmax needs little precision; Strata drafts through a Q6_K subset), batching the head when
   the correction allows it.
5. Calibrate (Flash Next `draft-policy-calibration.md` method: in-run A/B, matched text, A/A noise floor).

**Expert prefetching (2026-11-24):** next-layer prefetch served (`HY4_PF_NEXT=2`, 36.4 → 34.8 ms); full study,
mechanism and results in `bespoke-infer/cores/vene-hy4-cuda/research/hy4-expert-prefetching.md`.

**P4 to-do (2026-11-24, owner: the draft head is the priority):**
- Draft head: a draft-only head over the most frequent ~16-32k tokens, low-bit (IQ4_NL / Q4), instead of the full
  120,832-token head per draft: ~0.74 GB (F16) / 0.39 GB (Q8_0) → ~0.05 GB read per draft.
- Drafts on the device: all five drafts in one pass (seeded sampling on the GPU, the correction loop on the device), one
  copy of drafts + candidates per round instead of a host round-trip per draft (the serve SDK's `draft_topk` interface
  needs a batched form).
- Then re-measure DFly2 against today's decode (DMA fetches, KV-tail lending, Q8_0 head) and tune the confidence cut for
  Hy4's verify-row cost.

**P4 gate:** sampled decode ≥ 1.5 × P3's plain decode at 8k / 32k / 128k / 256k, output distribution unchanged
(acceptance exactness tests). Expected 80-120 tok/s.

---

## 8. P5 — the Flash Next core's features, one at a time

In this order (each its own WORKPLAN item when reached): grammar-constrained `tool_choice` (from `sdk/serve`), prompt
cache checkpoints + spill to disk, startup warm-up, the expert-slot lending details, per-window decode dumps and stage
stats, the head-to-head gate scripts, depth gates, KV streaming only if 1M context is wanted, vision (the Hy4 tower,
both designs from `plans/vision.md`), per-layer KV quantization. The Flash Next Done table (WORKPLAN §5) is the
checklist.

---

## 9. Risks and open questions

- **Routing skew** (P0.4) decides whether plain decode reaches 50 tok/s or the drafter has to carry it.
- **Maya's numerics** set the KL floor; if Maya's int8-activation GEMVs differ from our MMVQ rounding, the floor must
  come from Maya's own chunk-size variation, not zero.
- **Engram I/O** at prefill rates: ~64 random reads per token → ~100k reads/s at 1,500 tok/s, near the NV2's cap;
  dedup and the hot set must cut it. ntfs-3g random reads may be worse than the NV2 (P0.1).
- **The dense floor** (7.16 GB a token) is fixed by the quant (owner: Maya-M is the model); only bandwidth efficiency
  helps.
- **DFly2 acceptance** on our sampled text at temperature 0.9 is unknown; Tencent quotes > 150 tok/s with megakernels,
  4-bit and DFly2 on datacenter GPUs, not an acceptance length.
- License: Tencent Hy License (Apache-2.0-based, extra terms only for large model-as-a-service providers); personal use
  is fine.
