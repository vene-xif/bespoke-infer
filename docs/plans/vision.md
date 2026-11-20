# Vision plan (D4; researched with the owner, 2026-11-16)

Starts after parity + 10 % (owner). Moved out of WORKPLAN.md on 2026-11-18, unchanged.

**Design in one line:** our own BF16 vision tower inside the engine, weights in pinned host RAM streamed block by block
through two VRAM slots with the copy hidden behind compute, the whole encode living in VRAM borrowed for its duration
(B5's parked MTP room first) — **no VRAM held for vision between images**, plus Strata's image-hash embedding cache
and per-cell (t, h, w) rotary table on the language-model side.

It merges the two designs discussed: Strata's on-demand / borrowed-VRAM pattern and hash cache, HyperQwen's streamed
tower. Strata's separate encoder process is not built (it is llama.cpp; our own encoder in a separate process could
not use the MTP room); it stays the **measured baseline** (V9).

**HyperQwen, read from source** (`syv-ai/HyperQwen` PR #36, `patches/vision-tower-cpu-offload.patch`, still in its
vLLM 0.33.0 series; vLLM v0.33.0 `model_executor/offloader/uva.py`): the tower's 27 blocks + merger go through a
dedicated `UVAOffloader` with `uva_offloading = False`. At load each parameter becomes `p.data.to("cpu").pin_memory()`
(weights are loaded straight into the pinned tensors). At forward a replaced `module.forward` copies the module's
`state_dict()` with `.to(cuda, non_blocking=True)` **on the compute stream**, runs `functional_call` on those copies
and drops them (caching allocator). **No prefetch, no copy stream:** 296 → 333 ms per 8,192-patch image, +37 ms =
870 MiB at ~24 GB/s, i.e. the full copy, serialized. Peak 308 MiB = 9 MiB resident weights + one block + **~270 MiB
of PyTorch activations** (the "~300 MB" is activations, not weights). UVA zero-copy: 3,327 ms (GEMMs re-read tiles
over PCIe). Bit-exact vs resident.

**Verified facts (2026-11-16, from files and code):**

| Item | Value | Source |
|---|---|---|
| Tower | 27 blocks, hidden 1152, FFN 4304, 16 heads (head_dim 72), patch 16, temporal patch 2, merge 2, out 2560 (= LM hidden), no deepstack (`deepstack_visual_indexes: []`), block act `gelu_pytorch_tanh`, merger act exact GELU, LayerNorm ε 1e-6 with bias | BF16 checkpoint `config.json` (`Qwen4ExpForConditionalGeneration`); vLLM `qwen3_vl.py` |
| Sizes (BF16) | blocks 785.6 MiB (29.1 MiB each), merger 63 MiB (fc1 4608² 40.5 + fc2 4608×2560 22.5), patch_embd 3.4, pos_embd 2304×1152 (10.1 MiB as F32 in the mmproj); total 865.5 MiB | `mmproj-Qwen3.8-Flash-Next-BF16.gguf` header (Strata-data); checkpoint has the same 333 `model.visual.*` tensors |
| Same tower as HyperQwen's 27B | yes, except the projector width (5120 there): their timings carry over | both configs |
| Lossless pk12 on the tower | exponent entropy 2.63 bits; 160-value rows with spread ≤ 15: 98.6 % (64-value: 99.5 %); pk12-style size **75.7 %** (entropy-coded bound 66.4 %) | `bf16_exp.py` on the mmproj, 444M values |
| LM rotary | interleaved M-RoPE, sections [11, 11, 10] over 32 rotated pairs (head_dim 256 × 0.25); pair i takes stream i % 3 (t, h, w) | `config.json` `rope_parameters`; Strata `mrope.hpp` (ggml IMROPE) |
| Image positions | image at prompt position p, merged grid gx × gy: cell (x, y) gets t = p, h = p + y, w = p + x; text after it continues at p + max(gx, gy) | Strata `generate.cpp` GENI path (mtmd's rule) |
| Image tokens | `<\|vision_start\|>` 248053, `<\|vision_end\|>` 248054, `<\|image_pad\|>` 248056; the template emits **one** pad per image (`Picture N: <\|vision_start\|><\|image_pad\|><\|vision_end\|>`) — the server expands it to (gh/2)·(gw/2) pads | `chat_template.jinja`, `tokenizer.json` |
| PLE / n-gram at image cells | Strata keeps token id 248056 in the n-gram hash for image cells | Strata `generate.cpp` (`qwen4exp.ple.image_token_id`) |
| Preprocessor | `Qwen2VLImageProcessorFast`, shortest_edge 65,536 px, longest_edge 16,777,216 px (up to 16,384 image tokens), mean = std = 0.5 | `preprocessor_config.json` |
| Token caps elsewhere | Strata GPU default 1,024 image tokens (#3690: unclamped became 93,700); HyperQwen 2,048 | Strata `server.py` `Vision.DEFAULT_MAX_TOKENS`; HyperQwen `launcher_common.sh` |
| Our engine today | rope angles from `prm[0]` (decode `attn_prep*`, flashnext.cu) and `rope_cs_rows(p0)` (prefill.cu:531) — the same value is the cell index for masks / QSA windows; BF16 m16n8k16 MMA already used (gdnc, prefill.cu:2303); dense GEMMs are f16 (hg5 / hg7); `request.rs` rejects media ("served text-only"); prompt cache keyed by `Vec<u32>` tokens only (prompt_cache.rs); expert-cache VRAM release used by prefill (`release_chunks`, prefill.rs:1131); MTP experts **not** pinned in the GGUF bundle (`BESPOKE_MTP_PIN` unset; 512 × 2.08 MiB EXL3 slots ≈ 1.04 GiB when pinned) | code at 6abdbf7 |

**Budgets (arithmetic, to be measured in V3 / V4):** workspace for N patches = f32 residual N·4.5 KiB + bf16 LN
out N·2.25 KiB + bf16 qkv N·6.75 KiB (the pixel input reuses it) + MLP in 2,048-row chunks 17 MiB + output rows
(N/4)·10 KiB + weight slots 64 MiB (2 × 29.1 for blocks; the merger's fc1 + fc2 = 63 MiB in the same region) + 8.5 MiB
patch / pos embeddings → **~154 MiB at 1,024 image tokens (4,096 patches), ~218 MiB at 2,048 (8,192)**. Compute
~5.4 / ~15.1 TFLOP → ~70-90 / ~190-250 ms at 60-80 TF; the copy is ~1.3 ms per block against ~2.6-9 ms of compute
per block, so it hides fully behind compute.

**Steps** (order: V0 → V1 ‖ V2 → V3 → V5 → V4 → V6 → V7 → V9; V8 last, opt-in). Depends on B5 (MTP parking) and A1.3
(MTP experts resident) for the preferred VRAM source, and reuses B2's ring pattern (copy stream, per-slot events).

- [ ] V0 **Reference and fixtures** (no GPU). CPU reference tower in `crates/model` (f32 math from BF16 weights): patch
      embedding (conv3d as a [1536 → 1152] linear), pos-embed bilinear interpolation of the 48×48 table to the grid,
      2-D vision rotary, 27 blocks, merger. Weights: check the mmproj's tensors equal the checkpoint's `model.visual.*`
      bit for bit (then the bundle reads the single mmproj GGUF through our reader). Fixtures: 6 images (photo, text
      screenshot, document scan, tiny, 1:8 aspect, > 16 MP); their `pixel_values` / grids from HF's processor once in a
      throwaway venv, and Strata's `strata-vision` embeddings as a second, independent cross-check (offline measuring
      tools, DESIGN §10).
- [ ] V1 **Preprocessing** (`sdk`, Rust, CPU): decode PNG / JPEG / WebP / GIF first frame (a permissive crate, pinned,
      `cargo deny`), EXIF orientation (Strata #1229), RGB; smart_resize to multiples of 32 within the token cap
      (`BESPOKE_VISION_MAX_TOKENS`, default 1,024 — Strata's; ≤ 2,048 allowed) and ≥ 65,536 px; bicubic resize as the
      HF processor does; (x/255 − 0.5)/0.5; frame doubled (temporal patch 2); patchify in merge-window order →
      [N, 1536] bf16. Gate: grids identical to HF's; pixel values within one uint8 step on every fixture.
- [ ] V2 **Tower kernels** (own CUDA): BF16 GEMM from the hg7 tile family with BF16 MMA and epilogues bias / bias +
      tanh-GELU / bias + residual add into f32; LayerNorm (f32 in, bf16 out); 2-D rotary on q / k in place; varlen
      bidirectional flash attention, head_dim 72 (padded to 80), one sequence per image; merger (LN, 2×2 gather, GEMM
      + exact GELU, GEMM). MLP in 2,048-row chunks. Gate: every block and the final rows vs V0's reference (cosine and
      max relative error recorded per fixture); resident weights for now.
- [ ] V3 **Streamed weights:** one pinned host allocation (blocks + merger, ~849 MiB), patch / pos embeddings resident
      in the workspace; two device slots in a 64 MiB region; a copy stream fetches block i+1 while block i computes
      (slot reuse waits on the slot's consumed event). Toggle `BESPOKE_VISION_STREAM` (1 default, 0 = whole tower
      resident, for the A/B only). Gates: output bit-identical to resident; encode time within +3 % of resident at
      1,024 and 2,048 tokens (HyperQwen's serialized copy: +12.5 %).
- [ ] V4 **VRAM source, nothing held between images:** the workspace is sized per image (budget above) and taken from
      (a) B5's parked MTP room (≈ 1.04 GiB in today's slots; 675 MiB if A1.3 adopts Strata's blob format) — B5's park
      trigger extended to any request with images, even with short text; else (b) `release_chunks` on the expert cache
      as prefill does, grown back after. Request order: encode (or cache hit) → free the workspace → prefill (the room
      goes to the prefill pool as B5 plans) → restore the MTP experts → decode. `BESPOKE_VRAM_LOG` lines at encode
      start / end. Gates: no OOM with an image on top of a 200k prompt; first decode round after an image prompt equal
      to a text prompt of the same length; text-only serving unchanged.
- [ ] V5 **Language-model side:** (1) the server expands each `<|image_pad|>` to the image's token count; (2) prefill
      scatters the encoder rows into the pad cells after the embedding gather (L-141); n-gram / PLE ids stay 248056
      (Strata) — and check what the PLE conv (`ple_conv_kernel_size` 4) reads at image cells against the reference;
      (3) **M-RoPE table:** device int32 [cells][3] (3 MiB at 262,144 cells), pointer fixed before graph capture, null =
      identity (text-only bit-identical); `rope_cs_rows`, decode `attn_prep` / `attn_prep_r`, the QSA indexer's rotary
      and the MTP layer's attention read the position of pair i from stream i % 3; masks, KV cells and QSA windows
      stay on cell indices; (4) the MTP layer's input at image cells: match Strata's choice, measure acceptance on
      image prompts. Gates: text-only byte compare (pfab) and decode fingerprints identical with the table path built
      in; one image case (~300 image tokens) KL vs the `crates/model` CPU reference LM fed V0's reference rows.
- [ ] V6 **Caches:** embedding disk cache keyed by sha256(normalized bytes, token cap, tower id), f32 rows (~10 MiB per
      1,024-token image), size-capped LRU — clients resend every image every turn, so only the first turn encodes.
      Prompt cache and live-sequence prefix match key on the image spans (start, length, hash) as well as tokens (two
      different images have identical pad runs; today's key is tokens only); checkpoints carry the spans so the
      rotary table is rebuilt on import.
- [ ] V7 **API:** accept `image_url` (data: URIs; http(s) with size / time limits), Responses `input_image`; per-request
      image count and byte limits; advertise vision in `/v1/models` and the llama.cpp-compatible props. Gates:
      `tools/serve_matrix.py` + new checks (OCR round-trip, two images in order, the same image twice, an image in a
      later turn hitting the cache, too many / too large refused cleanly), a Pi session with an image.
- [ ] V8 **Packed tower (opt-in, ledger) — format pf3z** (quant-study 06, R2; owner 2026-11-16: no reason not to):
      the host store in pf3z (measured on this tower: 70.3 %, ~849 → ~597 MiB; decode 452 GB/s on the 3090, bit-exact).
      Not huf (67.2 %, only ~27 MiB smaller, decodes at 209 GB/s) and not pk4 (76 %, no GPU advantage). Streaming:
      the copy stream moves packed blocks (~20.5 MiB) into one packed slot; a pf3z decode kernel writes the block into
      the BF16 slot the GEMMs read (~0.06 ms per block, ≤ 1.7 ms per image if not overlapped — overlap it on the copy
      stream); later, decoding inside the GEMM's B-operand load (ZipServ's fused GEMM) removes the BF16 slot. Variant:
      the whole packed tower resident in the MTP room for the encode (597 MiB + the ~154 MiB workspace ≈ 750 MiB ≤
      ≈ 1.04 GiB of today's MTP slots; not with a 675 MiB Strata-format MTP blob) — one bulk copy, no streaming.
      Gates: output bit-identical to the unpacked tower; encode time within noise at 1,024 / 2,048 tokens; host RAM,
      VRAM and copy bytes recorded.
- [ ] V9 **Measure and report** vs Strata's sidecar (`strata-vision`, elastic 2 GiB, 120 s idle): first-image latency
      (cold and repeat), VRAM held idle and during the encode, decode t/s after an image, text-only pf / ds unchanged
      (matched scripts), at 1,024 and 2,048 image tokens. LOG entries, HANDOFF §5, STATUS.

**Decided (owner, 2026-11-16):** the merged design above; image-token cap **default 1,024, configurable**
(`BESPOKE_VISION_MAX_TOKENS`). Encode speed is a priority — caps above 1,024 were slow in the owner's experience, so V2 /
V3 optimize the tower's speed at 1,024 and 2,048 tokens alike (attention grows with the square of the patch count).
Video (`<|video_pad|>`, temporal patches > 1) is out of scope until asked for.

