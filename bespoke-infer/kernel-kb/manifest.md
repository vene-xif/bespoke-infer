# Manifest — L-008 expedition (per-slot KV AutoQuant & named recipes, cherry-inkling2-vulkan, 2026-11-25/26)

Every file created or changed. Paths relative to `bespoke-infer/`.

## Tools — created

- `cores/cherry-inkling2-vulkan/tools/kv_autoquant.py` — forward+paired-KL scoring harness (bf16-KV refs,
  dump delete-after-score, rc retry + dump-size poll), JSON-lines records into `tools/autoquant_results.json`
- `cores/cherry-inkling2-vulkan/tools/sweep.sh` — batch runner (name|kv|rot|tail|tokens|chunk rows)
- `cores/cherry-inkling2-vulkan/tools/sens_table.py`, `gen_sens_sweep.py` — sensitivity table + axis list
- `cores/cherry-inkling2-vulkan/tools/kv_knapsack.py` — byte-knapsack over alpha-scaled axis KL
- `cores/cherry-inkling2-vulkan/tools/k2_gate.sh` (spec-check acceptance), `k3_gate.sh` (bench-depth + pool)

## Engine — changed

- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` — `NEAR_LOSSLESS` / `BALANCED` / `COMPACT` consts +
  recipe names in `KvCfg::from_env`; `CHERRY_KV_GAUGE` toggle consumed in `seal_after`
- `cores/cherry-inkling2-vulkan/engine/shaders/kvarn_seal.comp` — `gauge` push field: Sinkhorn gauge
  renorm before the f16 axis casts (off by default; measured artifact of the KVarN re-check)
- `cores/cherry-inkling2-vulkan/src/main.rs` — serve `--kv` default `k6v6` -> `balanced`
- `configs/kv-recipes/{near-lossless,balanced,compact}.kv` + `README.md` — recipe specs
- `configs/shell-cherry-inkling2.toml` — serve `--kv balanced`
- `cores/cherry-inkling2-vulkan/engine/LOG.md` — L-008 entry

## kernel-kb

- `kernel-kb/records/2026-11-25_kv-autoquant-per-slot_attempt01.md` (new)
- `kernel-kb/records/2026-11-25_kvarn-tile-balanced-quantizer_deadend01.md` (postscript: rot+gauge re-test)
- `kernel-kb/deadends.md` (KVarN line: PS do-not-reopen)
- `kernel-kb/index.md` (+1 line)
- `kernel-kb/manifest.md` (this file)

## L-009 sparse attention at depth (2026-11-26)

new:
- records/2026-11-26_sparse-attention-metadata_attempt01.md (metadata kernel, adopted machinery)
- records/2026-11-26_sparse-score-topk-apply_attempt01.md (score/select/apply, rejected by speed)
- cores/cherry-inkling2-vulkan/engine/shaders/sparse.glsl (sparse constants + method ids)
- cores/cherry-inkling2-vulkan/engine/shaders/attn_meta.comp
- cores/cherry-inkling2-vulkan/engine/shaders/attn_score.comp
- cores/cherry-inkling2-vulkan/engine/shaders/attn_topk.comp
- cores/cherry-inkling2-vulkan/engine/shaders/attn_bg.comp
- cores/cherry-inkling2-vulkan/tools/sparse_eval.py
- cores/cherry-inkling2-vulkan/tools/sparse_screen.sh

changed:
- cores/cherry-inkling2-vulkan/engine/src/engine.rs (Sparse buffers/envs, sparse_meta_after, visit dispatch, set_sparse/probe APIs, checker slice-size clamp)
- cores/cherry-inkling2-vulkan/engine/src/kv.rs (meta_end clamps on truncate/attach)
- cores/cherry-inkling2-vulkan/engine/shaders/attn3.comp (spm mask/mass fields, chunk skip, V-phase skips, mass dump)
- cores/cherry-inkling2-vulkan/engine/shaders/attn_merge.comp (bg virtual chunk)
- cores/cherry-inkling2-vulkan/src/main.rs (sparse-probe subcommand, oracle mask, dumps)
- kernel-kb/index.md, kernel-kb/deadends.md (L-009 lines)

## L-010 vit-vision-tower expedition (cherry engine, 2026-11-26)

created:
- kernel-kb/records/2026-11-26_vit-vision-tower-streamed_attempt01.md
- cores/cherry-inkling2-vulkan/tools/vit_ref.cpp (pure-f32 ggml oracle, per-stage graph dumps)
- cores/cherry-inkling2-vulkan/engine/shaders/vit_patch.comp, vit_norm.comp, vit_rope2d.comp, vit_attn.comp, vit_ew.comp, vit_merge.comp, vit_unshuffle.comp
- cores/cherry-inkling2-vulkan/engine/src/vision.rs (mmproj Q8 repack into pinned host RAM, streaming pipeline, preprocessor)
- cores/cherry-inkling2-vulkan/engine/tests/vision/ (4 fixture pngs + 4 mtmd goldens + 2 inp_raw bit-exactness refs, ~12 MB)
- vision cases in engine/src/selftest.rs (`selftest --filter vision`)

changed:
- cores/cherry-inkling2-vulkan/engine/src/engine.rs (Card::new mmproj slot, vision_encode, img_rows embedding injection, vision accessors)
- cores/cherry-inkling2-vulkan/engine/src/kv.rs (Seq.spans: image-span-aware prefix reuse)
- cores/cherry-inkling2-vulkan/src/serve.rs (image jobs: encode at admission w/ disk cache, placeholder expansion, span-aware LCP, img_rows batches, spec gate, fork-evict-excludes-src fix)
- bespoke-infer/sdk/serve (Job.images, normalize_messages image extraction, AppState.vision, /models modalities), Cargo.toml (base64)
- kernel-kb/index.md, kernel-kb/deadends.md (L-010 lines)

---

# Manifest — L-011 expedition (two-level KV residency + mmv7 adoption, cherry-inkling2-vulkan, 2026-11-26)

Every file created or changed. Paths relative to `bespoke-infer/`.

## Engine — changed

- `cores/cherry-inkling2-vulkan/engine/src/kv.rs` — `HostSlots` (lazy 256 MiB chunks, eager-first for states),
  `Seq.{dstate,parked}`, `PPage/Parked`, `detach_slot` (zero-copy when a checkpoint covers len), `park`,
  `park_detached`, `unpark`, dedup pins (`hpage_of`/`hrefs`/`pin`/`unpin`), checkpoint state-slot headroom
- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` — `copy_pages_state` (single-submission batched DMA,
  replaces `copy_pages`), `host_arena` (own `RefCell` + alloc-only `Gpu` clone), grouped-MOE gate default ON
- `cores/cherry-inkling2-vulkan/engine/src/gpu.rs` — `impl Clone for Gpu` (shares device/queues, fresh pipes)
- `cores/cherry-inkling2-vulkan/engine/src/tune.rs` — mmv7 candidates default ON, CANDIDATES_VERSION 19
- `cores/cherry-inkling2-vulkan/engine/src/park.rs` — new: `check` (G4 park-check) + `bench` (bench-swap)
- `cores/cherry-inkling2-vulkan/engine/src/lib.rs` — `pub mod park;`
- `cores/cherry-inkling2-vulkan/engine/LOG.md` — L-011 entry

## Core — changed

- `cores/cherry-inkling2-vulkan/src/main.rs` — serve `--state-slots 32` / `--host-pages 4096` defaults;
  `park-check`, `bench-swap` subcommands; state-check rewritten for the two-level ladder
- `cores/cherry-inkling2-vulkan/src/serve.rs` — `Want`/`evict_one` ladder, `reserve_or_park`, takeover
  unpark/detach-attach + below-oldest-ckpt reset in `admit`, unpark log, MOE7 boot warm with drafter
- `configs/shell-cherry-inkling2.toml` — explicit `--state-slots 32 --host-pages 4096` + L-011 header

## kernel-kb

- `kernel-kb/records/2026-11-26_mmv7-batched-decode-cherry_attempt01.md` (new, adopted)
- `kernel-kb/index.md` (+1 line)

## 2026-11-27 L-019b mmv7 MOE grid sweep (cherry, gfx1030)

- `records/2026-11-27_mmv7-moe-waves-grid_attempt01.md` (new, adopted: waves=4 kept)
- `index.md` (+1 line)
- `deadends.md` (+1 line: in-process arm sweeps need AUX_NO_REPLAY=1)

## 2026-11-27 L-020a KVarN prefill key-split + fast paths (cherry, gfx1030)

- `records/2026-11-27_attn-pf-kvarn-prefill-key-split_attempt01.md` (new, adopted: grid.z key split + tile-axis LDS staging; 131k --chunk 512 prefill survives)
- `index.md` (+1 line)
- `deadends.md` (+1 line: unsplit KVarN attn_pf over the full key range wedges the ring)

### 2026-11-28 - L-020a follow-through: speculation+KVarN refused (drift fenced)
- `records/2026-11-28_spec-kvarn-verify-drift_attempt01.md` (new, open: full bisection evidence chain for the verify-vs-plain drift; next probes listed)
- `index.md` (+1 line), `deadends.md` (+1 line: speculation on KVarN pools stays refused)

## 2026-11-28 L-020a2 KVarN split bitplanes + attn3 axis hoist (cherry, gfx1030)

- `records/2026-11-28_kvarn-split-bitplanes-axis-hoist_attempt01.md` (new, adopted: N==5/6 two-plane code layout + Q*Ak/Q*Bk/Cv hoists; 131k decode -2.3..-5.2 % on every KVarN arm, KL/SNR bit-identical)
- `index.md` (+1 line), `deadends.md` (+1 line: fold per-tile subgroup partials only over the waves that stage the tile)

### 2026-11-28 - L-020a4b: speculation unrefused on KVarN pools (seal-tile-capped verify rounds)
- `records/2026-11-28_spec-kvarn-verify-drift_attempt01.md` (appended RESOLVED section: mechanism, direct observation, discriminator table, two falsified models, cost, gate table; status line + title updated)
- `index.md` (that record's line: open -> resolved, resolution summary)
- `deadends.md` (+2 lines: the `kv_tail` ghost-ring separation design ruled out by ring-window arithmetic; the L-020a3 "sealable tile" cap formulation)
- code trail (not KB files): `cores/cherry-inkling2-vulkan/engine/src/engine.rs` (`Engine::spec_rows_cap` + `seal_grid`, `run_cb` refuses a straddling spec=2 batch, `spec_attach`'s KVarN `ensure!` and `kvarn_pool()` deleted), `cores/cherry-inkling2-vulkan/src/serve.rs` + `src/main.rs` (round width uses the cap), `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-020a4b entry)

### 2026-11-28 - L-020a5: packed-FP16 LDS staging in gemm2 / attn_pf (rejected) + KVarN seal_lag default 256
- `records/2026-11-28_gemm2-attn-pf_fp16-lds-staging_attempt01.md` (new, rejected: ISA gate - zero packed FP16 instructions from the GLSL pattern)
- `index.md` (+1 line), `deadends.md` (+1 line: GLSL f16-vector tiles do not reach v_dot2_f32_f16 on ACO)
- code trail (not KB files): `cores/cherry-inkling2-vulkan/engine/shaders/gemm2.comp` + `attn_pf.comp` (FP16 specialization constants + f16 mirror tiles, default off), `engine/src/gpu.rs` (shaderFloat16 query + enable), `engine/src/engine.rs` (`gemm2_f16`/`attn_pf_f16` toggles, spec sites, KVarN `seal_lag` default 256), `engine/src/vision.rs` + `engine/src/selftest.rs` (spec arrays), `engine/LOG.md` (L-020a5 entry)

### 2026-11-28 - L-021c: QSA pos >= 2052 NaN / -3.402e38 hotfix (cherry, gfx1030)
- `records/2026-11-28_qsa-depth-tail-exp-nan-fix_attempt01.md` (new, adopted: tail-quad lane guards, invalid-key V staging, exp score gate; two selftest regressions)
- `index.md` (+1 line), `deadends.md` (+1 line: exact-zero |dlogit| cannot be reached by guard-only fixes because threshold-bin ties are atomic-order)
- code trail (not KB files): `cores/cherry-inkling2-vulkan/engine/shaders/qsa_sel.comp`, `attn_qsa.comp`, `engine/src/selftest.rs`, `engine/LOG.md` (L-021c entry)

### 2026-11-28 - L-024c: exact D-UNION QSA gather (rejected on speed)
- `records/2026-11-28_l024c-dunion_attempt01.md` (new, rejected: correct/GPUVM-safe seven-format parity; serial metadata makes the union chain 3.63x slower)
- `index.md` (+1 line), `deadends.md` (+1 line: serial full-capacity union bitmap scan)
- code trail (not KB files): `cores/cherry-inkling2-vulkan/engine/shaders/qsa_union.comp`, `attn_qsa_u.comp`, `attn_qsa.comp`, `attn_qsa_merge.comp`, `engine/src/engine.rs`, `engine/src/dspark.rs`, `engine/src/selftest.rs`, `engine/SPEC.md`, `engine/LOG.md` (L-024c entry; default-off toggle, no deploy)

### 2026-11-28 - L-025: unified decode polish (one adopted kernel, three rejected cells)
- `records/2026-11-28_l025-mmv6-wgs-clamp_attempt01.md` (new, rejected: q win eaten by attn_gate/o regression)
- `records/2026-11-28_l025-moe-pair-order_attempt01.md` (new, rejected: bit-exact but slower at 8/32 pairs)
- `records/2026-11-28_l025-dspark-attn-lds_attempt01.md` (new, adopted AV removal / rejected F16S: LDS 49 -> 36 KiB bit-exact, 24 KiB f16 cell neutral)
- `index.md` (+3 lines), `deadends.md` (+3 lines: WGS floor, pair order, f16 score matrix)
- code trail (not KB files): `cores/cherry-inkling2-vulkan/engine/shaders/dspark_attn.comp`, `mmv6.comp`, new `moe_pair_order.comp`, `engine/src/{engine,gpu,kv,tune,dspark,selftest}.rs`, `src/serve.rs`, `engine/LOG.md` (L-025 entry); deployed via `deploy/install.sh`

## 2026-11-30 decode auxiliary router promotion + GEMV prototype (cherry, gfx1030)

- `records/2026-11-30_router-max8-promotion_attempt01.md` (new, adopted: generalized exact wave64 selector, 142,784 bit-exact cases)
- `records/2026-11-30_router-gemv-max8-fusion_attempt01.md` (new, inconclusive: n=1 fused GEMV+max8 wins hot/cold; K-split no robust win)
- `index.md` (+2 lines)
- `cores/cherry-inkling2-vulkan/engine/shaders/router.comp` (promoted; no `.rs` or service changes)
- external wiring spec: `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/decode_aux_wiring.md`
- /tmp prototypes/logs: `/tmp/router_promote_test.c`, `/tmp/router_promote_diff.log`, `/tmp/router_gemv_opt_test.c`, `/tmp/router_gemv_opt_fused.comp`, `/tmp/router_gemv_opt_report.md`, `/tmp/router_gemv_opt_bench_final.log`, `/tmp/router_gemv_opt_p22_recheck.log`
- read-only bottleneck audit: `/tmp/decode_aux_bottleneck_audit.md`
- exhaustive prefill-n logs: `/tmp/router_promote_prefill_all_n.log`, `/tmp/router_promote_prefill_2048.log`

## 2026-11-30 attn_pf vec4 partial stores (cherry, gfx1030)

- `records/2026-11-30_attn-pf-vec4-partial-store_attempt01.md` (new, adopted: bit-identical partials, -8.9 % 4k / -5.2 % 16k isolated)
- `index.md` (+1 line)
- `cores/cherry-inkling2-vulkan/engine/shaders/attn_pf.comp` (epilogue only; no `.rs`, no service change)
- /tmp harness + logs: `/tmp/attn_pf_opt_test.c`, `/tmp/apf_promote/{parity,classify,verify2,mini}.sh`, `/tmp/apf_promote/*.log`
- read-only 4k prefill aux audit + harness: `/tmp/prefill_aux_audit.md`, `/tmp/prefill_aux_bench.c`
- mix_b Opt 1 (exact 9x256 output tiling): `cores/cherry-inkling2-vulkan/engine/shaders/mix_b.comp`, `cores/cherry-inkling2-vulkan/engine/src/engine.rs`, `cores/cherry-inkling2-vulkan/engine/src/selftest.rs`, `cores/cherry-inkling2-vulkan/engine/LOG.md`, this record + index line

## 2026-12-01 attn_qsa KVarN whole-row code image (cherry, gfx1030)

- `records/2026-12-01_attn-qsa-kvarn-code-row_attempt01.md` (new, refine: bit-identical, ~2.7x -> 1.0x per-key code read amplification; GPU A/B pending)
- `index.md` (+1 line)
- `cores/cherry-inkling2-vulkan/engine/shaders/kv.glsl` (kvn_codes_row / kvn_img_* / kvn_codes_q_row / kvn_apply8; kvn_unpack8 unchanged in behaviour)
- `cores/cherry-inkling2-vulkan/engine/shaders/attn_qsa.comp` (phase 1 KVarN branch + header comment)
- `cores/cherry-inkling2-vulkan/engine/shaders/attn_qsa_u.comp` (phase 1 KVarN branch)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-040 entry)
- no `.rs`, no engine wiring, no service change; phase 3 (V) untouched in both shaders

## 2026-12-02 Tier 2 non-GEMM prefill (cherry, gfx1030)

- `records/2026-12-02_tier2-nongemm-prefill_attempt01.md` (new, draft; no GPU run)
- `records/2026-12-01_roi15-persist-moe-gemm_attempt01.md` (ROI #15 result appended: bitwise exact, +422 ms, reverted)
- `deadends.md` (+1 ROI #15 line), `index.md` (+2 lines)
- `cores/cherry-inkling2-vulkan/engine/shaders/{x_quant3,conv_pf_fused,gemm2_gf,mix_fused,router_mrow}.comp` (new)
- `cores/cherry-inkling2-vulkan/engine/shaders/attn_pf.comp` (two-pass RT 21/42, spec id 6)
- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` (toggles, arms 19..22, rec_n key fix, wiring for all arms)
- `cores/cherry-inkling2-vulkan/engine/src/selftest.rs` (filters x_quant3, pf_ctrl_gf, pf_mix_fused, pf_router_mrow; attn_pf RT spec)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-056 entry)
- no service touched; no GPU benchmark run in this pass

## 2026-12-02 Tier 2 GPU selftest fixture fixes (cherry, gfx1030)

- `records/2026-12-02_tier2-selftest-fixture-fixes_attempt01.md` (new, draft; owner card log + static proof, no GPU run here)
- `index.md` (+1 line)
- `cores/cherry-inkling2-vulkan/engine/src/selftest.rs` (per-block Q8_1 compare, cgate `ldx = K`, mix_b pad+conv zero tail, router row guards)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-057 entry)
- no shader, engine dispatch, toggle, replay bit or service change; no GPU benchmark run in this pass

## 2026-12-02 Tier 2 winner promotion / loser removal (cherry, gfx1030)

- `deadends.md` (+4 rows: CTRL_GEMM, XQ3, CONV_PRECOMBINE_N, attn_pf RT=42), `records/2026-12-02_tier2-nongemm-prefill_attempt01.md` (GPU result appended), `index.md` (Wave E line added separately)
- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` (three defaults 1 with `=0` opt-outs; loser toggles/branches/arms removed; attn_pf pipe spec back to six words)
- `cores/cherry-inkling2-vulkan/engine/src/selftest.rs` (x_quant3 filter/fixture deleted; attn_pf RT spec removed)
- `cores/cherry-inkling2-vulkan/engine/shaders/x_quant3.comp`, `conv_pf_fused.comp` (deleted), `attn_pf.comp` (restored to HEAD, spec id 6 free)
- no service, bundle or GPU benchmark touched in this pass

## 2026-12-02 Wave E qkvr 4-row + grid.y=48 trim (cherry, gfx1030)

- `records/2026-12-02_pf-qkvr-4row-grid-trim_attempt01.md` (new, refine; static gates only, inconclusive)
- `index.md` (+1 line)
- `cores/cherry-inkling2-vulkan/engine/shaders/qkvr.comp` (head remap behind KV=0 + gy=48 guard, emu body guarded after barrier, contract comments)
- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` (`CHERRY_PF_QKVR_OPT` default 0, replay bit 25, `qkvr_rows` OR-term, `qkvr_trim_arm`, dispatch gy, rec_n arm mask)
- `cores/cherry-inkling2-vulkan/engine/src/selftest.rs` (`qkvr_rows_check` 30-case A/B/A+B matrix, head/emu/KV sentinels)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-058 entry)
- no service, bundle or GPU benchmark touched in this pass

## 2026-12-02 MoE-down ue4m3 LUT + TK=64 (cherry, gfx1030)

- `records/2026-12-02_pf-moe-down-lut-tk64_attempt01.md` (new, refine; static gates only, inconclusive)
- `index.md` (+1 line)
- `cores/cherry-inkling2-vulkan/engine/shaders/gemm_mmq_v5.comp` (FP4_HI -> UE4M3 LUT, IQ4NL pre-mask, three K-tail stage guards)
- `cores/cherry-inkling2-vulkan/engine/shaders/gemm_mmq_gu_q8.comp` (IQ2_XXS aux1 hoist)
- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` (`CHERRY_PF_MOE_DOWN_OPT` default 0, analytic LDS assert, replay bit 26, spec!=2/64-alignment gate, `spec` threaded through `gemm_moe`)
- `cores/cherry-inkling2-vulkan/engine/src/selftest.rs` (fmt-11 v5 TK32/TK64 twin in `gemm_mmq`, fmt 11 + TK twins in `iq2_iq4nl_dot4`, v5/TK64 down arms in `gu_fuse_q8`)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-062 entry)
- no service, bundle or GPU benchmark touched in this pass

## 2026-12-02 attn_pf int8 QK on packed-f16 PV (cherry, gfx1030)

- `records/2026-12-02_attn-pf-i8qk-pv16_attempt01.md` (new, refine; static gates only, inconclusive)
- `index.md` (+1 line)
- `cores/cherry-inkling2-vulkan/engine/shaders/attn_pf.comp` (spec 6: `GL_EXT_integer_dot_product`, Ki8/KSi8 LDS, guarded per-32 i8 q/K quantization, `dotPacked4x8EXT` score, f16 PV shared with arm 5)
- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` (strict `CHERRY_ATTN_PF_F16=6`, eff_word clamp unchanged, PV16 bit 28 for arms 5/6, new I8QK bit 29)
- `cores/cherry-inkling2-vulkan/engine/src/gpu.rs` (shaderFloat16 gate accepts explicit `=6`)
- `cores/cherry-inkling2-vulkan/engine/src/selftest.rs` (quantization-aware `pf_ref`, `pf_i8qk_case` with 6-vs-5 + CPU bands, zero/large K edges, fmt 1/1 + KVarN 16; filter `kv`)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-063 entry)
- no service, bundle or GPU benchmark touched in this pass

## 2026-12-02 cherry prefill ctrl Fusion A adoption + conv sliding arm (gfx1030)

- `records/2026-12-02_pf-ctrl-gf-post_attempt02.md` (new, refine; adopted)
- `records/2026-12-02_pf-conv-slide_attempt01.md` (new, refine; inconclusive, default 0)
- `index.md` (+2 lines), `deadends.md` (+1 Fusion B line)
- `cores/cherry-inkling2-vulkan/README.md` (two knob rows)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-069 follow-up + L-070/L-071)
- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` (Fusion B removal, default-on toggle, conv-slide gate/dispatch/replay bit 22, 2 new tests)
- `cores/cherry-inkling2-vulkan/engine/shaders/ctrl.comp` (modes 3/4 reverted)
- `cores/cherry-inkling2-vulkan/engine/shaders/conv.comp` (SLIDE constant + `conv_slide`)
- `cores/cherry-inkling2-vulkan/engine/shaders/gemm2_ctrl_down.comp` (deleted)
- no service, bundle or GPU benchmark touched in this pass

## 2026-12-02 cherry gu_q8 BSOA opt2 (gfx1030)

- `records/2026-12-02_gu-bsoa-opt2_attempt01.md` (new, refine; inconclusive, GPU gates pending)
- `index.md` (+1 line)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-072)
- `cores/cherry-inkling2-vulkan/engine/shaders/gemm_mmq_gu_q8.comp` (IQ2 LDS codebooks, `g_d` hoist, dwordx2 `xpre_load`, call-site guards)
- no engine, selftest, toggle, replay bit, VRAM or GPU benchmark change in this pass

## 2026-12-02 cherry prefill ctrl_down NORM_PROLOGUE adopted / down RM=4 deleted after regression (gfx1030)

- `records/2026-12-02_pf-ctrl-norm-prologue_attempt01.md` (refine; adopted on owner ABBA, default 1)
- `records/2026-12-02_pf-down-rm4_attempt01.md` (deleted: owner ABBA regressed gemm_down 290 -> 315 ms; dead-end row retained)
- `index.md` (down-RM4 line replaced by the dense K-quant REGX record; NORM line records adoption)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-073 adopted, L-074 replaced by the K-quant REGX landing)
- `cores/cherry-inkling2-vulkan/README.md` (NORM default 1; down-RM4 row removed; K-quant row added)
- `cores/cherry-inkling2-vulkan/engine/shaders/gemm2.comp` (NORM constant_id 13, SA scale staging, aliased X source)
- `cores/cherry-inkling2-vulkan/engine/shaders/ctrl.comp` (modes 3/4, inv_rms-only writes)
- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` (NORM default 1, down-RM4 removal, dense K-quant flag/bit 31/XQ2 widening/whitelist tests)
- no GPU dispatch, benchmark, service or bundle change in this pass

## 2026-12-02 cherry dense K-quant REGX + down-RM4 rollback (gfx1030)

- `records/2026-12-02_dense-kquant-regx_attempt01.md` (new, draft; inconclusive, GPU gates pending)
- `records/2026-12-02_pf-down-rm4_attempt01.md` (deleted; regression 290 -> 315 ms)
- `deadends.md` (+1 line for the down-RM4 regression)
- `index.md` (+1 line, +1 amended line)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-073 owner ABBA/default flip, L-074 replaced)
- `cores/cherry-inkling2-vulkan/README.md` (NORM_PROLOGUE default 1, DOWN_RM4 removed, DENSE_KQUANT_REGX added)
- `cores/cherry-inkling2-vulkan/engine/shaders/gemm_mmq_v5.comp` (KQREGX spec 13, REGX_FMT whitelist, Xsum record load, structural Xsum LDS drop)
- `cores/cherry-inkling2-vulkan/engine/shaders/xq2_transpose.comp` (160-B record, canonical sum at +144)
- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` (CHERRY_DENSE_KQUANT_REGX default 0, bit 31, 160-B arena, 14-word spec on K-quant REGX, tests; rm4 removal)
- `cores/cherry-inkling2-vulkan/engine/src/selftest.rs` (160-B XQ2 layout oracle now checks xsum)
- no GPU dispatch, benchmark, service or bundle change in this pass

## 2026-12-02 cherry dense K-quant REGX reverted after owner GPU regression (gfx1030)

- `records/2026-12-02_dense-kquant-regx_attempt01.md` (deleted; +40 ms on the owner's GPU)
- `deadends.md` (+1 row for the +40 ms regression; stale bit-31 clause in the RM4 row removed)
- `index.md` (dense K-quant row removed; NORM_PROLOGUE row kept)
- `cores/cherry-inkling2-vulkan/engine/LOG.md` (L-074 marked reverted, L-075 added, L-073 bit-31 cross-reference removed)
- `cores/cherry-inkling2-vulkan/README.md` (DENSE_KQUANT_REGX row removed; NORM_PROLOGUE default 1 kept)
- `cores/cherry-inkling2-vulkan/engine/shaders/gemm_mmq_v5.comp`, `xq2_transpose.comp`, `engine/src/selftest.rs` (restored to HEAD 003b960)
- `cores/cherry-inkling2-vulkan/engine/src/engine.rs` (flag, bit 31, 160-B arena, 14-word spec, whitelist and tests removed; NORM/bit 30 kept)
- verification: 100/100 shaders via glslc + spirv-val, release build clean, 54/54 CPU tests; no GPU run in this pass
