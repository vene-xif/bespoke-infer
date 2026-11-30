# Workplan: `cherry-inkling2-vulkan` QSA Correctness, Deep-Context Quality & Kernel Follow-Ups

*Created: 2026-11-30 · Core: `bespoke-infer/cores/cherry-inkling2-vulkan` · Baseline commit: `9b8e84e`*

---

## 1. Fixed in `9b8e84e` (Verified 100% Bit-Exact)

1. **Stale `b.nrm[0/1]` fed into QSA on `pass == 1` full-attention visits (`engine.rs:3009, 3022, 3151`)** — **FIXED**:
   - On `pass == 1` full-attention visits (`vl 5, 11, 17, 23` — 4 of 8 full-attention layers), `nrm[0..3]` points to `b.inp[0..3]`, not `b.nrm[0..3]`. All three QSA dispatches (`qsa_k` and both `qsa_q` sites) hardcoded `b.nrm[0/1].addr`, feeding stale vectors from the previous token/layer into both key accumulation and query scoring.
   - Confirmed aligned with upstream `v3t` training (`in_q`/`in_k`).
2. **Missing `rec.host_barrier(g)` before `rec.end` in `record_into` and `submit_rec`** — **FIXED**:
   - Added `TRANSFER/SHADER_WRITE → HOST_READ` barrier for `Place::Readback` (`HOST_CACHED`) staging and logits readbacks.
3. **Hybrid prompt cache overhaul (QSA + Dense VRAM KV)** — **FIXED & VERIFIED**:
   - Pageable host RAM + single reusable `Readback` staging buffer for `StateSnap`, `dstate`, `Parked.state`, and `QsaSnap` (`0 MiB` staging GTT at boot).
   - Window-trimmed `Full` checkpoints (`412.66 → ≤ 180 MiB`, `-56%`) + `Short` conv-only checkpoints (`3.66–4.8 MiB`) for instant `≤ 1056`-token same-slot rollbacks.
   - Byte-budgeted FlashStates-style eviction (`CHERRY_STATE_RAM_MIB`, default 4 GiB) — zero checkpoint starvation.
   - Verified 100% bit-exact (`selftest --filter ckpt`) across Dense VRAM KV, QSA + VRAM KV, and QSA + RAM KV (0 byte-diffs across `2.03 MB kc` and `1.18 MB kt`).

---

## 2. Open QSA Correctness & Deep-Context Quality Findings (Actionable)

### Reference Grounding (Official QSA vs Inkling v3)
- **Official QSA (Qwen3.8-Flash-Next)**: `r=4`, 4 Q heads, 1 shared K head, `d=128`, partial RoPE, `K = 2048` = **512 purely remote blocks** (no sink, no local). The `99.8` figure is Qwen's RULER score (`99.84%` full / `99.89%` QSA at `≤ 128k`), not Inkling v3 top-1 agreement.
- **Inkling 2 Mini QSA v3 (`v3t` artifact)**: NoPE + learned `w_head` + `sink=4, local=64` inside `K`. Published recall at `K=512` (`444` remote) is only `rem@444 = 61.9–84.3%`; **Strata's recommended budget for Inkling v3 is `K = 1024` (`4,096` tokens total / `956` remote)**.
- Our Vulkan shader math is faithful to the Inkling/Strata reference; the quality gap comes from (a) `K=512` default vs Strata's `K=1024`, (b) `QW=1024` window overlap wasting `64–256` slots, (c) pre-`9b8e84e` `b.nrm` bug on 4/8 full layers, and (d) silent `qsa_ctx < ctx` shrink under VRAM pressure (no warning/assertion).

### P0 — Wasted Top-K Budget (`12.5%–50%` of selection slots discarded)
- **Where**: `engine/shaders/qsa_score.comp:127-128`, `engine/shaders/attn_qsa.comp:36, 76-78, 109`, `engine/src/qsa.rs:44-45, 161-163`, `engine/src/engine.rs:3189`.
- **Root cause**:
  - `attn_qsa.comp` unconditionally attends the exact trailing window `QW = 1024` tokens (`[kme, pos]`, `kme = (pos+1-1024) & ~31`, i.e. `256–264` blocks).
  - `qsa_score.comp` force-selects `local = 64` blocks (`256` tokens — strictly *inside* `QW = 1024`) with score `1e6`, AND scores the remaining `192` window blocks normally so they can also win top-K slots.
  - `attn_qsa.comp:109` (`valid = key < kme`) then discards every selected block inside `[kme, pos]` with **no re-selection**.
  - Result: effective remote budget is only **`256–448` blocks (`1,024–1,792` tokens)** instead of `512` (`2,048` tokens), and `qattn` over-provisions 7 chunks where 6 would suffice (~14% wasted gather work).
- **Fix**:
  1. Mask out all blocks with `4*b >= kme` (the unconditional `QW=1024` window) from `qsa_score.comp` / `qsa_sel.comp` candidacy (score `-inf`) and set default `local = 0` so **100% of `K` slots buy remote context**.
  2. Re-evaluate optimal `CHERRY_QSA_K` (e.g., `K=1024` = `4,096` remote tokens, still within `qsa_union`'s `kblk <= 1024` gate at `engine.rs:4573`) and `CHERRY_QSA_SINK` vs the official QSA reference spec.

### P0 — Unattributed QSA-Only Speculative Verify Drift (`W >= 2`)
- **Where**: Recorded in `engine/LOG.md:2342-2351` (reproduces with `CHERRY_QSA_UNION=0`; dense KV has `0/64` mismatches at the same widths).
- **Symptom**: At `W = 2/3/4` under QSA, `22/64` mismatches at depth 2040 and `27/64` mismatches at depth 32k (`W = 1` clean).
- **Suspects**:
  - Accepted verify rows' hidden states produced from a verify-row key set differing from solo-decode key set, and/or
  - Per-row `pos`-dependent `nblk_g`/`kme` crossing a 4-token block or 32-token `kme` boundary differently at `n=1` vs `n >= 3`.
- **Verification**: `spec-check deep32768 --prompt 32000 --steps 64 --widths 0,1,3` with per-row `sel[]` + `kc` dumps at `n=1` vs `n=3`.

### P1 — `CHERRY_QSA_DUMP` Diagnostic Still Dumps `b.nrm[0/1]`
- **Where**: `src/main.rs:1150` → `engine.rs:5254` (`nrm_row_read` reads `bufs.nrm[j]`).
- **Impact**: Now that `9b8e84e` fixed QSA to read `nrm[0/1]`, running `CHERRY_QSA_DUMP` verification will falsely mismatch layers `0..3` (`pass == 1` visits) until `nrm_row_read` captures the visit's actual `nrm` buffer (`b.inp` vs `b.nrm`).

### P1 — Latent Shader Bugs Found During Audit
1. **`attn_qsa.comp:82-84` wrong chunk index on past-end zero partial**:
   - Writes zero partial at `... * p.nch + c` instead of `... * p.nch + c + wbase` (line 86). Currently unreachable (`nu <= 66 < nch = 69`), but will clobber the next `(row, head)` partial if union window grid or `qattn` changes.
2. **`attn_qsa.comp:40, 221, 240` hardcoded 4-subgroup `red[3][4]`**:
   - Safe only under wave64; out-of-bounds under wave32 (add comment/guard or size to 8).
3. **`attn_qsa.comp:266` missing `p.tail_cap != 0u` guard**:
   - Present in `attn_qsa_u.comp:195`, absent in `attn_qsa.comp:266`.
4. **`attn_qsa_u.comp:2` misleading comment ("exact per-row D-UNION")**:
   - Actually attends the union superset (masked only by `key < kme_r`, not per-row `sel[]` membership). Either enforce per-row `rowmask` or document the superset semantics accurately (check interaction with P0 verify drift!).
5. **`engine.rs:3014` `qsa_k` decode grid provisioned 2×**:
   - `(k.n / 4 + 3) * 2` WGs while kernel indexes `b = pos0>>2 + gl_WorkGroupID.y` — half of WGs exit immediately (perf nit).

### P1 — Post-`9b8e84e` Deep-Context Evaluation Gate (To Run)
- Re-measure **QSA vs Dense KL & top-1 agreement** at `32k`, `64k`, and `128k` using `sparse-probe --modes dense,qsa` + `tools/sparse_eval.py kl` on `/mnt/dura/models/inkling2/g2/deep{32768,131072}.tokens` across:
  - Baseline post-`9b8e84e` (`K=512, local=64, sink=4`)
  - Window-excluded `qsa_score` (`QW=1024` masked out, `local=0`)
  - `K=512` vs `K=1024` vs `K=2048` (and sink pinning for 21k system-prompt tool schemas).

---

## 3. Non-QSA Kernel Follow-Ups (Tracked)

1. **Latent `ksigns` LDS bug at `WAVES=1` (`mmv6.comp:323`, `mmv6_moe_dedup.comp:238`)**:
   - `if (t < 128u)` leaves `ksigns[64..127]` uninitialized in LDS when `WAVES=1` (`WGS=64`).
   - 1-line fix: `for (uint i = t; i < 128u; i += WGS) WT[KS_OFF + i] = U32(p.tabs).v[T_KSIGNS + i];`.
2. **`IQ3_XXS` / `IQ2_S` load-time SoA repacking (`+0.00%` VRAM)**:
   - Spec ready: `iq3xxs_repack_spec.md` + validated `mmv6_soa.prototype.comp`.
   - Microbench verified 20/20 bit-identical on both `IQ3_XXS` & `IQ2_S`, `+21.6%` on `KO=2` load+LUT (`71.9% → 87.4%` of null ceiling) and `+6–7%` end-to-end on `gate_up` (`n=1/4/8`).
