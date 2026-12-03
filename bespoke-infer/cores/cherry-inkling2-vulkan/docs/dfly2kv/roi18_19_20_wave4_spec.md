# Wave-4 ROI #18 + #19 + #20 — implementation spec (`cherry-inkling2-vulkan`, gfx1030)

Status: READ-ONLY SPEC (this file is the contract; no repo file was touched to write it).
Date: 2026-12-01. Target: `bespoke-infer/cores/cherry-inkling2-vulkan` on CHERRY (RX 6900 XT,
`gfx1030`, RADV NAVI21, 507.1 GB/s measured DRAM ceiling, 128 MB Infinity Cache, 80 CUs —
`bespoke-infer/kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md`).

The three wins are the final Wave-4 items:

- **#18** Cold-DRAM per-tensor tune + `q`/`gate` tune-key split + a `Q4_K` arm for the `dot4` family
  (the `Q4_K` `attn_q`/`attn_gate` layers are the only dense ≥ 512-row shapes still stuck on
  `mmv6`/`mmv3` at decode/verify batch — `mmv7_q5_q6_dot4` covers fmt 4/5 only, `mmv7` covers fmt
  0..=5 but loses to warm-IC-tuned kernels on the shapes the cold tuner dislikes).
- **#19** `mix_a_conv_32.comp`: the wave32 twin of the deferred-conv mix (72 WGs on 80 CUs instead
  of the 9 × 256-channel WGs) so `mix32` composes with conv-folded visits, then flip `mix32_on()`
  to default ON.
- **#20** Fold the `qkvr` K/V arms (clip + Hadamard rotation) into `conv_kv_fused`, and fold the Q
  clip + `reltab` R-bias table into `attn3` — cutting 96 dispatches (2 × 48 attention visits per
  decode step) and their barrier epochs on the attn3 path, bit-exact, with the unfused fallbacks
  kept for prefill / attn2 / QSA / emu.

## 0. Ground rules and shared harness

1. Read `bespoke-infer/kernel-kb/index.md`, `deadends.md` and `hardware/gfx1030/` before coding,
   plus records `2026-11-30_mmv7-q8-dot4_attempt01`, `2026-11-30_mmv7-q5-q6-dot4_attempt01`,
   `2026-11-30_mix-a-conv-fold_attempt01/02`, `2026-11-30_mix-b-exact-output-tiling_attempt01`.
   Every attempt (including rejected ones) gets a record per `kernel-kb/README.md` and an
   `index.md` line; a dead end gets a `deadends.md` line. Never rewrite earlier records.
2. One ROI at a time, one binary per A/B arm. Do not mix #18/#19/#20 wiring when numbers are taken.
3. Service hygiene (`docs/HANDOFF-2026-11-29-gfx1030-90pct-sprint.md` §2):

   ```bash
   systemctl --user stop inkling2-bespoke.service
   trap 'systemd-run --user --unit=inkling2-bespoke.service --collect \
     /home/vene/.local/bin/inkling2_bespoke fg; systemctl --user is-active inkling2-bespoke.service' EXIT
   export DISPLAY="" WAYLAND_DISPLAY=""
   flock /tmp/cherry-inkling2-gpu.lock <gpu command>
   ```

   Lock for microbenches/selftests; for full-model gates keep the service stopped for the whole run.

4. Constants (`engine/src/engine.rs`, `engine/src/model.rs`): `D = 2304` (72 × 32 = 9 × 256),
   `NMAX = 2048`, `CONV_C = 6656`, 48 logical layers → 48 attention visits/decode step, head
   `output.weight` is Q5_K `201024 × 2304`. Format ids (`engine/shaders/dq.glsl`): 0 F32, 1 BF16,
   2 Q8_0, **3 Q4_K (144 B / 256 weights)**, 4 Q5_K (176 B), 5 Q6_K (210 B), 6..9 IQ2/IQ3,
   10 IQ4_NL, 11 NVFP4. Q4_K block (`dq.glsl:96-104`, `mmv7_q5_q6_dot4` FMT=4 arm):
   `d` at +0, `dmin` at +2, 6-bit scales/mins at +4 (12 B, sub-block `cc = g & 7`), nibbles at +16
   (128 B): 32-value group `g` reads bytes `+16 + 32*(cc>>1) + l0`, half `hi = cc & 1` (even
   sub-block = low nibbles, odd = high nibbles), payload `0..15` (exact i8 — `gemm_mmq.comp:97`).
   NOTE: `kernel-kb 2026-11-30_mmv7-q5-q6-dot4_attempt01` "When not to apply" says Q4_K needs
   "per-8 scales" — wrong for this format: the repo CPU twin (`gguf_dequant`) and `gemm_mmq`
   ("min term once per 32-value block", `gemm_mmq.comp:374`) both carry ONE scale/min per 32
   values. Cite `dq.glsl` in the record, not the old note.
5. Build + shader gate:

   ```bash
   cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml
   S=bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders
   glslc -O --target-env=vulkan1.3 --scalar-block-layout -I"$S" "$S/<shader>.comp" -o /tmp/roi1820/<shader>.spv
   spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/roi1820/<shader>.spv
   ```

   `build.rs` auto-compiles every `shaders/*.comp`; the pipeline name is the file stem
   (`Gpu::pipe`/`pipe_w32` → `crate::spirv::get(name)`, fixed 256 B push range on every layout —
   appending trailing push words is safe for sibling shaders that ignore them).
6. GPU shader-quality gate for every touched pipeline: run the filtered selftest with
   `RADV_DEBUG=shaderstats`; record `VGPRs`, `spills`, `scratch`, LDS, occupancy. Acceptance:
   **0 spills, 0 scratch** and no occupancy regression vs the pre-change numbers (record both).
7. Correctness gates on the final candidate binary (default env unless stated):
   full `selftest --device 03:00.0` (currently 0 FAIL incl. vision 6/6), the new filters named
   under each ROI, and `spec-check` with 0 mismatches on `ref/long` and `g2/deep131072`
   (`--widths 0,1,3,7`; full `--widths 0,1,2,3,4,7` on the final binary).
8. KL harness (only where the change is NOT bit-parity — #18 dot4 outputs carry Q8_1 activation
   quantization, #19 wave32 uses a different reduction tree, #20 must be bit-exact and needs no
   KL beyond confirmation):

   ```bash
   DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL forward short.tokens --out ref.f32   # baseline binary
   DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL forward short.tokens --out cand.f32  # candidate
   python3 engine/tools/cmp_logits.py ref.f32 cand.f32 200058 short.tokens
   ```

   Gate (same bar as the L-037/L-038 promotions): 0 non-finite rows, mean KL ≤ 2× reference
   self-noise, top-1 ≥ 96 %, ΔNLL ≤ 0.02; the dot4 promotions historically measured KL ≈ 1e-6.
9. Performance gate: paired `bench-ram 32768` A/B, arms alternating, **3+ reps** of
   `--steps 24 --warm 4`, identical env, binaries from adjacent commits. Report medians + delta;
   never claim a win from one run or a microbench. Ground rule 4 adoption bar: keep the default
   change only at **≥ +2 %** in-engine (#18 combined arms, #19 flip) / **≥ +1 %** (#20); otherwise
   the code lands behind its toggle, default OFF, recorded `verdict: inconclusive`.

   ```bash
   MODEL=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf
   QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin
   BIN=/tmp/roi1820/candidate
   DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL --device 03:00.0 --qsa $QSA --ram-kv \
     bench-ram 32768 --steps 24 --warm 4
   DISPLAY="" WAYLAND_DISPLAY="" AUX_PROF=1 $BIN --model $MODEL --device 03:00.0 --qsa $QSA --ram-kv \
     bench-ram 32768 --steps 8 --warm 2     # per-dispatch GPU table: qkvr/reltab/mix_* rows
   ```

10. Tune state is a bundle artifact: `~/.cache/cherry-inkling2/tune-03-00.0.json` (or
    `CHERRY_TUNE_DIR`). Never hand-edit; a candidate-set change bumps `CANDIDATES_VERSION` and
    regenerates. Every A/B that varies tuned choices uses a FRESH `CHERRY_TUNE_DIR` per arm and
    dumps the resulting JSON (`jq` the `v25-*` keys) into the record.

---

## ROI #18 — cold-DRAM tune, `q`/`gate` key split, `Q4_K` `dot4`

### 18.0 Context (verified in-tree)

- `K::mmv_l_q4` (`engine.rs:1852-1972`): the dot4 path is **untuned** — hardcoded pipeline specs
  `mmv7_q8_dot4 [NB, G, 4, 256, 64, 4, 1, 0]` / `mmv7_q5_q6_dot4 [..., t.fmt]` at
  `engine.rs:1897-1899`, grid `ceil(rows/16)` (RPW 4 × WAVES 4). q4 eligibility: dense, `!acc`,
  `!emu`, `!pf`, `rows >= 512`, `n in 1..=8`, fmt 2 (K % 32) or fmt 4/5 (K % 256), plus
  `xq_pre == 0 || t.k() == D`.
- `attn_q.weight` and `attn_gate.weight` share one tune key (same fmt/K/M/row_bytes, `nb`) —
  `crate::tune::key` (`tune.rs:139-151`) has no role dimension, so one cached `Choice` serves both,
  and the `mmv6_min_wgs` rewrite (`tune.rs:33-49`, applied only under `label == "q"`,
  `engine.rs:1937`) is bolted on top of a choice tuned for neither dispatch reality.
- The tuner times 8 back-to-back dispatches of the SAME tensor (`tune.rs:243-298`); for
  0.7-8 MB dense weights dispatches 2..8 are Infinity-Cache hits (that exact mechanism motivated
  `CANDIDATES_VERSION` v22/v23 — `tune.rs:113-127`; comment at `tune.rs:297` is wrong: the mean
  INCLUDES the cold run). In-engine these tensors are re-read once per step behind ~3 GB of MoE
  traffic → cold DRAM is the reality.
- `Q4_K` fmt 3 passes `mmv6_fmt` but not the dot4 gate → the 3+3 decode/verify `attn_q`/`attn_gate`
  Q4_K visits run `mmv6` (n = 1) / `mmv3` (nb > 1) instead of the 441-480 GB/s dot4 class.
- The FMT=4 (Q5_K) arm of `mmv7_q5_q6_dot4.comp:112-128,158-168` is the exact template: per
  32-value group one `sc/mn` pair, 8×`dotPacked4x8EXT`, `acc = fma(dsum, d*sc*dx, acc) −
  (dmin*mn) * sum(x)` from the Q8_1 `sum` field (x_quant layout, `load_xq`).

### 18.1 Files (only these may change)

`engine/shaders/mmv7_q5_q6_dot4.comp`, `engine/src/tune.rs`, `engine/src/engine.rs`,
`engine/src/selftest.rs`, new `engine/shaders/ic_evict.comp`.

### 18.2 Task A — `q`/`gate` key split (`tune.rs` + `engine.rs`)

1. `pub fn key(t, moe, nb, situ)` → `pub fn key_t(t, moe, nb, situ, tag: &str)` appending
   `if tag.is_empty() { "" } else { format!("-{tag}") }`; keep `key()` as a thin wrapper
   (`key_t(..., "")`) so MoE/prefill call sites are untouched.
2. `Tune`/`choice` plumbing: `choice_s(t, moe, nb, situ, tag)`; `choice()` keeps its signature
   (`tag: ""`). In `K::mmv_l_q4`/`mmv_l` the tuned call becomes
   `self.choice_t(t, false, nb, match label { "q" => "q", "gate" => "gate", _ => "" })`.
   Only `q`/`gate` are tagged — every other dense role keeps its shared key (do NOT inflate the
   key space: `attn_rel` is already shared across 48 visits/step per fmt, LOG L-004).
3. Bump `CANDIDATES_VERSION: 24 → 25` (both keys re-tune once, unchanged shapes replay after).

### 18.3 Task B — cold-DRAM timing in `tune_one`

1. `tune_one` gains `evict: Option<(u64, usize)>` (device region to stream-read between timed
   dispatches; the engine passes the card weight arena: extend `CardWeights` with
   `pub evict: (u64, usize)` set in `model.rs::upload_card` from the arena base + `bytes`
   (the arena holds all layer weights incl. ≥ 160 MB of expert weights), forwarded through
   `choice_s`). `None` or `bytes < 132 * 1024 * 1024` → warm timing (current behaviour).
2. New shader `engine/shaders/ic_evict.comp` (local_size 256): push `{ uint64_t addr; u64 words;
   uint64_t sink }`; grid-stride `U32` loads, `acc` in registers, `if (acc == 0xB5AC1F1Fu32)
   stf(p.sink, 0, bits)` — a store the compiler cannot dead-strip but that never fires. One
   dispatch reads `min(bytes, 192 MiB)` (≈ 0.40 ms at 507 GB/s, > the 128 MB IC + margin).
3. Cold mode is ACTIVE when `evict` is valid **and** `!moe && !situ && t.soa.is_none() &&
   t.rows() >= 512 && nb <= 8` **and** `CHERRY_TUNE_COLD != "0"` (default ON; `= 0` forces warm
   for the clean A/B). Interleave `evict; dispatch; evict; dispatch; …` (8 timed dispatches per
   candidate, evict NOT timed): after `rec.end/wait`, read the candidate pipeline's entry from
   `rec.profile` **by name** (the profile map holds one entry per recorded dispatch group; the
   current `prof.values().next()` must become a lookup keyed by the candidate pipeline — the
   implementer verifies keying with one shape before trusting the numbers).
4. Cost note for the record: cold mode adds ~8 × 0.4 ms per candidate ⇒ ~130 ms per shape;
   ~3-5 s added to a cold model load. Warm keys (MoE/situ/tiny-M) are unaffected.
5. `values.next()` fix and the evict plumbing are also a correctness fix for the warm path: keep
   it even when cold mode is off.

### 18.4 Task C — `dot4` as a tuned family (NB/WGS sweep, cold for `q`)

1. Choice encoding in `tune.rs` (`Choice` doc updated): `5000 + NBB * 16 + WAVES`,
   `NBB ∈ {1,2,4,8}` (xq rows staged per dispatch = the chunk size), `WAVES ∈ {2,4,8}`
   (WGS = 64 × WAVES). RPW = 4, SG = 64, XLD = 1 fixed (kernel-kb winner config; RPW/XLD may join
   a later candidate-set bump — out of scope).
2. `pub fn mmv7_dot4_choice(t, c) -> (Vec<u34> spec, (u32,u32,u32) grid)`:
   spec `[NBB, G = K/32, 4, 64*WAVES, 64, WAVES, 1, 0 (, t.fmt when t.fmt >= 3)]`, grid
   `ceil(rows / (4 * WAVES))` (exact ceil, no 32768 wrap needed at these grids).
3. Candidate set in `tune_one`, dense, `t.rows() >= 512`, `nb <= 8`, fmt eligible
   (`2 | 3 | 4 | 5` with the K constraints of 18.4.5): push `5000 + NBB*16 + W` for
   `W ∈ {2,4,8}` and `NBB ∈ {nb, nb/2}` (dedup; `nb/2` times the batch as TWO chunked dispatches
   through the kernel's `b0` — stores are row-disjoint so chunks cannot reorder bits).
   Timed on the engine's real tensor with the Q8_1 xq region filled by a synthetic `x_quant`
   call over the arena `x` (the tuner already stages `x`; quantize it once per shape, layout =
   `x_quant`: rows × `K/32` × 40 B, i8 + f16 d + f16 sum).
4. Engine wiring in `K::mmv_l_q4` (`engine.rs:1880-1910`): when `xq != 0`, look up
   `ch4 = self.choice_t(t, false, nb4, false, "dot4")`; if `ch4` decodes in `5000..6000` use its
   `NBB/WAVES` (loop `b0 += NBB` while `b0 < n`, pushing `b0` — the kernel already stages row
   `p.b0 + b` and clamps stores to `b < min(NB, n - b0)`), else the canonical
   `[nb4, g4, 4, 256, 64, 4, 1, 0]` single-dispatch fallback (bit-identical kernel choice; the
   fallback MUST stay reachable when the tune entry is absent, `CHERRY_TUNE_DOT4 = 0` forces it
   for the A/B). `mmv_pipe` is not involved (dot4 never flows through the 0/1..64/100../3000../4000..
   ladder; keep `mmv_eff` semantics untouched).
5. The `-dot4` tag keeps the dot4 choice independent of the `-q`/`-gate` fallback choice (a shape
   whose fallback stays `mmv6` can still carry a tuned dot4 chunk config, and vice versa).

### 18.5 Task D — `Q4_K` arm (`FMT = 3`) in `mmv7_q5_q6_dot4.comp`

Extend the existing shader (do NOT fork a file — the FMT constant already rides the engine spec
word; this is the kb-suggested "same trick" path):

1. Extraction block, next to `if (FMT == 4u)`:

   ```glsl
   } else if (FMT == 3u) {                 // Q4_K: 144 B / 256 weights
       uint cc = g & 7u, j = cc >> 1u, hi = cc & 1u;
       uint64_t blk = wr + uint64_t(g >> 3) * 144u;
       // scales identical to FMT == 4 (scale_min_k4 bytes at blk + 4/8, 6-bit cc indexing)
       ... same sc/mn decode as the FMT == 4u block ...
       ws[0] = f16_at(blk) * float(sc);
       wmn = f16_at(blk + 2u) * float(mn);
       [[unroll]] for (uint k4 = 0u; k4 < 8u; ++k4) {
           uint l0 = 4u * (k4 & 3u) + 16u * (k4 >> 2u);
           wp[k4] = (U32(blk + 16u + 32u * j + l0).v[0] >> (4u * hi)) & 0x0F0F0F0Fu;   // 0..15
       }
   ```

   i.e. the Q5_K arm **minus the `qh` bit-plane load**: 8 word loads, 8 shifts + masks per group.
   Payload `0..15` is exact signed i8 (like `gemm_mmq`'s Q4_K packing).
2. Dot loop: change the `FMT == 4u` test at `:158` to `FMT != 5u` — Q4_K uses the identical
   `dsum`/`fma − wmn * xsum` arm (one scale/min + one `xsum` per 32 values; the x_quant `sum`
   field is the only activation-side min-term input, no per-8 sums needed).
3. Engine gate `engine.rs:1874-1875` becomes
   `(t.fmt == 2 && mmv7_q8_dot4() && t.k() % 32 == 0
     || matches!(t.fmt, 3 | 4 | 5) && fmt_dot4_ok(t.fmt) && t.k() % 256 == 0)`
   with `fn mmv7_q4_dot4() -> bool { CHERRY_MMV7_Q4_DOT4 .map_or_else(|_| mmv7_q56_dot4(), != "0") }`
   (`mmv7_q4_dot4` folds under the same default-ON chain as `mmv7_q56_dot4`, `engine.rs:263-274`)
   and `fmt_dot4_ok(3)` → `mmv7_q4_dot4()`. `K::q4_pf` gate `(mmv7_q8_dot4() || mmv7_q56_dot4())`
   at `engine.rs:2029` gains `|| mmv7_q4_dot4()`. The head path (`engine.rs:4652-4667`) keeps its
   explicit fmt list (the shipped head is Q5_K; extend it only if a Q4_K head tensor appears).
4. Static gate: `spirv-val` green, `OpSDot` ≥ 8 in the FMT=3 specialization,
   `RADV_DEBUG=shaderstats`: 0 spills, LDS = the FMT=4 value, VGPRs ≤ FMT=4 + 4 (fewer loads
   than Q5_K — the plane load is gone).
5. Expected cold-DRAM (record as `latency_ms` from the in-engine AUX_PROF `q` rows, not a
   microbench): Q4_K `q` 3072×2304 (row_bytes 1296) decode n = 1 ~ 10-11 us/visit at
   ≥ 440 GB/s vs the mmv6 baseline; 3 `q` + 3 `gate` fmt-3 visits/step at decode, 12+ at
   verify. Bandwidth target ≥ 90 % of the Q5_K arm's (464-480 GB/s) since the payload is a
   strict subset of its work.

### 18.6 Gates for #18

- New selftest filter `mmv7_q4_dot4` (`selftest.rs::run` dispatch table, mirror the `mmv6`
  pattern): for every model tensor with `fmt == 3 && rows >= 512` (real `attn_q`/`attn_gate`
  bytes; dequant oracle = `bespoke_sdk_weights::gguf_dequant`, the CPU twin already imported at
  `selftest.rs:7`): CPU-side Q8_1-quantize a fixed synthetic x row block (same d = f16(amax/127)
  rule as `x_quant.comp`), dot in f64 → **relL2 < 1e-6**; engine dispatch at NB ∈ {1,4,8},
  WAVES = 4 vs the FMT=4 build harness → **row0 bit-identical across n = 1..8**, 0 NaNs
  (mirrors kernel-kb q5-q6 `tolerance` line).
- Full `selftest` (incl. `mix_a_conv`, `mix32`, `conv_kv_fused`, which the tune-key bump must not
  disturb: filters that tune shapes use FRESH tune dirs or their own arenas).
- Cold-tune attribution A/B: `CHERRY_TUNE_COLD=0` (fresh dir) vs `=1` (fresh dir), then
  `CHERRY_TUNE_DOT4=0` vs tuned dot4 choices, then `CHERRY_MMV7_Q4_DOT4=0` vs default ON —
  one paired `bench-ram 32768` set per arm (3 reps, medians) + the `jq` key tables.
- `spec-check --widths 0,1,3,7` on `ref/long` + `g2/deep131072`: 0 mismatches, max |dlogit| 0.00e0
  for EVERY arm (all widths run the same dot4/choice paths per binary; the W=0 vs W>1 parity is
  the gate, streams may legitimately differ from the pre-#18 binary since the kernel choice moves).
- KL vs the pre-#18 default binary on `short.tokens` + `long.tokens` (`cmp_logits.py`, §0.8):
  mean KL ≤ 2× self-noise, top-1 ≥ 96 %, ΔNLL ≤ 0.02, 0 non-finite. Expect ~1e-6 (Q8_1 path, the
  L-037 precedent).
- kernel-kb record `2026-12-01_mmv7-q4-dot4_attempt01` (+ one for the cold tuner attempt if the
  tuning change itself is rejected; `verdict` per §0.9).

### 18.7 Risks

- Cold timing is noisier (no IC averaging): keep the 8-dispatch mean, but a near-tie must prefer
  the CURRENT choice (tie-break: strictly `<`, unchanged) — flips on noise are how v23 got burnt.
- `q4_pf` regions serve all fmts unchanged (identical Q8_1 layout) — no push changes.
- Do NOT let the dot4 family leak into `mmv_eff` rewrite logic (`(100..4000)` range filters must
  not touch `5000..`; the q4 path returns before the tuned loop, so only `tune.rs`'s own
  `c >= 4000` ladders need the new range handled explicitly).

---

## ROI #19 — `mix_a_conv_32` + default-ON `mix32`

### 19.0 Context (verified in-tree)

- `mix32_on()` (`engine.rs:168-174`): doc says "Default ON; `CHERRY_NO_MIX32=1` opts out" but the
  code is `CHERRY_MIX32 == "1"` — currently **opt-in**. Reason it cannot be default:
  `K::mixes` (`engine.rs:2572-2580`) forces the wave64 pair whenever any `Mix.conv.is_some()` —
  `mix_a_conv` (`engine/shaders/mix_a_conv.comp`, grid `(n, D/256)` = **9 WGs at n = 1 on 80 CUs**)
  writes the `[rows][9][60]` partial layout, so a wave32 phase 2 (`mix_b_32`, stride = grid.x = 72)
  cannot read it and `mix_b_32` has no conv commit block at all.
- Deferred-conv visits (`PendingConv`, `engine.rs:910-918`; producers at `3672` post-attn and
  `3917` post-FFN, consumed at `3682/3685/4619`) are the DECODE steady state — the conv-folded
  mix is exactly where wave32's 72 WGs matter most.
- Templates: `mix_a_32.comp` (32-lane WG, lane t = slice channel `sl*32+t`, 60 products,
  `part[r][gl_NumWorkGroups.x][60]`, lane t stores tot[t] and tot[t+32] (t < 28));
  `mix_a_conv.comp` (NS/NQ spec constants → only `21 + NS*NQ` active products, verbatim conv
  helpers `xin/past/conv_row/commit/capture` from `conv.comp`, n = 1 inline commit, n = 2..8
  row-parallel read-only state, commit deferred to phase 2); `mix_b.comp` conv commit block
  (`cstate != 0 && r == 0 && nseq >= 2` → per-tile `commit()` of its own channels).
- Row-count invariance is the spec=2 contract for mix32 (fixed ascending 0..71 slice order in
  `mix_b_32`), NOT bit-parity with wave64 (`selftest` filter `mix32` checks exactly this).

### 19.1 Files

new `engine/shaders/mix_a_conv_32.comp`, `engine/shaders/mix_b_32.comp` (push + commit block
only), `engine/src/engine.rs` (`mixes`, `mix32_on`), `engine/src/selftest.rs`.

### 19.2 Task A — `mix_a_conv_32.comp`

1. `layout(local_size_x = 32) in;` + constant IDs 0 `NS`, 1 `NQ` (dispatch via
   `Gpu::pipe_w32("mix_a_conv_32", &[ns, nq])`). Grid `(D/32 = 72, n, 1)`: `sl =
   gl_WorkGroupID.x`, `b = gl_WorkGroupID.y`, channel `i = sl*32 + lane`.
2. Push = `mix_a_32`'s prefix (`st[6], q, part, tick, ns, nq, D`) followed by the EXACT
   `mix_a_conv` conv block (`cx, cy, cw, cstate, cdn, crw, cC, ccoff, csstride, cld, cnorm,
   cflags, ck, chist`) — `assert_eq!(push.0.len(), 176)` holds unchanged (the 176-B layout is
   already dispatched; the w32 pipeline just reads the tail).
3. Helpers `xin/past/conv_row/commit/capture` copied VERBATIM from `mix_a_conv.comp` (channel-local
   ⇒ `i` is now 32-wide; FMA contraction preserved by identical expression shape — the
   `mix-a-conv-fold_attempt02` lesson).
4. Per-WG body: `nrows = tick_n(tick)`; `b >= nrows` return; `seq/r0/nseq = row_*(tick, 0)` (the
   caller already guarantees a single gated run, same precondition that enables `conv: Some`
   today). n = 1: capture → `conv_row(0, 0, seq, 0, i)` → inline `commit` → mix (the only state
   reader of the dispatch). n = 2..8: WG `b == 0` captures the `chist` block;
   `xout = conv_row(r0 + b, r0, seq, int(b), i)`; `conv_state` read-only.
5. Mix partial (`mix_row` analogue): per-lane `float a[60]` products restricted to NS/NQ-active
   slots (inactive 0), `for k in 0..60 { a[k] = subgroupAdd(a[k]); }`, `subgroupElect` writes
   `red[gl_SubgroupID][k]` (the `red[4][60]` scratch with a trailing `barrier()` per the
   n≥2 row loop pattern), then lane t writes `part[(b * gl_NumWorkGroups.x + sl) * 60 + t]` and
   `… + t + 32` (t < 28) — **slice count = grid.x = 72, layout identical to `mix_a_32`** so
   `mix_b_32` reads it unchanged (the 60-slot addressing matches `mix_a_conv`'s active-value
   placement: slots `s*6+s2` / `36+s*4+qi`, inactive slots left unwritten exactly as today).
6. The row-parallel `b`-indexed partial index is `b`, NOT `r0 + b` (verify rows share the tick
   rows the phase-2 dispatch iterates; `mix_a_conv` uses the batch row `r` — keep `b` = batch row,
   identical semantics).

### 19.3 Task B — `mix_b_32.comp` conv commit block

1. Extend the push with the `mix_b` conv block verbatim (`cx, cdn, crw, cstate, ccoff, csstride,
   cld, cflags, ck`; `uint32_t pad` before the u32 run to keep 8-byte alignment) — the engine
   already builds the 180-B phase-2 push (`assert_eq!(b.0.len(), 180)`, `engine.rs:2632`) and
   dispatches it to `mix_b_32` today (256-B fixed pipeline push range); this makes the shader
   READ those bytes.
2. After the coefficient barriers, before the output store loop: `if (cstate != 0 && r == 0)` with
   `r = gl_WorkGroupID.y`, `nseq = row_nseq(tick, 0) >= 2` → `commit(r0, seq, nseq, c)` for the
   WG's single channel `c = sl*32 + lane` (loads before stores within the thread; verbatim
   `mix_b.commit` with `xin` incl. the `cflags` bit-1 routed-combine branch). The 72 slices cover
   `[0, D)` exactly once (D = 72 × 32), mirroring `mix_b`'s exact 9 × 256 partition argument
   (kernel-kb `2026-11-30_mix-b-exact-output-tiling_attempt01`).

### 19.4 Task C — `K::mixes` wiring (`engine.rs:2572-2650`)

1. Drop `&& ms.iter().all(|m| m.conv.is_none())` from the `w32` predicate.
2. Phase-1 loop: for a mix with `pc == Some` under `w32`, dispatch
   `pipe_w32("mix_a_conv_32", &[states.len(), nq])` on grid `(D/32, n)` with `self.mix_a_conv_32(...)`
   — a `PendingConv` push builder cloned from `K::mix_a_conv` (`engine.rs:2547-2569`) with the
   identical 176-B assert. Non-w32 + conv keeps `mix_a_conv` untouched.
3. Phase-2: unchanged pipeline choice per branch; the conv commit block rides the existing `b`
   push (zero engine change beyond step 1-2). A mix without conv keeps the zero block ⇒ `cstate
   == 0` ⇒ no commit.
4. `mixp` capacity is already sized for 72 slices (`n * 72 * 60` floats ≤ `NMAX*9*60`,
   `engine.rs:2560-2563` comment) — assert unchanged.

### 19.5 Task D — default-ON flip (separate commit, LAST)

```rust
fn mix32_on() -> bool { std::env::var("CHERRY_NO_MIX32").map_or(true, |v| v != "0") }
```

matching the doc comment; `= 1` restores the wave64 pair for the A/B. Only after the gates below
pass; land it as its own commit so a revert is one line.

### 19.6 Gates for #19

- `RADV_DEBUG=shaderstats` on `mix_a_conv_32` / `mix_b_32`: 0 spills, 0 scratch; VGPRs within
  `mix_a_32`/`mix_b_32` + 8; LDS unchanged (32-lane WG, `red[4][60]`).
- New selftest filter `mix_a_conv_32` (`selftest.rs`, clone `mix_a_conv_check`'s fixture at
  `:1793` and `mix32_check`'s w32 runner at `:1929`): reference = `conv.comp` mode 2 (grid 9×1)
  + `mix_a_32/mix_b_32`; fused = `mix_a_conv_32 + mix_b_32`, grid `(72, n)`. Gate: **conv
  artifacts bit-identical** (`b.x[0..n]`, committed conv_state, 11×CONV_C hist block, incl. the
  `cflags` 1 and 3 cases, `chist` on) AND **mix output bit-identical to the w32 unfused path**,
  plus row-count invariance (row 0 bit-equal between n = 1 and n = 4/8 runs at fixed ostride).
- Existing `mix32` + `mix_a_conv` filters stay green (they pin the wave64 fallback).
- `spec-check --widths 0,1,2,3,4,7` with the flip ON: 0 mismatches, max |dlogit| 0.00e0 (the
  wave32 tree is row-count invariant, so W=0 vs W>1 parity must be exact — this is the spec=2
  contract, not an approximation).
- KL vs the pre-#19 default binary (mix32 was OFF, so the default stream changes): §0.8 gate on
  `short.tokens` + `long.tokens`.
- Paired `bench-ram 32768`: same binary, `CHERRY_NO_MIX32=1` vs default ON, 3 reps each
  (isolates the flip); plus candidate-vs-baseline-binary. AUX_PROF `mix_a`/`mix_a_conv` GPU rows
  before/after. Adopt the flip at **≥ +2 %**; else default OFF + record.
- kernel-kb `2026-12-01_mix-a-conv-32_attempt01`.

---

## ROI #20 — fuse `qkvr` + `reltab` into `conv_kv_fused` + `attn3`

### 20.0 Context (verified in-tree)

Per attention visit (`K::visit_attn`, `engine.rs:3110-3180` + epoch code at 3170-3300):
`proj group L1071` → conv group `L1088` (`conv_kv_fused` mode 2 for `n ≤ CTL_GROUP_ROWS = 64`,
else mode 0 + mode 1) → epoch `L1117a` = `qkvr` (grid `(n, 64)` heads: 0..23 Q clip+τ+fwht+emu,
24..31 K clip+fwht, 32..39 V rmsnorm+fwht, 40..63 R clip) [+ qsa KBs/qsa_q] → epoch `L1117b` =
`reltab` (only `!pf`; grid `(n, 32, 3)` writes `tab[row][h][d] = Σ_{i<4} rv·bv − sink`, `d ==
extent` slot = `0 − sink`) + `kvq` + `kv_tail` → attn group `L1152` = `attn_pf` (prefill, inline
bias) / `attn_qsa` (QSA, reads `b.q` + `b.tab`) / `attn3` (decode; `S[h][k] = dot*ISD +
tab[r][3g+h'][min(pos−key, extent)]` at `attn3.comp:346-348`, Q staged at `:129`). 2 kernels ×
48 visits = **96 dispatches/decode step**; under `CHERRY_NO_ATTN_EPOCH` each is its own barrier
epoch; under `attn_ep` grouping (default, P2 3b) epoch A carries only `qkvr` on non-QSA visits →
48 full epochs + `reltab`'s dispatch slot inside epoch B.
Consumers of the prep outputs: `kvq`/`kv_tail` need **clipped+rotated** k/v (all paths);
`attn_pf` reads **clipped R** (qkvr before it); `attn_qsa`/`attn2` read clipped+rotated `q` and
`tab`; `attn_merge` undoes the output rotation (`rot`), unaffected. `attn3` never runs under
`emu` (gate `!self.emu`, `engine.rs:3621`) and never under `pf`/`qattn != 0` (branch order).

### 20.1 Files

`engine/shaders/conv_kv_fused.comp`, `engine/shaders/qkvr.comp`, `engine/shaders/attn3.comp`,
`engine/src/engine.rs` (visit_attn + `conv_kv_fused_mode`), `engine/src/selftest.rs`.
`reltab.comp` untouched (fallback).

### 20.2 Task A — `conv_kv_fused.comp`: K/V clip + rotation arm

1. **Retile to whole heads**: a workgroup covers 128 channels (one head) with 64 lanes owning
   dims `t` and `t + 64` — the EXACT `qkvr` lane partition (`clip_head`'s `vals[j]` at
   `i = t + 64*j`, `fwht`'s `(x0, x1)`). Grid `.x = 2 * (C / 128) = 16` (K head tile, V head
   tile), `.y` unchanged. Dynamic taps keep working (`hd = 128` → one head per WG, `c/hd` uniform).
2. Push appends (after `normk/normv`): `uint kv` (spec-folded 0/1 is impossible in push-only
   shaders — use a push word, dead via uniform branch), `uint rot` (bit 2 = rotate K, bit 4 =
   rotate V, exactly `qkvr`'s `rot & 2 / rot & 4`), `float thr` (`hp.qk_clip`), `float eps`
   (`hp.eps`). ≤ 256 B: current push ≈ 128 B + 40 B — verify and `assert_eq!` the new length.
3. Arm (only `kv == 1`, i.e. this engine intends the fusion for the visit — see 20.4): after the
   per-row `conv_out`/row loop (modes 0 and 2; mode 1 never writes `y` ⇒ no arm):
   - K stream: read back the two dims of the freshly written `y` row (or keep them in registers
     from `conv_out` — identical values), `ss = wg_sum(x0*x0 + x1*x1)` over the wave64,
     `f = clamp(thr/(sqrt(ss)+1e-6), 0, 1)`, store `x*f` (mul = 1.0 — K takes no τ, `qkvr`
     `clip_head(..., p.thr, 1.0)`); then the verbatim `qkvr.fwht` (`subgroupShuffleXor` 32..1,
     `1/sqrt(128)` constant) when `rot & 2`.
   - V stream: `s = 1/sqrt(wg_sum(x0²+x1²)/128 + eps)`; store `x*s`; `rot & 4` → same `fwht`.
   Copy `qkvr.clip_head` (nd = 128, usesc = false) and `fwht` verbatim — identical expression
   shape ⇒ bit-identical on this driver (the mmv6_proj_uber / mix-a-conv lesson). The 128-value
   reduction trees and per-dim butterfly sequences are position-independent once the lane
   partition matches, which it does by construction.
4. `commit`/`capture` untouched (they read `xin`/`past`, never `y`). Row order inside a WG is the
   existing loop order; clip is in place on `y` per row, `conv_out` of a later row reads `x` only
   ⇒ no reordering hazard (same argument as `mix_a_conv`'s row loop).
5. Gate: engine passes `kv = 1` only when the whole fusion predicate holds (20.4). With
   `kv = 0` the shader is today's kernel (retile only — channel-local math ⇒ bit-identical by
   construction, verified by the `conv_kv_fused` filter).

### 20.3 Task B — `qkvr.comp` K/V arm opt-out

Spec constant `constant_id = 0 KV = 1u`: with `KV = 0` the heads 24..39 branch is `if (KV != 0u &&
head < 40u && head >= 24u) { ... }` and the dispatch grid becomes `(n, 40, 1)` (Q 0..23, R
40..63 reindexed to 24..39? NO — keep the push/branch indexing, grid `.y = 64` is launch-latency
noise; simpler: keep grid `(n, 64)` and dead the branch; the WGs retire before any memory op.
Record the shaderstats delta). `KV` is part of the pipe spec key — separate cached pipeline.
Q + R (and the `emu` arms) stay verbatim: prefill's `attn_pf` and QSA's `attn_qsa` read the Q+R
output of this kernel.

### 20.4 Task C — `attn3.comp`: Q clip + inline R-bias table

Fused variant behind **spec constants** `constant_id 7 QB = 0u` (Q clip/τ/fwht at staging) and
`constant_id 8 TAB = 0u` (inline bias). Both fold whole arms (dead-stripped at 0 ⇒ the pipeline
is today's attn3 — invariant 9 pattern). Push appends (≤ 256 B; assert the new length in
`engine.rs` next to the `attn_qsa` 168-B assert):
`uint64_t qclip, rclip, relb, sink; float thr, rthr, alpha, floor_; uint full, rot;`

1. **Q arm (`QB = 1`)**: `QS` staging (`attn3.comp:129`) loads the raw projection rows. Add a
   one-wave64 pass (threads `t < 64`, before the staging barrier) computing per head `qh`
   (heads `3g..3g+2`): `tau = full ? 1 + alpha*log(max((pos+1)/floor_,1)) : 1`, the verbatim
   `clip_head` math with `qclip` scale pointer and `(t, t+64)` dims, then the verbatim `fwht`
   when `rot & 1`; results land in a `shared vec4 QCF[3][32]` staging buffer that the existing
   line 129 loads from (or clip in place on a private copy of the three heads). τ uses `pos`
   already read in `main()`. Redundant per-chunk-WG recompute is intended (cheap, deterministic).
2. **TAB arm (`TAB = 1`)**: before the key loop, one wave64 computes `rf[3] =
   clip factor * tau` for the three rel heads `3g..3g+2` — verbatim `qkvr` R-arm
   `clip_head(nd = 16, rclip + h*128*4)` lane pattern (lanes `t < 16` carry dims, `vals[1] = 0`,
   `wg_sum` over the wave64, `f*tau` mul order `(vals * f) * mul`) → `shared float RR[3][16]`
   (clipped r dims) and `shared float SK[3]` (`sink[row*24 + h]`). In the per-key lane, replace
   `ldf(p.tab, tabr + h*stride)` with `bias(h) = Σ_{i<4} rv4_i · bv4_i − SK[h]`, where `rv4_i` =
   `RR[h'][4i..4i+3]`, `bv4_i = V4(p.relb + uint64_t(dist) * 64u).v[i]`, `dist = min(pos−key,
   extent)`; for `dist == extent` the dot term is skipped (`bv` is the zero pad in `reltab`) —
   `acc` starts 0, then `− SK[h]`, EXACTLY reproducing `reltab.comp`'s summation order (`acc +=
   x.x*b.x; acc += x.y*b.y; …` per vec4, i = 0..3). No emu round (attn3 ⇒ `!emu`).
3. The old `p.tab` reads stay (arm `TAB = 0` fallback; the field keeps its meaning, push
   compatible with `attn2`).

### 20.5 Task D — engine predicate + fallbacks (`engine.rs`)

```rust
fn conv_kv_rope() -> bool { env "CHERRY_CONV_KV_ROPE" .map_or(true, != "0") }  // conv K/V arm
fn attn3_qb()     -> bool { env "CHERRY_ATTN3_QB"     .map_or(true, != "0") }  // attn3 Q+TAB arm
```

Early in the visit (before the conv group — all inputs are known there):

```rust
let afuse = conv_kv_fuse() && conv_kv_rope() && attn3_qb()
    && !self.emu && !(k.pf() || k.n >= 2 && pf_fam("attn")) && !attn_pf_off()
    && std::env::var("AUX_NO_ATTN3").is_err()
    && !(k.qsa && matches!(v.kind, Kind::Full(i) if self.qsa_slot_ok(i)));
```

- `afuse` ⇒ `conv_kv_fused_mode` pushes `kv = 1` (with `rot`, `thr`, `eps`), the `qkvr` and
  `reltab` dispatches are SKIPPED entirely, epoch `L1117a` group_open is emitted only if the qsa
  KB/qsa_q block runs (already conditional under `attn_ep`; make `L1117a`/`L1117b` group
  emission conditional on non-empty content so a fused visit collapses `L1088 | [kvq, kv_tail] |
  L1152`), `attn3` runs on `g.pipe("attn3", [sp.., kmax, 4, 1, 1])` (QB/TAB = 1) with the grown
  push (`qclip/rclip/relb/sink/thr/rthr/alpha/floor_/full/rot` from `lw` + `hp`, all constant per
  replay key — record as spec-independent push fields, the recorded CB freezes the values like
  `attn_qsa`'s qcache words).
- Not `afuse` ⇒ today's order verbatim, EXCEPT the `qkvr` spec becomes `KV` = 0 only when the
  conv K/V arm ran — which by the predicate above only happens on the `afuse` path, so the
  fallback `qkvr` keeps `KV = 1`. i.e. `kv = 0` whenever `qkvr` is dispatched (either the conv
  arm did K/V and `qkvr` runs only in the impossible case, or it didn't and `KV = 1`). Keep it
  literal: dispatch `qkvr` with `KV = 1` on every unfused visit; `KV = 0` is a dead-but-testable
  arm (`CHERRY_CONV_KV_ROPE=1 AUX_NO_ATTN3=1` must NOT fuse — the predicate refuses).
  `QSA` and `prefill` and `attn2` and `emu` paths therefore keep the full pair (fallback intact).
- `kvq`/`kv_tail`/`kv_commit`/`attn3` phase 2/3 unchanged. `attn_merge` unchanged.
- Dispatch/epoch accounting to verify with `AUX_PROF=1` (§0.9 table): `qkvr` 48 → 0 rows,
  `reltab` 48 → 0 rows at decode depth; barrier epochs: 48 full epochs (L1117a) disappear on the
  default `attn_ep` grouping (epoch B survives with kvq/kv_tail); with per-dispatch barriers
  (`CHERRY_NO_ATTN_EPOCH=1` order) the saving is the full 96 epochs. State both in the record —
  do not claim 96 measured epochs.

### 20.6 Gates for #20 — BIT-EXACT, the strictest bar of the three

- `RADV_DEBUG=shaderstats` on: `conv_kv_fused` (retile: occupancy may IMPROVE at 16 WGS; require
  0 spills, VGPRs ≤ qkvr-head-combined + 8), `qkvr` (KV arms), `attn3` at the deployed KMAX ×
  format specs (the S/VAD/VSC LDS must not grow; inline-bias VGPR pressure is the main risk — if
  spills appear, land `TAB` and `QB` as independent toggles and record which arm spilled).
- New selftest filter `conv_kv_rope` (fixture-clone of `conv_kv_fused_check` at `selftest.rs:1685`
  extended with a qkvr reference): fused (`conv_kv_fused` kv=1, retiled) vs `conv_kv_fused`(old)
  + `qkvr` K/V arms on the same kpre/vpre rows → **0 bit-differences** in `b.k`, `b.v` (both
  `rot` bit combos incl. `rot = 0`, full and SWA norms, mode 0 and mode 2, dynamic taps `hd = 128`
  and static, hist block unchanged).
- New selftest filter `attn3_qb`: attn3 with QB/TAB = 1 vs the reference chain (`qkvr` full +
  `reltab` + attn3 TAB/QB = 0) on the existing attention fixture set (`kv_check`-style pool/tail/
  KVarN/batch-plane sources) → **0 bit-differences in the `part` partial outputs**, cases:
  full (τ > 1) and SWA (τ = 1), `rot` 0/1, `dist > extent` keys (the `-sink` clamp path), n = 1
  and n = 4, chunk splits (multiple grid.x WGs must agree on the redundantly computed bias —
  deterministic by construction).
- Engine bit-exactness: `forward short.tokens`/`long.tokens` with the fused candidate vs the
  pre-#20 binary → `cmp_logits.py`: expect **bit-identical logits** (byte-diff the files; KL
  output must read `KL mean 0.000000 ... top1 100.00%`; any nonzero bit-diff = bug, not drift).
- `spec-check --widths 0,1,2,3,4,7` (0 mismatches, max |dlogit| 0.00e0) + full `selftest`.
- Fallback arms: `CHERRY_CONV_KV_ROPE=0`, `CHERRY_ATTN3_QB=0`, `AUX_NO_ATTN3=1`,
  `CHERRY_QSA`-armed deep visits (`sparse_probe ... --modes qsa` or a `serve` QSA turn) — each
  must reproduce the pre-#20 stream (spec-check inside the binary + bit-diff forward vs baseline).
- Paired `bench-ram 32768` A/B (§0.9): candidate ON vs baseline binary AND same-binary
  `CHERRY_CONV_KV_ROPE=0 CHERRY_ATTN3_QB=0`. Expect ≥ −0.5 ms/step at depth 32768 (96 launches +
  48 barrier epochs + the removed `tab`/`r` round-trips); adopt at ≥ +1 %.
- kernel-kb `2026-12-01_conv-kv-rope-attempt01` and `2026-12-01_attn3-inline-qb-attempt01`.

---

## Close-out checklist (all three ROIs)

1. Commits: #18 (A+B+C+D, one commit), #19 (A+B+C, then the D flip commit), #20 (A+B+C+D).
   `cargo build --release` 0 warnings between every commit.
2. Gates in the order of §0.9 per ROI; performance arms paired and alternating, 3+ reps, medians
   reported with env + binary hashes.
3. kernel-kb records + `index.md` lines + (if anything is rejected) `deadends.md` lines; engine
   `LOG.md` L-entries (append-only) with the verification tables, mirroring L-037/L-038 style.
4. Regenerate the sealed bundle's tune JSON by one clean load with the final binary (rule 2:
   regenerate, don't hand-edit); deploy only after the final binary passes the full gate list.
5. `engine/tools/` untouched; `/tmp/roi1820/*` throwaway harnesses deleted after the records
   quote their output.
