# Wave-2 ROI #10 + ROI #11 — implementation-ready spec

**Scope:** two wins in `bespoke-infer/cores/cherry-inkling2-vulkan`

- **ROI #10** — Eliminate tail & periodic stalls: (A) group the 8/step residual `copy(b.x → mbb.b[j])` into `o`'s epoch; (B) stabilize the `segment_cb` cache key so the `pfz` chunk count stops forcing a fresh command buffer every ~512 tokens on deep decode; (C) fold the pending `spec_flush_rewind` into the next pass's command buffer (and skip it when no rewind is armed); (D) cut the `topk` stage-2 tail (`0.072 ms` for the two dispatches, roadmap figure).
- **ROI #11** — `attn_qsa` load-path overhaul: the shader currently runs at `137 GB/s` (27 % of peak, `0.967 ms`, roadmap figure). Dedupe the phase-1 / staging / phase-3 cache probes, hoist `sel[]` block keys into LDS, compact the tag check, `[[unroll]]` the 16-iteration cached-K load, and add phase-3 V-load MLP under a hard **0-spill / 0-scratch** budget.

**This document is a specification only.** No repo file is edited by this task. All `file:line` anchors are against the tree read on 2026-12-01 (`cherry-inkling2-vulkan/engine`); shader edits are specified by function/constant as well, because another worker may move lines. The working tree had concurrent uncommitted edits in `engine.rs`, `selftest.rs` and `qsa_score.comp` when this spec was written — re-read the actual files immediately before implementing. Owner rules (`bespoke-infer/CLAUDE.md`, `kernel-kb/README.md`): read `kernel-kb/index.md`, `hardware/gfx1030/*`, `deadends.md` before writing kernels; every attempt gets a `kernel-kb/records/` entry and an engine `LOG.md` entry; no optimization lands without the oracle.

---

## 0. Baseline, machine, non-negotiables

| Item | Value |
|---|---|
| Device | CHERRY, RX 6900 XT, `gfx1030`, 80 CU, ~507 GB/s GDDR6, 128 MiB ILV, 16,368 MiB VRAM, RADV, Vulkan/`ash` |
| Production bundle/Recipe | unsloth UD-IQ3_XXS mainline GGUF; `--qsa <v3t indexer>` + `--ram-kv`, `CHERRY_KV` = the owner's `kvarn_hi`/KVarN recipe (`full=kvarn6:kvarn6,…,kvarn4:kvarn4;swa=f16:f16`), `CHERRY_QSA_CACHE_MIB=256`, `CHERRY_QSA_K=1024`, `CHERRY_QSA_QW=1024`; `CHERRY_ADAPTIVE_W=0` for deterministic gates (production 0.45) |
| Roadmap baseline (`e8fe3f0`) | warm 32k `spec-check`: `W=0` 17.2 ms/step, `W=1` 19.0, `W=3` 25.9, `0/64` mismatches; `bench-ram 32768` 16.88 ms/step. These are the roadmap's numbers, **not remeasured by this spec task**. |
| Gain targets | #10: `0.06–0.10 ms/step` steady-state **plus removal of the 10–30 ms periodic re-record spikes**; #11: `0.25–0.35 ms/step` at `W=0` and `W>0` |
| Wave | RADV/RDNA2 = 64-lane subgroups, 4 per 256-thread WG (`kernel-kb/hardware/gfx1030/subgroups.md`). Both shaders stay wave64 (`NSUB=4`); no wave32 claim. |
| Known dead ends (binding) | `kernel-kb/deadends.md`: (a) 2026-11-25 single-pass fused mix: batch-1 latency-bound, 1 WG/CU loses — grouping must not increase serial work; (b) 2026-11-27 in-process env-arm sweeps without `AUX_NO_REPLAY=1` measure the first recorded arm — use fresh processes; (c) 2026-11-28 grid-order-only QSA fixes and sharing row-0 `sel[]` across verify rows: neutral/inexact — this spec keeps per-row, exact selections; (d) 2026-12-01 native-format cache payloads rejected — hit path must stay the unpacked-f16 line; (e) 2026-12-01 per-visit push constants in recorded CBs rejected — new values ride spec constants or the tick block. |
| Zero-regression rule | Every win is behind a strict toggle, default OFF. Flip a default only on a paired, interleaved A/B win on the real full-model workload; flat or slower ⇒ leave opt-in and write a dead-end. |
| Gate order (per win) | G0 build + `spirv-val` + `RADV_DEBUG=shaderstats` (0 spills); G1 selftest; G2 losslessness (`spec-check` / `spec-mt`, KL only if a change is non-bit-exact); G3 paired wall A/B; G4 kernel-kb record + LOG entry; only then a separate default-flip commit. |

---

## 1. Common verification harness (exact commands)

All GPU commands run with the live service stopped, one GPU user, the exclusive lock, `AUX_PROF=0` for wall time:

```bash
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
M=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf
QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin
TOK=/mnt/dura/models/inkling2/g2/deep32768.tokens
systemctl --user stop inkling2-bespoke.service
trap 'systemctl --user start inkling2-bespoke.service' EXIT
flock /tmp/cherry-inkling2-gpu.lock bash -c '
  export AUX_PROF=0 CHERRY_ADAPTIVE_W=0 CHERRY_QSA_CACHE_MIB=256 CHERRY_QSA_K=1024
  export CHERRY_KV="<owner kvarn_hi string>"
  # arms here
'
```

Build / static:

```bash
cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml   # 0 warnings
cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib
cd bespoke-infer/cores/cherry-inkling2-vulkan/engine
for s in attn_qsa.comp attn_qsa_u.comp qsa_cache.glsl topk.comp; do
  glslc -O --target-env=vulkan1.3 -Ishaders shaders/$s -o /tmp/$s.spv || exit 1
  spirv-val --target-env=vulkan1.3 --scalar-block-layout /tmp/$s.spv || exit 1
done
```

**Selftest filter semantics (verified in `selftest.rs`, not the roadmap's stale names):** there is no `--filter attn` or `--filter qsa` case. Run

```
$BIN --model $M --device 03:00.0 selftest --filter topk        # topk_check: ties, NaNs, 2 rows, CPU top-32 oracle
$BIN --model $M --device 03:00.0 selftest --filter kv          # kv_check: all formats incl. f16(7)/KVarN, qsa_case, qsa_union_case, qsa_cache fixtures
$BIN --model $M --device 03:00.0 selftest --filter qsa_cache   # 3 recipes: (2,2), (14,14), (2,2 collide)
$BIN --model $M --device 03:00.0 selftest --filter qsa-cache-miss
$BIN --model $M --device 03:00.0 selftest --filter qsa-cache-collide
$BIN --model $M --device 03:00.0 selftest --filter qsa_qk
$BIN --model $M --device 03:00.0 selftest --filter ckpt        # park::check_ckpt, engine-level state moves (4/4)
```

Accept `0 FAIL` / `0 mismatches` / `0 bit-different`; no tolerance widening. If a new filter arm is added, prove it actually runs cases (count them in stderr).

Losslessness / performance:

```
# VRAM-pool QSA losslessness (primary; --ram-kv spec-check is not a supported arm in the shipped recipe:
# bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-deep-quality-plan.md §7.3). Run it also with --ram-kv and record the verdict,
# but a refusal/skip is NOT a green gate.
$BIN --model $M --device 03:00.0 --qsa $QSA \
  spec-check $TOK --prompt 32000 --steps 64 --widths 0,1,3,5,7 \
  --draft /mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf

# host-pool paired performance (production path for ROI #11's 137 GB/s figure)
$BIN --model $M --device 03:00.0 --qsa $QSA --ram-kv bench-ram 32768 --steps 64 --warm 8

# multi-turn gating for ROI #10-C (spec detach / rewind / prefix reuse)
$BIN --model $M --device 03:00.0 --qsa $QSA \
  spec-mt /mnt/dura/models/inkling2/ref/deep.tokens --steps 48 --width 3
```

`spec-check` must give `0/64` mismatches at each width with identical accept lengths and greedy stream. `spec-mt` must give all streams bit-identical and no failed problems. Any non-bit-exact arm additionally needs a 32k `forward`/`cmp_logits.py` KL pair (mean ≤ 1e-3, top-1 ≥ 97 %, 0 non-finite) against the dense-QSA-off dump; dump files under `/mnt/off/bespoke/g2/`, delete after compare.

Shader statistics (hard stop for ROI #11):

```
RADV_DEBUG=shaderstats $BIN --model $M --device 03:00.0 --qsa $QSA --ram-kv \
  bench-ram 32768 --steps 32 --warm 4
```

Capture `attn_qsa` (and `attn_qsa_u` if its spec vector changes) and `topk[0]/[1]`: require **0 spilled VGPRs, 0 scratch**, record VGPR/LDS counts per arm, and check the active-waves/CU number does not drop. `spirv-val` alone does not catch spills.

---

## 2. ROI #10 — Eliminate tail & periodic stalls

### 2.0 Diagnosis, from the code as read

**A. Residual copies (`engine.rs:3563-3567`).** `k.mmv_l(..., "o")` writes `b.opre`; at the first visit of each 6-layer block (`v.ip % hp.block == 0`) `k.copy(rec, &b.x, &mbb.b[v.ip/6], D)` copies the *old* residual into the bank. With 48 slots / 6 = 8 blocks per forward that is 8 copies/step. `o` runs outside a group (the L1152 group ends at `engine.rs:3540`; `attn_merge` is dispatched ungrouped at `:3544-3558`), so `Rec::dispatch` puts a full device barrier after `o` and `Rec::copy_at` (`gpu.rs:965-990`) puts another after the copy. The copy reads `b.x`, not `o`'s output `b.opre`; the two commands are independent and may share one epoch. `Rec` already documents exactly this rule (`gpu.rs:783-785`: "inside a group, dispatches AND copies are independent: no barrier between them").

**B. `pfz` key churn (`engine.rs:4259-4278`).** The key contains `pfz = (pf_chunks << 1) | pf_split`, where `pf_chunks = attn_chunk(nb, maxkeys.0, ckf_min()).1` whenever `pf_split || card.kvf.kvarn()`. `attn_chunk` (`engine.rs:176-181`): `nch_max = PART_BYTES/(n*8*392*4)`; `PART_BYTES = 256 MiB` (`:465`), so at `n=1` `nch_max = 21,399`, `ck = max(maxkeys/21,399, 512).next_multiple_of(256) = 512` for all depths below ~10.9 M keys. Hence on the production KVarN recipe `pf_chunks = ceil((pos+1)/512)`: it increments every 512 tokens (64 at 32k, 129 at 65k). **The production `--ram-kv --qsa` path does hit it**: `kvarn() == true` makes `pf_chunks` live, and `write_tick` feeds the current `maxkeys_full = max(pos+1)` into `segment_cb`. But `record_into` only consumes that chunk count in the `attn_pf` branch (`engine.rs:3467-3469`), and that branch is not taken by a QSA decode visit (`qattn != 0`, `:3473`). `pfz` is therefore a phantom key bit for these visits: each crossing records a full new CB (10–30 ms spike per the roadmap) and grows `c.cache` without bound. `shallow` / `nb` / `spec` / `arms` bits must stay: they separate the short-dense arm and tuned pipelines.

**C. `spec_flush_rewind` (`engine.rs:5730-5743`, `:6049-6080`, `src/serve.rs:525-530`).** On a pending partial-accept rewind, `serve` calls it before every tick. It writes `ctl[3]=1, ctl[4]=keep, ctl[SPEC_SLOT]=res`, then submits a dedicated rewind CB and blocks on fence 0 (`gpu::submit` + `gpu::wait`), then clears `ctl[3]` and `sp.rewind`. Speculative passes already carry a *guarded* rewind dispatch at their head (`engine.rs:4419-4432` → `dspark.rs:600-603,760,868`); it reads `ctl[3]` on device and early-returns when zero. Only plain (`spec=0`) ticks lack that head dispatch, which is why the out-of-band flush exists (L-014). "Skip when no rewind needed" is already partly true (the host checks `sp.rewind`), but the submission/fence pair costs wall time on the rare armed tick.

**D. `topk` (`engine.rs:4634-4644`, `engine/shaders/topk.comp:62-132`).** Stage 0: grid `(64, nout)`, 256 threads, 13 loads/thread over 200,058 logits → 64×32 partial pairs. Stage 1: grid `(1, nout)`, 256 threads, 8 partial pairs/thread, then **32 serial rounds**: each round scans 8 registers, calls `best_pair` (6 subgroup shuffles, LDS write/read by 4 subgroups, barrier), and all 256 threads mark the winner `SENT`. Both dispatches are ungrouped (one barrier each); `engine.rs:4634-4644` is the only production push site (`selftest.rs:661-669` is the test site). The roadmap attributes `0.072 ms` to the pair; split the profile before optimizing (§2.1-D).

### 2.1 Exact edits

#### A. Group `o` + copy into one epoch (toggle `CHERRY_O_COPY_GROUP`, default 0)

In `K::visit` (`engine.rs:3563-3567`) replace the bare `k.mmv_l(...)` / `if start { k.copy(...) }` with:

```rust
let group_o = std::env::var("CHERRY_O_COPY_GROUP").is_ok_and(|v| v != "0");
if group_o {
    rec.group_begin_t("o_copy");
}
k.mmv_l(rec, lw.get("attn_output.weight"), b.att.addr, b.opre.addr, false, "o")?;
let start = v.ip % hp.block == 0;
if start {
    k.copy(rec, &b.x, &mbb.b[v.ip / 6], D);
}
if group_o {
    rec.group_end(g);
}
```

Parse the env once (LazyLock, like `dense_wgs_min()`), not per visit. Invariants:

- `o` reads `b.att` (written by `attn_merge` outside the group, whose trailing barrier is still owed); the copy reads `b.x` (previous visit's conv/mix output). Neither reads what the other writes — the `Rec` group contract holds.
- The `group_end` barrier is the one the following post-attn conv / `PendingConv` needs; do **not** add the conv to this group (it consumes `b.opre` and `b.x`).
- `start` also flips `ConvIn.acc` (`:3572`) — unchanged. `AUX_NO_GROUP=o_copy` (and `AUX_NO_GROUPS`) must keep working as the debug escape hatch.
- Bit-exact by construction: only barrier placement changes; no dispatch order, push, or grid changes.

#### B. Drop phantom `pfz` for non-prefill CBs (toggle `CHERRY_CB_PFZ_STABLE`, default 0)

In `segment_cb` (`engine.rs:4259-4271`), compute the same prefill predicate `K::pf()` uses on the rounded bucket:

```rust
let pf = nb >= gemm_min() || multi;   // mirrors K::pf() for the bucket actually recorded
let pfz = if std::env::var("CHERRY_CB_PFZ_STABLE").is_ok_and(|v| v != "0") && !pf {
    0
} else {
    let pf_split = maxkeys.0 as usize > ATTN_PF_SPLIT_FROM;
    let pf_chunks = if pf_split || c.kvf.kvarn() { attn_chunk(nb, maxkeys.0 as usize, ckf_min()).1 } else { 1 };
    (pf_chunks << 1) | (pf_split as usize)
};
let key = ((m, nb, ob, multi, cands, spec, shallow, sparse, qsa, qsa_chain, dump), (pfz, qsa_union, dev, arms, runs1));
```

Conditions and checks:

- For `pf == true`, `pfz` is unchanged and still reflects the `attn_pf` `gz` computed at `:3467-3469` — no prefill contract change. For `pf == false` (all decode/verify visits, including QSA), no `attn_pf` grid is baked into the CB (`:3430` branch not taken), so collapsing `pfz` to 0 cannot change recorded work.
- Keep `shallow`, `spec`, `qsa_chain`, `qsa_union`, `arms`, `runs1` bits verbatim. Do not substitute a coarse *bucket* of `pf_chunks` for prefill: `ck`/`nch` reorder the `attn_merge` partials (L-022 acceptance band).
- Add an opt-in `CHERRY_CB_TRACE=1` debug print in `segment_cb`: one line on cache miss (`record new CB`), with `key`, `pos = maxkeys.0`, `c.cache.borrow().len()`. This is diagnostic only; no effect on the production path.
- Add opt-in `CHERRY_STEP_TRACE=1` in the `bench-ram` loop (`main.rs:1044-1061`): print `step,pos,ms` per step. G3 consumes it.

Proof requirement before adopting: with `CHERRY_CB_TRACE=1`, the unmodified arm must show a new CB at each 512-token boundary and the patched arm none past warm-up; if the trace contradicts the `§2.0-B` arithmetic, stop and re-diagnose instead of forcing the change.

#### C. Merge the pending rewind into the next pass (toggle `CHERRY_SPEC_REWIND_MERGE`, default 0)

Add to `Engine` a `rewind_armed: bool` mirror of `Spec::rewind` (or reuse it) and implement:

1. `spec_flush_rewind()` with the toggle on becomes **host-only arming**: if `sp.rewind`, write `d.ctl` words `[3]=1, [4]=keep, [SPEC_SLOT]=res`, set `sp.rewind = false`, and return **without submit/wait**. No `drain_seal`, no `reap_cb`.
2. `segment_cb` gains one key bit `rewind_armed = self.spec.as_ref().is_some_and(|s| s.rewind_armed)`; `record_into` prepends `d.rewind(c, rec, g)?` at its head (immediately before the existing `if spec != 0` rewind block at `:4418-4433`) when the bit is set. The kernel already guards on `ctl[3]`, so a replay of that CB with the flag cleared is a no-op; conversely the bit makes every armed CB variant distinct. Only **spec=0** segments need this; spec=1/2 already carry the rewind.
3. Clear `ctl[3]` after the consuming `gpu::wait` in `run_cb` (`:4806-4812`), not in `spec_flush_rewind`, so the flag survives until the CB has executed. `spec_off` keeps the existing synchronous `spec_rewind_flush` fallback when no following tick is guaranteed (also with the toggle on); `spec_clear_rewind` keeps clearing both host flag and `ctl[3]`.
4. `src/serve.rs:525-530` call site is unchanged (it just becomes cheap). Audit all `segment_cb` callers (`run_cb:4803`, `spec_round_begin:6009`, selftest/bench paths) for the new key bit; no caller may submit an armed CB with `ctl[3]=0` and then set it before execution.
5. Toggle off = today's byte-for-byte path (separate submit + wait). This is a correctness-sensitive control-flow change: `spec-mt` and `spec-check` are hard gates, not optional.

If the guarded-dispatch-in-CB design fails `spec-mt`, fall back to the lower-risk variant: keep `spec_rewind_flush` but prepend its cached rewind CB to the next `submit_many` (one submit, one fence) — never silently keep the separate submit+wait and call it an optimization.

#### D. `topk` stage-2 tail (toggle `CHERRY_TOPK_S2`, default 0)

Profile first: set `rec.tag = Some("topk0")` / `"topk1"` around the two dispatches at `engine.rs:4638`/`:4641` (tag is AUX_PROF-only, no CB semantics) and capture `AUX_PROF=1` with `--steps 64` at 32k. If stage 0 dominates the `0.072 ms`, do not touch stage 2; record that finding and stop.

If stage 2 is material, add a spec constant `layout(constant_id = 1) const uint S2MODE = 0u;` to `topk.comp`, pass `[STAGE, mode]` from both engine and `selftest.rs:661-669` pipe sites, and implement `S2MODE==1` only in the `STAGE == 1` body:

- Load the same 8 `(value, id)` pairs (`topk.comp:106-111`) but pack each into a sortable `uint64_t key = (uint64_t(sortv(v)) << 32) | (0xFFFFFFFFu - id)` plus the raw `float` value. Bitonic-sort the 8-key list **once** per thread (unrolled compare-exchange, ~19 stages), so `key[0]` is the thread's current best; keep a local cursor.
- In each of the 32 rounds, offer `key[cursor]` to the existing `best_pair` reduction (unchanged tie order: value desc, id asc, NaN last), write `p.vals`/`p.ids` exactly as `:125-126`, and advance only the cursor of threads whose head matched the winner. Exhausted threads offer `SENT`/junk id.
- Do **not** change the partial layout, `nwg`, row stride, tie rule, NaN handling, or the two-dispatch structure. Do not fuse into stage 0 (no grid barrier between dispatches).
- `S2MODE=0` must compile to the current code path (ACO dead-strips the new body) so the default binary stays bit-identical.

`selftest --filter topk` (ties at 5.0/4.98, NaNs, 2 rows, CPU oracle) is the hard correctness gate for both modes. If the sorted-hand version spills or loses the paired A/B, delete it and record the dead end rather than lowering the oracle.

### 2.2 ROI #10 correctness matrix

| Axis | Cases |
|---|---|
| A (grouping) | `CHERRY_O_COPY_GROUP=0/1`; `n=1` decode, `n=2..8` verify (`W=1,3,5,7`), multi-request decode (`n=4` two sequences), prefill chunk 64/512. Bank copy equals `b.x` bit-for-bit with `AUX_NO_GROUP=o_copy` arm. |
| B (CB key) | warm 32k and 65k; cross at least two 512-token boundaries (pos 32767→32768, 33279→33280); QSA on/off, KVarN and a block-format recipe, prefill chunks 64 and 512 (prefill must still re-record when `gz` changes). |
| C (rewind) | `spec-check` widths `0,1,2,3,4,7` (0/64), `spec-mt` all scenarios, `selftest --filter ckpt` (4/4), short/long/deep token files, partial accept (`keep < rows`) and full accept (`keep == rows`, no rewind arm). |
| D (topk) | `selftest --filter topk` both `S2MODE` values; `nout=1` greedy and `nout=W+1` verify rows; ties, NaN, negative/zero logits; `CHERRY_NO_TOPK=1` host path stays untouched. |
| Windows | Production wave64 only. |

### 2.3 ROI #10 paired A/B gate

Under `flock`, service stopped, `AUX_PROF=0`, fresh process per arm, ≥3 interleaved reps, medians:

1. **A/B-A/B/B/C/D individually** (`TOGGLE=0` vs `=1`), so a regression is attributable. Measure `bench-ram 32768 --steps 64 --warm 8` and warm `spec-check --prompt 32000 --steps 64 --widths 0,1,3` for each.
2. **Periodic-spike trace for B:** `CHERRY_STEP_TRACE=1 bench-ram 32768 --steps 1024 --warm 32` on both arms. Report count of steps above `median + 5 ms`, max step time, and CB-record events at the 512-token boundaries. Accept B only if the spikes vanish and no new CB is recorded on deep decode; steady-state median must not regress.
3. **Acceptance:** per-win ≥ `0.05 ms/step` (whole #10 target `0.06–0.10`) on at least one measured workload, no width regression > `0.05 ms/step`, all correctness gates green. A/B/C are bit-exact by construction — KL is not required; D changes only a sort order of already-sorted candidates, so `topk` selftest + `spec-check` are sufficient, but if any logit changes, run the KL pair before shipping.

---

## 3. ROI #11 — `attn_qsa` load-path overhaul

### 3.0 Exact hot-path inventory (as read)

`engine/shaders/attn_qsa.comp`, grid `(nch, 8, rows)`, 256 threads, `KMAX=512` keys per split (`attn_qsa.comp:40,55-59,95,112-124,295,318,380`):

| Load/probe | Site | Count per WG |
|---|---|---|
| `qsa_key` → `GI32(selb + (gs>>2)*4)` | `:67-70`, called in phase 1 (`:130`), V staging (`:320`), phase-3 KVarN path (`:391`) | up to 512 + 512 + 32 per WG: the same 128 block words read 3× (and 8 kv-head groups repeat it) |
| `qc_lookup` (phase 1) | `:144-165`, 8 ways × 2 `GU32` = 16 coherent loads per key, plus `qc_hash`/`row_epoch`/`qc_tag_lo` per key | up to 8,192 tag loads/WG |
| `qc_lookup` again (V staging) | `:323-340` | another 8,192 tag loads/WG — same epoch, same fills, same dispatch; pure duplication |
| Cached-K dequant | `:155-162`, 16-iteration serial `tail_row8` loop, 3 dot products per iteration | 16 per cache hit |
| V staging / accumulation | `:318-364`, `:380-414`; `VAD/VSC` LDS arrays, 16 keys/thread (stride 16), one dequant per key | 16 sequential dependent loads/thread |

`engine/shaders/attn_qsa_u.comp` already does the right thing for the union path: one `qc_lookup` in phase 1 stores `qset`/`qway` and V staging replays the way (`:103-130`). Use it as the correctness pattern; **do not change `attn_qsa_u.comp` in the first cut** (it is only active at `W=2..4` and is already deduped). `qsa_cache.glsl:41-47` is the shared `qc_lookup`; its two `GU32` loads short-circuit on epoch mismatch (most ways are invalid), so a wider loader is a secondary optimization, not the main win.

### 3.1 Toggle and spec wiring

New host helper (LazyLock, boot-time constant, strict `0..=15` bitmask):

```rust
/// ROI #11: bits 1/2/4/8 = BK-hoist / probe-dedupe / unroll16 / phase3-MLP.
/// 0 = shipped shader; invalid values = loud boot error. Never per-visit (CB replay freezes pushes).
pub fn qsa_load_opt() -> u32 { /* CHERRY_QSA_LOAD_OPT */ }
```

Pass as **spec constant id 11** (`QLOAD`) to `attn_qsa` at `engine.rs:3513`:

```rust
g.pipe("attn_qsa", &[sp[0],sp[1],sp[2],sp[3],512,4,qw,qc_on,qc_sets,qc_slo,qc_shi, qload])?
```

Ids 0-10 stay exactly as today (`engine.rs:3200-3211`, push stays 168 B). Update **every** `attn_qsa` pipe site in `selftest.rs` (`qsa_case` around `:2955-2958`, `qsa_cache_case` around `:3221`, `qsa_union_case` around `:3761-3840` — these have their own spec vectors) to pass the same `qload` value derived from the helper, so selftest exercises the shipping pipeline. If `QLOAD` is added to `attn_qsa_u.comp` later, use its free id 11 too and test separately; default 0 there.

Keep `QCACHE` semantics: `QLOAD != 0 && QCACHE == 0` must dead-strip all new cache code and stay byte-identical to the pre-cache shader (invariant 9 of the cache spec).

### 3.2 Exact shader edits (`attn_qsa.comp`, by function)

**E1 — block-key LDS hoist (bit 1).** Add `shared uint BK[KMAX / 4u];` (512 B) and a block-first pre-pass immediately after the `QS` load/barrier (`:113-114`):

```glsl
// one thread per selected 4-key block; window slots carry the sentinel
for (uint slot = t; slot < nk; slot += 256u) {
    uint gs = s0 + slot;
    if ((slot & 3u) == 0u && gs < 4u * n_sel) {
        BK[slot >> 2u] = uint(GI32(selb + uint64_t(gs >> 2u) * 4ul).v[0]);  // -1 stays -1
    } else if ((slot & 3u) == 0u) {
        BK[slot >> 2u] = 0xFFFFFFFFu;
    }
}
barrier();
```

`selb` currently lives inside the score loop (`:118`); hoist its computation above the pre-pass. In all three consumers derive the key from LDS:

```glsl
uint bkv = BK[j >> 2u];
uint key = bkv == 0xFFFFFFFFu ? kme + (gs - 4u * n_sel) : 4u * bkv + (j & 3u);
```

- Phase 1 (`:130`): replace `qsa_key(gs, ...)` with the derived key; keep `if (gs < 4*n_sel) valid = key < kme;` and the all-skipped `-1e30` path (`:131`, `:299-304`) byte-for-byte.
- V staging (`:320`): same derived key; **delete** the second `qsa_key` global read.
- Phase 3 mode 2 (`:391`): same derived key for `crow`; **delete** the third global read.
- Chunks start at `c * KMAX` with `KMAX % 4 == 0`, so every block's four slots stay in one WG and one `BK` entry. `n_sel`, `kme`, `s0` are uniform per WG.
- `BK` is written only by `(slot & 3) == 0`, read by all after `barrier()` — no undefined partial-block state. At `nk < 512`, untouched entries are never read (all loops bound by `nk`).

**E2 — probe dedupe (bit 2).** Add `shared uint BW[KMAX / 4u];` (512 B). In the pre-pass, the block-first thread that wrote a real `BK` also does the single `qc_lookup` for its block using the **same guards** as `:145-149` (`4b+3 < sealed`, KVarN `b >= 32`, epoch from `row_epoch(p.tick, r)`), and stores `way` or a sentinel (`0xFFFFFFFF` = miss/not-cacheable). `barrier()` before the score loop. In the score loop replace the per-key probe with:

```glsl
int qw = (QCACHE != 0u && gs < 4u*n_sel) ? int(BW[slot >> 2u]) : -1;
bool qhit = qw >= 0;
```

Use that `qw` for the K-hit payload address (`:153-154`) and in V staging for the V payload address (`:334-335`, `QC_PLANE_BYTES` offset). **Delete the second `qc_lookup` at `:332` entirely.** All three fallback branches (`!qhit && …`, `:166`, `:196`, `:207`) stay in their current order.

- The epoch cannot change between the two in-dispatch probes: `RowDesc` word 8 is host-written once per submit, the `qsa_cache_fill` dispatch precedes attention behind a full device barrier, and `qsa_cache_bump` only runs on the host between ticks. This is the same assumption the union shader already makes.
- `hits_keys`/`misses_keys` stats (`:152`,`:163`) are best-effort; keep their per-key semantics by adding 4 (or `min(4, remaining keys)`) for a block hit/miss, and document the counting change in the selftest report. Do not use these counters as a correctness oracle.
- LDS after E1+E2: ~19.5 KiB → ~21.5 KiB. Verify occupancy in `shaderstats`; if active WGs/CU drops below the current value, drop E2 (keep E1) and record the tradeoff. **Do not** replace `BK`/`BW` with per-key arrays (2 KiB each): that crosses an LDS allocation boundary and loses occupancy.

**E3 — compact tag check (optional part of bit 2).** Add to `qsa_cache.glsl` a coherent aligned-pair view:

```glsl
layout(buffer_reference, scalar, buffer_reference_align = 8) coherent buffer GU64 { uvec2 v[]; };
// qc_lookup64(meta, set, epoch, lo): one GU64 load per way instead of two GU32 loads
```

Use it in the new E2 probe path only; keep `qc_lookup` for `attn_qsa_u` and any other consumer. Required checks: `spirv-val --scalar-block-layout`, one `OpLoad %v2uint ... Aligned 8` in the disassembly, and cache-hit tally unchanged vs the two-load version in `selftest --filter qsa_cache`. If RADV emits two scalar loads or stale reads, delete `GU64` and keep the existing `qc_lookup` — E2's dedupe alone is the win.

**E4 — `[[unroll]]` cached-K load (bit 4).** Add `[[unroll]]` before `for (uint l = 0u; l < 16u; ++l)` at `attn_qsa.comp:155` (`#extension GL_EXT_control_flow_attributes` already present at `:28`). Keep `tail_row8` and the three `dot()` FMAs in `l = 0..15` order; bit-exact by construction (same values, same add order). If `shaderstats` reports any spill, retry `[[unroll(4)]]`; if that still spills, revert this bit and record the dead end (same failure mode as `LOG.md`'s L-007 attn3 prefetch spill: 0.38 → 0.83 ms/step). Do not touch the KVarN 16-iter loop at `:184` — it is already unrolled.

**E5 — phase-3 V loads (bit 8).** After E1 (`:391` uses `BK`), add a one-key lookahead for modes 0/1/3 only:

- At the top of the `for (j = grp; j < nk; j += 16u)` loop (`:380`), load `VAD[j+16]`, `VSC[j+16]` into **named registers** (`nvd`, `nsc`) when `j+16 < nk`, plus the first 16-B dequant input chunk for this thread's `l` slice (`uvec4` for mode 1 tail / mode 0 block / mode 3 batch, mirroring `kv_row8`'s first load). Shift by one key per iteration; consume the staged words through the *same* `kv_row8`/`tail_row8` path and the same `a[h][e] += s*vf[e]` order (`:408-413`).
- Mode 2 (KVarN) is **never** prefetched: `prev_vd`/`cvc` reloads and the tile state machine at `:393-404` are order-sensitive. Skip slots (`VSC == 0xFFFFFFFF`) must not issue a load.
- No dynamically indexed local arrays, no new LDS, no writes; fixed-depth registers only. Accumulation tree, `acc2` folding (`:415-435`), partial layout and merge are untouched.
- 0 spills / 0 scratch is a hard stop; if the lookahead spills or the A/B is flat, keep E1–E4 and drop bit 8.

### 3.3 Correctness invariants

- Read set unchanged: selected blocks below `kme` + exact window `[kme,pos]`, each key once; `sel[]` values and per-row budgets still come from `qsa_sel`, never shared across verify rows (dead end 2026-11-28).
- `-1`/OOB/skipped sel slots and all-skipped splits keep `VSC == 0xFFFFFFFF`, `m == -1e30`, `lsum == 0` (L-021c). `BK` sentinel must not be decoded as block 0xFFFFFFFF.
- Cache fail-open unchanged: a miss, overflow drop, or non-cacheable block always takes the exact tail/pool/batch path; `QCACHE=0` arms byte-identical to HEAD.
- `QC_SETS`, `QCS_LO/HI`, `QCACHE` stay spec constants; `qload` is likewise boot-time only (recorded CBs freeze pushes, dead end 2026-12-01).
- Wave64 `NSUB=4` and the `acc2` reduction are unchanged; no wave32 coverage claimed.
- `attn_qsa_merge` partial stride (`qattn`, `wch`) is not touched; union path stays enabled at `W=2..4` (boot log check).

### 3.4 Selftest gate (both `CHERRY_QSA_LOAD_OPT=0` and each winning bit mask, fresh processes)

- `selftest --filter kv` — `qsa_case` formats `1,2,6,12,14,16,18`, VRAM and `--ram-kv` placements, full/sparse/skipped sel lists; `qsa_union_case`; cache fixtures run from inside `kv_check` too. Existing `rel ≤ 1e-3`, `maxerr ≤ 2e-3` tolerances stay.
- `selftest --filter qsa_cache` + `--filter qsa-cache-miss` + `--filter qsa-cache-collide` — hit/miss/collide/overflow paths, both cache-on and cache-off, `QLOAD` on/off; `0 mismatches`. Add one assertion that `BK`/`BW` block-first writes cover exactly `ceil(nk/4)` entries for an uneven `total` (fixture `pos=1199`) and that the window sentinel never aliases a real block.
- `selftest --filter topk` (unchanged shader, but protects the merge consumer) and `selftest --filter ckpt` (4/4 bit-identical) and `selftest --filter qsa_qk`.
- `spec-check` 32k widths `0,1,3,5,7`: `0/64` mismatches, identical accept lengths and greedy stream. `spec-mt` for ROI #10-C also covers this shader with `--qsa` on the VRAM pool.
- Cache-on is a trunc16-parity path (not bit-exact vs cache-off): require cache-off parity **bit-identical to HEAD** and cache-on parity within the fixture's existing tolerance; if a new bit changes cache-on values, run the KL pair of §1 before shipping.

### 3.5 Paired A/B gate

Under `flock`, service stopped, `AUX_PROF=0`, fresh process per arm (no in-process env sweep), ≥3 interleaved reps, medians:

- `bench-ram 32768 --steps 64 --warm 8` for `QLOAD=0` vs `=1|2|4|8` and then the combined winning mask.
- warm `spec-check --prompt 32000 --steps 64 --widths 0,1,3` (VRAM pool) for `QLOAD=0` vs combined mask; record `W=0` and `W=3` medians separately.
- `RADV_DEBUG=shaderstats` capture for each arm: 0 spills / 0 scratch, VGPR count, LDS bytes, active waves/CU.

Accept a bit (and the combined mask) only if:

- `W=0` improves ≥ `0.10 ms/step` on the real workload (roadmap target 0.25–0.35 for the full overhaul) and `bench-ram` is not slower;
- `W=1,3` show no regression > `0.05 ms/step` and the union path stays on at `W=2..4`;
- all selftest / `spec-check` / `spec-mt` / KL gates above are green;
- LDS/occupancy and spill budgets hold.

Flip the default of `CHERRY_QSA_LOAD_OPT` to the winning mask only in a separate clean commit; keep `=0` as the A/B escape hatch. If only E1 wins, ship E1 alone; if all bits are flat or slower, revert and add dead-end lines.

---

## 4. Delivery checklist (for the implementing worker, not this spec task)

1. Keep each win in its own commit: #10-A/B/C/D and #11-E1…E5 can land as separate toggles; do not bundle a default flip with an implementation.
2. `glslc` + `spirv-val` on every modified shader; `cargo build --release` 0 warnings; `cargo test --lib` green; `RADV_DEBUG=shaderstats` captures attached to the report.
3. Report the measured medians (all arms, all reps), `spec-check` mismatch counts, `spec-mt` outcome, VGPR/LDS/spill numbers, cache hit/miss counters, and the 1024-step spike trace summary. Unmeasured claims are not wins.
4. `kernel-kb/records/2026-12-01_o-copy-epoch_attempt01.md`, `..._segment-cb-pfz-stable_attempt01.md`, `..._spec-rewind-in-cb_attempt01.md`, `..._topk-stage2-sorted_attempt01.md`, `..._attn-qsa-load-overhaul_attempt01.md` with the full record header (`state`, `verifier`, `verdict`, tolerance, latency, speedup); append dead-end lines for every rejected toggle bit.
5. Engine `LOG.md` entries with gate tables; on any default flip update `README.md` "Best Known Default Config" and `bespoke-infer/configs/shell-cherry-inkling2.toml` + `/mnt/dura/inkling/shell-cherry-inkling2.toml` in the same commit.
6. Rollback = revert the commit (or set the toggle to 0). Never overwrite `/mnt/dura/inkling/lkg-L013/` or move the `lkg-L013` tag.

---

## 5. Open questions this spec resolves by measurement, not assumption

1. **Does `--ram-kv --qsa` hit the `pfz` churn?** Yes by code inspection (`§2.0-B`): `kvarn()` is true, `pfz` is part of every key, and `write_tick` advances `maxkeys_full` by one each step. Confirm with `CHERRY_CB_TRACE=1` before adopting B; if the trace shows no re-record, leave B off and record why.
2. **Is `topk` stage 2 really the `0.072 ms` tail?** Unknown until the `topk0`/`topk1` profile split. If stage 0 dominates, D is dropped.
3. **Do E4/E5 fit the 0-spill budget?** Unknown until `shaderstats`; partial unroll and dropping bit 8 are the planned fallbacks.
4. **Is a `--ram-kv` `spec-check` arm available on this bundle?** The shipped deep-quality plan says no; run it and record the result. VRAM-pool `spec-check` + host-pool `bench-ram` remain the mandatory pair regardless.
