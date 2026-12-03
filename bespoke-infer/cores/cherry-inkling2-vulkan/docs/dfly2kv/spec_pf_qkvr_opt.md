# Spec — prefill qkvr geometry opt (`CHERRY_PF_QKVR_OPT`, replay bit 25)

**Target:** `bespoke-infer/cores/cherry-inkling2-vulkan` (RX 6900 XT, gfx1030/RDNA2, RADV wave64).
**Input:** `scratch/research_pf_qkvr.md` (31.64 ms, 96 visits, 8.15 GB, 258 GB/s, 131,072 WGs/dispatch).
**Repo state:** read-only task. No repo file was edited; only this scratch spec was written.

## 0. Decisions

1. **Land Package A + Package B behind one boot-time flag**, `CHERRY_PF_QKVR_OPT`, strict `0|1`, **default 0** until the owner's GPU A/B passes. Do not flip `CHERRY_QKVR_4ROW`'s default in this change.
2. Package A reuses the existing 4-row shader (no shader change); only the engine predicate widens. Package B changes the shader head mapping and the recorded `grid.y`.
3. **No new push constant and no new specialization constant.** `KV` (id 0) and `WGS` (id 1) already select the two code paths. Package B's mapping is keyed by `gl_NumWorkGroups.y == 48u`, which is the grid the engine records; `grid.y == 64` keeps the legacy mapping bit-identical. Push stays **88 B**.
4. **Replay bit 25** = `ARM_PF_QKVR_OPT`, per owner directive. HEAD's highest used bit is 22; bits 23/24 are claimed by unlanded plans and 25 by an unlanded dense-Q8 plan. See §4.2 for the collision resolution. Never share a bit.
5. **Spec 2 (verify) stays on the old path**: `qrows = 1`, `grid.y = 64`, no bit 25. See §5.
6. **Package C (R-head packing) is evaluated and deferred.** It is implementable bit-exactly but is not worth the second geometry/reduction path for ~2–3 ms in this package. See §7.
7. Budget: **≤32 VGPR, 0 spills/scratch, 0 LDS** (≤512 B trivially). No new barriers on the default `rot = 0` path.

Expected effect: A alone 5–8 ms, B alone 6–8 ms, combined **8–12 ms** (they overlap: both remove launch/scheduling cost). Target ~20–24 ms, ~340–410 GB/s. Do not add the two estimates.

## 1. Baseline geometry

At the measured prefill shape (`n = 2048`, KV = 0, `rot = 0`, `emu = 0`, `qrows = 1`):

- `grid = (2048, 64, 1)` = **131,072 WGs/dispatch**, 64 threads each, one wave64.
- Heads: `0..23` Q, `24..31` K, `32..39` V, `40..63` R. With KV = 0 the K/V branch is compiled out, but 16 WGs/row still launch and exit.
- Per-row bytes: Q read/write 3×3072 floats + qclip 3072; R read/write 3×384 + rclip 384.
- Shaderstats of the 4-row build (research): 24 VGPR, 0 spills, 0 scratch, 0 LDS, 32 subgroups/SIMD.

After this change:

| configuration | `grid.x` (n=2048) | `grid.y` | WGs/dispatch |
|---|---:|---:|---:|
| HEAD, qrows=1 | 2048 | 64 | 131,072 |
| A only (qrows=4) | 512 | 64 | 32,768 |
| B only (qrows=1, trim) | 2048 | 48 | 98,304 |
| A+B | 512 | 48 | **24,576** |

## 2. Package A — 4 rows per workgroup

The shader is already written for `WGS = 256` (`qkvr.comp:5-10,63-69`; `ROWS = WGS >> 6`, one wave64 subgroup per row, `subgroupAdd` row reduction). The only change is to arm it from the new flag.

`engine.rs:3679-3684` becomes:

```rust
/// Prefill ROI #5b: qkvr rows per workgroup (1 = 64 threads, 4 = 256 threads). Four rows need the
/// ROI #5a prefill arm (conv_kv_fused owns K/V) and a 64-lane subgroup.
fn qkvr_rows(k: &K, pf: bool) -> u32 {
    let r4 = qkvr_4row() || (pf_qkvr_opt() && k.spec != 2);
    if pf && k.n >= 4 && pf_kv_fuse() && r4 && k.g().wave64 { 4 } else { 1 }
}
```

- `CHERRY_QKVR_4ROW=1` keeps its current meaning and current spec=2 behavior.
- `CHERRY_PF_QKVR_OPT=1` alone selects 4 rows for `n >= 4`; it never selects 4 rows for spec=2.
- `n < 4` keeps 1 row (the 4-row shader would be correct but the engine has no reason to pay for dead rows).
- Bit 8 (`ARM_QKVR_4ROW`) is still set whenever `qkvr_rows(...) == 4`; this keeps the existing pipe-spec replay identity.
- No shader edit, no push edit, no pipe-spec edit for A.

## 3. Package B — trim `grid.y` 64 → 48 when KV = 0

### 3.1 Shader change

`qkvr.comp`, after the head is read (`current line 70`), insert exactly:

```glsl
uint head = gl_WorkGroupID.y;   // 0..23 Q, 24..31 K, 32..39 V, 40..63 R
// Prefill opt (replay bit 25): conv_kv_fused owns K/V, so the engine dispatches grid.y = 48.
// Heads 24..47 are remapped onto R heads 40..63; the 16 no-op K/V workgroups disappear.
// The grid guard keeps a legacy grid.y = 64 dispatch byte-identical (no remap, no OOB).
if (KV == 0u && gl_NumWorkGroups.y == 48u && head >= 24u) head += 16u;
```

`gl_NumWorkGroups` is a core compute built-in; the patch compiles and validates with the installed toolchain (`glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3`).

Why the `gl_NumWorkGroups.y` guard is mandatory: an unconditional `if (KV == 0u && head >= 24u) head += 16u` breaks a legacy `grid.y = 64`, KV = 0 dispatch. `head = 48..63` becomes `64..79`, which then enters the `head >= 40u` R branch and indexes R heads 24..39 out of bounds; `head = 40..47` also remaps and duplicates R heads. With the guard, a 48-row grid is the only grid that remaps, and a 64-row grid is exactly the current shader.

Update the `constant_id = 0` comment (`qkvr.comp:11-14`) to say: "KV = 0 kills the 24..39 branch; with a 48-row grid the R branch is reached via remapped heads 24..47, with a 64-row grid via the legacy 40..63."

No push-constant change: the struct stays 7 pointers + `full` + 5 floats + `emu` + `rot` = **88 B** (the host assert at `engine.rs:4173` must remain 88).
No specialization change: `constant_id` 0 = `KV`, 1 = `WGS`; no id 2 is added. The `pipe()` spec stays `[KV, 64*qrows]`.

### 3.2 Engine dispatch change

`engine.rs:4155-4177` becomes:

```rust
let qrows = qkvr_rows(k, pf);
let trim = qkvr_trim_arm(k);
debug_assert!(!trim || kv_fuse, "qkvr trim requires conv_kv_fused to own K/V");
let p = g.pipe("qkvr", &[(!kv_fuse) as u32, 64 * qrows])?;
let push = Push::new()
    .p(b.q.addr)
    .p(b.k.addr)
    .p(b.v.addr)
    .p(b.r.addr)
    .p(lw.get("attn_q_clip.weight").addr)
    .p(lw.get("attn_rel_clip.weight").addr)
    .p(k.tick)
    .u(full as u32)
    .f(hp.qk_clip)
    .f(hp.rel_clip)
    .f(hp.eps)
    .f(hp.log_alpha)
    .f(hp.log_floor)
    .u(self.emu as u32)
    .u(rot);
assert_eq!(push.0.len(), 88, "qkvr push layout");
if qa_head {
    rec.group_begin_t("L1117a");
}
let gy = if trim { 48 } else { 64 };
rec.dispatch(g, &p, &push, (k.n.div_ceil(qrows as usize) as u32, gy, 1));
```

Add the shared predicate next to `qkvr_rows`:

```rust
/// Prefill qkvr Package B: trim the recorded grid.y 64 -> 48 when conv_kv_fused owns K/V
/// (qkvr is KV=0). Spec 2 verify stays on the legacy 64-row grid. The same predicate must be
/// used by `arms_for` (replay key) and the dispatch so a CB cannot record one geometry and
/// replay another.
fn qkvr_trim_arm(k: &K) -> bool {
    pf_qkvr_opt() && k.spec != 2 && pf_visit(k) && conv_kv_fuse_arm(k)
}
```

- `trim` implies `kv_fuse` because `conv_kv_fuse_arm(k)` is the same predicate that produces the local `kv_fuse`. The debug assert catches a future drift.
- `qkvr_trim_arm` uses `pf_visit` (the dispatch's `let pf = pf_visit(k)`), not raw `k.pf()`, so `AUX_PF_FAM=attn` visits agree.
- If `skip("conv")` disables the fusion, `conv_kv_fuse_arm` is false, `KV = 1`, and no trim happens.
- Ordinary `n <= 8` decode stays on `grid.y = 64` (`pf_visit` is false), so bit 25 is 0 and the existing decode bits 0..10 are unchanged. Multi-row / forced visits already use the prefill path and may arm bit 25; that is consistent with the rest of the prefill-only arms.
- Do not trim when `afuse` is on: `afuse` requires `!pf` and this helper requires `pf_visit`, so they are disjoint; no extra term is needed.

## 4. Flag and replay bit

### 4.1 Flag

Add after `qkvr_4row` (`engine.rs:167`):

```rust
/// Prefill qkvr geometry opt (spec `CHERRY_PF_QKVR_OPT`, replay bit 25): 4-row workgroups plus the
/// KV=0 grid.y trim 64 -> 48. Strict 0/1, default 0 until the owner's GPU A/B and spec-check pass.
fn pf_qkvr_opt() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_PF_QKVR_OPT") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_PF_QKVR_OPT must be 0 or 1 (got {v})"),
            },
            Err(_) => false,
        }
    });
    *ON
}
```

Boot-time only (`LazyLock`), like the other replay-key arms. No runtime flip inside a process.

### 4.2 Bit allocation

Current `engine.rs` (`:808-853`): bits 0..22 are live; the highest is

```rust
const ARM_PF_CONV_FUSED: u32 = 1 << 22;   // engine.rs:853
```

`arms` is a `u32` (`engine.rs:2387`) and field 5 of the replay key (`engine.rs:5694-5696`), so bit 25 is representable without widening.

Unlanded plan claims found in scratch (must not be silently overwritten):

| bit | claimant | source | status |
|---:|---|---|---|
| 23 | `attn_pf` LOWREG | `plan_impl_pf_attn_lowreg.md` | unlanded |
| 24 | dense Q8 REGX | `spec_pf_dense_q8_regx.md` | unlanded |
| 25 | dense Q8 DUALACC | `spec_pf_dense_q8_regx.md` | unlanded |
| 22/23 | QKVG fuse (relocates CONV_FUSED to 23) | `plan_impl_pf_qkvg_fusion.md` | unlanded; 23 collides with Wave B |

Owner directive for this task: **qkvr owns bit 25**. Add:

```rust
/// Prefill qkvr geometry opt: 4-row WG (bit 8 separately) plus the KV=0 grid.y 64 -> 48 trim.
/// Bit 25 per owner. Reservations: 23 = Wave B attn_pf LOWREG, 24 = dense Q8 REGX,
/// 26 = dense Q8 DUAL if it lands. A shared bit is a replay-correctness bug: never alias.
const ARM_PF_QKVR_OPT: u32 = 1 << 25;
```

In `arms_for`, after the bit-8 block (`engine.rs:5593-5596`):

```rust
// Tier 2 / Wave D: the KV=0 qkvr grid trim changes the recorded grid.y (64 -> 48).
if qkvr_trim_arm(k) { a |= ARM_PF_QKVR_OPT; }
```

If the dense-Q8 DUALACC plan is implemented later, renumber it to 26 in the same commit; do not move qkvr. The bit is boot-frozen; `AUX_NO_REPLAY=1` is only for in-process sweeps.

Conservative-key argument: `arms_for` may be called with the rounded `rec_n >= n` (`engine.rs:5694` comment). `pf_visit` and `conv_kv_fuse_arm` are monotone in `n` (`k.pf()` is `n >= gemm_min || multi`; the forced-prefill term is `n >= 2`), so if the recorded bit is clear the actual dispatch cannot trim. The converse (bit set, actual trim false) only creates an extra CB, never a wrong replay.

## 5. `spec == 2` parity

Both opt predicates carry `k.spec != 2`:

- `qkvr_rows`: `pf_qkvr_opt() && k.spec != 2` in the 4-row term.
- `qkvr_trim_arm`: `pf_qkvr_opt() && k.spec != 2 && ...`.

Therefore on a `spec == 2` verify visit: `qrows == 1`, `grid.y == 64`, no remap, no bit 25. `CHERRY_PF_QKVR_OPT` is a no-op for spec 2, even if `CHERRY_QKVR_4ROW=1` was already set (that pre-existing arm is untouched).

Verification is both structural and behavioral:

- `CHERRY_CB_TRACE=1` must show the spec-2 qkvr CB key with bit 25 clear; the key is the `(pfz, qsa_union, qsa_union8, dev, arms, runs1, rewind_armed, nrun_key)` tuple (`engine.rs:5694-5696`; traced at `:5697`).
- `spec-check --widths 0,1,2,3,4,7` with `CHERRY_PF_QKVR_OPT=0` and `=1`: width 2 must be **0/64 mismatches and byte-identical logits between the two runs**. Widths 0/1/3/4/7 are the prefill arm and must also be 0 mismatch (bit-exact math, see §8).

## 6. VGPR / LDS budget

Package A+B adds no arrays and no cross-lane storage:

- Head remap: one uniform integer compare/add (`gl_NumWorkGroups.y == 48u`).
- `qkvr_trim_arm`: host-only.
- Package B's remap runs before all address arithmetic; no extra registers live across `clip_head`/`fwht`.

Acceptance (`RADV_DEBUG=shaderstats,nocache` on the card, one run per specialization):

| shader | VGPR | spills | scratch | LDS |
|---|---:|---:|---:|---:|
| `KV=1, WGS=64` (legacy, unchanged) | ≤24 | 0 | 0 | 0 |
| `KV=0, WGS=64` (B) | ≤32 | 0 | 0 | 0 |
| `KV=0, WGS=256` (A+B) | ≤32 | 0 | 0 | 0 |

No new barrier on the `rot = 0` path: the remap is before the `head` branches; the Q `rot & 1` / emu barriers and K/V `rot & 2/4` barriers are unchanged and uniform across the workgroup. `subgroupAdd` in the 4-row path is a wave op, not an LDS barrier. Do not add an LDS staging buffer; 512 B is the hard ceiling, 0 is expected.

## 7. R-head packing (Package C) — evaluation

**Verdict: do not include it in this change.** It is implementable and probably bit-exact, but it adds a second geometry, a second reduction path, and another replay bit for ~2–3 ms against a ~20–24 ms target. Revisit only if A+B measures qkvr > 22 ms and the R workgroups still dominate scheduling.

Facts after A+B, per 4 rows: 24 Q WGs + 24 R WGs = 48; R is **50 % of WGs** but only **~11 % of bytes** (R 3×384 floats vs Q 3×3072). A packed R design would map 4 R heads × 16 dims onto one 64-lane subgroup, reducing R WGs 24 → 6 per 4 rows and `grid.y` 48 → 30 (total WGs 48 → 30, −37.5 %).

A clean, bit-exact design exists:

```glsl
// per 64-lane subgroup, one row:
uint l = lane();                 // 0..63
uint h = 4u * rgroup + (l >> 4u); // 4 heads per wave, 16 lanes each
uint d = l & 15u;
uint64_t a = p.r + uint64_t(row * 384u + h * 16u) * 4u;
float x = live ? F32(a).v[d] : 0.0;
float s = live ? F32(p.rclip + h * 16u * 4u).v[d] : 0.0;
float ss = x * x;                // x already scaled
// four masked full-wave reductions: lane group k contributes only to sum k
float sum0 = subgroupAdd((l >> 4u) == 0u ? ss : 0.0);
float sum1 = subgroupAdd((l >> 4u) == 1u ? ss : 0.0);
float sum2 = subgroupAdd((l >> 4u) == 2u ? ss : 0.0);
float sum3 = subgroupAdd((l >> 4u) == 3u ? ss : 0.0);
float s_my = (l >> 4u) == 0u ? sum0 : (l >> 4u) == 1u ? sum1 : (l >> 4u) == 2u ? sum2 : sum3;
float f = clamp(p.rthr / (sqrt(s_my) + 1e-6), 0.0, 1.0);
if (live) F32(a).v[d] = x * f * tau;
```

Why this can be bit-exact: the current R path runs a 64-lane `subgroupAdd` with 16 active lanes and 48 zeros. The masked version runs the same 64-lane tree with a different aligned 16-lane block nonzero. An XOR-butterfly reduction combines an aligned 16-lane block in the same order; the extra stages add zeros exactly. The shader test in §8 must still prove word equality on the card; if any word differs, reject C rather than loosening the gate.

Why defer anyway:

- It needs `grid.y = 30` and a third branch mapping (`Q 0..23`, `R 24..29`), plus a separate `ARM_PF_QKVR_RPACK` (bit 26) so a CB recorded for trim-48 can never replay for pack-30.
- Four `subgroupAdd`s per R subgroup cost VALU; R is only 11 % of bytes, so the ceiling is the research's 2–3 ms.
- It widens the selftest matrix (4 R heads/group, `n` tails, `tau` per row) and the VGPR target to ≤28.
- A+B is the measured lever; do not bundle an unmeasured geometry with it.

If C lands later, require: ≤28 VGPR, 0 LDS, 0 spills, no barriers, and word-identical R output to the 64-grid reference for every n in the selftest.

## 8. Bit-exact selftest plan (non-vacuous)

Extend `selftest --filter qkvr_rows` (`selftest.rs:8458-8538`). The existing test already compares the 4-row and 1-row builds for n=4/5, KV=1/0, rot=0/1/2/4/6, with `read::<u32>` on q/k/v/r. It does **not** exercise the 48-row grid, so add that dimension.

### 8.1 Matrix

For `n in [2, 4, 5]`, `kv in [1, 0]`, `rot in [0, 1, 2, 4, 6]`:

| run | `WGS` | `grid.y` | when |
|---|---:|---:|---|
| reference | 64 | 64 | always (HEAD geometry) |
| A | 256 | 64 | `n >= 4` |
| B | 64 | 48 | `kv == 0` |
| A+B | 256 | 48 | `kv == 0 && n >= 4` |

`n=2` is the 1-row trim case (`grid.x = 2`, `grid.y = 48`); `n=5` is the partial 4-row tail (`grid.x = 2`, rows 5..7 dead); `n=4` is the exact 4-row case. For `kv == 1`, only reference vs A (B/A+B are invalid: the 48-row grid requires KV=0).

### 8.2 Harness change

```rust
let mut run = |wgs: u32, gy: u32| -> Result<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)> {
    // ... allocate/write qraw, kraw, vraw, rraw, qclip, rclip, tick as today ...
    let p = g.pipe("qkvr", &[kv, wgs])?;   // no new spec constant
    let push = Push::new()
        .p(qs.addr).p(ks.addr).p(vs.addr).p(rs.addr).p(qcs.addr).p(rcs.addr).p(tick.addr)
        .u(1).f(0.85).f(1.15).f(1e-5).f(0.137).f(4.0).u(0).u(rot);
    assert_eq!(push.0.len(), 88, "qkvr push layout");
    let rows = (wgs / 64) as usize;
    rec.dispatch(g, &p, &push, (n.div_ceil(rows) as u32, gy, 1));
    // ... submit/fence/read as today ...
};
let reference = run(64, 64)?;
if n >= 4 { compare(&reference, &run(256, 64)?); }
if kv == 0 {
    compare(&reference, &run(64, 48)?);
    if n >= 4 { compare(&reference, &run(256, 48)?); }
}
```

`compare` compares all four buffers as raw `u32` (`assert_eq!` on `Vec<u32>`; `f32` equality is not bit identity: `-0.0 == 0.0` and NaN != NaN). Print the first differing offset per buffer.

### 8.3 Non-vacuity / sentinels

The test must fail if the remap is dropped, duplicated, or shifted:

1. **Reference is not a no-op.** With `qraw`/`rraw` in ±3, `qclip`/`rclip` in [0.5, 1.5], `thr=0.85`, `rthr=1.15`, `full=1`, `tau > 1`, the clip factor is far below 1, so the outputs change. Assert **per head** that at least one q word in its 128-dim slice and at least one r word in its 16-dim slice differs from the raw input bits (in practice all words differ; the `at least one` form avoids a 1-in-2^31 zero-input flake). A head left unwritten (the 48-grid-without-remap bug) stays raw and fails.
2. **Distinct heads.** `qraw`/`rraw` are LCG-random per head; a wrong-head remap writes another head's clipped values and fails the word compare.
3. **K/V untouched under KV=0.** Compare the post-run k/v buffers to the raw input bits for every B/A+B run. A remap that wanders into the K/V branch or an OOB R index fails here (and the OOB would also be visible as a wrong/zero word).
4. **Negative control (manual, not committed).** Temporarily delete the remap line (or change `head += 16u` to `head += 0u`) and run the B case with `grid.y = 48`; R heads 8..23 stay raw and the test must FAIL. This proves the test is sensitive to the mapping itself. Removing only the `gl_NumWorkGroups.y == 48u` term is **not** a useful control: at `grid.y = 48` the remap is identical with or without that term.
5. **Grid-guard control.** Run B with `grid.y = 64` under the guarded shader; it must match the reference exactly (legacy mapping, no remap). This proves the `gl_NumWorkGroups.y == 48u` term keeps a stale 64-row CB safe. Do not run the unguarded shader at `grid.y = 64`: it indexes R heads 24..39 out of bounds; the guard exists precisely to make that state impossible.

### 8.4 Engine-level gates

The kernel test cannot see the host predicates, so also run:

- `CHERRY_PF_QKVR_OPT=0` vs `1`, prefill 4096 tokens, spec != 2: q/k/v/r and all logits **bitwise identical**. This is the main A+B correctness gate; the kernel test proves the shader, this proves the engine wired it.
- `CHERRY_PF_QKVR_OPT=1` with `CHERRY_CB_TRACE=1`: one new CB per prefill bucket (grid.y 48), bit 25 present; `=0` has grid.y 64 and bit 25 absent. Toggle between processes, not in-process.
- `spec-check --widths 0,1,2,3,4,7`: width 2 is the spec-2 parity gate (§5); 0 mismatches and byte-identical to opt=0.
- Full `selftest`: no new FAIL. `conv_kv_rope` and `attn3_qb` reference paths also call qkvr (`selftest.rs:8280,8881`); they use `KV=1`, so they must remain byte-identical with no shader change.

## 9. Verification / acceptance

Run in order; do not flip the default on any single green step.

1. **Compile:** `glslc -O --target-env=vulkan1.3 -Ishaders engine/shaders/qkvr.comp -o /tmp/qkvr.spv && spirv-val --target-env vulkan1.3 /tmp/qkvr.spv`; release build 0 warnings.
2. **Host:** `cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib` (all existing tests; no new pure-boolean test is required, the GPU gate is the proof).
3. **Kernel bit-exactness:** `selftest --filter qkvr_rows` on the card, `CHERRY_PF_QKVR_OPT` does not affect the direct shader test; all printed lines `0 word diffs ok`, including the new `n=2` / `gy=48` rows.
4. **Shader budget:** `RADV_DEBUG=shaderstats,nocache` for `KV=0/WGS=64` and `KV=0/WGS=256`; VGPR ≤32, spills/scratch 0, LDS 0.
5. **End-to-end bit identity:** prefill 4096 (2 chunks × 2048) with `CHERRY_PF_QKVR_OPT=0` and `=1`, same binary, separate processes; all q/k/v/r and logits byte-identical (spec != 2). Use `AUX_PROF=1` to confirm the qkvr label and `AUX_NO_REPLAY=1` only if an in-process sweep is unavoidable.
6. **Spec-check:** `spec-check --widths 0,1,2,3,4,7` with opt=1; width 2 0/64 and byte-identical to opt=0; widths 0/1/3/4/7 0/64.
7. **Perf gate:** 3+ alternating paired `bench-ram 32768` runs, median; require qkvr label **−8 ms or better** and no regression in any other label. Flip the default only at ≥ +1 % total, with the owner's sign-off. Report A and B separately (`CHERRY_QKVR_4ROW=1, opt=0` isolates A; `CHERRY_QKVR_4ROW=0, opt=1` is A+B; to isolate B use a temporary `CHERRY_PF_QKVR_OPT` variant that disables the 4-row term, or measure A first and B by subtraction).
8. **Rollback:** `CHERRY_PF_QKVR_OPT=0` restores the exact HEAD dispatch set and shader path (the grid guard is inert at grid.y 64). No bundle data changes; CBs invalidate by the replay key only.

## 10. Files touched by the implementation

| file | change |
|---|---|
| `engine/shaders/qkvr.comp` | 2-line head remap + comment update; no layout change |
| `engine/src/engine.rs` | `pf_qkvr_opt()`, `ARM_PF_QKVR_OPT = 1<<25`, `qkvr_rows` OR-term, `qkvr_trim_arm`, dispatch `gy`, `arms_for` bit |
| `engine/src/selftest.rs` | extend `qkvr_rows_check` with `n=2`, `gy=48`, A/B/A+B matrix and sentinels |
| `README.md` / deploy defaults | only when the owner flips the default after the GPU gate (not in this change) |
