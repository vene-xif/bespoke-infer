# Execution Plan — Wave E: prefill qkvr 4-row + grid.y=48 trim (`CHERRY_PF_QKVR_OPT`, replay bit 25)

Target: `bespoke-infer/cores/cherry-inkling2-vulkan` (RX 6900 XT, gfx1030/RDNA2, RADV wave64).
Source spec: `scratch/spec_pf_qkvr_opt.md` v2 (merged with RT1/RT2 fixes). Default flag 0 until GPU gate.

## 0. Hard invariants (read before editing)

- **Barrier uniformity.** In `qkvr.comp` the emu block keeps `barrier()` at its current line in **uniform** control flow; the OOB fix is `if (live) { … }` *after* that barrier, closing before the block's `}`. NEVER write `if (p.emu != 0u && live)` and NEVER early-return dead 4-row rows before the Q branch — both put `barrier()` (line 82, and line 80 under `rot & 1`) in divergent control flow → UB / ring hang on RADV. `subgroupShuffleXor` in the emu body stays uniform within its subgroup under `if (live)`.
- **Grid guard.** Remap is keyed by `gl_NumWorkGroups.y == 48u`, inserted immediately after `uint head = gl_WorkGroupID.y;` (line 70). Any future `KV=0, gy=48` dispatch remaps; engine sets 48 only under `qkvr_trim_arm`.
- **Replay bit 25** = `ARM_PF_QKVR_OPT`, owned by qkvr per owner directive; dense-Q8 DUAL renumbered to 26 if revived. Never alias 23 (Wave B attn_pf LOWREG) or 24 (dense Q8 REGX).
- **Spec != 2 parity.** Both opt predicates carry `k.spec != 2`. The opt contributes nothing to spec 2 (`grid.y = 64`, bit 25 clear); `qrows` for spec 2 remains whatever `CHERRY_QKVR_4ROW` dictates (default 0).
- **ABI frozen.** Push stays 88 B (7×u64 + u32 + 5×f32 + 2×u32); pipe spec stays `[KV, 64*qrows]`; no new spec constant, no new push word. `constant_id` 0 = `KV`, 1 = `WGS`.
- **Default 0.** Do not flip `CHERRY_QKVR_4ROW` or `CHERRY_PF_QKVR_OPT` default in this change.

## Phase 1 — Shader (`engine/shaders/qkvr.comp`)

### 1.1 Head remap + caller-contract comment (after line 70)

Insert immediately after `uint head = gl_WorkGroupID.y;` (line 70):

```glsl
// Prefill opt (replay bit 25): conv_kv_fused owns K/V, so the engine dispatches grid.y = 48.
// Heads 24..47 are remapped onto R heads 40..63; the 16 no-op K/V workgroups disappear.
// The grid guard keeps a legacy grid.y = 64 dispatch byte-identical (no remap, no OOB).
// Caller contract: any future KV=0 dispatch with gl_NumWorkGroups.y == 48 remaps; the engine
// must set gy=48 only under qkvr_trim_arm (engine.rs).
if (KV == 0u && gl_NumWorkGroups.y == 48u && head >= 24u) head += 16u;
```

### 1.2 `constant_id = 0` comment update (lines 11-14)

Replace the trailing sentence with:

```
// ROI #20: KEYS/V-head arms may be compiled out (the conv_kv_fused arm performs them on the fused
// path). Default 1 keeps every unfused / prefill / QSA / emu visit verbatim; KV = 0 kills only the
// 24..39 branch. With a 48-row grid the R branch is reached via remapped heads 24..47; with a 64-row
// grid via the legacy 40..63. Q 0..23 and R 40..63 stay byte-identical. The spec word is part of the pipe key.
```

### 1.3 Emu OOB guard (lines 81-92)

Keep `barrier();` at line 82 in uniform flow; wrap the body:

```glsl
        if (p.emu != 0u) {
            barrier();
            if (live) {
                // q8_0 round trip per 32 dims (d = amax/127 stored as f16)
                float x0 = F32(qa).v[t], x1 = F32(qa).v[t + 64u];
                float a0 = abs(x0), a1 = abs(x1);
                for (uint o = 1u; o < 32u; o <<= 1) { a0 = max(a0, subgroupShuffleXor(a0, o)); a1 = max(a1, subgroupShuffleXor(a1, o)); }
                float d0 = a0 / 127.0, d1 = a1 / 127.0;
                float h0 = unpackHalf2x16(packHalf2x16(vec2(d0, 0.0))).x, h1 = unpackHalf2x16(packHalf2x16(vec2(d1, 0.0))).x;
                float q0 = d0 != 0.0 ? sign(x0 / d0) * floor(abs(x0 / d0) + 0.5) : 0.0;
                float q1 = d1 != 0.0 ? sign(x1 / d1) * floor(abs(x1 / d1) + 0.5) : 0.0;
                F32(qa).v[t] = q0 * h0; F32(qa).v[t + 64u] = q1 * h1;
            }
        }
```

Delete the false §6 "dead rows guard their loads/stores" claim; the emu body is now guarded.

### 1.4 Static gate (before GPU)

```bash
cd bespoke-infer/cores/cherry-inkling2-vulkan/engine
glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/qkvr.spv shaders/qkvr.comp && spirv-val --target-env vulkan1.3 /tmp/qkvr.spv
```

## Phase 2 — Engine (`engine/src/engine.rs`)

### 2.1 `pf_qkvr_opt()` flag (after `qkvr_4row`, ~line 168)

Add:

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

### 2.2 `qkvr_rows` OR-term (line 3683)

```rust
fn qkvr_rows(k: &K, pf: bool) -> u32 {
    let r4 = qkvr_4row() || (pf_qkvr_opt() && k.spec != 2);
    if pf && k.n >= 4 && pf_kv_fuse() && r4 && k.g().wave64 { 4 } else { 1 }
}
```

Note: gates on global `pf_kv_fuse()` (not per-visit `conv_kv_fuse_arm`); forced-attn visits can arm 4-row with KV=1 (shader handles it; selftest covers kv=1 4-row).

### 2.3 `qkvr_trim_arm` helper (next to `qkvr_rows`)

```rust
fn qkvr_trim_arm(k: &K) -> bool {
    pf_qkvr_opt() && k.spec != 2 && pf_visit(k) && conv_kv_fuse_arm(k)
}
```

Trim implies `kv_fuse` (same predicate as local `kv_fuse`); debug assert at dispatch catches drift.

### 2.4 Dispatch `gy` (engine.rs:4155-4177)

```rust
let qrows = qkvr_rows(k, pf);
let trim = qkvr_trim_arm(k);
debug_assert!(!trim || kv_fuse, "qkvr trim requires conv_kv_fused to own K/V");
let p = g.pipe("qkvr", &[(!kv_fuse) as u32, 64 * qrows])?;
let push = Push::new()
    .p(b.q.addr).p(b.k.addr).p(b.v.addr).p(b.r.addr)
    .p(lw.get("attn_q_clip.weight").addr).p(lw.get("attn_rel_clip.weight").addr)
    .p(k.tick).u(full as u32).f(hp.qk_clip).f(hp.rel_clip).f(hp.eps)
    .f(hp.log_alpha).f(hp.log_floor).u(self.emu as u32).u(rot);
assert_eq!(push.0.len(), 88, "qkvr push layout");
if qa_head { rec.group_begin_t("L1117a"); }
let gy = if trim { 48 } else { 64 };
rec.dispatch(g, &p, &push, (k.n.div_ceil(qrows as usize) as u32, gy, 1));
```

### 2.5 `ARM_PF_QKVR_OPT` constant (after line 853)

```rust
const ARM_PF_QKVR_OPT: u32 = 1 << 25;
```

Update `K::arms` doc comment (line 2381) to add bit 25 = prefill qkvr geometry opt (4-row + KV=0 grid trim); note 23 = Wave B attn_pf LOWREG, 24 = dense Q8 REGX, 26 = dense Q8 DUAL if revived. Bit 25 was a stale claim by dense-Q8 DUAL, now resolved to qkvr.

### 2.6 `arms_for` bit (after bit-8 block, ~line 5601)

```rust
// Prefill qkvr Package B: KV=0 grid.y 64 -> 48 trim changes recorded grid.y.
if qkvr_trim_arm(k) { a |= ARM_PF_QKVR_OPT; }
```

### 2.7 Conservative-key wording (in comments only)

`pf_visit`/`conv_kv_fuse_arm` monotone in n within a fixed `pf_fam` class; forced-attn class excludes trim at every n (env-driven), plain class permits it. `rec_n >= n` then makes a clear bit conservative.

## Phase 3 — Selftest (`engine/src/selftest.rs`, `qkvr_rows_check`)

Full §8.2/§8.3 harness. Replace the `for n in [4, 5]` loop with `n in [2, 4, 5]`. Add `gy` dimension and `emu` parameter.

```rust
for n in [2usize, 4, 5] {
    // ... inputs as today (qraw ±3, k/v ±4, rraw ±2, qclip/rclip in [0.5,1.5]) ...
    for kv in [1u32, 0u32] {
        for rot in [0u32, 1, 2, 4, 6] {
            for emu in [0u32, 1u32] {
                // emu=1 only meaningful for 4-row tail (n=5) and reference; skip where n<4 for 256
                let mut run = |wgs: u32, gy: u32, emu: u32| -> Result<...> {
                    // allocate/write as today; emu pushed as u(emu)
                    let p = g.pipe("qkvr", &[kv, wgs])?;
                    let push = Push::new()
                        .p(qs.addr).p(ks.addr).p(vs.addr).p(rs.addr).p(qcs.addr).p(rcs.addr).p(tick.addr)
                        .u(1).f(0.85).f(1.15).f(1e-5).f(0.137).f(4.0).u(emu).u(rot);
                    assert_eq!(push.0.len(), 88, "qkvr push layout");
                    let rows = (wgs / 64) as usize;
                    rec.dispatch(g, &p, &push, (n.div_ceil(rows) as u32, gy, 1));
                    // ... submit/fence/read ...
                };
                // reference geometry (always)
                let reference = run(64, 64, emu)?;
                // A: 4-row, only n>=4
                if n >= 4 {
                    let a = run(256, 64, emu)?;
                    compare(&reference, &a, "A");   // raw u32 word compare on q/k/v/r
                }
                // B / A+B: only kv==0
                if kv == 0 {
                    let b = run(64, 48, emu)?;
                    compare(&reference, &b, "B");
                    if n >= 4 {
                        let ab = run(256, 48, emu)?;
                        compare(&reference, &ab, "A+B");
                    }
                }
                // grid-guard control: B shader at gy=64 must match reference (legacy mapping)
                if kv == 0 {
                    let g64 = run(64, 64, emu)?;
                    compare(&reference, &g64, "grid-guard");
                }
            }
        }
    }
}
```

`compare` compares all four buffers as raw `u32` (`assert_eq!` on `Vec<u32>`); prints first differing offset per buffer.

### Sentinels (non-vacuity)

1. **Reference is not a no-op.** With inputs as above, clip factor far below 1, so outputs change. Assert per head: at least one q word in its 128-dim slice and at least one r word in its 16-dim slice differs from raw input bits (avoids 1-in-2^31 zero-input flake). A head left unwritten (48-grid-without-remap bug) stays raw → fail.
2. **Distinct heads.** qraw/rraw are LCG-random per head; wrong-head remap writes another head's clipped values → word compare fails.
3. **K/V untouched under KV=0.** For every B/A+B run, compare post-run k/v buffers to raw input bits. A remap wandering into K/V or an OOB R index fails here.
4. **emu=1 4-row tail case (RT2-M1).** n=5, WGS=256 vs 64, emu=1: proves the emu guard is correct (no OOB, bit-identical). Without the guard this case would be OOB/UB.
5. **Negative control (manual, not committed).** Temporarily delete the remap line (or `head += 0u`) and run B case at `gy=48`: R heads 40..63 stay raw → test FAILS. Proves sensitivity to the mapping. Removing only the `gl_NumWorkGroups.y == 48u` term is NOT a useful control (at gy=48 remap identical with/without it).
6. **Grid-guard control (committed).** B at `gy=64` under guarded shader matches reference exactly (legacy mapping, no remap). Proves the guard term keeps a stale 64-row CB safe. Do NOT run unguarded shader at gy=64 (OOB R 24..39).

Optional extra: n=3 1-row trim at gy=48 (Pass 1 MINOR 7). Low risk; include if convenient.

### Engine-level gates (also run)

- `CHERRY_PF_QKVR_OPT=0` vs `1`, prefill 4096 tokens, spec != 2: q/k/v/r and all logits bitwise identical.
- `CHERRY_PF_QKVR_OPT=1` + `CHERRY_CB_TRACE=1`: one new CB per prefill bucket (grid.y 48), bit 25 present; `=0`: grid.y 64, bit 25 absent. Toggle between processes.
- `spec-check --widths 0,1,2,3,4,7`: width 2 is spec-2 parity gate (0/64, byte-identical to opt=0); widths 0/1/3/4/7 also 0/64.
- Full `selftest`: no new FAIL. `conv_kv_rope` and `attn3_qb` reference paths also call qkvr (selftest.rs:8280,8892) with KV=1; must remain byte-identical.

## Phase 4 — Verification / acceptance (run in order; do not flip default on any single green step)

1. **Compile:**
   ```bash
   cd bespoke-infer/cores/cherry-inkling2-vulkan/engine
   glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/qkvr.spv shaders/qkvr.comp && spirv-val --target-env vulkan1.3 /tmp/qkvr.spv
   cargo build --release --manifest-path ../Cargo.toml   # top-level binary; or engine crate
   ```
   Actually engine crate build:
   ```bash
   cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml
   cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml
   ```
   0 warnings.

2. **Host tests:**
   ```bash
   cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib
   ```

3. **Kernel bit-exactness:**
   ```bash
   CHERRY_PF_QKVR_OPT=0 ./target/release/cherry-inkling2-vulkan selftest --device 03:00.0 --filter qkvr_rows
   ```
   All printed lines `0 word diffs ok`, including new `n=2` / `gy=48` rows and emu=1 tail case.

4. **Shader budget:**
   ```bash
   RADV_DEBUG=shaderstats,nocache CHERRY_PF_QKVR_OPT=1 ./target/release/cherry-inkling2-vulkan selftest --device 03:00.0 --filter qkvr_rows 2>&1 | grep -i 'qkvr\|VGPR\|spill\|scratch\|LDS'
   ```
   `KV=0/WGS=64` and `KV=0/WGS=256`: VGPR ≤32, spills/scratch 0, LDS 0. (HEAD prior 24 VGPR for KV=1/WGS=64 unchanged.)

5. **End-to-end bit identity (separate processes):**
   ```bash
   CHERRY_PF_QKVR_OPT=0 CHERRY_CB_TRACE=0 ./target/release/cherry-inkling2-vulkan ... prefill 4096 ...
   CHERRY_PF_QKVR_OPT=1 ./target/release/cherry-inkling2-vulkan ... prefill 4096 ...
   ```
   All q/k/v/r and logits byte-identical (spec != 2). Use `AUX_PROF=1` to confirm qkvr label; `AUX_NO_REPLAY=1` only if in-process sweep unavoidable.

6. **CB trace:**
   ```bash
   CHERRY_PF_QKVR_OPT=1 CHERRY_CB_TRACE=1 ./target/release/cherry-inkling2-vulkan ...  # bit 25 present, gy=48
   CHERRY_PF_QKVR_OPT=0 CHERRY_CB_TRACE=1 ./target/release/cherry-inkling2-vulkan ...  # bit 25 absent, gy=64
   ```

7. **Spec-check:**
   ```bash
   CHERRY_PF_QKVR_OPT=1 ./target/release/cherry-inkling2-vulkan spec-check --widths 0,1,2,3,4,7 ...
   ```
   Width 2: 0/64 and byte-identical to opt=0. Widths 0/1/3/4/7: 0/64.

8. **Perf gate (3+ alternating paired `bench-ram 32768` runs, median):**
   ```bash
   CHERRY_PF_QKVR_OPT=1 ./target/release/cherry-inkling2-vulkan bench-ram 32768
   ```
   Require qkvr label −8 ms or better; no regression in any other label. Isolate A: `CHERRY_QKVR_4ROW=1, CHERRY_PF_QKVR_OPT=0`. Isolate B: temporary variant disabling 4-row term, or measure A then B by subtraction. Flip default only at ≥ +1 % total with owner sign-off.

9. **Rollback:** `CHERRY_PF_QKVR_OPT=0` restores exact HEAD dispatch set and shader path (grid guard inert at gy=64). No bundle data changes; CBs invalidate by replay key only.

## Phase 5 — Kernel-kb

Add one gfx1030 record (draft/refine) with: emu-tail guard, guard-only compile evidence, shaderstats table, selftest matrix result, ABBA numbers. Append `deadends.md` row only if trim rejected. No bundle/default/README change in this commit.

## Files touched

| file | change |
|---|---|
| `engine/shaders/qkvr.comp` | head remap + caller-contract comment; emu body guarded; constant_id=0 comment |
| `engine/src/engine.rs` | `pf_qkvr_opt()`, `ARM_PF_QKVR_OPT = 1<<25`, `qkvr_rows` OR-term, `qkvr_trim_arm`, dispatch `gy`, `arms_for` bit, doc comments |
| `engine/src/selftest.rs` | extend `qkvr_rows_check`: n=2, gy=48, A/B/A+B matrix, emu=1 tail, sentinels, grid-guard control |
| `README.md` / deploy defaults | only when owner flips default after GPU gate (not this change) |
