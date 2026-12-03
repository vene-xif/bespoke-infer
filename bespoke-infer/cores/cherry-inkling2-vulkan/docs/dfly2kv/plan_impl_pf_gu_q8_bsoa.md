# Implementation Plan — IQ3_XXS (fmt 9) Block-Major BSOA pf2 (gate_up)

**Scope:** `bespoke-infer/cores/cherry-inkling2-vulkan`, IQ3_XXS `ffn_gate_up_exps` only. Default `CHERRY_GU_BSOA=0` until §6.5 decode gate passes. Base `main @ e80ab51`. Replay bit 27 (`ARM_GU_BSOA`). Zero extra VRAM. Bit-exact.

Merges `spec_pf_gu_q8_bsoa.md` with every Pass 1/Pass 2 fix. Items 1–7 below are resolved explicitly.

---

## 0. Invariants / non-negotiables

- Only fmt 9 `ffn_gate_up_exps` is ever repacked. fmt 6/7/8 keep following `CHERRY_GATE_UP_SOA`. `gemm_mmq.comp` stays 11-word / 256-K (deadend `deadends.md:87`). No `SOA == 3` arm. No `mmv6_moe_dedup` gate_up reader. No LDS wave-private decode staging.
- `soa_flag()` returns the layout kind, never a bool (B3).
- `mmv6_spec_soa(spec, soa_kind: u32)`; all 3 callers + `gu_fuse_q8_one` migrated (B2/M4).
- Boot asserts run **before** `upload_card` (fail-closed, no 3.38 GiB repack on failure) (rt2 §2.2.1).
- `layout_of` three-way predicate; BSOA only for fmt 9 when `CHERRY_GU_BSOA=1` (rt2 §1.2.4).
- `gemm_moe` BSOA guard precedes plane-aware ensure (M5).
- `mmv6_min_wgs` WAVES≥2 clamp for BSOA+SITU is applied **after** `min_wgs` (B1) and kept in `mmv6_choice_s` (M4).
- Strict `CHERRY_GU_BSOA` parse 0/1, default 0; `AUX_EMU=1` panics.
- Mutual exclusion: `CHERRY_GU_BSOA=1` overrides `CHERRY_GATE_UP_SOA` for fmt 9 only.
- Selftest `--filter bsoa` repacks raw GGUF bytes directly, dispatches `SOA=2` explicitly, tests prefill BSOA pf2 vs canonical RAW=1 **plus** independent `gemm_mmq+situ_q8`, decode `mmv6` SITU=0/1 BSOA vs canonical, and both wrong-layout negative controls + injected mutation control (rt2 §5).

---

## 1. `model.rs` — constants, layout, repack, upload

### 1.1 Constants (add)
```rust
pub const SOA_ROW: u32 = 1;
pub const SOA_BLOCK: u32 = 2;
```

### 1.2 `Tensor::soa_flag` (B3)
```rust
pub fn soa_flag(&self) -> u32 { self.soa.map_or(0, |s| s.c) }
```

### 1.3 `soa_plan` sets `c = SOA_ROW`
In `soa_plan`, change `Soa { a, b, c: c as u32 }` → `c: SOA_ROW`. (Row-major SoA keeps flag 1.)

### 1.4 New functions (verbatim from spec §1.2/§1.3)
```rust
pub fn soa_layout_block(fmt: u32, rows: usize, k: usize) -> Option<(usize, usize, usize)> {
    if fmt != 9 || k == 0 || k % 256 != 0 { return None; }
    let sb = k / 256;
    let d = rows * sb * 2;
    let a = align32(d);
    let qs = rows * sb * 64;
    let b = a + qs;
    Some((a, b, b + rows * sb * 32))
}

pub fn soa_plan_b(fmt: u32, dims: &[usize]) -> Option<(Soa, usize)> {
    if dims.len() != 3 { return None; }
    let (k, rows) = (dims[0], dims[1]);
    let (a, b, total) = soa_layout_block(fmt, rows, k)?;
    let canonical = 98 * (k / 256) * rows;
    (total == canonical).then_some((Soa { a: a as u32, b: b as u32, c: SOA_BLOCK }, total))
}
```

`repack_expert_bsoa` verbatim from spec §1.2 (d @ 0; qs @ `a + (((s*8+ib)*2+h)*rows+row)*4`; aux @ `b + ((s*8+ib)*rows+row)*4`; `rows = 2*ff`).

`soa_repack_b` mirrors `soa_repack` but calls `soa_plan_b` and `repack_expert_bsoa`.

### 1.5 `gate_up_bsoa_on()` (spec §1.3)
Strict 0/1 parse, default 0, panic if `AUX_EMU=1`, panic on any other value.

### 1.6 `layout_of` (replaces `soa_of` closure in `upload_card`)
```rust
fn layout_of(&self, n: &str) -> Result<Option<(Soa, usize)>> {
    if !n.ends_with(".ffn_gate_up_exps.weight") { return Ok(None); }
    let info = self.gguf.info(n)?;
    let fmt = fmt_of(info.ty)?;
    if !gate_up_bsoa_on() && !gate_up_soa_on() { return Ok(None); }
    if fmt == 9 && gate_up_bsoa_on() {
        let r = soa_plan_b(9, &info.dims)
            .ok_or_else(|| anyhow!("CHERRY_GU_BSOA: {name} is not exactly BSOA-repackable".replace("{name}", n)))?;
        return Ok(Some(r));
    }
    Ok(soa_plan(fmt, &info.dims))   // c = SOA_ROW; None if not repackable
}
```
Mutual exclusion: fmt 9 + BSOA → BSOA; fmt 6/7/8 (and fmt 9 without BSOA) follow `CHERRY_GATE_UP_SOA` via `soa_plan`.

### 1.7 `upload_card` changes
- `bytes` from `layout_of(n)?` (propagate error, fail boot).
- Repack selection by `soa.c`: `SOA_BLOCK` → `soa_repack_b`, else `soa_repack`.
- Correct host-scratch claim: `soa_repack` allocates `vec![0; total*nexp]` (~260 MiB for one gate_up tensor); not "one 2 MiB scratch". VRAM unchanged (arena sized `eb*nexp+64`, `eb` identical).

### 1.8 Unit tests (model.rs)
- `soa_plan_b(9, [2304,2304,128]) == (a=41472, b=1368576, c=2, total=2032128)`.
- Repack is a permutation (multiset equality) for one expert.
- `soa_plan_b` rejects shapes whose aligned total ≠ canonical.
- `Push::soa` writes same three words for kind 1 and 2.
- `CHERRY_GU_BSOA` default 0; value `2` panics.

---

## 2. `gpu.rs` — `mmv6_spec_soa` signature (B2/M4)
```rust
pub fn mmv6_spec_soa(mut spec: Vec<u32>, soa_kind: u32) -> Vec<u32> {
    debug_assert_eq!(spec.len(), MMV6_SOA_IDX);
    spec.push(soa_kind);
    spec
}
```
Push layout unchanged; spec id 13 stays.

---

## 3. `tune.rs`
### 3.1 Callers migrate (B2/M4)
Line 112:
```rust
let spec = if t.soa.is_some() { gpu::mmv6_spec_soa(spec, t.soa.map_or(0, |s| s.c)) } else { spec };
```
### 3.2 `mmv6_choice_s` clamp + kind (M4/B1)
```rust
let mut wv = c % 100;
if t.soa.is_some_and(|s| s.c == SOA_BLOCK) && situ && t.fmt == 9 {
    wv = wv.max(2);
}
// ... use wv ...
let spec = if t.soa.is_some() {
    gpu::mmv6_spec_soa(spec, t.soa.map_or(0, |s| s.c))
} else { spec };
```
### 3.3 Candidate version / key (rt2 §3)
- `CANDIDATES_VERSION: 27` → `28` (add comment line 28).
- `key_t`: keep `-soa` for row-major; add `-bsoa` when `t.soa.map_or(0,|s|s.c) == SOA_BLOCK` (distinct from `-soa`).

### 3.4 `mmv6_min_wgs` (B1)
Leave signature. Keep loop `for w in 1..wv` (post-clamp in engine restores BSOA+SITU). Add comment: BSOA+SITU WAVES≥2 is enforced by caller post-clamp + `mmv6_choice_s`.

---

## 4. `engine.rs`

### 4.1 Constant
```rust
const ARM_GU_BSOA: u32 = 1 << 27;
```
(verified free; comments already say so.)

### 4.2 `arms_for` (rt2 §3)
Set unconditionally for all K when armed (decode, verify, prefill):
```rust
if crate::model::gate_up_bsoa_on() { a |= ARM_GU_BSOA; }
```
No replay-key format change; no tick-varying pushes.

### 4.3 Boot fail-closed guard (rt2 §2.2.1)
Implement in `Card::new`, immediately after `Gpu::open` (set_mmq_support already done) and `hp` borrow, **before** `model.upload_card`:
```rust
if crate::model::gate_up_bsoa_on() {
    ensure!(g.wave64, "CHERRY_GU_BSOA requires wave64");
    ensure!(crate::engine::mmq_active(), "CHERRY_GU_BSOA requires CHERRY_MMQ=1 + shaderIntegerDotProduct");
    ensure!(crate::engine::mmq_xq(), "CHERRY_GU_BSOA requires XQ=1");
    ensure!(crate::engine::gu_fuse_q8_on(), "CHERRY_GU_BSOA requires CHERRY_GU_FUSE_Q8=1");
    ensure!(crate::engine::situ_q8_on(), "CHERRY_GU_BSOA requires CHERRY_SITU_Q8=1");
    ensure!(!crate::engine::moe_dedup_gu(), "CHERRY_GU_BSOA requires CHERRY_MOE_DEDUP_GU unset/0");
    ensure!(!crate::engine::moe_tn128(), "CHERRY_GU_BSOA requires CHERRY_MOE_TN128 unset/0");
    ensure!(!crate::engine::mmq_a256(), "CHERRY_GU_BSOA requires CHERRY_A256 unset/0");
    let (gtn, gtx, _) = crate::engine::moe_gu();
    ensure!(gtn == 64 && gtx == 16, "CHERRY_GU_BSOA requires AUX_GU/CHERRY defaults (64,16,32)");
    ensure!(hp.ff % 64 == 0, "CHERRY_GU_BSOA requires ff % 64 == 0");
    // fmt-9 existence + down fmt 10/11, iterating GGUF tensors (not a constant layer)
    let mut any = false;
    for (name, info) in &model.gguf.tensors {
        if !name.ends_with(".ffn_gate_up_exps.weight") { continue; }
        if fmt_of(info.ty).ok() != Some(9) { continue; }
        any = true;
        let layer = name.split('.').nth(1).unwrap_or("");
        let down = format!("blk.{layer}.ffn_down_exps.weight");
        let di = model.gguf.info(&down).ok();
        ensure!(di.is_some() && matches!(fmt_of(di.unwrap().ty).ok(), Some(10) | Some(11)),
            "CHERRY_GU_BSOA: {name} has no mmq down fmt (10/11)");
    }
    ensure!(any, "CHERRY_GU_BSOA: model has no fmt 9 gate_up");
}
```
Do NOT require `situ_fuse_on()`. Single source of truth; tests invoke by setting env and booting.

### 4.4 `mmv_moe_situ` clamp (B1)
After `mmv6_min_wgs`:
```rust
let ch = if crate::tune::mmv6_family(ch) { crate::tune::mmv6_min_wgs(t, ch, pairs, dense_wgs_min()) } else { ch };
if t.soa.is_some_and(|s| s.c == SOA_BLOCK) && t.fmt == 9 {
    let wv = (ch % 100).max(2);
    let ch = ch - (ch % 100) + wv;
    // rebind
}
```
Implement as mutable `ch`. Then `mmv6_choice_situ` (passes kind via tune).

### 4.5 `gemm_moe` (M5)
```rust
let soa = t.soa;
let bsoa = soa.is_some_and(|s| s.c == SOA_BLOCK);
let raw = if bsoa { 0 } else { soa.is_some() || ((6..=9).contains(&t.fmt) && std::env::var("AUX_NO_RAW").is_err()) };
// ... existing tk/ko/rm logic, but raw = raw && rm == 8 at end unchanged ...
ensure!(!bsoa, "BSOA gate_up must dispatch gemm_mmq_gu_q8 (set CHERRY_GU_FUSE_Q8=1)");
ensure!(soa.is_none() || raw || a256, "gemm_moe: SoA fmt {} has no plane-aware tile (raw {raw}, a256 {a256})", t.fmt);
```
Guard must be **before** the plane-aware ensure. `mmq_raw` for non-BSOA paths unchanged.

### 4.6 Fused dispatch (engine.rs prefill)
```rust
let bsoa = gu.soa.is_some_and(|s| s.c == crate::model::SOA_BLOCK);
let raw = if bsoa { 0 } else { 1 };
let spec = [gu.fmt, 1, 16, 4, 32, 1, wskip(), raw, 0, 1, gu.soa_flag()];
```
`gu.soa_flag()` now returns 2 for BSOA.

### 4.7 `mmv6_dedup_gate_up` guard (§3.4)
```rust
ensure!(!t.soa.is_some_and(|s| s.c == SOA_BLOCK),
    "mmv6_dedup_gate_up: BSOA is unsupported (unset CHERRY_MOE_DEDUP_GU)");
```
In function and at dispatch site. Boot assert is primary.

### 4.8 `selftest.rs` callers (B2)
- Line 842: `gpu::mmv6_spec_soa(spec.clone(), t.soa.map_or(0, |s| s.c))` (or fixture-appropriate literal; for bsoa fixture use 2).
- Line 3420: same.
- `gu_fuse_q8_one` line ~9154: `spec.push(soa.map_or(0, |s| s.c))` instead of `soa.is_some() as u32`.
- `soa_check` prefill `spec_soa.push(1)` stays 1 (row-major). New `bsoa_check` uses 2.

---

## 5. Shaders

### 5.1 `gemm_mmq_gu_q8.comp`
Append after `stage()` (spec §2.2): `bsoa_load`, `bsoa_decode_w`, `xpre_load`, `xpre_commit`. Add `SOA == 2u` arm in `main` (§2.3) with strict `< end` guards and exact barrier order (M1/M2). Add comment in `bsoa_load`: safe only because boot asserts `hp.ff % 64 == 0` + dispatch `m0 >= p.M` return (N1). `BUF` stays 2 (`RAW==0`). No `SOA==3` arm. Do not touch `gemm_mmq.comp`.

### 5.2 `mmv6.comp`
Add `group_dot_bsoa` (§3.3) using `ridx` (not local `row`) (M3). Branch in `main` under `if (SOA != 0u)`: `SOA == 2u` → `group_dot_bsoa(wbase, ridx, g)`; else existing row-major. `RPW`/`RPIO` unchanged (8). Repeats exact FP tree of `group_dot_soa`.

### 5.3 `mmv6_moe_dedup` / others
No gate_up reader added; guard handles. Down dedup untouched.

---

## 6. Selftest `bsoa_check` (non-vacuous)

Add `bsoa_check(model, g, arena, tabs)`; wire into `run` for `--filter bsoa` and unconditionally in full sweep.

Fixture: first fmt 9 gu (`blk.9.ffn_gate_up_exps.weight`), `NEXP=4`, k=2304, rows=2304, canon_eb=2,032,128. Three buffers:
1. canonical GGUF bytes (`soa=None`)
2. row-major SoA via `soa_repack` (`SOA=1`)
3. BSOA via `soa_repack_b` (`SOA=2`)

Assert `eb_soa == canon_eb` both. Assert BSOA repack is a permutation (multiset). Deterministic XQ/ids/scale as `soa_check`. Zero output buffers before each arm.

Decode parity: SITU=0/1 × TLDS=0/1 × WAVES=1/2/4/8 (bounded by max_wg): canonical (`soa=None`) vs BSOA (`SOA=2`) bit-for-bit; also row-major vs canonical. Require 0 diffs + nonzero finite count (`TOP_K*m/2` without SITU, `/4` with).

Negative controls (explicit pushes):
- canonical bytes fed to `SOA=2` reader (push BSOA `Soa{a,b,c=2}`) → ≥1 differing bit.
- BSOA bytes fed to `SOA=0` reader (push row_bytes=882, expert_bytes=2,032,128) → ≥1 differing bit.
- if either accidentally identical → fail with explicit message.
- Finite/nonzero output required for both controls (not NaN-only).

Injected mutation control: swap the two qs halves in one scratch expert; assert ≥1 diff vs canonical reference (proves layout sensitivity).

Prefill parity: item lists `{96,64,32}` and `{128,100}`; `gu_tiles=18`; dispatch same `gemm_mmq_gu_q8` twice:
- reference: canonical, spec `[9,1,16,4,32,1,1,1,0,1,0]` (RAW=1)
- candidate: BSOA, spec `[9,1,16,4,32,1,1,0,0,1,2]` (RAW=0)
Compare full `b.act` Q8_1 byte stream (`NPAIR*(ff/32)*40`) exactly; 0 diffs + nonzero count. Anchor reference against `gemm_mmq` v4+LUT + `situ_q8` (reuse `gu_fuse_q8` chain or run `--filter gu_fuse_q8`). Repeat prefill arm with `mmv6` BSOA decode over same buffer.

Expected log lines per spec §5.4.

Spec==2 coverage: `spec-check` gate (§6.6) 0/128 both arms; log chosen WAVES for BSOA SITU fixture.

---

## 7. Env / replay / docs
- `README.md` env table: add `CHERRY_GU_BSOA` (strict 0/1, default 0).
- `engine/LOG.md`: L-xxx entry with prefill stats + decode gate pending.
- `bespoke-infer/kernel-kb/`: new record with exact shaderstats/hash/bench outputs (ground rule 0).
- No changes to `mmv6_moe_dedup_body.glsl`, `gemm_mmq.comp`, `gemm_mmq_v5.comp`, `gemm2.comp`, or any down path.

---

## 8. Verification gates (exact commands)

Assume:
```bash
cd /home/vene/Projects/Bespoke
BIN=$PWD/target/release/cherry-inkling2-vulkan
MODEL=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf
REF=/mnt/dura/models/inkling2/ref
QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin
DRAFT=/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf
BASE="CHERRY_MMQ=1 CHERRY_GU_FUSE_Q8=1 CHERRY_SITU_Q8=1"
```

### 8.1 Build / compile / validate
```bash
cargo build --release --bin cherry-inkling2-vulkan
cd bespoke-infer/cores/cherry-inkling2-vulkan
mkdir -p /tmp/bsoa_spv
for f in engine/shaders/*.comp; do
  b=$(basename "$f" .comp)
  glslc -O --target-env=vulkan1.3 -Iengine/shaders -o "/tmp/bsoa_spv/$b.spv" "$f" || exit 1
  spirv-val --target-env vulkan1.3 --scalar-block-layout "/tmp/bsoa_spv/$b.spv" || exit 1
done
spirv-opt --set-spec-const-default-value="0:9 1:1 2:16 3:4 4:32 5:1 6:1 7:0 8:0 9:1 10:2" \
  /tmp/bsoa_spv/gemm_mmq_gu_q8.spv -o /tmp/bsoa_spv/gemm_mmq_gu_q8.bsoa.spv
spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/bsoa_spv/gemm_mmq_gu_q8.bsoa.spv
cargo test --release -p bespoke-cherry-inkling2
```

### 8.2 Cold-cache shaderstats (in-engine)
```bash
DISPLAY="" WAYLAND_DISPLAY="" MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats \
  $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest --filter bsoa 2>&1 | tee /tmp/bsoa_stats.log
```
Acceptance: `gemm_mmq_gu_q8` spec `9,1,16,4,32,1,1,0,0,1,2` and `mmv6` SOA=2 RPW=8 show VGPR ≤ 128, Spilled VGPR/SGPR = 0, Scratch = 0, gu_q8 LDS = 16,384 B. (Standalone-harness occupancy numbers are not an acceptance basis until this in-engine measurement passes; do not cite "4 WGs/CU" as a derived fact.)

### 8.3 On-card selftest
```bash
DISPLAY="" WAYLAND_DISPLAY="" $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest --filter bsoa
DISPLAY="" WAYLAND_DISPLAY="" $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest --filter soa
DISPLAY="" WAYLAND_DISPLAY="" $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest --filter gu_fuse_q8
DISPLAY="" WAYLAND_DISPLAY="" $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest --filter mmv6
DISPLAY="" WAYLAND_DISPLAY="" $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest
```
Acceptance: all filters 0 FAIL; `bsoa` reports 0 bit-different, 0 byte diffs, both negative controls differ, `bsoa: PASS`.

### 8.4 Prefill bit-identity + KL (ABBA)
```bash
for run in 1 2 3 4; do
  for arm in 0 1 1 0; do
    DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 AUX_PROF=1 $BASE CHERRY_GU_BSOA=$arm \
      $BIN --model $MODEL forward --chunk 1024 --last-only \
        $REF/short.tokens /tmp/bsoa_${arm}_${run}.f32
  done
done
cmp /tmp/bsoa_0_1.f32 /tmp/bsoa_1_1.f32
python3 bespoke-infer/cores/cherry-inkling2-vulkan/engine/tools/cmp_logits.py \
  $REF/short.ref.f32 /tmp/bsoa_0_1.f32 200058 $REF/short.tokens
python3 bespoke-infer/cores/cherry-inkling2-vulkan/engine/tools/cmp_logits.py \
  $REF/short.ref.f32 /tmp/bsoa_1_1.f32 200058 $REF/short.tokens
```
Acceptance: `cmp` silent; both KL in golden band (shipped KL ≈ 2.91e-4, top-1 100%, 0 non-finite); paired ABBA prefill win ~120 ms/4096 tok; no other tag regresses > 1 ms.

### 8.5 Decode / verify zero-regression gate
```bash
for run in 1 2 3 4; do
  for arm in 0 1 1 0; do
    DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 AUX_PROF=1 $BASE CHERRY_GU_BSOA=$arm \
      $BIN --model $MODEL bench-depth --depths 0 --seqs 1 --steps 20
    DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 AUX_PROF=1 $BASE CHERRY_GU_BSOA=$arm \
      $BIN --model $MODEL bench-depth --depths 0 --seqs 4 --steps 12
    DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 AUX_PROF=1 $BASE CHERRY_GU_BSOA=$arm \
      $BIN --model $MODEL bench-depth --depths 0 --seqs 8 --steps 12
  done
done
for arm in 0 1; do
  for rows in 1 4 8; do
    DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 AUX_PROF=1 $BASE CHERRY_GU_BSOA=$arm \
      $BIN --model $MODEL --qsa $QSA bench-ram 0 --steps 24 --warm 4 --rows $rows \
        --out /tmp/bsoa_ram_${arm}_${rows}.f32
    cmp /tmp/bsoa_ram_0_${rows}.f32 /tmp/bsoa_ram_1_${rows}.f32
  done
done
```
Acceptance: `cmp` silent all rows; no decode tag grows (`moe_gate_up_situ`/`moe_gate_up` ≤ baseline within 0.05 ms noise); whole `ms/step` ≤ baseline + 0.02 ms. If BSOA consistently slower at n=1, do not ship (rollback to RAW=1; no dual-layout fallback). Report delta for n=1,4,8 and deep depth 32768.

### 8.6 Spec-check
```bash
for arm in 0 1; do
  DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 $BASE CHERRY_GU_BSOA=$arm \
    $BIN --model $MODEL spec-check $REF/short.tokens --prompt 300 --steps 128 \
      --widths 0,1,3,7 --draft $DRAFT
done
```
Acceptance: both arms `spec-check PASS`; 0/128 mismatches per width; BSOA `max |dlogit|` no worse.

### 8.7 Gate summary
| gate | pass condition |
|---|---|
| `glslc -O` + `spirv-val` all `.comp` | green |
| `spirv-opt` BSOA spec + val | green |
| `cargo build --release` / `cargo test --release` | 0 warnings / all tests |
| cold shaderstats gu_q8 BSOA | VGPR 128, 0 spills, Scratch 0, LDS 16,384 |
| shaderstats mmv6 BSOA | VGPR ≤128, 0 spills, LDS unchanged |
| `selftest --filter bsoa` | 0 FAIL, both negative controls differ |
| `selftest` full | 0 FAIL |
| prefill `cmp` / KL | byte-identical to RAW=1; KL in golden band |
| decode bench-depth/bench-ram | bit-identical logits; no tag/step regression (≤0.02 ms) |
| spec-check widths 0,1,3,7 | 0/128 mismatches both arms |
| ABBA | prefill win reproduces; decode neutral |

---

## 9. Implementation order (files)
1. `model.rs` — constants, `soa_flag`, `soa_plan` c, `soa_layout_block`, `soa_plan_b`, `repack_expert_bsoa`, `soa_repack_b`, `gate_up_bsoa_on`, `layout_of`, upload selection, unit tests.
2. `gpu.rs` — `mmv6_spec_soa(u32)`.
3. `tune.rs` — kind migration, clamp, `-bsoa`, version 28.
4. `engine.rs` — `ARM_GU_BSOA`, `arms_for`, boot guard (Card::new before upload), `mmv_moe_situ` clamp, `gemm_moe` guard+raw split, fused dispatch raw/flag, dedup guard, selftest callers.
5. `gemm_mmq_gu_q8.comp` — §2 functions + loop.
6. `mmv6.comp` — `group_dot_bsoa` + branch.
7. `selftest.rs` — `bsoa_check`, filter wiring, `gu_fuse_q8_one` flag.
8. `README.md` + `engine/LOG.md` + `kernel-kb/` record.

No changes to `mmv6_moe_dedup_body.glsl`, `gemm_mmq.comp`, `gemm_mmq_v5.comp`, `gemm2.comp`, or any down path.

---

## 10. Rollback
`CHERRY_GU_BSOA=0` (default) leaves boot path byte-for-byte current row-major SoA. Do not flip default until §8.5 passes. No dual-layout fallback exists.
