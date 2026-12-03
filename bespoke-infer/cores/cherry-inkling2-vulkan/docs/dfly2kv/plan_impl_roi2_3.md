# Implementation plan — Prefill ROI #2 + ROI #3, merged with RT1/RT2 fixes

Baseline: `bespoke-infer/cores/cherry-inkling2-vulkan` at `680e8c0` **plus the applied ROI #4-8 changes in the current tree**. This is a read-only plan; no repo file and no GPU binary were touched while writing it. Line numbers are current-tree line numbers.

## 0. Contract and landing defaults

Hard invariants (unchanged by this plan):

1. Decode (`spec == 2` verify, and plain decode with `rows` from distinct sequences at `n <= 8`) keeps `attn3` / `attn_qsa` grids, `attn3`'s KMAX sizing, `ck`/`nch`, `(n,24,1)` `attn_merge` grid, and 60-byte `attn_merge` push exactly as today.
2. ROI #17a ascending-`c` arithmetic and ROI #17b `H[128]` / 16-lane Q8_1 / XOR-1/2 / `blk = h*4 + blk_loc` / 40 B per block are preserved byte-for-byte; the only new epilogue instruction is the between-head barrier.
3. `attn_merge` push stays 60 B; `attn_pf`, `attn_merge_ref`, `attn_qsa_merge`, `PART_BYTES` value, and `src/main.rs` gate semantics outside `bench-ram`/`spec-check` are untouched.

Initial landing defaults (for clean paired A/B — **all three unset ⇒ 0/off**):

| env | initial default | value 1 | after owner gate |
|---|---|---|---|
| `CHERRY_PF_CHUNK_BUDGET` | `0` | `PF_ROWKEY_BUDGET = 7_300_000` | flip `Err(_)` arm to `PF_ROWKEY_BUDGET` |
| `CHERRY_ATTN_MERGE_3H` | `0` | force G3H=1 | flip `Err(_)` arm to `k.pf() && k.n >= gemm_min()` |
| `CHERRY_ATTN_MERGE_C1` | `0` | allow C1 | flip `Err(_)` arm to `true` |

All three parse strictly `0`/`1` with `panic!` on any other value, following `conv_rungrid()` at `engine.rs:117-129`. `CHERRY_CB_PFZ_STABLE` stays default `true`; `CHERRY_MERGE_XQ_O` stays default `true`.

Replay-CB arm bits (`K::arms: u16`, `engine.rs:2130-2134`, `arms_for()` `5034-5092`) are **bits 0..10 occupied**: 0 router, 1 ctrl_down, 2 ctrl_post, 3 conv mode-2, 4 `ARM_ROUTER_GEMV1`, 5 `ARM_ATTN_FUSE`, 6 `ARM_CONV_KV_ROPE`, 7 `ARM_CONV_RUNGRID`, 8 `ARM_QKVR_4ROW`, 9 `ARM_PF_NO_KVQ`, 10 `ARM_QSAK_LDS`. **Free bits are exactly 11..15.** Decision: consume **no new arm bit** for ROI #2/#3. Reason: the toggles are boot-time `LazyLock` constants (no mid-process flip), the pipe cache already keys on `(name, spec.to_vec())` (`gpu.rs:423-451`, `465-493`), and the only recorded value the budget can change (`nch`, hence `attn_pf` `gz`) is pinned by the new key term in §2. If a future same-process arm is ever needed, the next free bit is **11**, not 7..10.

---

## 1. Pure helpers and toggles — `engine/src/engine.rs`

### 1.1 `attn_chunk` at `engine.rs:495-500`

Replace with a pure inner function plus the env wrapper (so unit tests can exercise both arms in one process):

```rust
const PF_ROWKEY_BUDGET: usize = 7_300_000;

fn pf_chunk_budget() -> usize {
    static B: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_PF_CHUNK_BUDGET") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => 0,
                Ok(1) => PF_ROWKEY_BUDGET,
                _ => panic!("CHERRY_PF_CHUNK_BUDGET must be 0 or 1 (got {v})"),
            },
            Err(_) => 0,                 // landing default; flip to PF_ROWKEY_BUDGET after the gate
        }
    });
    *B
}

fn attn_chunk_with_budget(n: usize, maxkeys: usize, min: usize, budget: usize) -> (usize, usize) {
    let nch_max = (PART_BYTES / (n * 8 * 392 * 4)).max(1);
    // B3: never divide by ck == 0, even for min == 0 && maxkeys == 0.
    let mut ck = maxkeys.div_ceil(nch_max).max(min).next_multiple_of(256).max(256);
    if n >= 128 && budget != 0 {
        let want = (budget / n).max(256).next_multiple_of(256);
        ck = ck.max(want.min(maxkeys.next_multiple_of(256)));
    }
    (ck, maxkeys.div_ceil(ck))   // maxkeys == 0 => (256, 0), no division by zero
}

fn attn_chunk(n: usize, maxkeys: usize, min: usize) -> (usize, usize) {
    attn_chunk_with_budget(n, maxkeys, min, pf_chunk_budget())
}
```

Invariants: `ck % 256 == 0`, `ck >= 256`, `ck >= ck_old`, `ck*nch >= maxkeys`, `n*8*nch*1568 <= PART_BYTES`; when `n < 128` the result equals the pre-change pair for every `min`/`maxkeys`.

### 1.2 One tick helper, used by tick, key, `gz`, and dispatch (RT1 §2.4 / RT2 blocker)

Insert next to `attn_chunk`:

```rust
/// (ck, nch) published in the tick for `which`, derived ONLY from replay-key fields
/// (`nb`, `maxkeys`, `spec`). `n` is already rounded when called from segment_cb/visit;
/// write_tick passes the actual row count and this helper rounds it identically.
fn attn_tick_chunk(n: usize, spec: u8, maxkeys: (u32, u32), which: u32) -> (usize, usize) {
    let nb = if spec == 2 { n.min(NMAX) } else { n.next_power_of_two().min(NMAX) };
    if which == 0 { attn_chunk(nb, maxkeys.0 as usize, ckf_min()) }
    else { attn_chunk(nb, maxkeys.1 as usize, 256) }
}
```

### 1.3 New toggles (place after `qsa_k_lds()`, `engine.rs:200-214`)

```rust
fn merge_3h(k: &K) -> bool {
    static ON: std::sync::LazyLock<Option<bool>> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_ATTN_MERGE_3H") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => Some(false), Ok(1) => Some(true),
                _ => panic!("CHERRY_ATTN_MERGE_3H must be 0 or 1 (got {v})"),
            },
            Err(_) => None,                  // landing default: off; after gate: Some(true)
        }
    });
    ON.unwrap_or(false)                      // after gate: ON.unwrap_or(k.pf() && k.n >= gemm_min())
}

fn merge_c1_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_ATTN_MERGE_C1") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false, Ok(1) => true,
                _ => panic!("CHERRY_ATTN_MERGE_C1 must be 0 or 1 (got {v})"),
            },
            Err(_) => false,                 // landing default; flip to true after gate
        }
    });
    *ON
}
```

`merge_3h` default note (RT1 M2): literal `k.pf()` alone would enable G3H on a `multi` decode batch (`plan_batch`, `engine.rs:5639`, sets `multi=true` for `spec != 2` rows sharing a sequence). The gated default `k.pf() && k.n >= gemm_min()` is identical to `k.pf()` for every normal prefill (`n >= 16`) and guarantees `n <= 8` decode keeps `(n,24,1)`. `CHERRY_ATTN_MERGE_3H=1` remains the explicit override that reopens the `xq_o × 3H` case.

`merge_xq_o_on()` (`engine.rs:675-677`) and its gate at `engine.rs:4322-4332` are unchanged.

---

## 2. Tick and replay key — `engine/src/engine.rs`

### 2.1 `write_tick` (`engine.rs:3499-3519`)

Replace the local `chunking` closure calls with the single helper; keep `nb`, `w[5]` stride, `w[8]`, `w[12]` unchanged:

```rust
let nb = if spec == 2 { n.min(NMAX) } else { n.next_power_of_two().min(NMAX) };
let (ckf, nchf) = attn_tick_chunk(n, spec, (maxkeys_full as u32, maxkeys_swa as u32), 0);
// RT1 B1 / RT2 blocker: SWA uses nb, NOT actual n, so nchs is a function of key fields.
let (cks, nchs) = attn_tick_chunk(n, spec, (maxkeys_full as u32, maxkeys_swa as u32), 1);
```

Everything from `let nchf_stride = ...` through `w[14]` stays byte-identical. Decode invariance proof uses the corrected premise (RT2 MAJOR 4): for `nb <= 8`, `nch_max = PART_BYTES/(nb*8*1568) >= 2675`, so for all supported depths (`maxkeys <= 131072`), `maxkeys.div_ceil(nch_max) <= 49 < 256` (SWA min) and `< 512 = ckf_min()` (full). With `budget` active only for `n >= 128`, both `ck` and `nch` are exactly today's values for every `n <= 8`; `nb` vs `n` is inert.

### 2.2 `segment_cb` key (`engine.rs:5094-5155`)

At `5128`, compute `pf` as today (actual `n`, `kp.pf() || n >= 2 && pf_fam("attn")`, `!emu`, `!attn_pf_off()`), then:

```rust
let chunk_keyed = !cb_pfz_stable() || pf;
// RT2 blocker: no pf_split||kvarn() shortcut once the CB is keyed by its chunk counts.
let pf_chunks = if chunk_keyed || pf_split || self.card.kvf.kvarn() {
    attn_chunk(nb, maxkeys.0 as usize, ckf_min()).1
} else { 1 };
// RT1 B1 + RT2 blocker: pin BOTH visits. Zero on decode keeps ROI #10-B's no-churn behaviour.
let (nchf_key, nchs_key) = if chunk_keyed {
    (attn_tick_chunk(nb, spec, maxkeys, 0).1 as u32,
     attn_tick_chunk(nb, spec, maxkeys, 1).1 as u32)
} else { (0u32, 0u32) };
```

Extend the key with a third tuple element; do not disturb the existing two:

```rust
let key = ((m, nb, ob, multi, cands, spec, shallow, sparse, qsa, qsa_chain, dump),
           (pfz, qsa_union, qsa_union8, dev, arms, runs1, rewind_armed, nrun_key),
           (nchf_key, nchs_key));
```

Calls to `record_into` (`5119` uncached, `5151` cached) gain the new **last** argument `chunk_keyed`: `true` on the uncached `has_img/prof/emu/oracle/AUX_NO_REPLAY` path (RT1 M3 — the CB is never replayed, so baking from the current tick is safe), `chunk_keyed` on the cached path. Do **not** recompute `pf` inside `visit`/`record_into` from `k.n` (cached `k.n == nb`, which would misclassify `n=10..15` verify rows — F11).

Add `pub chunk_keyed: bool` to `K` (`engine.rs:2105-2140`); set it in the `kp` literal at `5108` to `false` (`arms_for` never reads it) and in the `record_into` `k` literal at `5161` to the new parameter. The `kh` literal at `5425` uses `..k` and inherits it. No `visit()` signature change.

Soundness statement this establishes: a recorded CB carrying `C1=1` can only replay when `nb`, `spec`, `maxkeys` bucket (via `nchf_key`/`nchs_key`), and both visit chunk counts are identical to recording; this closes the KVarN case, the non-KVarN `pfz==2` collision of RT2, and the SWA `which=1` gap of RT1 B1 simultaneously.

### 2.3 `gz` and `attn3` KMAX (`engine.rs:4192-4196`, `4256-4258`)

- `gz`: keep the predicate; replace the chunk expression with `attn_tick_chunk(k.n, k.spec, k.maxkeys, 0).1 as u32` (`k.n` is already `nb` on cached paths; helper's re-round is a no-op).
- `attn3`: keep `attn_chunk(k.n, MAXPAGES*256, if which == 0 { ckf_min() } else { 256 }).0` and add `debug_assert!(k.n <= 16, "attn3 KMAX sizing requires a decode-sized batch")` immediately above it (RT1 M4). The budget guard makes this inert today; the assert prevents a future silent KMAX/LDS change.

---

## 3. Shader ABI — `engine/shaders/attn_merge.comp` and `common.glsl`

### 3.1 Declarations (`attn_merge.comp:12-23`)

```glsl
#extension GL_EXT_control_flow_attributes : enable
layout(constant_id = 0) const uint G3H = 0u;   // 1 = grid (n,8), 3 query heads per kv head
layout(constant_id = 1) const uint C1  = 0u;   // 1 = host proved one chunk for this visit
#define HJN (G3H != 0u ? 3u : 1u)
#define WG_RED_SPEC 1
#include "common.glsl"
...
shared float H[128];
shared float cm[C1 == 0u ? 1024u : 1u];
shared float ce[C1 == 0u ? 1024u : 1u];
```

`common.glsl:60` becomes (all other includers are unaffected because the macro is undefined for them):

```glsl
#ifdef WG_RED_SPEC
shared float wg_red[C1 == 0u ? 128u : 1u];
#else
shared float wg_red[128];
#endif
```

Do **not** use `#if C1 == 0` (spec constants are not preprocessor symbols). Specialized array *lengths*, not dead-branch stripping, are the guarantee: RT2 verified `glslc -O` keeps fixed-size `OpVariable ... Workgroup` arrays and only the `OpSpecConstantOp Select` length lowers to 1 element.

LDS with `C1=1`: `H` 512 B + `wg_red` 4 B + `cm` 4 B + `ce` 4 B = **524 B ≤ 1 KiB** (without the `wg_red` specialization it would be 1032 B and fail the gate). `C1=0` keeps ≈9 KiB and is unchanged.

### 3.2 `main()` (`attn_merge.comp:24-159`)

Keep `if (r >= tick_n(p.tick)) return;` before any barrier, and keep the tick loads `ck = v[4+2*p.which]`, `nch = v[5+2*p.which]`, `lo/nk/chunks` verbatim. Replace only the mapping and wrap the existing body in the uniform head loop:

```glsl
uint g  = G3H != 0u ? wg : wg / 3u;
uint j0 = G3H != 0u ? 0u : wg % 3u;
uint d  = gl_LocalInvocationID.x;
uint64_t b = (uint64_t(r) * 8u + g) * nch;
for (uint jj = 0u; jj < HJN; ++jj) {
    uint j = j0 + jj, h = g * 3u + j;      // h == wg when G3H == 0
    float o;
    if (C1 != 0u) {
        float m = ldg(p.part, uint64_t(b * 392u + j));
        float M = max(0.0, m);
        float e = exp(m - M);
        float L = exp(-M) + ldg(p.part, uint64_t(b * 392u + 3u + j)) * e;
        float A = 0.0 + ldg(p.part, b * 392u + 8u + uint64_t(j) * 128u + d) * e;
        o = A / L;
    } else {
        // lines 35-104 VERBATIM, with old `h` renamed to `j`; keep the >1024 scalar fallback
    }
    // lines 105-120 VERBATIM, using `h` for oi; rot&4's own barriers unchanged
    if (p.xq_o != 0u) { H[d] = v; barrier(); }        // line 124-125 unchanged
    if (p.xq_o != 0u && d < 16u) { ... blk = h * 4u + blk_loc; ... }  // 127-157 unchanged
    if (jj + 1u < HJN) barrier();                     // H[128] WAR between heads
}
```

The `+ 0.0` in `A` is mandatory (RT2 MINOR 1): it reproduces the general loop's `0.0 + q*ce` for `acc*e == -0.0`. `C1` never sees `chunks == 0` because host requires `ck != 0` and `nk >= 1`.

**Barrier proof (RT1 M1 / RT2 MAJOR 3):** the trailing `if (jj+1u < HJN) barrier();` is the *only* separation between head `jj`'s reads of `H[blk_loc*32+...]` (`xq_o` quant, and `rot&4` reads at `H[d^st]`) and head `jj+1`'s writes `H[d]=o` / `H[d]=v`. It is uniform (loop counter only), stays outside `if (p.xq_o)` and outside `if (C1)`, and is dead when `G3H=0` (`HJN=1`). The `rot&4` barriers (`H[d]=o; barrier();` plus 7× `barrier/write/barrier`) and the `xq_o` staging barrier are unchanged. With `h = g*3+j`, `g∈0..7`, `j∈0..2`, `blk = h*4+blk_loc` covers the same `0..95` as the old `h=wg`, and `oi = r*3072+h*128+d` is unchanged.

---

## 4. Host dispatch — `engine/src/engine.rs:4307-4344`

```rust
let (ckm, nchm) = attn_tick_chunk(k.n, k.spec, k.maxkeys, which);
let mk = if which == 0 { k.maxkeys.0 } else { k.maxkeys.1 } as usize;
let bgv: u32 = spv.filter(|s| s.bg && !s.mass).map_or(0, |_| 1);
let c1: u32 = (merge_c1_on() && k.chunk_keyed && ckm != 0
               && nchm == 1 && ckm >= mk && bgv == 0) as u32;
let g3h: u32 = (merge_3h(k) && !k.emu) as u32;
let p = if g.supports_w32() && std::env::var("CHERRY_ATTN_MERGE_W64").is_err() {
    g.pipe_w32("attn_merge", &[g3h, c1])?
} else {
    g.pipe("attn_merge", &[g3h, c1])?
};
...
rec.dispatch(g, &p, &push, (k.n as u32, if g3h != 0 { 8 } else { 24 }, 1));
```

Push construction and `assert_eq!(push.0.len(), 60, ...)` stay identical. `ckm >= mk` (RT2 MINOR 2) — not merely `nchm == 1` — is required because `w[5]` can be widened by the sparse stride at `engine.rs:3509-3510`; the shader still computes `b` from the tick's `nch` (including the stride), so slot layout stays correct while `chunks == 1`. `attn_qsa_merge` (`engine.rs:4307-4311`) is untouched.

`G3H=0` identity: `h = (wg/3)*3 + (wg%3) == wg`, so all `dst`/`gate`/`xq_o` indices are bit-identical to today.

---

## 5. Fixtures and unit tests

### 5.1 `engine/src/selftest.rs:6470-6633` — `attn_merge_check`

- Keep `NMAX_FIX=4`, `NCH_FIX=1200`, partials/gate buffers, chunk list `{0,1,3,4,5,7,16,128,129,512,1024,1200}`, `n∈{1,4}`, `rot∈{0,4}`, tie + chunk-5 NaN, and both wave pipelines. `attn_merge_ref` keeps `spec=&[]`.
- Replace the single `pcand`/`pcand32` with four candidate pipelines per wave size: `spec=[0,0]`, `[1,0]`, `[0,1]`, `[1,1]` (constant ids 0/1 = `G3H`/`C1`), cached together with their grid width: `G3H=0 → (n,24,1)`, `G3H=1 → (n,8,1)`. Never dispatch a C1 case on the 24-wide grid or a G3H case on the 24-wide grid by accident (RT1 m3).
- Assertions:
  1. `[0,0]` and `[1,0]`: bit-identical to `attn_merge_ref` on the full 48-case matrix × both wave pipelines (96 runs each).
  2. `[0,1]` and `[1,1]` only where `nch==1 && bg==0 && ck!=0`: bit-identical to ref. Add ticks `{ck=4096,nch=1,pos=r}` and `{ck=256,nch=1,pos=r}` (the `ck>nk` form ROI #2 produces) and a widened-stride tick `w[5]=nch+1, bg=0` (RT2 MINOR 2 / RT1 m2).
  3. C1 NaN case: temporarily set `pd[slot(0,0,0,1)] = f32::NAN` (save/restore the original), run a `[*,1]` case with `chunks==1`, and require bit-identity with ref (NaN payload/operand-order lock).
  4. `tick_n=2, n=4` case with `[1,1]`: rows `>= 2` write no `dst`/`xq` bytes.
  5. `xq_o` overlap cases (RT2 MAJOR 3): for `spec=[1,0]` and `[1,1]`, `rot∈{0,4}`, `xq_o!=0`, compare the Q8_1 region byte-for-byte with `x_quant.comp` on ref f32 **and** replay the same recorded CB after poisoning the region (existing 6563-6587 mechanism). This is the only fixture that exercises the `H[128]` cross-head WAR barrier, since production gates `xq_o` to `!pf`.
  6. Keep the `attn_qsa_merge` half at 6592-6630 unchanged.
- Update the barrier/LDS accounting comment (RT2 MINOR 3) to: `H` 512 B + `wg_red` 512 B + `cm` 4096 B + `ce` 4096 B for C1=0; 524 B total for C1=1 after both array-length specializations; explicit barriers per head = 2 chunk + 2 `wg_max` + 2 `wg_sum` (general only) + 14 `rot&4` (when armed) + 1 `xq_o` staging (when armed) + 2 inter-head (G3H=1).

### 5.2 `engine/src/engine.rs` unit tests

Add `#[cfg(test)] mod pf_chunk_tests` after `seal_tests` (`engine.rs:7870`) using `attn_chunk_with_budget`:

- budget=0 lock: `n ∈ 1..=16 × maxkeys ∈ {0,1,255,256,512,1024,2048,8192,131072} × min ∈ {128,256,512}` equals the pre-change formula with the new `>=256` clamp (decode bit-lock; includes `(0,0) → (256,0)`).
- budget=1 invariants: `n ∈ {128,256,512,1024,2048,4096} × maxkeys ∈ {128,1024,2048,4096,16384,32768,131072}` assert `ck%256==0`, `ck>=256`, `ck>=ck_old`, `ck*nch>=maxkeys`, `n*8*nch*1568<=PART_BYTES`.
- replay-key test: for `n=2048`, `maxkeys=(1024,1024)` and `(4096,1024)`, `spec=0`, `budget=1`, assert `(nchf_key,nchs_key)` from §2.2 differs (1 vs 2 in `nchf`), which closes the non-KVarN `pfz==2` collision. Add the SWA boundary test with **`budget=0`** (the control arm): `maxkeys=(1024,256)` → `nchs=1`, `maxkeys=(1024,512)` → `nchs=2`; assert the keys differ, locking RT1 B1. With `budget=1` SWA `nchs` is 1 at every depth because `want >= window`, but the key still pins that value.

---

## 6. Decode CLI gates — `src/main.rs`

### 6.1 `bench-ram` (`main.rs:278-287`, `1042-1071`)

Add to `Cmd::BenchRam`:

```rust
/// rows in the decode microbatch (distinct sequences; 1/4/8 gate)
#[arg(long, default_value_t = 1)]
rows: usize,
/// optional raw f32 logits dump for paired bit-identity comparison
#[arg(long)]
out: Option<PathBuf>,
```

Update the match arm `Cmd::BenchRam { depth, rows, steps, warm, out }`:

```rust
anyhow::ensure!((1..=8).contains(&rows), "--rows must be 1..=8 (got {rows})");
let mut e = Engine::new(&cli.model, &cli.device, rows.max(2), cli.pool_pages)?;
anyhow::ensure!(e.qsa_enabled(), "bench-ram needs --qsa <indexer> ...");
let pages = depth.div_ceil(256) + 1;
let total_pages = pages * rows;
anyhow::ensure!(total_pages <= 2048 && total_pages <= e.npages(), "...");
e.qsa_ram_evict(0, total_pages)?;
for r in 0..rows {
    e.set_pages(r, &((r * pages) as u32..((r + 1) * pages) as u32).collect::<Vec<_>>());
    e.qsa_advance(r, depth as u32);
    if e.card.kvf.kvarn() { e.preseal_for_bench(r, depth as u32); }
}
let mut dump = Vec::new();
for si in 0..steps {
    let pos = (depth + si) as u32;
    let t1 = std::time::Instant::now();
    let logits = e.run(&Batch {
        rows: (0..rows).map(|r| (r, pos, 1000 + si as u32 + r as u32)).collect(),
        outs: vec![0], img_rows: vec![],
    })?;
    if out.is_some() {
        for row in &logits { for &v in row { dump.extend_from_slice(&v.to_le_bytes()); } }
    }
    ... existing CHERRY_STEP_TRACE + warm/tavg logic ...
}
if let Some(p) = out { std::fs::write(p, &dump).context("write --out")?; }
```

Distinct `res` per row keeps `multi=false` (`engine.rs:5639`), so the gate exercises the real decode `(n,24,1)` path. Keep the existing printed `bench-ram {depth}: ... ms/step` line (append `rows={rows}` to the label).

### 6.2 `spec-check` (`main.rs:195-205`, `744-752`)

No CLI code change: `--prompt`, `--steps`, `--widths`, `--draft` already exist; `--draft-max` and `--gen` do not, and `widths` is an option, not a positional. Use exactly:

```bash
$BIN --model $MODEL --device 03:00.0 --qsa $IDX \
  spec-check $TOK --prompt 300 --steps 128 --widths 0,1,3,7 --draft $DRAFT
```

`--widths 0,1,3,7` is one comma-separated argument; `w=7` gives 8 verify rows and is legal (`DBLOCK=8`, `main.rs:752`).

### 6.3 Executable gate commands (paired A/B; `$A` = all three `=0`, `$B` = budget `=1` only, `$C` = budget `=1`, `3H=1`, `C1=1`)

```bash
for rows in 1 4 8; do
  env $A $BIN --model $MODEL --qsa $IDX bench-ram 32768 --rows $rows --steps 96 --warm 4 --out /tmp/a.$rows.bin
  env $C $BIN --model $MODEL --qsa $IDX bench-ram 32768 --rows $rows --steps 96 --warm 4 --out /tmp/c.$rows.bin
  cmp /tmp/a.$rows.bin /tmp/c.$rows.bin
done
env $A $BIN --model $MODEL --qsa $IDX spec-check $TOK --prompt 300 --steps 128 --widths 0,1,3,7 --draft $DRAFT
env $C $BIN --model $MODEL --qsa $IDX spec-check $TOK --prompt 300 --steps 128 --widths 0,1,3,7 --draft $DRAFT
```

Pass = `cmp` silent and `spec-check PASS: greedy streams bit-identical for widths 0,1,3,7`; ms/step within noise.

---

## 7. Verification gates, in this order

1. **Static** (one run each):
   ```bash
   glslc -O --target-env=vulkan1.3 -Iengine/shaders engine/shaders/attn_merge.comp -o /tmp/am.spv
   spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/am.spv
   cargo build --release -p cherry-inkling2-vulkan
   cargo test  -p bespoke-cherry-inkling2
   ```
2. **`RADV_DEBUG=shaderstats`**, one 1-token boot per variant: `spec=[0,0]` → VGPR ≤ 72, 0 spills, LDS ≈9 KiB; `spec=[1,1]` → VGPR ≤ 72, 0 spills, **LDS ≤ 1 KiB**. If LDS stays ~9 KiB, the array-length specialization failed — stop and report; the ROI #3 LDS/occupancy claim is void.
3. **`selftest --filter attn_merge`** with §5.1 matrix: every candidate case 0 bit-diffs / 0 byte-diffs, including the `xq_o × G3H=1 × rot=4` replay case and the widened-stride C1 case.
4. **GPU A/B** (`AUX_PROF=1`, `--chunk 2048`, depths 0/8k/16k/32k): attribution first (`attn_pf`, `attn_merge` must move; `qkvr/kvq/qsa_k/conv/rel` must not move >1 %), then wall. Acceptance: `attn_merge` ≤25 % of baseline at depth 0 and no other label >1 % growth; otherwise revert per ground rule 4.
5. **Losslessness**: §6.3 decode gates; prefill KL 4-case suite (KL gate 2.9e-4, top-1==1); 32k forward L-020a/L-022 acceptance band (record KL delta and max abs Δlogit, **not** bit-equality because accumulation order changes).
6. **Kernel-KB (ground rule 0)**: `records/2026-12-0X_pf-roi2-rowkey-budget_attempt01.md` and `records/2026-12-0X_pf-roi3-merge-3head-c1_attempt01.md` with schema fields, `nch` table, shaderstats lines, fixture matrix and paired decode numbers; rows in `index.md`; `deadends.md` entry only if G3H=1 at `n<=8` regresses.

## 8. Landing order / deletion criteria

1. Land §1-§2 and §6 with all three toggles default 0: pure plumbing + fixtures; decode and `spec=[0,0]` must be bit-identical.
2. `CHERRY_PF_CHUNK_BUDGET=1` only (`3H=0`, `C1=0`): run §7.4/§7.5, record `nch` table and KL deltas.
3. `CHERRY_ATTN_MERGE_C1=1` (`3H=0`): §7.2 LDS gate + §7.3 `[0,1]` cases.
4. `CHERRY_ATTN_MERGE_3H=1`: §7.3 `[1,*]` and `xq_o` overlap cases + §6.3 paired decode. Then flip the three `Err(_)` defaults to their post-gate values; keep `=0` as the documented rollback arm.
5. Delete a knob that does not pay for itself (no timing win, or any decode/losslessness gate fails): remove its constant, spec-constant argument, and grid branch rather than shipping a dead toggle. Keep the measured effect in the ledger.
