# L-026 verified implementation spec — `attn_pf` RT 21 → 42

**Status:** implementation-ready after read-only audit. No repository file, GPU, Cargo, or Git write was used.  
**Target:** `bespoke-infer/cores/cherry-inkling2-vulkan/`.  
**Contract:** FP32 path remains bit-identical to RT=21; FP16 staging stays off; RT=42/FP16=0 must fit two 256-thread workgroups per RDNA2 CU by LDS and must not spill.

## 0. Audited snapshot

Line numbers below refer to this exact snapshot:

| File | SHA-256 |
|---|---|
| `engine/shaders/attn_pf.comp` | `c5716f850c2dd2d8767a0fec2fabdeb5d6f7c381b18aa4703dcfb923b491ec8e` |
| `engine/src/engine.rs` | `94ab6fbdc13d7a0eb98db194fdadbec1c9f47668f7131ff9f2029f918545369e` |
| `engine/src/selftest.rs` | `d60fedf8d71118255e5132e6295485c0d9ed5fc2f1fdac25b2484ddf476564a5` |
| audited draft | `c0dc524c8573d6551313f683372e9c7ebb26fd9e0fe8fd19121b473080693c53` |

Re-read the named anchors at execution time; edits will shift later lines.

## 1. Draft audit: line references and corrections

Every source line reference in the draft resolves to the claimed current code:

| Draft reference | Verified current anchor | Result |
|---|---|---|
| shader line 24 | `#define RT 21u` | correct |
| shader lines 69–71 | `qi = t >> 2`, `ri = qi / 3`, `hj = qi % 3`, `qlive = qi < 3u * RT` | correct |
| shader lines 98–109 | `qv[8]`, `q16[8]`, `acc[8]`, `m/l`, `rq[4]`, `snk` | correct |
| shader lines 195–215 | relative-bias producer, `Tb[qi][key] = bias` | correct |
| shader lines 217–234 | score/PV consumer, `Tb[qi][key]` | correct |
| shader line 44 | `shared float Tb[3u * RT][KB + 1u]` | correct |
| shader lines 28–33 | `Ks`, `Vs`, `Ks16`, `Vs16` | correct |
| shader lines 45, 51–53 | `seg_end`, `AKS`, `BKS`, `CVS` | correct |
| shader lines 61–95 | tile bounds, segment loop, `r/live` | correct |
| shader lines 236–252 | partial-record writes | correct |
| `engine.rs` after line 75, before line 77 | after `attn_pf_f16()`, before the `pf_fam` doc comment | correct |
| `engine.rs` line 2062 | `g.pipe("attn_pf", ...)` | correct |
| `engine.rs` line 2099 | `dispatch(..., (k.n.div_ceil(21), 8, gz))` | correct |
| `selftest.rs` line 1606 | `g.pipe("attn_pf", ...)` | correct |
| `selftest.rs` line 1612 | `dispatch(..., (1, 8, 1))` | correct |

Supporting anchors also verified: `kv.glsl:30-33` owns spec ids 0–3; `attn_pf.comp:26` owns id 4; `gpu.rs:397-415` maps spec-array index directly to `constant_id`.

### Corrections required before implementation

1. **Use a 63-query stride, not 64.** A 21-row pass contains exactly `21 * 3 = 63` query vectors. Four lanes are intentionally idle in every pass. A 64 stride splits row 21 between passes and leaves eight tail lanes inactive in pass 1; 63 aligns both passes to whole rows and to the RT=21 staging partition.
2. **Never use the draft's lane-divergent `if (qi >= 3u * RT) continue`.** It would skip workgroup barriers for only some invocations. Use a workgroup-uniform segment/pass guard and per-lane `qlive` predicates instead.
3. **Correct the `Tb` flat index.** Its row pitch is 17 floats, not 16. RT=42's last accessed element is `125 * 17 + 15 = 2140`, not 2015; the array has 2142 elements.
4. **Restrict RT to exactly 21 or 42.** The draft's `.max(21)` alternative accepts unsupported values and invalidates the two-pass mapping/LDS proof.
5. **Bind `rt` once per dispatch site.** Pass the same value to the pipeline specialization and `grid.x`; do not read the environment twice.
6. **Do not claim “no VGPR growth” or guaranteed residency from source scope alone.** The loop keeps only one query state live in the source, but exact VGPR/scratch allocation is a backend gate.
7. **Do not claim halved key staging.** K/V are restaged per pass. Whole-row passes plus pass-bounded key windows preserve the RT=21 staging work; the win can only come from fewer workgroups/segment-loop overhead and scheduling.
8. **Replace the raw `VGPR > 128` reject rule.** RDNA2 residency depends on wave mode, allocation granularity, workgroup size, LDS, and barriers. Require the compiler/profiler to show two workgroups resident and zero scratch/spill.
9. **Bound `klo/khi/ksplit/kb_lo/kb_hi` per pass.** Using the whole 42-row segment for both passes scans extra keys and can change the 49,152-key split decision, partial slots, and merge order.

## 2. Host-side changes

### 2.1 `engine/src/engine.rs`

Insert after current line 75:

```rust
const ATTN_PF_RT_DEFAULT: u32 = 21; // candidate phase; flip to 42 only at G5

/// L-026: attn_pf row tile. Only the two proven configurations are accepted.
pub fn attn_pf_rt() -> u32 {
    match std::env::var("CHERRY_ATTN_PF_RT").as_deref() {
        Ok("21") => 21,
        Ok("42") => 42,
        _ => ATTN_PF_RT_DEFAULT,
    }
}
```

At current line 2062, bind once and append spec id 5:

```rust
let rt = attn_pf_rt();
let pp = g.pipe("attn_pf", &[sp[0], sp[1], sp[2], sp[3], attn_pf_f16(), rt])?;
```

At current line 2099, use the same value:

```rust
rec.dispatch(g, &pp, &pushp, (k.n.div_ceil(rt as usize) as u32, 8, gz));
```

After all candidate gates pass, change only `ATTN_PF_RT_DEFAULT` to `42`. `CHERRY_ATTN_PF_RT=21` is the permanent RT=21 escape. Invalid values fall back to the phase default, matching existing toggle style; they never select an unsupported RT.

### 2.2 `engine/src/selftest.rs`

At current line 1606:

```rust
let rt = crate::engine::attn_pf_rt();
let p = g.pipe("attn_pf", &[f.kf, f.vf, f.kbf, f.vbf, crate::engine::attn_pf_f16(), rt])?;
```

Keep current line 1612 as `(1, 8, 1)`: `pf_case` has `n = 3` (`selftest.rs:1568`), its tick has one chunk (`:1585`), and both RT values cover the fixture in one tile.

These are the only two `attn_pf` pipe sites. Every `attn_pf` specialization array must contain exactly six entries: ids 0–5.

### 2.3 `engine/shaders/attn_pf.comp`

Replace current line 24:

```glsl
layout(constant_id = 5) const uint RT = 42u;
```

The host always supplies id 5. The shader default of 42 is safe during the candidate phase because RT=21 arms explicitly specialize id 5 to 21.

## 3. Shader restructuring

### 3.1 Required loop placement

Keep the existing segment loop. Hoist only sequence invariants that are identical across passes:

- current lines 86–89: `base`, `r0`, `sealed`, `pt`, `rs`;
- current line 110: `Cache cc`.

Compute the key window and split decision per pass from the intersection of the segment with that pass's 21-row range: current lines 90–95 (`pos_first`, `pos_last`, `klo`, `khi`, `ksplit`) and current lines 112–114 (`kb_lo`, `kb_hi`). Using the whole 42-row segment for both passes would scan extra keys and could change `ksplit` at the 49,152-key threshold.

Inside each segment, after `send = seg_end` and its barrier:

```glsl
for (uint qp = 0u; qp < RT / 21u; ++qp) {
    // Uniform over the whole workgroup: qp, start, send, r_lo are uniform.
    uint pass_start = max(start, r_lo + qp * 21u);
    uint pass_end = min(send, r_lo + (qp + 1u) * 21u);
    bool pass_live = pass_start < pass_end;
    if (pass_live) {
        // Current lines 90-95, but anchored to this pass:
        uint pos_first = row_pos(p.tick, pass_start);
        uint pos_last = row_pos(p.tick, pass_end - 1u);
        uint klo = (p.window != 0u && pos_first + 1u > p.window) ? pos_first + 1u - p.window : 0u;
        uint khi = pos_last + 1u;
        bool ksplit = kvn_fmt(KQ) || (p.window == 0u && khi > 49152u);
        uint kb_lo = ksplit ? min(khi, klo + z * ck) : klo;
        uint kb_hi = ksplit ? min(khi, klo + (z + 1u) * ck) : khi;

        uint qi = qid + 63u * qp;
        uint ri = qi / 3u, hj = qi % 3u;
        bool qlive = qid < 63u && qi < 3u * RT;

        uint r = r_lo + ri;
        bool live = qlive && r >= start && r < send;

        // Current per-query body, in its original order:
        // pos/lo; qv/q16/acc/m/l/rq/snk; staged; kb loop; partial writes.
        // Tb producer and consumer both use Tb[qi][key].
    }
}
```

Replace current lines 69–71 with:

```glsl
uint qid = t >> 2, sl = t & 3u;
```

Wrap the complete per-query body, not only the load and score snippets:

- current lines 84–85: `r`, `live`;
- current lines 90–95 and 112–114: pass-bounded key/split windows, evaluated after `pass_start/pass_end`;
- current lines 96–109: `pos`, `lo`, query/softmax state;
- current line 111: `staged = 0xFFFFFFFFu`, reset for each pass;
- current lines 115–235: the full `kb` loop, including K/V staging, all barriers, bias production, score and PV;
- current lines 236–253: partial writes.

Keep `start = send` outside the `qp` loop.

### 3.2 Barrier and predicate rules

- `qp`, `pass_start`, `pass_end`, `pass_live`, and the pass-bounded `kb_lo/kb_hi` are workgroup-uniform. A skipped `pass_live` body is skipped by every invocation, so skipping its barriers is legal.
- `qid == 63` means `t == 252..255`. These four invocations are inactive for query math in every pass but still execute K/V staging and every barrier in a live pass.
- Bias production remains `if (live) { ... Tb[qi][key] = bias; }`.
- Score/PV remains `if (qlive) { ... }`.
- Preserve the existing key-loop `if (!live || kpos < lo || kpos > pos) continue;` before the `Tb[qi][key]` read. Thus a query valid for the tile but outside the current segment never reads unwritten `Tb`.
- Partial writes remain `if (live)`.
- Do not add a lane-divergent `continue` around any region containing `barrier()` or subgroup operations.

### 3.3 Why the aligned pass guard matters

Each pass is exactly 21 local rows:

- `qp = 0`: local rows 0–20, `qi = 0..62`;
- `qp = 1`: local rows 21–41, `qi = 63..125`.

`pass_live` is the overlap test between that 21-row range and the current segment. It prevents a segment wholly in one half of a 42-row tile from staging K/V twice. Each pass then uses `pass_start/pass_end` for `pos_first/pos_last`, so its key range and `ksplit` decision equal the corresponding RT=21 workgroup. This also preserves the 49,152-key boundary: a first pass ending at key 49,152 stays unsplit while a second pass ending later splits, exactly as RT=21 does.

## 4. Thread-to-query mapping proof

Let `qid = t >> 2` and `sl = t & 3`. Each query vector owns four consecutive lanes, one per 32-dim slice.

| RT | pass | `qi` range produced | valid `qi` | inactive lanes | local rows |
|---:|---:|---:|---:|---|---|
| 21 | 0 | 0–63 | 0–62 | `t=252..255`, `qi=63` | 0–20 |
| 42 | 0 | 0–63 | 0–62 | `t=252..255`, `qi=63` | 0–20 |
| 42 | 1 | 63–126 | 63–125 | `t=252..255`, `qi=126` | 21–41 |

For every valid `qi`:

```text
ri = qi / 3       in 0..RT-1
hj = qi % 3       in 0..2
r  = r_lo + ri
```

The valid sets are disjoint and complete: RT=42 covers `qi = 0..125` exactly once, with `sl = 0..3` exactly once per `qi`. Maximum valid values are `qi=125`, `ri=41`, `hj=2`.

The draft's 64-stride mapping is complete but rejected: pass 0 takes `qi=63` (row 21, head 0), while pass 1 starts at `qi=64` (row 21, head 1). It splits a row across passes and misaligns the 21-row staging ranges.

### Tail rows

```text
r_lo = tile * RT
r_hi = min(n, r_lo + RT)
rows_in_tile = r_hi - r_lo
send <= r_hi
live = qlive && r >= start && r < send
```

Therefore `live => ri < rows_in_tile`. Any `ri >= rows_in_tile` is excluded before q/rq/sink loads, bias production, score consumption, or partial writes. Inactive `qi=126` has `ri=42`, but `qlive` is false. `grid.x = ceil(n/42)` covers every global row in exactly one tile.

## 5. LDS budget

Declared arrays, with `KB=16`:

| Array | RT=21/FP16=0 | RT=42/FP16=0 | RT=42/FP16=1 |
|---|---:|---:|---:|
| `Ks[16][36]` vec4 | 9,216 B | 9,216 B | 9,216 B |
| `Vs[16][36]` vec4 | 9,216 B | 9,216 B | 9,216 B |
| `Ks16 + Vs16` f16vec4 | 16 B | 16 B | 9,216 B |
| `Tb[3*RT][17]` float | 4,284 B | 8,568 B | 8,568 B |
| `seg_end` | 4 B | 4 B | 4 B |
| `AKS + BKS + CVS` | 3,072 B | 3,072 B | 3,072 B |
| **Total** | **25,808 B** | **30,092 B** | **39,292 B** |
| **Two workgroups** | **51,616 B** | **60,184 B** | **78,584 B** |

The listed sizes are naturally aligned; no inter-array padding is required. The driver-reported value remains a G3 gate.

**RT=42/FP16=0 passes the LDS condition for two workgroups per 64 KiB RDNA2 CU:**

```text
30,092 B = 29.3867 KiB <= 32,768 B per workgroup
2 * 30,092 = 60,184 B <= 65,536 B per CU
headroom = 2,676 B per workgroup = 5,352 B per CU
```

FP16=1 is 38.37 KiB per workgroup and cannot retain two-workgroup residency. Keep `CHERRY_ATTN_PF_F16=0`; its packed-dot path is already rejected in L-020a5.

### `Tb` bounds

```text
row pitch = KB + 1 = 17 floats
elements = 126 * 17 = 2142
last read/write = 125 * 17 + 15 = 2140
last byte offset = 2140 * 4 = 8560 < 8568 B
```

The draft's `125 * 16 + 15 = 2015` used the wrong pitch. `Ks/Vs` use the unchanged `sidx()` mapping; maximum `sidx` is 34 within `[36]`.

## 6. Register pressure and live ranges

### Source-level liveness

Outside `qp`: tile/grid values, `qid/sl`, sequence invariants, and cache descriptor.

Inside one `qp` only:

- `pass_start/pass_end`, pass-bounded `pos_first/pos_last/klo/khi/ksplit/kb_lo/kb_hi`, `qi/ri/hj/qlive/r/live/pos/lo`;
- `qv[8]` = 32 FP32 registers;
- `q16[8]` = eight f16vec4 values, present only in the FP16-specialized path;
- `acc[8]` = 32 FP32 registers;
- `rq[4]` = 16 FP32 registers;
- `m`, `l`, `snk` = 3 FP32 registers;
- `staged`, loop counters, addresses, and K/V dequant temporaries.

The persistent query-state subtotal is therefore **83 FP32 register equivalents per lane** before addresses/temporaries, plus `q16` when FP16=1. K/V dequant temporaries overlap that state inside the `kb` loop and are the likely peak.

`qv/q16/acc/rq/m/l/snk` die at the end of the pass after the partial write. The next pass starts a new lifetime. Do not declare two-element state arrays or manually unroll the passes; that would create simultaneous query states and invite spills.

### What is and is not verified

- Verified: one source-level query state; aligned four-lane groups; no second state live across `qp`; candidate GLSL compiles and validates for RT=21 and RT=42.
- Not verified offline: ACO VGPR count, allocation granularity, scratch usage, or actual residency. `glslc`/`spirv-val` do not perform RDNA2 register allocation.
- G3 must record the actual VGPR count and prove zero scratch/spill plus two 256-thread workgroups resident for RT=42/FP16=0. Reject if either condition fails.

## 7. Partial-buffer write proof

The record layout is unchanged: 392 FP32 values per `(row, kv-head, chunk)`:

```text
m[3]       indices 0..2
l[3]       indices 3..5
acc[3][128] indices 8..391
```

Current shader lines 236–252 compute:

```text
b0 = (r * 8 + g) * nch
main chunk = ksplit ? z : 0
main byte offset = (b0 + main_chunk) * 392 * 4
```

Header writes use `hj` and `3 + hj`. Accumulator writes end at:

```text
8 + hj*128 + sl*32 + 4*e + 3
maximum = 8 + 2*128 + 3*32 + 4*7 + 3 = 391
```

Empty chunks use `c = 1..chunks-1`, with `chunks <= nch`; split writes use `z < gz = nch`. Thus every write stays inside its own 392-float record and inside the existing `PART_BYTES` allocation. RT changes none of these offsets or counts.

The mapping proof gives one writer for every `(r, g, hj, sl)` and no writer for tail/invalid rows. `pf_case` reads chunk 0 at `(r*8*392 + gidx*392)` (`selftest.rs:1650`) and remains valid because its fixture is unsplit with `nch=1`.

## 8. Exactness and performance contract

### Exactness

For a given global row/head/slice, the FP32 operation order is unchanged:

1. q load;
2. eight vec4 dots;
3. two `subgroupShuffleXor` reductions;
4. bias addition;
5. online `m/l/acc` update in increasing key order;
6. partial write.

Only `qi`, its `Tb` address, and the enclosing workgroup/pass change. The four-lane score groups remain aligned. Pass-bounded key windows preserve the baseline key range and split decision; K/V restaging reproduces the same FP32 values. Accept only measured bit identity; compiler-generated changes are not presumed harmless.

### Performance truth

The aligned passes and pass-bounded key windows preserve the RT=21 staging work, including `n=1..1024` and segments crossing a pass boundary. Therefore this change does **not** halve global K/V reads, dequant work, or LDS staging traffic. It reduces:

- `grid.x` from `ceil(n/21)` to `ceil(n/42)`;
- workgroup launch/scheduling overhead;
- segment metadata iterations when adjacent sequences share one 42-row tile.

The 3% deep-prefill target is a hypothesis, not a derived saving. If the measured mechanism does not pay, reject RT=42 rather than relaxing correctness gates.

## 9. Implementation and verification sequence

### G0 — offline shader gate

Compile and validate the edited shader for RT=21 and RT=42. All `attn_pf` pipe arrays must have six entries.

**Already run read-only on the exact structural candidate in this spec:** `glslc -O --target-env=vulkan1.3` plus `spirv-val` passed for both RT defaults. No output files were written.

### G1 — RT=21 baseline identity

Using the new binary with `CHERRY_ATTN_PF_RT=21`:

- `cmp` short-token and deep32768 logits dumps against the pre-L-026 binary;
- full selftest: 0 FAIL;
- `selftest --filter kv`: 0 FAIL;
- `selftest --filter vision`: 6/6.

### G2 — RT=42 correctness

Use `CHERRY_ATTN_PF_RT=42`, `CHERRY_ATTN_PF_F16=0`, and `AUX_NO_REPLAY=1` for every in-process A/B:

- paired short/deep32768/deep131072 dumps;
- nonfinite count 0;
- target and acceptance: `max |dlogit| = 0` versus RT=21;
- zero `amdgpu` timeout/device-loss events.

### G3 — ISA/resource gate

For RT=42/FP16=0, capture compiler/profiler output:

- source-declared LDS 30,092 B; driver-reported LDS <= 32,768 B and two-workgroup total <= 65,536 B;
- actual VGPR count recorded;
- zero scratch/spill operations;
- two 256-thread workgroups resident per CU;
- no packed-FP16 instruction in the FP32 path.

### G4 — speed gate

Warm up, discard warm-up samples, alternate RT=21/42 arms, use medians, and bypass replay:

- `forward --chunk 512 --last-only` at 32k and 131k;
- require at least 3% median 131k improvement;
- 32k regression no greater than 2%;
- decode `bench-depth` regression no greater than 2%.

### G5 — default promotion

Only after G0–G4 pass, set `ATTN_PF_RT_DEFAULT = 42` and rerun G1. Record the attempt in `kernel-kb/` and the engine LOG, including failures.

## 10. Reject rules

Reject and retain RT=21 if any of the following occurs:

- lane-divergent barrier control flow is introduced;
- mapping duplicates or misses any `(row, head, slice)`;
- any tail/invalid row accesses q/rq/sink/`Tb`/partial memory;
- driver-reported LDS exceeds 32,768 B per workgroup or 65,536 B for two workgroups;
- scratch/spill is nonzero or two-workgroup residency is not achieved;
- any fixture, bit-identity, nonfinite, TDR, or vision gate fails;
- median 131k improvement is below 3%, or the 32k/decode regression bars are exceeded.

Do not relax the selftest `1e-3` m/l and `2e-3` accumulator bands to salvage the candidate.
