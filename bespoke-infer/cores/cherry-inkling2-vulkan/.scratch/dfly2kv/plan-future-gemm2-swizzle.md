# PARKED — future micro-experiment: `gemm2` M×N super-tile swizzle (gfx1030)

Status: **parked, not auto-started**. Owner go-ahead required, and only after `L-020a4` / `L-020b` finish.
No GPU work, `cargo`, or engine edits happen in the parallel-prep session that wrote this plan.

## Goal

Test whether a ~10-line change to the dense `gemm2` workgroup mapping improves 32k/131k prefill by keeping a
few weight-row tiles hot in the RX 6900 XT's 128 MB Infinity Cache. Ship as an opt-in toggle
`CHERRY_GEMM2_SWIZZLE=1|4|8`; default `1` = today's order. No quality or memory changes permitted: the gate is
byte-identical logits, then prefill time at both depths.

## Evidence (read-only)

- `engine/shaders/gemm2.comp:22-24,113,128`: `TM = RM*TX = 128`, `TN = RN*TY = 128`; dense dispatch maps
  `m0 = gl_WorkGroupID.x * TM` (weight rows), `off = gl_WorkGroupID.y * TN` (tokens). x is the fast axis,
  so for one 128-token tile every 128-row weight tile is visited before the next token tile.
- `engine/src/engine.rs:1188,1208`: dense spec `[fmt,0,16,8,16,ks,0,0,8,wskip()]` (constant ids 0..9),
  grid `(rows.div_ceil(128), n.div_ceil(128), ks)`. `gpu.rs:389-390` maps array index → constant_id, so id 10
  is free.
- `engine/src/engine.rs:1310,1330`: MoE `gemm2` uses an *indirect item grid* on y (`gl_WorkGroupID.y` =
  routed item, `n_tok` from `p.items`); it must stay `SWIZZLE=1` in this experiment.
- `kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md:26,30-32`: a hot Q8 tensor reads at ~771 GB/s vs
  ~490 GB/s streaming; the 128 MB IFC is the mechanism. The hypothesis is that weight tiles are the reusable
  operand at `--chunk 512` (only `n/128 = 4` token tiles per prefill batch).
- `kernel-kb/deadends.md`, 2026-11-25 gemm2 line: tile knob `tx 32 -> 64` looked 33 % faster but produced NaNs
  (LDS staging overflow). Never adopt a tile/order knob on timing alone.
- `kernel-kb/deadends.md`, 2026-11-27 line: prompts >= 160k wedge the compute ring; cap real probes at 131072.

## Implementation (exact patch, dense arm only)

1. `engine/shaders/gemm2.comp`, after `WSKIP` (line 21):

```glsl
layout(constant_id = 10) const uint SWIZZLE = 1u;  // 1 = current x-fast; 4|8 = SxS supertile, y-fast inside
```

2. Replace line 113 and the dense assignment at line 128 (`off = gl_WorkGroupID.y * TN;`):

```glsl
    uint gx = gl_WorkGroupID.x, gy = gl_WorkGroupID.y;
    if (SWIZZLE > 1u && MOE == 0u) {          // padded grid: x = ceil(nx/S)*S, y = ceil(ny/S)*S
        uint S = SWIZZLE;
        uint bx = gx / S, ix = gx % S, by = gy / S, iy = gy % S;
        gx = bx * S + iy;                     // y-fast within the S x S supertile
        gy = by * S + ix;                     // inverse permutation: every padded tile visited once
    }
    uint m0 = gx * TM;                        // old line 113 (MOE keeps gl_WorkGroupID.x)
...
        off = gy * TN;                        // old line 128, dense branch
```

   The existing `if (off >= n) return;` (line 129) and `if (m0 >= p.M) return;` (line 132) skip padded
   workgroups. `wave_tok0` (line 137) is untouched — subgroup size is unchanged by this experiment.

3. `engine/src/engine.rs`, add one helper near the gemm methods:

```rust
fn gemm2_swizzle(moe: bool) -> u32 {
    if moe { return 1; }
    std::env::var("CHERRY_GEMM2_SWIZZLE").ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&s| s == 1 || s == 4 || s == 8).unwrap_or(1)
}
```

   Append it as the 11th spec element at **both** `engine.rs:1188` and `engine.rs:1310` (MoE passes 1), and
   pad only the dense grid at `engine.rs:1208`:

```rust
let s = gemm2_swizzle(false) as usize;
let gx = if s > 1 { t.rows().div_ceil(128 * s) * s } else { t.rows().div_ceil(128) };
let gy = if s > 1 { self.n.div_ceil(128 * s) * s } else { self.n.div_ceil(128) };
rec.dispatch(self.g(), &p, &push, (gx as u32, gy as u32, ks as u32));
```

   At `--chunk 512`, `ny = 4`: `S=4` is the largest useful setting; `S=8` pads half the grid into early
   returns and is expected to lose. Try `S=8` only at `--chunk 1024+` (or record it as a dead end).

## Gates (run in this order; all on RX 6900 XT, `CHERRY_RESERVE_MIB=1024`)

1. **Bit-exact** — same bf16-KV forward dump, all logits byte-for-byte:

```sh
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
T=/mnt/dura/tmp-aq
CHERRY_RESERVE_MIB=1024 $BIN forward /mnt/dura/models/inkling2/ref/deep32768.tokens $T/swz.s1.f32 --chunk 512 --stride 512
CHERRY_RESERVE_MIB=1024 CHERRY_GEMM2_SWIZZLE=4 $BIN forward /mnt/dura/models/inkling2/ref/deep32768.tokens $T/swz.s4.f32 --chunk 512 --stride 512
cmp $T/swz.s1.f32 $T/swz.s4.f32            # also sha256sum both; mismatch => stop
```

   One output per 512-token chunk (64 rows, ~51 MB) plus `--last-only` for the final logit. If disk allows,
   repeat once with `--stride 8` (4096 rows, ~3.3 GB per dump). Split-K (`ks > 1`) partials keep their z order,
   so they must also be bit-identical; any mismatch means the permutation is not a bijection.

2. **Correctness regression** — `selftest` (full, includes mmv/kv/attn3/attn_pf/KVarN verify-shape), then
   `spec-check` on `g2/deep131072.tokens --prompt 508` widths 0-7 (bit-identical requirement from L-020a3).
   Any FAIL kills the arm; no quality slack.

3. **Prefill A/B** — three interleaved reps per arm, discard rep 0, median of reps 1-3:

```sh
for depth in 32768 131072; do
  for s in 1 4 8; do
    for rep in 0 1 2; do
      CHERRY_RESERVE_MIB=1024 CHERRY_GEMM2_SWIZZLE=$s /usr/bin/time -f "depth=$depth s=$s rep=$rep %e" \
        $BIN forward /mnt/off/bespoke/g2/deep${depth}.tokens $T/swz.prefill.f32 --chunk 512 --last-only
    done
  done
done
```

   Prefill wall time includes attention and dispatch overhead; if available, add `AUX_PROF=1` once per arm to
   separate the `gemm` stage. Do **not** use an in-process env-sweep without `AUX_NO_REPLAY=1`.

4. **Adopt rule** — adopt only if bit-exact + selftest clean + >=3 % median prefill win at *both* depths, with
   no measurable decode regression (`bench-depth --depths 32768,131072 --steps 12 --seqs 1`, 3 reps).
   Otherwise leave `SWIZZLE=1` and log the numbers as rejected.

## Bookkeeping when executed

Before any kernel edit: re-read `kernel-kb/index.md`, `hardware/gfx1030/*`, `deadends.md` (ground rule 0).
After the run: add `kernel-kb/records/2026-11-28_gemm2-swizzle_attempt01.md` using the frontmatter schema of
`records/2026-11-27_mmv7-moe-waves-grid_attempt01.md` (task/platform/stage/state/action/compiled/correct/
tolerance/latency_ms/speedup_vs_baseline/verifier/verdict), plus one line each in `index.md`, `manifest.md`,
and a `deadends.md` row if rejected. Update `engine/LOG.md` only with the measured verdict.
