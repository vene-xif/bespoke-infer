# PARKED — future micro-experiment: explicit wave32 for `attn3` + `gemm2` (gfx1030)

Status: **parked, not auto-started**. Owner go-ahead required, and only after `L-020a4` / `L-020b` finish.
No GPU work, `cargo`, or engine edits happen in the parallel-prep session that wrote this plan.

## Goal

Add `CHERRY_WAVE32=<kernel_list>` to pin `required_subgroup_size(32)` on subgroup-size-agnostic kernels only
(`attn3`, `gemm2`), after fixing the one hardcoded wave64 lane mask in `gemm2`. Gate on bit-exact logits and
A/B decode/prefill timings. Default: unchanged (no explicit request).

Important context: on cherry (RX 6900 XT, RADV) the engine does **not** request wave64 today
(`engine/LOG.md:26`: "wave32: the engine's wave64 requirement is not requested on RDNA2"), so an A/B on this
card will likely be a no-op. The value is (a) proving these two kernels are subgroup-size-agnostic and (b)
pinning 32 lanes on any device that advertises wave64. Do not claim a speedup unless the timing says so.

## Evidence (read-only)

- `engine/src/gpu.rs:201` enables `subgroup_size_control(true)` and `compute_full_subgroups(true)`.
- `engine/src/gpu.rs:229-232` reads `PhysicalDeviceSubgroupSizeControlProperties`; `wave64 = min <= 64 && max >= 64`.
- `engine/src/gpu.rs:393-398`: `required_subgroup_size(64)` is pushed into the stage **only if `self.wave64`**;
  otherwise the driver's native subgroup size is used. `Gpu::pipe` caches by `(name, spec)` at line 378 — an
  A/B in one process would reuse the first arm's pipeline unless the toggle joins the key.
- `engine/src/gpu.rs:148-169` (`Clone`) and `:125-144` (`Gpu`) must carry any new fields.
- `engine/shaders/gemm2.comp:137`:
  `uint wave_tok0 = subgroupBroadcastFirst(((t & ~63u) / TX) * 4u);` — hardcoded 64-lane wave. With 32-lane
  subgroups, `subgroupBroadcastFirst` only broadcasts within 32 lanes, so lanes 32..63 get the wrong
  `wave_tok0` and `WSKIP` skips the wrong waves. **Fix before enabling wave32.**
- `engine/shaders/attn3.comp:28-37`: `NSUB = 4` spec constant; `acc2[NSUB][16][24]` and `QBS[2][8][3]` are
  already sized for up to 8 subgroups, but `shared float red[3][4]` (line 35) and the reductions at lines
  365/382 hardcode 4.
- `engine/shaders/attn3.comp:509-515`: the phase-3 cross-wigroup fold already branches on
  `gl_SubgroupSize >= 64u`; the KVarN QBS fold (`gl_NumSubgroups / 2`, lines 185/197) is size-agnostic.
- `engine/src/engine.rs:2071`: attn3 spec hardcodes NSUB = `4` (index 5). `engine.rs:1188/1310` build gemm2
  specs; no subgroup-size assumption there.
- `kernel-kb/hardware/gfx1030/subgroups.md`: warns about hardcoded 8 subgroups / 32-lane strides on some RADV
  setups; portable form is `gl_SubgroupSize` and `256u / gl_SubgroupSize`.
- `kernel-kb/deadends.md`, 2026-11-27: in-process env-var arm sweeps without `AUX_NO_REPLAY=1` replay the
  first arm's decode command buffer and measure nothing.

## Implementation (exact patch)

### 1. `gpu.rs` toggle and cache key

- `Gpu` struct (`gpu.rs:125-144`): add `pub wave32_ok: bool` and `wave32_kernels: Vec<String>`; change
  `pipes` key to `HashMap<(&'static str, Vec<u32>, bool), Arc<Pipe>>` (bool = wave32 requested for this pipe).
  Mirror both fields in `impl Clone for Gpu` (`gpu.rs:148-169`).
- In `Gpu::open` near `gpu.rs:229-233`:

```rust
let wave32_ok = sgp.min_subgroup_size <= 32 && sgp.max_subgroup_size >= 32;
let wave32_kernels: Vec<String> = std::env::var("CHERRY_WAVE32")
    .map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
    .unwrap_or_default();
// warn once if a request names a kernel this device cannot run at 32 lanes
```

- In `Gpu::pipe` (`gpu.rs:376-405`):

```rust
let wave32 = self.wave32_ok && self.wave32_kernels.iter().any(|s| s == name);
let key = (name, spec.to_vec(), wave32);
...
let sg_size = if wave32 { 32 } else { 64 };
let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(sg_size);
if wave32 || self.wave64 {
    stage = stage.push_next(&mut sg);
}
```

  Only shader names `attn3` and `gemm2` are in the allow-list; unknown names in `CHERRY_WAVE32` are ignored
  with a warning. `compute_full_subgroups(true)` guarantees 8 full subgroups for a 256-thread workgroup.

### 2. `gemm2.comp` prerequisite (land separately, then A/B)

Replace `gemm2.comp:137`:

```glsl
    uint wave_tok0 = subgroupBroadcastFirst(((t & ~(gl_SubgroupSize - 1u)) / TX) * 4u);
```

Update the adjacent comment (lines 135-136) to say "first lane of this subgroup" instead of "wave".
`WSKIP` then computes the correct first token per subgroup at both 32 and 64 lanes. Everything else in
`gemm2` (shared-memory decode, barriers) is subgroup-size-independent.

### 3. `attn3.comp` / `engine.rs` wave32-safe reductions

- `attn3.comp:35`: `shared float red[3][4];` → `shared float red[3][NSUB];`.
- `attn3.comp:365` and `:382`: replace the four-slot reductions with
  `for (uint w = 0u; w < gl_NumSubgroups; ++w) m[h] = max(m[h], red[h][w]);` and
  `for (uint w = 0u; w < gl_NumSubgroups; ++w) lsum[h] += red[h][w];` (remove the stale `max`/`+` chains).
- `engine.rs:2071`: pass `if g.wave32_for("attn3") { 8 } else { 4 }` as spec index 5 (expose
  `Gpu::wave32_for(&self, name: &str) -> bool` from the fields above). At wave32, LDS grows: `acc2` 6 KiB →
  12 KiB; check occupancy in the A/B, do not assume it is free.
- Leave `dump_mass` (lines 63-75) alone: it reduces 32 lanes (`sh = 16..1`) and is correct at wave32; its
  wave64 partial reduction is pre-existing and out of scope.
- Do not include `attn2`, `attn_pf`, `kv_*`, `mmv*` in `CHERRY_WAVE32`: they have their own lane assumptions.

## Gates

1. **Compile/static** — `cargo check` / `cargo build` for `cherry-inkling2-vulkan` (owner, after L-020a4), then
   shader compile via `selftest` startup. Any Vulkan validation error at pipeline creation kills the arm.
2. **Bit-exact correctness** — all of these must report 0 mismatches in both arms:
   - `selftest` (full; `selftest --filter kv` specifically covers `attn3`, `attn_pf` and the KVarN
     verify-shape fixture `attn_verify_case` at `selftest.rs:1841`, fmt 12/14/15/16/18) with and without
     `CHERRY_KV_SEAL_LAG=256`;
   - `spec-check g2/deep131072.tokens --prompt 508` widths 0..7 (L-020a3 bit-identical requirement);
   - `forward --chunk 512 --stride 512` bf16-KV dump on `deep32768.tokens`, compared with `cmp`/`sha256sum`
     against the `CHERRY_WAVE32` unset dump.
   No KL/top-1 tolerance is allowed: changing subgroup size must not change any reduction order.
3. **A/B benchmark** — 3 interleaved reps per arm, discard rep 0, median of 1-3:
   - decode: `bench-depth --depths 32768,131072 --seqs 1 --steps 12`, with `AUX_NO_REPLAY=1` (or separate
     processes) so the replay cache cannot alias arms;
   - prefill: `forward --last-only --chunk 512` on `g2/deep32768.tokens` and `g2/deep131072.tokens`
     (cap at 131k per the kernel-kb wedge), wall time via `/usr/bin/time -f %e`;
   - arms: unset, `CHERRY_WAVE32=gemm2`, `CHERRY_WAVE32=attn3`, `CHERRY_WAVE32=attn3,gemm2`, with the
     `gemm2.comp:137` fix present in every arm (otherwise the fix, not wave32, is being measured).
4. **Adopt rule** — leave the default empty unless an arm is bit-exact and gives >=2 % median win at both
   depths with no >1 % regression in the other phase. On cherry's native wave32 the expectation is a tie;
   record the tie as evidence that the kernels are subgroup-agnostic, not as a speedup.

## Bookkeeping when executed

Before any kernel edit: re-read `kernel-kb/index.md`, `hardware/gfx1030/subgroups.md`,
`hardware/gfx1030/membw_and_matvec_baseline.md`, and `deadends.md` (ground rule 0). After the run: add
`kernel-kb/records/2026-11-28_wave32-ab_attempt01.md` in the frontmatter schema used by
`records/2026-11-27_mmv7-moe-waves-grid_attempt01.md`, add `index.md` / `manifest.md` lines, and a
`deadends.md` row if rejected (especially the "hardcoded 64-lane mask" failure mode). Update `engine/LOG.md`
only with the measured verdict.
