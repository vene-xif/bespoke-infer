# SD1 · CPU / PCIe split of missed experts (decode)

**Measured.** 32k, per layer-window: ours PCIe 1.17 experts (1.30 entries), CPU 1.49; Strata PCIe 0.59, CPU 2.42 entries.
T4 window: staging 9.1 ms (ours gq_stage_part) vs 5.7 (fetch_blobs_kernel). Our misses per layer-window 3.14 entries vs
Strata 3.01 (cache at parity). Served A/B of our port (BESPOKE_MOE_PIPE=strata, PCIe 0.35 / 0.25): neutral / worse —
the port was never proven equal to the source.

**Strata (source).**
- Planner: expert_source.cpp `expert_pool_dispatch_multi` ~4912-5030, on the host pool thread: distinct experts in
  routing order; `m = pcie_model.pick(nmiss, (nmiss * pcie_num) >> 8)` (PcieModel off by default → the fixed share; for
  pcie_frac 0.35: 0 PCIe for 1-2 misses, 1 for 3-5, 2 for 6+); the misses with `miss_rank >= nmiss - m` go PCIe (if
  pinned, `fetches < staging_cap && < 64`), every other miss to the CPU pool, uncapped. Plan published to mapped memory
  first (flagA), PCIe share (flagB), CPU rows (flag).
- GPU side: verify.cpp ~2380-2440: wait flagA → copy the plan from mapped → `grouped()` VRAM groups (full width) →
  wait flagB → `fetch_blobs` (384 × 256 threads, uint4) into staging + `rebase_ptrs` → `grouped(p_ptr2, …,
  kPcieGroupRows = 4)`: the PCIe groups as 4 block rows striding over the staged groups (verify.hpp:739) → wait the CPU
  flag fused into `copy_rows_from_mapped` (only the CPU rows cross PCIe).
- Not ours to copy: `STRATA_ROUTE_TAIL_SKIP` (default 7 on CUDA serve, generate.cpp:12168; changes the output; our
  wrapper sets 0). Note it for the owner, do not port without a decision.

**Ours (source).**
- Planner on the GPU: gguf.cu `gq_uplan2_body` (thread 0 walks the leaders; `pcie_num < 0`: first `cpu_cap` misses →
  CPU, rest staged; `pcie_num >= 0`: Strata's formula, CPU uncapped). Host CPU planner gg_cpu.rs:183-225 mirrors it
  (`cap = nmiss - ((nmiss * pn) >> 8)` under pcie_num). In-run arm 1 uses `pcie_num_b` (BESPOKE_PCIE_FRAC_B), both sides.
- flashnext.rs `moe_gq` 7727-8240: `strata = pn >= 0` selects: `defer` (no copy-stream stage), `fetch_full` (384 × 256,
  experts one after another inside one kernel) on the main stream after phase 0, the shared-expert fork joined before the
  combine, phase 1 = the guq / dn kernels launched over the full grid ((inter/32, nq) and (h/rows, nq)) with blocks of
  non-staged experts exiting; CPU gather `gq_cpu_gather` (8 × 256) copies all rows.

**Differences to remove (port faithfulness, step 1).**
1. Phase 1 launch shape: full `nq` grid vs Strata's 4 striding group rows. Give the guq / dn kernels a staged-list mode:
   grid.y = min(n_staged, 4), each block row strides over the staged experts (list from gq_uplan2: `rec_u >= 0`).
2. CPU rows: ours copies every row through gq_cpu_gather; Strata copies only the CPU rows, wait fused. Check
   gq_cpu_gather (gguf.cu ~983) for rows it touches; restrict to `rec_u == -2` rows with the wait in the same kernel.
3. Staging slots: ours `n_stage` slots per layer (stage_ctr); Strata `staging_cap` / 64 per window. Same cap check.
4. Keep our device planner (Strata's host plan is a round trip we do not have) — a known, intended difference.

**In-run A/B (step 2).** Per-arm pipe: `let pn_arm = if ab_arm() == 1 { pcie_num_b } else { pcie_num }` in moe_gq and
`strata = pn_arm >= 0` (capture-time: graphs are keyed by arm already, prefill.rs key `(t, … + 2 * ab_arm)` and the MTP
bucket `+ 6 * ab_arm`). BESPOKE_PCIE_FRAC_B=ours → `pcie_num_b = -1` (our cap split in arm 1). Measure with
BESPOKE_AB=4 at dec8k / dec32k (abl.sh, both seeds) + BESPOKE_CPU_STATS per arm (CPU µs / expert: the DRAM contention
that decided L-174) + BESPOKE_LAYER_TS miss counts.

**Step 3 (if a split wins only at some miss counts).** Port PcieModel (expert_source.hpp:409-485: CPU fit a + c·n_c +
d·n_p, GPU fit g0 + g·n_p, pick m minimising max) — needs per-layer CPU time (gg_cpu post µs) and GPU time (a stamp pair
around phase 1) fed back each window.

**Gate.** Identical outputs per plan (CPU and GPU expert math differ in rounding: KL on the 21-case decode set if the
split changes); in-run A/B win at 8k and 32k.
