# Spec: IC wins — DFlash-2 ring hotness, sorted expert dispatch, per-buffer NOALLOC

Read-only audit, 2026-11-30. All line numbers against `bespoke-infer/cores/cherry-inkling2-vulkan/`
(the only core with `dspark.rs` / `router_dedup.comp`; `aux-inkling2-vulkan` has neither). No repo file touched, no GPU run.

Platform facts (kernel-kb `hardware/gfx1030/membw_and_matvec_baseline.md`, measured 2026-11-24):
cherry = RX 6900 XT (gfx1030), Navi 21's 128 MB Infinity Cache; large streaming mat-vec ≈ 490–507 GB/s DRAM,
IC-cached tensors measure ≈ 770 GB/s (1.5–1.6× DRAM). The task's "1.72 TB/s vs 485 GB/s" overstates the
IC gain: the repo-verified ceiling for cached replay is ~770 GB/s. Size every win below against 1.5–1.6×, not 3.5×.

Relevant tensor sizes (audited):
- `output.weight`: Q5_K, 316 MB (kb baseline table) — a single head GEMV streams ~3.5× the IC.
- DFlash-2 rings: 5 layers × 2 × 2112 cells × KV_POS(1088 B) = 22,941,696 B = **21.9 MiB**
  (`dspark.rs:24,147`, alloc `dspark.rs:517-521`) — fits the IC with room to spare.
- MoE gate_up expert slice: IQ3_XXS, K=2304, 2×1152 rows/expert ≈ 2.0 MiB/expert, 128 experts.

---

## 1. DFlash-2 context injection vs `output.weight` — already AFTER; do not move

**Verdict: injection already runs AFTER the head. There is no before→after move to make in `record_into`.**

Single call site + ordering evidence:

| Step | Lines | What it touches |
|---|---|---|
| guarded conv rewind (spec≠0) | `engine.rs:3809-3813` → `dspark.rs:600-607` | conv_hist only, not the rings |
| tap capture during 48 visits | `engine.rs:3815-3847`, copies `engine.rs:3925-3936` | `d.taps` planes only |
| **head: `output.weight` GEMV** | `engine.rs:3939-4005` — gather `3941-3946`, `let head = &c.w.globals["output.weight"]` `3944`, chunked dispatch loop `3955-3987` (`chunk = 16` at `3956`, `rec.tag = Some("head")` `3983`), softcap fallback `3988-3993`, two-stage topk `3994-4006` | streams 316 MB |
| **DFlash-2 inject** | call `engine.rs:4008-4012` (`d.inject(&k, rec, spec == 1)`); body `dspark.rs:614-644`: `dspark_mix` ntaps=4 `620-624`, `fc.weight` mmv `625`, rmsnorm `626`, per-layer k/v GEMMs `628-630`, `dspark_nrq` K/V writes into the rings at `kvk(il)`/`kvv(il)` `631-640` | writes the 21.9 MiB rings **last** |
| H2 handoff | `engine.rs:4014-4024` | 88 B push, no big traffic |

Consequence: inside the committed/verify CB the ring stores are the last bulk traffic, so **round 1** of the
draft reads the rings IC-hot, exactly as the "keep them hot" idea wants. `grep -n inject` shows `engine.rs:4010`
is the only call site; the resume path is safe too — `engine.rs:5384-5388` documents that every resume prefills
≥1 row under spec=1 before the first draft read, and that prefill re-injects through the same
after-the-head ordering.

### The residual eviction is inside the draft CB, and injection order cannot fix it

`record_dflash2` (`dspark.rs:866-971`, one cached CB per kind, replayed every round by `spec_draft`,
`engine.rs:5330-5348` with submit+host wait per round):

1. per-layer `dspark_attn` reads the rings (`dspark.rs:906-908`, indirect grid from `dtick[48..51]`);
2. then the draft head **streams the target `output.weight`**: `dspark.rs:937-939`
   (`k8.mmv(rec, &c.w.globals["output.weight"], self.hcorr.addr, ...)`; same pattern for stock chain
   `dspark.rs:821` and 2DSD `844`);
3. topk + `dflash2_select` + dids copies (`940-968`); host reads `dids`, replays the CB for the next round.

So from **draft round 2 onward the ring reads are DRAM-cold** — the previous round's 316 MB head GEMV
evicted them. The head cannot move after the ring reads (select needs its logits to build round k+1's
input), so no intra-CB reorder helps. The only clean fixes are allocation-policy side, and they hit the
wall audited in §3 (no per-buffer NOALLOC in Mesa 26). Note the mmv at `939` is nb=1 (one row per round):
batching all chain rows into one head GEMV does not apply — each round's input depends on the previous
round's selection. [INFERENCE] expected loss per round: re-reading 21.9 MiB rings (+ the ~draft weights)
from DRAM ≈ 21.9 MB @ ~500 GB/s ≈ 44 µs; at W=7 that's a meaningful but not dominant slice of a ~14 ms/step
verify stream — measure (`AUX_TRACE` CB timing or `rec.step` head tags) before building anything.

### One genuine ordering wart worth logging (chunked prefill)

`record_into` injects each microbatch's rows at its own `4010`, but only the final microbatch has
`nout > 0` → `3939`. Earlier microbatches record ring writes that the *following* microbatch's 48-visit
weight stream + final head evict before any draft round reads them. Only the last chunk's cells survive.
Fixing it means deferring inject to after the last microbatch's head, which requires per-microbatch tap
retention (the `taps` planes are overwritten every microbatch, `engine.rs:3933-3935`) — a buffer-layout
change, not a move. Log as a follow-up; the per-pass ordering is already correct.

---

## 2. Expert-ID sorted dispatch for verify `gate_up` — router_dedup already computes the exact table

**Verdict: feasible with one extra store loop in `router_dedup.comp` + three host-line changes; zero extra
dispatches, direct grid, arithmetic identical to tuned mmv6 3408.**

### Today's machinery

- Verify path (`spec=2`, n=2..8) forces the ungrouped per-row expert kernels (bit-exactness vs solo decode,
  `engine.rs:3103-3111`). `dedup = moe_dedup_on() && ... (2..=8).contains(&k.n)` — **default ON**
  (`engine.rs:75-83, 3114`).
- `router_dedup` replaces the router tail (`engine.rs:3149-3166`) and its closing WG builds
  `p.list[offs[e] + rank] = original pair index` — **experts ascending, stable within an expert**
  (`router_dedup.comp` header `:20-23`, scatter loop `:149-157`), i.e. exactly a sorted (tok=pair/k,
  k=pair%k) stream table. A full `rec.barrier(g)` at `3166` exists only because `mmv6_moe_dedup` reads the
  **indirect** args from `items`/`items_dn` words 1..3 (command-processor fetch races a shader store).
- `gate_up` default dispatch is the **direct** grid: `mmv_moe` (`engine.rs:3191/3238` → `1931-1963`) or the
  fused-SiTU `mmv_moe_situ` (`3217-3219` → `1968-2010`), tuned choice `3408` = flags 4 (UNR=1) + WAVES=8
  (`tune.rs:12,19,65-79`; `engine.rs:85`). Grid `(row-tiles, ≤2D, pairs)`; `mmv6.comp` MOE path reads
  `pair = SORTED ? ids[64+slot] : slot` (`mmv6.comp:297-301`, constant id 11 at `:24`), expert =
  `ids[pair]`, x row = `pair / top_k`, output row = **pair (original index)**.
- The sorted table is currently produced by a **separate** `moe_pair_order` dispatch (`engine.rs:3200-3208`,
  shader 21 lines) gated by `CHERRY_MOE_SORTED=1`, **default OFF** (`engine.rs:46-48`). When it is on, the
  L-025 comment (`engine.rs:3197-3199`) records: same destinations, same dot products, only grid.z order →
  bit-identical.

### The change (4 edits)

1. `router_dedup.comp` Phase 3 scatter loop (`:149-157`): each pair already computes `(e, offs[e]+rank, i)`.
   Add `GU32(p.ids).v[64u + offs[e] + rank] = i;`. Scratch contract holds: `ids` is `NMAX*top_k = 8192`
   entries, only `[0, n*k)` (≤64) is routed data (`moe_pair_order.comp:5-7`). One 128-lane loop over ≤64
   pairs in a WG that already runs — no grid, dispatch or barrier change.
2. `engine.rs:3200`: skip the `moe_pair_order` dispatch when `dedup` (the table now ships with the router).
   Its condition already lacks a `!dedup` guard — with dedup on today it *re-sorts redundantly* when
   `CHERRY_MOE_SORTED=1`.
3. `engine.rs`: feed `sorted = pairs <= 64 && (dedup || moe_sorted())` into the direct gate_up dispatch —
   i.e. at `mmv_moe` call path (`1938`) and `mmv_moe_situ` (`1979`). K pipeline: same tuned 3408 choice,
   extra specialization constant only (`mmv6_choice_situ(t, ch, pairs, sorted)` already takes the flag,
   `tune.rs:61-63`).
4. Keep the `rec.barrier` at `3166` — still needed for the fmt-11 NVFP4 down projection's indirect args
   (`engine.rs:3246-3251` → `mmv6_dedup_down` `2015-2048`). The gate_up dispatch itself needs no barrier:
   in-CB dispatch ordering covers shader→shader reads of `ids[64..]`.

This is deliberately NOT `mmv6_moe_dedup` for gate_up: that variant is opt-in, indirect, and measured
1.00x for a structural reason — `group_dot_shared` burns all MAXR pair slots per item (kernel-kb
`2026-11-29_mmv6-moe-dedup-cold-bench_attempt01`: 20 unique experts at 32 pairs = 80 slot dots). The
sorted-direct path keeps one real dot per pair and changes only scheduling order.

### Bit-exactness

Per-pair arithmetic, x row and destination are untouched; only the grid.z→pair mapping changes. Each pair's
`b.gu`/`b.act` row is written at its original index, `situ` maps per row, down dispatches per pair, and
`combine` sums each token's k experts in fixed `rw` order (`engine.rs:3256-3262`). Acceptance check: the
existing greedy spec-check (widths 0,3 on `deep.tokens`, the L-012 oracle at `engine.rs:3107-3110`) plus
`selftest` MoE filter; expect 0 diffs, same bar as L-025.

### IC/L2 rationale and honest size

Within a token the router already emits experts ascending (`router_dedup.comp` Phase 1 ranks by descending
probability, but dedup's own ids order is per-slot; within-token duplicates are adjacent because Phase 1
picks strictly descending winners — no two equal experts per token ever exist). Only **cross-token**
duplicates are scattered: token-major slot order puts them up to `n·k − 1` = 63 slots apart ≈ 63 × 2 MiB
≈ 126 MB of expert traffic — exactly the "evicted 100 MB later" regime where the 128 MB IC loses them.
Sorted, every duplicate lands adjacent → the second read hits L2/IC. n=8 verify: 64 pairs ≈ 46-49 unique
experts ⇒ ~15-18 duplicate re-reads ≈ **30-36 MiB DRAM→IC per MoE layer**; ×46 MoE layers ≈ 1.4-1.6 GB of
the ~3.1 GB verify-step weight traffic moves from DRAM (~500 GB/s) to cache (~770 GB/s). n=2 (16 pairs,
~1-3 dupes): near-neutral. Decision gate (kb rules: cold buffers / in-engine only, no hot microbench):
A/B via the existing toggle semantics, W=3 and W=8 greedy streams on `deep.tokens`; adopt at ≥2 % verify
step, delete otherwise (ground rule 4). Note `router_dedup` also serves non-spec multi-row decode (same
2..8 window) — the win extends there, but so does the measurement.

Risk: none to output bits; one dead-code path (the `moe_pair_order` dispatch stays for the
`dedup == false` ungrouped windows, e.g. `arms & 1 == 0` n>8 fallback — keep it).

---

## 3. Per-buffer `AMDGPU_VM_PAGE_NOALLOC` on Mesa 26 RADV — NO (and the global knob is gone too)

**Verdict: no Vulkan flag or extension sets MALL/NOALLOC per buffer. In the installed Mesa 26.0.8 even the
global `AMD_DEBUG=mall_noalloc` option no longer exists in the tree.**

Evidence, this machine (Mesa 26.0.8-1ubuntu0.3, kernel 7.0 UAPI headers):

- Kernel UAPI: `AMDGPU_VM_PAGE_NOALLOC (1 << 9)` is a flag of `struct drm_amdgpu_gem_va` — a **VA-mapping**
  flag (`/usr/include/drm/amdgpu_drm.h:898-899`, same in the libdrm copy). In current master it is accepted
  at exactly **one** site: `amdgpu_gem_va_ioctl`'s `valid_flags`
  (`drivers/gpu/drm/amd/amdgpu/amdgpu_gem.c:875-881`), and lowered to `AMDGPU_PTE_NOALLOC` (bit 58, gfx10+)
  by `gmc_v10_0_get_vm_pte` (`gmc_v10_0.c:506-509`). The 2022 GEM_CREATE-side conversion
  (`amdgpu_gem_va_map_flags`) no longer exists in master (`grep` finds no reference) — the flag cannot ride
  the GEM_CREATE ioctl anymore, so a Mesa fork could not even bolt it onto buffer allocation without a
  kernel change.
- Semantics, so the intended win is correctly scoped (Christian König, amd-gfx 2022-05-11): NOALLOC still
  **hits** cache lines; misses simply do not allocate MALL. It neither speeds reads nor bypasses the cache —
  its only use is keeping a 316 MB streamer from evicting hot lines (exactly §1's residual problem).
- Mesa source audit: sparse blobless clone of `gitlab.freedesktop.org/mesa/mesa`, checked out at the exact
  **`mesa-26.0.8` tag** and at `main` (ea263ee), `git grep` over `src/` + `include/`: **zero** hits for
  `mall_noalloc` / `MALL_NOALLOC` anywhere in `src/` (bare `NOALLOC` strings occur only as hardware
  register-bit names in `src/amd/common/sid.h` + `src/amd/registers/gfx1*.json` — SDMA/UTCL1
  `LLC_NOALLOC` fields, no code path consumes them for buffer mappings — and the
  `src/gallium/winsys/amdgpu/drm/{amdgpu_winsys,amdgpu_cs,amdgpu_bo}.c` allocation files are clean).
  The option's whole
  history was radeonsi-only (Mesa 22.2/23.1: `si_debug_options.h` option + `si_buffer.c` setting
  `RADEON_FLAG_MALL_NOALLOC` on VRAM buffers — never reachable from RADV, which shares no part of that
  path), and it was **removed between tags `mesa-23.1.0` and `mesa-24.2.0`** (verified by tag bisect;
  absent at 24.2, 25.0, 25.2, 26.0.8, main). The premise "global `AMD_DEBUG=mall_noalloc`" is therefore
  stale for this machine's Mesa 26.0.8: neither a global nor a per-buffer knob exists.
- Vulkan API surface (installed headers, `VK_HEADER_VERSION 341` + registry `vk.xml`):
  `VkMemoryAllocateFlagBits` = DEVICE_MASK / DEVICE_ADDRESS / CAPTURE_REPLAY / ZERO_INITIALIZE_EXT only
  (`vulkan_core.h:5442-5451`); no extension name matches MALL/Infinity/noalloc. Memory-adjacent extensions
  are unrelated: `VK_EXT_memory_priority` (eviction priority), `VK_EXT_memory_budget`,
  `VK_EXT_pageable_device_local_memory` (ROCr-only, off RADV), `VK_EXT_map_memory_placed` (CPU VA). No
  AMD vendor extension touches cache allocation; `RADV_DEBUG`/`AMD_DEBUG` offer no per-buffer variant.
- Plumbing dead-end, independent of the above: RADV BOs are mapped through the kernel-managed always-valid
  path (`amdgpu_gem_object_open` → `amdgpu_vm_bo_add` / shared update, no flags parameter). A dma_buf
  imported from a self-created BO reuses the BO's existing auto-mapping — the one path that can carry
  NOALLOC (an explicit GEM_VA MAP) applies only to addresses userspace allocates, i.e. not to RADV's.

Options if the §1 ring-hotness win is worth the plumbing budget: (a) **upstream** a per-BO noalloc
capability (kernel GEM flag + RADV hook) — months of maintenance, contradicts "regenerate, don't maintain";
(b) accept the round-2+ cold ring reads and take the §2 win, which costs ~20 lines; (c) measure first —
per §1, the loss to protect against is ~44 µs of ring re-stream per draft round on a ~14 ms step, while §2
moves ~1.5 GB of verify traffic. §2 pays first.

---

## Summary of decisions

1. **No injection move**: `engine.rs:4010` already sits after the head block `3939-4005`; ring stores are
   the CB's last bulk traffic (`dspark.rs:631-640`). The remaining eviction is the per-round draft head
   (`dspark.rs:937-939`) and is not order-fixable. Log the chunked-prefill inject ordering as a follow-up.
2. **Build the sorted-direct gate_up**: one store loop in `router_dedup.comp` (`:149-157`), `sorted` flag
   wiring at `engine.rs:1938/1979`, skip `moe_pair_order` when `dedup` (`engine.rs:3200`), keep the
   indirect-args barrier (`3166`). Bit-exact by the L-025 contract; A/B at W=3/8, adopt at ≥2 %.
3. **Per-buffer NOALLOC does not exist** in Mesa 26 / Vulkan 1.4+; even the global option was removed. Do
   not budget any IC-protection work that depends on it.
