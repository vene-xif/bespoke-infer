---
platform: gfx1030
source: experiment (L-006 drafter debug: hostarena vs BAR mirror dumps, 2026-11-25)
verified_on: 2026-11-25, RX 6900 XT, RADV (Mesa), same-process Slice reads after gpu::wait
---

- **Host-visible host-mapped ("hostarena") buffers written by the GPU read STALE from the CPU** after job
  completion: a host read of a hostarena slice written by a finished dispatch returned pre-dispatch values
  (observed repeatedly: tap planes, GEMM outputs; the BAR mirror of the same bytes read correct, diff 0.0).
  The host->GPU direction is fine (GPU reads of host-written weights are coherent).
- Device-local memory mapped into the host (the BAR/dev-local arena the engine uses for tick/ctl/dids) reads
  **coherent** after gpu::wait — use it (or an explicit device->BAR copy) for anything the CPU must observe.
- Consequence for debug tooling: to dump GPU-written intermediates, first `rec.copy` them into a BAR slice in
  the same command buffer, then host-read the BAR slice. Reading hostarena intermediates directly shows
  last-round-stale data and produced several false hypotheses during L-006.
