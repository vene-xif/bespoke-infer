---
platform: gfx1030 (cherry, RX 6900 XT 16 GiB)
source: measurement (amdgpu sysfs + Vulkan memory heap + cherry-inkling2-vulkan load logs)
verified_on: 2026-11-24, cherry (desktop, RADV, desktop idle at 381 MiB)
---

# VRAM and the desktop budget on cherry

- Device-local heap total: **16,368 MiB** (`VkPhysicalDeviceMemoryHeap` DEVICE_LOCAL; sysfs
  `/sys/bus/pci/devices/0000:03:00.0/mem_info_vram_total` = 17,163,091,968 B = 16,368 MiB).
- Desktop baseline (Firefox/Wayland/X with hardware acceleration **disabled**, software video playback):
  **~350-380 MiB** `mem_info_vram_used` before the engine starts.
- Desktop reserve policy (owner): the engine must keep **≥ 768 MiB of VRAM outside its allocations**
  (`CHERRY_RESERVE_MIB`, default 768) and always count the pre-existing desktop usage plus a 256 MiB driver margin:
  `non_engine = max(base_used + 256 MiB, CHERRY_RESERVE_MIB << 20)`; pool = `(total - non_engine - own_allocs) / page_bytes`.
- Measured at the engine's full configuration (weights 10,863 MiB + scratch 539-652 MiB + bar 9 MiB):
  pool **963 pages at k8v8** / **1,260 pages (4,095 MiB) at k6v6** (pages of 256 tokens x 8 full-attention slots,
  4.37 / 3.33 MB per page); post-load `mem_info_vram_used` 15,727-15,788 MiB — free VRAM ~580-640 MiB with the
  desktop loaded; the 1,024-page / 262,144-token context fits at k6v6 together with 2 resident slots.
- Checked by: `cherry-inkling2-vulkan forward <tokens> <out>` (prints the two budget lines) and
  `cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used`.
- Same lesson as gfx803 (`hardware/gfx803/memory-hazards.md`): amdgpu places buffers lazily, so sysfs undercounts
  untouched allocations — budget from the engine's own arena counters, not from sysfs. Overcommit evicts to system
  RAM silently and crawls.
