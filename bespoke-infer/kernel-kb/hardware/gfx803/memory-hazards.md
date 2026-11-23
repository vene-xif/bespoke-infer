# gfx803 — memory hazards that look like kernel bugs

- **VRAM overcommit is silent.** amdgpu evicts buffers to system RAM when allocations exceed VRAM; kernels then read
  over PCIe (x4 on card0) and crawl. Segments that took < 1 s ran past the 120 s lockup and rebooted the box twice.
  Size pools from your own allocation accounting with a reserve (512 MiB here), never from the nominal heap.
- **sysfs `mem_info_vram_used` undercounts**: buffers are placed lazily (on first use), so untouched scratch is not counted.
- **Arena chunk tails count.** A bump allocator with 1 GiB / 256 MiB chunks wasted ~1.3 GiB per card; allocate exact sizes.
- **4 GiB single-allocation cap** (`maxMemoryAllocationSize`): big host slabs must be chunked.
