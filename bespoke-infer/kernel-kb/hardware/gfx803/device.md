# gfx803 (aux1: 2x RX 580 8 GB, Polaris 10) — device facts

- 36 CU, wave64 only (min = max subgroup size 64), fp32 6.17 TFLOPS peak at 1360 MHz, no packed fp16, no int8 dot in
  practice (`shaderIntegerDotProduct` is exposed but emulated), 32-bit integer multiply at quarter rate.
- 8 GiB GDDR5, 256 GB/s; full resizable BAR (all 8 GiB host-visible); `maxMemoryAllocationSize` 4 GiB.
- Vulkan (Mesa RADV 26.0.3): bufferDeviceAddress, 8/16-bit storage, int8/int16/int64, shared float atomics,
  `VK_EXT_external_memory_host` (min import alignment 4 KiB), timeline semaphores, `VK_KHR_external_semaphore_fd`.
  Queue families: graphics+compute (1), compute-only (4 queues).
- Links: card1 06:00.0 PCIe 3.0 x16, card0 05:00.0 PCIe 2.0 x4 (chipset). Both headless.
- Kernel driver: `amdgpu.lockup_timeout=60000,120000,...` (compute 120 s), `gpu_recovery=0`, `kernel.hung_task_panic=1`:
  a compute submission that runs past 120 s (or a hung ring) panics and reboots the box (~6 min).
