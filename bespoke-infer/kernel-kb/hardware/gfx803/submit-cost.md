# amdgpu / RADV — submission cost and memory shared between devices

- Imported host memory (VK_EXT_external_memory_host, a userptr BO) is revalidated by the kernel on every
  vkQueueSubmit of the device: ~14 us per MB (94 MiB -> 1.3 ms per submit; 6 MiB -> 0.1 ms). With buffer device
  addresses RADV includes every BO in every submission, so the cost applies even to submissions that never touch it.
- A dma-buf exported by one device and imported by the other keeps submits cheap (16 us) but serialized the two
  devices' work (implicit sync on the shared BO): pipelined two-card decode lost 23 %. RADV_DEBUG=nobolist: no change.
- What works: each device keeps a private CPU-cached system-memory copy; the host memcpys the rows in use between
  them at the hand-off (after the fence, before the next submit).
- Barrier vs grid barrier (gfx803): dependent dispatch + barrier ~2.3 us; persistent-kernel grid barrier ~1.8 us.
