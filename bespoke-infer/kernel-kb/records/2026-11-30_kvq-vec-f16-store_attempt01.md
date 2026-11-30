---
task: kvq.comp batch-KV commit store, bf16 (fmt 0) / f16 (fmt 7) cells: f32 k/v [n][8][128] -> 256 B rows, n up to NMAX 2048
platform: gfx1030
stage: refine
state: memory-bound (store-issue: 114 GB/s from scalar dword stores, 517 GB/s from vec4 stores on the same harness)
action: replace the 16 per-lane u32 stores of the fmt 0/7 path with 4 uvec4 (16 B) stores, loop restructured g = 0..3 over dwords
compiled: yes
correct: yes (0 bit-diffs vs the base shader on the host microbench)
tolerance: 0 (byte-exact)
latency_ms: -13.72 at 4k (microbench delta, host-reported)
speedup_vs_baseline: 4.5 (114 -> 517 GB/s)
verifier: /tmp/kvq_base.comp vs /tmp/kvq_vec.comp microbench (host-reported numbers); glslc -O --target-env=vulkan1.3 + spirv-val + cargo build --release (0 warnings); engine selftest kvq byte-exact loop covers fmt 0 and 7 (not re-run here: zero-GPU task)
verdict: adopted
---

**Evidence.** 114 -> 517 GB/s store bandwidth, -13.72 ms at 4k, 0 bit-diffs across the full active
buffer (host microbench, coordinator-run). The promoted shader compiles clean and `spirv-val` is
green; the selftest kvq gate compares every fmt's batch cell bytes against the CPU quantizer model
(fmt 0/7 included) and was green on the base at promotion time.

**Why it worked.** The base loop issued 16 `global_store_dword` per lane (64 lanes x 4 dword-blocks
covering one 256 B row); RADV cannot coalesce 4 B stores to the row's contiguity. Packing 4 words
per `uvec4` store cuts store instructions 4x and emits `global_store_dwordx4`. Legal because for
fmt 0/7 `kv_cell = 256` and the batch plane stride is a multiple of 2048 B, so every thread's
64-B window (`blk * 64`) starts 16-B aligned, and the arena aligns `bkv` to 256 B
(`buffer_reference_align = 16` satisfied). Row addressing is untouched: n, kv head, blk mapping,
SWA ring wrap and the block-format (q8_0 / nibble) paths are byte-for-byte the base's.

**When to apply.** Any KV-like writer whose target cells are a multiple of 16 B with a 16-aligned
base: f16/bf16 rows, tile code planes (N*16 B rows), etc.

**When not to apply.** Strides that are not 16 B multiples - q8_0's 136 B cell (the L-020a4 comment
in kv.glsl: batch/ring cells are "not 16-B" there) - or scalar nibble/scale stores; keep the U32/U16
paths there.
