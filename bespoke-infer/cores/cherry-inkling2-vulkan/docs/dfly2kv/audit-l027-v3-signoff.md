# L-027 v3 sign-off audit

**Verdict: READY** — for implementation handoff. All three findings that withheld READY in `audit-l027-v2-signoff.md` are closed by the v3 patches. Previously signed sections were carried forward, not re-audited.

## 1. Q4_K helper and row-byte API — PASS

Plan §3.3 now specifies `n = 0..3`: scale/min pairs `sm(0/1)` through `sm(6/7)`, quant bytes `16..=143`, and outputs covering all 256 values per superblock. This matches HEAD `bespoke-infer/sdk/weights/src/gguf_dequant.rs:78-102`, including `(d*s)*q - dmin*m` ordering and the complete 6-bit scale mapping. The final scalar byte load is `144*sb + 143`; for the ninth superblock it is exactly `row_bytes - 1`.

Plan §3.2 now uses the real HEAD API, `GgmlType::block(self) -> (elements, bytes)` (`sdk/weights/src/gguf.rs:64-85`), with `TensorInfo::row_bytes()` (`:142-149`). Q4_K gives `(256, 144)`, hence 1296 bytes per 2304-value row. No nonexistent `block_bytes()` / `block_elements()` calls remain.

## 2. Router relay Vulkan memory model — PASS

Plan §4.2 supplies the required `#pragma use_vulkan_memory_model`, `GL_KHR_memory_scope_semantics`, and coherent buffer references. Its sequence is uniform within each workgroup: Phase-1 stores → invocation-scoped `memoryBarrier()` → execution/workgroup `barrier()` → elected Device/Buffer acquire-release `atomicAdd` → second workgroup `barrier()` → winner reads. The release exchange safely re-arms only after every workgroup has incremented. No invocation waits on another workgroup.

Independent in-memory check with this machine's shaderc/glslang 2026.1 and the exact `engine/build.rs` flags, against the repository's real `common.glsl`:

- `glslc -O --target-env=vulkan1.3 -Ishaders`: PASS.
- `spirv-val --target-env vulkan1.3`: PASS.
- SPIR-V: `VulkanMemoryModel` + `VulkanMemoryModelDeviceScope`, `OpMemoryModel PhysicalStorageBuffer64 Vulkan`; `OpMemoryBarrier` scope 5 / semantics 3400; `OpAtomicIAdd` scope 1 / semantics 72; `OpAtomicExchange` semantics 68; two `OpControlBarrier` instructions with scope 2 / semantics 264.

These are the pinned Vulkan-model values claimed by the plan. HEAD `gpu.rs:212-222` already enables both required Vulkan 1.2 features.

## 3. Deferred-seal ownership and command-buffer retirement — PASS

Plan §3.6 peeks `pending_seal` across fallible submission and calls `take()` only on `Ok`; a failed submit therefore leaves the unqueued seal CB and pending frontier retryable. Successful prepend consumes the seal even if the subsequent wait fails, correctly separating queue acceptance from completion.

Retirement is completion-proof: free only after that submission's fence wait succeeds; otherwise retain the `Rec` in `Card.cb_retire` and reap only after a later successful wait on the same queue-serialized `fences[0]`. This addresses both v2 defects: error-path loss and missing manual free. HEAD `Rec` has no `Drop` (`gpu.rs:668-684`), and the old synchronous seal path manually frees after `gpu::wait` (`engine.rs:3229-3236`).

Implementation must preserve R2 at every listed wait site: an `Err` must park an already-consumed seal `Rec` before propagating the error; a bare early `?` must not bypass retirement bookkeeping.

## Verification limits

Read-only source/spec review plus the temporary shader compile/validation above. No GPU, Cargo, repository edit, or Git write. Runtime bit-exactness, ISA no-FMA, RDNA2 execution, and the plan's terminal/error-path tests remain implementation gates; they do not leave a specification blocker.
