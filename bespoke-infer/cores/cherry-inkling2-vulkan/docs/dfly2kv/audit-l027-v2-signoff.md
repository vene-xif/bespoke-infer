# L-027 v2 sign-off audit

**Verdict: NOT READY.**

Audited `plan-l027-v2-clean.md` against `audit-l027-and-qsa-sel.md`, HEAD `29c3ff7fa3fd61f2c000f8906f89200acf763b8c`, and the actual GGUF. Read-only: no GPU, Cargo, Git writes, or repository edits. This is the only file written.

## Prior blockers

The five prior **BLOCKER** findings are A-1, A-2, A-3, B-1, and B-2.

| Finding | Result | Evidence |
|---|---|---|
| A-1 complete Q4_K dequant | **FAIL** | The 6-bit `sm()` mapping is now correct, but plan §3.3 line 224 says 64-value chunks `n = 0..2`. HEAD `sdk/weights/src/gguf_dequant.rs:91` uses `(0..256).step_by(64)`, i.e. **n = 0,1,2,3**. The plan omits the fourth chunk: 64 values per superblock, **576 values per embedding row**. |
| A-2 real verify width from tick | **PASS** | §3.4 derives `rows = tick_n`, `w = rows - 1`, asserts `tick_nout == rows`, and parameterizes comparisons, bonus row, hand words, and emitted IDs. The power-of-two bucket remains launch geometry only. |
| A-3 deferred-seal terminal/error drain | **FAIL** | Happy-path call sites are comprehensive, but §3.6's `drain_seal` does `pending_seal.take()` **before** `gpu::submit(...)?`. A submit error therefore drops the pending seal while `c.sealed` remains advanced, exactly the error-path loss A-3 prohibited. Command-buffer retirement is also absent. |
| B-1 router relay | **FAIL** | Count-then-exit is deadlock-free and its barriers are workgroup-uniform, but the specified atomic is **relaxed**, not release/acquire; the pre-publish `memoryBarrierBuffer(); barrier();` is not a workgroup-uniform buffer-memory barrier. It does not establish the claimed cross-workgroup happens-before. |
| B-2 effective mirror choice | **PASS** | §4.1 reproduces HEAD `mmv_l`'s post-choice rewrites, including `nb > 1` mmv4/mmv6 fallback and `AUX_NO_MMV7/3`; the `emu` early return matches `v2 = !self.emu`. |

**Result: 2 resolved, 3 not genuinely resolved.** D-DET is separately assessed below.

## 1. Q4_K geometry: correct; helper coverage: incorrect

Actual GGUF metadata/data layout:

```text
token_embd.weight      type 12 (Q4_K), dims [2304, 201024]
row_bytes              2304 / 256 * 144 = 1296 B
nbytes                 201024 * 1296 = 260,527,104 B
                       248.4580078125 MiB (approximately 249 MiB)
nbytes mod 4096        1024
last real byte         578,967,551 (file-relative)
token_embd_norm.weight F32 [2304], 9216 B, begins at 578,967,552
vocab_size_unpadded    200058
```

The embedding end is exactly the norm tensor's GGUF offset. §3.1's geometry and §3.2's `dims[0] == D`, `dims[1] >= vocab_used`, row-byte, total-byte, gain-type, and gain-size checks are correct in substance. The `+64` allocation slack is correct; scalar U8/U16 loads need no vec4 alignment.

For a 256-value Q4_K block, HEAD's four 64-value chunks use scale pairs `sm(0/1)`, `sm(2/3)`, `sm(4/5)`, and `sm(6/7)`, with quant bytes `16..143`. The plan's `n = 0..2` reaches only `sm(0..5)` and quant bytes `16..111`; it never reads `qs[96..127]` (`112..143`). This is not a bounds problem—it is missing data. In the actual final superblock, all 64 omitted values in each checked row were nonzero.

Required correction: **`n = 0..3`**, with `(s1,m1)=sm(2*n)`, `(s2,m2)=sm(2*n+1)`, `qq = U8(blk + 16 + 32*n + l)`, and outputs `64*n+l` / `64*n+32+l`. With that correction, the full 6-bit scale/min transcription and operation order `(d*s)*q - dmin*m` match HEAD `gguf_dequant.rs:78-101`; explicit rounded `precise` temporaries are the right anti-FMA contract. The final Q4_K byte read is then exactly `nbytes-1`, inside the real tensor and before the slack.

Compile-time correction: §3.2 calls nonexistent HEAD methods `GgmlType::block_bytes()` / `block_elements()`. HEAD exposes `GgmlType::block() -> (elements, bytes)` (`gguf.rs:64-92`). Derive the check from that API.

## 2. D-DET: PASS under the existing wave64 contract

Plan §2.2 fixes the prior non-uniform-loop barrier bug:

- `iters = (nblk_g + 1023) >> 10` is workgroup-uniform; every invocation executes both barriers in every iteration. The existing row/dense early exits are also workgroup-uniform.
- Dead lanes set `m = 0`; they still execute subgroup collectives and barriers.
- `mypre` is read before iteration 1's barrier; `ssw[par]` elect-writes precede that barrier and reads follow it.
- Iteration 2's barrier prevents reuse of parity `par` while stragglers still read the previous parity. Carrying `par` into pass 4 is necessary and correctly mandated.
- `ssw[2][4]` is valid for four wave64 subgroups. HEAD `gpu.rs:414-418` requests required subgroup size 64 on wave64 devices, including RDNA2.
- Emission is an exclusive prefix in ascending lane/block order. `i < K` guards every write; increments may continue but cannot write OOB. The trailing barrier publishes final `s_pre` before padding.

A static model of the specified scan matched the exact oracle list for the tie fixture, all-zero `K+1`, dense `K`, random `n=131072`, and `K=1,2,3,4,7,512` boundary cases. No shader compiler or GPU was run.

Minor spec typo: §2.3 calls the fixture “600 blocks” but specifies `60 + 500 = 560`; its stated expected 60 high + 452 ties is consistent with 560.

## 3. Router relay: deadlock-free, but NOT memory-barrier-sound

**Deadlock/barrier assessment passes.** Phase 2's two barriers are entered by every invocation of every workgroup. Exactly one invocation (`subgroupElect()` in subgroup 0) increments `rdone`; therefore exactly one workgroup sees `done == GRID_W-1`. Losers never wait for the winner. Only the winner WG enters Phase 3, uniformly across its own waves. The winner resets `rdone` only after all increments have landed; the following dispatch cannot begin before the current command buffer completes.

**Memory model fails as written.**

1. Plan line 463 uses the two-argument `atomicAdd(GU32(p.rdone), 1u)`. Khronos GLSL §12.2.12 maps atomic built-ins without explicit semantics to `None (Relaxed)`. It is not a release operation, and the winner's return is not an acquire.
2. `memoryBarrierBuffer()` maps to an invocation-scoped `OpMemoryBarrier`; compute `barrier()` maps to `OpControlBarrier(Workgroup, Workgroup, AcquireRelease|WorkgroupMemory)`. Their combination does not order uniform/buffer stores from sibling invocations into the elected leader. The required operation is a workgroup execution + device buffer-memory barrier (`groupMemoryBarrier()`), not a workgroup-shared-memory barrier.
3. `GF32` coherence avoids stale scalar-cache reads but cannot create the missing happens-before relation.

Required correction: enable `GL_KHR_memory_scope_semantics`; replace the pre-election pair with uniform `groupMemoryBarrier()`; use `atomicAdd(..., gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease)`; and acquire device/buffer memory before winner reads (the acquire RMW can provide this, with an explicit acquire barrier if preferred). Keep the existing uniform workgroup barriers around the election/broadcast.

## 4. Seal lifecycle correction

Retain the pending `Rec` until `queue_submit` succeeds; do not `take()` it before a fallible submit. On failure, preserve it for a later drain or roll back the advanced host frontier. After successful execution, explicitly free its command buffer: HEAD `Rec` has no `Drop` (`gpu.rs:671-684`), and the old seal path frees manually (`engine.rs:3233-3236`). The v2 pseudocode otherwise leaks one command buffer per deferred seal. A wait failure after successful submit must not free a potentially still-executing CB; retirement needs an execution-completion-safe owner.

## Verification limits

No GPU, shader compiler, Cargo, or runtime gate was used. Checks were source/object inspection, direct GGUF parsing, arithmetic, and a throwaway in-memory model of the D-DET scan. Runtime bit-exactness, ISA no-FMA output, and RDNA2 execution remain unobserved; these specification defects are sufficient to withhold READY without those runs.
