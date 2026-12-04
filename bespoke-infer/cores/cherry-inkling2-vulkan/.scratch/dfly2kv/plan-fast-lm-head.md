# Blueprint: Fast lm_head (`output.weight`) on RX 6900 XT

## Findings
- Tensor: `output.weight` is GGUF `Q5_K`, dims `[2304, 201024]` (K=2304, M=201024), 318,422,016 B (303.7 MiB). DRAM floor at 507 GB/s = 0.628 ms.
- Current dispatch (engine.rs `record_into` head block, `dspark.rs` draft head): tuned choice `3002` = mmv6, WAVES=2, RPW=8, TLDS=0. At n=1 this is ~0.64 ms.
- The 2.65 ms is spec-verify (n=4): `let chunk = if spec == 2 { 1 } else { 16 };` forces four sequential nb=1 mmv6 dispatches (4 × 0.64 ms). DSpark runs three independent n=1 steps (3 × 0.64 ms).

## Minimal fix
1. In `engine/src/engine.rs`, head block only, change:
   `let chunk = if spec == 2 { 1 } else { 16 };`
   to
   `let chunk = 16;`
   This lets spec-verify batch the 4 rows into one nb=4 dispatch; tune cache already maps `v19-...-nb4` to `4004` (mmv7, WAVES=4), ~0.73 ms, and mmv7 is bit-clean per L-011.
2. Leave DSpark head calls as-is (each n=1 stays mmv6, ~0.64 ms/step). No correctness change to other GEMMs: only the head's chunk variable is touched; gather/topk/softcap epilogue unchanged.
3. Do not alter tune cache or CANDIDATES_VERSION; the needed `nb4 -> 4004` entry already exists.

## Expected result
- Main decode (n=1): ~0.64 ms (unchanged, mmv6).
- Spec verify (n=4): ~0.73 ms (mmv7 nb=4) instead of 2.56 ms.
- DSpark: 3 × ~0.64 ms draft steps (unchanged per-step).

## Verification (no GPU in this audit)
- Inspect edited line and confirm only the head chunk changed.
- Run existing engine selftest/spec invariance checks on the owning GPU worker.
## Read-Only Audit (zero GPU): spec==2 chunk=1 matvec sites

Dense/projection mmv_l call sites in visit()/record_into() that run under spec==2:
- visit projections: q, rel, gate, sink, k, v, kdyn, vdyn (line ~1797-1805), o (~2141), router (~2160), ctrl_down (~2280), ctrl_gain/ctrl_forget (~2328-29).
- head: output.weight (record_into, ~2629, nout=4).
- MoE experts already exempt (grouped disabled when spec==2); not in scope.
- No shared_expert projection in this engine.

All are K=2304 (G=72), so mmv6 uses RPW=8 / LPR=8 (8 lanes per row), groups accumulated ib, ib+8, ib+16, ... with inner 8-vec4 sum, then subgroupShuffleXor(4,2,1). mmv7 (NB=4) accumulates per row identically: for c in chunks, lane ib does acc += group_dot(group c*8+ib); final shuffle same. Batching only shares dequantized weights across the 4 rows; no cross-row reduction. Hence mmv7(nb=4) is bit-identical to 4×mmv6(nb=1) for these tensors, not ~1e-6 ulp. (L-006 mismatch arose from tuned batch-bucket kernels with differing RPW/LPR, not from mmv7 itself.)

Recoverable ms/round (spec verify, n=4):
- head: 4×0.64 − 0.73 ≈ 1.83 ms (dominant; plan already targets).
- other dense projections (~11, D×D, ~0.007–0.02 ms each at n=1): ~0.15–0.30 ms total.
- Total recoverable ≈ 2.0–2.2 ms/round if all chunk=1 dense sites were unblocked; head alone ≈ 1.83 ms.
