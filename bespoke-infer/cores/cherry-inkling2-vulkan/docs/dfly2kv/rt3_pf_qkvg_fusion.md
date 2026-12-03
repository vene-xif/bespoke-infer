# Pass 3 Red-Team: Wave C QKVG fusion GPUVM fault

## Root cause
`gemm_mmq_qkvg.comp` `main()` computes `slice = (bid-base) % ks` and uses it for the K-span (`kb = slice * kspan`), but the split-K partial write address omits the per-slice stride:

```
// engine/shaders/gemm_mmq_qkvg.comp:441 (before fix)
g_ybase = ks > 1u ? p.part + uint64_t(poff) : p.y[rid];
```

All `ks` K-slices of a role therefore write to the same partial window (`part + poff`), racing and corrupting the split-K buffer; the subsequent `ksum` reads `ks` slices from `part + pref[r]`, consuming stale/deadbeef data and walking past the intended window → GPUVM fault at `0x0`/`0x1000`.

## Fixes applied
1. `engine/shaders/gemm_mmq_qkvg.comp:441` — add slice stride:
   ```
   g_ybase = ks > 1u ? p.part + uint64_t(poff) + uint64_t(slice) * uint64_t(p.n) * uint64_t(p.M[rid]) * 4ul
                     : p.y[rid];
   ```
2. `engine/shaders/gemm_mmq_qkvg.comp:23-24` — REGX specialization constant id parity with v5: `SOA` at id 11, `REGX` at id 12. Host spec already passes REGX at index 12; previously id 11 was REGX and never enabled.
3. `engine/src/engine.rs:3189` — `gemm_qkvg` calls `ensure_xq2` for each `xq2` base when `a.regx`, matching `gemm_inner`.

## Additional findings
- `poff` accumulation condition (`p.ks[r] > 1u`) correctly includes inactive split roles before `rid` to match host `pref` (global prefix); do not change it to `ren[r]`.
- Push layout (240 B) and offsets match shader `P` struct; no change.
- Replay bit 22 stays set only for `k.spec == 0` (via `qkvg_arm`); spec=1/spec=2 untouched. Bit 22 collision with conv resolved as planned (conv at 23/PKFMA owns 23).
- Negative controls: xidx-swap may be vacuous for single-role classes; not a fault cause.

## Verification
- Shader recompiles (`spirv-val --scalar-block-layout` passes).
- Cargo build passes.
- ks=1 path remains bitwise (L0/L3 n=16 0 diffs).
- ks=2 path still shows high bit-diff counts; further investigation needed beyond this pass.