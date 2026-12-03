# Pass 3 Red-Team: MoE-down opt (gemm_mmq_v5 / gu_q8 / engine / selftest)

Verdict: **GO** for running the GPU gate. No blockers. Build (`cargo build --release`) and `cargo test --release -p bespoke-cherry-inkling2` (38 passed) clean. Shader compiles via build.rs.

## Checked

1. **gemm_mmq_v5.comp** — `FP4_HI` deleted; `shared float UE4M3[256]` added (net LDS 0). Init `UE4M3[t]=ue4m3(t)` for `t<256` under `FMT==FMT_NVFP4 && t<256u`; stage uses `UE4M3[b8(blk+s)]`. `fp4_packed4` now `FP4_LO[b0] | (FP4_LO[b1]<<16)` (FP4_HI was a byte-identical copy, so bit-exact). UE4M3 init covers 0 (returns 0), 0x7F (special-cased 0), subnormals (e==0 branch) and max (0xFE/0xFF -> 240). Init sits after WG-uniform early returns (`it>=items`, `g_off>=n`, `m0>=M`); first `barrier()` (RAW=0 path ~:610 / RAW=1 ~:606) publishes it. Init uniform across all lanes (FMT is constant_id). Bit-exact by construction (same `ue4m3()` call on same byte).

   IQ4_NL pre-mask: `IQ4NL` changed `shared int` -> `shared uint`; init `IQ4NL[t] = uint(int(uintBitsToFloat(...))) & 255u`; decode drops the four `& 255u`. Low byte identical to original `uint(IQ4NL[...]) & 255u` because `uint(int(x))` low 8 bits == two's-complement low byte. Bit-exact.

   K-tail guards tightened in all three RAW paths:
   - RAW=0: `k0 + 2u*TK <= end` (was `k0 + TK < end`)
   - RAW=1 BUF==1: `k0 + 2u*TK <= end` (was `k0 + TK < end`)
   - RAW=1 BUF>1: added `k0 + 2u*TK <= end` to the existing `k0 + TK < end && (k0 & 255u) != 256u - TK`
   For TK multiples of K (guaranteed: engine requires `k % 64 == 0 && kspan % 64 == 0` for TK=64; down K=1152 for TK=32), no full block is dropped: the last full block is staged in the preceding iteration (guard `(m-2)TK + 2TK = mTK <= end` true) or initially. Partial-tail blocks are neither staged nor dotted beyond valid range; real K values are multiples so this never arises. No regression vs. original (which would stage partial blocks reading OOB). Chunk-boundary stage in BUF>1 keeps `k0 + TK < end` (not tightened) — latent partial-read only on non-multiple K, not a real case.

2. **gemm_mmq_gu_q8.comp** — IQ2_XXS `aux1` hoisted to `uint aux1 = FMT == FMT_IQ2_XXS ? iq2_rd32(blk, r, base + 8u*ib + 4u) : 0u;` above both h/l2 loops; inner reads deleted; `sg` and `wsc` reuse it. Offset identical (`base + 8*ib + 4`). Bit-exact. Ternary branch is on uniform constant_id `FMT`, so the unselected branch is dead-code-eliminated (no OOB read on other formats).

3. **engine.rs** — `pf_moe_down_opt()` uses `cfg01("CHERRY_PF_MOE_DOWN_OPT")` (default false => default 0). `ARM_PF_MOE_DOWN_OPT = 1 << 26` defined and commented as owned (bit 26 freed from prior notes). `gemm_moe` gained `spec: u8` param; all callers (gate_up :5103, down :5150) pass `k.spec`. `dn_tk64` gates on `xdiv == 1 && (fmt==10||11) && v5 && spec != 2 && (arms & bit26) && t.k()%64==0 && kspan%64==0`. `tk_dn` 64/32 fed to the v5 down spec push. `pf_arm` inclusion: `if pf_arm && pf_moe_down_opt() && mmq_active() && mmq_v5() && mmq_xq() { a |= ARM_PF_MOE_DOWN_OPT; }`. LDS asserts: 31772 / 27744 <= 32768. All gates satisfied.

4. **selftest.rs** — `gemm_mmq`: added `(11, true, 0, 4, 64, 8)` twin; `moe_tk32_control` HashMap captures TK32 output; TK64 case compares `to_bits` diffs vs control (non-vacuous, 0 diffs required); `ensure!(moe_tk64_seen, ...)`. `iq2_iq4nl_dot4`: fmt 11 added (down tensor), TK64 twin dispatch + bit-exact vs TK32 + nonfinite check. `gu_fuse_q8`: v5 down arm now covers fmt 10/11 with TK32 + TK64 twins; TK64 outputs compared bit-exact to TK32 reference. Filter names unchanged (`gemm_mmq`, `iq2_iq4nl_dot4`, `gu_fuse_q8`).

## Findings

BLOCKER: none.

MAJOR: none.

MINOR:
- M1. `PF_MOE_DOWN_LDS_FMT11` analytic constant 31772 vs plan's 31744/32768; static assert only checks `<= 32768`, not the tighter GPU gate (fmt11 <= 32768 prints 1 WG/CU => revert). GPU shaderstats is the real gate; static assert is sanity only. Acceptable.
- M2. `iq2_iq4nl_dot4` TK64 wave32 twin is compared against `y_c` (TK32 wave64) rather than against the TK64 wave64 twin, conflating the TK64==TK32 and wave32==wave64 invariants. Same pattern in `gu_fuse_q8` (TK64 wave32 vs TK32 wave64). Test still fails on any divergence, but less diagnostic. Consider tightening to compare wave32-TK64 vs wave64-TK64.
- M3. `gemm_mmq` TK64 wave32 output (`y_v5w`) is checked only via relL2, not `to_bits` vs TK32 wave32. Minor coverage gap vs. plan's "0 bit diffs" wording.
- M4. `iq2_iq4nl_dot4` v5 spec vector still has 12 words (missing trailing REGX constant_id 12, default 0). Functionally identical (default applies), but inconsistent with engine's 13-word v5 spec. `gu_fuse_q8` was corrected to 13 words.
- M5. `dn_tk64` does not explicitly check `mmq_xq()`; indirectly gated via the arms bit (which requires it) and `v5` (which requires `mmq`). No behavioral hole, but the predicate is less self-documenting than the arms bit.
- M6. `gu_q8` aux1 hoist uses a ternary on uniform `FMT`; if a future refactor makes FMT non-uniform, the unselected branch could evaluate `iq2_rd32` out of bounds. Currently safe because FMT is a specialization constant.

## Conclusion

Implementation matches the plan for the four scoped files. Bit-exactness arguments hold (FP4_HI was a byte-identical copy; IQ4NL low byte preserved; aux1 same offset). K-tail tightening does not drop full blocks for the 32/64-aligned K values actually used. Replay bit 26, default 0, and spec!=2 gating are correctly wired. Selftest twins are non-vacuous (control captured and compared, `ensure!` guards against collapse).

**GO** — proceed to the GPU gate (shaderstats VGPR/LDS/Scratch, bit-exact selftests, ABBA).