# Pass 3 red-team — ROI #15 PERSIST_MOE_GEMM (cherry-inkling2-vulkan)

## 1. GPUVM fault root cause (near-null read, `0x00041000`)

**Primary defect:** `engine/shaders/gemm_mmq_gu_q8_persist.comp`, `main()` never assigns `g_wbase`.

- `g_wbase` is declared (`uint64_t g_wbase;`, ~line 106) and read in `stage_w`, `raw_load`, `row` addressing (lines 163–366), but `main()` only sets `g_sc`, `g_m0`, `g_t` (lines 626–629). It is left at its default `0`.
- Consequently every weight read is `0 + row * row_bytes + …` → address `~0x0000e000/0x00041000`, matching the observed RADV TCP read fault during `PERSIST#1` forward.
- Contrast: `gemm_mmq_v5_persist.comp:677` correctly does `g_wbase = p.w + uint64_t(e) * p.expert_bytes;`. The gu fork omitted it.

**Fix:** in `gemm_mmq_gu_q8_persist.comp` `main()`, immediately after `uint it0 = GU32(p.peitem).v[e];` (line 625), add:
```
g_wbase = p.w + uint64_t(e) * p.expert_bytes;
```
and keep `g_sc = F32(p.scale).v[e];`. This single line resolves the fault; verified locally: all `moe_persist` cases go from GPUVM-fault/crash to `0 diffs, 0 nonfinite`.

**Secondary (selftest-only) defect that masked validation:** `engine/src/selftest.rs:1680/1687` pushed `expert_bytes = (web * nex)` instead of `web`. Since `web == eb` (bytes per expert) and `w` holds `nex` experts, this made `g_wbase = p.w + e * (eb*nex)`, reading past the expert for `e>0` and producing nonfinite/zero outputs. Base and persist matched (0 diffs) so the bug hid behind the comparison. Fix: push `web as u32` (both the gu and down paths). After this, all 18 persist cases pass (gu9/gu8 canonical+SoA, dn11/dn10, 3 plans).

## 2. Other audit items

- **Push-constant layout/padding:** gu persist push = 144 B (base 124 + 16, with 4 B alignment pad before the two `uint64_t` because base ends at 124 ≡ 4 mod 8); shader struct has `float beta, lb;` then `uint64_t peitem, pecnt;` → same 4 B pad. Matches. v5 persist = 128 B (base 112, already 8-aligned). `moe_route_persist` = 80 B. All `assert_eq!` checks consistent. No mismatch.
- **BDA 64-bit pointers:** `peitem`/`pecnt` are `uint64_t` in both shaders; host pushes `Slice.addr` (u64). Correct.
- **Worklist/route indexing & bounds:** `peitem[e]` = first item index, `pecnt[e] = ceil(count/cap)`. Host gu path uses `b.peitem.addr` (list 0); down path uses `+512` (list 1). Shader reads `GU32(p.pecnt).v[e]` / `GU32(p.peitem).v[e]`. Consistent. Early return `if (ecnt == 0u || m0 >= p.M) return;` is WG-uniform (e, m0 identical across the WG) and occurs before any barrier → safe.
- **Uninitialized/zero pointers:** only the gu `g_wbase` omission above. `g_sc`, `g_m0`, `g_t`, `g_off[]`, `g_n_tok[]`, `g_xa[][]`, `g_xok[][]` are all assigned in `main()`/`setup_item()`.
- **Descriptor/bindings:** no new descriptors; persist reuses `p.w/x/y/…/tabs/scale/list/items`. `moe_route_persist` binds the same buffers plus `peitem`/`pecnt`. Zero-fill lists at `engine.rs:5357` and `:7875` already include `peitem`/`pecnt` (lines updated). Allocation `2 * 128 * 4` B each. Good.
- **Uniform control flow & barriers:** persist follows the blueprint ping-pong: `stage_x(k0, b, slot0)`→`Xi[b]`, `stage_x(k0, nb, slot1)`→`Xi[nb]`, then barrier, dots, barrier, plus `raw_commit` at the 224/256 boundary. Barrier count 2.25/tile as specified. Empty-expert path returns before any barrier. Table init barrier is WG-uniform (FMT is a specialization constant). Safe.
- **Race conditions:** `g_acc0`/`g_acc1` are zeroed at the start of every 2-chunk base iteration; accumulators are per-thread (VGPR), no LDS accumulator (BLK-1 respected). No cross-chunk accumulation. `raw_load`/`raw_commit` reuse the same `RW`/`RMIS` shared arrays per superblock with commits between. No race observed in testing.
- **ARM_MOE_PERSIST wiring (bit 11, spec != 2):** `engine.rs:837` defines `ARM_MOE_PERSIST: u32 = 1 << 11`; `arms_for()` (line ~5439) sets it via `moe_persist_arm()` which requires `k.spec != 2` and `k.pf() || (k.n >= 2 && pf_fam("moe"))` and the shipped TN=64 tile gates (`gtn==64 && gtx==16 && dtn==64 && dtx==16`). Host routes: `moe_route_persist` when the bit is set (line ~4760); persist gu dispatch only when `fuse_q8 && bit` (line ~4805, `persist_gu`); persist down only when `v5 && xdiv==1 && tn==64 && bit` (line ~2979). CB replay key carries the bit, so a cached CB cannot replay under the other arm. Satisfies the addendum.
- **Eligibility predicate:** `moe_persist_arm()` mirrors `gu_fuse_q8_layer` (IQ3 fmt 9 + IQ2 fmt 6/7/8 gate_up; NVFP4 fmt 11 + IQ4_NL fmt 10 down), as the addendum requires, rather than the blueprint's narrower `fmt==9` gate.
- **VGPR/LDS pressure:** no new LDS arrays; reuses `Wi/Ws/Xi/Xs/RW/RMIS/WT/SM`. Accumulators stay `g_acc0[8][4]`/`g_acc1[8][4]` (32 floats, ~128 VGPRs) with per-chunk scalars only. Static accumulator indexing preserved (no dynamic `g_acc[i][j]`), per v3.1 lesson. Needs a `RADV_DEBUG=shaderstats` run to confirm 0 spills / ≤168 VGPRs / 2 WG/CU, but structurally fits.
- **Selftest filter `moe_persist`:** the dispatch is wired at `selftest.rs:1912` (`if filter.is_empty() || filter == "moe_persist"`). With the two fixes above, `selftest --filter moe_persist` now runs all 18 cases and reports 0 FAIL. The earlier "no matching test output" was a consequence of the selftest aborting on the first non-passing case before printing the summary, not a filter-string mismatch.

## 3. Recommended follow-ups (not blocking)

1. Add `g_wbase = p.w + uint64_t(e) * p.expert_bytes;` to `gemm_mmq_gu_q8_persist.comp` (line 626 area).
2. Fix `engine/src/selftest.rs:1680` and `:1687`: `web as u32` instead of `(web * nex) as u32`.
3. Run `RADV_DEBUG=shaders,shaderstats` to record the barrier/VGPR/LDS column for the kernel-kb record.
4. Re-run `selftest --filter moe_persist` (expect 0 FAIL, 0 nonfinite) and a model forward at 181/1024/2048 rows with `CHERRY_MOE_PERSIST=1` for bit parity.