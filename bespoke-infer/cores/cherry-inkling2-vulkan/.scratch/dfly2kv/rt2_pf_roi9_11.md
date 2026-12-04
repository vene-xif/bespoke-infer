# Red-team (Pass 2): hardware / ABI / replay-state / test vacuity

Scope: `spec_pf_roi9_11.md` (Tier 2), cross-checked against `rt1_pf_roi9_11.md` and the **working tree** of
`bespoke-infer/cores/cherry-inkling2-vulkan/` (HEAD `680e8c0` + uncommitted changes: `engine.rs` +287,
`selftest.rs` +407, shaders). No repo file edited, no GPU binary run; all checks are source/ABI arithmetic.
Anchors below are **current working-tree lines** (the spec's line numbers are from clean `680e8c0` and have
drifted by 80-200 lines, see m3).

## Direct answers to the four audit questions

1. **ROI #9.** `gsplit` = `NMAX*2048` f32 = **16 MiB** (`engine.rs:1799`). `split_k(64,4608)` really is **32**
   (verified by replaying the loop predicate), and the guard `ks*NMAX*rows*4 <= gsplit.bytes`
   (`:2554`) is **exactly equal** (16,777,216 B) — zero headroom. KSCAP interacts badly with occupancy
   (see MAJOR-1). The gf-fused push as written is **wrong twice**: the `u32` order collides with gemm2's
   `xdiv`/`acc` slots and `z` is gemm2's split-K axis (`kb = gl_WorkGroupID.z * kspan`, `gemm2.comp:191`).
   Dual-weight LDS is unchanged (18,048 B at RM=8); VGPRs are the risk, not LDS (MAJOR-3).
2. **ROI #10.** Pass 1 B2 is confirmed and is a real BLOCKER; the proposed `i >= D` guard alone is **not**
   sufficient (lanes 64..255 duplicate-write; 4x output traffic). `mix_fused` LDS is 8,992 B = **8.78 KiB**
   (not 8.99 KiB), conflict-free; wave64 gating is missing (MAJOR-6). Bit-exactness is *not* "by construction"
   (subgroupAdd lowering), but the 0-bit-diff gate is the right check.
3. **ROI #11.** Pass 1 B3 is **overstated**: `rlog` is allocated `NMAX*n_exp` (`:1787`), so tail rows read
   *inside* the buffer; there is no cross-subgroup reduction, and the final stores are guarded, so the
   tail cannot change any valid row. The spec's own tail rule ("no per-subgroup return; guard stores") is
   sufficient; folding `row_valid` into `valid0/valid1` is hygiene only. The real defects are the 256-thread
   ROWS=8 mode (MAJOR-4) and the measurement attribution (BLOCKER-4c).
4. **Replay bits.** Bits 0..10 are live (`:655-670`); **11, 12, 13 are free** and `arms: u16` fits. But bit 11
   as specified conflates three knobs, and `arms_for` is fed the *unbucketed* `n` while the dispatch sees
   `nb` (MAJOR-2). Test vacuity is real and specific (MAJOR-9).

---

## BLOCKER

### BLOCKER-1 — `mix_fused` output-phase lane map is wrong (Pass 1 B2 confirmed)
`mix_b.comp` is `local_size_x=64` and writes `i = sl*256 + t*4` (`mix_b.comp:48,77,88`), i.e. 64 lanes × 4
channels = the 256-channel slice. `mix_a.comp` is 256 threads with `i = sl*256 + t` (`mix_a.comp:18`). The spec
(`§3.2`, third loop) mixes those: 256 threads with `i = sl*256 + t*4` writes 1024 channels per slice.
Pass 1's fix (a) is correct: keep 256 threads, and run the output loop **only for `t < 64`**, with
`i = sl*256 + t*4`. Notes the spec/Pass 1 both miss:
- `if (i >= p.D) return;` alone is **not** enough. For `sl<8`, lanes 64..255 get in-range `i` and write the same
  channel as a later slice's lane 0: same bits, but a data race and **4× the output write traffic**
  (4×18.9 MB/visit-class), which would erase any gain.
- Pass 1's option (b) ("4 channels per lane pre-summed into a[60] before subgroupAdd") **changes the reduction
  tree** and therefore the bits. Only option (a) can satisfy "0 bit diffs".
- The coefficient phase already uses `t < p.nq` (`mix_b.comp:57`), which is lanes 0..3 of subgroup 0; that is
  unchanged at 256 threads and must not be confused with the `t < 64` output guard.

### BLOCKER-2 — `mix_fused` push (116 B) is incompatible with the `WRITE_PART` test it is supposed to enable
`spec §3.2` gives `u64 st[6],q,dst,tick,nw[3]` + `u32 ns,nq,D,ostride` + `f32 eps` = **116 B** (no `part`), then
requires a debug `WRITE_PART=1` variant that "writes the old `part` layout". Push-constant layout is a property
of the shader module, not of the specialization constant, so the debug variant cannot gain a new pointer:
either `uint64_t part` is in the block (then production is **124 B**, and the assert must say so), or the
partial comparison gate must be dropped. As written the `pf_mix_fused` partials test is unimplementable.
Also: `mix_fused` is 256 threads, so the debug writer must hardcode the **9** slices, not
`gl_NumWorkGroups.y` (which is 1 for grid `(n,1,1)`) — `mix_a.comp:34`.

### BLOCKER-3 — two concrete ABI/semantic traps in the `gemm2_gf` recipe
(a) **`z` is already split-K.** In `gemm2.comp`, `kb = gl_WorkGroupID.z * kspan` (`:191`) and
`ybase = p.y + (KS>1 ? z*expert_bytes*4 : 0)` (`:193`). A "copy of the FMT=0 path" with `grid=(D/128,n/128,2)`
and `KS=1` makes `z=1` run `k0 ∈ [K, 2K)` — weight rows past each row's 64 values and stores into `yf`
garbage. The new shader must force `kb = 0` and select the weight/output base from `z` (or from a GF
constant), and must not inherit `KS`.
(b) **push field order.** The spec lists `... total=n*D, acc=0, items=2`. In gemm2's struct the 8th u32 is
`xdiv` and the 9th is `acc` (`gemm2.comp:98-109`); Rust sends 9 u32 through `acc=0` (`:2598-2608`) and the
driver zero-pads to 256 B (`gpu.rs:897-908`). If the new shader reuses gemm2's declaration order, `items=2`
lands in `acc` → `if (p.acc != 0) v += F32(ya).v[0]` accumulates into the output (reading uninitialized
`cgain` on the first visit). The spec's "assert 116 B" cannot catch a right-length/wrong-field layout.
Restate the exact struct, e.g. `u64 wg,wf,x,yg,yf,tick,plist,pitems,ones,tabs; u32 row_bytes,K,M,n,ldx,ldy,acc,pad;`
(no `items`, z selects), and keep `sc=1`, `p.n=0` (tick-derived) as in `gemm_inner`.

### BLOCKER-4 — projected savings are not consistent with the measured stage times; the per-ROI ≥2 % gate is unattainable
The end-to-end budget is 1,182 ms GPU per 2048-token pass (audit header). Per-pass dispatch counts:
30 of 48 visits run four controls (`messages = v.pass > 1`; `engine.rs:3642-3645, 4374-4376`) ⇒ 120 ctrl_down,
240 ctrl_gf, 48 router GEMMs, 79 mix calls.

- **4a ctrl_gf (19.50 ms).** Each gf GEMM writes `[n=2048][D=2304]` f32 = 18.87 MB; 240 × 18.87 = **4.53 GB**
  per pass = 8.9 ms at 507 GB/s. The dual-weight fusion does **not** reduce a single output byte; it saves one
  dispatch/barrier and improves the tail (288→576 WGs). Best case ≈ 11-13 ms, not the 6-8 ms in audit R2.
- **4b ctrl_down (26.10 ms).** x is `[2048][4608]` f32 = 37.75 MB × 120 = 4.53 GB; gsplit is 2×16.78 MB × 120 =
  4.03 GB; measured 26.1 ms ≈ 8.6 GB at 328 GB/s. KSCAP=8 removes 3.0 GB → ~17 ms. Realistic ROI #9 total
  ≈ 17 + 12 = **~29-31 ms, not ≤25 ms**; saving ~15 ms = 1.3 % end-to-end, **below the spec's own ≥2 % flip gate**.
- **4c mix (44.4 ms).** Both phases read the full state set: `mix_a.comp:21` and `mix_b.comp:90` each load all
  5-6 states × 2048 × 2304 × 4 B ≈ 94-113 MB per mix call. 2 × ~104 MB × 79 = **~16.4 GB/pass ≈ 32 ms at
  507 GB/s**; measured 44.4 (≈ 400 GB/s). The fused shader still reads the states twice (phase 1 all 256 lanes,
  output 64 lanes × vec4), so its floor is the same ~32-36 ms. The only traffic it removes is the
  `part` round trip: 4.42 MB × 79 = **0.35 GB ≈ 0.7 ms/pass**, not 20 ms. Realistic saving ≈ 2-6 ms (launch/WG
  overhead), i.e. **≤ 0.5 % end-to-end**. The only design that can approach the audit's 22-25 ms is to
  **stage the row's 6 states in LDS** (6 × 2304 × 4 = 55,296 B) and emit the output from LDS without the
  second global pass — 55,296 + `ps` 8,640 + 350 ≈ 64.3 KB, just under 64 KiB, i.e. **1 WG/CU** occupancy.
  The spec's 8.8 KiB design does not do this, so the target and the mechanism disagree.
- **4d router (9.92 ms).** The profiler bucket "router" is the union of the router GEMM, its ksum **and**
  router.comp (tag `Some("router")` in `gemm_inner:2594-2629`; router.comp is untagged and stamps under the
  shader name "router", `gpu.rs:890`). The router GEMM is `[128][2304]` f32 with `ks=16` (verified:
  `split_k(128,2304)=16`), x 18.87 MB + weight re-read 16×1.18 = 18.87 MB + gsplit 2×16.78 MB + y 1.05 MB ≈
  72 MB/visit × 48 = 3.5 GB ≈ 6.8 ms at 507 GB/s. So router.comp's own share is ≤ ~3 ms, and the spec's
  "9.92 → ≤5 ms" cannot be produced by the top-8 shader. Max end-to-end gain from any top-8 change ≈ 0.2-0.5 %.
- **Consequence:** each ROI individually fails the §5.4 "flip default only at ≥+2 % end-to-end prefill" gate
  (9.92 ms = 0.84 %, 44.4 = 3.75 %, 45.6 = 3.86 %; only the last two could pass if they eliminated nearly the
  whole stage). Either evaluate the three as one combined arm (realistic combined saving ≈ 15-25 ms = 1.3-2.1 %,
  marginal) or restate the targets. The audit's "1,658 → 1,850-1,950 tok/s" is not reachable from these three.

---

## MAJOR

### MAJOR-1 — `KSCAP=8` reduces the grid to 128 WGs, not 256; occupancy/ksum claims are wrong
`grid = (rows.div_ceil(128), n.div_ceil(128), ks) = (1, 16, 8) = 128` WGs at n=2048 (spec §2.3.2 says 256;
that number would only be right for `gy=32`). With ctrl_down's LDS 13,952 B (`gemm2.comp:28-31`, RM=4) the
device holds 4 WGs/CU → 320 slots; 128 WGs leaves ~60 % of the machine idle and the last wave is 48/80 CUs.
`ks=16` (256 WGs) fits one full 320-slot wave. Recommend measuring **16 first**, not 8, and not assuming
time ∝ gsplit bytes. Also "ksum count reduced" is false: `total = n*rows` ⇒ **512 ksum WGs regardless of ks**
(`:2621-2627`); only the reads per WG change (32→8). And `KSCAP` must be a *cap* (`ks = min(split_k(..), cap)`),
or `AUX_NO_SPLITK=1` / a lowered `CHERRY_SPLITK_ROWS` would be silently overridden.

### MAJOR-2 — replay arm bits: bit 11 conflates 3 knobs, and `arms_for` uses a different `n` than the dispatch
- `arms_for(&kp)` is called with `kp.n =` the **actual** n (`:5110`), while the recorded dispatch is built from
  `record_into(..., nb, ...)` where `nb = next_power_of_two(n).min(NMAX)` for spec != 2 (`:5122`). For actual
  n in 9..15, `kp.pf()` is false (no ARM_PF_* bits) but `record_into`'s `k.pf()` is true (nb=16) and takes the
  prefill branches: the bit does not describe the CB it keys. Both paths are correct, so replay is safe, but
  the spec's contract "arm bits are the same predicates used at dispatch" is false for that band (this is a
  pre-existing pattern for ARM_PF_NO_KVQ; don't replicate it silently). Note the asymmetry is **masked by the
  spec's own measurement protocol**: with `AUX_NO_REPLAY=1` the early path at `:5117-5119` calls `record_into`
  with the actual `n`, so the recording and `arms_for` agree; only the production cache-miss path (`:5151`)
  passes `nb`. So an A/B run will not expose it, while a plain run can cache a CB whose arm bit is 0 but whose
  body uses the PF dispatch set. Compute the PF bits from `nb` (move `nb` before `arms_for`) or document the
  actual-n choice in the key.
- One bit (`1<<11`) for `CTRL_GEMM ∨ CTRL_GF_FUSED ∨ KSCAP!=32` means three distinct dispatch sets share a key.
  Boot-strict `LazyLock` makes this in-process-safe today (the cache is in-memory per `Card`), but it defeats
  the stated purpose of the bit; use one bit per dispatch-changing knob (11/12/13/14 are free) or state that
  the knobs are frozen for the process and the bit is only a cache-collision guard.
- Bits themselves are confirmed free: only 0..10 have constants (`:655-670`); `arms` is u16 in `K` and in the
  `segment_cb` key (`:5142-5143`). Update the stale `K.arms` doc ("bits 5..10", `:2130-2133`) and `arms_for`.

### MAJOR-3 — dual-weight ctrl_gf: VGPR, not LDS, is the risk; F16 gating must be explicit
`gemm2` at RM=8 (rows=2304) already holds `acc[8][8]`=64 + `wv[8]` + `xv[8]` + `xpre[XS]` + addresses ≈
100-130 VGPRs. RDNA2 holds 2 waves/SIMD at ≤128 VGPRs; a cross to 129 halves occupancy. Adding two 64-bit
bases + a `z` select (+4-6) may cross that line. The spec gives no gf VGPR number (only the RM=4 ctrl_down
~80-120 guess), so require `RADV_DEBUG=shaderstats` with a stated ≤128 target, not "max+8". Also gate the
fused arm on `gemm2_f16()==0`: the reference two `k.gemm()` calls honour `CHERRY_GEMM2_F16` (`:615-618`) while a
hardcoded-F32 `gemm2_gf` would not, breaking the "bit-identical to two gemms" contract when that probe is on.
LDS stays 18,048 B (Wt 8192 + Xt 8192 + WT 1664), so "fits LDS cleanly" is true; "no spills" is unproven.

### MAJOR-4 — ROWS=8 is not implementable at 256 threads; the spec leaves it as a valid mode
`CHERRY_PF_ROUTER_MROW` accepts `2` (8 rows/WG) but `layout(local_size_x=256)` with wave64 yields exactly 4
subgroups (`Gpu::pipe` requests 64 only when `g.wave64`, `gpu.rs:424-455`). Mode 2 must either be dropped or
specify `local_size_x=512` and `top_id/top_pr[8][16]`. Shipping 256/8 would give each row two subgroups and
silently corrupt the top-k (the `subgroup*` ops are per 64-lane subgroup). Pass 1 M8 agrees; make it a
requirement, not an aside.

### MAJOR-5 — wave64 gating is missing on both new paths (Pass 1 M2 confirmed)
The mix fold assumes `gl_NumSubgroups==4` (`ps[9][4][60]`, `red[4][60]`); `router_mrow` assumes one subgroup
per row. `Gpu::pipe` only *requests* 64 when `g.wave64` (`gpu.rs:275,443`); on llvmpipe (native 8 per
`common.glsl:58-59`) neither holds. Gate both on `g.wave64` and fall back (`qkvr_rows` at `:3301` is the
in-tree precedent: `... && k.g().wave64`). Note the pre-existing exposure: `mix_a.comp:13` already declares
`red[4][60]` while looping `w < gl_NumSubgroups`, so prefill mixes on a non-wave64 device are already wrong;
the new path should not add another instance, and the spec's llvmpipe spec-check gate will not pass without
fixing or skipping that too.

### MAJOR-6 — Pass 1 B3 is overstated (no OOB, no bit leak); the spec's own tail rule is sufficient
`rlog: alloc_f32(s,&g,n*hp.n_exp)` with `n = NMAX` (`:1787`), so a tail row index `< ceil(nb/ROWS)*ROWS ≤ NMAX`
is **inside** the slice; the "OOB read" in Pass 1 cannot fault. GLSL `?:` evaluates only the selected operand,
so the existing `valid ? load : 0` is safe. Invalid rows are per-subgroup only (`subgroupMax/Min/Ballot` never
cross subgroups) and the final `ids/w` stores are row-guarded, so no valid row's bits change. Required:
keep the spec's "no per-subgroup return before `barrier()`" and the row-guarded stores; folding `row_valid`
into `valid0/valid1` is cleaner and should be done, but it is not needed to prevent a corruption.

### MAJOR-7 — test vacuity: the three new filters can all pass with zero kernel work
- `pf_router_mrow` (§4.3) says "bitwise compare `rlog`, `ids`, `w` vs `router.comp`". Neither router.comp nor
  router_mrow writes `rlog` (`router.comp:48-49` writes only `ids`/`w`), so that comparison is tautological.
  Compare `ids`/`w` only, and only for rows `< n` (tail rows are intentionally not stored and would also be
  vacuously equal).
- Every router/mix kernel is guarded by `tick_n(p.tick)` (`router.comp:14`, `mix_a.comp:16`, `mix_b.comp:49`).
  If the fixture leaves the tick block zero, both arms no-op and the compare is 0 diffs. The spec never
  requires writing `tick[0] = n`; existing checks do (`mix32_check:2398`, `ctrl_ks8_check:7115-7119`,
  `router_gemv1_check:6398-6400`). Mandate it.
- `pf_ctrl_gf` and `pf_mix_fused` compare fused vs reference **into the same outputs** with no poison/snapshot
  step. With identical untouched buffers the diff is trivially 0; with the reference run first, the fused run
  could no-op and still compare equal. Require distinct output slices per arm or NaN-poison + readback per arm
  (the pattern `mix_a_conv_check:2120-2155` and `router_gemv1_check:6434-6455` already use).
- Add a proof the kernel actually ran: e.g. require at least one non-sentinel `dst` word and a known-good
  checksum/CPU reference, not only "0 diffs".

### MAJOR-8 — `pf_mix_fused` is told to extend the wrong fixture
`mix_a_conv_check` (`:2085`) exercises the *conv-fused* phase 1 (`mix_a_conv` + `mix_b` with commit) at
n ≤ 8. The plain `mix_fused` has neither conv nor commit; building it inside that function invites a conv-path
comparison and n ≤ 8 only. Model the new check on `mix32_check` (`:2369`), which already has the right shape:
`tick` write, zeroed `dst`, fixed `ostride`, exact `mix_a`+`mix_b` reference. Include `nq=4` with `eps=0`
(the `msg_mix` shape, `:3594`), since `coef[4][6]` and the `eps>0` branch are the two easy misses.

---

## MINOR

- **m1 (Pass 1 M1):** correct — `arms_for` uses bits 0..10, not 0..6. Update the `K.arms` doc comment
  (`:2130-2133`).
- **m2 LDS units:** 8,992 **B** = 8.78 KiB (8.99 KiB would be 9,206 B). Likewise 2,160 B = 2.11 KiB (audit
  "2.16 KiB") and 13,952 B = 13.63 KiB (spec "~13.9 KiB"). LDS-only occupancy is 7 WGs (64 KiB/8,992), not 6;
  the real bound is VGPRs (~2-3 WGs/CU). `ps` alone is 8,640 B. Bank behavior is fine: stores are one active
  lane per subgroup (4 waves), `t<60` reads are consecutive and wave64 LDS splits into 2×32-lane transactions.
- **m3 stale anchors:** controls 4647 (spec 4480), control_stages 4661 (4494), mixes 3102 (2961), arms_for
  5034 (4858), gemm_inner 2552 (2406), gsplit 1799 (1677), mixp 1766 (1644), router ~4502 (4335), controls' gf
  4866-4878 (4700-4713), `segment_cb` 5094 (4928). The working tree is dirty; re-anchor before editing.
- **m4 `gsplit` has zero headroom at ks=32:** `ensure!` is an equality (16,777,216 B); the ksum also reads
  exactly `ks*n*rows` = the whole buffer. It works only because `rec.barrier` separates the next writer
  (`:2615-2627`). Any change that raises `ks` or `rows` (or reuses gsplit in a group without that barrier)
  fails the ensure or races. Worth a comment in the KSCAP code.
- **m5 spec constant 13:** gemm2 already uses `constant_id 12 = SOA` (`gemm2.comp:25`). A new `GF=13` requires
  the Rust spec string to be 14 entries with index 12 = 0 (`[fmt,0,16,8,tk,ks,0,0,rm,wskip,f16,swizzle,0,gf]`);
  a 13-entry string would put GF into SOA (harmless for FMT=0 but wrong by construction).
- **m6 push size, gf:** a verbatim gemm2 struct is **112 B** (8 u64 + 12 u32) and a +wf/yf copy is **128 B**;
  the spec's 116 B only holds if `xdiv`/`soa_*` are stripped. The driver zero-pads to 256 B so either length
  "works", but the assert and field order must match the new declaration (see BLOCKER-3b).
- **m7 `mix_b` push has a `pad` word:** `eps` at 120, `pad` at 124, conv block at 128 (`mix_b.comp:16-22`).
  `mix_fused` has no conv block, so a 116 B block (eps at 112) is legal; don't copy `pad`.
- **m8 `KSCAP` scope:** `split_k` has exactly one caller (`:2553`), so a `split_k_cap(rows,k,cap)` is a
  two-line change (Pass 1 M6 correct). Keep the global `CHERRY_SPLITK_TILES/ROWS` untouched.
- **m9 `pf_ctrl_gf` row-0 invariance** should compare n=1 vs **n=2048** (the real prefill bucket), not only
  n=4 as `ctrl_ks8_check` does; the gy=16 grid and the exact `n*M` ksum stride are the parts that could differ.
- **m10 `pf_mix_fused` output guard:** `mix_b` also returns early before its vec4 loads (`:88`) but *after*
  the conv commit; the fused shader has no commit, so put `if (t >= 64) return/skip` immediately at the top of
  the output loop and do not re-read `part`/partials there.
- **m11 `tick` contract wording:** §1.1 says "nothing derived from the tick ... enters a push constant", yet
  `tick` is a push constant in every kernel and is the CB key. The intended rule is "no *unkeyed* per-tick
  value"; reword to avoid an implementer removing `tick` or, worse, adding `n` from a live cursor.
- **m12** `mix_fused` selector: include `nq==4 && eps==0` (msg mix) and `ns==5` (final mix) — the spec's
  §3.4 fixture list has `nq∈{1,3,4}` but only `ns∈{4,6}`; add 5.

---

## Pass 1 verification summary

- **B1 (bits 7/8/9 already live):** correct; 11/12/13 are free (confirmed against `:655-670`). B1's fix is the
  right one, with the MAJOR-2 caveats.
- **B2 (mix lane map):** correct and important; add the "t<64, not i<D" precision and delete option (b).
- **B3 (router tail):** intent right (guard stores; no per-subgroup return), severity wrong: `rlog` is
  NMAX-sized, tail reads are in-bounds, no cross-subgroup effect. Keep `row_valid` for hygiene.
- **M1-M9:** M1, M2, M3, M5, M6, M8, M9 stand (M8 make mandatory); M4 (mixed conv) cannot occur in the engine
  because `fuse` requires `!k.pf()` (`:3611`) and the fused mix requires `k.pf()`; M7's 100 B assert belongs in
  `gemm_inner` and should be paired with the 112 B shader-block note.
- **m1-m6:** m1, m2, m4, m5 stand; m3 (ks8_shape) stands but is orthogonal to BLOCKER-3a; m6 keep as a test
  requirement.
