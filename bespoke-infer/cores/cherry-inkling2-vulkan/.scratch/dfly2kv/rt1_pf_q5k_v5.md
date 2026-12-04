# Red-team Pass 1: Q5_K (fmt 4) arm spec audit

Audited spec `scratch/spec_pf_q5k_v5.md` against
`engine/shaders/gemm_mmq_v5.comp`, `engine/shaders/mmv7_q5_q6_dot4.comp`,
`engine/shaders/dq.glsl`, `engine/src/engine.rs`, `engine/src/selftest.rs`.

## BLOCKER
- (none) — no spec claim that would, if implemented verbatim, produce wrong bytes or break the build, *provided* the MAJOR items below are corrected.

## MAJOR

1. **False lane invariant in §1.2 (stage32).** Spec asserts
   `hh == (kb & 1u) == hi` ("first 16 values use low nibble, second 16 use high nibble").
   `hh` is the 16-value half *inside* a 32-weight group (0/1), while `hi = kb & 1u`
   is the nibble selector determined by the *group* index `c = kb & 7u`. They are
   independent: a lane with `hh == 1` can have `hi == 0` and vice versa. The code
   pseudocode itself uses `hi` for the nibble shift and `hh` only for the `l0` offset,
   so the invariant is dead text, but it is misleading and could drive an implementer
   to gate nibble extraction on `hh`. Fix: delete the invariant; state explicitly that
   `hi` is group-derived and `hh` is the intra-group half.

2. **`arms_for()` omits `mmq_xq()` (§2.3).** The replay bit condition is
   `k.pf() && mmq_q5k() && mmq_active() && mmq_v5()`. The engine predicate
   `q5k` additionally requires `mmq_xq()`, and the spec states
   `CHERRY_MMQ_NO_XQ=1` disables the arm. Under `CHERRY_MMQ_Q5K=1` +
   `CHERRY_MMQ_NO_XQ=1`, bit 11 would be set while dispatch uses the FP32 pipe,
   allowing a cached CB recorded for one pipe to replay under the other. Add
   `&& mmq_xq()` to the `arms_for` condition.

3. **`Wm` is declared with `MIN_TERM` but the §1.2 guard `hh == 0u` must be the
   *only* write.** Because `MIN_TERM` is true for both Q4_K and Q5_K, and the
   `Wm` second dimension is `NK * TM`, the existing Q4_K write
   `Wm[b][blk32 * TM + r]` (line 342) is correct. But the spec's "Wm is written
   once per 32-block" relies on every live row having a lane with `hh == 0` in
   `stage32`'s pass loop. For `TM = 64` the pass count is 1 and slots 0..63 have
   `hh == 0`, so this holds; for any future `TM` change the pass math
   `(2*TM+255)/256` must still produce an `hh == 0` lane per row. State this as
   an invariant in the spec rather than relying on the (false) `hh == kb&1`
   claim. (Cross-reference finding 1.)

4. **Selftest `y_got` / `y_w32` buffers are never filled when `fmt == 4`.**
   §3.1 guards the pipes but the gate code at selftest.rs:208-213 and :233-240
   reads `y_got`/`y_w32` unconditionally today. The spec's proposed guards
   (`if fmt != 4`) are necessary and sufficient, but the `rel_l2` call must be
   inside the guard too (not just the `fails +=`), otherwise an uninitialized
   arena slice is read. Confirm the edit wraps the whole block, including
   `y_got.read::<f32>(0, yr)`.

## MINOR

5. **Integer-range proof over-counts products per `dotPacked4x8EXT`.** §1.3
   states "8 products, each bounded by 31*127 = 3937, so |dot| <= 31,496".
   `dotPacked4x8EXT(int,int)` sums **4** products, so per-call bound is
   `4*31*127 = 15,748`. The final conclusion (iacc per 32-block <= ~1.26e5,
   i32-safe) still holds because the "96 groups × 8 dots" total used 8 calls ×
   15,748 = 1.21e7; only the per-call product count is misstated. Correct the
   text to avoid a false audit trail.

6. **`mmq_fmt()` comment (engine.rs:604) still says "Q5_K stay on gemm2".**
   After this change Q5_K reaches `gemm_mmq_v5` via the dedicated toggle even
   though `mmq_fmt(4)` stays false. Update the comment to avoid implying the
   format is unsupported.

7. **Spec's `q5k_dot4_ref` uses `for k4 in 0..8` with `l0 = 4*(k4&3)+16*(k4>>2)`,
   matching mmv7.** Verified against `mmv7_q5_q6_dot4.comp:130-135` and
   `dq.glsl:106-120`: ql base `blk+48+32*j`, qh base `blk+16`, nibble shift
   `4*hi`, high-bit shift `c` (0..7). All consistent. No change needed; recorded
   as verified.

8. **LDS accounting verified.** Dense `TK=64`: Wi 8192 + Ws 1024 + Wm 1024 +
   Xi 16384 + Xs 2048 + Xsum 2048 = 30720 B (+24 dummy = 30744), below the
   32 KiB / 2-WG budget. `TK=32`: 15360 B (+24). Matches spec table. `MIN_TERM`
   correctly widens both Q4_K and Q5_K; Q6_K/Q8_0/NVFP4 keep the 1-element dummy
   arrays. Verified.

9. **Engine predicate placement.** `gemm_inner` lines 2639-2642: with the proposed
   edit, `mmq = mmq_on(t.fmt) || q5k`, `xq = mmq && mmq_xq()`, `v5 = mmq && mmq_v5()`.
   For `fmt == 4` with `mmq_q5k() == false` (default), `mmq` stays false and the
   row takes the `gemm2` path — correct. Ensure `t.soa.is_none()` is checked
   before any SoA plane access; it is, via short-circuit. OK.

## Verified-correct (no finding)
- Q5_K byte layout: +0/+2 f16 d/dmin, +4 12 B scales, +16 qh 32 B, +48 ql 128 B
  (176 B) matches `dq.glsl:106-120` and `mmv7_q5_q6_dot4.comp:115-140`.
- `scale_min_k4(c, blk+4, sc, mn)` with `c = kb&7` reproduces Q4_K's
  `2*g4+hi` (verified for kb 0..7).
- `Wm = -dmin*mn`, dots add `wm*xsum` separately after `float(iacc)*ws*xs`;
  no pre-subtraction. Matches dead-end note.
- `Xsum` stores the f32 `sum(x)` field (+36) on XQ=1, on-the-fly sum on XQ=0.
- q bytes 0..31 (high bit never set), x bytes -127..127 (no -128); i32 dot safe.
- Bit 11 is free (bits 0..10 all assigned); `ARM_MMQ_Q5K = 1<<11` is the
  correct next bit.
- `gemm_mmq.comp` has no `FMT_Q5_K`/`fmt==4` (verified), so skipping v4 pipes
  in selftest is required and correct.
- Spec word `[4, 0, 16, 8, tk_v5, 1, 1, 0, 0, 1, 4]` matches the v5 dispatch
  in `gemm_inner` (`[t.fmt, 0, 16, 8, tk, ks, wskip, 0, ko, xq, 4]`).

## Recommendation
Fix items 1-4 before implementation; items 5-6 are doc-only. Implementer should
not rely on the `hh == kb&1` invariant anywhere in code.