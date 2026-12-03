# Spec Red-Team Pass 1 — attn_pf LOWREG (bit 23)

**Scope:** `scratch/spec_pf_attn_vgpr.md` vs `engine/shaders/attn_pf.comp` (HEAD, 309 lines) and `engine/src/engine.rs` (dispatch L4395-4446, arms_for L5375-5435, selftest pf_case L5513-5635).
**Read-only.** Issues below are spec/code-plan defects; nothing in the repo was changed.

## Summary

The arithmetic identity and occupancy math in the spec are internally consistent, and the T1/T2 window math (`dlo/dhi`, ≤36 rows) holds under the documented invariants. Four items are real blockers for correctness/perf claims: (1) variant 2 reads the RB half of `LRL` in the bias phase **before** the L238 barrier while staging happens **after** L127 with no separating barrier — a data race; (2) the spec's own barrier-discipline sentence ("reads happen in phase 1 after that barrier") is contradicted by variant 2, which reads in the bias phase; (3) the selftest's bit-identity gate cannot detect a broken staging window because `relb` is zeroed and undersized; (4) the code snippet for variant 1 places the bias computation where an implementer can easily drop the `live && kpos <= pos` guard and get uint underflow / uninitialized LDS reads. Replay-identity single-bit coarseness and a few minor items follow.

## BLOCKER

### B1 — Variant 2 RB-staging / bias-phase data race (no separating barrier)

- **Where:** spec §4 T2 ("no new barrier, no new epoch"), §5.3 (staging "immediately after L127 `barrier()`"), §5.4 variant-2 bias phase reads `LRL[320 + (dist-dlo)*5 + i]` at L216-237, before the existing `barrier()` at L238. Shader L126 (`for kb`), L127 (`barrier()`), L216-237 (bias phase), L238 (`barrier()`).
- **Problem:** `LRL[320..]` is written by the subset `t < 160u` at the top of the kb iteration, after L127. It is then read by *any* live thread in the bias phase, including threads with `t >= 160u` that skipped staging. There is no barrier between the subset writes and those reads; L238 sits *after* the bias phase. A reader can observe stale/uninitialized LDS. `LRL` is not zero-initialized, so this is UB, not merely a perf issue. (RQ writes are safe: they happen before the loop and L127 separates them from the bias phase.)
- **Fix (exact):** insert `barrier();` immediately after the `if (t < 160u) { ... LRL[320+...] ... }` staging block, before the K/V staging loop (new barrier/epoch). Alternatively, stage the RB rows in the *previous* epoch (end of the prior iteration, or before the loop for the first block) so L127 separates writes from reads. Update risk-register item 3 ("barrier count must not change") — it must change for variant 2 to be correct. Without one of these, variant 2 is not legal GLSL and the bit-identity gate is meaningless.

### B2 — Spec's barrier-discipline sentence contradicts variant 2

- **Where:** spec §4 T2 "the reads happen in phase 1 (L249-264) after that barrier"; §5.4 variant 2 reads `LRL[...]` in the bias phase (L216-237), before L238.
- **Problem:** T2's stated safety argument covers variant 1 (reads in phase 1, after L238) but not variant 2. The spec cannot claim "no new barrier" and "reads after barrier" simultaneously for variant 2.
- **Fix (exact):** either (a) reword §4 to admit the extra barrier (B1), or (b) move variant 2's Tb computation to after L238 and add a barrier before phase 1. Do not ship the spec text as-is.

## MAJOR

### M1 — Bit-identity test cannot see a broken staging window (zeroed, undersized relb)

- **Where:** `selftest.rs` pf_case L5532 (`relb = arena.alloc(g, 16 * 16)` = 256 B), L5533 (`relb.write(0, &[0u16; 128])`), L5562 pipe uses extent 16 (L5566 `.u(16)`), and the CPU mirror L5590-5614 never adds a bias term.
- **Problem:** extent=16 needs 16×64 = 1024 B of relb; only 256 B (4 rows) is allocated, and it is all zero. With zero relb and zero sink, bias is identically 0 for every key in every arm, so a wrong `dlo`/`dhi` window still produces byte-identical output. The `assert_eq!` raw-part gate (spec §6.5) would pass on a broken variant. The CPU mirror also omits the bias entirely, so it cannot catch it either.
- **Fix (exact):** size `relb` to at least `extent * 64` bytes (1024 B for extent 16, or reduce extent to 4 and size 256 B), fill it with a deterministic nonzero pattern (not all zero), set `sink` nonzero, and extend the CPU mirror to compute `bias = acc0 - snk` with `acc0 = Σ rq[i]·relb[dist][i]` (mirroring the shader's 16-FMA order) and `s = d*scale + bias`. Only then does the cross-arm `assert_eq!` and the tolerance check exercise the staging window.

### M2 — Variant 1 snippet omits the `live && kpos <= pos` guard (underflow / uninitialized read hazard)

- **Where:** spec §5.5 (score-line snippet) computes `uint dist = min(pos - kpos, p.extent)` without showing the enclosing `if (live && kpos >= lo && kpos <= pos)`.
- **Problem:** if an implementer pastes the snippet verbatim at the top of the key loop, `pos - kpos` underflows for `kpos > pos` and `LRL[qi*5+...]` is read for queries that were never written (non-live), yielding wrong logits. The arithmetic identity argument also assumes this guard.
- **Fix (exact):** in the spec text, put the variant-1 bias block *inside* the existing `if (live && kpos >= lo && kpos <= pos)` branch (HEAD L256), and state explicitly that `dist` is only computed when `kpos <= pos`. Keep `sc[key] = -1e30` in the else branch.

### M3 — Replay identity: one bit cannot encode the clamp outcome, and the spec overstates what the bit guarantees

- **Where:** spec §6.2/§6.6 ("pipeline handle baked into a CB is chosen by this word"), `engine.rs` arms word is a single `u32` bit (`ARM_*` constants L816-845); dispatch clamp L4399-4409 resolves `lr` per layer *after* `arms_for` ran.
- **Problem:** `ARM_ATTN_PF_LOWREG` is one bit, but `lr` has three values (0/1/2) and the clamp (2→1 for f32 + KVarN) is a deterministic function of the card's format + `attn_pf_f16()`, not of `arms`. Within one process the clamp is stable, so replay within the process is safe — but the spec's claim that "a CB can never be recorded under one predicate and replayed under the other" is only true for the env toggle, not for the resolved variant. A reader cannot tell from the arms word which pipeline (lr=1 vs lr=2) a CB actually baked in.
- **Fix (exact):** either (a) document that the arms bit encodes only the env toggle and that the resolved `lr` is a deterministic function of card config + f16 (not a replay hazard), or (b) add the resolved `lr` to the replay key tuple alongside `arms` (and thread it into `record_into`/`visit`). Do not claim the bit alone selects the pipeline.

### M4 — `pf_lowreg`/`arms_for` ordering vs. `pf_visit` spec handling

- **Where:** spec §6.2 `pf_lowreg` uses `pf_visit(k) && k.spec != 2`; `pf_visit` (engine.rs L3545) does *not* itself exclude spec==2.
- **Problem:** correct as written (the spec!=2 guard is in `pf_lowreg`), but it is the only place that guard lives. `src32` (L3961) repeats `k.spec != 2` separately. A future edit that drops the guard in one place silently lets verify (spec==2) run a non-HEAD pipeline, breaking the frozen-verify contract (§9.2).
- **Fix (exact):** centralize the verify exclusion in `pf_visit`'s callers consistently, and add a debug_assert / comment at both sites (`pf_lowreg` and `src32`) that spec==2 ⇒ lowreg 0 and src32 0. Also run the §9.2 `spec-check` with and without the flag as the spec already requires.

## MINOR

### m1 — Staging placement inconsistency (§4 vs §5.3)

- **Where:** spec §4 T2 says staging is "written after the K/V staging loop"; §5.3 places it "immediately after L127 `barrier()`" (before K/V staging).
- **Impact:** none on correctness (same epoch, before L238), but the text should agree. If B1's barrier is added, placement must be before that barrier.

### m2 — `first`/`last` are unsigned; conditionals already guard underflow

- **Where:** spec §5.3 L297-298 (`pos_first > klast ? pos_first - klast : 0u`, `pos_last > kb ? pos_last - kb : 0u`).
- **Impact:** correct as written. Keep the conditionals; do not "simplify" to subtraction.

### m3 — `LRL` placeholder +16 B true LDS for LOWREG=0

- **Where:** spec §5.1 `shared vec4 LRL[LOWREG != 0u ? 520u : 1u]`.
- **Impact:** true LDS becomes 16,620 B vs HEAD 16,604 B; shaderstats floors to 4 KiB so reported LDS is unchanged. Occupancy unaffected (2×16,620 = 33,240 ≤ 65,536). The "LOWREG=0 reproduces HEAD byte-for-byte" claim holds for reported LDS and instruction counts but not for the analytic true-LDS column; note +16 B.

### m4 — Non-uniform `t < 160u` branch is legal only because it has no barrier/subgroup op

- **Where:** spec §5.3 staging block.
- **Impact:** fine as written. Add a comment forbidding any barrier or subgroup op inside this block (wave64 threads 128..191 straddle it).

### m5 — `rq` register array of size 1 in variants is unused

- **Where:** spec §5.2 `vec4 rq[LOWREG == 0u ? 4u : 1u]`.
- **Impact:** dead variable in variants; harmless but may warn. Could be `#if`-guarded or removed in the variant branch.

### m6 — Clamp threshold assumes KVarN formats are exactly those with spec word ≥ 12

- **Where:** spec §6.4 `if lr == 2 && attn_pf_f16() == 0 && (sp[0] >= 12 || sp[1] >= 12)`.
- **Impact:** correct for today's format table (KVarN = 12/14, block formats ≤ 7). If a future format lands at ≥ 12 that is not KVarN, it will be clamped unnecessarily (perf only, not correctness). Document the assumption.

### m7 — `pos_last - pos_first ≤ RT-1` invariant is undocumented in code

- **Where:** spec §4 T2, shader uses `pos_first`/`pos_last` from L97.
- **Impact:** the whole ≤36-row proof rests on it. Add a `debugAssert` or comment in the shader; if a future tick ever violates it, the span guard (M2's `< 40u`) is the only protection and turns into a perf cliff, not a correctness bug.

### m8 — Bank-conflict claim for RQ reads

- **Where:** spec §4 T1 "2-way conflict at worst across the 16 distinct qi of a wave".
- **Impact:** RQ is written by `sl==0` and read by all 4 lanes of a query at the same address → broadcast, not a conflict. The 2-way claim applies to the *staging writes* (qi differing by 8), not to reads. Wording should distinguish write-side vs read-side conflicts.

## Cross-checks (what holds)

- **dlo/dhi math:** `first = max(0, pos_first-(kb+KB-1))`, `last = min(extent-1, pos_last-kb)` with unsigned guards; window size ≤ 35 under the consecutive-position invariant; table sized 40; guard `< 40u` covers 0..39. Correct.
- **Occupancy:** LOWREG=2 true LDS 24,924 B (16,604 + 8,320); 2× = 49,848 ≤ 65,536; VGPR pre-sched 111-118 ≤ 128; spills 0. Consistent with §1/§3.
- **Variant 2 + f32 + KVarN:** 34,108 B > 32,768; clamp to variant 1 (29,824 B) is required and present in §6.4.
- **Spec bit encoding:** constant_id 6, env `CHERRY_ATTN_PF_LOWREG`, strict 0/1/2, default 0 — consistent with existing `attn_pf_f16` (id 4) and `SRC32` (id 5).
- **Verify path:** `pf_lowreg` returns 0 for `spec == 2`, keeping the HEAD pipeline for frozen verify. Correct.
- **Bit identity (arithmetic):** FMA order and operand values are identical by construction for both variants; the claim holds *provided* the guards in M2 are preserved.
- **No grid/push change:** grid stays `(n.div_ceil(21), 8, gz)`, push 160 B, ksplit/empty-chunk writes/sidx untouched. Consistent with L-022/L-034.

## Recommended order of fixes before implementation

1. B1/B2 (barrier correctness) — do not start coding without deciding.
2. M1 (test harness relb) — otherwise the bit-identity gate is vacuous.
3. M2 (guard placement) — fold into the spec's code blocks.
4. M3/M4 (replay/verify documentation).
5. m1-m8 (text cleanup).