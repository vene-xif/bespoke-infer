# Phase 1 spec — 4-slot plain decode (n = 4, 4 concurrent singleton runs)

**Date:** 2026-12-02 · **Mode:** strictly read-only design. No repo file edited, no GPU touched, no build run. Every figure below is from checked-in source; nothing here is a measured GPU result.
**Target:** `cherry-inkling2-vulkan`, `engine/src/engine.rs` + `engine/shaders/` + `src/serve.rs`.
**Scope:** plain `spec = 0` decode, `nb = 4` (4 rows, 4 distinct sequences, 1 token each). This spec covers only that shape; speculative verify (`spec = 2`) keeps its current gates.

---

## 1 · mix32 (`mix_a_32` / `mix_b_32`) at n = 4 — default OFF, keep opt-in

**Why it is off by default** (`engine/src/engine.rs:528-535`):
> Decode P2.3 / ROI #19 … Decode-sized batches (n <= 16). Opt-in: `CHERRY_MIX32=1` enables it; default OFF until the owner has run the paired GPU A/B + KL + spec-check on the corrected polarity. The wave32 tree is not bit-identical to wave64, but row-count invariant (selftest filter mix32).

**Bit-exactness at n = 4 — do NOT claim bit-identical:**
- `engine/src/selftest.rs:3295-3405` (`mix32_check`, filter `mix32`): rel L2 < 1e-5 vs the wave64 pair (NOT bitwise), zero NaNs, and row-0 bit-identical across n = 1 and n = 4 (both variants). So: **row-count invariant, but NOT bit-identical to wave64**. Enabling it shifts committed logits → spec-check must be re-recorded, KL vs the pre-mix binary is mandatory (LOG L-049, `engine/LOG.md:3157-3164`).
- The fused wave32 twin `mix_a_conv_32` (`engine/src/engine.rs:3672-3704`) is bit-identical to conv mode 2 + `mix_a_32` + `mix_b_32` **only for a single run covering every row** (`engine/src/selftest.rs:3148-3290`, `mix_a_conv_32_check`, tick row 0 word 4 = n, filter `mix_a_conv_32`). Not validated for multi-run singleton batches.
- `engine/src/engine.rs:3711`: `w32 = mix32_on() && self.n <= 16 && D % 32 == 0 && self.g().supports_w32()` — D = 2304 → 72 slices; `supports_w32` (`engine/src/gpu.rs:455-470`) requires `wave32` device support.

**Phase 1 implementation:**
- Do NOT flip the default polarity (LOG L-049: flip only after owner runs `selftest --filter mix32` + `mix_a_conv_32` (0 bit diffs), `spec-check --widths 0,1,2,3,4,7`, KL vs pre-#19 binary, `shaderstats` (0 spills / 0 scratch, VGPR <= twin + 8), 3-rep paired `bench-ram 32768` A/B, flip only at >= +2 %).
- Implementation under this spec: keep `CHERRY_MIX32=1` opt-in (`engine/src/engine.rs:533-535`). Phase 1 code path = the existing `w32` branch in `K::mixes` (`engine/src/engine.rs:3700-3722`), which already composes with the deferred-conv fusion via `mix_a_conv_32` (`engine/src/engine.rs:3783-3786`). **Do NOT** add a separate n = 4 opt-in; the existing `n <= 16` gate is correct.
- Fix the stale comment at `engine/src/engine.rs:4247-4249` ("the fusion never coexists with it") — it contradicts LOG L-049 and the `Some(pc) if w32 =>` arm (`engine/src/engine.rs:3784`). Corrected wording: fusion composes with mix32 through `mix_a_conv_32`; the fusion is still gated on single-run batches (section 2).
- Corrected polarity (owner-gated, Phase 2): default ON + `CHERRY_NO_MIX32=1` opt-out, matching the other toggles (`CTRL_KS8`, `MOE_DEDUP`, `BATCH_NORM`). Not in Phase 1.

## 2 · mix_conv_fuse (`mix_a_conv` / `mix_a_conv_32`) at n = 4 — NOT valid for 4 singleton runs today

**Current gate** (`engine/src/engine.rs:4250`, doc at `engine/src/engine.rs:447-456`):
```
fuse = mix_conv_fuse() && !skip("conv") && !skip("mix") && !k.pf() && !tap_dump_on && k.n <= 8 && (k.n == 1 || k.spec == 2 && k.runs1)
```
- `runs1` = all rows share the same run id (`engine/src/engine.rs:6588`: `batch.rows.windows(2).all(|w| w[0].0 == w[1].0)`). A 4-slot singleton batch has 4 distinct sequences → `runs1 = false` → fusion OFF. Also `k.n == 1` is false. So 4-slot plain decode always takes the split `conv.comp` + `mix_a` pair today.
- Doc comment (`engine/src/engine.rs:447-452`): "0 bit-diffs on `b.x`, conv state, L-006 history and all partials on the RX 6900 XT at n = 1, 4" — that fixture is single-run (`engine/src/selftest.rs:3050-3053`: row 0 word 4 = n, one run covering every row; `engine/src/selftest.rs:3202-3205` likewise for `mix_a_conv_32`). **No fixture validates 4 distinct sequences of 1 token.**

**Why the fusion is NOT bit-exact today for 4 singleton runs** (`engine/shaders/mix_a_conv_32.comp:65-72`, `engine/shaders/mix_a_conv.comp:82-88`):
```glsl
uint seq = row_seq(tick, 0u), r0 = row_r0(tick, 0u), nseq = row_nseq(tick, 0u);  // row 0's run
```
- Every workgroup reads row 0's `(seq, r0, nseq)`. For a 4-slot singleton batch, tokens of run 1/2/3 are read via `past(seq=run 0's seq, ...)` and `xin(r0 + j)` — wrong sequence, wrong row index (`xin(r0 + uint(j))` with r0 = 0 indexes batch rows 0..3 as if they were tokens of run 0).
- `capture()` (`mix_a_conv_32.comp:52-55`) runs on WG b == 0 only (`mix_a_conv_32.comp:75`), writing hist for run 0's seq. Rows 1-3's hist is never captured (L-006 history would be wrong).
- `mix_b_32.comp:109-116` commit: `if (p.cstate != 0u && r == 0u) { nseq = row_nseq(tick, 0u); if (nseq >= 2u) commit(r0, seq, nseq, i); }` — for singleton rows (nseq = 1), commit is skipped entirely → conv_state is never updated. The split path commits per-row (`conv.comp` mode 2, `engine/src/engine.rs:3646-3665`), so the fused path is not bit-exact (and not even functionally correct) for this shape.

**Exact shader/engine guard needed (Phase 1 implementation):**
- Shaders (`mix_a_conv_32.comp` + `mix_a_conv.comp`, and `mix_b_32.comp` + `mix_b.comp` commit blocks):
  1. Per-row reads: `seq = row_seq(tick, b); r0 = row_r0(tick, b); nseq = row_nseq(tick, b);` — b = the batch row (`gl_WorkGroupID.y` in mix_a_conv_32, `gl_WorkGroupID.x` in mix_a_conv). `r = b` (batch row): change `uint r = r0 + b` (mix_a_conv_32.comp:67) and `mix_row(r0 + b, ...)` (mix_a_conv.comp:105) to `mix_row(b, ...)` / `r = b` — the batch row is what the mix/partials/dst addressing uses, and for singleton runs r0 == b == the row's own index.
  2. `conv_row(b, r0, seq, 0, c)` — token index 0 within this row's run.
  3. Capture: every row's workgroups capture their own `(seq, r0, nseq)` when `p.chist != 0u` (drop the `b == 0u` restriction).
  4. Phase-2 commit (`mix_b_32.comp:109-116`, `mix_b.comp:78-85`): per-row, drop the `r == 0u` and `nseq >= 2u` restrictions — every row's workgroups commit their own `(r0, seq, nseq)` for the 32 channels they own. For singleton rows, `commit()` writes taps `[past(seq, 1), past(seq, 2), xin(r0 + 0)]` — the correct post-token state.
- Engine (`engine/src/engine.rs:4250`): replace the gate with:
  ```
  k.n <= 8 && (k.spec == 2 && k.runs1 || k.spec == 0 && k.nrun == k.n)   // nrun = # maximal same-sequence groups
  ```
  (`k.nrun == k.n` ⟺ every row is its own singleton run; `nrun` is already computed at `engine/src/engine.rs:6589` and threaded through `K` at `engine/src/engine.rs:5977-5978`.) The existing `k.n == 1` case is subsumed (`nrun == 1 == n`).
- Keep `mix_conv_fuse()` default ON (`engine/src/engine.rs:452-456`); keep `mix32` coexistence — with the guard above, a 4-slot singleton batch under mix32 dispatches `mix_a_conv_32` + `mix_b_32` (bit-identical to split mode 2 + `mix_a_32` + `mix_b_32`).
- Selftest fixtures (new): extend `mix_a_conv_32_check` / `mix_a_conv_check` with a 4-slot singleton arm (tick words: row b word 0 = b, word 3 = b, word 4 = 1) comparing conv mode 2 + `mix_a(_32)` + `mix_b(_32)` vs `mix_a_conv(_32)` + `mix_b(_32)` bitwise on y / conv_state / chist / partials / dst at n = 4, flags 1/3, chist on/off, plus row-0 invariance. **Phase 1 gate:** run these filters on card, `shaderstats` (0 spills / 0 scratch, LDS unchanged, VGPR <= twin + 8), `spec-check --widths 0,1,2,3,4,7`, KL vs pre-#19 binary, 3-rep paired `bench-ram 32768` A/B; flip/adopt only at >= +2 %.

## 3 · ctrl_ks8 off-by-one at n = 16 + gate_up_soa default

**Off-by-one** (`engine/src/engine.rs:5392-5393`):
```
(1..=16).contains(&k.n) && !k.pf()
```
- `pf()` = `n >= gemm_min() || multi` (`engine/src/engine.rs:2552-2554`); `gemm_min()` default = 16 (`engine/src/engine.rs:1039-1042`). So at n = 16, `pf()` is true → `ks8` dead. Effective range = **1..=15**, contradicting the doc (`engine/src/engine.rs:1034`): "1 <= n <= 16".
- Infrastructure supports n = 16 (`cgate` floors for n <= 16, `engine/src/engine.rs:1577`; `ensure!` at `engine/src/engine.rs:5414` checks `k.n * 64 * 8 * 4` = 32 KB at n = 16), but **no selftest validates n = 16**: `ctrl_ks8_check` (`engine/src/selftest.rs:8701-8801`) only runs n = 1 and n = 4.
- **Phase 1 fix (honest):** change the condition to `k.n <= 15` and update the doc to "1 <= n <= 15" — boring, honest, zero risk. Widening to n = 16 is an owner-gated arm, not Phase 1: if owner wants it, replace `!k.pf()` with `!k.multi && k.n < gemm_min()` and add n = 16 to `ctrl_ks8_check`, then run the same gate checklist as section 2 before adopting. **Do NOT** change `gemm_min()`'s default (would flip n = 16 into the decode path — wrong prefill semantics, affects tab sizing/merge_3h/attn_merge).

**CHERRY_GATE_UP_SOA default** (`engine/src/model.rs:173-181`):
- Default **OFF** (`CHERRY_GATE_UP_SOA=1` opts in). Rationale in source: "bit-identical 70/70 selftest and +6 % in IC-resident single-expert microbench, but on full 48-layer GDDR6-streaming decode the 3-plane split is +0.1–0.2 ms/step slower (17.3 vs 17.2 ms W=0, 26.1 vs 25.9 ms W=3) and +1.3 s slower to load" (`engine/src/model.rs:170-172`).
- `engine/src/model.rs:493`: upload keeps the canonical layout when neither `gate_up_bsoa_on()` nor `gate_up_soa_on()`. `engine/src/model.rs:164-167`: `soa_flag()` stamps `SOA_ROW` into the push flag.
- **Phase 1:** leave default OFF. 4-slot decode is a different shape than the regressed GDDR6-streaming decode (4 rows × 2304 × 4 B = 36 KB x per visit, IC-resident-ish), but no measured evidence for this shape exists yet — owner A/B first (`selftest --filter soa` + fresh tune dirs + paired `bench-ram 32768` A/B). Tune key carries `-soa` so canonical and plane bytes can never be replayed against the wrong choice (`engine/src/tune.rs:184-186`).

## 4 · CB replay warmup for n = 2, 3, 4 (`src/serve.rs`)

**Current warmup** (`src/serve.rs:324-332`):
```
for &n in &[1usize, 2, 4, 8] { rearm(e, 0)?; if e.topk { e.run_cands(&mk(0, 0, n, n))? } else { e.run(&mk(0, 0, n, n))? } }
```
- `mk` (`src/serve.rs:267-271`) builds **all rows in one sequence** (`res = 0`, positions 0..n-1). So the warmup decode buckets record with `multi = true` (`engine/src/engine.rs:6533`: `any consecutive pair shares res`), `runs1 = true` (`engine/src/engine.rs:6588`).
- The CB replay key includes `runs1` and `multi` (`engine/src/engine.rs:6024-6026`), and the arm bits are a function of the recording batch (`engine/src/engine.rs:5973-5978`).
- **Real 4-slot plain decode** (4 distinct sequences): `multi = false`, `runs1 = false`, `nrun = 4` — a **different key** → new CB recorded at the first live tick. Also n = 3 (4-slot tick with 1 slot still prefilling or a cold slot) → `nb = 4` (next_power_of_two(3)), `runs1 = false`, `multi = false` — also cold.
- n = 2 singleton batches (`nb = 2`, `multi = false`, `runs1 = false`): also cold — the warmup records n = 2 with `multi = true`.
- **Phase 1 implementation:** extend `warmup()` (`src/serve.rs:324-332`) with a singleton-batch warmup loop: for each bucket `n ∈ {2, 4}` (n = 1 is subsumed by `n = 2`'s key shape but keep it), attach `n` distinct sequences (`kv.new_seq()` × n, `kv.attach`), build `mk_singleton(res, p0, n)` = `rows: (0..n).map(|i| (seqs[i], pos_i, 1000 + i))`, call `run_cands` (candidate path, same mode the worker uses), then `spec_off()` if needed, and drop the seqs. Cheap: 2–3 extra GPU steps at boot, all in `nb = 2/4` buckets already compiled. n = 3 needs no dedicated warmup — it falls into the n = 4 bucket (`nb = 4`), so the singleton n = 4 warmup covers it (key shape `nb = 4, runs1 = false, multi = false` matches).
- Note `engine/src/engine.rs:5996-5999`: `pf` is mirrored on the ACTUAL batch size (`kp`), not the rounded `nb`, so a 3-row singleton batch does not misclassify as prefill — the key stays correct.
- Do NOT warm n = 3 with `nb = 3` — `nb = next_power_of_two(3) = 4` by design.

---

## 10-line summary (file:line)

1. mix32 default OFF is deliberate owner-gate (`engine/src/engine.rs:528-535`, LOG L-049 `engine/LOG.md:3157-3164`); bit-exactness = row-count invariant only (selftest `engine/src/selftest.rs:3295-3405`, rel L2 < 1e-5, not bitwise).
2. mix_conv_fuse at n = 4 is dead (`engine/src/engine.rs:4250`, `runs1 = false` for 4 distinct seqs, `engine/src/engine.rs:6588`); fusion is NOT bit-exact for this shape today (row-0 tick reads `engine/shaders/mix_a_conv_32.comp:65-72`, `engine/shaders/mix_a_conv.comp:82-88`, row-0 commit `engine/shaders/mix_b_32.comp:109-116`, `engine/shaders/mix_b.comp:78-85`).
3. Phase 1 fix = per-row tick reads + per-row capture/commit in both twins + gate `k.n <= 8 && (spec==2 && runs1 || spec==0 && nrun==k.n)` (`engine/src/engine.rs:4250`).
4. mix32 + fusion coexist via `mix_a_conv_32` (`engine/src/engine.rs:3783-3786`) — stale comment at `engine/src/engine.rs:4247-4249` must be corrected.
5. ctrl_ks8 off-by-one: doc says "1 <= n <= 16" (`engine/src/engine.rs:1034`) but `!k.pf()` kills n = 16 (`engine/src/engine.rs:5393`, `pf()` at `engine/src/engine.rs:2552-2554`, `gemm_min()` default 16 at `engine/src/engine.rs:1039-1042`); honest fix = `k.n <= 15` + doc; n = 16 = owner-gated arm.
6. CHERRY_GATE_UP_SOA default OFF (`engine/src/model.rs:173-181`, rationale at `engine/src/model.rs:170-172`); keep OFF for Phase 1; 4-slot singleton is a different shape than the regressed GDDR6-streaming decode, but no evidence yet — owner A/B first.
7. CB replay warmup only records same-sequence decode buckets (`src/serve.rs:324-332`, `mk` at `src/serve.rs:267-271`); singleton batches (`multi = false`, `runs1 = false`) cold-record on first live tick (`engine/src/engine.rs:6530-6540`, key at `engine/src/engine.rs:6024-6026`).
8. Phase 1 warmup fix = singleton-batch warmup loop for nb ∈ {2, 4} (`src/serve.rs:324-332`); n = 3 falls into nb = 4 bucket.
9. All adoption flips are owner-gated (ground rule 4): selftest filters + `spec-check --widths 0,1,2,3,4,7` + KL + paired `bench-ram 32768` A/B + >= +2 % — not Phase 1.
10. Phase 1 code changes: 2 shaders × 4 blocks (tick reads, capture, commit) + fuse gate + stale comment + ctrl_ks8 doc/range + warmup loop + new selftest arms. No default flips.
