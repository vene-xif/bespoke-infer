# Red-Team Pass 2 — hardware / ABI / replay-state / test-vacuity

Targets (`scratch/`): `spec_pf_roi15_16.md` (ROI #15 persist MoE GEMM, ROI #16 rejected)
and `spec_pf_gemm_occupancy.md` (RAWCS 64-K records, dense TK=32).
Against `bespoke-infer/cores/cherry-inkling2-vulkan/` @ `680e8c0`, engine trees dirty (unrelated
shaders). Read-only: no repo file edited, no GPU binary run.

Line numbers re-verified in this checkout. `[M]` = repo fact, `[I]` = arithmetic projection.

---

## 0. What pass 2 verified as *correct* (so the fixes are not re-litigated)

| claim | verdict |
|---|---|
| `RAWCS` at `constant_id 11` in `gemm_mmq.comp` is free | **true** — ids 0..10 only (`gemm_mmq.comp:36-46`); dense `gemm_mmq` site passes 10 entries, MoE 11 (`engine.rs:2661,2846`), so 11 is the next free id and the 12th array entry |
| `gemm_mmq_v5` id 11 = SOA, so no cross-shader conflict | **true** (`gemm_mmq_v5.comp:21`) |
| replay-key bits 0..10 occupied, 11..15 free | **true** — `ARM_*` consts at `engine.rs:736-751`, `arms_for` sets only those, `arms: u16` rides the key (`engine.rs:2215,5246`) |
| `1<<7` is `ARM_CONV_RUNGRID`, never free | **true** (`engine.rs:745`) |
| persist-route push 128 B fits | **true** — but see MINOR-1 (wrong "112→128" attribution) |
| 64-K LDS arithmetic (28,672−9,216 = 19,456; 3×19,456 = 58,368 ≤ 65,536) | **true** |
| 3 WG/CU is register-feasible at 128 VGPR | **true** — 4 SIMD × 1024 VGPR × 32 lanes = 131,072 dwords/CU; 3×256×128 = 98,304 |
| dense TK=32 LDS (12,288 / 14,336 / 15,360) and `BUF=2` preserved | **true** — declarations halve exactly (`gemm_mmq_v5.comp:36-43`), `BUF` independent of TK for RAW=0 (`:29`) |
| dense TK=32 is host-only and bit-exact | **true** — `stage()` already loops `NK` and `stage32` derives `kb` from `k0` (`gemm_mmq_v5.comp:348-350`), commit guards already `256u-TK` (`:553,564`) |
| record offsets `q0=o+2` / `q0+16+4·ib64` / `q0+8·ib64+2·l` stay inside 7 words, `rb16/rb32` legal | **true** for canonical `mis∈{0,2}` (max touched byte 27) and SOA (`q0=4`, 4..27); `98%4=26%4=2` ⇒ `mis` even |
| ROI #16 VRAM/traffic arithmetic | **true** (248.1 + 648.0 + 81.0 = 729.0 MiB; 43.3 GiB/forward ≥ 92 ms at 507 GB/s) |
| "all 128 experts active at n=2048" | **true** (2.6e-56 tail) |

---

## BLOCKER

### BLK-1 — ROI #15's only spill mitigation is arithmetically impossible (256 B vs 32,768 B)
§1.3: "On failure, switch the `ACC` token in the macro to LDS scratch: `shared float Acc[CH][RM][RN]; // 256 B at CH=2`".

`g_acc[RM][RN]` is a **private per-invocation** array (`gemm_mmq.comp:91`), 8×4 f32 = 128 B **per
thread**. Moving it to LDS requires indexing by invocation: `Acc[gl_LocalInvocationID.x][i][j]` =
256 × 8 × 4 × 4 B = **32,768 B per accumulator set**. At CH=2 the fallback costs **+65,536 B**, i.e.
total LDS 95 KiB — over the 64 KiB hard cap, launch failure, not "29,696+256 = 29,952 B / still
2 WG/CU". The numbers in §1.3 and §3.1 gate 1 are off by 256×. (Pass-1 M4 propagated the same 256 B
figure — do not carry it forward.)

Consequence: the stated decision procedure ("≤128 VGPR and 0 spills, else LDS fallback, else
reject") sends the *likely* outcome (two live accumulator sets) to an unbuildable shader, then to
rejection. The correct budget:

- at 2 WG/CU (LDS 29,696–32,000 B) the register ceiling is **256 VGPR/thread**, not 128:
  2×256×V ≤ 131,072 ⇒ V ≤ 256 (the hardware max). The shipped v5 IQ3 tile already runs 160 VGPR
  (`engine.rs:2819-2821` comment) and the A256 tile runs 80.
- at 3 WG/CU (only if composed with RAWCS, LDS ≤ 21,504) the ceiling is **168 VGPR**
  (3×256×168 = 129,024 ≤ 131,072).
- so the real fallback for a 160–168 VGPR kernel is "keep it in VGPRs and keep 2 WG/CU". Rewrite
  gate 1 as: 0 spills, VGPR ≤ 168 **and** residency 2 WG/CU (3 if the LDS figure allows), and delete
  the LDS-accumulator path entirely (it is dead weight, not a fallback).

### BLK-2 — ROI #15's barrier budget is not counted, and as scheduled it is ~2.2× the shipped rate
§1.4 gives a full K-tile schedule and §1.5 estimates the win, but no barrier count appears. Counted
from the schedule as written (`stage_x_item` + `barrier()` + dots + `barrier()` per slot, `Xi` buffer
`b` reused for every slot):

| | barriers / 32-K tile |
|---|---:|
| shipped `gemm_mmq` BUF=2 (`gemm_mmq.comp:476-492`): 1/step + 2 on the commit step | **1.25** |
| persist as written, `ecnt=2` (4 per tile) | **4.0** (+2.75) |
| persist with `Xi` ping-pong (see fix), `ecnt=2` | 2.0 (+0.75) |

The instruction saving is only −13 % `[I]`: per expert-step, W-decode+raw ≈ 234 of 728.4
`[M audit §5]`, baseline 2.482×728.4 = 1,807 vs persist 1.48×234 + 2.482×494 = 1,572. With 2 WG/CU
(4 waves/SIMD) a barrier stalls half the CU's issue, so +2.75 barriers/tile plausibly erases a 13 %
instruction win. **Fix (free):** stage slot 0's X into `Xi[b]` and slot 1's into `Xi[nb]` — `Xi` and
`Wi` are separate arrays and `stage_w` only writes `Wi[nb]/Ws[nb]` (`gemm_mmq.comp:311-313`), so the
existing 4,096 B `Xi[BUF][8][TN]` already provides the ping-pong: `stage_w(k+TK)→nb`, `stage_x(0)→b`,
`stage_x(1)→nb`, barrier, `dots_a0(b)`, `dots_a1(nb)`, barrier = 2 barriers/tile, zero extra LDS.
Add the barrier column to §5 of the spec before any A/B.

---

## MAJOR

### MAJ-1 — 64-K record loader: the cost model counts *words*, not *load instructions* (2.08×)
§2.1: "4 × 4 = 16 word slots vs 13 → ~1.23× raw-loader issue (52.6 → ~60-65 VALU/step)".

`b32h()` is two 16-bit loads (`dq.glsl:38`), and the prescribed copy sequence is
`1×b16 + 4×b32h (qs) + 2×b32h (aux)` = **13 VMEM instructions per row per record**. Per 256-K
superblock that is 4×13 = **52** vs the shipped **25** `U32` loads (`gemm_mmq.comp:122-152`) =
**2.08×**, i.e. ≈ +1.7 loads/thread/step against the audit's ~3 VMEM/step, plus the word-assembly
branches (mis∈{0,2} × word∈0..6 produce different range splits). Not +23 %.

Two cheap repairs the spec should prescribe instead: (a) the qs island is 16 **contiguous** bytes at
`98·sb + 2 + 16q` and aux 8 contiguous bytes at `+66+8q` — read 5 + 3 aligned dwords and funnel-shift
by 16 (plus the 16-bit `d`) = **9 loads/row-record ⇒ 36/row/sb = 1.44×**, not 52; (b) keep `rpre`
double-buffered across two records (see MAJ-2). As written, the arm ships ~2.08× the intended load
traffic and the A/B measures a handicapped kernel.

### MAJ-2 — 64-K records collapse the raw prefetch distance from 7 tiles to 1
Shipped: `raw_load((k0>>8)+1)` at the superblock's first step, committed 7 steps later
(`gemm_mmq.comp:477-491`) — 8×TK of slack to cover DRAM latency. 64-K: `raw_load(k0+64)` at
`(k0&63)==0`, committed at `(k0&63)==32` → **one 32-K tile of slack**. The spec calls this "in
flight during dots", importing the shipped wording; the shipped distance is 7× longer. Requires
`rpre[8]` (two records, +16 B private/thread) or the 128-K variant. Without it the arm trades
occupancy-driven latency hiding for newly *exposed* load latency at the same time as it raises
barriers — the two changes point in opposite directions.

### MAJ-3 — Plan A (64-K) does not dominate Plan B (128-K); the ranking is inverted
Both reach 3 WG/CU (Plan A 19,456; Plan B 21,184 → 3×21,184 = 63,552 ≤ 65,536). Per 256-K
superblock per row:

| | commits | prefetch distance | VMEM loads/row/sb (prescribed b32h) | (aligned dword + funnel shift) |
|---|---:|---:|---:|---:|
| shipped | 1 | 7 tiles | 25 | — |
| Plan A 64-K | 4 | 1 tile | 52 | 36 |
| Plan B 128-K | 2 | 4 tiles | 50 | 30 |

Plan B is better on every axis that this red team can measure and is only 1,728 B worse on LDS.
It should be rank #2 and Plan A rank #3. Recommended primary variant: **128-K records + drop
`RMIS` (−512) + `WT[384]→WT4[64]` (−768) = 21,248 B**, avoiding Plan B's bank-conflict-prone
`SG[32]` sign table. (Plan B *without* a table cut is 22,016 B → 3×22,016 = 66,048 > 65,536: it
does **not** reach 3 WG/CU, so the spec must not present it as "same bracket as #2" without the cut.)

### MAJ-4 — The bitwise correctness gates cannot be satisfied by the existing selftest, and it is not even built to try
Both specs gate on "`selftest --filter gemm_mmq`, bit-identical".

- `gemm_mmq_check` gates on **rel-L2**, never bits: v4 vs gemm2 `rel < 0.025` (`selftest.rs:210`);
  v5/A256/w32 vs twin `rel ≤ 1.0e-2`. The only bit-diff computation,
  `selftest.rs:228`, is **printed and not gated** (`:229` `ok = bad==0 && rel <= 1e-2`). A
  regression from 0 to N bit diffs still passes. A partial misdecode of one record's sign nibbles
  (the exact failure class of the `WTf` dead end) can sit under 1–2.5 % rel-L2.
- MoE coverage is vacuous for every item-shape question: `nb = 80`, `nex = 4`, so 20 pairs/expert
  with `cap = tn` 64/128 ⇒ **exactly one item per expert, count 20 < cap** (`selftest.rs:118-140`).
  It never emits `count == cap`, never a second item, never `ecnt > 1`, and `rows` is capped at 128
  with `items[1]=1` ⇒ a single row tile, so `m0 >= p.M` and multi-tile grids are unexercised.
- Dense TK=32 has **zero** coverage: `tk_v5 = if (a256 || !expert) && k%64==0 { 64 } else { 32 }`
  (`selftest.rs:147`) gives 64 for all three dense cases. The occupancy spec's gate 3 ("must be
  bit-identical … with `blk32` intact") would pass **vacuously** — nothing dispatches TK=32.
- Spec-constant arity is a silent-vacuity trap: `pipe()` maps `spec[i] → constant_id i`
  (`gpu.rs:436-439`), so a test that forgets the 12th entry runs `RAWCS=0` while its log line claims
  otherwise. The MoE test array has 10 entries today (`selftest.rs:176-178`).

Required before any arm: (a) add `diffs == 0` to the `ok` predicate (one line, same-items v4 twin
already exists); (b) a same-`pitems` v4-vs-persist dispatch pair (bitwise possible; bitwise vs
`gemm2` is **not** — different kernel, so ROI #15's "bitwise equality vs `gemm2`/`gemm_mmq`" is only
half implementable and will silently degrade to rel-L2); (c) a TK=32 twin pipe for every dense case;
(d) ROI #15's synthetic `ecnt∈{0,1,2,3,5,7}` buffers (the spec has this — keep it).

### MAJ-5 — ROI #16's implementation map targets the shader that does not run gate_up
§2.4 replaces `gemm_mmq_v5.comp:279-343` and says "keep `Ws[b][blk32][row]` ordering". In the shipped
config gate_up never dispatches v5: `v5 = mmq && mmq_v5() && (t.fmt != 9 || a256 || tn == 128)`
(`engine.rs:2821`) with `a256` off (`CHERRY_A256=1` opt-in, `:680-682`) and `tn = 64` ⇒ **v4
`gemm_mmq.comp`**. v4's IQ3 scale array is `Ws[BUF][1][TM]` (`gemm_mmq.comp:58`), not `[blk32][row]`.
The rejection verdict is unaffected, but §2.4 as written is not implementable against the live tile
and the same error is in the source audit (`:296-300` targets v5). If the arm is ever revived it
must fork `gemm_mmq.comp` and add a 12th constant id (11), not touch v5.

### MAJ-6 — ROI #15 creates 2,304 fat workgroups; the dispatch tail is 6× the baseline's and is not modelled
2,304 WGs at 2 WG/CU × 80 CU = 160 resident ⇒ 14.4 waves (last wave 64/160 = 40 % full ⇒ ≈ 4 % idle
capacity) vs the baseline's 5,722 WGs / 35.8 waves (≈ 0.6 %). On top of that, item count is
`ceil(C/64) ∈ {2,3,4}` almost surely (`P(C>64)≈1`, `P(C>192)≈0`), so a 4-item expert's WG runs 1.6×
the mean and *cannot* be rebalanced — that WG sets the makespan. Against a −13 % instruction win,
a 4–6 % tail is a third of the gain. Gate must report **p99/median WG duration** (AUX_PROF labels
are per-dispatch, so use `--prof` per-arm wall plus a manual `ecnt` histogram), not just mean ms.

---

## MINOR

### MIN-1 — Push sizes: the route push is 64→80 B, not 112→128
§1.1: "push grows 112→128 B". 112 B is the **GEMM** push (8×u64 + 9×u32 + 3×u32,
`engine.rs:2849-2861`; add 2 u64 ⇒ **exactly 128 B**, Vulkan's guaranteed floor, zero headroom —
fine here because `push_bytes = 256` at `gpu.rs:433`). The route push is 5×u64 + 6×u32 = **64 B**
(`engine.rs:2773-2786`) ⇒ 80 B. Only the GEMM's 128 B is at the limit; state which is which, and
reserve no further push fields.

### MIN-2 — Arm-bit provenance and ROI numbering both contradict the repo
§0 states bits 11–13 are "allocated to ROI #9–11 (owner)", the companion spec §6 states "bits 11..15
free — a future per-visit toggle must take bit 11". Neither is in code: `arms_for` sets only
0,1,2,4,5,6,7,8,9,10; ROI #4's `nrun` and ROI #10-C's rewind ride separate key fields
(`engine.rs:5238-5246`), not bits. Pick one story and cite it. Separately, both specs' "ROI #15" /
"ROI #16" numbers are already in use: `kernel-kb/records/2026-12-01_roi15-qsak-tight-grid-fold_*`
and `ARM_ROUTER_GEMV1`'s doc comment "ROI #16: n=1-only … fused router GEMV" (`engine.rs:735`).
Keep the *bits* (14/15 free, verified) but renumber or qualify the ROI labels, otherwise the ledger
entry will collide.

### MIN-3 — Every `engine.rs` anchor in the ROI #15 spec is ~80–90 lines stale
`1797-1798`→**1878-1879**; `2627-2628`→**2846/2835**; `2652`→**2863**; `2685-2702`→**2771-2790**;
`2707-2787`→**2792-2861**; `4548-4556`→**4644-4645**; `5034-5092`→**5125-5181**; `654-670`→**736-751**.
The occupancy spec's `2845`/`2656` are correct (2846/2657). An implementer greps the stated lines and
edits the wrong function.

### MIN-4 — Dense TK=32 is not prefill-only, and it is unkeyed
`gemm_inner` is shared with the `AUX_PF_FAM=dense` batched path (n = 2..8); gate 4 A/Bs only
512/1024/2048. Also `RAWCS`/`TK32` change a recorded *pipeline*, and `arms_for` does not see them —
consistent with existing practice (`WSKIP`, `AUX_GEMM_KO`, `XQ` are likewise unkeyed spec
constants), but state that `AUX_NO_REPLAY=1` is then mandatory in every sweep (gate 4 already does).

### MIN-5 — Dense 4 WG/CU requires VGPR ≤ 128 *exactly*; nothing checks it
4×256×128 = 131,072 = the whole file. One VGPR more (granularity 8 ⇒ 136) drops to 3 WGs. Gate 1
must assert the compiled VGPR count, not only the LDS figure, and report resident WGs.

### MIN-6 — "dot4 count unchanged (256/step for RN=4, 512 for dense)" false-fails at TK=32
At TK=32 the dense per-*step* count halves to 256 while per-32-K is unchanged. Gate must normalise
per 32 K, else the TK=32 shader is rejected for being correct.

### MIN-7 — `rpre` direction is backwards
§2.4: "`rpre[RPS]` with RPS=4 … raises VGPR/private pressure". Baseline is `RPS=13`
(`gemm_mmq.comp:117-118`, `(3200+255)/256`), 64-K is 4 ⇒ 13→4 words/thread, **−36 B private**. It
is a saving, not a cost (the real saving is only ~87.5 % slot utilisation: 896 of 1,024 slots used).

### MIN-8 — ROI #16's VRAM verdict is anchored on a bundle that is not deployed
"539 MiB free / 1088 pages / `CHERRY_RESERVE_MIB=768`" is `LOG.md:781-784`, i.e. the *default-env*
boot. The shipped bundle is `--ram-kv` with `CHERRY_RESERVE_MIB=384`
(`configs/shell-cherry-inkling2.toml:28-41`), where the pool is host-resident and the 729 MiB plane
fits VRAM. The verdict survives — but on the **92 ms/forward traffic floor only**. Say so; otherwise
the next reader re-litigates "does it fit".

### MIN-9 — the persist epilogue needs per-item `g_off`/`g_n_tok` re-read
`setup_item` clobbers `g_off/g_n_tok` per slot, so at the chunk epilogue only the last slot's values
are live. The chunk epilogue must either re-read `items[5+3i]/[6+3i]` (2 `GU32` per slot, cheap) or
stash `CH` pairs in registers. §1.4 says "using each item's `g_off_i`" without saying how they are
still live.

### MIN-10 — `ARM_MOE_PERSIST` predicate should mirror the tile gate
`arms_for` setting the bit on `moe_persist_on() && pf_visit(k)` while the call site requires
`mmq && fmt==9 && tn==64 && !a256 && !tn128` only costs extra CBs (not correctness), but it breaks
the blank-2026-11-16 `moe_gu_a256` precedent of one predicate for both (`engine.rs:687-699`).

---

## Composition (explicitly asked): ROI #15 + 64-K **composes**, and both specs assert otherwise by omission

- LDS: persist adds 0 B (accumulators must stay in VGPRs — BLK-1); 64-K takes 28,672 → 19,456
  (shaderstats). 3×19,456 = 58,368 ✓ 3 WG/CU.
- VGPR: 3×256×160 = 122,880 ≤ 131,072 ✓ (the 168 VGPR ceiling at 3 WGs comfortably holds a
  2-accumulator persist kernel).
- The two arms attack different terms (W-decode amortisation vs TLP/latency hiding) and the extra
  TLP is exactly what pays for persist's +0.75 barrier/tile — the pair is more attractive than
  either alone. §3 gate 5's matrix is `baseline / #15 / #16 / #15+#16`; it must also carry
  `RAWCS`, `TK32`, `RAWCS+#15`, i.e. the persist arm must be A/B'd on *both* LDS layouts.
- **Merge hazard:** `gemm_mmq_v5_persist.comp` is a *copy* of `gemm_mmq.comp`. If RAWCS lands first
  and the fork is taken from the pre-RAWCS revision (or vice versa) the two IQ3 decode paths diverge
  and one arm silently loses the other's fix. Land RAWCS behind its spec constant **first**, fork
  from the post-RAWCS file, and carry `RAWCS` into the fork as a spec constant rather than baking
  the 7-word record.

---

## Severity summary

| id | sev | one line |
|---|---|---|
| BLK-1 | BLOCKER | persist LDS-accumulator fallback needs 32,768 B/set, not 256 B; ≤128 VGPR gate wrong (2 WG allows 256) |
| BLK-2 | BLOCKER | persist barrier count 4/tile (vs 1.25) erases the −13 % instruction win; free `Xi` ping-pong → 2/tile |
| MAJ-1 | MAJOR | 64-K loader is 52 VMEM/row/sb vs 25 (2.08×) as prescribed, 36 (1.44×) optimised — not 1.23×; prescribe aligned dwords + funnel shift |
| MAJ-2 | MAJOR | 64-K prefetch distance 7 tiles → 1; needs `rpre[8]` |
| MAJ-3 | MAJOR | Plan B (128-K) dominates Plan A (30 vs 36 loads, 2 vs 4 commits, 4 vs 1 tile prefetch); both reach 3 WG/CU; B needs a −512/−768 B table cut |
| MAJ-4 | MAJOR | bitwise gates unsatisfiable: selftest gates rel-L2, `diffs` ungated, MoE 1 item/expert, TK=32 untested |
| MAJ-5 | MAJOR | ROI #16 §2.4 targets `gemm_mmq_v5`, but gate_up runs `gemm_mmq` v4 |
| MAJ-6 | MAJOR | persist tail: 14.4 waves vs 35.8, ecnt∈{2,3,4} immovable ⇒ 4–6 % makespan |
| MIN-1..10 | MINOR | push 64→80 vs 112→128; bit/ROI provenance; stale line refs; TK32 not prefill-only; 4 WG needs ≤128 VGPR exactly; dot4 gate normalisation; `rpre` 13→4 is a saving; ROI #16 bundle anchor; epilogue `g_off` re-read; arm predicate |
