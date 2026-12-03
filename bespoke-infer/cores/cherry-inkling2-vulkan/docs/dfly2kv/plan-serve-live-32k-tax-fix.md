# Blueprint: the live 32k "spec-round snapshot tax" — audit result + exact fix, and the 32k `spec-check` mismatch verdict

**Audit conditions (2026-11-28):** read-only static audit of `cores/cherry-inkling2-vulkan`
(`src/serve.rs` 1183 ln, `src/main.rs` 1355 ln, `engine/src/engine.rs` 4050 ln, `engine/src/kv.rs`
914 ln, `engine/shaders/qsa_sel.comp` 154 ln) + `engine/LOG.md` (through L-021c) + kernel-kb records
+ `configs/shell-cherry-inkling2.toml` (deployed bundle). No GPU touched, no cargo, no git, no repo
edits. All line numbers verified against the current tree.

---

## TL;DR (both findings)

1. **There is NO per-spec-round snapshot/checkpoint operation in `serve.rs`.** The plan's premise is
   stale: `kv.checkpoint` fires only on *tick* passes at turn-start/prompt-end boundaries
   (`serve.rs:649-656`) and a spec round `continue`s the worker loop **before** that block
   (`serve.rs:411→424-431`); `drafter_snap` fires only at job end (`serve.rs:894-901`) and inside
   `kv.checkpoint` (`kv.rs:534`). The per-round engine work in live serve is *byte-for-byte the same
   call sequence* the offline `spec-check` loop drives. What is real is a **per-turn** snapshot tax:
   at 32k a fresh spec turn moves ≈ 2×71 MiB (drafter snaps) + 17.6 MiB (QSA snap) + ~10 MiB
   (state) **D→H** with blocking waits — ≈ 35–60 ms per turn, which a short 32-token turn
   (~10 rounds) amortizes to **≈ 3–6 ms/round**, and plausibly 8–14 ms/round if the mapped-GTT
   `stage.read` memcpy runs slow. It is flat per turn, not per round: steady-state within-turn
   decode tok/s at 32k is *unaffected* by it. The minimal fix (F-A, one-line gate) removes ~half of
   it; F-B (deferred snap) removes the rest from the critical path without losing any resume.
2. **The 27 mismatches at 32k `spec-check --widths 0,3` are fully explained by the documented
   `qsa_sel` tie-order non-determinism** (`qsa_sel.comp:129-132,145-148` `atomicAdd(s_out)` emission
   inside the K-th threshold bin — exactly what `D-DET`/L-024 fixes). **`spec-check`'s width loop
   has no QSA frontier/reset bug** (verified exhaustively below). 300 is structurally 0 (the L-021b
   ≤2048 bypass makes both arms dense = bit-identical, gate-recorded `0.00e0`); 90k at 0 is the same
   code path with either (a) no tie-flip landing on a downstream top-1 near-tie in the step window,
   or (b) the cell run without `--qsa` (dense arm = bit-identical per the `ref/long` battery). There
   is no 32k-specific branch in `spec-check` that 90k does not also take.

---

## Task 1 — inventory: what actually fires per spec round / per token at 32k

### 1.1 Live per-round path (worker spec branch, `serve.rs:383-436`)

| Op | Site | GPU↔host traffic | Also in offline `spec-check`? |
|---|---|---|---|
| `spec_rows_cap(pos0)` | `serve.rs:400` → `engine.rs:3619` | none (host math; returns `usize::MAX` when `!kvarn()`) | yes (`main.rs:806`) |
| `reserve_or_park(pos0+w+2)` | `serve.rs:402` → `kv.rs:475` `reserve` | only on page grow (every 256 positions): 1 page-table write `set_pages` (`engine.rs:1576`, mapped, µs) | no (offline pre-registers all pages once, `main.rs:744`) — **amortized ≤ µs/round** |
| `spec_draft_round` | `serve.rs:781` → `engine.rs:3654/3708` | H2D: anchor row 12 KB + ctl/dtick writes; D2H: `dids` read `w×32×4` ≈ 384 B; submit + spin-wait ≤500 ms | yes (`main.rs:817`) |
| `run_cands_spec(spec=2)` | `serve.rs:785` → `engine.rs:2710` | D2H: `(w+1)×32×8 B` ≈ 1 KB cands; submit + spin-wait | yes (`main.rs:821`) |
| `spec_after_round` | `serve.rs:863` → `engine.rs:3573` | seal **only if `kvarn()`** — deployed recipe (`shell-cherry-inkling2.toml:31,41`, `tail=0`) is **not** KVarN → no seal, no `sealed.read` at all. `qsa_frontier.set` = host `Cell` (`engine.rs:700`), zero PCIe | yes (`main.rs:843`) |
| `job.out.send` per emitted token | `serve.rs:843,853` | none (mpsc) | no — host-µs; SSE flush lives in `sdk/serve`, outside `serve.rs` |
| loop re-checks (`spec.is_some`, `cands_ok`, `is_closed`, `try_recv`, `finish_done` no-op) | `serve.rs:323-341` | none | n/a — host-µs |

**Depth-scaled per-round host sync at 32k: zero.** `qsa_frontier`/`qsa_disarmed` are host `Cell`s
(`engine.rs:700-703`); `spec_flush_rewind`'s blocking submit+wait (`engine.rs:3495/3667`) runs only
on *tick* fallthroughs (after partial acceptance with a capped round, or `w==0`) — and with the
deployed non-KVarN recipe `spec_rows_cap` never caps, so it fires at most after a partially-accepted
round, whose rewind is normally consumed by the next draft (`engine.rs:3756-3770`), not per round.

### 1.2 Where the checkpoints really fire (all **per turn**)

* `serve.rs:649-656` — tick-path checkpoint block. `is_ck` = `turn_start`/`prev_turn_start` boundary
  or prompt end with `generated.is_empty()`. Fires **once per turn** (prompt-end) + once per embedded
  turn marker while prefilling. A spec job's prompt prefill runs through the tick path, so the
  prompt-end checkpoint *does* fire for spec jobs — then the decode `continue`s past this block every
  round.
* `serve.rs:894-901` (`finish_done`) — end-of-turn `drafter_snap` → `kv.set_dsnap_end`. Once per job.
* `kv.rs:500-571` (`checkpoint`) — `copy_state` D→H (`engine.rs:3875`, blocking `submit_rec`),
  `qsa_snapshot` (`kv.rs:248-267` → `engine.rs:2861` `qsa_save`, blocking), `drafter_snap`
  (`engine.rs:3832`, blocking DMA + mapped-read memcpy, `engine.rs:3849`).
* `kv.rs:687` (`detach_slot`) / `kv.rs:829` (`park`) — only under eviction pressure, not per round.

### 1.3 Sizes at pos ≈ 32,020 (deployed bundle: `--qsa --ram-kv`, intuit W3, non-KVarN recipe)

| Item | Bytes @32k | Time (measured copy rates 14.3–14.6 GB/s D2H, 13.3 GB/s H2D — `engine/LOG.md:650-652`) |
|---|---|---|
| `copy_state` (rings 40×`RING=1056` + conv 48×3×6656×4 ≈ 3.8 MiB, tail 0) | ≈ 8–12 MiB | ≈ 1–2 ms (detach measured "~6 ms", `serve.rs:1057` comment, upper bound) |
| `qsa_save` keys `8×⌊pos/4⌋×128×2` + tail `8×16×2304×4` (`engine.rs:2845-2853`, consts `qsa.rs:26-35`) | 16.4 + 1.2 = **17.6 MiB** | ≈ 1.3 ms + one host-arena `alloc`+GTT map (≈1–3 ms) |
| `drafter_snap` linear plane ≈ 2.1 KiB/token + rings ≈ 4 MiB (`engine.rs:3790-3809`, size comment `engine.rs:3813-3817`) | **≈ 71 MiB** (fits the 128 MiB `snap_max_bytes` default → snapshot **is** taken at 32k; ≥ ~60k positions it already returns `None` today) | ≈ 5 ms DMA + blocking `submit_rec` + **71 MiB mapped-read memcpy into `Rc<Vec<u8>>`** (`engine.rs:3849`) ≈ 5 ms best case, 15–25 ms if the GTT mapping reads uncached-slow |
| `drafter_restore` (next turn, resume only) | ≈ 71 MiB H2D | ≈ 5.4 ms (hot resume = 0, `serve.rs:354-362`) |

**Per fresh 32k spec turn:** prompt-end checkpoint (`copy_state`+`qsa_save`+`drafter_snap`)
+ `finish_done` `drafter_snap` ≈ **35–60 ms** wall (mid-band ≈ 25–35 ms with fast mapped reads,
upper ≈ 60–90 ms with slow ones). Over a 32-token turn (accept ~70 % ⇒ ~10 rounds): **≈ 3–6
(upper 8–14) ms/round amortized** — this is the only mechanism in the live path that reaches the
supervisor's quoted band, and only for *short* turns. Recorded repo numbers show **no steady
per-round gap**: live 32k W3 41.5–43.5 tok/s (`LOG.md:1861,1941`) vs offline `--qsa --ram-kv`
`spec-check` 27.5 ms/token = 36.4 tok/s — live is ≥ offline.

### 1.4 The fix (exact, minimal, gates-safe)

**F-A (land first, one line): stop riding the drafter snapshot on deep checkpoints.**
`kv.rs:534`:

```rust
// now:
let dsnap = if e.spec.map_or(false, |sp| sp.res == r && sp.dlen == pos) { e.drafter_snap(pos)? } else { None };
// fix: gate the checkpoint-carried snap by depth
const: ckpt_dsnap_max = env CHERRY_DSNAP_CKPT_MAX_TOKENS, default 8192
let dsnap = if pos <= ckpt_dsnap_max
    && e.spec.map_or(false, |sp| sp.res == r && sp.dlen == pos) { e.drafter_snap(pos)? } else { None };
```

* Saves the **entire prompt-end `drafter_snap`** (≈ 15–30 ms incl. memcpy) per deep turn.
* Deep (>8k) fork/takeover at that pos resumes **plain decode** (the `else if fresh`/none branch of
  `serve.rs:354-377`) — exactly today's behavior at >~60k positions, i.e. a threshold move, not a
  new failure class. Hot resume (`drafter_state()` hit, same conversation — the common multi-turn
  case) is untouched. End-of-turn `dsnap_end` (`serve.rs:897`) untouched → interleaved same-depth
  ≤8k resumes unaffected.
* **Gate-safety:** `spec-mt` A4 branches at A2's end-of-prompt checkpoint, pos ≈ 300+steps+suffix ≈
  ≤ 500 (`main.rs:1341-1351`); S11 fork ladder and all `e2e_stress` turns are shallow (< 2k);
  `state-check`/`park-check` call `kv.checkpoint` (`main.rs:391,417,447`, `park.rs:111`) but assert
  logits through **state** rollback/park moves — `Ckpt.dsnap` is a strictly optional rider
  (`kv.rs:445-453` `fork`, `detach_slot` move `kv.rs:736-747`). All green at 8192.
* Do **NOT** gate `qsa_snapshot` the same way: on `--ram-kv` a disarmed sequence's next batch fails
  the arm check (`engine.rs:2780`), the dense fallback is refused by `segment_cb`, and the job dies
  — 17.6 MiB ≈ 1.3 ms stays.

**F-B (step 2, lossless): take the end-of-turn snap off the critical path.** Split
`drafter_snap` (`engine.rs:3832`): issue the region copies into a dedicated arena stage and record
the fence **without** `submit_rec`'s blocking wait; do the `stage.read::<u8>` memcpy at the start of
the next worker iteration (or before the stage is reused — track `pending_dsnap: Option<(seq, fence,
stage, pos)>` in the worker). The DMA + memcpy then overlap the next request's GPU-bound prefill.
Saves the remaining ≈ 15–30 ms/turn wall (and, if the supervisor's slow-mapped-read hypothesis is
right, up to ~25 ms of it at 32k). Risk: staging-buffer ownership state machine — one `Rc<Slice>`
per pending snap instead of the shared `dsnap_stage` (`engine.rs:3820`).

**F-C (free):** hoist the three `std::env::var("CHERRY_DBG_TOP2")` scans
(`serve.rs:749,752,826`) into `OnceLock`s — µs-level, but they sit in the per-round/per-token path.

**Explicitly rejected:** coarse-interval (256–512 token) checkpoints *into the spec path* — each
checkpoint at 32k is ~20 ms of D→H; adding them creates the very tax this plan is trying to remove.
The current tick-only cadence (turn-start + prompt-end, `serve.rs:649-656`) is already minimal.

**Estimated savings @32k (F-A alone, deploy bundle):** −15…−30 ms per turn ≈ **−1.5…−3 ms/round**
(32-tok turn), −0.5…−3 ms/round wall at 300/90k cells (snap is flat-ish in depth until the 128 MiB
cap drops it at ~60k, where it's already zero). F-A+F-B: −35…−60 ms/turn ≈ **−3.5…−6
(upper 8–14) ms/round** on short deep turns; within-turn steady-state fwd/round unchanged — it was
never round-carrying (verified inventory 1.1).

**Verification (owner with GPU):** `spec-mt g2/deep131072 --steps 64 --width 3 --draft intuit`
6/6; `state-check` 8/8; `park-check --ctx 2048,16384` 12/12; `e2e_stress.py --l021` 64/64; live cell
`"word "*32000` + 32 tok with `CHERRY_SERVE_TIME=1`, before/after `tick-to-fwd − fwd` per round;
`e2e_stress.py --only 11` (S11 fork/detach under QSA).

**Falsification clause for the 13–14 ms/round claim:** if a **long** (≥ 256 generated tokens) live
32k turn still shows a 13–14 ms per-round `tick-to-fwd − fwd` gap after F-A, it cannot come from
serve.rs state traffic (inventory 1.1 is exhaustive for the spec branch). Next suspects, in order:
(1) `sdk/serve` SSE write/flush per token (outside `serve.rs`; A/B by driving `spec_mt_scenario`
`main.rs:1284` which uses the same worker without HTTP); (2) `--ram-kv` gather session variance vs
the offline measurement conditions; (3) multi-active scheduler interference (solo gate assumes
`active.len()==1`).

---

## Task 2 — 32k `spec-check` (27 mismatches at `--widths 0,3`) cause check

### 2.1 The tie-break mechanism (what `D-DET`/L-024 fixes)

`qsa_sel.comp`: pass 3 emits strictly-above-threshold blocks via `atomicAdd(s_out)`
(`129-132`), pass 4 fills the remaining slots of the K-th 16-bit threshold bin also via
`atomicAdd(s_out)` (`145-148`) — **which tied blocks land in `sel[]`, and in which slot, is
launch-order dependent**. `attn_qsa` then gathers a slightly different key set per visit. Documented
as the recorded deviation in `LOG.md` L-021c (run-to-run |dlogit| 0.396/0.596/0.693 at 2040/2060
with **0** token mismatches) and kernel-kb `2026-11-28_qsa-depth-tail-exp-nan-fix_attempt01.md`
("comes from atomic-order tie selection inside the K-th threshold bin and predates the hotfix… a fix
requires a deterministic tie-break in `qsa_sel` and a full quality/acceptance sweep"). It is the
**only** nondeterministic operation on the W=0 vs W=3 decode path at depth > 2048.

### 2.2 Why 300 is 0, and why the width loop is innocent

* **300 ⇒ structurally 0:** the L-021b short bypass (`engine.rs:2886-2891`, `short_dense = max_pos ≤
  4*kblk = 2048`) forces dense `attn3` on both arms below 2048 — `qsa_sel` never runs. Recorded gate
  `0 mismatches, 0.00e0` (`LOG.md:1925`).
* **Width loop (`main.rs:745-753`) has no frontier/reset bug — audited per state class:**
  - QSA stream: `reset_res(0)` (`engine.rs:1581-1590`) sets `frontier=0` **and re-arms**;
    `qsa_sel` only ever reads blocks `< nblk_g = frontier/4` (`qsa_sel.comp:44`), stale ghost keys
    beyond the frontier are overwritten by the re-prefill's `qsa_k` appends. No hole, no stale read.
  - conv/rings/tail/`sealed`/sparse-meta: `reset_res` zero-fills and zeroes `sealed`
    (`engine.rs:1591-1615`).
  - Pool pages: identical tokens re-prefilled in the same 512-row chunks → identical writes; with
    the deployed non-KVarN recipe no seal tiles exist at all; under a KVarN recipe tiles are
    re-sealed deterministically from the identical bf16 rows.
  - `spec_attach(0,0,w,0,None)` fresh `Spec` per width; `spec_off` flushes rewinds
    (`engine.rs:3512`).
  - Decode-round parity: live and offline issue identical `spec_draft_round`→`run_cands_spec(2)`→
    accept→`spec_after_round` sequences (`main.rs:817-843` vs `serve.rs:780-871`).
* **The mismatch criterion** (`main.rs:849-866`) counts only *token* differences (or non-finite
  top-1) and reports max |dlogit| without gating on it — so a tie flip counts only when it also
  flips a downstream argmax.

### 2.3 Verdict for 32k = 27, 90k = 0

Yes — **purely `qsa_sel` tie-order**, *provided the 32k cell ran with the QSA chain armed* (armed
batch, `max_pos > 2048`), which the 32k cell of `AUX_PROF spec-check g2/deep32768 --prompt 32000
--widths 0,3` (kernel-kb `qsa-spec2-short-bypass` verifier) does. There is no 32k-specific
`spec-check` branch: the only depth-sensitive branches (≤2048 bypass; KVarN seal grid, both arms
identically) treat 32k and 90k the same. The 0 at 90k is one of two consistent outcomes, not
evidence of a 32k bug:
(a) with `--qsa`: tie flips happened not to hit downstream near-ties within that run's step window
    (the recorded 2040/2060 cells prove nonzero drift + zero mismatches is routine, and the drift is
    explicitly "varies run to run"); or
(b) without `--qsa` (VRAM pool): both arms dense `attn3` ⇒ bit-identical (the `ref/long` battery:
    "0 mismatches, max |dlogit| 0.00e0 everywhere", `LOG.md:1771,1840`).
Repeat the 32k cell 3–5× and a bug-free tie mechanism will show a *varying* mismatch count
(the 27 is one draw); a stable count across runs would instead point at the rejected-class sel
sharing (fixed wrong-row gather, |dlogit| ~9) — check the first-mismatch dlogit magnitude:
tie flips produce 1e-1..1e0, never ~9.

### 2.4 What D-DET must cover (L-024 acceptance note)

* Deterministic pass-3/pass-4 emission order in `qsa_sel.comp` (block-index-ordered fill:
  exclusive-scan of the below-threshold survivors, or per-slot `atomicMin` placement) so `sel[]` is
  a pure function of the score row.
* It changes the selection *set*, so it needs its own oracle/acceptance sweep (recorded requirement,
  `LOG.md` L-021c Step 2 + kernel-kb "When not to apply").
* Gates beyond the usual battery: make `spec-check --prompt 2040/2060/32000/90000 --widths 0,3`
  report **max |dlogit| 0.00e0** at all depths (turn the currently-tolerated drift column into a
  gate), and run **`park-check` with QSA forced on** — its control fails today (0.0007–0.13 drift
  with *no* state move, `LOG.md` L-021c) purely from this mechanism; D-DET must flip it green
  instead of the current "passes 12/12 with QSA unset" carve-out.

---

## Files/symbols the fix touches (owner's executor, GPU holder)

| File | Site | Change |
|---|---|---|
| `engine/src/kv.rs` | `checkpoint` 534 | F-A depth gate on `Ckpt.dsnap` (new env `CHERRY_DSNAP_CKPT_MAX_TOKENS`, default 8192) |
| `engine/src/engine.rs` | `drafter_snap` 3832-3851 | F-B split issue/finish (pending-fence variant), or leave F-A-only |
| `src/serve.rs` | 749,752,826 | F-C `OnceLock` env hoists; F-B worker `pending_dsnap` drain at loop top |
| `engine/LOG.md`, kernel-kb | new L-02x entry | measured before/after `tick-to-fwd` per round at 32k |

No change needed to: `run_cb`/arm logic, `seal_*`, `qsa_snapshot`/`qsa_save`, `finish_done` resume
semantics, `spec-check`/`spec-mt` drivers, `serve.rs` scheduler, or the deployed recipe/config.
