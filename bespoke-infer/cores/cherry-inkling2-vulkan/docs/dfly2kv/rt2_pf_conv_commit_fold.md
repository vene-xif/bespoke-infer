# RT2 — Spec Red-Team Pass 2: `CHERRY_PF_CONV_FOLD`

Scope: `spec_pf_conv_commit_fold.md` vs `cherry-inkling2-vulkan/{engine/shaders/conv.comp,engine/shaders/conv_kv_fused.comp,engine/src/engine.rs,engine/src/selftest.rs}` (+ `gpu.rs`, `dspark.rs`, `conv_rewind.comp`, kernel-kb). Read-only audit; no repo files changed.

**Verdict: NO-GO as written.** The double-buffer generation flip is incompatible with the repo's CB replay model. This is a correctness blocker, not a tuning detail. A replay-stable redesign plus the listed fixes/fixtures would make it eligible for CONDITIONAL-GO; the ROI math also does not support the claimed -10..-15 ms.

---

## 1. Replay / state — CRITICAL (the flagged hazard is real)

Facts:

- `Rec::dispatch` copies push bytes into the command buffer with `cmd_push_constants` (`gpu.rs:903-908`). A cached CB is submitted verbatim (`engine.rs:5797-5804`, `run_cb` `6366-6369`). There is no mechanism to update `state`/`statew` at replay time.
- Today `conv_state(v)` is a pure function of the buffer address (`engine.rs:3477-3479`). The spec changes it to `base + conv_gen*total`, and flips `conv_gen` once per pass (§3/§5). The CB cache key (`engine.rs:5789-5791`) has **no generation field**; `dcache` is keyed `(usize,u8)` (`engine.rs:7597,7684,7768`).
- Chunked prefill replays the same key repeatedly: `main.rs:371-381` feeds `toks[..].chunks(chunk)` through `run()`, which calls `segment_cb()` each chunk.

Simulation of the proposed design for two identical chunks:

1. Pass 1 records CB_A with `state=gen0`, `statew=gen1`; flip → `g=1`.
2. Pass 2 replays CB_A. Its pushes are still `state=gen0`, `statew=gen1`. If `fold_used_this_pass` is only set on the record path (spec §5), the host does **not** flip: pass 2 reads pre-pass-1 history and overwrites gen1 with the same commit. If the flag is made replay-aware and the host flips, the sequence is CB_A, CB_B, CB_A, ... with CB_A always reading gen0 — after pass 2 gen0 still holds pass-1 history, so every odd replay is stale. Either way, conv history stops advancing from chunk 2 onward. Outputs are wrong for all later chunks of any repeated shape.
3. Non-folded CBs embed the same moving `state` pointer. A decode or spec-2 CB recorded at `g=0` and replayed after a flip reads/writes gen0 while all current readers use gen1. `spec != 2` gates the *fold*, not the *generation*.
4. `fold_used_this_pass` is set only in the recording branch (§5), so a replayed folded CB does not flip at all; conversely, `arms_for` bit 29 would be set for `pf_visit(k)` with `n<=64` (mode 2, no fold dispatch), so a plain flip would happen with no state written. Both directions are broken.
5. Spec flips "at end of `record_into`", i.e. before `gpu::submit`/fence wait. Host state then describes a pass the GPU has not executed yet. Flip must be after `gpu::wait` in `run_cb` if the flip design is kept.

Additionally: kernel-kb `deadends.md:77` already records this exact rule — *"recorded decode CBs replay with FROZEN pushes … every per-visit value must ride the tick block or a per-replay-key pipe spec constant"*. The spec violates it.

## 2. `conv_hist` / rewind / multi-slot / decode / spec==2 / deferred conv

- `dspark.rs:604` pushes raw `c.conv.addr` into `conv_rewind.comp`. With the spec's gen base inside `conv_state(v)` only, rewind always restores **gen0**. After a fold flip, spec-2 verify reads gen1 but is rolled back in gen0 → rewind silently stops working. The rewind push is itself frozen in replayed CBs (`record_into:5826-5829`, spec-2 body near `6197`).
- `conv_hist` (`engine.rs:3482-3488`) captures `past()` from the current read generation and mode 2 commits in place; that part is internally consistent, but the rewind target mismatch above breaks the pair.
- State snapshot/restore/reset bypass `conv_state`: `snap_regions` `engine.rs:8048`, `save_short_snap` `8164`, `restore_short_snap` `8206`, `reset_res` `3889` all use `c.conv.off` (gen0 base). At `g=1` they snapshot/restore/clear stale state. Multi-slot sessions (`v.conv` = layer 0..47, `seq` = resident slot from tick) mean this corrupts every resident slot, not just the one being prefilled.
- Decode paths use mode 2 / `mix_a_conv` (`engine.rs:3497-3547`, `mixes`) and write `state` in place. They are correctly excluded from folding by `pf_visit`, but are **not** excluded from the global generation flip, so their CB replay becomes wrong as shown in §1.
- Deferred `PendingConv` (`engine.rs:5175-5189`) is mode 2 only; no fold there. Fine, but any arm bit that triggers a flip without a folded dispatch is still wrong.
- `arms_for` bit 29 predicate (`pf_visit && spec != 2 && pf_conv_fold()`) differs from `pf_conv_fold_active` (`!emu && !prof`). Under emu/prof the bit is set with no fold dispatch. `pf_visit` can be true at `n<=64` via `multi`, where `conv()`/`conv_kv_fused_mode` use mode 2 (`engine.rs:4212`, `5473-5477`) — again bit set, no fold. Gate must be a single shared predicate.
- K/V fused fold requires a **call-site** change at `engine.rs:4212-4222` (`modes = [0,1]` or `[2]`). The spec describes folding "inside `conv_kv_fused_mode`" but never states how `visit` stops recording the mode-1 call. If it does not, two dispatches remain and `statew` is unused.

## 3. VRAM cost

- Current allocation: `engine.rs:2167` = `48 * nres * 3 * 6656 * 4` B = 30,671,104 B = **29.25 MiB** at `nres=8`. Doubling = 58.5 MiB, delta **+29.25 MiB**. Spec's "~61 MiB" is decimal MB, not MiB.
- `scratch.allocated` feeds `ours0` (`engine.rs:2241`) and the KV-pool fit (`2232-2346`): the pool loses ~7 pages at k8v8 (4.37 MiB/page) / ~9 at k6v6 (3.33 MiB/page), and the drafter's budget loses the same. KB `hardware/gfx1030/vram_and_desktop_budget.md:16-19` shows the card already sits at 15,727-15,788 MiB used with only ~580-640 MiB free; the owner's ≥768 MiB reserve policy is already tight. `state_bytes()` (`engine.rs:7939`) must double or checkpoint budgeting under-reports.
- gfx1030/RADV is fine for the ABI: 120/152 B < 256 B push limit; `scalar` layout with 64-bit members is already used throughout; `constant_id=1` is free in both shaders (only `RUNGRID` at id 0; `Gpu::pipe` maps spec vector index → id, `gpu.rs:422-451`).

## 4. ABI / replay bit

- Push order is positional. `conv.comp`: `x,y,w,dyn,state,tick,C,coff,sstride,ld,ldd,hd,mode,norm,dn,rw,flags,k,hist` = 112 B. Inserting `statew` after `state` gives 120 B; engine `conv_mode` (`5522-5543`) and selftest `conv_commit_check` (`8703-8708`) must insert `.p(statew)` at the same position and change their asserts.
- `conv_kv_fused.comp`: 11×u64 + 8×u32 + 2×f32 + 2×u32 + 2×f32 = 144 B → 152 B after `statew`; engine `5567-5594` and selftest `conv_kv_rope_check` (`8610-8617`) must do the same.
- `FOLD` must be `constant_id=1` and every pipe fetch in both helpers must pass `&[rungrid, fold]`; a 1-word spec silently uses `FOLD=0` default.
- Bit 29 is genuinely free (no `1<<29` user). But because gen parity is absent from the key, bit 29 does not protect against the replay hazard; only a `FOLD` toggle flip, which is boot-frozen anyway.
- ROI/deadend check: kernel-kb `deadends.md:95` records `conv_pf_fused` (one run-grid mode0/1 conv dispatch) as **bitwise exact but +200 ms @ 4096 tok**, deleted. This fold avoids that design's "one WG per run serializes the 256-channel walk" by keeping mode-0's `grid.y=n`, but it must still be A/B measured (`AUX_NO_REPLAY=1` for in-process sweeps, per `deadends.md:52`; spec's paired fresh-process bench is correct). Dispatch math: 3 conv sites per visit (K/V fused + post-attn + post-FFN), so **3** mode-1 dispatches removed per visit, 48 visits/pass, ~1152 removed over 8×512-token chunks — not "~6/visit × 384 = ~2300". The "18k idle WGs" applies only with `CHERRY_CONV_RUNGRID=0`; default is 1 (`engine.rs:126`), where mode-1 `gy=nrun<=64`. The projected -10..-15 ms is unsupported; budget accordingly.

## 5. Selftest non-vacuity

Current gate `conv_commit_check` (`selftest.rs:8656-8731`) compares mode-1 grid variants using one state buffer; it cannot test a read-old/write-new fold.

Required for `conv_pf_fold` to be non-vacuous:

1. Register the filter at `selftest.rs:1980` (`filter.is_empty() || filter == "conv_pf_fold"`), and update both push layouts/asserts above (112→120, 144→152).
2. Use separate `st_read` and `st_write` buffers. Assert `y`, `st_write` vs reference mode-0+mode-1 state, **and** `st_read == state0` (proves no in-place read-generation write).
3. Poison `st_write` with a pattern distinct from both `state0` and the expected commit; a missing/short commit must leave detectable differences. `short_ok` must be measured on **state**, not y; use a layout with ≥2 runs so dropping the last grid row skips a real commit. Cover `ns<3` wrap commits (`past()` path) and `ns>=3`.
4. Coverage as written is vacuous for the engine path: `n∈{1,2,3,4,5,64}` and `n=5,12` multi-run, `n∈{1,4,64}` fused all take mode 2 (`CTL_GROUP_ROWS=64`, `engine.rs:1538`). Add `n∈{65,128,1024,2048}` (single- and multi-run) for both plain and fused shaders. Also test `FOLD=0` mode 2 with `hist` to confirm spec-2/hist is unchanged.
5. An engine-level replay regression is mandatory: run two or three identical >64-row chunks with fold on (forces CB reuse) and compare final logits **and** `save_short_snap` state against fold-off baseline; add an interleaved spec-2 verify/rewind round. A shader-only fixture cannot catch §1, which is the central defect.

---

## Exact fixes (all must land before re-review)

**R1 — make the state identity replay-stable.** Preferred (smallest correctness surface):

- Allocate 2 generations but keep `conv_state(v)` at the original gen0 base; never flip a global generation used in pushes.
- Folded mode 0 pushes `statew = gen1_base`; gen1 is scratch.
- In `record_into`, for a CB that contains any folded dispatch: record `copy(gen0→gen1)` before the first folded dispatch and `copy(gen1→gen0)` after the last, both before `rec.host_barrier()` (`gpu.rs:977-994`). Use `c.conv.sub(...)` views. Whole-buffer copies are required because tick-run membership is dynamic at replay; cost ≈120 MiB traffic/pass (~0.24 ms at the KB's 514.6 GB/s) — include in A/B.
- Delete `conv_gen`, `conv_gen_flip`, the `fold_used` flip logic, and any generation in the key. Bit 29 remains just the dispatch-set identity. Zero both generations in `reset_res` (`engine.rs:3887-3890`) for hygiene.

Alternative (only if the copy traffic is measured as a regression): keep the flip but (a) add generation parity to **both** `segment_cb` and `dcache` keys, (b) store `fold_used` in `Rec` so replayed CBs flip after `gpu::wait` in `run_cb`, (c) make bit 29 and the active predicate the same function including `k.n > CTL_GROUP_ROWS`, `!emu`, `!prof`, `!skip("conv")`, and (d) update *every* direct conv-state user: `dspark.rs:604`, `engine.rs:3889`, `8048`, `8164`, `8206`, `7939`, `2400`. This is strictly more invasive and must include the engine-level replay test.

**R2 — wire the K/V call site.** `engine.rs:4212-4222` must build `modes = &[0]` when fold is active, with `FOLD=1`, `statew=gen1`, and no mode-1 call; otherwise the saved dispatch is not saved and mode-1 still writes the read generation.

**R3 — ABI.** Insert `statew` immediately after `state` in both shaders, both engine push builders (`5522-5543`, `5567-5594`), and both selftest builders (`8703-8708`, `8610-8617`); asserts 112→120 and 144→152; all pipe fetches of both shaders use `&[rungrid, fold]`.

**R4 — budget/memory.** Double `state_bytes()` (`7939`), verify the load log still honours `CHERRY_RESERVE_MIB` ≥768 and check `mem_info_vram_used`; expect ~7-9 fewer KV pages.

**R5 — fixtures.** Implement §5 items 1-5, especially the engine-level replay and spec-2 rewind tests.

**R6 — gates/acceptance.** Single shared fold predicate (`pf_visit && spec != 2 && n > CTL_GROUP_ROWS && !emu && !prof && !skip("conv") && pf_conv_fold()`) in both `arms_for` and dispatch; default 0; then `cargo build --release`, `selftest --filter conv_pf_fold`, full selftest, spec-check widths 0..7, `spec-mt`, `RADV_DEBUG=shaderstats`, paired fresh-process A/B with corrected dispatch-count ROI, and verify unchanged `spec==2` output/rewind.

No implementation work was performed; this is a read-only red-team report.
