# CHERRY_SPEC_B4 correctness fix — copy-paste implementation plan

Read-only plan. Do **not** edit repo files or run GPU binaries while deepseek owns the regression gate / main push. All `file:line` anchors are the working tree as read 2026-12-02 (`src/serve.rs` 1692 lines, `engine/src/engine.rs` 9156 lines). Re-read before applying; line numbers shift after each patch.

## Scope and invariants

Fix the three confirmed bugs, nothing else. `CHERRY_SPEC_B4=1` is DFly2-KV-only for B=4 (`engine/src/engine.rs:7554-7556`: `spec_batch()` returns 4 only for `DraftKind::Dfly2Kv`); DFlash-2 IQ4_NL-dyn-lite stays on the solo path and must remain byte-identical. Keep every existing solo/DFlash-2 path untouched.

Invariants to restore:

1. `conv_rewind.comp:34` reads `hist[(seq, keep + tap)]`, `tap=0..2`, from `conv.comp:157-161`'s **per-run** 11-row history (`hist row 3+j` = verify row `j`, `j <= w <= 7`). Therefore `keep = accepted + 1` and `keep + 2 <= 10`. `row0 ∈ {0,8,16,24}` is a combined verify-batch offset and is valid **only** for `frow` (taps/sel are absolute verify rows), never for `keep`.
2. A pending partial-round rewind must be flushed **before** the next plain tick. `engine.rs:4390-4406` runs conv mode 2 for any `n <= CTL_GROUP_ROWS` (decode ticks included), and `conv.comp:157-161` then overwrites the only `conv_hist` the rewind would read. The poisoned taps also commit that tick's K/V row.
3. Every batched slot's draft must start from **its own** tap plane-3 row (`dfly2kv_mtp.comp:25-26`, `dfly2kv_attn.comp:139`) and its own QSA `sel` row. Those buffers are written at rows `0..n-1` **per microbatch** (`engine.rs:6276`, `engine.rs:6378`, `engine/src/qsa.rs:59-67,174`), so a slot whose last row is in an earlier microbatch has been overwritten before `spec_draft_for` (`serve.rs:1244` → `engine.rs:8159,8173,8106`).

## Patch 1 — R1: `keep` must be per-run (`src/serve.rs:1188-1204`)

Insert helpers before `struct BRd` at `src/serve.rs:1110-1113`:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct B4RowState { frow: usize, rewind: bool, keep: usize }

/// `frow` indexes absolute verify/tap rows; `keep` indexes the per-run 11-row conv history
/// written by conv.comp mode 2 (`engine/shaders/conv.comp:157-161`). Never mix them.
fn b4_verify_state(row0: usize, accepted: usize, w: usize) -> B4RowState {
    debug_assert!(row0 <= 24 && row0 % 8 == 0, "row0 must be a 0/8/16/24 slot offset");
    debug_assert!(accepted <= w && w < crate::dspark::DBLOCK);
    B4RowState { frow: row0 + accepted, rewind: accepted + 1 < w + 1, keep: accepted + 1 }
}

/// A committed plain tick is valid only for the slot whose last row is in the FINAL microbatch:
/// earlier microbatches overwrite d.taps rows 0..n-1 and QSA sel rows 0..n-1.
fn b4_plain_frow(last: Option<(usize /*mb*/, usize /*row*/)>, final_mb: usize) -> Option<usize> {
    last.and_then(|(m, r)| (m == final_mb).then_some(r))
}
```

(`crate::dspark::DBLOCK` is already imported at `src/serve.rs:9`; `DBLOCK - 1` is the max `w`. Simplify the second `debug_assert!` to `w < crate::dspark::DBLOCK` if preferred.)

Replace `src/serve.rs:1191-1196`:

```rust
        if let Some(sp) = a.spec_state.as_mut() {
            let st = b4_verify_state(row0, accepted, w);
            sp.frow = st.frow;                 // absolute verify row: correct here
            sp.dlen = pos0 + accepted + 1;
            sp.rewind = st.rewind;
            sp.keep = st.keep;                 // per-run conv_hist row: accepted + 1, NOT row0 + accepted + 1
        }
```

Leave `src/serve.rs:1197-1203` (Engine mirror) exactly as-is: it sets `rewind=false` and uses `row0+accepted` only for `frow`, which is correct for a verify row. Leave the solo path `engine/src/engine.rs:7774-7788` (`spec_after_round`: `keep = accepted + 1`) untouched — it is the reference implementation of this invariant. The corrected `sp.keep` now flows automatically to `detach_batched` (`serve.rs:481`) and `finish_done` (`serve.rs:1359`).

## Patch 2 — B2: flush every batched slot before a plain tick (`src/serve.rs:747-752`, `engine/src/engine.rs:7605-7638,8052-8059`)

Add next to `detach_batched` (`src/serve.rs:476-488`):

```rust
/// Flush a pending partial-round conv rewind for every batched slot. Engine.spec mirrors only
/// one slot and spec_round_commit:1201 clears its rewind, so spec_flush_rewind() alone cannot
/// see these. Must run BEFORE a spec=1 tick rewrites conv_hist (engine.rs:4390) and commits K/V.
fn flush_batched_rewinds(e: &mut Engine, active: &mut [Active]) {
    if e.spec_batch() < 2 { return; }
    let pending: Vec<(usize, usize)> = active.iter()
        .filter_map(|a| a.spec_state.as_ref().filter(|sp| sp.rewind).map(|sp| (sp.res, sp.keep)))
        .collect();
    for (res, keep) in pending {
        if let Err(err) = e.spec_flush_rewind_for(res, keep) {
            eprintln!("[serve] batched spec pre-tick rewind flush failed: {err:#}");
        }
    }
    for a in active.iter_mut() {
        if let Some(sp) = a.spec_state.as_mut() { sp.rewind = false; }
    }
}
```

Replace `src/serve.rs:750-752`:

```rust
        if e.borrow().spec.is_some() {
            e.borrow_mut().spec_flush_rewind()?;   // solo / primary mirror (DFlash-2 path unchanged)
        }
        flush_batched_rewinds(&mut e.borrow_mut(), &mut active);
```

Why the ordering matters: `spec_rewind_flush` (`engine.rs:8025-8049`) submits+waits `d.record_rewind` with `ctl[3]=1`, `ctl[4]=keep`, `ctl[SPEC_SLOT]=res`; `spec_flush_rewind_for` (`engine.rs:8054-8059`) then clears `ctl[3]`. `conv_rewind.comp:34-35` restores `hist[(seq, keep+tap)]` into the owning slot only. Calling this at `serve.rs:750` (before work planning at 754, `write_tick` at `engine.rs:6605`, and the conv dispatch at `engine.rs:4390`) is the only point where the history is still the verify round's. The later `detach_batched`/`finish_done` flushes stay as a second line of defence (now with the corrected `keep`).

Also call `flush_batched_rewinds` in the `spec_pass == 0` fallback block (`src/serve.rs:897-902`) **before** `spec_off`, and clear batched fields there:

```rust
        if e.borrow().spec.is_some() && spec_pass == 0 {
            flush_batched_rewinds(&mut e.borrow_mut(), &mut active);
            e.borrow_mut().spec_off()?;
            for a in active.iter_mut() {
                a.spec = false;
                a.spec_batched = false;
                a.spec_state = None;
            }
        }
```

`spec_off` (`engine.rs:7642-7649`) only flushes `self.spec` (primary mirror), so it cannot substitute for the loop above.

## Patch 3 — R3: per-slot `frow` + tap/sel residency guard (`src/serve.rs:755-764,769-799,857-905,950-966`; `engine/src/engine.rs:7761-7769`)

### 3a. Track each slot's rows and its last row in its microbatch

At `src/serve.rs:757-764`:

```rust
        let mut works: Vec<Work> = vec![];
        let mut rows_by_act = vec![0usize; active.len()];
        let mut rows = 0usize;
        for (i, a) in active.iter().enumerate() {
            if let Some(t) = a.pending {
                works.push(Work { act: i, pos: kv.seq(a.seq).tokens.len(), toks: vec![t], want: true });
                rows_by_act[i] += 1;
                rows += 1;
            }
        }
```

In the prefill loop at `src/serve.rs:791-794`, add `rows_by_act[i] += n;` immediately after `works.push(Work { ... })`.

At `src/serve.rs:856-885`, add the per-slot last-row map and enumerate microbatches:

```rust
        let mbs: Vec<Vec<usize>> = mbs.into_iter().filter(|v| !v.is_empty()).collect();
        let mut last_row: Vec<Option<(usize, usize)>> = vec![None; active.len()]; // (microbatch, row index)
        let mut batches = vec![];
        let mut outs_map: Vec<Vec<usize>> = vec![];
        for (mi, mb) in mbs.iter().enumerate() {
            let mut b = Batch::default();
            let mut om = vec![];
            for &wi in mb {
                let w = &works[wi];
                ... unchanged rows / img_rows / b.rows.push ...
                last_row[w.act] = Some((mi, b.rows.len() - 1));
                if w.want { b.outs.push(b.rows.len() - 1); om.push(wi); }
            }
            ...
        }
```

### 3b. Residency guard before the forward (multi-microbatch fallback)

Change `src/serve.rs:896` from `let spec_pass = ...` to `let mut spec_pass = ...` and insert immediately after it, **before** the `spec_pass == 0` block at 897:

```rust
        // Phase 3: exact per-slot frow. A slot whose last committed row is in an earlier
        // microbatch has had its d.taps plane-3 row and QSA sel row overwritten by a later
        // microbatch (engine.rs:6276/6378, qsa.rs:59-67/174); no draft may read it.
        let mut slot_frow: Vec<Option<usize>> = vec![None; active.len()];
        if spec_pass == 1 && e.borrow().spec_batch() >= 2 {
            let final_mb = batches.len().saturating_sub(1);
            let stale = active.iter().enumerate().any(|(i, a)| {
                a.spec_batched && a.spec && rows_by_act[i] > 0
                    && last_row[i].is_some_and(|(m, _)| m != final_mb)
            });
            if stale {
                // Correctness first: plain spec=0 tick; reattach next tick via serve.rs:567-604.
                spec_pass = 0;
            } else {
                for i in 0..active.len() {
                    if active[i].spec_batched && active[i].spec && rows_by_act[i] > 0 {
                        slot_frow[i] = b4_plain_frow(last_row[i], final_mb);
                    }
                }
            }
        }
```

The existing `spec_pass == 0` block (patched in §2) then flushes, `spec_off`s and clears the batched fields. Gate C's plain ticks are 4 one-token decode rows in one microbatch (`serve.rs:835-856`), so `stale == false` and no fallback is taken. This is the exact guard for the multi-microbatch case; do **not** stage taps/sel into new buffers in this fix.
Also gate the solo-only debug assertion at `src/serve.rs:903-905`:

```rust
        if spec_pass == 1 && e.borrow().spec_batch() < 2 {
            debug_assert!(batches.iter().all(|b| b.rows.iter().all(|r| Some(r.0) == kv.seq(active[works[0].act].seq).res)));
        }
```

A batched plain tick deliberately contains one row per resident slot (different `res`), so the old
assert would fire in any debug build even though the path is correct.

### 3c. Replace the global stamping after the tick

Replace `src/serve.rs:950-966`:

```rust
        if spec_pass == 1 {
            let nrows: usize = batches.iter().map(|b| b.rows.len()).sum();
            if e.borrow().spec_batch() >= 2 {
                // Each slot owns its own tap/sel row; idle slots are left untouched.
                for (i, a) in active.iter_mut().enumerate() {
                    if !a.spec_batched || !a.spec || rows_by_act[i] == 0 { continue; }
                    if let (Some(sp), Some(frow)) = (a.spec_state.as_mut(), slot_frow[i]) {
                        sp.frow = frow;
                        sp.dlen += rows_by_act[i];
                    }
                }
                // Mirror length only (same dlen/ddlen accounting as today); its frow is NOT a
                // draft source in batched mode, so do not stamp last_rows-1 onto it either.
                e.borrow_mut().spec_note_pass_dlen(nrows);
            } else {
                let last_rows = batches.last().map_or(nrows, |b| b.rows.len());
                e.borrow_mut().spec_note_pass_batch(nrows, last_rows); // solo / DFlash-2 unchanged
            }
        }
```

Add one engine method next to `spec_note_pass_batch` (`engine/src/engine.rs:7761-7769`). Leave the old
method's body byte-identical; it is now called only on the solo / DFlash-2 branch:

```rust
    /// Phase 3: advance the mirror's committed length without inventing a tap row. Used by the
    /// batched branch only; batched slots' frow is written in serve.rs::spec_round_commit and the
    /// plain-tick block above, then passed explicitly through spec_draft_for -> write_draft_ctl
    /// (engine.rs:8159,8173,8106). Keeps the existing dlen/ddlen accounting (including hot reattach).
    pub fn spec_note_pass_dlen(&mut self, total_rows: usize) {
        if let Some(sp) = &mut self.spec {
            sp.dlen += total_rows;
            self.ddlen = sp.dlen;
        }
    }
```

Effect: `engine/src/engine.rs:7765` (`sp.frow = last_rows - 1`) is no longer reached on any batched
tick; it remains reachable only in solo mode with one resident sequence, which is its original
contract. `dfly2kv_mtp.comp:25-26` and `dfly2kv_attn.comp:139` will read `d.taps[3][frow]` /
`sel[frow]` of the slot that actually committed the row.

## Patch 4 — CPU regression test (`src/serve.rs`, bottom; `#[cfg(test)] mod spec_b4_tests`)

```rust
#[cfg(test)]
mod spec_b4_tests {
    use super::{b4_plain_frow, b4_verify_state};

    /// Partial round -> pre-tick flush at every combined-batch slot offset. The old
    /// `sp.keep = row0 + accepted + 1` fails row0=8/16/24 with an OOB conv_rewind history read.
    #[test]
    fn partial_round_keep_is_per_run_not_verify_row_offset() {
        for row0 in [0usize, 8, 16, 24] {
            for w in [1usize, 3, 7] {
                for accepted in 0..w { // partial only; full rounds do not rewind
                    let st = b4_verify_state(row0, accepted, w);
                    assert_eq!(st.frow, row0 + accepted, "frow must stay an absolute verify row");
                    assert_eq!(st.keep, accepted + 1, "row0 {row0} leaked into conv keep");
                    assert!(st.rewind, "partial round must leave a pending rewind");
                    assert!(st.keep + 2 <= 10, "conv_rewind.comp:34 would read OOB");
                    // The pre-tick flush consumes exactly this keep, before conv mode 2.
                    assert_eq!(st.keep, accepted + 1);
                }
                let full = b4_verify_state(row0, w, w);
                assert!(!full.rewind);
                assert_eq!(full.keep, w + 1);
                assert!(full.keep + 2 <= 10);
            }
        }
    }

    /// Plain tick: exact per-slot row only from the final microbatch; idle and stale slots stay
    /// untouched instead of inheriting `last_rows - 1`.
    #[test]
    fn plain_tick_frow_is_final_microbatch_only() {
        assert_eq!(b4_plain_frow(Some((1, 3)), 1), Some(3)); // slot's last row in final mb
        assert_eq!(b4_plain_frow(Some((0, 3)), 1), None);    // overwritten by mb 1 -> fallback
        assert_eq!(b4_plain_frow(None, 1), None);            // idle slot
        assert_eq!(b4_plain_frow(Some((0, 0)), 0), Some(0)); // 4 decode rows, one mb (Gate C)
    }
}
```

## Verification (after deepseek releases the GPU; do not skip)

CPU-only first, with no service running:

```bash
cd /home/vene/Projects/Bespoke
cargo test --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml \
  -p cherry-inkling2-vulkan --bin cherry-inkling2-vulkan spec_b4
cargo test --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml \
  -p bespoke-cherry-inkling2 --lib
cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml
```

Byte/state fixture (GPU, under `flock /tmp/cherry-inkling2-gpu.lock`): force a partial round (`accepted < W`) at `row0 ∈ {0,8,16,24}`; dump `conv_hist[(seq, 0..10)]` **through BAR**, not host-mapped memory (`kernel-kb/hardware/gfx1030/coherency_reads.md`); assert `hist[keep..keep+2]` equals the solo `accepted+1` fixture, `keep+2 <= 10`, `d.ctl[4] == accepted+1`, `d.ctl[1] == row0+accepted` after verify, and after a following plain tick `d.ctl[1]` equals that slot's exact last-row index and `ctl[3] == 0`. Then repeat with two microbatches and confirm the fallback to `spec=0` (no draft submit) instead of stale taps.

Oracle gates (flag-off regression must be byte-identical — solo/DFlash-2 path was not touched):

```bash
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
KV='full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16'
CHERRY_SPEC_B4=0 CHERRY_KV="$KV" CHERRY_ADAPTIVE_W=0 CHERRY_RESERVE_MIB=384 \
  $BIN --model /mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf \
  --device 03:00.0 --qsa /mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin --ram-kv \
  spec-check --draft /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf \
  --draft-max 7 --prompt 300 --gen 128 --widths 0,1,3,7
# repeat with CHERRY_SPEC_B4=1 for DFlash-2 (must be the same 0 mismatches: spec_batch()==1)
# repeat with the DFly2-KV drafter at 0 and 1; for n>=16 compare per-row cands to four n=8 rounds
# (n>=16 prefill-family reduction order differs by design; see engine/LOG.md:3522).
```

Gate C live, paired ABBA, ≥3 warm pairs, same power limit, 4 slots, 128-token requests:

```bash
# direct core (bypass bespoke-shell to pin :8098); README.md:37-56 is the production bundle
CHERRY_SPEC_B4=<0|1> CHERRY_KV="$KV" CHERRY_ADAPTIVE_W=0.45 CHERRY_MMQ=1 \
CHERRY_ATTN_PF_F16=1 CHERRY_GU_BSOA=1 CHERRY_RESERVE_MIB=384 \
$BIN --model /mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf \
  --device 03:00.0 --qsa /mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin \
  --ram-kv serve --addr 127.0.0.1:8098 --name inkling-2-mini --hf /mnt/dura/models/inkling2/hf \
  --slots 4 --ctx 262144 --kv "$KV" --state-slots 32 --host-pages 4096 \
  --draft /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf --draft-max 7
```

```python
# gate_c.py — run once per (flag, drafter, T in {0.0, 0.7}); 4 concurrent requests
import concurrent.futures, json, re, time, urllib.request
URL = "http://127.0.0.1:8098/v1/chat/completions"
PROMPTS = ["...128-token prompt 1...", "...2...", "...3...", "...4..."]  # reuse engine/LOG.md:3588 prompts
def one(p, T):
    body = json.dumps({"model": "inkling-2-mini",
                       "messages": [{"role": "user", "content": p}],
                       "max_tokens": 128, "temperature": T}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.status, r.read(), time.perf_counter() - t
for T in (0.0, 0.7):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda p: one(p, T), PROMPTS))
    wall = time.perf_counter() - t0
    texts = [json.loads(b)["choices"][0]["message"]["content"] for _, b, _ in res]
    loops = [bool(re.search(r"(.)\1{16,}", s) or re.search(r"(\S+\s+){10,}\1", s)) for s in texts]
    print(f"T={T} HTTP={[s for s,_,_ in res]} tokens=512 wall={wall:.3f}s "
          f"tok/s={512/wall:.2f} coherent={sum(not x for x in loops)}/4")
```

Pass criteria, for **both** `T=0.0` and `T=0.7`, for DFlash-2 control and DFly2-KV B4: 4/4 HTTP 200; 4/4 coherent (`loops == [False]*4`, no degenerate char run / repetition); 0 `[serve]` errors and empty `journalctl -b -k --since '<start>' | grep -Ei 'amdgpu|GPUVM|ring|timeout'`; median aggregate tok/s **> 149.82** for `CHERRY_SPEC_B4=1`. For `T=0.0`, also assert token identity to the `flag=0` reference streams (greedy is deterministic); for `T=0.7`, compare per-slot acceptance/tok/s and check no stream collapses to a single token. Do not claim speed from a single run.

## Bookkeeping after the gate lands

- Add one `engine/LOG.md` L-089 entry with the three root causes, exact diffs, CPU test counts, byte-fixture numbers, and the paired ABBA table (flag 0 vs 1, both T, both drafters). Correct the stale `engine/LOG.md:3520` invariant "conv rewind uses the combined batch row offset" — it is false for `keep`, true only for `frow`.
- Add one `../../kernel-kb/records/2026-12-02_spec-b4-correctness-fix_attempt01.md` with the README header fields (`state: sync-bound`, `compiled/correct/verdict` from the actual runs) plus an `index.md` line. No dead-end entry: the previous code is a bug, not a measured approach.
- Do not change `README.md`'s `CHERRY_SPEC_B4` default (stays `0`) until the gate is green; then update its measured-throughput line and the config bundle in the same commit.
