# CHERRY_SPEC_B4 audit + DFly2-KV 4-slot design

Read-only. No repo files edited, no GPU binary run. Line numbers are **commit `2fa5c05`** unless marked `WT` (working tree has uncommitted L-086/L-087 drafts by another agent). Gate C: 4 slots / 128 tokens / 4 requests, flag=0 → 512 tok / 3.417 s / 149.82 tok/s, 4/4 coherent; flag=1 → 512 tok / 6.268 s / 81.69 tok/s, 3/4 coherent, one degenerate char run (`engine/LOG.md:3588`).

## 1. Where CHERRY_SPEC_B4 lives

| Concern | Pointer |
|---|---|
| Boot-time strict flag, `spec_prefill()` lifts `spec != 2` | `engine/src/engine.rs:678-689` |
| B=4 only for DFly2-KV; default 1 | `engine/src/engine.rs:7549-7553` |
| 32-row QSA rings, 4 per-run 8-row unions, `n>8` allowed only with flag | `engine/src/qsa.rs:35-40,169-178`; `engine/src/engine.rs:6631-6664` (`n <= 8 || spec_b4()`) |
| Plan: per-res runs, `nrun`, `multi=false` for spec=2 | `engine/src/engine.rs:6591-6671` |
| One draft per slot, seq submit+wait, single BAR `ctl` rewritten per slot | `engine/src/engine.rs:8066-8092,8127-8177`; `src/serve.rs:1231-1256` |
| One combined verify, rows grouped by res, `n<=32` | `src/serve.rs:605-675,1226-1269`; `engine/src/engine.rs:6541-6555` |
| Per-slot `Spec` lives in the worker, Engine mirrors one slot | `src/serve.rs:34-37,1110-1113`; `engine/src/engine.rs:1945-1948,1974-1987` |
| Attach up to 4 slots, 0 B draft state | `src/serve.rs:564-604`; `engine/src/dspark.rs:699-701,816` |
| Conv rollback path (single-slot mirror) | `engine/src/engine.rs:7608-7634,7771-7821,8011-8045`; `engine/shaders/conv_rewind.comp:16-35` |
| DFly2-KV tap consumers | `engine/shaders/dfly2kv_mtp.comp:25-26` (tap3[frow] → f_rnn); `engine/shaders/dfly2kv_attn.comp:134-139` (sel[frow]) |

## 2. Root cause of Gate C

### R1 — primary: `keep` is a *global verify row* but the conv rewind reads a *per-run history row*. Causal for the 1/4 degenerate stream.

- `src/serve.rs:1195` (unchanged in WT): `sp.keep = row0 + accepted + 1`, where `row0` is the slot's offset in the combined 32-row verify batch (0, 8, 16, 24).
- `engine/shaders/conv.comp:157-161` writes history as `[seq][11][totC]`, batch rows at `3 + j` for `j in 0..ns` (`ns = w+1 <= 8`). `engine/shaders/conv_rewind.comp:34` reads `hist[(seq, keep + tap)]`, `tap=0..2`. Only `keep = accepted + 1` is valid; engine's solo path uses exactly that at `engine/src/engine.rs:7778`.
- Therefore slot 0 (`row0=0`) rewinds correctly; slots 1-3 read rows `8+j`, `16+j`, `24+j` of an 11-row block — other sequences' history or out-of-bounds (undefined/zero), then overwrite their own conv state (`conv_rewind.comp:35`). Any partial round (`accepted < W`) poisons that slot's short-conv taps; the next decode rows write wrong K/V into the KV pool and the stream drifts/repeats. This matches "3/4 coherent, one degenerate char run, 0 kernel faults": only a slot with both `row0>0` and a partial round is hit.
- Same bad value is applied at detach/job end (`src/serve.rs:481,1359`), and `src/serve.rs:1201` sets the Engine mirror's `rewind=false`, so `spec_flush_rewind()` (`engine.rs:7608-7634`) cannot repair it on a plain tick. `LOG.md:3520`'s invariant "conv rewind uses the combined batch row offset" is wrong: taps are global rows, conv history is per-run rows.

### R2 — sampled-path q is read from the wrong draft row at this commit. Causal for repetition at T>0.

- Commit `engine/src/dspark.rs:890-896` uses DFlash-2's `ids[(e+1)*TOPK+c]` and `topk = dflash2_topk()`.
- DFly2-KV's sampler writes candidate row `slot-1 == e` (`engine/shaders/dfly2kv_sample.comp:26,55,59`) with fixed 32-wide rows. So `q[e]` pairs probabilities of draft `e` with token ids of draft `e+1`.
- `accept_cands` feeds that q to `spec_accept` (`src/serve.rs:1135-1136,1325-1326`; `sdk/sample/src/lib.rs:240-249`). A wrong-large `q(d)` forces acceptance of a low-`p(d)` draft; the residual draw subtracts the wrong q from p. Self-reinforcing draft→accept→same-draft loops produce long single-token runs. Greedy `spec-check` never exercises q, which is why it stayed 0/128. WT `dspark.rs:913-927` fixes row offset and topk, but is un-gated.

### R3 — `frow` conflates per-slot rows with whole-tick rows. Draft-side cross-slot leak.

- `src/serve.rs:961` and `engine/src/engine.rs:7762` set `frow = last_rows - 1` for **every** batched slot after a mixed committed tick. Only the last batch row is that slot's row. `dfly2kv_mtp.comp:25-26` and `dfly2kv_attn.comp:139` then read another sequence's `tap3` / QSA `sel[]` row. All four drafts start from one slot's f_rnn/selection.
- After a verify round, `frow = row0 + accepted` (`serve.rs:1192`) *is* correct (taps/sel are absolute batch rows) — the same expression is right for `frow` and wrong for `keep`. That asymmetry is the bug.
- `sp.dlen += nrows` (`serve.rs:962`) adds all slots' rows to each slot; harmless only because `spec_round_commit` later resyncs `dlen` from `pos0`.

### R4 — why 81.69 instead of ~150 tok/s.

- Commit `engine/src/dspark.rs:1404`: `for slot in 1..DBLOCK` records **all 7** correction chains and 7 `output.weight` GEMVs per draft, regardless of W. A W=1 round pays 7 head passes + 7 corrections; 4 drafts are submitted/waited serially (`serve.rs:1244`, `engine.rs:8174-8175`). WT `dspark.rs:1454` + `engine.rs:8162-8163,8159` reduce Stage C to `1..=w` and key the CB by `w`; un-gated.
- n=32 verify enables prefill-family kernels (`spec_prefill` at `engine.rs:687-689`), so its logits are not bit-identical to 4×n=8 rounds by design (`LOG.md:3522`). WT `dspark.rs:1292-1294` also fixes the anchor gain (`engine.rs:8153-8157` vs prep overwrite at commit), improving acceptance, but neither WT change addresses R1-R3.

### R5 — secondary, depth-dependent: commit `engine.rs:8076` writes `ctl[5]=nch_full` (full-attention chunk count) while `dtick[8]=nch_qsa+1`; `dfly2kv_attn.comp:132-140` uses `ctl[5]` as the intra chunk boundary. At gate-C depth (≤128) this drops no live QSA keys; past ~1024 committed tokens it drops context chunks. WT `engine.rs:8080-8092,8111-8115` fixes nch computation; un-gated.

## 3. Clean DFly2-KV B=4 design

**Invariants.** 0 B persistent draft KV / conv / snapshot (already true: `dspark.rs:816,880`, `dfly2kv_zero_state()`); all per-slot values are BAR words written before one submit; scratch (`dids`, `cand`, `out_q`, `hcorr`, `part`) is transient and sized 4×(1+W), not per-slot residency; target KV is read-only; conv rollback touches only the owning `res`.

**Descriptor table (BAR, `[4][16]` u32, replaces scalar `ctl`).** Per serve slot s: `anchor`, `frow` (absolute tap row of last committed pass, per-slot), `sel_row` (absolute QSA sel row), `pos0`, `res`, `rewind`, `keep` (per-run = `accepted+1`), `nch_qsa`, `nch_swa`, W, 7 sampling draws, `greedy`. `dtick`/`sel_ctl` become 4-entry tables too. Draft CBs are keyed only by W; no per-slot push, no per-slot submit.

**One draft CB for B=4.**
1. Stage A/MTP and draft layers run rows `(s, j)`, `s in 0..4`, `j in 0..DBLOCK` (≤32), each reading descriptor `s`; QSA/SWA context reads use `res[s]`, `p0[s]`, `sel_row[s]`, never `ctl[7]` scalar.
2. Stage C is a depth loop `j = 1..=W` with 4 slots in flight: per-slot correction attention over ephemeral `blk_k/v`, then gather `hcorr[(s,j)]` into one 4×D contiguous scratch and score **`output.weight` once for all 4 rows**: reuse the engine's batched head path at `engine.rs:6405-6438` — `x_quant(n=4)` + `mmv7_q8_dot4`/`mmv7_q5_q6_dot4` with `NB=4`, grid `(vocab/16,1,1)`, fused softcap, logits→`[4][vocab]` in VRAM — then one `topk` dispatch over 4 rows and `dfly2kv_sample` with per-slot draw/temp. For W=1 this is one head pass total instead of 28 GEMVs; for W=7, seven 4-row passes instead of 56. Weight bytes are read once per depth instead of once per (slot, depth). Keep the same Q8_1/dot4 reduction order as `engine.rs:6405-6438` so head numerics stay comparable.
3. Draft ids land in `dids[(s,j)]` (transient); `sampled_q[(s,j)]` uses DFly2-KV's row `e=s-1` layout (`dspark.rs:919-927`).

**Rollback.** Extend `conv_rewind.comp` to one dispatch with `grid.y=4`; workgroup s reads descriptor s, early-outs if `rewind[s]==0`, and restores `hist[(seq=res[s], keep[s]+tap)]` with `keep[s]=accepted_s+1 ∈ [1,w_s+1]`. Never pass `row0+...` into `keep`. Flush all pending rewinds through this dispatch before any plain tick; remove the single-slot `e.spec.rewind=false` mirror assumption (`serve.rs:1201`) or replace the mirror with per-slot descriptors.

**Verify.** Keep the combined `run_cands_spec(batch,2)`, rows grouped by res, `n=sum(1+W_s)<=32`, 4 per-run 8-row QSA unions and 4 per-res conv histories (`qsa.rs:37-40`, `engine.rs:6651-6664`, `conv.comp:157-161`). `spec_after_round_at(res,pos0,W+1,accepted)` per slot; seal/QSA-frontier settle uses explicit positions (`engine.rs:7789-7821`), independent of the single-slot mirror.

**Gates before any speed claim.**
1. `dfly2kv_zero_state()` still `(0,0,0,64 KiB)`; no per-slot ring allocation; descriptor table ≤4×16 words.
2. `spec-check --widths 0,1,3,7` 0 mismatches with flag off; with flag on, per-row cands of a 32-row round equal four solo n≤8 rounds (per-row bit identity only for n≤8; n≥16 prefill-family reduction order differs).
3. Byte fixture: after a partial round at row0=8/16/24, `conv_hist[(res, keep..keep+2)]` equals the solo `accepted+1` fixture for each slot; no OOB index (`keep+2 <= 10`).
4. Paired ABBA Gate C (4 slots, 128 tok): 4/4 coherent, 0 mismatching stream positions, and >149.82 tok/s; sampled and greedy both, since R2 is sampled-only.
5. `short.ref.f32` KL/top-1 unchanged; report bandwidth for the 4-row head (weight bytes / time) alongside tok/s.
