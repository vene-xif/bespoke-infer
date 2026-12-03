# Wave-2 ROI #7 + ROI #8 — implementation-ready spec

**Scope:** two wins in `bespoke-infer/cores/cherry-inkling2-vulkan`

- **ROI #7** — single-submit GPU speculative handoff (`CHERRY_SPEC_HANDOFF`, L-027 Card A):
  - **Phase 7a** — flip the greedy handoff default from opt-in (`=1`) to ON, keeping `=0` as escape hatch, after a fresh isolated re-verification of every invariant it rides.
  - **Phase 7b** — extend the device-side accept to **sampled** decoding (`T > 0`, top-k/top-p/min-p), via a dedicated H2S shader arm with an exact bit-parity mirror of `bespoke-sdk-sample`.
- **ROI #8** — cold-cache MoE autotune: flush the 128 MiB Infinity Cache between timed MoE candidate reps, and expand the MoE `mmv6` candidate set with the untouched `SGN=1` sign-algebra arm (`CANDIDATES_VERSION` 24 → 25). **Evidence check (2026-12-01 tree): `WAVES=16`, `XLDS=0`, `UNR=1` are ALREADY in the candidate set since v20** (`tune.rs:247-260`, flags bits 2/4 + waves digit 16); the ROI's real delta is the cold ranking + `SGN=1`.

**This document is a specification only.** No repo file is edited by this task. All file:line references are against the tree inspected 2026-12-01 (`cherry-inkling2-vulkan`, working HEAD). Owner rules (`bespoke-infer/CLAUDE.md`): read `kernel-kb/index.md`, `hardware/gfx1030/*`, `deadends.md` first; every attempt lands a `kernel-kb/records/` entry and an engine `LOG.md` entry; nothing ships without the oracle.

---

## 0. Baseline, machine, and non-negotiables

| Item | Value |
|---|---|
| Device | CHERRY, RX 6900 XT, `gfx1030`, 80 CU, ~507 GB/s streaming DRAM, **128 MiB Infinity Cache** (771 GB/s when cached — `kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md`), 16 GiB VRAM, RADV, wave64 |
| Model | Inkling-2-Mini: `D = 2304`, 24 layers, `n_exp = 128`, `top_k = 8`, `ff = 1152` (`model.rs:96`); MoE tune keys (v24, `~/.cache/cherry-inkling2/tune-03-00.0.json`): gate_up `f6..f9-k2304-m2304-rb{594,666,738,882}-moe-nb1` (+ `-situ`, + `-soa` variants), down `f10/f11-k1152-m2304-rb648-moe-nb1` |
| ROI #7 baseline (L-027, `LOG.md:2390-2405`) | 300 prompt: 13.4–13.6 (W0) / 14.7–14.8 (W3) ms/step; 2040: 13.6 (W3); 32000: 17.2 (W0) / 18.9 (W3). The L-027 W3 regression was **router_fused**, not handoff: isolated sweep `router=0,ctrl=*` = 14.7 ms/step with handoff on/off (`LOG.md:2400-2402`); `AUX_PROF=1` GPU sum 11.96 ms/step ⇒ greedy rounds GPU-bound, host round-trip removal ≈ wall-neutral |
| ROI #8 baseline | `bench-ram 32768` 16.88 ms/step (roadmap `e8fe3f0`, quoted in `roi06_09_attn3_qsa_kmax_spec.md`); current tune cache = v24, warm-ranked |
| Zero-regression rule | A default flip requires a paired, interleaved A/B win (or strict neutrality + a documented secondary win, §2.5) on the real full-model workload. Flat-or-worse ⇒ toggle stays as-is. |
| Gate order per win | G0 build + `spirv-val`; G1 selftest; G2 bit-exactness / KL oracle; G3 paired wall A/B; G4 kernel-kb record + `LOG.md` entry; only then a default flip. |

GPU gates: live service stopped, exclusive GPU, `AUX_PROF=0` for wall-time, `journalctl -k` watched for GPUVM faults / ring resets (`LOG.md:2407-2414` style).

```bash
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
systemctl --user stop inkling2-bespoke.service
trap 'systemctl --user start inkling2-bespoke.service' EXIT
REF=/mnt/dura/models/inkling2/ref   # short/long .tokens corpora
```

---

# PART 1 — ROI #7: single-submit GPU handoff

## 1. What exists today (verified in tree)

### 1.1 The toggle and why it is opt-in

`Engine::handoff_on` (`engine.rs:5785-5796`):

```rust
pub fn handoff_on(&self, greedy: bool) -> bool {
    self.card.draft.is_some() && self.topk && !self.emu && !self.prof && greedy
        && self.card.emb_tab.is_some()
        && !self.card.draft.as_ref().is_some_and(|d|
              d.hp.kind == DraftKind::Dflash2 && dspark::adaptive_mode() != AdaptiveMode::Off)
        && std::env::var("CHERRY_SPEC_HANDOFF").is_ok_and(|v| v == "1")
}
```

Every conjunct except the last is a hard correctness prerequisite; the last is the L-027 verdict. `LOG.md:2404` is explicit: *"No card met the ≥ −0.30 ms/keep threshold: all three are bit-exact but not wins on this bundle."* The flip in Phase 7a is therefore **evidence-gated, not assumed**: it re-measures handoff **isolated** (the three L-027 opt-ins were A/B'ed bundled; only router fusion regressed) and on the scenarios where host round-trips are not hidden by GPU work.

### 1.2 The device round (Card A)

One `submit_many` (`gpu.rs:1056-1062`, single `queue_submit` of `[seal?, draft+H0, verify+H1+H2]`) on `fences[0]`, then one `gpu::wait(spin 500 µs)`:

- `spec_round_begin` (`engine.rs:5979-6037`): w.min(`DBLOCK-1`=7).max(1) from `dspark::DBLOCK = 8`; `write_draft_ctl` shared verbatim with the host path (`engine.rs:6092+`); hand seq = `hand[15]+1 max 1`; verify batch rows `[(res,pos0,anchor)] + [(res,pos0+1+j,0)]` with token words unused (H1 fills them); draft CB replay key `(w,1u8)` — or `(0,1u8)` for Dflash2 — vs the host key `(w,0u8)` / `(0,0u8)` (`engine.rs:5999` vs `6144`); verify CB via `segment_cb(..., spec=2, ..., dev=true, has_img=false)` whose cache key carries `dev` (`engine.rs:4273`).
- H0/H3 (`shaders/dspark_handoff.comp`): anchor row = `gain * rmsnorm(dequant(token_embd[ctl.anchor]))` into `d.cur[0]` (H3 = Dflash2 block prep with the constant mask embedding); Q4_K dequant mirrors `sdk/weights/src/gguf_dequant.rs` with `precise` everywhere ACO could contract `(x*s)*q - mn` into an FMA; the sqrt gets one Newton correction to match Rust's correctly-rounded `f32::sqrt`.
- H1 (verify CB head, `engine.rs:4449-4462`): dequant the `1+w` verify-row embeddings into `mb[m].emb` (raw; the pass norms itself).
- H2 (verify CB tail, `engine.rs:4660-4671`): after topk stage-2 wrote `mb[0].cands` and `inject` ran — greedy accept loop verbatim from `serve.rs` (`cands[j][0] == dids[j][0]` while it holds, then `cands[acc][0]`), publishing the 16-word `hand` block: `[0] seq echo, [1] acc, [2] final_tok, [3] rows, [4] rewind_next, [5] dctx_bail, [8..8+w] drafts, [15] seq counter`.
- `spec_round_end` (`engine.rs:6039-6048`): rejects a stale/missing seq echo rather than guessing; returns `SpecHand { drafts, acc, final_tok, rows, rewind_next, dctx_bail }`.

Pinned embedding table: `attach_emb_table` (`engine.rs:5798-5826`) pins `token_embd.weight` (Q4_K only, `row_bytes = 144·D/256 = 1296`) + `token_embd_norm.weight` f32 in a host arena with `+64 B` trailing slack (page-guard dead-end note); validation failure logs `"<gpu>: handoff off: …"` and silently keeps the host path.

Deferred KVarN seal: `spec_after_round` records instead of submitting when `handoff_active` (`engine.rs:5884-5890`); `spec_round_begin` **peeks** `pending_seal` across the fallible submit (R1), consumes only on `Ok`, and on a failed **wait** parks the `Rec` in `card.cb_retire` reaped by the next successful wait on the queue-serialized `fences[0]` (R2/R3) — signed off in `audit-l027-v3-signoff.md` §3.

### 1.3 The invariants the host path and the handoff path share (enumerated from code — 7a gate checklist)

| # | Invariant | Anchor |
|---|---|---|
| I1 | Spec rounds only run with exactly one active sequence, `topk` on, `fed >= prompt.len()`, sequence depth ≥ 64 | `serve.rs:452,468-471` |
| I2 | Draft width capped by: remaining budget `room-1`; KVarN seal tile `spec_rows_cap(pos0)-1` (a round must not straddle a tile — `spec-kvarn-verify-drift`, `engine.rs:5908-5928`); `kv_cap-(pos0+2)`; then `w >= 1` else fall through to a plain tick (flushing the pending conv rewind first) | `serve.rs:476-489,521-525`; `main.rs:826-840` |
| I3 | Slot reservation `reserve_or_park(pos0+w+2)` before the round; KV-full error path unchanged | `serve.rs:491-502` |
| I4 | Multi-turn attach: fresh / hot-resume (`drafter_state() == (gen, reused)`) / snapshot restore; `spec_attach` clears a stale `ctl[3]` rewind; prefix reuse itself is handoff-independent | `serve.rs:405-451`; `engine.rs:5828-5847` |
| I5 | Emission loop identical for both paths: stop-id / `out.send` error / `max_tokens` cut at draft `j` ⇒ `cont=false`, `k ≤ accepted` accepted drafts committed; then the final token under the same tests; `a.pending = final_tok` only when continuing | `serve.rs:953-1002` |
| I6 | Sequence state commit: `tokens.push(anchor); tokens.extend(&drafts[..k])`; `spec_after_round(w+1, k)` with the **emitted** `k`, not the device `acc` — the authoritative rewind is `k+1 < rows`, so H2 word [4] `rewind_next` is advisory only (nothing consumes it today) | `serve.rs:993-999` |
| I7 | Rewind bookkeeping: handoff round retires `ctl[3]` after the wait (`engine.rs:6029-6032`, L-019a); `spec_clear_rewind` at stop points + `spec_flush_rewind` before plain ticks replaying guarded taps | `engine.rs:5942-5950, 5724+` |
| I8 | QSA frontier advance in `spec_after_round` (only if armed and contiguous) is host-side and unchanged | `engine.rs:5896-5905` |
| I9 | KVarN seal: tile-capped verify (I2) + deferred seal prepend/retire (R1/R2/R3); `CHERRY_KV_DEBUG=1` round trace available | `engine.rs:5849-5895` |
| I10 | Adaptive W: Dflash2 + `CHERRY_ADAPTIVE_W != off` ⇒ handoff **off** (device cannot truncate an already-dispatched verify batch; host truncates via `dflash2_slot_confs`, `serve.rs:901-907`); point-mass heads return `None` confs ⇒ unaffected. Modes parsed at `dspark.rs:182-212` (`0/off/false`, `1/true→0.45`, `util[:cost]`, numeric) | `engine.rs:5793-5794` |
| I11 | Drafter-context gate `pos0+w+2 <= draft_ctx()` (stock/2DSD linear cap; Dflash2 ring sentinel `usize::MAX`); H2 `dctx_bail` word [5] is informational | `serve.rs:489`, `main.rs:762-764` |
| I12 | `emu` / `AUX_PROF=1` (`prof`) disable handoff; `AUX_NO_REPLAY=1` bypasses the CB replay cache in both paths | `engine.rs:5791, 5998, 6061` |
| I13 | H0 may land 1–3 ULP from Rust rmsnorm on rare anchors (RDNA2 `v_sqrt_f32`); the L-027 selftest allows 3 ULP for H0 only and greedy token identity was unaffected in every measured cell; H1/H2 stay bitwise | `LOG.md:2385` |
| I14 | First handoff round per width records the draft CB into `dcache` (replay key `(w,1)`): `CHERRY_SPEC_WARM` boot warmup must exercise one spec round at `spec_w` so the first served round does not pay the record bubble | `engine.rs:5999-6009`; `main.rs:766` |
| I15 | Snapshot/detach at job end (`spec_off`, drafter snapshot) and external truncation (`spec_fix_len`) are handoff-agnostic | `serve.rs:1004-1023`; `engine.rs:5952-5961` |

### 1.4 Existing tests that must stay green

`selftest --filter l027` (H0/H1 vs CPU Q4_K dequant + rmsnorm, H2 truth table; `selftest.rs:5079+`); `spec-check` widths `0,1,2,3,4,7` at prompts 300/2040 + deep32768 (`main.rs:759-922`, greedy stream bit-parity vs the W=0 stream in the same binary, max-|dlogit| reported); `spec-mt` (`main.rs:1304-1398`: multi-turn streams bit-identical; hot/snapshot resumes accept ≥ 50 % of fresh-attach acceptance, ≥ 15 % absolute); `tools/k2_gate.sh` (spec-check across KV recipes); `tools/e2e_stress.py --only 11`; live `:8088` deploy gates.

## 2. Phase 7a — greedy handoff default ON

### 2.1 Change (exhaustive)

1. `engine.rs:5795` — replace the opt-in test with the default-on read:

```rust
&& std::env::var("CHERRY_SPEC_HANDOFF").map_or(true, |v| v != "0" && v != "false" && v != "off")
```

   No other conjunct changes. `spec_round_begin`'s internal `ensure!(self.handoff_on(true), …)` and the `serve.rs:894` / `main.rs:841` call sites are unchanged (they consult `handoff_on` verbatim).
2. `engine.rs:5788-5790` doc comment: rewrite — handoff is the default greedy path; `CHERRY_SPEC_HANDOFF=0|false|off` escapes to the host round-trip (the escape path stays fully maintained, it is the sampling oracle for every A/B).
3. Gates harness: every gate cell that ran *without* the env var now runs handoff by default. Add an explicit `CHERRY_SPEC_HANDOFF=0` re-run of the full spec-check matrix in the gate script so the escape hatch is proven byte-current in the same session; `main.rs:844-846` (`CHERRY_SPEC_HANDOFF_FAST=1`) harness behavior unchanged.
4. `LOG.md`: new entry (below L-027) recording the isolated re-measurement and superseding L-027's "DEFAULT OFF" verdict for **handoff only** (`CHERRY_ROUTER_FUSED`, `CHERRY_CTRL_PACKED` stay opt-in — untouched).
5. Toggle ledger (`README.md` / deploy docs): flip the `CHERRY_SPEC_HANDOFF` row's default column with the measured numbers.

### 2.2 Verification (gate order)

- **G0** `cargo build --release` 0 warnings; shader set untouched ⇒ no `glslc` delta.
- **G1** `selftest --filter l027`: 0 mismatches, unchanged.
- **G2** bit-exactness (no GPU-timeline change, pure path switch): `spec-check "$REF/long.tokens" --widths 0,1,2,3,4,7` at default prompt and `--prompt 300`, plus deep32768 (`--prompt 32000 --widths 0,3`): **0 mismatches, accept-length histogram identical to the `=1` runs, max |dlogit| ≤ the deployed baseline value (5.84e0 class)**. Repeat `CHERRY_KV='…kvarn…' ; CHERRY_KV_TAIL=1024` (deferred-seal arm) and `CHERRY_KV_DEBUG=1` spot check: no lost seal CB, `cb_retire` drains.
- **G2b** edge matrix, default-on binary: `CHERRY_ADAPTIVE_W=0.45` + Dflash2 draft (handoff must stay **off** — assert via one `spec_round` trace or timing), `CHERRY_ADAPTIVE_W=1` + point-mass draft (handoff on, no truncation regression), `spec-mt` full corpus, `e2e_stress.py --only 11`, stop-token / mid-round `max_tokens` cases (`e2e_stress` covers), `AUX_NO_REPLAY=1` smoke, `journalctl -k` clean through all of it.
- **G3** isolated wall A/B (handoff ON vs `=0`, everything else default; router/ctrl opt-ins OFF in both arms): cells 300/2040/32000 × `W=0,W=3,W=7`, interleaved 3 pairs per cell, median ms/step. **Keep threshold: median ≥ −0.05 ms/step in every cell AND ≤ −0.10 ms/step in at least one cell.** Add the host-contention cell the L-027 gate missed — greedy decode while the harness CPU is busy (run e.g. 4 concurrent `cargo test` workers or the tuning loop): the handoff's win is the removed host round-trip, which only pays when host work competes with the spin-wait; require ≤ −0.30 ms/step there. If G3 fails: do **not** flip; keep `=1`, record the flat result in kernel-kb + LOG ("handoff remains neutral: GPU-bound; revisit only with cheaper verify"). The flip also requires G2 unchanged — a neutral wall + identical bits is admissible as "default on" per the ROI premise (fewer submit/wait boundaries ⇒ fewer failure modes under `park`/preemption), but only if the contention cell shows the secondary win; strict-flat-everywhere ⇒ no flip.
- **G3b** deploy: `deploy/install.sh`, `:8088` 303-token and 32k prompts, decode tok/s within noise of §0 baseline, LKG untouched; kernel-kb record (`adopted`/`rejected` verdict) + LOG entry.

### 2.3 Phase 7a risks

- **Warm-boot bubble** (I14): with default-on, the first served round of each width records `(w,1)` — verify `serve warmup` (CHERRY_SPEC_WARM) issues ≥ 1 spec round at `spec_w`; otherwise the first request pays ~1 record (~ms). Gate on the served first-token time being unchanged.
- **dcache pressure**: replay cache now keyed by `(w,1)` live by default + `(w,0)` while an escape-hatch user runs — both coexist; no change needed (keys differ).
- H0's rare 1–3 ULP anchors (I13): accepted risk, inherited from L-027, re-proven by deep32768 0/0 mismatches at 3 widths per binary rebuild.

## 3. Phase 7b — sampled device-side accept (T > 0)

### 3.1 Why sampled needs a dedicated shader arm

Today's sampled round is host-bound on three serialized segments that greedy does not have (`serve.rs:925-950`): (1) drafts readback + host `dist_cands`/`spec_accept`/`draw` over the `1+w` candidate rows (f64 softmax chains, RNG), (2) the per-round recompute of `p_j` is CPU-only, and (3) for Dflash2 the `q_j` distributions are pulled from readback (`draft_sampled_q` → `sampled_pairs`, `engine.rs:5712`, `dspark.rs:558-565`: `cand_rb` rows `e+1`, `out_q_rb` f32 words). Greedy's H2 does an id comparison per slot; sampled must rebuild the sampler's whole numeric chain on the device. The design below mirrors it **exactly**, so the handoff stream is not merely distributionally correct — it is **bit-identical to the host path at the same seed**, keeping every existing oracle (spec-mt-style parity, corpus A/B) usable.

**Scope decision: 7b-i = point-mass drafters only (stock DSpark / 2DSD heads).** `q(d) = 1.0` (point mass, `serve.rs:941`) makes the accept test `u < p(d)` with no second distribution. Dflash2-sampled (q from the selector, plus the §5.7 draft-side uniform coupling already device-fed by `set_draft_sampling`) is **7b-ii**, a follow-on slice — it additionally needs the shader to read the selector's device-side q buffer (the `cand`/`out_q` device twins of `sampled_pairs`' readback) and is gated identically. Keep `handoff_on` returning false for Dflash2 sampled (mirrors the existing adaptive-W exclusion).

### 3.2 Shader: `dspark_handoff.comp` MODE 4 (H2S) — exact design

New specialization arm `MODE == 4u` (pipeline `dspark_handoff` spec `[4]`; H0–H3 arms untouched, their push layouts and assert lengths (`88`) unchanged). One workgroup (256 lanes) runs after topk stage-2 + inject, exactly where H2 runs (`engine.rs:4660`). Push adds after the existing words (assert the new length): `seed: u64`, `gp0: u32` (= `pos0`, equal to `a.job.prompt.len() + a.generated.len()` at round entry), `top_k: u32`, f32 `temperature, top_p, min_p`. `vocab_used`, `dids`, `cands`, `ctl`, `hand`, `tick` ride the existing words.

Per row `j = 0..w` (independent — the RNG is a pure hash, the host loop's short-circuit never changes draw positions), lane group or serial loop over rows inside the single WG (rows ≤ 8; a serial walk per lane-0 with a shared-memory distribution buffer is fine — H2S is ~µs against a ≥ 13 ms round):

1. **uniform** (`sdk/sample/src/lib.rs:48-57` verbatim, u64 integer math): `splitmix64(seed ^ splitmix64(pos)) >> 11 / 2^53`, `pos = gp0 + j` (u), `+ (1<<32)` (ur); bonus row: `pos = gp0 + w` (u only, mirrors `serve.rs:947-949`).
2. **p** = `dist_cands` chain (`lib.rs:163-221`), gated ON by `cands_exact` (§3.3) so top-32 == the full distribution: read row `j`'s `TOPK=32` `(id,logit)` pairs from `cands` (ids plane `j*32`, vals plane `NOUT*TOPK + j*32`); **stable sort** by (logit desc, id asc) — re-sort in the shader, do not assume topk order (mirror `dist_from_cands:176-184`'s `sort_by(b.1, then a.0)`); `truncate(top_k)` (mirror `if p.top_k > 0`; `cands_exact` keeps `top_k >= 1`); `finish`: `mx = v[0]`; `e_i = exp64(((v_i - mx)/temperature) as f64)` — **f32 subtract and f32 divide first** (Rust computes `(v-mx)/temperature` in f32, *then* casts), then f64 exp; `z = Σe_i` f64; `q_i = e_i/z` f64; top-p: smallest prefix with `acc >= top_p as f64`, truncate (`finish:198-210`); min-p: `thr = q[0]*min_p`, cut at first `q_i < thr`, `max(1)` (`finish:212-218`); final renormalize `q_i /= Σq`.
3. **accept** (`spec_accept:240-253`, q = point mass): `u * 1.0 < p_d` (f64; `prob(q,d)=1.0` exactly) → accept; else residual `r_t = max(p_t − δ_{t,d}, 0)` filtered `> 0`, empty ⇒ `p`, then `draw(r, ur)` — `draw` = `u·Σq` then linear subtract in list order (`draw:224-234`), mirror the `d.last()` fallback.
4. **bonus** row `w`: `draw(p_w, u_w)` (no residual).
5. Walk longest prefix exactly like `serve.rs:934-945` (`accepted` = first failing j else `w`; `final_tok` = rejection token or bonus), publish `hand[0..6]` and `hand[8..8+w]` **byte-identical to H2** (same words, same `rewind_next`/`dctx_bail` formulas — both advisory; I6 keeps `spec_after_round(w+1, k)` authoritative).

**Float64 is the load-bearing dependency.**
- `gpu.rs:243` enables only `shader_int16`/`shader_int64`. 7b requires `vk::PhysicalDeviceFeatures::float64(true)` **probed at device creation** (`features2.features.float64` from `get_physical_device_features2`); unsupported ⇒ sampled handoff never arms on that card (greedy 7a unaffected). Confirm `vulkaninfo --json | jq '.[…].float64'` on CHERRY *before* writing the shader.
- IEEE correctly-rounded f64 `+ - * /` ⇒ device matches Rust f64 bit-for-bit. **`exp` is not**: GLSL `exp(double)` via ACO is not guaranteed bit-identical to Rust `f64::exp` (glibc). The design does **not** use the built-in: implement `exp64` in GLSL as a port of the Rust-side libm branch structure (`precise`-annotated, no FMA contraction) and gate it on the 2^20-point bit-parity fixture below. If parity cannot be reached on a reasonable budget, Phase 7b does **not** ship the device accept at all — that is the documented fallback: "sampled handoff requires a dedicated shader (this one) and a bit-exact f64 exp port; without the port there is no stream-parity oracle, so the ROI forfeits rather than shipping a distributionally-only-equivalent sampler."
- Alternative rejected for parity reasons: run sampled rounds with the host accept (current path) and only move H0/H1 embeddings device-side. It keeps two submits and is not the ROI.

### 3.3 Gating (`handoff_on` evolution)

Refactor `handoff_on(greedy)` → `handoff_mode(params) -> Off | Greedy | Sampled`:

- `Greedy` = §2.1 conditions.
- `Sampled` additionally: `env CHERRY_SPEC_HANDOFF_SAMPLED` (7b ships **opt-in `=1`**; a default flip is a separate sign-off after its own G3), `temperature > 0`, and `bespoke_sdk_sample::cands_exact(&params)` (`lib.rs:149-160`: `top_k >= 1`, `top_k + |logit_bias| <= 32`, biases ≤ 0, zero penalties) — anything outside (penalties, `top_k = 0`, positive biases, min-p… min-p **is** mirrored and allowed) keeps the host path, because the top-32 is not the exact distribution. Draft kind ≠ Dflash2 (7b-i).
- `serve.rs:894` and `main.rs:841` consult the mode; `spec_round_begin` records `[4]` in the verify CB instead of `[2]` when Sampled (thread the mode through `segment_cb(dev)` → `dev: u8 {0=off,2=greedy,4=sampled}`; the CB cache key at `engine.rs:4273` already carries `dev` — widen its type), and `spec_round_end` is unchanged (same hand words). `set_draft_sampling` still fills the 7 §5.7 uniforms for Dflash2 (unused on point-mass heads).

### 3.4 Verification (7b)

- **G0** `glslc -O --target-env=vulkan1.3 -Ishaders shaders/dspark_handoff.comp` + `spirv-val`; SPIR-V check: `OpTypeFloat 64` present only in the MODE-4 pipeline; grep the ISA (radv / `ac_disasm`) that no `fma` folded a `precise` op in `exp64`.
- **G1a exp64 fixture**: `selftest --filter exp64` — the GLSL routine vs Rust `f64::exp` over `x ∈ {uniform(-100,0)} ∪ {denormals, 0, -inf, ties}`, **2^20 points, 0 bit differences**; plus `log`/`pow` not needed — assert the shader uses none.
- **G1b H2S mirror fixture**: CPU reference = `dist_cands`/`spec_accept`/`draw` straight from `sdk/sample`; fixtures = top-32 rows dumped (`CHERRY_DBG_TOKENS`-style dump or a new `forward --dump-cands`) from real sampled runs (seeded, T ∈ {0.7, 1.0}, top-p ∈ {0.9, 0.95}, top-k ∈ {0-disabled? no: 1, 40}, min-p ∈ {0, 0.05}, plus logit_bias ≤ 0 cases within `cands_exact`) + adversarial near-tie rows (top-2 within 1e-6); ≥ 2^20 `(row, seed, gp)` draws; require **0 differences in (accepted-prefix length, final token)**.
- **G2 engine parity**: new `spec-check --temperature <t> --top-p <p> --seed <s>` mode (or `spec-check-samp`): same binary, same seed/corpus, `CHERRY_SPEC_HANDOFF_SAMPLED=1` vs `=0` — token streams **bit-identical** at widths 0,1,3,7 on short+long corpora, and the accept histogram identical (RNG is positional, so it must be); sampled stream vs the *non-speculative* sampled baseline at the same seed must also be identical (speculation-losslessness property, `serve.rs` header claim) — this re-proves the property for the device path.
- **G2b KL**: `tools/sparse_eval.py kl --ref <host-arm>.f32 --cand <handoff-arm>.f32` on paired `forward` dumps: token streams identical ⇒ `kl = 0` exactly; any nonzero KL ⇒ gate fail (means exp64 drifted from Rust).
- **G3 wall A/B** (opt-in both directions): cells 300/2040/32000, sampled `T=1.0 top-p=0.9` `W=0,W=3,W=7`, interleaved 3 pairs; **keep threshold: ≥ −0.30 ms/step in ≥ 1 cell and ≥ −0.05 elsewhere** (same discipline as L-027). The structural argument — sampled rounds today serialize *two* waits + CPU sampler + embedding rewrites, so the bubble is strictly larger than greedy's — predicts a win; the numbers decide.
- **G4** kernel-kb record + LOG entry; 7b-ii (Dflash2 sampled q) stays a documented follow-on only if 7b-i lands.

---

# PART 2 — ROI #8: cold-cache MoE autotune + candidate expansion

## 4. What exists today (verified in tree)

- `CANDIDATES_VERSION = 24` (`tune.rs:143`); tune key `v{N}-f{fmt}-k{K}-m{rows}-rb{row_bytes}-{moe|dense}-nb{n}[-situ][-soa]` (`tune.rs:146-158`), cached per card in `~/.cache/cherry-inkling2/tune-<card>.json` (`tune.rs:161-183`), choices resolved lazily at first dispatch via `Engine::choice/choice_s` (`engine.rs:1758-1774`) and persisted.
- `tune_one` (`tune.rs:199-350`): per candidate records **8 back-to-back dispatches in one CB** (`:290, 320`), one submit + `gpu::wait`, ranks by `ns/count` from `rec.profile` — i.e. **the tensor runs warm in the 128 MiB Infinity Cache** for reps 2–8. The synthetic ids (`i*13 % 128`, `tune.rs:214-215`) pin the *same* experts every rep: gate_up IQ3_XXS expert = 2304×882 B ≈ 2.0 MiB × 8 pairs ≈ 16 MiB resident ⇒ fully warm; at runtime 128 experts × per-token routing stream ≈ 253 MiB working set ⇒ cold DRAM. v22/v23 already documented this artifact for dense shapes (`tune.rs:134-141, 220-233`) — and **fixed it by candidate exclusion, not by cold ranking**; the 2026-11-25 cold-filter attempt was *rejected* (`kernel-kb/deadends.md:34`) because dropping warm-favored candidates wholesale was 0.2–0.3 ms/step slower in-engine. This ROI respects that dead end: **the candidate set stays open; only MoE timing becomes cold.** Dense (non-MoE) keys keep today's warm loop — dense decode genuinely reuses cached slices (v22's exclusion policy already handles its one warm artifact).
- MoE mmv6 candidate generation (`tune.rs:247-260`): `c = 3000 + flags*100 + waves`, `flags ∈ {TLDS-off(1), XLDS-0(2), UNR-1(4)} ⊗ {0,1}×{0,2}×{0,4}` (TLDS bits only for fmt 6–9), **waves ∈ {1,2,4,8,16}** gated by `64*waves ≤ g.max_wg`. ⇒ `WAVES=16`, `XLDS=0`, `UNR=1` are already candidates (v20 comment `tune.rs:130-131`). **SGN is the only untouched mmv6 axis.**
- `mmv6_spec_full` (`gpu.rs:713-727`) hard-codes SGN (spec vector index 7, `constant_id 7`) to `0`. `mmv6.comp` `SGN ∈ {0,1,2}` (`mmv6.comp:22`): SGN 0 applies sign masks to `x` (`gd` tail), SGN 1 inserts the sign into the grid value's float sign bits (`gd`, `mmv6.comp:114-129` — comment: "sign applied to the grid value (shift + insert) instead of to x"), SGN 2 needs the 512×uvec4 LDS table (`:39`). Every arm computes the same products, only the sign-bit placement differs — f32 sign flip is exact and multiplication commutes ⇒ **SGN=1 is bit-identical by construction** (same reduction order), same class as XLDS/UNR/WAVES variants (`gpu.rs:706-711` "all variants are bit-identical"; the existing bit-identity sweeps: `selftest.rs:325-345` dense vars, `:423-433` situ vars).
- Consumers of the 3000-range encoding to touch: `tune.rs:34` (`mmv6_min_wgs`), `:288/:298/:302` (dispatch), `engine.rs:1820` (`mmv_pipe`), `:2310,2313` (`mmv_moe` min-wgs gate + SoA assert), `:2359,2360` (`mmv_moe_situ` gate). `mmv_eff`'s `(100..4000)` rewrite (`engine.rs:1786`) is dense-only — MoE never passes through it; leave it.
- Runtime MoE dispatch: `mmv_moe` / `mmv_moe_situ` (`engine.rs:2284-2384`) — tuned choice → pipeline via `mmv_pipe`/`mmv6_choice_situ`; `mmv6_min_wgs` (L-025) may lower the waves digit at dispatch time (keeps flags — must also keep the new sgn bit).

## 5. The change

### 5.1 Cold timing (`tune.rs`, MoE keys only)

1. **Flush primitive**: new `engine/shaders/ic_flush.comp` — local_size 64, reads `p.n` bytes of a `Place::DeviceOnly` scratch as `u64` words, XOR-accumulates per workgroup, `imageAtomicAdd`-free single `u64` sum at `p.out` (guard `gl_GlobalInvocationID.x == 0` add) so the loads cannot be DCE'd. Reads (not writes) chosen: IC allocates on read on RDNA2 (membw baseline doc), and read-only cannot dirty the model's lines' writebacks. Grid `n/64 KiB` workgroups.
2. **`Rec` execution barrier**: `vkCmdPipelineBarrier` (ALL_COMMANDS→ALL_COMMANDS, no memory deps, empty `memoryBarrierDependencies`) after each flush dispatch and before the next candidate dispatch *inside the timed CB* — two compute dispatches in one CB may overlap on RDNA otherwise, which would let a candidate's first reps run while the flush is still streaming. (No shader change; `gpu.rs` `Rec` gains `fn barrier(&mut self, g)`.)
3. **Timing loop** (`tune_one`, only when `moe && cold_on`): allocate `flush = arena.alloc(g, FLUSH_BYTES)` where `FLUSH_BYTES = 256 MiB` default (`CHERRY_TUNE_FLUSH_MIB`, floor 144 MiB = IC + 16), falling back 256→192→144→**warm fallback with `eprintln!("tune: no IC flush scratch, warm ranking")`** if allocation fails mid-boot. Per candidate, ONE CB records 8 × [flush dispatch (tag `"icf"`) + barrier + candidate dispatch (tag `"cand")], submit, wait, `per = prof["cand"].ns / prof["cand"].cnt` (flush excluded by tag). The 8 reps keep the ranking statistic (mean); rep 1 is no longer the only cold one, matching the runtime regime.
4. `cold_on = std::env::var("CHERRY_TUNE_COLD").map_or(true, |v| v != "0")` — escape hatch keeps the old loop reproducible (paired A/B of the tuner itself). Applies to `moe == true` **including the `situ` key** (`tune_one(…, situ=true)` is MoE gate_up); `t.soa` MoE keys (they are `moe`) get the same treatment. Dense keys byte-identical timing (their tuned values must not churn without cause).
5. Tune-cost budget: ~80 candidates × 8 reps × ≈ 0.55 ms flush ≈ 0.35 s per MoE key, ~6–10 live MoE keys ⇒ ≤ ~4 s extra on the lazy re-tune boot. Acceptable; log per-key wall time in the LOG entry.

### 5.2 SGN=1 candidate (MoE, IQ2/IQ3 formats)

- Generation: in the `mmv6_cand` loop, when `matches!(t.fmt, 6..=9) && t.soa.is_none() && moe` (7b-style scope discipline: MoE only first; dense and SoA keys are follow-ons — SoA's `gd`/`group_dot_soa` sign path gets its own bit-identity evidence before opening), push `c = 2000 + flags*100 + waves` over the same flags/waves as the 3000-range set.
- **Why 2000, not flags-bit-8:** `flags | 8 ≥ 8` would encode `3800..4599`, colliding with mmv7's `4000+w` range — the encoding is unextensible in place. 2000..3000 is unused and sits below 4000; every gate at §4 gets the new range.
- Decode: `tune.rs::mmv6_choice_s` handles both bases: `sgn = if c >= 2000 && c < 3000 { 1 } else { 0 }`; flags/waves digits decode identically. `gpu::mmv6_spec_full` gains a trailing `sgn: u32` parameter placed at spec index 7 (`constant_id 7`); every current caller passes `0` (call sites: `tune.rs` choice path + `selftest.rs:325/427` sweeps — the sweeps extend the arm list instead).
- `mmv6_min_wgs` (`tune.rs:34`): family test → `(2000..3000) || (3000..4000)`; `keep = c - wv` already preserves the base, so the waves-lowering stays correct.
- `engine.rs`: `:1820` `else if ch >= 2000 && ch < 3000 { mmv6_choice(...) }` ahead of the `>= 100` mmv4 branch (mmv4 codes never exceed 164); `:2310/2359` min-wgs gates → family helper; `:2313` SoA assert unchanged (SoA can only hold 3000-range codes by construction); `:2360` situ family gate widened.
- `mmv6.comp` / `mmv6_moe_dedup.comp`: no source change — SGN arms already implemented and selftested for the dense class; MoE gate_up situ arms get their bit-identity evidence in G1. `mmv6_spec_full` doc comment updated (`gpu.rs:706-711`) with the sgn axis.

### 5.3 Version bump

`tune.rs:143`: `CANDIDATES_VERSION: u32 = 25` + doc line: *"25: MoE candidates timed with the Infinity Cache flushed between reps (256 MiB read sweep, `CHERRY_TUNE_COLD=0` opts out; dense keys keep the warm loop), plus `SGN=1` (sign into the grid value) mmv6 arms at 2000+flags·100+waves for MoE fmt 6–9 — bit-identical arms, cold-ranked."* The bump invalidates every cached key once (v24 map stays in the JSON, unreferenced).

## 6. Verification protocol (ROI #8, gate order)

- **G0 build**: `cargo build --release` (build.rs compiles `ic_flush.comp`; `glslc`/`spirv-val` on it, vulkan1.3).
- **G1 bit-exactness (candidate arms)**: extend the existing sweeps, do not add new fixtures formats:
  - dense `mmv6-vars` (`selftest.rs:325-345`): add `sgn ∈ {0,1}` to the arm matrix for fmt 6–9 — require **0 bit-differences** against the canonical spec;
  - MoE `situ` variants (`selftest.rs:423-433`, real gate_up weights, TOP_K=8 grid): add `sgn ∈ {0,1}` arms — bitwise vs the unfused reference;
  - a MoE down arm (`moe=1, situ=0`, f10/f11 + f6..9, ids fixture like `tune_one`'s): sgn 0/1 bitwise-identical.
- **G1b flush probe**: `selftest --filter tunecold`: time `ic_flush` at 256 MiB — require ≥ 400 GB/s effective read (sanity that the sweep really streams DRAM, IC evicted); time one fixed mmv6 MoE dispatch with and without flush — report the warm/cold ratio (informational, expect ≥ 1.3× on the 16 MiB/arm set).
- **G2 oracle on the re-tuned build** (fresh cache — the bump does it; keep the v24 JSON as `*.v24.bak` for the choice diff):
  1. Boot once on the production recipe; dump the MoE key choices; diff vs v24 — record which keys moved family (mmv3↔mmv6) or arm (waves/flags/sgn/cold-rank flip).
  2. `spec-check "$REF/short.tokens" "$REF/long.tokens" --widths 0,1,2,3,4,7` + deep32768 `--widths 0,3` + `k2_gate.sh` across the deployed KV recipes: **0 mismatches**; max |dlogit| ≤ baseline-parity value.
  3. KL: `forward` dumps on the golden corpora (greedy and one fixed-seed sampled corpus) vs the deployed baseline dumps; `sparse_eval.py kl --ref … --cand …`: **top1 = 1.0, kl_max = 0** whenever every changed key stays inside the mmv6 family (bit-identity proven at G1); if any key crossed families, fall back to the standard regeneration oracle: mean KL ≤ the current bundle tolerance, token streams identical on both corpora, 0 spec-check mismatches — and prefer the runner-up candidate if the cross-family flip is what breaks it (record it; do not hand-edit the JSON).
- **G3 paired cold wall A/B** — the ROI's decision gate:
  ```bash
  # A: current build + v24 warm cache;  B: v25 build + fresh cold cache
  for i in 1 2 3; do
    "$BIN_A" bench-ram 32768 --steps 128 --warm 16   # A
    "$BIN_B" bench-ram 32768 --steps 128 --warm 16   # B   (interleaved within one exclusive-GPU session)
  done
  ```
  Per-arm medians; **keep threshold: B ≤ A − 0.30 ms/step at `bench-ram 32768` AND B ≥ A − 0.05 ms/step at the served 2040 greedy decode cell** (the warm-IC regime must not regress, per the dead-end lesson: cold ranking may cost warm shapes — dense keys untouched guards this). Also record `AUX_PROF=1` `moe_gate_up`/`moe_gate_up_situ`/`moe_down` GPU ms/step per arm (kernel-level attribution). If B fails: `CHERRY_TUNE_COLD=0` rerun isolates whether SGN arms or cold ranking caused it; record the rejection in kernel-kb and either land the sub-arm that wins alone or revert all of §5.
- **G4 land**: `e2e_stress --only 11`, deploy + `:8088` gates, `journalctl -k` clean, kernel-kb record (one per arm set: cold-ranking, SGN) + `LOG.md` entry with the choice-diff table and both A/B medians.

---

## 7. File-level change list (both ROIs)

| File | Change |
|---|---|
| `engine/src/engine.rs` | 7a: `handoff_on` default flip (`:5795`) + doc. 7b: `handoff_mode(params)` refactor; `segment_cb`/`record_into` `dev: u8` (2/4); H2S dispatch arm; ROI8: mmv6-family range helper at `:1820/2310/2313/2359/2360`. |
| `engine/shaders/dspark_handoff.comp` | 7b: `MODE 4` H2S (u64 `exp64`, sampler mirror, push extension). |
| `engine/src/gpu.rs` | 7b: probe + enable `float64` device feature. ROI8: `mmv6_spec_full(..., sgn)`; `Rec::barrier`. |
| `engine/src/tune.rs` | ROI8: v25 bump + doc, SGN candidate gen + 2000-range decode, cold loop (`CHERRY_TUNE_COLD`, `CHERRY_TUNE_FLUSH_MIB`), `mmv6_min_wgs` family widening. |
| `engine/shaders/ic_flush.comp` | new (ROI8). |
| `engine/src/selftest.rs` | 7b: `exp64` + H2S mirror fixtures; ROI8: sgn arms in both var sweeps + MoE down arm; `tunecold` flush probe. |
| `src/serve.rs` | 7b: consult `handoff_mode`; sampled rounds route through `spec_round_begin/end` when Sampled. |
| `src/main.rs` | 7b: `spec-check --temperature/--top-p/--seed` sampled parity mode; gate harness gains the `CHERRY_SPEC_HANDOFF=0` escape cell (7a). |
| `engine/LOG.md`, `kernel-kb/records/*` | entries per gate order; both dead-end cross-refs (`deadends.md:34` honored: no candidate deletion). |

**Out of scope / explicit non-goals:** router_fused / ctrl_packed defaults (untouched L-027 opt-ins); 7b-ii Dflash2-sampled device q; SGN=2 (8 KiB LDS table, budget risk, unmeasured benefit); SGN for dense or SoA keys; dense cold timing; wave32 variants.
