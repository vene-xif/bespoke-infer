# Strata study 01 — why our speculative round is longer than Strata's

Read-only study, 2026-11-14 (forked session; nothing run on VENE's GPU). Sources: Strata
`/mnt/chonker/projects/strata` @ ffa80d73 (`src/program/generate.cpp`, `include/strata/spec/window_rule.hpp`,
`src/core/mtp.cpp`, `src/kernels/cuda/sampler.cu`), Strata's parity config and log
(`/mnt/barbara/bespoke/parity/wrap/strata-nsys.json`, `strata-nsys.log`), our `sdk/serve/src/server.rs`,
`cores/vene-flashnext-cuda/src/main.rs`, profile metadata `/mnt/barbara/bespoke/prof/{strata-1113dec,bespoke-1114dec}`.

## 1. "Per round" is the wrong unit

Same 512-token sampled decode at 8k (profile points files):

| | ours (11-14) | Strata (11-13) |
|---|---|---|
| rounds | 212 | 275 |
| drafts per round | 2.06 | 1.23 |
| rows verified per round | 3.06 | 2.23 |
| draft acceptance | 0.69 | 0.70 |
| tokens per round | 2.42 | 1.86 |
| ms per round | 36.5 | 23.8 |
| **ms per output token** | **15.1** | **12.8** |

The real gap is ~18 % per token, not ~53 % per round. Kernel time per token: ours ~14.1 ms, Strata ~12.6 ms (after
removing its 2.3 ms per round spin-wait on CPU experts) — ~12 %; the rest is our host idle (~1 ms per token).
(The earlier claim "same rounds per text as Strata" was wrong for these runs.)

## 2. Why our windows are longer: three policy differences (format-independent)

The profiled requests are **sampled** (temperature 1.0, top-p 0.95, top-k 20; `tools/prof_points.py`).

| | Strata (as configured for parity) | ours |
|---|---|---|
| window cap | `--spec 4` = **window of 4 rows = at most 3 drafts** (log: "MTP windows up to 4 tokens"); `window_rule.hpp: while (T < cap && dprob[T-1] >= min_p) ++T` | `BESPOKE_SPEC_K=4` = **up to 4 drafts = 5 rows** (`main.rs spec_k`) |
| gate quantity | draft head's top probability, softmax over the **full draft-head vocab** (106,299; `row_top_prob` in `mtp.cpp`) | softmax over the **top-32 candidates only** (`server.rs`: `1/z` with z summed over the 32 logits) — never smaller than the full-vocab value, so the gate passes more often |
| draft token, sampled requests | **greedy** (argmax): STRATA_SPEC_PROB / STRATA_SPEC_COUPLED are off (no "probabilistic" / "coupled" line in the log); acceptance = target sample equals the draft | **sampled from q** (top-32 filtered by the request's sampler) with min(1, p/q) acceptance, residual resample |
| gate threshold | `--spec-min-p 0.70`, from the first draft (T can stay 1) | `BESPOKE_SPEC_PMIN=0.7`, from the first draft — same |

Effects: the cap alone removes our 4th draft; the top-32 normalisation inflates every gate test (most when the head's
distribution has a long tail). Both lengthen our windows. Acceptance rates are nevertheless equal (0.69 / 0.70).

Not a difference: `STRATA_SPEC_COST` (a cost-aware window, `policy.observe_probs`) exists but is opt-in and was
**off** in the parity config.

## 3. Why longer windows hurt us more than they would Strata

An extra verify row costs us ~4 ms (single-row step graph ~17.7 ms; verify of ~3.4 rows ~31 ms, graph-level trace
2026-11-14). Each row brings its own ~10 experts per layer (union ~25 at 3 rows): expert GEMV time and cache misses
grow ~linearly with rows, and our EXL3 expert GEMV is trellis-decode bound per expert (does not amortise across
different experts). So window length is a bigger lever for us than for Strata — in either direction: whether a 4th
draft pays depends on our marginal row cost vs. the marginal accepted token, which must be measured, not copied.

## 4. Drafting: one device chain vs. a host round trip per draft

Strata `MtpDrafter::chain_launch` launches the round graph and every step graph back to back (`cudaGraphLaunch`
round_exec_[T], then step_exec_[1..n_out-1]) on the drafter's stream with **no host decision between drafts**; the
window size is chosen afterwards from the chain's probabilities (`choose_window`). Ours (`server.rs`, sampled path)
calls `draft_topk` per draft: one MTP graph + a device-to-host copy + a host softmax/gate per draft. Graph-level trace:
~2.9 drafts per round × ~0.88 ms plus gaps; total between verifies 6.0 ms per round (drafts 2.6, copies 1.1, idle
2.3). Strata computes up to 3 drafts even when the gate later discards some (a draft step is cheap next to a row).

## Recommendations for the implementing session (measure each; exactness is unaffected by any of these)

1. **Gate on the full-vocab probability** (or on the true head distribution, not top-32): Strata parity. Exact
   (only the window length changes).
2. **Window cap = Strata's: at most 3 drafts** (`BESPOKE_SPEC_K=3`) — then A/B 3 vs 4 drafts per token, since our
   marginal row cost differs from Strata's.
3. **Chain the drafts on the device**: launch draft 1..k graphs back to back, read all (token, prob) pairs once,
   pick the window on the host. Removes ~2 host round trips per round.
4. Optional parity check: greedy drafts with exact-match acceptance for sampled requests (Strata's default) vs our
   q-sampled drafts with min(1, p/q) — ours should accept at least as often; confirm on the same seeds.
5. Later: Strata's opt-in cost-aware window (`STRATA_SPEC_COST`, `spec/policy`) is worth reading — it is the
   principled version of 2.

Metric for all: **ms per output token** on sampled serving at 8k / 32k, not ms per round.

---

# Implementation plan (draft, for the implementing session)

Order: **0 → 1 → 2 → 3 → 4a → 4b**. Each step is exact (output distribution unchanged) and goes behind an env switch
with the old behaviour one flag away; judge each by **ms per output token**, sampled serving (temperature 1.0,
top-p 0.95, top-k 20 — `tools/prof_points.py`'s SAMPLING) at 8k and 32k, plus kd.sh greedy fingerprints (greedy
requests must stay bit-identical through all of this: they use `backend.draft()`, which only 2 touches).

File references are as of this study (`cores/vene-flashnext-cuda/engine/src/flashnext.rs`, `…/src/main.rs`,
`sdk/serve/src/server.rs`, `sdk/serve/src/lib.rs`, `sdk/sample/src/lib.rs`).

## Step 0 — measure the host gaps first (no code)

The 2.3 ms per round of GPU idle between verifies has several host candidates; the timers already exist:

```bash
BESPOKE_HOST_TIME=1 <serve or gpu-spec-eval at the serving config, sampled>
```

prints, per 64 / 256 calls: `[step_multi2] host prep / launch / GPU wait / logits copy`, `[mtp draft] run / top-k
copy`, and the MTP expert-cache bookkeeping time (`mtp_run`, offset 0: two `clone_dtoh`, `cache.update`, one
`memcpy_htod`). Also per draft: `draft_topk` clones `self.toks` and computes + prefetches n-gram rows on the host
(`main.rs` GpuBackend::draft_topk). Record which of these carry the idle: 4a removes the draft-side ones, not
`step_multi2`'s host prep (per-row `row_f32` + `ngram.row` reads before the verify launch — if that is large, it is a
separate item: stage those rows while the drafts run).

## Step 1 — gate on the full draft-head probability (Strata parity)

Today (sampled path): `mtp_draft_topk` sets `mtp_mode = 2` under pick2 (top-32 only); the server computes the gate as
`1 / Σ_{top-32} exp(l − l_max)` — an over-estimate. `argmax_final` already computes the full-vocab value
(`out_f = 1 / Σ_all exp(l − m)`, written to `mtp_pick_f`); under pick2, `mtp_mode = 0` runs both argmax and top-32
(`mtp_body`: `if mtp_mode != 2 { argmax } if mtp_mode != 1 { topk32 }`), graph bucket `(!dense) + 2 * 0` exists.

Engine (`flashnext.rs`):

```rust
/// MTP draft's top-32 (token, logit) pairs, descending, and the draft head's full-vocab top probability
/// (Strata's --spec-min-p gate quantity; row_top_prob over the whole head).
pub fn mtp_draft_topk_p(&mut self, next_token: u32, offset: usize) -> Result<(Vec<(u32, f32)>, f32)> {
    self.mtp_mode = 0; // pick2: argmax + prob AND top-32
    self.mtp_run(next_token, offset, true)?;
    let s = self.gpu.stream.clone();
    let (ids, vals) = (s.clone_dtoh(&self.mtp_tk_ids)?, s.clone_dtoh(&self.mtp_tk_vals)?);
    let ptop = s.clone_dtoh(&self.mtp_pick_f)?[0];
    let c = ids.into_iter().zip(vals).filter(|(i, _)| *i >= 0 && *i != 0x7fffffff).map(|(i, v)| (self.dmap(i) as u32, v)).collect();
    Ok((c, ptop))
}
```

(`mtp_run` with `greedy_only = true` already reads `mtp_pick_i/f` back in the graph branch — fold the extra read in
there instead of a third `clone_dtoh` when tidying.)

Backend trait (`sdk/serve/src/lib.rs`): add

```rust
/// As draft_topk, plus the drafter's top probability over its whole vocabulary (the --spec-min-p gate).
fn draft_topk_p(&mut self, prev: u32, offset: usize) -> anyhow::Result<Option<(Vec<(u32, f32)>, f32)>> {
    Ok(self.draft_topk(prev, offset)?.map(|c| {
        let m = c.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = c.iter().map(|x| (x.1 - m).exp()).sum();
        (c, 1.0 / z) // fallback: the old top-32 estimate
    }))
}
```

GpuBackend (`main.rs`) overrides it with the n-gram prefetch of `draft_topk` + `eng.mtp_draft_topk_p`.
Server (`server.rs`, sampled loop): call `draft_topk_p`, gate on the returned `ptop` when `BESPOKE_SPEC_GATE` is
unset or `full`; `BESPOKE_SPEC_GATE=top32` keeps the old rule. Exact: only the window length changes.

## Step 2 — window cap: at most 3 drafts (Strata `--spec 4`)

`main.rs` GpuBackend::spec_k: default `4` → `3` (`BESPOKE_SPEC_K` keeps overriding). Comment: Strata's `--spec N` is
the window (1 + N−1 drafts), ours counts drafts. Then A/B `BESPOKE_SPEC_K=3` vs `4` **after** step 1 (the gate
change alone shortens windows; the cap's effect depends on it). This also changes greedy windows (`draft()`), so
greedy fingerprints change only in round structure, not tokens — check token fingerprints, not round counts.

## Step 3 — greedy drafts for sampled requests (Strata's default), point-mass q

Strata (STRATA_SPEC_PROB / _COUPLED off, as in the parity config) drafts the argmax for sampled requests and accepts
when the target's sample equals the draft. In speculative-sampling terms that is q = δ(d): accept with probability
p(d), on rejection draw from p with d removed. Our server already handles point-mass q (lookup drafts:
`qs = drafts.iter().map(|&d| vec![(d, 1.0f64)])`), and its residual `max(0, p − q)` is exactly "p without d".

Server, sampled loop, under `BESPOKE_SPEC_DRAFT=greedy` (default after A/B; `sample` = today's q-sampled drafts):

```rust
let Some((c, ptop)) = backend.draft_topk_p(prev, j)? else { break };
if c.is_empty() || ((j > 0 || cut_first) && spec_pmin > 0.0 && ptop < spec_pmin) { break; }
let (d, q) = if greedy_drafts {
    let d = c[0].0;                        // top-32 is descending, ties by lower id = argmax_final's tie rule
    (d, vec![(d, 1.0f64)])
} else {
    let q = crate::sampler::dist_from_cands(&c, &job.params);
    (crate::sampler::draw(&q, crate::sampler::uniform(job.params.seed ^ SALT_D, dpos)), q)
};
```

Why: (a) Strata parity; acceptance was equal in the profiles (0.70 vs 0.69), so expect no loss — verify on the same
seeds; (b) it makes each next draft a pure device function of the previous one (argmax), which is what lets 4b chain
the drafts without sampling on the device. Exactness: unchanged (point-mass speculative sampling is exact).

## Step 4a — lean host loop for chained greedy drafts (no graph changes)

New engine entry: one call drafts up to `k` greedy tokens, gating on the device-computed full-vocab probability,
without per-draft allocation, top-32 kernels or extra copies.

```rust
/// Up to `k` greedy MTP drafts after `first`, stopping before the first whose full-vocab probability is below
/// `pmin` (Strata choose_window). Returns (token, prob) of the kept drafts.
pub fn mtp_draft_chain(&mut self, first: u32, k: usize, pmin: f32) -> Result<Vec<(u32, f32)>> {
    self.mtp_mode = 1; // pick2: argmax + full-vocab prob only (no top-32)
    let mut out = Vec::with_capacity(k);
    let mut prev = first;
    for j in 0..k {
        let r = self.mtp_run(prev, j, true)?; // [mapped id, prob]
        let (t, p) = (r[0] as u32, r[1]);
        if p < pmin { break; }
        out.push((t, p));
        prev = t;
    }
    Ok(out)
}
```

and in `mtp_run`: (i) replace the two `clone_dtoh` of `mtp_pick_i` / `mtp_pick_f` with one `memcpy_dtoh` of a
2-element pinned buffer written by a captured 8-byte D2D copy (one sync, no Vec allocs); (ii) **defer the offset-0
expert-cache bookkeeping** until after the chain: capture a D2D copy of `route_idx[lm*nr..(lm+1)*nr]` and
`stage_rec[lm*nr..]` into side buffers inside draft 0's graph and run `cache.update` once after the last draft (drafts
1.. already "reuse it"; residency only changes where identical weight bytes are read from, so results are
unchanged). Backend: `fn draft_chain(&mut self, last: u32, k: usize, pmin: f32) -> Result<Option<Vec<u32>>>`
(default `None`), GpuBackend prefetches all drafts' n-gram rows once after the chain. Server: in greedy-draft mode
call `draft_chain` once instead of the per-draft loop, `qs` = point masses.

Expected: removes the per-draft top-32 kernels (2 launches + 256 B copies), one sync and the bookkeeping from
between drafts. Measure with step 0's timers.

## Step 4b — the whole chain as one graph with conditional nodes (Strata chain_launch equivalent)

Strata launches round + step graphs back to back and decides the window afterwards (`MtpDrafter::chain_launch`;
it always computes the drafts). For us a draft costs ~0.88 ms, so computing gated-out drafts would cost more than
the gaps it saves → use CUDA **conditional IF nodes** (CUDA ≥ 12.4; VENE has 13.2): draft j+1 runs only if draft j
passed the gate, decided on the device. One `cudaGraphLaunch` + one sync per round's drafting.

New device pieces (`kernels/flashnext.cu`):

```cuda
// Next draft's input embedding from the previous pick, read from the pinned, device-mapped embed table (bf16 → f32,
// exact: same values as Checkpoint::row_f32). dvocab: draft-head subset → token id (nullptr: identity).
extern "C" __global__ void emb_gather_bf16(const unsigned short* __restrict__ table, const int* __restrict__ pick,
                                           const int* __restrict__ dvocab, int h, float* __restrict__ out)
{
    int id = pick[0];
    if (dvocab != nullptr) id = dvocab[id];
    const unsigned short* r = table + (size_t) id * h;
    for (int i = threadIdx.x; i < h; i += blockDim.x) out[i] = __uint_as_float((unsigned) r[i] << 16);
}

// Record draft j's (id, prob) and open the next draft's IF node when it passes the gate.
extern "C" __global__ void mtp_chain_gate(cudaGraphConditionalHandle next, const int* __restrict__ pick_i,
                                          const float* __restrict__ pick_f, const int* __restrict__ dvocab,
                                          int j, int k, float pmin, int* __restrict__ out_i, float* __restrict__ out_f)
{
    int id = pick_i[0];
    if (dvocab != nullptr) id = dvocab[id];
    out_i[j] = id;
    out_f[j] = pick_f[0];
    cudaGraphSetConditional(next, (pick_f[0] >= pmin && j + 1 < k) ? 1u : 0u);
}
```

(pmin as a kernel argument bakes it into the graph: key the graph by (k, pmin bits, dense bucket), or read pmin from a
device scalar.) If the embed tensor is F16 in some checkpoint, a `__half2float` variant. Table: copy
`model.embed_tokens.weight` once into `cuMemHostAlloc(DEVICEMAP)` (≈1.27 GB host for 248,320 × 2,560 bf16; the
file mmap itself cannot be relied on for `cuMemHostRegister`), device pointer via `cuMemHostGetDevicePointer`
(UVA: same address). VRAM cost: the 106k-entry dvocab table (0.4 MB) only.

Host staging: per-draft positional scalars in pinned slots `prm_chain_host[j * 8 ..]` (p = pos − 1 + j, same rules as
`mtp_run`), written before launch; `mtp_body` gets a `slot: usize` argument so its captured `cp(prm_dev ← prm_host)`
reads slot j. Draft 0's embedding comes from `emb_host` as today; drafts ≥ 1 from `emb_gather_bf16` into `emb_dev`
(replacing the HtoD copy in the body when `slot > 0`). `ensure_kv(pos − 1 + k)` before launch. The chain
crossing `indexer_budget` (dense → sparse) mid-chain: fall back to 4a for that round (rare).

Capture (raw driver API through `cudarc::driver::sys`; sketch, error checks elided):

```rust
// graph G: memset(out_i, -1); [body 0; side copies of draft 0's routes/stage_rec; gate 0 → h1]
//          IF(h1) { emb_gather; body 1; gate 1 → h2; IF(h2) { … } }
let mut g = null_mut(); cuGraphCreate(&mut g, 0);
// handles live in the graph that owns the IF node (nested bodies get their own)
let mut h1 = 0; cuGraphConditionalHandleCreate(&mut h1, g, ctx, 0, 0);
cuStreamBeginCaptureToGraph(s, g, null(), null(), 0, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
  /* memset out_i; mtp_body(slot 0); side copies; launch mtp_chain_gate(h1, …, j=0, …) */
  let (mut st, mut deps, mut n) = (…); cuStreamGetCaptureInfo_v3(s, &mut st, null_mut(), null_mut(), &mut deps, null_mut(), &mut n);
  let mut np: CUgraphNodeParams = zeroed();
  np.type_ = CU_GRAPH_NODE_TYPE_CONDITIONAL;
  np.conditional.handle = h1; np.conditional.type_ = CU_GRAPH_COND_TYPE_IF; np.conditional.size = 1; np.conditional.ctx = ctx;
  let mut node = null_mut(); cuGraphAddNode_v2(&mut node, g_capturing, deps, null(), n, &mut np);
  cuStreamUpdateCaptureDependencies_v2(s, &node, null(), 1, CU_STREAM_SET_CAPTURE_DEPENDENCIES);
cuStreamEndCapture(s, &mut g);
let body1 = np.conditional.phGraph_out[0]; // capture draft 1 into it (recursively for 2..k−1):
let mut h2 = 0; cuGraphConditionalHandleCreate(&mut h2, body1, ctx, 0, 0);
cuStreamBeginCaptureToGraph(s, body1, null(), null(), 0, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
  /* emb_gather; mtp_body(slot 1); mtp_chain_gate(h2, …, j=1, …); add IF(h2) node as above */
cuStreamEndCapture(s, …);
// … then cuGraphInstantiateWithFlags(&mut exec, g, CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
```

Risks to check first (cheap spike before the full port): (1) stream-ordered `tmp::` allocations inside conditional
bodies (mem-alloc nodes in conditional bodies are **not allowed** in CUDA 12.x conditional graphs — if still true in
13.2, the MTP body's temporaries must move to persistent buffers for the chained variant); (2) cudarc event tracking
(`memcpy_dtod`, slice read/write events) inside a body captured with `BeginCaptureToGraph`; (3) the KV-streaming
calls in the MTP layer's attention at varying p within one graph (the existing per-bucket MTP graph already replays
at varying p, so expected fine). If (1) bites, 4a + a persistent-buffer refactor of `mtp_body` is the fallback, and
4b becomes a separate item.

After 4b the round's drafting is: stage k slots + one graph launch + one sync + one 64-byte copy of (ids, probs),
then `cache.update` from the side buffers, then the verify.

## Verification checklist (each step)

- Greedy: kd.sh token fingerprints unchanged (8k 37261ee9…, 32k 897d5e55… at the current build).
- Sampled: same seeds, accepted-per-draft rate within noise of before (steps 1–3), output distribution sanity: the
  KL harness on decode is unaffected (no numerics change); for step 3 a χ² check of first-token frequencies over
  many seeds vs plain sampling is the cheap exactness test.
- Report: ms per output token, drafts per round, rows per round, accept rate, at 8k and 32k; in the cuda LOG and
  decisions.jsonl.

---

# Research round: what else can improve the MTP drafter (5 Haiku agents, claims checked)

2026-11-14. Five read-only agents: literature, Strata's MTP source, our draft path, a cost model, draft-step
efficiency. Below: what survived checking. Agent numbers that contradicted our measurements were discarded (e.g.
"MoE 2–5 ms per draft" vs 0.88 ms measured for the whole draft; "rollback restore 10–20 ms" vs 0.87 ms per round
measured; "3-layer MTP" — there is one MTP layer; "q8 experts 2× faster" — q8 doubles the bytes).

## A. Verified Strata facts (source-checked)

| What | Where | Default | Ours |
|---|---|---|---|
| **All 512 MTP-layer experts resident in VRAM**, own `cudaMalloc` (675 MiB, ≈2.3 bpw blob format), loaded once | `src/core/mtp.cpp` ~330–350 ("the 512 experts do not fit in VRAM") | on | MTP experts go through the shared expert cache: misses, staging, `cache.update` bookkeeping after draft 0 |
| Drafter on a **highest-priority stream** | `mtp.cpp` ~477–483 `STRATA_MTP_PRIORITY` | on | same stream as everything |
| Draft K/V catch-up for accepted rows only | `mtp.cpp` ~70 `STRATA_MTP_CATCHUP_ALL` (opt-in all rows) | accepted only | same (`mtp_kv_rows` for keep−1 rows) |
| Chain = round graph + step graphs back to back, per-step events (`chain_early_`) so the host can read early drafts without waiting for the chain | `mtp.cpp` ~1981–2008 | on | one graph + sync per draft |
| Cost-aware window with EMA cost tables per window size and context bucket (<6k / <24k / ≥24k), also arbitrating MTP vs prompt-lookup | `src/spec/draft_policy.cpp`, `window_rule.hpp` (`STRATA_SPEC_COST`) | **off** | — |
| Prompt lookup (`--lookup-max-t 12`, suffix drafter + DraftPolicy) | generate.cpp | **on** in parity config | `BESPOKE_LOOKUP=1`, **off** by default |
| Draft head 106k subset, q4 (ours is the same Strata-derived head: `strata-106k-q4.bdh`) | `mtp.cpp` ~1350–1380 | — | same head |

## B. Ranked candidates (exact = output distribution unchanged; only acceptance / speed move)

1. **Window rule from a cost model, not a fixed p threshold** (cost-model agent; literature: SpecDec++, DISCO,
   GammaTune). Draft j pays iff P(chain accepted through j) × (ms per token) ≥ c_row + c_draft. Today ≈
   (4 + 1.4) / 15 ≈ 0.36 on the **cumulative** product of draft probabilities → in practice 2–3 drafts; the threshold
   falls as rows get cheaper (at c_row ≈ 2 ms, 3 drafts pay). Implement as `while Π p_i ≥ θ` with θ from measured
   costs (EMA, per context bucket — Strata's policy shape). Prerequisite: **check calibration** of p_top on our logs
   (per draft: p_top vs accepted) — the agents' citation for "P(accept) ≈ p_top" was wrong; it is an assumption.
   Exact. Effort low. Supersedes plan step 2's fixed cap as the end state.
2. **Make the MTP layer's experts resident and cheap** (Strata parity, verified). One layer × 512 experts
   (2560 × 640 × 3): ≈ 1.26 GB at 4 bpw, ≈ 1.0 GB at our 3.18 bpw, 675 MiB in Strata's format. Removes MTP misses,
   staging and the offset-0 `cache.update` from the draft path, and makes the 4b graph chain simpler (no expert-cache
   state in the loop). Option: store them in a bandwidth-bound format with a cheap decode (the MTP layer is separate
   tensors; its accuracy only moves acceptance, not output) — e.g. q4 + dp4a. Exact. Cost: ~0.7–1.0 GB of expert
   cache. Effort medium.
3. **Smaller draft head** (FR-Spec arXiv 2502.14856, VocabTrim arXiv 2506.22694 — both report ~75 % head reduction at
   small acceptance cost; neither measured on our workloads). Our head GEMV is already bandwidth-bound (106k × 2560 at
   ~4.5 bpw ≈ 153 MB in 199 µs ≈ 770 GB/s), so a 32k head ≈ 1/3 the bytes ≈ −130 µs per draft. Build the subset from
   the target model's own generations on our workload corpus (agent code / chat / ja); measure acceptance vs 106k.
   Exact. Effort medium (offline tooling + reuse the head loader).
4. **Fused head GEMV + argmax** (FlashSampling arXiv 2603.15854, unverified for our shapes): saves only the pick
   kernels (~30 µs per draft) since the GEMV is bandwidth-bound. Low priority; do after 3.
5. **Drafter on a high-priority stream / overlap with the verify** (Strata parity): small alone; matters once drafts
   and verify can overlap (pipelined windows). After 4a/4b.
6. **Prompt-lookup on by default for parity runs** (`BESPOKE_LOOKUP=1`): Strata runs it in the parity config; our
   comparison is currently MTP-only vs MTP+lookup. A/B it on W1–W5 (code / agent workloads gain most). Exact.
7. **Fewer experts in the MTP layer only** (MoE-Spec arXiv 2602.16052 idea applied to the *drafter*): e.g. top-4 of
   10 in the draft layer — exact (only acceptance changes); measure acceptance. **Not** in the verify pass: capping
   experts there changes the target model's output (approximate; KL-judged numerics change, not a free speedup —
   one agent mislabelled it exact).
8. **Fine-tune the MTP layer / head only** (self-distillation on the target's own outputs, SD² arXiv 2504.08838
   reports higher acceptance; unverified for us). Exact (drafter-only). Effort high (training pipeline). Later.

**Rejected for now:** tree drafting / tree verification (EAGLE-2/3, Medusa, SpecInfer). Cost model: at c_row ≈ 4 ms
a 2-branch first position is ~17 % slower than a chain; break-even needs c_row ≥ ~8 ms or much lower confidence.
Revisit only if rows get much more expensive. Chaining beyond 3 drafts: low expected value (0.7^4 ≈ 0.24).

Unverified citations from the agents (not checked): NeurIPS 2026 "information loss of MTP" poster, DraftExpert
(arXiv 2607.24434), MoESD (NeurIPS 2025), GammaTune (arXiv 2504.00030).

## C. Suggested order for the implementing session

Plan steps 0–1 → **B1** (cost-model window, after a calibration check) → 3 (greedy drafts) → **B2** (resident MTP
experts) → 4a/4b (chain) → **B3** (smaller head) → B6 (lookup A/B) → B7 → B4/B5 → B8.

---

# IMPLEMENTATION PLAN — biggest win first (supersedes the step order above)

## Ranking model (from our measurements, 8k, sampled)

Fit a round to the 11-14 profile: `round_ms ≈ F + c_row · (rows − 1) + c_draft · drafts_computed`, with c_row ≈ 4 ms,
c_draft ≈ 1.4 ms (0.88 GPU + host), rows 3.06, drafts computed ≈ 2.9 → **F ≈ 24 ms** fixed per round (17.7 ms
single-row step + rollback ≈ 1.3 + between-verify idle ≈ 2.3 + other fixed host work). Baseline **15.1 ms per output
token** (36.5 ms / 2.42 tokens).

Consequence that orders the plan: **our fixed per-round cost F is high, so long windows are (currently) good for
us.** Copying Strata's shorter windows (cap 3 + full-vocab gate) with F unchanged predicts ≈ 24 + 4·1.23 + 1.4·2 ≈
32 ms per round for ≈ 1.86 tokens ≈ **17 ms per token — worse**. So: cut F first, then pick the window by the cost
rule; do not copy Strata's window rule on its own.

| # | Item | Expected effect (ms / token, 8k) | Exact | Effort | Gate |
|---|---|---|---|---|---|
| W1 | Cut per-round fixed cost F: draft chain + host-gap removal (steps 0, 3, 4a; 4b later) | −0.6 to −1.2 (−4 … −8 %) | yes | med (4a) / high (4b) | greedy fingerprints; sampled same-seed accept rate |
| W2 | Resident MTP-layer experts (Strata parity) | −0.2 to −0.5 (misses + bookkeeping out of the draft path; enables 4b) | yes | med | fingerprints; VRAM budget |
| W3 | Cost-model window rule (cumulative Π p ≥ θ, θ = (c_row + c_draft) / ms_per_token from live EMA) | −0.3 to −0.8, sign depends on calibration | yes | low | calibration check first |
| W4 | Prompt-lookup drafts on (`BESPOKE_LOOKUP=1`, Strata parity) | 0 on prose; large on code / agent loops (unmeasured) | yes | low (flag + A/B) | W1–W5 serving A/B |
| W5 | Rollback cost (1.1 ms copies + ~0.4 ms replay per rejected round) | −0.3 to −0.5 | yes | high | fingerprints |
| W6 | Smaller draft head (32k subset) | ≈ −0.15 (−130 µs × 2.9 drafts per round) | yes | med | accept rate vs 106k |
| W7 | Draft layer top-k experts (e.g. 4 of 10, drafter only) | ≈ −0.1 to −0.2, acceptance risk | yes | low | accept rate |
| W8 | Fused head GEMV + argmax; drafter high-priority stream | ≈ −0.05 | yes | med | — |
| W9 | Fine-tune MTP layer / head (self-distillation) | acceptance ↑ (unquantified) | yes | high | later |
| — | Parity-only gate fix (full-vocab p) + cap 3 | **+1 to +2 (worse) while F is high** — do only as part of W3 | yes | low | — |

Not on the list: tree drafting (≈ 17 % slower at c_row 4 ms); verify-pass expert capping (changes the target's
output: a KL-judged numerics change, not a speed trick).

## W1 — cut the per-round fixed cost (do first)

1. **Measure (half a day, no code):** `BESPOKE_HOST_TIME=1` on sampled serving at 8k → split the 2.3 ms idle into:
   step_multi2 host prep (per-row `ck.row_f32` + `ngram.row` before the verify launch), draft host overhead
   (`clone_dtoh` ×2–3 per draft, top-32 copy, `self.toks.clone()` + n-gram prefetch in GpuBackend::draft_topk),
   MTP bookkeeping (`mtp_run` offset 0: 2× clone_dtoh, `cache.update`, htod). Record in the cuda LOG. If verify host
   prep is ≥ 0.5 ms: stage the verify rows' embedding + n-gram rows into the pinned `emb_m_host` / `ng_m_host` slots
   **while the drafts run** (the draft tokens are known as each draft lands), so step_multi2 only launches.
2. **Greedy drafts for sampled requests** (plan step 3; Strata default; point-mass q, exact). Needed by 3 and 4.
3. **Lean chain, host loop (plan step 4a):** `Engine::mtp_draft_chain(first, k, gate)` with `mtp_mode = 1` (argmax +
   full-vocab prob, no top-32), one 8-byte pinned readback per draft (no Vec allocs), bookkeeping deferred to after the
   chain via captured side copies of draft 0's `route_idx` / `stage_rec`. Backend `draft_chain`; server greedy-draft
   branch calls it once. The gate inside `mtp_draft_chain` is W3's rule once W3 lands (pass a closure or θ), the
   current per-draft p ≥ 0.7 until then — **keep the current window length while measuring W1**, so W1's effect is
   isolated.
4. **Graph chain (plan step 4b)** after W2 (resident MTP experts remove expert-cache state from the loop; spike the
   conditional-node + temporaries question first, see 4b risks).

Gate for each sub-step: greedy fingerprints identical (kd.sh), sampled same-seed outputs identical to the previous
sub-step where the draft rule is unchanged (sub-step 2 changes draws by design → check accept rate and a χ²
first-token test instead); ms per output token at 8k / 32k.

## W2 — resident MTP-layer experts

- Allocate one device buffer for the MTP layer's 512 experts at load (`ExpertStore` ranges of layer `lm =
  num_hidden_layers`), copy once, and point the MTP layer's MoE descriptors at it (as the dense tensors are), bypassing
  `ExpertCache` for layer `lm`: no `stage_rec` / `moe_stage` for it, no `cache.update` in `mtp_run`.
- Size first: sum of `store.ranges[lm][e].1` over e (expect ≈ 1.0 GB at 3.18 bpw). The expert cache shrinks by that
  (≈ 480 slots of 2.07 MiB) — measure the hit-rate cost on the main layers at 8k / 32k / 512k-config; if it costs more
  than it saves, alternative: re-quantize only the MTP experts to a smaller bandwidth-bound format (Strata: 675 MiB) via
  the quant kit — acceptance-only effect, exact output.
- Expected: removes MTP misses (PCIe zero-copy reads) and the offset-0 bookkeeping (~0.3–0.5 ms per round, to be
  confirmed by W1.1's timers). Enables W1.4.

## W3 — cost-model window rule

1. **Calibration check (no code beyond a log line):** log per draft (p_top, accepted?) on sampled serving (W1–W5
   prompts); bin p_top in 0.05 steps → empirical P(accept | p_top). Also log per round (rows, round ms).
2. Rule: keep drafting while `Π_{i≤j} a(p_i) ≥ θ`, `a()` = the calibration map (identity if calibrated),
   `θ = (c_row + c_draft) / ms_per_token`, all three from EMAs of the live measurements (per context bucket < 6k /
   < 24k / ≥ 24k, Strata's buckets), cap 4 drafts (verify windows hold 8 rows). Seed θ ≈ 0.36 (today's numbers).
   Env: `BESPOKE_SPEC_RULE=cost|pmin` (pmin = today's rule).
3. Gate quantity: the full-vocab p (plan step 1) — it is the calibrated one; the top-32 estimate is biased upward.
4. A/B vs today's rule by ms per output token, 8k / 32k, after W1 (θ depends on F through ms_per_token).

## W4 — prompt-lookup parity A/B

`BESPOKE_LOOKUP=1` vs off on W1–W5 serving and the deep cases; Strata has it on (`--lookup-max-t 12`, windows up to 12
— ours up to `BESPOKE_LOOKUP_MAX` = 7, verify windows hold 8 rows). If it wins anywhere and loses nowhere, default on.
Cheap; can run any time in parallel with the code work (GPU time only).

## W5 — rollback

Today per rejected round: restore every recurrent buffer from the snapshot taken inside the verify graph (124 D2D
copies, 0.87 ms GPU), then replay the kept rows' GDN / PLE recurrences eagerly (~31 gdn_step + conv4_step launches);
the captured-graph version did not change ms per round (L-112: GPU work, not launch latency). Options, in order:
(a) restore only GDN / conv state of layers the replay touches and only the bytes that differ (check what
`state_bufs()` contains — if it includes buffers the replay fully rewrites, skip their restore); (b) have the verify
graph write each row's post-row GDN state to a per-row ring so rollback = pointer select / one copy of the kept row's
state, no replay (memory: GDN state per layer × rows; check size). Study Strata's undo (`verify.cpp`, "undo restores
everything it wrote") before choosing.

## W6 — smaller draft head

Offline tool (quant-kit style, reusable): run the target on the workload corpus, count generated-token frequencies
(FR-Spec / VocabTrim recipe), emit 16k / 32k / 64k subsets of the existing head (rows of `strata-106k-q4.bdh` or of
`lm_head`, q4), same `.bdh` format + `dvocab` map. A/B acceptance and ms per token vs 106k. Head GEMV bytes scale
linearly (106k ≈ 153 MB ≈ 199 µs).

## W7 / W8 / W9

- W7: `BESPOKE_MTP_TOPK=n` routes the MTP layer to its top-n experts (renormalised as the router does) — drafter only.
- W8: one-kernel head GEMV + argmax (block maxima in registers, final reduce in the existing `argmax_final`); drafter
  stream at high priority once drafts overlap the verify.
- W9: later; needs a training pipeline (self-distillation on the target's outputs).

## Reporting

Every W item: cuda LOG entry (ms per output token, drafts / rows per round, accept rate, at 8k and 32k, sampled and
greedy), `decisions.jsonl` line, WORKLOG entry. The deciding metric is ms per output token on sampled serving.
