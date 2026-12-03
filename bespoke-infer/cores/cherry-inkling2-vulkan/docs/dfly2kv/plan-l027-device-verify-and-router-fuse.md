# L-027 — Device-side draft→verify handoff + router-fusion / packed loop-control GEMV (bit-exact, GPUVM-safe)

Hand-off target: `omp-beam-worker`. Read-only design session 2026-11-28; **no GPU, no cargo, no git
writes, no repo file touched**. Paths relative to `bespoke-infer/cores/cherry-inkling2-vulkan/`.
Source of priorities: `scratch/research-decode-roofline-gap-closing.md` §3 Cards 1 & 3 (lines 2/3),
scoped to the two wins that sit **beyond L-024c (D-UNION/D-DET, in tree) and L-025 (decode polish)**.

**Re-anchor discipline (binds this whole spec):** the tree is mid-L-024c edits; every anchor below
carries its quoted symbol text. NEVER edit by raw line number.

**Ownership / do-not-touch (inherited, still true):** `qsa*.comp`, `attn_qsa*.comp`, `qsa.rs`, the
QSA/attn_qsa regions of engine.rs (L-024c/D-UNION); `gemm2.comp` + `attn_pf.comp` (L-023b, L-023
postmortem); L-025's dense WAVES clamp (`nb==1 && !pf`), `CHERRY_MOE_SORTED`, XLDS probe,
dspark_attn AV/f16S, dsnap gate, serve env hoists; `mmv6.comp`/`mmv7.comp`/`mmv.comp`/`topk.comp`/
`conv.comp`/`ctrl*.comp` themselves stay byte-identical (new pipelines copy their source). The
approximate-draft-top-k, grouped-MoE-verify, batched draft `lm_head` reorder and adaptive-W stay
in the `plan-l025` §4 register — nothing here re-buys them.

---

## 0. Evidence base (verified this session; every number traceable)

### 0.1 The round today (spec=2, W=3, greedy) — three host syncs around a GPU-bound chain

`src/serve.rs:780-806` `fn spec_round`: `e.spec_draft_round` → `run_cands_spec(.., 2)` → host accept
`while accepted < w { let pick = cands[accepted][0].0; if pick == drafts[accepted] ... }` →
`e.spec_after_round(w + 1, k)`.

* `Engine::spec_draft` (engine.rs, `pub fn spec_draft(&mut self, anchor: u32, pos0: usize, frow: usize,
  keep: usize, rewind: bool, w: usize) -> Result<Vec<u32>>`): host `model.embed_row(anchor)` + scalar
  rmsnorm (`let s2: f32 = row.iter().map(|x| x * x).sum::<f32>() / D as f32;` /
  `let inv = 1.0f32 / (s2 + self.hp.eps).sqrt();` / `*x = *x * inv * f32::from_le_bytes(gain...)`) →
  `d.cur.write(0, &row)`; host writes `d.ctl` (16 words: `[anchor, frow, pos0, rewind, keep,
  nch_full, nch_swa, res, 0…]`), `d.dtick`, `d.otick`; `gpu::submit` + `gpu::wait(.., 500_000)`;
  `d.ctl.write(3, &[0u32; 1]);` (the L-019a retire); `d.dids.read::<u32>(0, w * TOPK)`.
* `run_cands_spec` → `run_cb` → `write_tick` (**host `embed_row` per row + `emb.write(r * D, &row)`**,
  engine.rs `fn write_tick` tail: `self.model.embed_row(tok, &mut row)?; emb.write(r * D, &row);`) →
  `segment_cb` replay → `gpu::submit` + `gpu::wait` → `cd.read` of 4×(32 id + 32 val).
* `spec_after_round` → `seal_upto_tagged` on KVarN slots: records a fresh `Rec`, then
  `gpu::submit(g, g.cq, rec.cb, f)?; gpu::wait(g, f, 0)?;` — a third fence+blocking wait per round.
* Measured [T, report-prefill-wedge Part 2]: wall 37.04 ms/round, verify GPU 27.79, wall−GPU 9.25 ms;
  draft GPU ≤ ~6.5 ms at 32k ⇒ **≈ 4-6 ms/round is host serialization + PCIe + fence latency**
  (research doc §3 Card 1).

### 0.2 Facts that make the handoff possible (all re-verified in the tree)

| fact | anchor |
|---|---|
| The tick block carries **no token ids** — rows carry `(res, pos, pos0-run, i, ns)`; tokens reach the pass only through `mb.emb` rows | engine.rs `write_tick`: `w[o] = res as u32; w[o+1] = pos as u32; w[o+2] = pos0; …` and the emb tail |
| The verify pass (spec=2) itself captures the drafter taps and injects drafter context-KV (`tap_cap` + `d.inject(&k, rec, spec == 1)` in `record_into`), so the *next* round's draft needs nothing from the host except `ctl` words it can be given after one readback | engine.rs `record_into`: `let tap_cap = |rec: &mut Rec, slot: usize| { if spec == 0 { return; } … rec.copy(g, &b.x, &d.taps.sub(...)) }` |
| Draft ids live device-side in `d.dids_dev` after every draft CB; host reads `d.dids` (a copy) only to build rows | dspark.rs `record_range` group 6-7: `p(self.dids_dev.addr + ((s - 1) * TOPK) as u64 * 4)` … `rec.copy(g, &self.dids_dev, &self.dids, DBLOCK * TOPK * 4)` |
| Verify top-32 rows land in `mb.cands` (ids plane `[NOUT][32]`, then vals), rank-ordered, ties by lower id | topk.comp stage 1 `U32(p.ids).v[r * 32u + k] = li;` |
| `bar` arena = `Place::Device` = DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT (tick, ctl, dtick, otick, cur); `rb` = `Place::Readback` (host-cached); shaders reach both via BDA | engine.rs `let mut bar = Arena::new(Place::Device, 0);` / `let mut rb = Arena::new(Place::Readback, 0);`; gpu.rs `Place::Device => … HOST_VISIBLE | HOST_COHERENT` |
| Command buffers on the queue are ordered by the barrier that `Rec::begin` arms ("a barrier's scopes span submissions"); `Rec::end` = `host_barrier` (SHADER_WRITE→HOST) before end | gpu.rs `pub fn begin` comment + `self.pending = true;`, `pub fn end(&mut self, g) { self.host_barrier(g); … }` |
| `gpu::submit` takes ONE cb; `gpu::wait` spins `spin_us` then blocks 120 s | gpu.rs `pub fn submit(g, queue, cb, fence)`, `pub fn wait(g, fence, spin_us)` |
| `token_embd.weight` = **Q4_K [2304, 201024]**, row_bytes 10368; `output.weight` Q5_K; `ffn_gate_inp.weight` **F32 [2304, 128]**; `exp_probs_b.bias` F32 [128] (parsed from `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf` this session) | GGUF tensor table |
| The deployed tuner map holds `v12-f0-k2304-m128-rb9216-dense-nb1 = 0` (router → plain `mmv`), `v12-f0-k4608-m64-rb18432-dense-nb1 = 0` (loop ctrl_down → plain `mmv`), `v12-f0-k64-m2304-rb256-dense-nb1 = 0` (ctrl gain/forget) — **`~/.cache/cherry-inkling2/tune-03-00.0.json` on this box is v12; the research doc cites a v19 cache on the GPU box — read the live entry before wiring the mirrors (§2.6)** | tune.rs `pub fn key(t, moe, nb)`, the cache file |
| `mmv_l` chunking: `let chunk = 16;` ⇒ verify n=4 issues ONE dispatch per dense GEMV (nb=4), not 4 | engine.rs `mmv_l` |
| Loop control stage per **message visit** (24/step: slots 24-36 + 36-48, `let messages = v.pass > 1;`): attention `controls(cs=3)` = pre(batch3, 1 dispatch) + 3 ctrl_down + 3 ctrl_post + 1 rmsnorm_n, then FFN `controls(cs=1)` (`self.controls(k, rec, lw, &[(3, b.mx.addr, msg(3), Some((b.xn.addr, fnw)))])`) = 4 dispatches ⇒ **12 dispatches / 8 groups+barriers per message visit = 288/step** | engine.rs `control_stages` groups `L1286`, `L1293`, `ctrl_post`, `ctrl_norm`; `visit` MoE block |
| Router per **visit** (48/step): `k.mmv_l(rec, lw.get("ffn_gate_inp.weight"), b.xn.addr, b.rlog.addr, false, "router")?;` + the `router` dispatch — **2 ungrouped dispatches + 2 full barriers each** | engine.rs `visit`, `rec.dispatch(g, &p, &push, (k.n as u32, 1, 1));` |
| L-004 calibration: −192 dispatch units → −0.91 ms ⇒ **≈ 4.7 µs per removed dispatch/barrier unit** | LOG L-004 (research doc §1) |
| mmv (the router/ctrl_down kernel) reduction: `units = p.K >> 3`, `u = u0 + t` stride 64, `acc += w[0]*a.x + … + w[7]*b.w`, `wg_sum` (subgroupAdd for 64-thread WGs) | mmv.comp |
| mmv6 F32 reduction (the alternate mirror): lane `ib`, `for (uint g = ib; g < G; g += LPR) acc += group_dot(wr, g);` + `subgroupShuffleXor(4/2/1)` tree | mmv.comp ↔ mmv6.comp `main()` tail |
| Q4_K elementwise dequant reference (the bit-mirror target for embedding gather): `let (d, dmin) = (h(x, 0), h(x, 2));` … `let (d1, mn1, …) = (d * s1 as f32, dmin * m1 as f32, …);` … `y[j + l] = d1 * ((q & 0xF) as i32 + hi1) as f32 - mn1;` | `bespoke-infer/sdk/weights/src/gguf_dequant.rs` (`Q4_K | Q5_K` arm, ~line 78) |
| Coherent BDA buffers for cross-dispatch / cross-WG reads exist: `coherent buffer GU32` / `coherent buffer GF32` (comment: stale scalar-cache lines across dispatches otherwise read old routing) | common.glsl:20-23 |
| `vulkan_memory_model` + device scope enabled at device create | gpu.rs `f12 … .vulkan_memory_model(true).vulkan_memory_model_device_scope(true)` |
| `markov_w1` is a **Place::Host pinned tensor read by shaders via a push-constant BDA** — the precedent for device-reads-host-memory-without-a-table | dspark.rs `if *n == "markov_w1.weight" { hplan… }` |
| GPUVM rules: every pointer from `Arena::alloc` / `CardWeights::get` with `buffer_device_address(true)`; **never a u64 pointer table read from a shader-header buffer** (deadends.md 2026-11-27 kv-pool ring-wedge line); indirect args always host-written; grouped dispatches are independent, groups closed before dependents | `audit-gpuvm-fault-safety.md` §"BDA / descriptors / barriers", deadends.md:41 |
| Push budget: every pipeline has a 256 B push range, `Rec::dispatch` asserts (`assert!(push.0.len() as u32 <= p.push_bytes`) — packed pushes below must fit | plan-l024c §0.1 (gpu.rs:398-424) |

---

## 1. Card A — kill the draft→host→verify round-trip (device handoff, greedy only)

### A.0 Target and mechanism (what is lost vs today)

Per round today: submit → **fence+wait** → host dequant×4 + tick/ctl + accept loop + seal submit +
**fence+wait** … . After: **one submission `[seal?] [draft] [verify]` + one fence per round**, with
three tiny device kernels replacing the host steps that needed the previous CB's results:

* **H0** (draft CB): anchor row = `gain * rmsnorm(token_embd[ctl.anchor])` into `d.cur[0]`,
  bit-mirroring the host scalar loop in `spec_draft` (§A.3.1).
* **H1** (verify CB head): gather the `1 + w` verify-row embeddings from `token_embd` rows
  `ctl.anchor`, `dids_dev[0·32]…dids_dev[(w-1)·32]` into `mb.emb` (§A.3.2).
* **H2** (verify CB tail): greedy accept check against `mb.cands` + `dids_dev`, publishing the emit
  list + accept length + next-round rewind into `mb.hand` for a **single 16-word readback** (§A.3.3).

The GPU never waits on a host round-trip mid-round; the host still runs one round at a time (draft N+1
is enqueued in submission N+1 — full multi-round chaining needs device-side KVarN sealing and is
explicitly **out of scope**; it is the natural follow-up once A lands).

### A.1 New per-round host timeline (greedy, `handoff_on`)

```
after fence(N-1):  hand = mb.hand.read::<u32>(0, 16)         // one 64-B readback
                   emit drafts/hand tokens, spec_after_round(w+1, acc)   // state as today,
                                        //   but the seal CB is RECORDED, not submitted (§A.5.3)
build   N:         ensure!(pos0 < d.dctx); write_tick(batch{dev_emb: true})   // no embed_row, no emb.write
                   ctl/dtick/otick words written exactly as today (host knows
                   anchor=hand.final_tok, frow=acc, keep=acc+1, rewind=acc+1<w+1, pos0, nch_*)
                   mb.hand.write(15, &[seq])                  // staleness guard word
                   cbs = [pending_seal?] ++ [draft_cb(w,dev), verify_cb(dev)]
                   gpu::submit_many(cq, &cbs, c.fences[0]); gpu::wait(spin 500_000)
```

GPU bubble between rounds collapses to: BAR writes (~16 KB tick) + one `queue_submit` + one fence read.
The removed work: fence#1, 4 × CPU `dequant` + `emb.write`, the cands read (2 KB → 64 B), the host
accept loop, seal's own submit+blocking wait, the `d.ctl.write(3,…)` clear round-trip, and the
anchor `embed_row` + scalar rmsnorm + `d.cur.write` (12 KB BAR write). Expected (doc §3 Card 1):
**37.0 → 31-33 ms/round**; the acceptance math and the token stream do not move (§A.7).

### A.2 Predicate and modes (one switch for the whole card)

```rust
// engine.rs, Engine
fn handoff_on(&self, greedy: bool) -> bool {
    self.card.draft.is_some() && self.topk && !self.emu && !self.prof
        && greedy && self.card.emb_tab.is_some()
        && std::env::var("CHERRY_HANDOFF").map_or(true, |v| v != "0")
}
```

* `greedy` = the same predicate the accept loop uses (`src/serve.rs`: `let greedy =
  a.job.params.temperature <= 0.0;`) — known **before** the submit. Sampled jobs keep the exact
  today-path (host embeds, per-CB submits, host accept loop).
* `self.prof` / `AUX_PROF`: handoff stays OFF so the stage-split profiler keeps its per-pass
  comparison baseline; measure the handoff arm by wall time + `AUX_NO_REPLAY`-safe caches (§4).
* The recorded-CB caches must key on the flag: `dcache` draft key `w` → `(w, dev: bool)`;
  `segment_cb` key tuple `(m, nb, ob, multi, cands, spec, shallow, sparse, qsa, qsa_chain, pfz)` →
  append `dev` (only `spec == 2` ever sets it true). (deadends.md 2026-11-27 mmv7-waves line: a
  replay cache keyed only by shape silently measures the first arm — the key component is mandatory.)

### A.3 New shader `engine/shaders/dspark_handoff.comp` — three modes, one file

`pipe("dspark_handoff", &[mode])` (the dspark_chain pattern). Push (`scalar`, ≤ 256 B):

```
P { uint64_t emb_tab;  // pinned token_embd table (H0/H1), 0 elsewhere
         cur;         // d.cur (H0)
         gain;        // globals["token_embd_norm.weight"] (H0)
         emb_rows;    // mb[0].emb (H1)
         dids;        // d.dids_dev (H1/H2)
         ctl;         // d.ctl (all)
         hand;        // mb.hand (H2)
         cands;       // mb[0].cands ids plane (H2)
    uint vocab_used;  // 200058 guard
         row_bytes;   // 10368 (Q4_K row = 72 superblocks × 144 B)
         w;           // draft width (H1/H2)
         dctx;        // draft context bound (H2 bail word only; informational)
    float eps; }      // hp.eps (target), H0
```

Shared elementwise Q4_K dequant helper — **`precise` is mandatory** (ACO contracts `a*b - c` into FMA,
which does not bit-match the two-op Rust host path this must mirror; the same applies to any
mul+add reachable from the mirrored expressions):

```glsl
// mirror of sdk/weights gguf_dequant.rs Q4_K arm, per 32-value superblock sb:
//   d = unpackHalf2x16(u16(blk+0)).x;  dmin = unpackHalf2x16(u16(blk+2)).x;
//   s6(j): j<4 -> (q[j]&63u, q[j+4]&63u) else ((q[j+4]&15u)|((q[j-4]>>6)<<4),
//                                                (q[j+4]>>4)|((q[j]>>6)<<4)), q = bytes 4..16
//   per 64-value chunk n: d1 = precise d*float(s1); mn1 = precise dmin*float(m1);  (d2/mn2 same)
//     l in 0..32: b1 = U8(blk+16+32n+l).v[0];
//       y[64n+l]    = precise precise d1*float(b1 & 15u)  - mn1;
//       y[64n+32+l] = precise precise d2*float(b1 >> 4u)  - mn2;
```

#### A.3.1 H0 — anchor rmsnorm (mode 0), replaces the host `embed_row`+loop+`d.cur.write(0,…)`
Grid `(1,1,1)`, `local_size_x = 256`, recorded in `Draft::record_range` group 1 **before**
`self.chain(rec, g, 0, 0)?` (independent of chain/mode-4 mask writes; still before group 2's
`k8.rmsnorm(rec, self.cur.addr, self.xn.addr, …)`).

1. `anchor = GU32(p.ctl).v[0];` if `anchor >= p.vocab_used` → zero the row and exit (host-side
   `ensure!(pos0 < d.dctx)` and serve never submit an invalid anchor; the guard is belt only).
2. Dequant row `p.emb_tab + anchor·row_bytes` into `shared float xs[2304]` (72 superblocks strided
   over the 256 threads).
3. `barrier();` **thread 0 only** serially: `precise float s2 = 0.0; for (i=0;i<2304;++i) s2 =
   precise s2 + precise xs[i]*xs[i];` — ascending index order, exactly Rust's iterator `sum`; then
   `s2 = s2 / 2304.0; precise float inv = 1.0 / (precise s2 + p.eps).sqrt();`
4. Broadcast `inv`; all threads: `stf(p.cur, i, precise precise xs[i]*inv * F32(p.gain).v[i]);`
   — mirror of `*x = *x * inv * gain[i]` (mul order `(x*inv)*gain`).

Cost: 72 KB PCIe (pinned) + ~2304 serial LDS adds ≈ single-digit µs, once per draft.

#### A.3.2 H1 — verify embedding gather (mode 1), replaces `write_tick`'s emb loop
Grid `(n, 1, 1)` (the recorded `n` bucket), `local_size_x = 256`, recorded in `record_into` when
`spec == 2 && cands && dev`, **immediately before** the prelude
`k.rmsnorm(rec, mbb.emb.addr, b.x.addr, Some(&c.w.globals["token_embd_norm.weight"]), D)?`
(after the spec≠0 rewind guard). Row `r = gl_WorkGroupID.x; if (r >= tick_n(p.tick)) return;`

* `uint id = r == 0u ? GU32(p.ctl).v[SPEC_ANCHOR] : GU32(p.dids).v((r - 1u) * 32u);`
  (`GU32` per the common.glsl cross-dispatch rule; `dids_dev` row j top id = draft j — the identical
  element the host read from `d.dids` in `spec_draft`: `(0..w).map(|i| ids[i * TOPK]).collect()`.)
* Dequant the row to `p.emb_rows + r·2304` **raw** (no norm — the pass rmsnorms `emb` itself, so the
  bit-mirror target is `embed_row` = `dequant` alone).
* Same `vocab_used` guard (zero row).

Cross-CB visibility: verify CB's first dispatch barrier (`Rec::begin` arms `pending = true`) covers
the draft CB's writes in submission order (gpu.rs `begin` comment). 4 × 10368 B pinned reads ≈ tens of
µs total, off the roofline.

#### A.3.3 H2 — greedy accept publish (mode 2), replaces the host accept loop + cands readback
Grid `(1,1,1)`, `local_size_x = 64` (one wave64), **thread 0** serial loop — the math is 4 compares;
thread 0 keeps the emit order trivially identical to `src/serve.rs`. Recorded in `record_into` when
`spec == 2 && cands && dev`, **after** `d.inject(&k, rec, spec == 1)?` (last command of the verify
CB; must follow the `topk` stage-1 dispatch, which always barriers).

```
acc = 0u; for (j = 0u; j < p.w; ++j) { if (GU32(p.cands).v[j*32u] == GU32(p.dids).v(j*32u)) acc = j + 1u; else break; }
final = GU32(p.cands).v(acc*32u);                       // == serve's pick/bonus: cands[accepted][0].0
GU32(p.hand)[0]  = GU32(p.hand)[15];                    // seq echo (guard, §A.4)
GU32(p.hand)[1]  = acc;
GU32(p.hand)[2]  = final;
GU32(p.hand)[3]  = p.w + 1u;                            // rows sanity
GU32(p.hand)[4]  = (acc + 1u < p.w + 1u) ? 1u : 0u;     // next round's rewind (== sp.rewind rule)
GU32(p.hand)[5]  = (GU32(p.ctl).v[2] + acc + 1u >= p.dctx) ? 1u : 0u;   // next begin would bail
for (j = 0u; j < p.w; ++j) GU32(p.hand)[8u + j] = GU32(p.dids).v(j*32u);
```

The accept rule is `serve.rs`'s verbatim (`cands[accepted][0].0 == drafts[accepted]`, bonus
`final_tok = cands[w][0].0`) with `drafts[j] ≡ dids_dev[j·32]` and `cands[r]` = `mb.cands` ids plane
row r (topk stage-1 wrote it earlier in the same CB; the pre-dispatch barrier orders it).

### A.4 Data structures

* `MicroBatch.hand: Slice` — `bar.alloc(g, 256)` (16 used words + pad; Place::Device = host-visible
  coherent). Layout table: `[0]` seq echo, `[1]` acc, `[2]` final_tok, `[3]` rows, `[4]` rewind_next,
  `[5]` dctx_bail, `[8..8+DBLOCK)` draft ids, `[15]` seq written by host before every handoff submit.
  **Host must reject `hand[0] != seq`** (a fallback round that never ran H2 must not be trusted).
* `Card.emb_tab: Option<Slice>` + `embarena: Option<Arena>` (Place::Host, BDA via the standard
  `Arena::new` mask). Lazily built in `Engine::spec_attach`
  (`pub fn spec_attach(&mut self, res: usize, dlen: usize, w: usize, frow: usize, tag: Option<usize>)`)
  when the predicate could ever hold: `ensure!(info.ty == GgmlType::Q4_K)` (mirror implemented only for
  Q4_K — anything else ⇒ `emb_tab = None`, warn once, handoff off), `slice.write(0,
  self.model.gguf.bytes("token_embd.weight")?)`. **2,086,383,040 B pinned host RAM**, one-time
  ~1 s copy at first attach; zero VRAM (the VRAM pool is fully claimed by KV — `Draft::new`'s
  `avail` budget). Precedent for pinned-host-BDA tensors read by shaders: `markov_w1`.
* `Batch.dev_emb: bool` (default `false`); `write_tick` skips the whole embedding loop when set
  (rows' `tok` field is unused on that path — the tick stores no token ids; `serve` still fills the
  true ids from the previous hand block for debug parity).

### A.5 Rust plumbing

#### A.5.1 `engine/src/gpu.rs`
```rust
/// Several command buffers in ONE submission (same queue, ordered like today; one fence).
pub fn submit_many(g: &Gpu, queue: vk::Queue, cbs: &[vk::CommandBuffer], fence: vk::Fence) -> Result<()> {
    unsafe { g.device.reset_fences(&[fence])?;
        g.device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(cbs)], fence)?; }
    Ok(())
}
```
No barrier-model change: `Rec::begin`'s armed first-command barrier orders consecutive CBs (gpu.rs
712-725 comment). `Rec::end`'s `host_barrier` makes H2's `hand` writes host-visible before the fence.

#### A.5.2 `engine/src/dspark.rs`
`pub fn record(&self, c: &Card, hp:…, emu: bool, rec: &mut Rec, w: usize)` → add `dev: bool`; in
`record_range` group 1, when `dev`, prepend the H0 dispatch (`push`: emb_tab, cur, gain, 0×5,
vocab_used, row_bytes, w, dctx, eps) before `self.chain(rec, g, 0, 0)?`. Everything else byte-identical.

#### A.5.3 `engine/src/engine.rs`
* Extract the `spec_draft` pre-submit block (anchor/ctl/dtick/otick writes minus the anchor embedding)
  into `fn write_draft_ctl(&mut self, anchor: u32, pos0: usize, frow: usize, keep: usize,
  rewind: bool, w: usize)`; `spec_draft` (non-handoff) and the new path both call it.
* `record_into`: + `dev: bool` parameter (threaded through `run_cb`/`segment_cb`, added to the cache
  key tuple); `if spec == 2 && cands && dev` → H1 before the prelude rmsnorm, H2 after `d.inject`;
  the H2 push carries `w = n - 1` (the verify batch row count IS `w+1`, so the recorded bucket pins
  the constant — no extra cache dimension needed).
* Seal deferral: refactor `seal_upto_tagged` into
  `fn seal_upto_record(&mut self, res, committed, pass_end, tag) -> Result<Option<Rec>>` (record
  only; keep the `c.sealed.write(res * 8 + slot, &[hi])` host-state update and the window `bail!`
  exactly as today) plus a thin submit-now wrapper preserving current behavior for non-handoff
  callers. `spec_after_round` under `handoff_on` stores the `Rec` in `Engine.pending_seal`
  (`Option<Rec>`, keeping its `cb` alive) instead of `gpu::submit` + `gpu::wait(g, f, 0)`; the next
  `spec_round_begin` prepends it to the submission and drops it. Non-handoff rounds submit
  immediately as today. Queue ordering makes seal run after verify N (previous submission) and
  before verify N+1 — same point in the dependency chain the separate fence occupied.
* New public round API (used by serve, greedy only):
  ```rust
  pub struct SpecRound { pub seq: u32, pub w: usize }
  pub fn spec_round_begin(&mut self, anchor: u32, pos0: usize, w: usize) -> Result<SpecRound>;
      // spec state (frow/keep/rewind from `Spec`), ensure!(pos0 < d.dctx),
      // write_draft_ctl, hand[15] = ++seq, write_tick(dev_emb), segment_cb(dev) +
      // dcache[(w, dev)] (+ pending_seal), gpu::submit_many, stores seq.
  pub fn spec_round_end(&mut self, r: &SpecRound) -> Result<SpecHand>;
      // gpu::wait(c.fences[0], 500_000); read hand; ensure!(hand[0] == r.seq,
      //   "handoff seq mismatch: {exp} != {}"); return { acc, final_tok, drafts, rewind, bail }.
  ```
  `run_cands_spec` / `run` / non-greedy paths are untouched.
* Router/ctrl integration and the conv micro live in §2.

#### A.5.4 `src/serve.rs` — `fn spec_round(...)` greedy branch
Replace `let drafts = e.spec_draft_round(anchor, pos0, w)?;` + `let cands =
e.run_cands_spec(&Batch…, 2)?;` + the greedy `while accepted < w` loop with
`spec_round_begin` / `spec_round_end`; `drafts = hand.drafts`, `accepted = hand.acc`,
`final_tok = hand.final_tok`. Everything downstream (`k` emit loop, `s.tokens` push,
`e.spec_after_round(w + 1, k)`, `qsa_advance`, `a.pending`) keeps its current form — note
`spec_after_round` recomputes `sp.rewind = accepted + 1 < rows` itself, identical to `hand[4]`,
so no `Spec` field or state-machine change is needed. Sampled branch: unchanged.

### A.6 The L-019a rewind invariant under merged submission (proof obligation — carry the comment)

The `d.ctl.write(3, &[0u32; 1]);` clear cannot run mid-submission anymore. It is not needed, given:

1. The guarded rewind (`d.rewind` prepended by `record_into` for spec≠0, and by the draft CB's
   group 0) is a pure restore `conv_hist → conv` driven by `ctl[3]/ctl[4]/ctl[7]`; running it twice
   back-to-back (draft guard, then verify guard) is idempotent — `conv_hist` is written only by
   `spec == 2` conv-mode-2 stores *inside* a verify pass (after the guard), and the draft pass
   (k8/ko ticks run with `spec: 0` rows) never touches the target conv state (engine.rs `spec_draft`
   comment: "The verify pass of the round needs no re-apply: the draft pass ran first…").
2. `ctl[3]` is written only at host submit boundaries (`write_draft_ctl`, `spec_attach`'s clear loop,
   `spec_rewind_flush`'s cw[3]=1) and read only by guards inside submissions.
3. Round-stop discipline: the room==1 tail / detach path (the exact L-019a failure) runs the final
   plain tick AFTER the last handoff fence; before that plain pass the host must execute the same
   clear it does today: when chaining stops (`cont == false`, budget cap, or `spec_clear_rewind`),
   call `write_draft_ctl`-adjacent `d.ctl.write(3, &[0u32; 1]);` once. Add this at the single stop
   point in `Engine` (e.g. inside `spec_clear_rewind` plus the `bail`/stop branch that drops
   speculation for the turn), with the L-019a comment text quoted verbatim next to it.
4. On a mid-round fallback (batch refused by the `run_cb` straddle check: "spec verify batch
   straddles KVarN seal tile"), nothing was submitted — the seal/tick state is still the host's,
   and the next round rebuilds identically to today.

### A.7 Losslessness contract

* Token stream: verify logits are produced by the **unmodified** verify CB; H1's rows bit-match
  `embed_row` (§A.3 elementwise mirror, `precise`); H2 only re-expresses serve's accept arithmetic;
  H0 feeds the drafter only. Draft ids are device bits already in use today. ⇒ G3 `spec-check
  --widths 0,3` must report **0 mismatches AND max |dlogit| unchanged** (not merely "streams
  equal"): the anchor row and gather must be bit-identical, not acceptance-equivalent.
* Nothing here changes acceptance rates by construction. If acceptance moves, a bit-mirror broke —
  bisect `precise` coverage first (ACO `RADV_DEBUG=shaders` if needed).

### A.8 GPUVM safety

* New BDA pointers: `emb_tab` (Place::Host arena, `buffer_device_address(true)` like every arena,
  gpu.rs:216), plus existing Slices (`cur`, `emb`, `dids_dev`, `ctl`, `hand`, `cands`). No u64
  pointer *table* is read inside any shader (deadends.md 2026-11-27 gfx1030 line) — bases ride push
  constants exactly like `markov_w1`.
* Every shader-side index is bounded: `anchor/id < vocab_used` guards, `r < tick_n ≤ 8`, `j < w ≤ 7`,
  hand words < 16, LDS `xs[2304]` sized exactly. Writes: `cur[0..D]`, `emb[r·D..+D]` (r < n ≤ bucket),
  `hand[0..16)`.
* No `dispatch_indirect` added; new dispatches are ordinary (barrier-armed), grouped only with
  proven-independence: H0 alone in its group; H1/H2 ungrouped (own barriers).
* Push sizes: H-block 8×u64 + 4×u32 + f32 = 84 B ≤ 256.

### A.9 Expected effect and what it is not

−(one fence + 4 CPU dequants + 2 submits→1 + cands read→64 B + seal fence) per round. Doc [T]
budget: 9.25 ms wall−GPU with ≤ 6.5 GPU ⇒ **−4…−6 ms/round** at 300-token cells should shrink to
−3…−5 after the residual fence/read/submit (~0.3-0.8 ms). n=1 W=0 is untouched (no drafts). NOT in
this card: chained multi-round submissions, device-side seal params, sampled-round handoff,
approximate draft head (parked, `plan-l025` §4).

---

## 2. Card B — router GEMV + top-8 fused; packed loop-control GEMV; conv grid micro

### B.0 Corrected unit budget (why "one dispatch per gate across all loop layers" is impossible)

The research doc's "one dispatch per (gate × {down, post}) over **all loop layers**" would require
visiting-layer V+1's pre stage before layer V's attention/FFN finished. It cannot be hoisted:

* control `pre` consumes `cur = src[j]` = `b.inp[0]`, the attention-input mix of `[blocks_before, x]`
  (engine.rs `visit`: `let astates = [blocks_before.as_slice(), &[b.x.addr]].concat();`), and `x` is
  the *running residual* — visit V+1's `cur` does not exist until visit V completes. Only the
  **message** planes are pass-constant (`msg_mix` reads `bank = [mbb.bank_b12.addr, mbb.bank_out.addr]`,
  per-pass copies), and they are already one batched dispatch.
* within a visit, `pre → down → post → norm` is a chain across workgroups (`down` reads `cg`,
  `post` reads `cgate`), and cross-workgroup global sync inside one dispatch costs 53 µs/phase
  (kernel-kb `membw_and_matvec_baseline.md:29`, shader-polled) — banned (research doc §3 rejects
  megakernels for the same reason).

Honest per-message-visit pack (n ≤ 8 — solo and verify alike; `mmv_l` chunk=16 means n=4 is already
ONE dispatch per GEMV): `L1293`'s 3 grouped `ctrl_down` dispatches → 1; `ctrl_post`'s 3 → 1. The ffn
block (cs=1) and `ctrl_norm` are already single dispatches.

| line | per visit | visits/step | removed units | ≈ ms @ 4.7 µs (L-004, [T]) |
|---|---:|---:|---:|---:|
| router: mmv + router.comp → `router_fused` (−1 dispatch −1 barrier) | 2→1 | 48 | −48 (barrier-class) | −0.22…−0.34 |
| `ctrl_down` pack: 3→1 (in-group dispatches) | −2 | 24 | −48 | −0.12…−0.23 |
| `ctrl_post` pack: 3→1 (in-group dispatches) | −2 | 24 | −48 | −0.12…−0.23 |
| conv mode-2 grid micro (§2.5) | work only | 96 | −288 dead WGs | −0.02…−0.05 |
| **L-027.2 total** | | | **−144 units + dead WG** | **−0.5…−0.85 n=1; same /verify round** |

The research doc's −1.5…−2.0 ms for the whole card 3 additionally booked the conv *dispatch*
consolidation (k+v/post pair → one item-ized dispatch, its own card-2 line and adjacent to L-025's
ownership) and the qkvr ride; neither is L-027.2. State this in the LOG entry; do not chase the
240-unit figure — its dependency proof is above.

### B.1 New shader `engine/shaders/router_fused.comp` (replaces mmv("router") + router.comp)

Spec constants: `VR` (0 = mirror of **mmv.comp**'s F32 path; 1 = mirror of **mmv6.comp**'s F32 path),
`NB` (mmv-style register tile bucket). Grid `(128, 1, 1)`, `local_size_x = 64` for VR=0 (exactly
mmv's `g2(m)`); `(16, 1, 1)`, `local_size_x = 512` for VR=1 (mmv6 shape: 8 waves × RPW 8 rows,
LPR 8, G = 72 — read `gpu::mmv6_rpw(2304)` and mirror `RPIO`).

Phase 1 (every wave, per batch row b in `min(NB, n − b0)`, byte-for-byte the host kernel's body):
```glsl
// VR=0 (mmv mirror): units = K >> 3;  for (u0 = 0; u0 < units; u0 += 64) { u = u0 + t;
//   dq8(0, tabs, wr, u, w);  a,b = V4(x + …); acc[b] += w[0]*a.x + … + w[7]*b.w; }  s = wg_sum(acc[b]);
// VR=1 (mmv6 mirror): for (g = ib; g < G; g += 8) acc += group_dot_f32(wr, g);
//   (group_dot FMT0: blk = row + g*128; for i<8 r += dot(V4(blk).v[i], xv(g*8+i));)
//   then acc += subgroupShuffleXor(acc, 4); (2); (1);
GF32(p.rlog).v[b * 128u + e] = s;                       // alpha=1, acc=0 → s unchanged
```
Phase 2 (cross-WG relay — the ONLY sanctioned pattern here):
```glsl
memoryBarrierBuffer();                                  // GF32 stores above visible in L2
uint done = atomicAdd(GU32(p.rdone), 1u);
if (done == 127u) {                                     // the closing wave runs router.comp
    memoryBarrierBuffer();                              // acquire
    // ... rank scan below, per row b < nb, then:
    atomicExch(GU32(p.rdone), 0u);                      // re-arm for the next visit's dispatch
}
```
Phase 3 (the closing wave, per batch row b; mirrors router.comp's body with `ne=128`, 64 lanes
covering 2 experts each, `e = t + 64*round`; LDS `sel[128]`, `top_id[16]`, `top_pr[16]` — the LDS is
only ever touched by this one wave):
```glsl
float pv = sigmoid(GF32(p.rlog).v[b*128u + e]);
float sv = pv + F32(p.bias).v[e];
sel[e] = isnan(sv) ? -3.0e38 : sv;                      // barrier(); then rank loop, verbatim:
uint rk = 0u; float me = sel[e];
for (uint o = 0u; o < 128u; ++o) { float so = sel[o]; rk += (so > me || (so == me && o < e)) ? 1u : 0u; }
if (rk < 8u) { top_id[rk] = e; top_pr[rk] = pv; }       // barrier(); then lanes e < 8:
float s = 0.0; for (uint i = 0u; i < 8u; ++i) s += top_pr[i];
float inv = 1.0 / (s + p.eps);
U32(p.ids).v[b*8u + e] = top_id[e];                     // same plain stores as router.comp
F32(p.w).v[b*8u + e] = top_pr[e] * inv * p.wscale;      // (later GU32/GF32 reads are ordered by
```                                                        the dispatch barriers — unchanged pattern)

* **Bit-exactness**: `rlog` is written with the *exact reduction of whichever kernel the deployed
  tune map holds for `ffn_gate_inp` (§2.6); the rank scan is comparison-only (research doc §3.2:
  "the rank scan is comparisons, router.comp:19-27") and copied verbatim, so `ids`/`rw` are bit-equal
  ⇒ `situ`, the combine in `conv_mode` (`ci.comb` reads `b.dn`, `b.rw`) and every downstream bit is
  untouched.
* **Memory model**: `GU32`/`GF32` are the repo's coherent buffers; `memoryBarrierBuffer()` around the
  counter hand-off + winner read closes the ordering GLSL atomics alone do not; RADV L2 is the
  coherence point and coherent loads bypass L1 (common.glsl:20-23 comment documents the stale-scalar
  trap this avoids). Wave64 fixed (gpu.rs required-subgroup-size, plan-l024c §0.1). The re-arm
  `atomicExch(rdone, 0)` runs only in the winner after the scan; no straggler can still be counting
  (`done == 127` ⇒ 128 increments landed).
* New scratch: `Bufs.rdone: Slice` (256 B, `bar`), zeroed at `Card::new` and added to the
  `AUX_POISON` zero-fill list next to `ids/plist/pitems` (`for sl in [bb.ids, …] { rec.fill(…, 0); }`).
* Dispatch site: `visit`'s MoE block — replace the two dispatches when
  `!prefill && !self.emu && !self.profskip && CHERRY_ROUTER_FUSE != 0 && choice(ffn_gate_inp)==mirrored`
  (push: xn, rlog, bias, ids, rw, rdone, tick, vocab fields, wscale, eps, tabs for VR=1 codebooks —
  F32 paths use none). Otherwise keep both dispatches untouched (fallback).
* Prefill unchanged (`k.pf()` routes the GEMV through `gemm`/gemm2, and the router.comp tail stays —
  prefill logits are the G3 bit-identity crown jewel; do not touch).

### B.2 New shader `engine/shaders/ctrl_down_packed.comp` (replaces the 3 grouped attention `ctrl_down`)

Body = the deployed F32 GEMV kernel's body (VR mirror choice exactly as §2.6 for the
`loop_{q,k,v}_ctrl_down` key `f0-k4608-m64-rb18432`), with a workgroup-id.z item selector:
grid `(64, chunks, 3)` (mmv `g2(64)` per item × z), `row = gl_WorkGroupID.x`, `b0` bucket from
`.y`, item `i = gl_WorkGroupID.z` choosing `(p.w_i, p.x_i, p.y_i)` triples — all nine pointers are
record-time constants (`lw.get("loop_{q,k,v}_ctrl_down.weight")`, `set(i).cg.addr`,
`set(i).cgate.addr` with `set = |i| &b.ctl[if grouped { i } else { 0 }]`). ldx = `kdim` = 4608, ldy =
`m` = 64, NB bucket = `n ≤ 8`.
**Bit-exactness**: each (item, row, b) lane sequence is the single-dispatch kernel's sequence; the NB
tile is per-row register accumulators (`acc[b]` never shares an addend chain), so NB=k bits == NB=1
bits — the same property `mmv_l` chunking relies on across its nb buckets.
Push: 3×(w, cg, cgate) = 72 B + tick + row_bytes/K/M/n/ldx/ldy/b0/acc ≈ 128 B ≤ 256. ✓

### B.3 New shader `engine/shaders/ctrl_post_packed.comp` (replaces the 3 grouped `ctrl_post`)

Copy `ctrl_post.comp` verbatim; add `uint item` handling: grid `(D/64, n, 3)`, item z selects
`(w_gain_i, w_forget_i, cgate_i, cur_i, msg_i, out_i)` — six triples = 144 B + tick + D, ldc, ldm =
~164 B ≤ 256 (the shared-buffer case: three SWA gates often share `cur`; pass the same pointer twice,
no special-casing). Arithmetic byte-identical per item ⇒ bit-exact by construction.

### B.4 Host integration (`control_stages`)

In the `batch3` branch (`if cs.len() > 1 && k.n <= CTL_GROUP_ROWS`): after the `L1286` group, emit ONE
`ctrl_down_packed` dispatch inside the existing `rec.group_begin_t("L1293")` group (z=3) instead of
the per-`i` `k.mmv_l(…, "ctrl_down")` loop; in the `ctrl_post` group, ONE `ctrl_post_packed`
(z=3) instead of the per-`i` loop. Gated: `!k.pf() && !self.emu && cs.len() == 3 &&
k.n <= CTL_GROUP_ROWS(=16 per mmv_l chunk) && CHERRY_CTRL_PACK != 0 && tune-mirror-match`
(all three gates share one key ⇒ one mirror covers the visit). The single-control (ffn) path, the
`norms`/`ctrl_norm` stage and the `CHERRY_NO_CTRL_POST` fallback stay byte-identical.

### B.5 Micro: conv mode-2 grid (verify rows, bit-exact, zero-risk)

`conv_mode` dispatches `(ch.div_ceil(256) as u32, k.n as u32, 1)` for `mode 2` (small batches), but
conv.comp mode 2 does `if (i != 0) return;` — workgroups with `gl_WorkGroupID.y > r0` are no-ops.
For single-run verify batches (`k.spec == 2` is always one run) the grid.y is dead launch work:
```rust
rec.dispatch(g, &p, &push, (ch.div_ceil(256) as u32, if mode == 2 && k.spec == 2 { 1 } else { k.n }, 1));
```
Do NOT generalize to `mode == 2` unconditionally: multi-sequence decode batches (n ≤ 64, `nseq > 1`)
need one live workgroup per run (`row_r0` per run). −3 dead WGs × (4 convs × 24 msg visits + 48
k/v convs)/round; sub-µs each, book it as cleanup, no gate change.

### B.6 The mirror-match rule (removes the deployed-tune ambiguity)

Before wiring, dump the live deployed entry (GPU box): the tune cache
(`~/.cache/cherry-inkling2/tune-03-00.0.json`) keys `f0-k2304-m128-rb9216-dense-nb{1,2,4,8}` and
`f0-k4608-m64-rb18432-dense-nb{1,2,4}` for v19.
* `choice == 0` → compile/use `VR = 0` (mmv mirror) — this is what the v12 cache on this box holds.
* `3000 <= choice < 4000` → `VR = 1` (mmv6 mirror; mirror `mmv6_choice`'s spec: TLDS/UNR/XLDS flags
  are load-shape only — the F32 arithmetic path is lane-strided group order + xor tree regardless;
  XLDS changes only where `xv()` reads from, not the op sequence — re-verify that claim by reading
  `xv()` while implementing).
* any other value → the fused/packed path stays **off for that key** (fallback today's dispatches);
  re-tuning must never silently re-enable it (the host check runs at record time, cached per key).
`AUX_NO_MMV7`/`AUX_NO_MMV3` env rewiring in `mmv_l` cannot reach the fused path (it is gated on the
raw choice value, not the rewritten one).

### B.7 GPUVM safety (Card B)

All pointers from existing Slices + `rdone` arena alloc; grids constant (`128`/`16`, `64`, `3`,
`36`, buckets ≤ 8); every shader-side bound checked (`row < p.M`, `b < nb`, `e < 128`, `rk < 8`);
no new indirect dispatch; no shader-header u64 table (deadends:41); the only intra-dispatch
cross-WG traffic is the §B.1 counter relay (L2 atomics + barriers, no polling grid-sync); LDS
additions: `sel[128] f32 + top_id[16] + top_pr[16]` ≈ 640 B in one wave of the closing workgroup,
`XS[16] vec4` unchanged.

---

## 3. Ship order, gates, measurement

**Land in two commits, each independently revertable:** (1) Card B (pure-dispatch; no host protocol
change), (2) Card A. Within Card B: router fusion first, ctrl packs second, conv micro with either.

### 3.1 Gates (standing; every card passes ALL)

| gate | command (`cargo run --release --bin cherry-inkling2-vulkan -- …`) | pass |
|---|---|---|
| G1 selftest | `selftest` (+ new cases §3.2) | all pass |
| G2 KL | the multi-KL harness used by L-021c+ (unchanged recipes) | within band |
| G3 bit-exact | `spec-check --widths 0,3` on deep/long tokens; `decode-check`; `multi-check` | 0 mismatches, max \|dlogit\| == deployed baseline (0.00e0 at 300 per L-021c) |
| G4 state | `state-check`; park/swap suite | 8/8 |
| MT | `spec-mt` on `deep131072` | 6/6 (the L-019a rewind invariant probe) |
| stress | `e2e_stress --l021` per research doc §4 | green |

### 3.2 New selftest cases (selftest.rs, follow the `qsa_case` harness pattern)

1. `handoff_h0`: H0 output row vs the host `embed_row`+rmsnorm mirror, N random anchors — bitwise equal.
2. `handoff_h1`: gathered rows vs host `embed_row` — bitwise equal (also exercises the Q4_K mirror).
3. `handoff_h2`: truth-table over crafted cands/dids (all-accept, first-reject, mid-reject, tie ids)
   — acc/final/emit/rewind match the serve loop on the same inputs.
4. `router_fused`: fused dispatch vs `mmv_l`+`router.comp` on real `ffn_gate_inp` with random xn,
   n ∈ {1,4,8} — `ids`, `rw` bitwise equal (rlog bitwise equal too).
5. `ctrl_pack`: packed down/post vs today's three-gate sequence, n ∈ {1,4} — `cgate`, `nrm` bitwise equal.

### 3.3 Measurement protocol (kernel-kb verification rules; paired runs)

* Card B: paired `AUX_PROF` stage tables (`router`, `ctrl_down`, `ctrl_post`) at n=1 depth-0 and the
  spec=2 verify pass, **plus** wall `bench` at BenchDepth 3× round-robin; in-process arms only with
  `AUX_NO_REPLAY=1` (deadends 2026-11-27 replay-cache line — and note handoff/fuse now live IN the
  cache key, so wall-time A/B across processes is also clean).
* Card A: wall ms/round only (the stage profiler cannot see across the merged submission): paired
  `serve`-equivalent spec runs at 300 and a deep cell, 3×, plus the serve accept counters
  (`a.draft_n / a.draft_acc` must be bit-stable across arms — they are the lossless canary).
* Decision (ground rule 4): Card B lines keep ≥ −0.30 ms measured each, else delete the toggle;
  Card A keeps ≥ −2.0 ms/round measured, else revert before deploy.
* Record kernel-kb entries per schema (`records/2026-11-28_router-fused-attemptNN.md`,
  `records/…_ctrl-packed-attemptNN.md`, `records/…_spec-draft-verify-handoff-attemptNN.md`) +
  ledger toggles `CHERRY_HANDOFF`, `CHERRY_ROUTER_FUSE`, `CHERRY_CTRL_PACK` + LOG L-027 entry
  including the §B.0 correction of the 240-unit claim.

### 3.4 Expected end state (stack arithmetic, tagged)

* verify round: 37.04 − Card A (−3…−5 [I from the 9.25 ms wall−GPU, ≤ 6.5 GPU]) − Card B
  (−0.5…−0.8 [I @ 4.7 µs/unit]) ≈ **31-33 ms/round** (research doc's Card-1 target; ≥ 100 tok/s
  still needs the acceptance lever — parked).
* n=1 solo: Card B −0.5…−0.85 [I]; the doc's full −1.5…−2.0 card-3 figure additionally requires the
  conv-dispatch consolidation and qkvr ride owned by card 2 / L-025 territory — do not claim it
  here.
* Dispatch/unit counts are [D] from §B.0; the only [T] constant is L-004's 4.7 µs/unit.

---

## 4. Risks, fallbacks, open items

1. **FMA contraction is the #1 bit-exact enemy** (§A.3 `precise` mandate). Verify with
   `RADV_DEBUG=shaders` that the H0/H1 dequant lowers to separate `v_mul_f32`/`v_sub_f32`/
   `v_add_f32`, not `v_fma_f32`, on the fused mirrors as well. Rust side never fuses — the host is
   the reference.
2. **rdone relay**: if any nondeterminism shows in `ids`/`rw`, kill `CHERRY_ROUTER_FUSE` (the
   fallback path is byte-current). The pattern is new to this engine; selftest case 4 runs it 1000×
   with fresh xn before adoption.
3. **hand block staleness**: `hand[0] == seq` echo rejection covers fallback rounds and any
   partially-recorded arm.
4. **2.09 GB pinned host for `emb_tab`**: check host RAM headroom on the 6900XT box before enabling
   (the RAM-KV pool already pins multi-GB — same allocator path). On allocation failure: warn,
   `emb_tab = None`, handoff silently off.
5. **Open for the owner (GPU box, 5 min each)**: (a) the v19 cache values for the two `f0` keys
   (§B.6 — picks VR); (b) confirm `gpu::mmv6_rpw(2304)` value while wiring VR=1; (c) confirm the
   draft GPU-time split at the shallow cells (doc's 6.5 ms is a 32k figure) so the Card-A claim is
   measured, not inherited.
6. If L-025's dense clamp or MoE sort lands mid-L-027, re-anchor by quoted symbols and re-run G3 —
   their edits do not touch any region this spec claims (serve.rs spec branch, engine.rs control/
   router/record/spec areas, dspark.rs, four new shaders).

### Files Card B touches: `engine/shaders/router_fused.comp`, `engine/shaders/ctrl_down_packed.comp`,
`engine/shaders/ctrl_post_packed.comp` (new); `engine/src/engine.rs` (`visit` MoE block,
`control_stages`, `conv_mode` grid line, `Bufs.rdone`, env gates); `engine/src/selftest.rs`;
`engine/src/gpu.rs` (none).
### Files Card A touches: `engine/shaders/dspark_handoff.comp` (new); `engine/src/dspark.rs`
(`record`/`record_range` + `dev`); `engine/src/engine.rs` (`MicroBatch.hand`, `Card.emb_tab`,
`Batch.dev_emb`, `write_tick`, `record_into`, `segment_cb` key, `spec_attach`, `write_draft_ctl`
extract, `seal_upto_record`, `spec_after_round`, `spec_round_begin/end`, `dcache` key);
`engine/src/gpu.rs` (`submit_many`); `src/serve.rs` (`spec_round` greedy branch); `engine/src/selftest.rs`.
**Nothing else. No repo file outside these. No qsa*/gemm2/attn_pf/mmv*/topk/ctrl*.comp edits.**
