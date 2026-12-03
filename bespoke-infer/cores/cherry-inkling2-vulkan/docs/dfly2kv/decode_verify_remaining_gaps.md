# Decode / verify: remaining dispatch, barrier and fusion gaps — ZERO-GPU audit

Scope: `bespoke-infer/cores/cherry-inkling2-vulkan` **working tree** on top of `b3728f1` (Wave 7) —
the tree carries uncommitted Wave-8 edits in `engine/src/{engine,gpu,tune}.rs`, `dspark.rs`,
`selftest.rs`, `src/{main,serve}.rs` and the `mix_a_conv`/`mix_b`/`reltab`/`router*`/`mmv7`/`attn_pf`
shaders (`git status`: 20 modified, 8 untracked). **All line numbers and counts below refer to the
working-tree files as read**, i.e. what the next build compiles. `NMAX = 2048`, `RING = 2080`,
`CANDIDATES_VERSION = 22` in that tree; the persisted tune artifact is still `v21` (see §3).
Files read: `engine/src/engine.rs`,
`engine/src/gpu.rs`, `engine/src/tune.rs`, `engine/shaders/*`, plus the sealed GGUF header
(`/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`) and the local tune artifact
(`~/.cache/cherry-inkling2/tune-03-00.0.json`). Read-only: no repository edit, no GPU dispatch, no
Cargo build. All counts below are **static path counts** derived from the recording code for the
bench configuration (`bench-depth --depths 0`, no `--qsa`, no drafter, `spec=0` for solo and
`spec=2` for verify), not profiler output; measured numbers are cited from `engine/LOG.md`,
`docs/research/*` and `kernel-kb/records/*` with their session attached.

Baseline used: solo `n=1` **11.4 ms/step** vs **6.32 ms** DRAM floor (`n=4` floor 14.02 ms
no-dedup / 12.87 ms with dedup, `n=8` 24.27 / 19.95 — roofline audit §2.1/§3, independently
re-derived here from the GGUF: 3055.9 MiB = 3.2043 GB → 6.320 ms @507).

---

## 0. Verdict in five lines

1. **The barrier/dispatch vein is exhausted.** 48 visits run ~**1241 dispatches / ~830 barriers**
   per solo step; **822 of the 830 barriers guard a genuine RAW edge** (table §1.3). Only **8**
   are removable by `group_begin/group_end` (`o` + residual-block copy, 8 visits/step, ~20 µs).
   Verify `n=4/8` runs the **same 1241 dispatches** (+48 dedup barriers) — there is no
   verify-specific dispatch blow-up; verify cost is bytes + per-row arithmetic.
2. **`add_norm` is already fused**: residual add/scale + RMSNorm lives inside `mix_b`
   (`engine.rs:2238-2311` + `mix_b.comp` `nw/eps`), on all 48 visits. Only **50 standalone
   `rmsnorm` dispatches** remain per step, **48 of them the post-gate control norms**
   (`ctrl_norm` stage) — the "96 add_norm barriers" premise does not apply to this tree.
3. **`output.weight` at `n=1` is done**: choice `3402` = **mmv6** (`UNR=1`, `WAVES=2`) — not
   `mmv`, not `mmv7` — at ~**647 µs / 492 GB/s** vs a 628 µs floor. ~20 µs left; the only real
   lever is requantizing the head (bundle change, −114 µs).
4. **Barriers are ~1.4 ms of the 5.06 ms gap** (~1.7 µs/epoch tail), and they are not removable by
   grouping: they must be removed by *folding producers into consumers* (P6-class shader work).
5. **Top-3 by expected ms**: (1) MoE gate_up+down bandwidth at `n=1` ~1.3 ms, (2) depth-mix width
   ~0.3 ms, (3) attention grid width at window-1024 ~0.15 ms. Details and line numbers in §4.

---

## 1. Barrier and dispatch inventory per step

### 1.1 What a "barrier" costs here

`Rec::barrier` only sets `pending` (`gpu.rs:831-833`); one `vkCmdPipelineBarrier` is emitted before
the next command (`Rec::sync`, `gpu.rs:836-872`) and at each `group_end` (`gpu.rs:789-792`).
Inside a group, consecutive commands share one barrier. So the real counter is **barrier epochs**:
one per ungrouped dispatch, one per non-grouped copy, one per `group_end`. There are exactly two
`vkCmdPipelineBarrier` call sites (`sync`, `host_barrier`) — nothing to hunt in `engine.rs`.
Per-epoch cost is not measured directly; the step-vs-`AUX_PROF`-sum gap (L-027: 13.4 ms wall vs
11.96 ms sum = 1.44 ms) divided by ~830 epochs gives **1.5-1.9 µs/epoch**, matching the playbook's
~3 µs/epoch estimate at the older 1000-epoch build.

### 1.2 Per-visit inventory (solo `n=1`, `spec=0`, window slots)

48 visits = 24 (pass 1: layers 0-23) + 12 (pass 2: layers 6-17) + 12 (pass 3: layers 6-17);
**8 full-attention visits** (physical layers 5/11/17/23, twice each) and **40 window visits**
(`slot_layer`, `engine.rs:855-863`; `swa` from GGUF meta `attention.sliding_window_pattern`).
Layer 0 has **no `attn_res_query.weight`** (GGUF: 23 of 24 layers) → it takes the `rq.is_none()`
branch (`engine.rs:2614-2619`, `2646-2658`): one `rmsnorm_n` instead of the attention-input mix.

| stage | line(s) | SWA pass 1 (19) | full pass 1 (4) | SWA pass 2/3 (20) | full pass 2/3 (4) |
|---|---|---:|---:|---:|---:|
| attention-input depth mix (`mix_a_conv` + `mix_b`) | `2631-2633` → `2290-2302`, `2225` | 2 | 2 | 4 (msg+am) | 4 |
| layer-0 stand-in norm (`rmsnorm_n`) | `2649-2651` | 1 (layer 0 only) | — | — | — |
| attention pre-controls (`ctrl_down_ks8`, `ctrl_post_w4`, `ctrl_norm`) | `2642` → `3492, 3510, 3516` | — | — | 3 | 3 |
| Q/K/V/rel/gate/sink(/kdyn,vdyn) group L1071 | `2672-2683` | 6 | 8 | 6 | 8 |
| K/V short conv `conv_kv_fused` group L1088 | `2692-2699` (`3740`) | 1 | 1 | 1 | 1 |
| `qkvr` epoch A | `2741-2743` | 1 | 1 | 1 | 1 |
| `reltab` + `kvq` (+`kv_tail` full / `kv_commit` window) group L1117b | `2806-2832` | 2+1 | 2+1 | 2+1 | 2+1 |
| attention (`attn3` indirect) + commit group L1152 | `2987-3100` | 1+1 | 1+1 | 1+1 | 1+1 |
| `attn_merge` | `3103-3117` | 1 | 1 | 1 | 1 |
| `attn_output` (`o`) | `3123` | 1 | 1 | 1 | 1 |
| residual-block copy (`ip % 6 == 0`) | `3125-3127` | +1 copy | | +1 copy | |
| FFN depth mix (`mix_a_conv`/`mix_a` + `mix_b`) | `3141-3148` | 2 | 2 | 2 | 2 |
| FFN control (`ctrl_down_ks8`,`ctrl_post_w4`,`ctrl_norm`) | `3145` → `3492/3510/3516` | — | — | 3 | 3 |
| router (`mmv_l`) | `3207` | 1 | 1 | 1 | 1 |
| MoE gate_up (`mmv6` SITU=1) | `3287` | 1 | 1 | 1 | 1 |
| MoE down (`mmv_moe` → `mmv6`) | `3354` | 1 | 1 | 1 | 1 |
| post-attn conv | — | 0 (deferred into the next mix, `3132-3137`) | | | |
| post-FFN conv | — | 0 (deferred, `3362-3368`) | | | |
| **dispatches / visit** | | **22** | **24** | **29** | **31** |
| **barrier epochs / visit** | | **14** | **14** | **20** | **20** |

Rules used: window slots never dispatch `kv_commit` *and* `kv_tail` — `ts == usize::MAX` selects
`kv_commit` (`3096-3098`), KVarN full slots select `kv_tail` (`2820-2830`), one of the two always,
both inside L1152. `arms` bits 0/2/4 are off by default (`arms_for`, `engine.rs:3753-3782`:
`router_fused`/`ctrl_packed` are opt-in), so `ctrl_ks8` (default on, `ctrl_ks8_on`,
`engine.rs:270-273`) owns both control sites including the FFN one (`nc == 1`, `3426`).

Step totals (`n=1`): visits **1238** dispatches + prelude norm (`4008`) + `gather` (`4085`) + 1 head
chunk (`4127`) = **1241 dispatches**; copies 14 (8 block + 2 `pre_out` + 4 bank, `4023-4027`,
`4038-4042`, `4029`, `4044`); epochs **830** (visits 335 + 480, +3 coda, +12 copy epochs; bank
copies share one epoch per pass).

`n=4/8` verify (`spec=2`): identical visit structure; `router_dedup` replaces the two-dispatch
router chain 1:1 and adds one explicit barrier (`3244`), `mmv6_dedup_down` replaces `mmv_moe` 1:1
for `fmt == 11` (20 layers, `3351-3352`), gate_up stays `mmv_moe_situ` with `SORTED=1`.
**1289 dispatches / 878 epochs.** Projections switch to `mmv7` (`4002`/`4004`) with the same one
dispatch per tensor (`mmv_l` chunk loop, `1660-1690`; `chunk = 16` ⇒ one chunk for `n ≤ 8`).

### 1.3 Hazard table: which of the 830 epochs are genuine

| edge | producer → consumer (buffers) | verdict |
|---|---|---|
| mix_a → mix_b | `mixp[i]` partials (`2290-2302`) | genuine RAW |
| mix_b → proj | `inp`/`nrm` gains (`2633` → `2672`) | genuine RAW |
| proj → conv_kv | `kpre`/`vpre` (`2683` → `2692`) | genuine RAW |
| conv_kv → qkvr | `b.k`,`b.v` (`2699` → `2743`) | genuine RAW |
| qkvr → L1117b | `r` clipped, `k/v` rotated **in place** (`2743` → `2806`) | genuine RAW |
| L1117b → L1152 | `bkv` planes, `tab` (`2832` → `3091`) | genuine RAW |
| L1152 → merge | `part` (`3100` → `3108/3117`) | genuine RAW |
| merge → o | `att` (`3117` → `3123`) | genuine RAW |
| **o → block copy** | `opre` written / `x` read, `b[j]` written — disjoint (`3123`,`3126`) | **REMOVABLE (8/step)** |
| copy/o → FFN mix | `x` (copy), `opre` (conv folded into mix) | genuine RAW |
| FFN mix → router | `xn` (`3148` → `3207`) | genuine RAW |
| router → gate_up | `ids`,`rw` (`3207`/`3242` → `3287`) | genuine RAW |
| gate_up → down | `act` (`3287` → `3354`) | genuine RAW |
| down → next mix_a_conv | `dn`,`rw` comb (`3354` → next `2225`) | genuine RAW |
| ctrl_down_ks8 → ctrl_post_w4 | `cgate` (`3492` → `3510`) | genuine RAW |
| ctrl_post_w4 → ctrl_norm | gate output, normalized **in place** (`3510` → `3516`) | genuine RAW |
| ctrl_norm → proj | `nrm` (`3516` → `2672`) | genuine RAW |
| prelude norm → first mix | `x` (`4008`) | genuine RAW |
| gather → head | `hg` (`4085` → `4127`) | genuine RAW |

Removable, exactly: **8 epochs/step** (one per `ip % 6 == 0` visit). Both commands are
group-legal under the `Rec` contract (`gpu.rs:764-766`: a grouped copy must not read what a
same-group dispatch writes — the copy reads `b.x`, `o` writes `b.opre`). One `group_begin_t`/
`group_end` around `engine.rs:3123-3127`. Expected **15-25 µs**, bit-exact.

Non-issues worth recording so they are not re-proposed:

- the 48-loop `mbb_bank` / `pre_out` copies are already grouped or single (`4023-4027`, `4038-4042`);
- `dispatch_indirect` participates in groups (`gpu.rs:922-947`), so `attn3` + `kv_commit` already
  share one epoch — this is the Wave-1 "attn3+kv_commit grouped indirects (−48 epochs)" win;
- the explicit barriers that remain (`1702/1705`, `1808/1813`, `2937`, `3244`) are prefill split-K,
  the QSA-union `INDIRECT_COMMAND_READ` guard (off for `n=1`: `qsa_union` needs `n ∈ 2..=4`,
  `plan_batch` `4277-4279`), and the verify dedup barrier. **The dedup barrier at `3244` is
  documented as removable** ("in-CB dispatch ordering already covers the shader → shader reads",
  `3212-3216`) and costs 48 epochs/verify round (~0.1 ms) — banked as an A/B, not as a design;
- grouping siblings buys ~nothing measurable: `mmv6_proj_uber` fused 208 dispatches/step for
  **10-20 µs** (`kernel-kb/records/2026-11-30_mmv6-proj_uber_attempt01.md`), packed ctrl 96
  dispatches for 0-0.15 ms tail, and 1,000-epoch-style "fewer barriers between siblings" is
  already in place. The uber record's own conclusion — barriers, not dispatch count — is
  confirmed by the epoch table above.

### 1.4 What the 1.4 ms of epoch tax really is

~830 epochs × 1.7 µs. Removing epochs without changing math is possible only where an epoch
separates two **independent** commands (8 found). Every further saving requires deleting an epoch
by fusing a producer into a consumer (P6 class), i.e. **96 epochs available** by folding
`qkvr`+`reltab`+`kvq` into `conv_kv`/`attn3` (playbook §P6.1: entry 0.15-0.30 ms, deep in the two
most delicate shaders). That is the only remaining multi-epoch target; treat it as a separate
project, not a Wave.

---

## 2. Residual-add + RMSNorm: already fused, 50 norms remain

The fused form is `mix_b`: it computes the 6-way state softmax, `y = Σ w_s·state_s` (+`nq`
query rows) and, when `norm` is set, the RMSNorm with gain in the **same** dispatch
(`Mix.norm` → `Push`, `engine.rs:2263-2266`; shader `mix_b.comp` `nw[3]`/`eps`). Call sites:

| call site | norm target | buffers | counted |
|---|---|---|---|
| `2633` (`am` mix, `norm: Some((gains, eps))`, `2627-2630`) | attention input norm | `inp[0..2]` ← `x`+blocks, gains `attn_norm` / `attn_{q,k,v}_inp_norm` | 48 visits (all but layer 0) |
| `3147` (FFN mix, `norm: Some(([fnw;3], eps))`) | FFN input norm | `xn` ← `x`+blocks, gain `ffn_norm` | 48 visits |
| `4066` (final mix, `norm: Some(([onw;3], eps))`) | output norm | `hn` ← 4 blocks + `x`, gain `output_norm` | 1 |

So the "48 attn + 48 FFN add_norm barriers" are **0**; those two norms cost zero extra
dispatches and zero extra epochs. The standalone norms actually executed per step are **50**:

| site | line | grid at `n=1` | purpose | fusable? |
|---|---|---:|---|---|
| prelude `rmsnorm` (`token_embd_norm`) | `4008` | (1,1,1) | `emb → x` | no (RAW into the first mix) |
| `rmsnorm_n` for layer 0's attention input | `2649-2651` | (1,1,1) | `x → nrm[0]` (`rq` absent) | into the proj epilogue (P6.2, 1 dispatch/step) |
| `ctrl_norm` after `ctrl_post_w4` | `3515-3517` | (n,3,1) → 3 WGs | gate output normalized in place | **4-8 of the 48/step**: `ctrl_post_w4` is 64-thread (`local_size_x = 64`, grid (144,n,3)) while `rmsnorm.comp` is a 256-thread `wg_sum` (`rmsnorm.comp:8`, `40`). Folding changes the reduction width ⇒ **not bit-exact** (KL gate + stream re-baseline, exactly the caveat in the decode playbook §2.5) |
| same, FFN control | `3515-3517` via `3145` | (n,1,1) → 1 WG | `mx → xn` | idem |

Budget: 48 control norms × ~2-3 µs (3-WG dispatch + epoch) = **0.10-0.15 ms** — real but an order
of magnitude below the MoE item, and it can only be taken with a numerics re-baseline. A cheaper
alternative with the same bytes: nothing (the norms move 0.9 MB/step).

---

## 3. `output.weight` (`Q5_K`, 201024×2304, 303.67 MiB) at `n=1`

Path (`record_into` head block, `4082-4130`): `nout = 1` → `chunk = 16`, `nb = 1` →
`kh.choice(head,false,1)` → `mmv_pipe` → one dispatch, `mmv7` excluded by `nb > 1` (`4104-4107`).
`Q5_K` is `fmt = 4` (`model.rs:106-126`), `row_bytes = 1584`, `k = 2304`.

Evidence from the persisted tune artifact (still `v21`: the working tree is at
`CANDIDATES_VERSION = 22`, `tune.rs:128-136`, whose only change drops single-row `mmv` where
`mmv7` is a candidate — a `nb > 1` key, so the `nb = 1` head's candidate set is unchanged and only
the cached *ranking* is stale) (`~/.cache/cherry-inkling2/tune-03-00.0.json`, key
`v21-f4-k2304-m201024-rb1584-dense-nb1`): **choice `3402` = mmv6, flags 4 (`UNR=1`), `WAVES=2`**
(`v20` had `3002`). Not `mmv` (0), not `mmv3`, not `mmv4`, not `mmv7`; `mmv7` only appears at
`nb ≥ 2` (`4002`/`4004`, used by verify).

Cost: 201024 × 1584 B = **318,422,016 B = 303.67 MiB = 9.94 %** of the 3.2043 GB step. Floor
**628 µs** @507 GB/s, **647 µs** at the measured 491.8 GB/s (roofline audit §2.2, `bench-mmv`
`mmv6 w4`). `3402`'s grid is 201024/(8·2) = **12,564 workgroups of 128 threads** (157 WG/CU), so
occupancy is not the limiter; the kernel is within ~3 % of streaming. Unlike the MoE/dense shapes,
the head's 304 MB working set cannot sit in the 128 MB Infinity Cache, so its 8-replay tuner
ranking is cold-representative — no cache-flattery caveat applies here.

**Answer: no ms on the table.** Remaining head levers are byte-level, i.e. bundle changes:
`Q4_K` head 1584 → 1296 B/row ⇒ 260.5 MB ⇒ 514 µs (−114 µs), `IQ4_XS` similar; both need the
quality gate on the logit band (roofline audit D6). Do not spend a decode session here.

---

## 4. Top-3 concrete next optimizations (highest expected ms)

Ranked on measured loss, with the exactness class and the gate that decides each.

### 4.1 #1 — MoE gate_up + down bandwidth at `n=1`: ~**1.3 ms**

Measured in-engine (`engine/LOG.md` L-002, `AUX_PROF`, depth 0): `moe_gate_up` 2.17 ms (floor
1.432), `moe_down` 1.62 ms (floor 1.131) ⇒ **+1.23 ms** of loss; the later 2.17-2.38 / 1.62-1.73
ranges (roofline audit §6.1) put it at 60-70 % of DRAM. Grid is *not* the cause (gate_up = 2304
waves = 28.8/CU at `n=1`), so this is per-byte issue work in the IQ2/IQ3/NVFP4 decode, not a
scheduling or barrier defect. Choices in the `v21` artifact: `3408` gate_up-SITU for `fmt 6/7/8`,
`3402` for `fmt 9`, down `3402` (`fmt 10`) / `3401` (`fmt 11`) — all `nb = 1` keys, whose candidate
set `v22` does not change, but a re-tune is pending on the box. Code: `mmv_moe_situ` `engine.rs:2014-2062`,
`mmv_moe` `1975-2013`, dispatch sites `3287` and `3343-3354`.

Next actions, in order of cost/benefit:
1. one `AUX_PROF=1 AUX_NO_GROUPS=1` run to separate `moe_gate_up_situ` from `down` per visit
   (tags inside L1071-type groups overlap; these two are standalone and therefore trustworthy);
2. cold-ranking check: `tune_one` fixes 8 pairs on 8 experts (`tune.rs:176-180`, ids `i·13 mod
   128`) and replays the same dispatch 8× (`tune.rs:271`, `295`) — at `n=1` that working set is
   only 12-16 MB, i.e. **Infinity-Cache resident**, so the tuner ranks every candidate hot.
   Re-rank with rotating expert ids (`>192 MB` pool) before trusting `3408`/`3402`; `v22` does not
   fix this for `nb = 1` (it only re-ranks `nb > 1`), so a rotating-pool arm is still needed;
3. only then kernel work. Bit-exact levers: `mmv6_min_wgs(t, ch, pairs, floor)` is documented
   bit-identical (`tune.rs:33-52`) but is currently wired **only** for `label == "q"`
   (`1656-1658`) and `mmv_moe_situ` (`2021`); it changes WG shape, not the sum. Non-bit-exact
   (row-count-invariant) levers: `RPW`/`LPR` and `WAVES` beyond the tuned set — KL gate.
   Do **not** expect dedup to help at `n=1` (8 pairs → E[unique] ≈ 7.76, −3 % bytes).

### 4.2 #2 — depth-mix width: ~**0.85 ms measured, 0.2-0.35 ms recoverable**

The mix is 240 of the 1241 dispatches (19 %) and 0.98 ms (L-002) for ~0.15 ms of bytes. It is
recorded **mutually exclusive with the default conv fold**:

```text
engine.rs:2243  let w32 = mix32_on() && self.n <= 16 && D % 32 == 0 &&
                         self.g().supports_w32() && ms.iter().all(|m| m.conv.is_none());
engine.rs:2245-2249 (wave64 grid (n, 9, 1) at 2248; mix_a_conv at 2225 → grid (n, D/256 = 9, 1));
engine.rs:2252 (mix_b grid_b = (n, 36, 1)); dispatches at 2294 / 2300
```

`mix_conv_fuse()` is on by default (`engine.rs:88-91`), so every decode mix carries a
`PendingConv` and `CHERRY_MIX32` (`engine.rs:138-141`) is **dead on the decode path**. At `n=1`
phase A is **9 WGs of 256 threads (0.11 WG/CU)** and phase B 36 WGs of 64 — the most
under-parallel kernel in the step; the 72-slice wave32 twins (`mix_a_32.comp`, `mix_b_32.comp`)
exist but cannot be selected.

Action: port the conv body (already exact in `mix_a_conv.comp` / the `mix_b.comp` commit block,
`2203-2236`, `2270-2286`) into a 72-slice wave32 pair, then let `mixes()` choose it. Line numbers
to touch: `2243-2252` + `2291-2302` (`mixes`), `2225` (`mix_a_conv` grid). Exactness: different reduction tree
(9 → 72 partials) ⇒ KL + spec re-baseline, exactly as the plan's P2c already specifies
(`kernel-kb/records/2026-11-30_mix-a-conv-fold_attempt02.md` records `mix32` as unmeasured).
Expected: 0.98 → 0.60-0.70 ms at `n=1`; at `n=4/8` the grid goes 36 → 288 WGs.

### 4.3 #3 — attention grid width at the 1024-key window: ~**0.15 ms**, cheapest test in the list

Every window visit reads ≤ `window` = 1024 keys and is chunked at a hard-coded 256
(`write_tick` `2509`: `chunking(n, maxkeys_swa, 256)`), so `nch = ceil(min(pos+1,1024)/256)` =
2 at ~300 positions, 4 once the window fills, and `attn3` is an indirect `(nch, 8, n)` =
**16-32 workgroups of 256 threads** (`3091`; tick words `w[12..14]` at `2523-2525`).
Measured `attn3` 0.36 ms/step at depth 0 (L-002; a depth-0 start around 300 positions gives
`nch = 2`) against a ~0.16 ms KV
floor (80 MiB of window rings, roofline audit §2.3) — i.e. **0.2-0.4 WG/CU**. `attn_merge` then
sums `nch` chunks (`attn_merge.comp:24`).

Action: make the 256 a knob (`AUX_CKS`) at `engine.rs:2509` and sweep 128/64; `attn_chunk`
(`engine.rs:142-149`) and the merge already handle any `nch`, and `kmax` stays clamped at 256
(`3096`). Exactness: chunk boundaries are depth-invariant while `pos + 1 ≥ window` (same as
today), but the merge's max/sum partition changes ⇒ KL + spec-check re-baseline. Expected
0.36 → 0.22-0.28 ms at ~300 positions (`nch` 2 → 3 at 128, 5 at 64) and more once the window
fills (4 → 8/16), the same at **every** depth (the window is fixed), plus wider merge grids at
`n=4/8`.

### 4.4 Ranked separately: dispatch/barrier/fusion-only items

| item | lines | epochs/dispatches removed | expected | exactness |
|---|---|---:|---|---|
| group `o` + residual-block copy | `3123-3127` | 8 epochs | 15-25 µs | bit-exact |
| drop the verify dedup barrier | `3244` | 48 epochs (verify) | ~0.1 ms/round | bit-exact (already documented) |
| fold `qkvr`+`reltab`+`kvq` into conv/attn (P6.1) | `2741-2832`, `3091` | up to 96 epochs + 2 dispatches/visit | 0.15-0.30 ms | bit-identical only if the clip/rot/relbias order is reproduced |
| fold the 48 post-gate norms into `ctrl_post_w4` | `3510-3517` | 48 dispatches + 48 epochs | 0.10-0.15 ms | **not** bit-exact (256→64-thread reduction) |
| skip `gather` when `outs == 0..n` | `4082-4085` | 1 dispatch + 1 epoch | ~4 µs | bit-exact |

Do **not** re-open: projection uber-dispatch (measured −10-20 µs), packed controls
(wall-neutral), `router_fused`/`router_fused_dedup` (slower than `mmv`+`router` at every `n`,
`kernel-kb/records/2026-11-30_router-*`), grouped `mmv7` MoE on `spec=2` (bit-identity dead end),
single-pass mix (2.22 vs 0.98 ms), grid-polling barriers (53 µs), stage-exact barrier masks
(L-016 hang, nothing measurable).

---

## 5. Verify-specific conclusion (`n=4/8`)

The premise "verify has 14-18 ms of non-DRAM overhead" is consistent with the byte tables but
**not** with a dispatch/barrier explanation: `n=4/8` records **1289 dispatches / 878 epochs**, i.e.
the same order as solo, and every visit's epoch count is identical (§1.2). What grows is (a) expert
bytes — 7.11 GB / 12.31 GB per round without dedup, 6.53 / 10.12 GB with the exact dedup already
shipped (`mmv6_dedup_down` for `fmt 11`, `router_dedup`), and (b) per-row arithmetic in
`mmv7`/`mix_b`/`attn3`. Concretely, at 65-70 % DRAM efficiency the `n=4` MoE term alone is
~10.2/0.65 ≈ 15.7 ms against a 10.2 ms floor — **that** is the 14-18 ms, and it is the same #1 item.
Two engine-side levers remain on the verify side and both are A/B'd already:
`CHERRY_MOE_DEDUP_GU=1` (gate_up dedup, 1.02-1.03× at `n=4`, parity at `n=8`) and extending
`mmv6_dedup_down` from `fmt 11` to `fmt 10` (4 layers, `3351-3352`). The `n=4` wall/floor ratio
(34.4 / 14.02 = 2.45×) is worse than `n=8` (36.4 / 24.27 = 1.50×), which no byte model explains —
**profile `n=4` before touching it**; a quadratic-in-rows term (attention chunking at `n=4`,
`nch_max = PART_BYTES/(n·8·392·4)`, `engine.rs:144`) is the first suspect.

---

## 6. Verification limits

Read-only source, GGUF-header and tune-artifact analysis. No GPU dispatch, no Cargo build, no
repository edit. Dispatch/epoch counts are static path counts of the recording code for the
bench shape; they are exact for the branch conditions quoted but were not confirmed by
`AUX_PROF`/`RGP` in this session. Per-kernel ms are cited measurements from earlier sessions
(`LOG.md` L-002/L-003/L-027, `docs/research/2026-11-29-*`), not re-measured. The 1.7 µs/epoch
figure is a derived average (step minus profiler sum, divided by the static epoch count), not a
timestamped per-epoch measurement; the `o`+copy and dedup-barrier savings assume it.
