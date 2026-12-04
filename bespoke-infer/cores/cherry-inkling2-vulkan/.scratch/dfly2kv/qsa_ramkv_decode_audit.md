# Forensic audit: plain decode on `--qsa --ram-kv` 64.7 → 38.7 t/s

Read-only audit. Sources: `/mnt/dura/inkling/shell-logs/core-inkling-2-mini.log`,
`/mnt/dura/inkling/shell-logs/requests.jsonl`, `bespoke-infer/cores/cherry-inkling2-vulkan/**`
(working tree = HEAD `20f297a` + uncommitted QSA work; the **deployed** binary at 21:39 is HEAD
`20f297a`, identified below). No repo files edited, no GPU commands run.

---

## Verdict (short)

1. **The 38.7 t/s run was solo, not contended.** Its only overlapping request never produced
   timings; the same boot decodes at 34.2 t/s on a clean 66-token text turn 70 s earlier
   (`21:38:05`, concurrency 0). Concurrency does *not* explain the drop — the 64.7 t/s run was the
   *more* contended one (3 overlapping requests).
2. **This is not "the same workload at a different K".** Between the two events the server was
   rebooted with `CHERRY_QSA_K` 512 → 1024 (and `local` 64 → 0, implied by `EXQW`):
   log:3391 `budget 512 blocks, local 64` vs log:3501 `budget 1024 blocks, local 0`. The deployed
   binary is commit `20f297a` ("QSA QW=1024 window exclusion + K=1024").
3. **Two independent mechanisms, both keyed off `kblk` (blocks), neither of them concurrency:**
   - **`short_dense` ceiling**: `short_dense = maxkeys <= 4*kblk` (`engine.rs:4600-4601`). At
     K=512 the dense bypass ends at 2,048 tokens; at K=1024 it ends at **4,096**. The 758-prompt
     image generation (758 → 4,982 tokens) therefore **never leaves the dense `attn3` path** over
     the pinned host pool, which is ~2× less PCIe-efficient per key than the `attn_qsa` gather.
     Identical 758-token image prompts ran **66–69 t/s** under K=512 earlier the same day
     (13:17–13:42, boot log:2837), vs **37.3/37.7/38.7** at 21:34–21:39.
   - **Selection budget**: keys/step = `4·K + QW + ~15` = **3,088 → 5,136** (×1.66) for every turn
     deep enough to use the gather. Deep text decode went 17.3 ms → 29.2 ms/step (×1.69).
4. **~6–9 ms/step of the regression is not yet attributable, and it is on the critical path of
   the decision.** Applying the old binary's per-key cost to the new key count predicts ~20 ms,
   not 29.2 (§4.4). Boot 3495 is the first boot on `20f297a`, which also changed the MoE matvec's
   ksigns LDS loop and the score/select shaders. **Before adopting K=1024 or writing any kernel
   work, run one binary with `CHERRY_QSA_K=512` vs `1024` under `AUX_PROF=1`** (§7); if the
   constant survives at K=512, the regression is in `20f297a`, not in K.

---

## 1. Trace evidence

### 1.1 The two events

| start–end | prompt_n | text / image rows | gen | drafted | t/s | ms/step | overlap (live) |
|---|---|---:|---:|---:|---:|---:|---|
| 19:01:50–19:03:09 | 1,064 | 57 / **1,007** | 4,998 | 0 | **64.7** | 15.46 | 3 (a 122k seq decoding 57–58 t/s throughout) |
| 21:34:36–21:36:31 | 758 | 69 / **689** | 4,224 | 0 | 37.3 | 26.8 | 3 (a 39.6k seq at 65.5 t/s throughout) |
| 21:39:15–21:40:23 | 758 | 69 / **689** | 2,577 | 0 | **38.7** | **25.8** | 1 (request with null timings) |

All three are **image turns** (`prompt_n` − `usage.prompt_tokens` = image rows), which is why all
have `drafted 0`: image turns are barred from speculation (§5). The 21:34 run is in fact a *cleaner*
comparison than 21:39 — same prompt shape, deeper generation, a 1-row pass competing with a 4-row
verify pass that itself sustained 65.5 t/s.

Concurrency is measured from `requests.jsonl` intervals `[ts, ts+ms]`. The 19:01 run shared the GPU
with a live 122k-token sequence decoding 57–58 t/s the whole time (requests at 19:01:51, 19:02:14,
19:02:58). The 21:39 run shared it with a request whose `timings` are null (`status` 200, no
`prompt_n`). A clean solo data point in the same boot: `21:38:05`, cache 45,473, 66 new tokens,
79 generated, **34.2 t/s**, zero overlap — so 34–35 t/s is that boot's no-spec floor, not a
contention artifact.

### 1.2 Identical workload earlier, K=512 (the A/B that matters)

Boot log:2837 (`budget 512 blocks, local 64`, KVarN recipe, `--ram-kv`), image turns only:

```
13:17:11  prompt 747 (689 img)  gen 2384   69.3 t/s
13:19:26  prompt 748 (689 img)  gen 3481   67.6
13:22:06  prompt 747 (689 img)  gen 3719   67.1
13:25:24  prompt 757 (689 img)  gen 4362   66.6
13:28:03  prompt 749 (689 img)  gen 3356   67.6
13:31:18  prompt 778 (689 img)  gen 2183   69.1
13:33:30  prompt 790 (689 img)  gen 2942   67.8
13:36:39  prompt 791 (689 img)  gen 5199   66.1   (depth 791 → 5,990, past the 2,048 gate)
13:38:54  prompt 791 (689 img)  gen 2824   67.7   (3 overlapping requests)
13:41:59  prompt 750 (689 img)  gen 2335   68.7   (7 overlapping requests)
```

Same prompt shape, same recipe, same host pool, same 2-slot serve, a text sequence concurrently at
~58–60 t/s — and 10/10 runs inside 66.1–69.3 t/s regardless of overlap (3 and 7 live requests at
13:38/13:41 did not dent it). **66–69 → 37–39 t/s is the regression, and only the boot config
differs.**

### 1.3 Boot config delta (log)

| boot | line | qsa line | recipe / flags |
|---|---|---|---|
| 3385 (covers 19:01) | log:3391 | `budget 512 blocks, local 64, sink 4` | kvarn6/5/4, **qsa true, ram-kv true**, speculation true |
| 3495 (covers 21:39) | log:3501 | `budget 1024 blocks, local 0, sink 4` | identical recipe and flags |

Both print `1280 KV pages (3600 MiB)`, `VRAM 13941/16368`, `4096 MiB pageable state budget (from 12
state slots)`, `0 MiB staging GTT` — no VRAM/host-memory difference. `local 0` is not an
independent knob: `qsa.rs:222` defaults `local` to 0 whenever `CHERRY_QSA_EXCLUDE_QW` (default
ON) is set. So the *only* intentional deltas are **K 512→1024** and the `EXQW` shader change from
`20f297a`.

Deployed-binary identification: HEAD's boot line is `budget {kblk} blocks, local {}, sink {}`
(HEAD `engine.rs:1557`); the working tree prints `budget [..] blocks (stride .., union cap ..)
... qw ..` (`engine.rs:1562-1564`). The 21:23 boot printed the **old** form ⇒ deployed = HEAD
`20f297a`, i.e. QW is the hard-coded 1,024 shader constant (`QsaCfg` at that commit has no `qw`
field) and `qsa_union_cap(kblk) = ceil((4k+64)/32)+3`.

### 1.4 Text-only turns under K=1024, 20:30–21:40 (what the user asked for)

No-spec (`drafted 0`), text-only, deep, from `requests.jsonl` (`cache_n` = reused prefix):

| start | depth (cache+pn) | gen | t/s | ms/step | overlap |
|---|---:|---:|---:|---:|---:|
| 21:14:55 | 76,561 | 174 | 35.5 | 28.2 | 0 |
| 21:15:04 | 84,883 | 146 | 32.2 | 31.1 | 0 |
| 21:15:24 | 92,468 | 146 | 34.9 | 28.7 | 0 |
| 21:16:59 | 101,137 | 1,553 | 33.7 | 29.7 | 0 |
| 21:20:46 | 111,330 | 146 | 34.0 | 29.4 | 0 |
| 21:21:09 | 118,710 | 146 | 33.6 | 29.8 | 0 |
| 21:22:38 | 135,279 | 252 | 34.1 | 29.3 | 0 |
| 21:24:42 | 160,952 | 171 | 32.3 | 31.0 | 0 |
| 21:25:42 | 185,051 | 174 | 31.7 | 31.5 | 0 |
| 21:27:40 | 192,065 | 3,480 | 32.7 | 30.6 | 0 |
| **21:38:05** | **45,539** | **79** | **34.2** | **29.2** | **0** |

Same-shape turns in the K=512 boot (3385): **53.5–58.5 t/s** at 111k–167k depth
(e.g. `19:07:51` depth 155,766 → 54.2; `18:58:27` depth 122,649 → 57.7; `19:00:29` → 57.2).
Spec-favoured turns in the K=1024 boot still did well (`21:34:36`, 39.6k depth, 4,100/4,731
accepted → **65.5 t/s**; `21:30:00`, 9k→14k, 3,148/4,348 → 49.9): the GPU was not globally slow.
**Result: on `--qsa --ram-kv`, no-spec decode was ~1.7× slower across the whole K=1024 boot, at
every depth, in both paths.**

---

## 2. Code path walk (what runs on an n=1 decode)

### 2.1 Speculation is refused for image turns

`serve.rs:412-415`:

```rust
// L-010: image rows come from the injection path; the speculative buckets carry no images -> never attach
if a.fed == a.reused && cands_ok(a) && a.spans.is_empty() && a.reused < e.borrow().draft_ctx() && ...
```

`a.spans` is the image-span list built in `prepare` (`serve.rs:188-208`, stored at
`serve.rs:1155/1239`). Non-empty ⇒ no attach ⇒ `drafted 0` for every image turn (all evidence
above). See §5 for how hard it would be to lift.

### 2.2 `short_dense` / `qsa_chain` (the image-turn mechanism)

`engine.rs:4600-4602` (HEAD `4578-4580`):

```rust
let short_dense = CHERRY_QSA_SHORT != 0 && qsa.as_ref().is_some_and(|q| maxkeys.0 <= 4 * q.cfg.kblk);
let qsa_chain = qsa && !short_dense;
```

`maxkeys.0` is this pass's max position+1. With `kblk=1024` the dense bypass covers **4,096**
tokens; the 758→4,982 generation spends 3,338 of its 4,224 tokens inside it. Inside the bypass
`qsa_q`/`qsa_score`/`qsa_sel`/`attn_qsa`/`attn_qsa_merge` are all skipped (`engine.rs:3153-3160`
comment) and plain `attn3` reads **every key** from the host pool (`engine.rs:3352-3356`). The dense
read is legal only because the batch is QSA-armed — the hard refusal
`engine.rs:4079` (`"the KV pool is host-resident … only QSA-masked passes may run"`) exempts
`qsa==true` passes, per L-021b's "short dense" design (`engine.rs:4076-4078`, `LOG.md:1875-1900`).

### 2.3 What K changes on a gather pass (n=1)

`engine.rs:3154-3222`, `3344-3356`, `3375-3382`; K is `q.cfg.k[i]`/`kblk` (blocks of 4 tokens;
`qsa.rs:56-59`).

| quantity | K=512 | K=1024 | site |
|---|---:|---:|---|
| selected blocks per layer (`nsel = min(nblk_g, ki)`) | 512 | 1024 | `qsa_sel` push `.u(ki)` `engine.rs:3183` |
| keys gathered/step = `4·nsel + (QW+~15)` | **3,088** | **5,136** | `attn_qsa.comp:79-82` |
| `qattn` splits, n=1 path (`ceil((4ki+QW+31)/512)`) | **7** | **11** | `engine.rs:3221` |
| union `nch_cap` (n∈2..=4 only) | 69 | 133 | `engine.rs:3196`, `4586-4587` |
| `sel` row stride / bytes | 512 / 128 KiB | 1024 / 256 KiB | `qsa.rs:149` |
| `uhead` entries `4k+64` | 2,112 | 4,160 | `qsa.rs:48,154` |
| merge fold count (`attn_qsa_merge`, `nch=qattn`) | 7 | 11 | `engine.rs:3379-3381` |

**`qsa_union`/`attn_qsa_u` do not run on plain decode**: gate `(2..=4).contains(&n)`
(`engine.rs:4607`; HEAD `4585`), and `attn_qsa_u.comp:42` zero-fills and returns when `nrow < 2`.
So a plain decode dispatches `attn_qsa` per row with grid `(qattn, 8, n)` = 11×8 = 88 workgroups per
layer (704/step), of which ~10×8 carry keys at 45k depth; the 11th is a pure zero-partial write.

`qsa_k` (the block-key append) is **never** skipped by `short_dense` (`engine.rs:2996-3050`), so
`qsa_frontier` stays seamless across the 2,048/4,096 boundary; it is not K-dependent and measured
0.18–0.30 ms/step (`LOG.md:1885-1893`).

---

## 3. `attn_qsa.comp`: how the host-pool read is shaped

- **Chunking**: one workgroup per (chunk `c`, kv-head `g`, row `r`); a chunk is `KMAX=512` keys =
  **128 consecutive `sel[]` entries** (4 keys per block). `nch` = `qattn`, constant per visit
  (`attn_qsa.comp:10-15`, `36-37`, `100`).
- **`sel[]` order**: emitted **ascending by block id** ("strictly-above … threshold-tie ascending
  (lowest block id wins)", `qsa_sel.comp:18-19`, D-DET in `LOG.md:2269-2290`), `-1` padded. The
  header comment at `attn_qsa.comp:5-6` still says "emission order" — stale; the code depends on
  ascending order for PCIe locality. Row stride = `kstride` = `cfg.kblk` (`engine.rs:3192`), i.e.
  **the stride doubles with K even though only `nsel` entries are valid** (`attn_qsa.comp:79-80`
  reads `n_sel = min(nblk_g, p.nsel)`).
- **Slot→key**: `qsa_key` (`attn_qsa.comp:53-58`) — slots `[0, 4·n_sel)` walk the sel blocks
  (4 contiguous keys each), everything past that walks the **exact window** `[kme, pos]` with
  `kme = (pos+1-QW) & ~31` (`:81`). So per step: `4·n_sel` remote keys **+ 1,024 window keys**,
  always. `EXQW` keeps window blocks out of candidacy (`qsa.rs:173-180`), so the window is pure
  extra exact reads, never wasted slots.
- **Thread→key**: phase 1 (K scores) is **one key per thread**, two iterations of 256 threads
  (`:109-117`); 4 adjacent threads therefore read the 4 keys of one block, and consecutive groups
  read consecutive blocks — ascending, but block-to-block scattered (a selected block is 4 keys at
  a random 4-token offset in a 128-key tile). Phase 3 (V) remaps to 16 threads per key over 8 dims
  each (`:287-314`), i.e. V reads are 16-wide per key.
- **KVarN over PCIe**: `kvn_tile` (`kv.glsl:89-94`) resolves the 128-key tile, then
  `kvn_row8(KQ, tl, crow, l, true, v)` runs **inside the 16-iteration `l` loop**
  (`attn_qsa.comp:121-134`). With `chan=true` that call re-fetches the axes for every 8-dim group:
  `kvn_kaxes8` reads `Ak` 2×vec4 + `Bk` 1×uvec4 = **64 B**, plus the 2 B gauge (`kv.glsl:203-211`,
  `298-310`) → **~74 B of axis per 8 dims per key per head**, versus 16 B of codes. The tile axis
  block is 1,024 B (`kv_tile_bytes`, `kv.glsl:51-52`) and is shared by all 128 keys of the tile, so
  it only pays off if it stays in L2. `kv.glsl:296-297` states this explicitly: `kvn_row8` is "the
  portable loader for the prefill / attn2 / audit paths; **hot decode loops hoist `kvn_kaxes8` + the
  V axes across their key loop instead (L-018)**". `attn_qsa` uses the *un-hoisted* portable one.
- **Working set**: per selected block you touch one tile axis per (head, layer):
  `K·8·8·1 KiB` = **4 MiB at K=512** (exactly RDNA2's 4 MiB L2) and **8 MiB at K=1024**. That is the
  only quantity in the gather that grows *linearly in blocks* while buying no FLOPs; it is the
  prime suspect for the superlinear part of the regression (§4.4).
- **Extra dispatches at K=1024**: 11 vs 7 `attn_qsa` splits (+4 zero/key chunks per layer),
  `attn_qsa_merge` fold 11 vs 7, `qsa_sel` emits 1,024 vs 512 ids (one workgroup per row,
  `engine.rs:3189`), `qsa_union` (verify only) 4,160 vs 2,112 entries. Individually ≤0.3 ms/step
  (`LOG.md:1888-1890`), together maybe 0.5–1.0 ms.

Chunk count is therefore **not** depth-dependent (the grid is fixed per visit) — the audit premise
that K=1024 might thrash via extra dispatches is right in kind but small; the byte volume is the
dominant term, and the L2 working set is the plausible nonlinearity.

---

## 4. Cost model with the log's numbers

### 4.1 Bytes per key (the KVarN recipe actually deployed)

`full=kvarn6/6 ×3, kvarn5/5 ×2, kvarn5/4 ×2, kvarn4/4 ×1` (log:3503). One slot's K (or V) row is
`8 kv-heads × 128 dims` at N bits, so across the 8 full-attention slots one token costs:

```
3·(768+768) + 2·(640+640) + 2·(640+512) + (512+512) = 10,496 B / key
```

which checks against the pool: `3600 MiB / 1280 pages / 256 tok` = **11,520 B/token** (log:3502-3503;
the remainder is the SWA rings and per-tile scales). Caveat for anyone reusing the plan numbers: the
working tree's `bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-deep-quality-plan.md:196-215` computes MB/step with
4,096 B/key, which is the *bf16 per-layer* figure, not the deployed KVarN recipe's whole-model
10,496 B/key — its MB/step column is ~2.6× low.

### 4.2 Keys/step and the measured anchors

| run | keys/step | KV bytes/step | step | source |
|---|---:|---:|---:|---|
| deep n=1, K=512, gather | 3,088 | 32.4 MB | 17.3 ms (57.7 t/s) | boot 3385, `18:58:27`; L-017b `LOG.md:1036` independently: 131k host pool 19.22 ms |
| deep n=1, K=1024, gather | 5,136 | 53.9 MB | 29.2 ms (34.2 t/s) | boot 3495, `21:38:05` |
| image dense (n=1), K=1024 | ~2,050 avg | 21.5 MB | 25.8 ms (38.7) | boot 3495, `21:39:15` |
| image, 30 % dense + gather, K=512 | — | — | 15.0 ms (66.6) | boot 2837, `13:25:24` |
| **same boot as the 21:39 run**: 4-row verify + its own n=1 committed passes at 39.6k depth | 3,088 per row | — | **15.3 ms/token** = 65.5 t/s ⇒ 49–54 ms per round (4,100 drafts / 4,731 tokens ⇒ 3.2–3.5 tok/round) ⇒ **~12–13 ms per row on average** | boot 3495, `21:34:36` |

The last row is the decisive control. It is the *same boot, same binary, same GPU contention*, at
**12× the depth**, and every row of it (committed or verify) goes through `attn_qsa`/`attn_qsa_u`:
**~12–13 ms per row versus 26.8 ms for the image turn's dense `n=1` pass — 2.1×.** Depth is not the
problem; the dense path is.

### 4.3 Why the image turn is the worst case

At K=1024 the 758→4,982 image generation is **79 % dense** (`short_dense` ceiling 4,096: 3,338 of
4,224 tokens); at K=512 the same prompt is only 27 % dense (ceiling 2,048). That, not the
758-vs-1,064 prompt, is the +10.3 ms/step. Sanity check with the two anchors: a K=512 run with 27 %
of its tokens dense averaged 15.0 ms; pushing 79 % dense with ~1.5× the dense depth lands at 25.8 ms.

### 4.4 What the log cannot attribute (do this measurement first)

Two components, one proven and one not:

- **Proven — key budget.** keys/step 3,088 → 5,136 (+66 %) from K=512 → K=1024, and the deep n=1
  step moves 17.3 → 29.2 ms (+69 %). The direction and rough size are not in doubt; the *per-key*
  cost also appears to rise (which is why the ratio matches), and the leading candidate for that is
  the **per-key KVarN axis re-read** (§3: `kvn_row8(chan=true)` refetches ~74 B of axis per 8 dims,
  ~1 KiB per key per head, `kv.glsl:296-316`): its working set is `blocks × 8 heads × 1 KiB` =
  4 MiB at K=512 (exactly RDNA2's L2) and 8 MiB at K=1024, so the same reads go from L2 hits to PCIe.
- **Not attributable — a constant ~6–9 ms/step present in every n=1 pass of boot 3495, on both
  paths.** Applying the *boot-3385* per-key cost (17.3 ms at 3,088 keys ⇒ ~1.4 µs/key) to the
  K=1024 pass predicts ~20 ms, but the step is 29.2; the dense image pass shows the same ~6 ms
  excess over its boot-3385-equivalent. Boot 3495 is the **first boot on commit `20f297a`**, which
  bundles four changes besides K: `EXQW` in `qsa_score`/`qsa_sel`, two `attn_qsa` shader fixes, and
  **`mmv6.comp` / `mmv6_moe_dedup.comp` ksigns-LDS stride-loop changes** — the MoE matvec is the
  dominant per-step kernel, and a same-boot 4-row verify (which reuses it) still ran at 15.3 ms/token,
  so a *large* MoE regression is unlikely but not excluded. The boot banner records no other env
  difference (recipe, pages, VRAM, state budget identical), so this is the one place the log cannot
  separate "K" from "the rest of `20f297a`".

**Measurement that settles both (§7):** one binary, `CHERRY_QSA_K=512` vs `1024`,
`AUX_PROF=1`, n=1, 32k prompt. If K=512 lands back at ~17 ms on *this* binary, the constant is the
K mechanism after all; if it stays at ~23–24 ms, `20f297a` carries a ~6 ms/step regression that must
be bisected (drop `mmv6`/`mmv6_moe_dedup` back, then `EXQW`, then the `attn_qsa` hunks).

---

## 5. Why image turns deny speculation, and what it would take

**The gate** is one clause, `serve.rs:415`: `a.spans.is_empty()`.

**The stated reason** (`serve.rs:404`, `:412`, `LOG.md:595-601`): attach must precede the first
prefill chunk because "only spec=1 passes inject", and image rows "come from the injection path;
the speculative buckets carry no images". The first half is real: the drafter's context KV advances
only on committed `spec==1` passes (`engine.rs:4475-4479`: `d.inject(&k, rec, spec == 1)`), documented
at `engine.rs:1158-1162` and `spec_note_pass` (`engine.rs:5604-5615`).

**But the engine already supports images in a spec=1 pass.** Nothing rejects `has_img && spec==1`:
- image rows ride `Batch::img_rows` → `write_tick`'s image branch writes the tower rows into `mbb.emb`
  (`engine.rs:2791-2825`), and `record_into` copies them straight to `b.x`
  (`engine.rs:4287-4291`) — independent of `spec`;
- DFlash-2's `inject` builds its ctx row from the **4 tap planes** (`dspark.rs:617-642`,
  `dspark_mix` over `self.taps`), not from token ids — so the image embedding reaches the drafter
  through hidden states, exactly like text;
- `segment_cb` already forces a fresh recording for image ticks (`engine.rs:4081`, `if has_img ||
  … { record }`), so no stale replay can be reused;
- the only `spec==2`-specific image concern is the handoff H1 table for *drafted* tokens
  (`engine.rs:4278-4286`), and drafted tokens are text.

**What must hold if the guard is dropped** (attach at `reused == fed == 0`, as for text):
1. the whole image prompt must be prefilled in **cands mode** (spec needs `use_cands`,
   `serve.rs:666-672`; a tick needing full logits drops spec mid-turn);
2. `reused < draft_ctx()` and `reused + new_prompt <= draft_ctx()` — image prompts are ~0.4–2k, fine;
3. prefix reuse is safe by construction: `lcp_imgs` clamps the LCP at a *mismatched* image span
   (`serve.rs:215-230`) while an identical repeated image may reuse across its span (LOG.md:599), in
   which case the turn takes the existing hot / snapshot resume path at `reused` — the same code as
   text. Only the *first* image turn is a fresh attach at 0.

**Effort:** ~1 line in `serve.rs`, plus validation. The real cost is the oracle: `spec-check` /
`spec-mt` have **no image arm**, and image acceptance is unknown (text: 72–89 % on these logs; L-014 measured 39–40 % on a
fresh long-corpus attach, where speculation stopped paying). Also the known pre-existing QSA W≥2 verifier-drift class
(`bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-workplan.md:40-49`) must be re-run with images attached.
Verdict: **half a day of code + a day of validation**; the blocker is the missing image-spec
gate, not the engine. Payoff if acceptance is text-like: the same boot ran a spec turn at
**65.5 t/s vs 34.4 t/s** no-spec at 39.6k depth — **~1.9×**, far more than any kernel lever in §6.

---

## 6. Levers, ranked by (payoff ÷ risk)

### 6.1 Revert or re-derive the `short_dense` ceiling — the whole image-turn regression

`short_dense` is `maxkeys <= 4·kblk` (`engine.rs:4600-4601`), which conflates "context fits the
selection" with "dense is cheap". Dense costs 2–4× the gather per key on the host pool (§4.2/§4.3),
so the crossover is in *keys*, not in units of the selection budget. Two options:
- **A (config, zero code):** run decode with `CHERRY_QSA_K=512` and keep K=1024 only for the
  deep-quality evaluation. Quality cost is small: 32k KL 0.0071→0.0097 mean, top-1 1.000 at both
  (`20f297a` message; gate is <0.03).
- **B (code, ~5 lines):** cap the dense bypass in *tokens*, not blocks:
  `maxkeys <= min(4*kblk + qw, SHORT_DENSE_KEY_CAP)` with `SHORT_DENSE_KEY_CAP ≈ 1,024–1,536`
  (measured crossover: dense wins at ~300–550 keys, `LOG.md:1875-1950`; gather wins 1.8× at
  ~2,500, §4.3). Keep `qsa_k` appends as today so the frontier stays seamless.
Expected: 758→5k image turns back to **~61–66 t/s** (+60–70 %).

### 6.2 Keep K=512 as the deployed decode budget (or make it per-layer)

Same change as 6.1A. Expected deep no-spec: **29.2 → ~17.3 ms** (34 → 58 t/s, +70 %). The working
tree already has `CHERRY_QSA_K_PER_LAYER` (`qsa.rs:191-210`, `engine.rs:3174`) — spend 1,024 where the
KL actually moves (the plan's `bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-deep-quality-plan.md:51-90`).

### 6.3 Hoist the KVarN axes in the gather (attacks §4.4 directly)

Replace the `kvn_row8(..., chan=true, ...)` call inside the `l` loop (`attn_qsa.comp:121-134`) with
the L-018 hot-decode pattern: `kvn_kaxes8` hoisted per key (or LDS-staged per tile when consecutive
`sel[]` entries share a tile — ascending order makes that detectable), plus the existing V-axis
hoist in phase 3. Same arithmetic → bit-identical; ~74 B per 8 dims of axis traffic removed per key
per head. Expected at K=1024: **−4…−8 ms/step** if the L2-overflow hypothesis holds; near-zero at
K=512 (where it already fits L2), which is itself a cheap falsification test.

### 6.4 Kill the per-key code amplification (2.7×)

6-bit codes for 128 dims are 96 B but are read as 16 × 16 B lines per (key, head, layer)
(`kvn_codes8`, `kv.glsl:221-260`). Two shapes: a 32-dim loader (`kv_row32` already exists for block
formats, `attn_qsa.comp:196-213`; `kv_row32` at 201-213) or one lane-quad per block reading 4 keys' codes together.
Bigger job, affects every gather step; ~1.5–2× on attention bytes if done well.

### 6.5 Reduce the fixed 1,024-key window

Window keys are 20 % of the K=1024 budget and are pure exact reads. The working tree parameterizes
`CHERRY_QSA_QW` (`qsa.rs:187-189`, clamped 512–2048); `QW=512` removes 512 keys/step (≈10 %) at a
quality cost that must be re-gated. Not to be done before 6.1/6.2 (they are bigger and free).

### 6.6 Free nits

- `qsa_k` decode grid is 2× over-provisioned: `(k.n/4+3)*2` workgroups while the kernel indexes
  `pos0>>2 + gl_WorkGroupID.y` (`engine.rs:3031`; workplan P1 #5).
- `attn_qsa`'s empty splits still write zero partials; with the K=1024 cap that is 4 extra WGs per
  (head, layer) per step (`engine.rs:3349-3351`) — falls out of 6.1/6.2 for free.
- Stale comment `attn_qsa.comp:5-6` ("emission order") hides the ascending-`sel` invariant that the
  PCIe locality depends on.

### 6.7 Allow speculation on image turns

§5. Largest single lever (up to −1.9× wall on image generations), but it trades kernel work for an
oracle that does not exist yet.

**Do not** bother with: enabling `qsa_union` at n=1 — the gate `(2..=4)` is real and
`attn_qsa_u.comp:42` bails at `nrow < 2`, and at n=1 both kernels process 128 keys per workgroup,
so there is no work to save.

---

## 7. The one measurement that settles §4.4

Two runs, one binary, one prompt, `AUX_PROF=1`, service stopped, `--qsa --ram-kv`, KVarN p0 recipe:

```
# same binary, only K differs; n=1 decode, depth straddling the short_dense gate
CHERRY_QSA_K=512  BIN … spec-check g2/deep32768.tokens --prompt 32000 --steps 32 --widths 0
CHERRY_QSA_K=1024 BIN … spec-check g2/deep32768.tokens --prompt 32000 --steps 32 --widths 0
CHERRY_QSA_K=1024 CHERRY_QSA_SHORT=0 BIN … (forces the chain below 4,096, isolates 6.1)
```

What each outcome means:

| `attn_qsa` @K=1024 | `attn_qsa` @K=512 | reading |
|---|---|---|
| ≈ 5–7 ms (×1.66 with keys) | ≈ 4.3 ms | per-key cost is flat; §4.4's L2 hypothesis is wrong, and the ~6 ms constant is elsewhere → bisect `20f297a` (revert `mmv6`/`mmv6_moe_dedup` ksigns, then `EXQW`, then the `attn_qsa` hunks) |
| ≈ 10–16 ms (superlinear) | ≈ 4.3 ms | §6.3 is the right fix; ship it and re-measure |
| step stays ≈ 23–24 ms even at K=512 on this binary | — | a ~6 ms/step regression rode in with `20f297a`; K is innocent of that part and must not be blamed |

Also profile the *dense* arm once: a 758-token prompt generating ~2.5k tokens stays under `4·kblk`
so it runs dense by default; the `CHERRY_QSA_SHORT=0` run of the same prompt forces the gather. That
gives `attn3` and `attn_qsa` per-kernel numbers at the same depth; today the dense cost is inferred
by subtraction only.
