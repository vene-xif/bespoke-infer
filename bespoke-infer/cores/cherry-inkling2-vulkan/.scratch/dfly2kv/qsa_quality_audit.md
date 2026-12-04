# QSA quality & correctness audit — cherry-inkling2-vulkan

Scope: `engine/src/qsa.rs`, `engine/src/engine.rs` (QSA dispatch/gates), `engine/shaders/qsa_{k,q,score,sel,union}.comp`,
`attn_qsa.comp`, `attn_qsa_u.comp`, `attn_qsa_merge.comp`. Read-only; no repo edits, no GPU runs.
Deployed geometry audited: `bespoke-infer/configs/shell-cherry-inkling2.toml:28` (`--qsa …v3t.bin --ram-kv`, slots 2,
ctx 262144, `--draft-max 7`); `CHERRY_QSA_K/_LOCAL/_SINK` unset → 512 / 64 / 4 blocks
(`engine/src/qsa.rs:161-163`).

## Verdict

No shader bug explains "clumsy at 60-120k". The dominant cause is **geometry: the deployed sparse budget keeps
~1.8k tokens of remote context out of 60-120k, and 12.5-50 % of the 512 selection slots are spent on blocks
`attn_qsa` already attends for free**. That is a direct, systematic hit on a 21k-token Hermes system prompt —
the exact resource a tool-call task depends on. Two real defects were found (one latent, one documented-open)
and are listed below; neither is on the n=1 decode path.

## 1. Wasted budget — CONFIRMED, 12.5 % guaranteed, up to 50 % in the typical deep case

* `qsa_score.comp:127-128`: sink (`b < 4`) **and** the last `local` = 64 blocks get the fixed `1e6`, i.e. they are
  force-selected and consume 64 of the 512 budget slots (budget "includes sink + local", `qsa.rs:44-45`).
* `attn_qsa.comp:36` `QW 1024u` (+ `sparse.glsl:30`) — the same kernel **unconditionally** reads keys
  `[kme, pos]`, `kme = (pos+1-1024) & ~31` (`attn_qsa.comp:77`), i.e. the last 1024-1055 tokens = 256-264 blocks.
* The 64 `local` blocks cover keys `>= 4*(nblk_g-64) ≈ pos-256 … pos` — **strictly inside** that window at any
  depth > ~1.3 k tokens. `attn_qsa.comp:109` (`valid = key < kme`) then throws every one of them away, and
  `n_sel = min(nblk_g, p.kstride)` (`attn_qsa.comp:76`) still counts them, including in the chunk budget
  (`total = 4*n_sel + …`, `attn_qsa.comp:78`, `qattn` at `engine.rs:3189`).
* Second, larger leak: the other **192** window blocks (the 1024-token window minus the 64 local) are scored
  normally and are free to win a top-K slot. Any such block is also dropped at `attn_qsa.comp:109` with **no
  re-selection** — the slot is simply lost.

Effective remote budget = `448 − #{selected blocks with 4b ≥ kme}` → **448 best case (1792 tok), 256 worst case
(1024 tok)**, versus the "2048 tokens" quoted in `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §1 (`rem@444`). The chunk
count is also sized for 2048 keys of dead slots: `qattn = (4·512+1056+511)/512 = 7` chunks where 6 would do
(`engine.rs:3189`), so ~14 % of the gather work is wasted as well.

Immediate, zero-code experiment: `CHERRY_QSA_LOCAL=0` (allowed by `qsa.rs:102`, which only requires
`kblk > local + sink`) recovers all 64 forced slots; `attn_qsa` still covers the recent 1024 tokens exactly.

## 2. System-prompt / tool-schema starvation — CONFIRMED, structural

Numbers at the deployed config:

| kept-set | tokens | at 60k | at 120k |
|---|---:|---:|---:|
| sink (`b<4`, `qsa.rs:163`) | **16** | 0.03 % | 0.01 % |
| exact window (`QW`) | 1024-1055 | 1.7 % | 0.9 % |
| remote top-K (444 blocks nominal, §1) | 1776 | 3.0 % | 1.5 % |
| **total attended** | **~2.8 k** | **4.7 %** | **2.3 %** |

A 21k-token Hermes system prompt = **5250 blocks** at `blk_sz=4` (`qsa.rs:30`). It is entirely outside the sink
(16 tokens) and outside the window for any depth > ~1 k, so it competes for the same 444-448 remote slots as the
whole conversation. Upper bound on retention is therefore **448/5250 = 8.5 % of the system prompt (1792 of
21,000 tokens) even at 100 % indexer recall** — ~92 % of the schema is structurally unattendable at 100k depth;
with the artifact's own measured per-slot recall `rem@444 = 61.9-84.3 %` (`bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md`
§1, worst slot `vl=5` = KV slot 0) and the model card's documented "verbatim multi-identifier code recall at 65K+
can lag dense", the tool schema is the first thing to be evicted. This matches the reported failure mode
(malformed/repeated tool calls, dense path sharp) better than any numeric bug: it degrades with *depth* and with
*schema volume*, and it is deterministic.

The scoring itself is faithful to the teacher here — sink=4 / local=64 are the distilled geometry
(`bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §1.2), so this is a budget/geometry limit, not an implementation error.
Cheapest mitigations, in order: exclude window blocks from candidacy (§1) → all 512 slots go to remote blocks;
raise `CHERRY_QSA_K` (1024 blocks = 4096 tok, still `kblk <= 1024` for the union gate at `engine.rs:4573`); pin the
schema prefix with `CHERRY_QSA_SINK` (e.g. 256 blocks = 1024 tok) — sink is a forced-keep, so the only risk is
budget, not a distribution shift; or simply run dense KV for tool-heavy sessions.

## 3. Deep-context correctness (>32k / >64k / >128k) — no truncation or overflow found

Verified by reading, all clean:

* **Histogram**: `uint` bins, `hist[4][256]` (`qsa_sel.comp:29`), max 65536 counts/bin at `QSA_MAX_CTX`
  (`engine.rs:456`); two-pass 8+8-bit select with `s_cnt/s_pre` prefix scan (`qsa_sel.comp:71-204`). No overflow,
  no loss at 65536 blocks. Threshold ties are resolved by ascending block id (D-DET), so selection is
  run-to-run deterministic.
* **nblk_g / u16 / i16**: block ids are `i32` end to end (`qsa_sel.comp:50`, `qsa_union.comp:49`). The only 16-bit
  packing is the union entry `(rowmask << 16) | block` (`qsa_union.comp:83`) and it is guarded by
  `p.nblk > 65536u` rejection (`qsa_union.comp:25`); `QSA_MAX_CTX/4 = 65536` sits exactly on the boundary, so
  `block ≤ 65535` always fits. `bm[4][2048]` covers 65536 blocks exactly. `max_entries = 4K+64 = 2112` covers the
  worst union (4 rows × 512 = 2048 distinct blocks), so no `sU` saturation and no dropped union block.
* **KVarN vs 4-token QSA blocks**: key routing matches `attn3.comp` exactly — tile for `key >= 128 && key < sealed`
  (`attn_qsa.comp:114`), bf16 tail ring for `key < base` (`attn_qsa.comp:128-130`, includes the pinned 0..127 tile),
  batch planes otherwise; V ditto (`attn_qsa.comp:266`, `attn_qsa_u.comp:195`). `crow = key & 127` matches the
  128-key tile. `sealed` is read per `(res, slot)` and all rows of a verify batch share one run/base
  (`engine.rs:2715-2719` writes `base = pos0`, `r0 = first row`), so the union kernel's single `ra`-derived base is
  sound.
* **NoPE / RMSNorm / head mapping**: `rope_theta` is validated to be exactly 0 (`qsa.rs:93`); q head h = dims
  `[128h,128h+128)` with per-head RMS folded into `w_head` (valid because `relu(c·x)=c·relu(x)`, c>0) at
  `qsa_score.comp:51-79`; k uses one 128-dim RMS with `k_norm_w` (`qsa_k.comp:141,171`); block key = mean of the 4
  hidden rows **in hidden space** then `wk` then RMS then f16 (`qsa_k.comp:98-125,141-172`) — matches
  `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §1.2 line for line, including `1e-6` eps and `1/sqrt(128)`.
* **Straddle/tail**: `kt` keeps 16 rows/`pos & 15` (`qsa.rs:32-37`); the block-key append reads only
  `pos < pos0` from `kt` and `pos >= pos0` from the live `nrm` rows (`qsa_k.comp:99-105`), KT runs after KB across a
  barrier (epoch split, `engine.rs:2948-2956`), so a straddling block is rebuilt from exact rows after a rollback.
  Every rollback-relevant block satisfies `4b+3 ≥ pos0`, so no stale block key can survive a rejection.

## 4. Speculation / union path — not a corruption, but not "exact" either; plus one open, documented defect

* `qsa_union` emits the **union** of all rows' `sel[]` with a 4-bit row mask (`qsa_union.comp:70-85`); `attn_qsa_u`
  sets bit `r` only when `key < kme_r` (`attn_qsa_u.comp:70-76`). So row *r* attends **every other row's selected
  blocks** as well as its own — a superset, never a subset, so no block is dropped (good), but the kernel comment
  "exact per-row D-UNION" (`attn_qsa_u.comp:2`) is wrong: the mask enforces the *window* boundary, not
  per-row sel membership. Rows therefore see up to 4× the remote blocks they selected. Measured: union on/off
  produce identical token streams (`engine/LOG.md:2330-2336`), so this is not the observed failure, but it is a
  real divergence from solo decode and should be renamed/justified.
* Merge accounting is correct: `nc = nu + 3` (`attn_qsa_merge.comp:19-22`) exactly covers union chunks `0..nu-1`
  plus the 3 fixed window chunks `nu..nu+2` (`engine.rs:3314`, `attn_qsa.comp:81`); `qattn = ceil((4K+64)/32)+3 = 69`
  and `nu ≤ 66`, so no chunk is read unwritten and none of the 66 union chunks can be missed.
* **Open defect (pre-existing, unattributed in the repo)**: `engine/LOG.md:2342-2351` records a
  *QSA-only, batch-shape-dependent* logit drift in speculative verify that flips near-ties at depth
  (2040: 22/64 mismatches at W=2/3/4, W=1 clean; 32k: 27 mismatches; **dense KV, same widths: 0/64**).
  It reproduces with `CHERRY_QSA_UNION=0`, so the union is not the cause. Since every dispatch and every
  reducer in the chain was checked deterministic above, the remaining suspects are (a) accepted rows' hidden
  states being produced from a verify-row key set that differs from the solo-decode key set, and (b) the
  per-row `pos`-dependent `nblk_g`/`kme` crossing a block/32-boundary differently at n=1 vs n≥3. Both are
  testable offline with `spec-check deep32768 --widths 0,3` + per-row `sel[]`/`kc` dumps; the repo currently
  has no root cause recorded. This is the one item that could produce *repeated, identical* tool-call
  failures when speculation is on (it is on in the deployed bundle, `--draft-max 7`).

## 5. `b.nrm → nrm` fix (engine.rs:3009/3022/3151) — matches the documented teacher input

`engine.rs:2883-2890`: `nrm[0] = RMSNorm(x, attn_q_inp_norm.weight)`, `nrm[1] = RMSNorm(x, attn_k_inp_norm.weight)`
(the same two tensors `q_proj` / `k_proj` consume, `engine.rs:2910-2914`). The plan fixes the semantics
explicitly: "Input for **both** projections is the full-attention layer's normalized pre-attention hidden state —
the same tensor the layer's own `q_proj`/`k_proj` consume (`in_q`/`in_k`); the K side is fed the k_proj source"
(`bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §1.2). So `qsa_k` = `nrm[1]` (`engine.rs:3009`, `qsa_k.comp:42,98`) and `qsa_q` =
`nrm[0]` (`engine.rs:3022` epoch path, `engine.rs:3151` non-epoch path) is **correct and consistent**; the
`messages`/`rq` variants also feed `q_proj`/`k_proj` from `nrm[0]/nrm[1]` (`engine.rs:2872-2890`), so QSA input
tracks the layer input in every branch. No mismatch found, and `kt` stores the same `nrm[1]` rows
(`qsa_k.comp:70-84`), so the stored block keys are self-consistent across visits.

## 6. Minor / latent defects

1. **`attn_qsa.comp:82-84` writes the wrong chunk index.** The past-end guard writes the zero partial at
   `… p.nch + c …` while every other write uses `… p.nch + c + wbase …` (`:86`). With `c + wbase >= nch` the
   index is past this row's chunk range, i.e. it clobbers the *next* `(row, head)` partial. Currently dead
   (union: `nu ≤ 66 < nch = 69`; non-union: `wbase = 0`, grid.x = `nch`), but it will corrupt attention the
   moment anyone raises the union window grid or lowers `qattn`.
2. **`attn_qsa.comp:40/221/240` `red[3][4]` indexed by `gl_SubgroupID`.** Correct only for wave64 (4 subgroups);
   under wave32 (8 subgroups) it writes out of bounds and the max/sum would silently see only 4 of 8 subgroups.
   Today `attn_qsa` is only ever compiled as `g.pipe(...)` (wave64) — `attn_pf`/`attn_merge` have explicit `_w32`
   twins, this one does not — so it is latent, not live. Worth a static assert or a comment.
3. **`attn_qsa.comp:266` lacks the `p.tail_cap != 0u` guard** that its twin `attn_qsa_u.comp:195` has, so a
   KVarN slot with a zero-length tail ring would compute garbage tail addresses. Unreachable with the shipped
   recipes (KVarN always carries a tail), inconsistent between the twins.
4. `qsa_k` decode grid is provisioned 2× (`engine.rs:3014`: `(k.n/4+3)*2` workgroups while the kernel indexes
   `b = pos0>>2 + gl_WorkGroupID.y`), so half the workgroups exit immediately. Perf only.

## Direct answers

1. **Yes, but 64 is guaranteed and 192 more is likely.** `local = 64` blocks is fully inside the unconditional
   `QW = 1024` window; up to 192 further window blocks can win a top-K slot and be discarded at
   `attn_qsa.comp:109` with no re-selection. Effective remote budget 256-448 blocks (1024-1792 tok), not 2048.
2. **Yes — starvation is structural.** 16-token sink; the 21k-token system prompt (5250 blocks) can retain at
   most 448 blocks = 8.5 % of its tokens, and that ceiling assumes the indexer ranks every schema block inside
   its top-448 (measured recall of the important ones: 62-84 %).
3. **No deep-context bug found**: no histogram overflow, no 16-bit truncation, KVarN tile routing and NoPE/RMS/
   head mapping match the teacher and `attn3`.
4. **Union drops nothing** (it is a superset with a window mask) and merge accounting is exact; but the "exact
   per-row" claim is false, and the repo's own open item — QSA-only verify drift at W ≥ 2, dense-KV clean — is
   still unattributed and is the best candidate for *repeated identical* failures when speculation is on.
5. **The `nrm` fix matches v3t's documented input** (q from `nrm[0]`, k from `nrm[1]`, both the `q_proj`/`k_proj`
   inputs). No other normalization input is mismatched.

## Suggested next probes (not run here — no GPU commands per the brief)

1. `CHERRY_QSA_LOCAL=0` A/B on the failing 60-120k tool session (zero code, recovers 64 slots).
2. `CHERRY_QSA_K=1024` (4096-token budget) and `CHERRY_QSA_SINK=256` on the same session; if either restores tool
   calls, §1/§2 is confirmed as the cause.
3. Patch `qsa_score`/`qsa_sel` to exclude `b*4 >= kme` from both histogram passes (≈10 lines), then re-run the
   session — this is the only change that makes the 512 slots mean 512 remote blocks.
4. For the open verify drift: `spec-check deep32768 --prompt 32000 --steps 64 --widths 0,1,3` with per-row
   `sel[]` + `kc` dumps at n=1 vs n=3 to settle suspect (a)/(b) in §4.
