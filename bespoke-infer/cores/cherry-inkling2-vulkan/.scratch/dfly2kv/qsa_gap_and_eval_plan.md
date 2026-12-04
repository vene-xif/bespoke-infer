# QSA gap analysis + post-9b8e84e eval plan (read-only investigation, 2026-11-30)

Repo: `/home/vene/Projects/Bespoke`, core `bespoke-infer/cores/cherry-inkling2-vulkan`, HEAD `9b8e84e`.
Evidence read: `engine/LOG.md` (L-017 ~1004, L-017b ~1058, L-021 ~1810, L-021b ~1875, L-024c/d/e 2098-2367),
`bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §1-§3.2, `bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-workplan.md`,
kernel-kb `2026-11-28_qsa-spec2-short-bypass`, `2026-11-28_qsa-depth-tail-exp-nan-fix`, `2026-11-27_qsa-indexer-chain_attempt03`,
scratch `qsa_quality_audit.md` + `qsa_v3t_training_audit.md`, `src/main.rs` (sparse-probe), `tools/sparse_eval.py`, `engine/src/qsa.rs`.
No files edited, no GPU commands run.

## 1. Where the "~99.8 % top-1 / low-KL" claim came from

**No 99.8 % top-1 number exists anywhere in the repo** (grepped every .md, LOG, git messages). The claim is a
paraphrase of the L-017 morning rows — `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §3 + `engine/LOG.md:1021-1023`:

> "131k top-1 **1.000** at K 256/512/1024 (med KL 0.015 / 0.013 / **0.007**), 32k top-1 0.938"

Exact recording geometry:
- **Depth**: ~131k = `g2/deep131072.tokens --prompt 130992`, teacher-forced, **12-16 scored steps only**
  ("1.000" = 16/16 samples; the plan itself says "mean KL inflated by early tail steps; med/p90 and top-1 1.000
  at depth are the honest picture"). 32k = deep32768, 16 steps.
- **K**: 512 blocks default (= 2048 tokens *including* sink+local, Strata semantics); 1024-block cell = the "low KL"
  0.007 median.
- **local = 64 blocks** (256 tok, `CHERRY_QSA_LOCAL`), **sink = 4 blocks** (16 tok), defaults per `qsa.rs:161-163`.
- **QW = 1024** tokens: compile-time `#define QW 1024u` in `attn_qsa.comp:36` — an always-exact trailing window
  `[kme, pos]`, `kme = (pos+1-1024)&~31`, present in every measured cell but never stated in the claim.
- Env: `CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768`, service stopped.

Three caveats that make the remembered "99.8 %" false as a deployed-quality claim:
1. **Superseded**: on the rebuilt corpus (regenerated 2026-11-27 06:01, same binaries re-run) the same 131k
   cells score **top-1 0.938, med KL 0.050** (L-017b table). Closest real "99.x" numbers are top-1 0.9905/0.990253
   rows that measure the *KV recipe*, not QSA. Upstream HF model-card "exact match on the tested probes" was
   never reproduced locally (zero NIAH measurements exist).
2. **All recorded numbers are pre-9b8e84e**, i.e. with the `b.nrm` stale-input bug: indexers 0..3 (vl 5,11,17,23,
   4 of 8 full layers) were scored from the wrong buffer on every pass-1 visit (training-audit §2). Post-fix
   selection changes; nobody has re-measured. `selftest --filter ckpt` (in 9b8e84e) proves checkpoint *state*
   parity, not KL.
3. The KL 2e-6 / 4.34e-9 "top-1 1.000" cells are all-selected replays (`CHERRY_QSA_K=16384`) — they prove the
   gather kernel equals dense, not sparse quality.

## 2. The QSA-only verify drift at W >= 2: status and sharpest hypothesis

**Recorded facts** (L-024c/d/e, LOG 2269-2367): at prompt 2040, `spec-check --widths 0,3 --draft intuit` under
QSA gives **22/64 mismatches at W=2/3/4, 0/64 at W=1**, identical first divergence gen 42 every run; at 32k
27/64, first divergence gen 37; **dense KV, same widths: 0/64, max |dlogit| 1.89e-1**. Bisect excluded: replay
cache (`AUX_NO_REPLAY=1`), `CHERRY_QSA_KB=0`, `AUX_NO_MMV7/3=1`, `CHERRY_QSA_SHORT=0`, `CHERRY_MOE7=0`,
D-UNION (union on/off token-identical), D-DET (removed the flake only). L-024e verdict: "pre-existing QSA-path-only,
**batch-shape-dependent** logit drift in speculative verify", root cause never attributed; D-UNION deployed anyway
because it is token-exact. The deployed bundle runs QSA + spec (draft-max 7) ⇒ this class was live.

**Sharpest hypothesis, new: the `b.nrm` bug IS a batch-shape-dependent QSA-only logit-drift mechanism, and it was
never bisected** (the fix landed in 9b8e84e, one day *after* L-024e closed the item): pre-fix, `qsa_q` read rows
`0..n-1` starting at the hardcoded `b.nrm[0/1].addr` on pass-1 visits (slots 0..3). In the W=0 arm every token is
row 0 → scored from stale row 0; in a W>=2 arm verify row r (position pos+r) is scored from stale row r →
**per-row selections differ between solo decode and verify exactly on the rows whose logits define acceptance** →
deterministic near-tie flips at depth (first divergence just past the K*4=2048 short-bypass threshold at 2040,
inside the deep regime at 32k), and dense is untouched because dense never calls `qsa_q`. Why W=1 (n=2) was clean
is the one observation this hypothesis doesn't explain (n=2 also reads a stale row 1) — unless rows 0/1 of the
stale buffer happened to score into the same top-K. [INFERENCE] The only clean answer is one rerun:
`spec-check g2/deep32768 --prompt 32000 --steps 64 --widths 0,1,3 --draft intuit` with `--qsa` on 9b8e84e —
0 mismatches closes the item as the nrm bug; unchanged 27/64 removes it and leaves the two audit suspects:
(a) accepted rows' hidden states produced from a verify-row key set ≠ solo key set; (b) per-row `pos`-dependent
`nblk_g`/`kme` crossing the 4-token-block / 32-aligned boundary differently at n=1 vs n>=3 (the only recorded
shape boundary that matches "W=1 clean, W>=2 dirty" is the verify-row bucket padding — pre-L-029 all W padded to
8 rows, so that theory also needs the rerun to die). Note: no post-9b8e84e depth spec-check is recorded anywhere
(L-037/L-038 gates were `short.tokens`/300-cell scale).

## 3. Can drift + b.nrm + QW=1024 overlap explain "clumsy in live Hermes"? Mostly yes, with a fourth factor

Ranked contribution for live sessions (Hermes prompts were 20-30k tokens, docs/WORKLOG.md:2504):

1. **b.nrm bug (dominant quality bug, fixed 9b8e84e)** — since the QSA default deploy (L-021, 11-28) until 11-30,
   *half the full-attention layers* (slots 0..3) chose remote blocks from stale vectors on every decode step above
   the 2048 short-bypass. Wrong recall + injected noise, every session, deterministic per stream.
2. **Structural budget starvation (not a bug; still present at HEAD)** — sink=16 tokens cannot protect a ~21k-token
   Hermes system prompt (5250 blocks); retention ceiling ≈ 8.5 % of the schema even at 100 % indexer recall,
   actual recall 62-84 %. Tool schemas are the first thing dropped at 60-120k. (quality audit §2)
3. **QW=1024 overlap (still present at HEAD)** — the 64 forced-local blocks sit *inside* the always-exact QW window,
   and the other ~192 window blocks can win top-K slots and be silently discarded at `attn_qsa.comp:109`; effective
   remote budget 1024-1792 tok instead of 2048, plus ~14 % wasted gather chunks. (workplan P0-1, audit §1)
4. **Verify drift (probably #1's twin; live at deploy)** — flips near-ties at depth with speculation on; explains
   *repeated-identical* oddities mid-turn, not bulk clumsiness. If the rerun (above) goes 0/64, this item collapses
   into #1 and no extra work is needed.

Fixes 2+3 (`QW`-excluded candidacy, `CHERRY_QSA_LOCAL=0`, bigger K/sink) remain to be measured — see below.

## 4. Exact 1-command post-9b8e84e KL/top-1 measurement (32k/64k/128k × K=512/K=1024/LOCAL=0)

Preconditions: stop the `:8088/:8098` inkling2 service (exclusive GPU); the binary exists at
`target/release/cherry-inkling2-vulkan` (verified present, post-9b8e84e build). Deploys p0 KV recipe so numbers
describe the shipped bundle; VRAM pool both arms (same-run paired arms, `--ram-evict` intentionally off —
host-pool KL rows historically track the VRAM rows: 0.251 vs 0.246 @131k). Depths: 32k = deep32768 prompt 32768;
64k = deep131072 prompt 65536 (**never measured before — fills the gap between the 32k/131k cells**); 128k =
deep131072 prompt 130992 (the historic recipe). `sink=4` everywhere; `QW=1024` is compile-time, identical in all cells.

```bash
cd /home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan && \
G=/mnt/dura/models/inkling2/g2; V3T=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin; \
BIN=/home/vene/Projects/Bespoke/target/release/cherry-inkling2-vulkan; \
export CHERRY_KV='full=q6_0:q6_0,q6_0:q6_0,q6_0:q6_0,q5_0:q4_0,q5_0:q5_0,q5_0:q4_0,q5_0:q4_0,q4_1:q4_0;swa=bf16:bf16' CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768 CHERRY_TUNE_DIR="$HOME/.cache/cherry-inkling2"; \
: > /tmp/qsa_post9b8e84e.jsonl; \
for cell in "deep32768.tokens 32768 32k" "deep131072.tokens 65536 64k" "deep131072.tokens 130992 128k"; do \
  set -- $cell; \
  for cfg in K512 K1024 LOCAL0; do \
    case $cfg in K512) unset CHERRY_QSA_K CHERRY_QSA_LOCAL ;; K1024) export CHERRY_QSA_K=1024; unset CHERRY_QSA_LOCAL ;; LOCAL0) export CHERRY_QSA_LOCAL=0; unset CHERRY_QSA_K ;; esac; \
    o=/tmp/qsa_${3}_${cfg}; \
    "$BIN" --qsa "$V3T" sparse-probe "$G/$1" --prompt "$2" --steps 16 --chunk 512 --modes dense,qsa "$o" \
      && python3 tools/sparse_eval.py kl --ref "$o.dense.logits.f32" --cand "$o.qsa.logits.f32" --json \
      | tee /dev/stderr | sed "s/}\$/,\"cell\":\"$3-$cfg\"}/" >> /tmp/qsa_post9b8e84e.jsonl; \
  done; done
```

Notes: dense arm always runs first in the same process and fixes the teacher-forced stream (probe semantics,
`src/main.rs:1063+`); KL/top-1/NLL/nonfinite come out per cell, top-1 over 16 steps — small sample, judge by
median/p90 + nonfinite, as the LOG itself instructs. `LOCAL0` keeps `QW=1024` exact (window is unconditional in
`attn_qsa`), so the K512↔LOCAL0 delta isolates the forced-local waste; the 192-block window-leak needs the
qsa_score patch, not an env cell. If a cell must match the deployed host pool, append `--ram-evict` (qsa arm only).
Run the §2 spec-check rerun in the same session — it's the cheapest gate that can close the drift item.
Landmine for any `CHERRY_QSA_DUMP` re-verification: `nrm_row_read` (`engine.rs:5254`) still dumps `b.nrm`,
which post-fix ≠ what the kernel consumes on pass-1 visits — fix the dump or compare only the last messages-path
visit (layer 7) first.
