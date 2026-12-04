# QSA v3t training/verification audit (read-only, 2026-11-30)

Scope: how `inkling2-qsa-indexer-v3t.bin` was produced/validated, what tensors it was trained
on vs what the engine fed it, recorded KL/top-1/needle metrics, and what can be re-run after the
`nrm` fix (commit 9b8e84e). No repo files edited, no GPU commands run.

---

## 1. v3t is a repack, not a retraining

- `engine/tools/qsa_transpose.py`: "Repack a QSAW v1 indexer file into QSAT v2 … Everything
  else byte-identical" (wk f16[128,2304] -> wk_T f16[2304,128] in-place; magic QSAW->QSAT, v1->v2).
- v3 = public artifact `tamanekokoro/Inkling-2-Mini-QSA-Indexer` (v3, MIT), sha256 of v3.bin
  `b1d68173…` (matches model card). v3t local sha256 `07decb26eec00e9f…` (verified on disk today),
  matches the plan doc §2.3. **v3t carries exactly the upstream-distilled weights.**
- Training was upstream/remote (Modal): `~/.cache/qsa-ref/train_qsa_modal_v3.py`, distilled on
  64 x 16,384-token sequences, block-KL vs dense attention mass (sharpened aux target, tail
  queries x2.0), per virtual full slot (8 indexers, vl = 5,11,17,23,29,35,41,47).

## 2. Exact training tensors: in_q / in_k (the LIVE per-visit norm buffers)

Teacher dump producer = strata-inkling2 CUDA engine `~/.cache/qsa-ref/inkling2_engine.cu`
(`QsaTeacherCollector`, dump at ~line 4850, only on full-attn layers, kv_q8, T>=16):

- `k_mean` (f16 [nb, 2304]) = 4-token mean of **`ink_src`**; `ink_src = in_k` by default
  (line 3964); the `ink_src = in_q` override (line 3989) is gated `is_swa && T == 1` -> never
  applies to the full-layer dumps. So the K side trained on **`in_k` = the attn_k_inp_norm'd
  pre-attention hidden the layer's k_proj consumes**.
- `q_feat` (f16 [M, 2304]) = gathered rows of **`in_q`** (attn_q_inp_norm'd q_proj input), sampled
  query positions (every 32nd + tail dense). Target `p_tgt` computed from the real dense pQ/K/V.
- In strata `in_q/in_k/in_v` are ONE per-layer-live buffer set, rewritten fresh at every visit.

Cherry-inkling2-vulkan equivalent: the **local** `nrm: [u64; 3]` in the attention visit
(engine.rs ~2872-2890) — it points at whichever buffer holds *this visit's* normed q/k/v inputs:
- mix-norm path (`rq = lw.opt("attn_res_query.weight")` is Some for this model): the fused mix
  writes normed rows into `b.inp[j]` -> `nrm = src = b.inp[j]`;
- `messages` control path: controls write gated norms into `b.nrm[j]` -> `nrm = b.nrm`;
- plain rmsnorm path: writes `b.nrm[j]`.

`b.nrm[j]` (per-slot persistent buffer) is **fresh only on the messages path**. Pre-9b8e84e the
qsa kernels hardcoded `b.nrm[0/1].addr`, so pass-1 (non-messages) full-layer visits —
vl 5,11,17,23 = indexer/KV slots 0..3, i.e. **4 of 8 full layers** — fed the *previous message
pass's control vectors* to the indexer (commit message: "stale previous-token/layer vectors").
Indexers 4..7 (vl 29..47, pass 2/3 = messages path) were fine.

**Verdict on the training question: v3t trained on the fresh per-visit q/k norm inputs
(in_q/in_k) ≙ cherry's LOCAL `nrm[0]/nrm[1]`, NOT the persistent `b.nrm[0/1]`.** The
engine.rs:3009/3022/3151 fix restores exactly the training-time tensor identity; all pre-fix QSA
quality numbers below were recorded with slots 0..3 misfed.

## 3. CHERRY_QSA_DUMP dumped b.nrm[0/1] — the offline verify was self-consistent, not training-consistent

- Dump code: `src/main.rs:1150+` (`CHERRY_QSA_DUMP=1`, qsa arm, si<4) writes
  `{out}.qsa.nrm{j}.f32` from `Engine::nrm_row_read(j, 0)`; score/sel/qi/kt/kc also dumped.
- `nrm_row_read` (engine.rs:5254-5259) reads `self.card.bufs.nrm[j]` — **b.nrm, unchanged by
  9b8e84e**. Doc comment claims "j = 0 is the q_proj input, 1 the k_proj input; the last recorded
  visit … owns the buffer" — true only for visits that write b.nrm (messages path), and only for
  the LAST visit (later visits overwrite).
- Consequence #1: the numpy re-verification (LOG L-017: "qi bit-exact, kc <= 0.0018, score
  <= 2e-5") compared GPU output against the *same b.nrm rows the buggy kernel had consumed* —
  it verified GEMV/RMS/top-K math, and could NEVER have caught the wrong-buffer bug.
- Consequence #2: LOG.md:1020 "L0 dump mismatch is the known pre-existing nrm-artifact" — the
  layer-0 qi-vs-dump mismatch was the *signature of exactly this bug* (dump read after the batch;
  layer 0's b.nrm inputs overwritten by later visits), dismissed as an artifact. Layer 7 (vl 47,
  messages path, last visit) matched bit-exactly — consistent.
- **Landmine for post-fix re-verify: `nrm_row_read` still reads b.nrm. After the fix, on pass-1
  visits the kernel consumes `b.inp[j]` but the dump returns `b.nrm[j]` -> a numpy check of
  new dumps against `{out}.qsa.nrm{j}.f32` will now falsely mismatch for layers 0..3.** For a
  training-identity re-check the dump must capture the buffer the visit actually fed (local nrm
  address) per full visit, or restrict comparison to the last messages-path visit (layer 7).
- QsaSnap (checkpoint stream state) stores the raw hidden tail `qs.kt` written by KB/KT from the
  visit's nrm[1] rows — post-fix consistent; pre-fix snapshots of slots 0..3 carry stale-tail
  garbage by the same mechanism (stream re-arming after fork/unpark re-uses it).

## 4. Recorded v3t metrics (ALL pre-fix, i.e. with the wrong-tensor bug on slots 0..3)

Corpus caveat: `g2/deep{32768,131072}.tokens` were regenerated 2026-11-27 06:01; KL is only
comparable within a corpus generation. All rows teacher-forced, dense arm first in same process.

**L-017, 2026-11-27 (§3 of bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md; attn3-mask path, QSAT v2):**
| depth | K | KL mean | KL med/p90 | top-1 | ms/step dense->qsa |
|---|---|---|---|---|---|
| 32k | 512 | 0.1154 | 0.062 / 0.190 | 0.938 | 14.35 -> 15.67 |
| 131k | 256 | 0.0709 | 0.015 / 0.215 | 1.000 | 18.34 -> 16.85 |
| 131k | 512 | 0.0817 | 0.013 / 0.257 | 1.000 | 18.37 -> 16.93 |
| 131k | 1024 | 0.0545 | 0.007 / 0.159 | 1.000 | 18.40 -> 17.01 |
| 131k host-pool | 512 | 0.0623 | 0.020 / 0.190 | 1.000 | 19.22 |

**L-017b (gather `attn_qsa`, scorer NaN fixes, rebuilt corpus; engine LOG.md ~L-017b table):**
| depth | config | KL mean | med/p90 | top-1 | ms/step |
|---|---|---|---|---|---|
| 32k | QSA 512 | 0.660 | 0.147 / 0.857 | 0.938 | 16.37 vs dense 16.60 |
| 32k | QSA 512 host pool | 0.505 | 0.154 / 0.845 | 0.938 | 17.14 |
| 131k | QSA 512 | 0.246 | 0.050 / 0.484 | 0.938 | 16.66 vs dense 20.14 |
| 131k | QSA 512 host pool | 0.251 | 0.053 / 0.500 | 0.938 | 17.45 |

(KL mean inflated by early tail steps; med/p90 the honest view. Note L-017b ALSO disclosed that
the pre-NaN-fix L-017 binary scored KL mean 1.37 / top-1 0.75 on the same corpus — some recorded
numbers predate that fix too.)

**~13k depth probe (ref/deep.tokens 13.2k prompt, 16 steps, v3t; engine LOG ~L-020a):** trained
K=512: q8_0 KL mean 0.103 / top-1 14/16; kvarn4 KL mean 0.047 / top-1 16/16. All-selected
sanity: K=4096 KL 1.8e-5 / top-1 16/16; K=16384 KL 2e-6 / top-1 1.0.

**L-021 pre-deploy (2026-11-28, p0 recipe, v3t, K=512, `deep131072 --prompt 8192 --steps 16`):**
KL mean 0.02535 / med 0.01104 / p90 0.06577, top-1 0.875; all-selected replay KL 4.34e-9 /
top-1 1.000.

**Gaps:**
- **64k: never measured.** The "QSA faster from ~64k depth" line is interpolation between the
  32k and 131k cells.
- **128k:** the 131072-depth cells above are the ~128k numbers (prompt 130992).
- 250k/512k: synthetic `bench-ram` timing only (zeros), no KL.
- **Needle-in-a-haystack: ZERO local measurements.** The "+53 % pp/+14 % tg @65K, +124 % pp
  +32 % tg @256K NIAH, exact match on probes" in docs/plans §1 are the **upstream HF model-card
  claims (RX 9060 XT)** — never reproduced here. The model card's known limitation (multi-needle
  extraction / verbatim multi-identifier recall at 65K+ lagging dense) is untested locally.
  DESIGN.md:445 and docs/engine-review/04-attention-depth.md:85 ("10 needles at 8k/32k/64k/128k
  through both servers") call for it; it does not exist as a script.

## 5. Runnable right now (post-fix KL/parity measurement kit)

Everything needed for QSA-vs-dense KL at depth already exists; only needle tests and 64k/128k
corpus handling must be composed:

- **Probe:** `cherry-inkling2-vulkan --qsa /mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin [--ram-kv] sparse-probe <tokens> --prompt P --steps N --chunk 512 --modes dense,qsa [--ram-evict] <out>`
  (src/main.rs:249-277,1063+). Dense arm runs first and fixes the teacher-forced stream; emits
  `<out>.dense.logits.f32` / `<out>.qsa.logits.f32`.
- **Scorer:** `tools/sparse_eval.py kl --ref …dense.logits.f32 --cand …qsa.logits.f32 [--next tokens-next.u32] --json`
  -> nonfinite, KL mean/med/p90/max, top1, NLL delta. Reference driver pattern:
  `tools/sparse_screen.sh` (L-009-era, points at stale `/mnt/off/bespoke` paths + CHERRY_SPARSE env —
  adapt; the probe+kl command pair itself is current, as used in L-017b/L-021).
- **Tokens (u32 LE, present):** `/mnt/dura/models/inkling2/g2/deep32768.tokens` (32,800 tok),
  `g2/deep131072.tokens` (131,104), `g2/deep250000.tokens` (262,208); `ref/deep.tokens` (13,203),
  `ref/long.tokens`, `ref/short.tokens`. **No deep65536/deep131072-exact files and none needed:**
  the probe prefills the FIRST `--prompt` tokens -> 64k cell = deep131072.tokens `--prompt 65536`,
  128k cell = `--prompt 130992` (the existing recipe), 250k = deep250000.tokens `--prompt 250000`
  (real prefill that deep: the ring wedge was fixed for <=131k by L-022, 106,861-token live prompt
  verified; >131k real prefill has no green cell post-fix).
- **Budget knobs (env, blocks):** `CHERRY_QSA_K` (default 512; set 1024 for the comparison),
  `CHERRY_QSA_LOCAL` (default 64 blocks = 256 tok), `CHERRY_QSA_SINK` (default 4). Budget
  **includes** sink+local (qsa.rs:17-19, Strata semantics). L-017 measured K=256/512/1024 at
  131k: budget is ~free in speed (+0.16 ms 256->1024) and buys KL.
- **QW=1024 ("exclude from top-K"):** `QW 1024u` is a compile-time `#define` in
  `engine/shaders/attn_qsa.comp:36` (= SP_WRECENT, same exact window as attn3's spm path);
  `kme = (pos+1-1024)&~31`; gather = [sel blocks < kme] union [exact window kme..pos]. Current
  waste: the 64 forced local blocks (256 tok) sit INSIDE the guaranteed 1024-tok window, so 68 of
  every K budget slots (4 sink + 64 local, +1e6-forced) buy nothing beyond the window at depth
  (remote budget = K-68 blocks = 1776 tok at K=512). Cheapest no-rebuild variant:
  `CHERRY_QSA_LOCAL=256` (force the whole window, honest accounting) or shrink
  `CHERRY_QSA_LOCAL=4`; the true "QW-excluded top-K" (score/select only blocks below kme so every
  slot is remote) is a small qsa_score/qsa_sel change — there is no env toggle for it.
- **b.nrm vs nrm A/B:** both binaries are trivially available — HEAD = fixed (9b8e84e,
  2026-11-30), `9b8e84e^` = buggy; run identical sparse-probe pairs on the same corpus/process
  pattern. Expect the fix to MOVE 32k/131k KL (up or down — pre-fix slots 0..3 selected on stale
  vectors; also the QsaSnap path changes). Remember: re-running `CHERRY_QSA_DUMP` + numpy verify
  with the current code compares post-fix qi against pre-fix-era b.nrm dumps semantics —
  fix `nrm_row_read` (or layer-limit the comparison) first (§3 landmine).
- **Existing related scripts:** `tools/qsa_sel_replay.py` (offline histogram-select replay from
  score dumps), `engine/tools/cmp_logits.py` (paired forward dumps), `tools/e2e_stress.py`
  (API-level, has S11 fork/attach ladder — no needles), `selftest --filter ckpt` (100 % bit-exact
  checkpoint parity across Dense-VRAM / QSA-VRAM / QSA-RAMKV post-fix — state, not KL).
- **Pinned env used by the authoritative cells:** `CHERRY_KV=<p0 recipe> CHERRY_KV_TAIL=0
  CHERRY_RESERVE_MIB=768 CHERRY_TUNE_DIR=~/.cache/cherry-inkling2`, service stopped (deploy runs
  at RESERVE 384 — use the offline cells' env for KL numbers).

## 6. Key evidence pointers

- `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §1 (artifact/training decode), §2.3 (QSAT v2 repack), §3/§3.2 (measurement tables).
- `engine/LOG.md` L-017 (~line 1004), L-017b (~1058, NaN-scorer disclosure), L-020b (~1700, v3t ram column), L-021 (~1855, deploy + 0.02535 KL row), L-022 (~2020, prefill TDR fix), line 1020 ("nrm artifact").
- `~/.cache/qsa-ref/inkling2_engine.cu` 1417-1490 (QSAT writer), 4850+ (dump call sites: `ink_src`=in_k, `q_feat`=in_q), 3964-3990 (ink_src override is SWA-only).
- `~/.cache/qsa-ref/train_qsa_modal_v3.py` (read_qsat_layer: k_mean/q_feat/p_tgt; block-KL loss).
- Fix: commit 9b8e84e ("Fix QSA stale-input bug: qsa_k and qsa_q hardcoded b.nrm[0/1].addr
  instead of nrm[0/1], feeding stale previous-token/layer vectors on pass==1 full-attn visits
  (4/8 full layers)") — engine.rs:3009/3022/3151 now `nrm[1]`/`nrm[0]`.
- Dump: `src/main.rs:1150` (CHERRY_QSA_DUMP), `engine/src/engine.rs:5254` (nrm_row_read reads b.nrm).
