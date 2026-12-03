# DFly2-KV shader / wiring audit

Scope: `engine/shaders/dfly2kv{,_attn,_corr,_merge,_mtp,_prep,_qk,_rel,_sample}`, the DFly2-KV sections of
`engine/src/dspark.rs` and `engine/src/engine.rs`, against
`/mnt/dura/models/inkling2/dfly2-src/reference_model.py` (+ `reference_kernels.py`), `HANDOFF.md`,
`config.json` and the converter `engine/tools/todfly2kv_gguf.py`.

Audited snapshot (repo is being edited concurrently; several findings from the 14:5x snapshot — wrong grid.x,
3-of-24 QS pairs loaded, layer-0 `intra_rel_bias` reused for all layers, `sel[]` row, `out_idx[SLOT]` — were
already fixed by 15:01, so re-check HEAD before patching):

```
3e825f60… dfly2kv_attn.comp      c612c0b7… dfly2kv_corr.comp    04e0b86c… dfly2kv_merge.comp
09627bec… dfly2kv_mtp.comp       1c677382… dfly2kv_prep.comp      79e65792… dfly2kv_qk.comp
87ad9985… dfly2kv_rel.comp       d774d519… dfly2kv_sample.comp   63841f00… dfly2kv.glsl
7258a4eb… engine/src/dspark.rs   f7a69e77… engine/src/engine.rs
```

Method: static cross-check of every address/stride, dispatch grid, barrier placement, subgroup reduction and
formula. No GPU run was performed (read-only audit). Reference facts re-derived from source, not from comments.

---

## P0 — wrong results / feature broken

### C1. `dfly2kv_qk.comp:34-37` — q/r/kd/vd written at ¼ of the element offset (missing `*4`)

`dst` is a **byte** address, but it is built from an element offset:

```glsl
if (mode == 0u) dst = p.q + (uint64_t(s) * DF_QH + h) * DF_DH;   // bytes = 128 per head, needs 512
...
stf(dst, t, ov);                                                  // stf(base, i) = F32(base + i*4)
```

So head `h` lands at element `(s*24+h)*32 + t`, not `(s*24+h)*128 + t`. Head 1 overwrites elements 32..159 of
head 0, and the writes race (one WG per head) → nondeterministic q/r/kd/vd. `dfly2kv_attn.comp:159` and
`dfly2kv_corr.comp:134-135` read q at the *correct* stride `((s*24+h)*128 + d)`; every read is therefore wrong.
The `min(h, DF_KVH-1)` on lines 27/36-37 is now redundant (line 22 returns for h ≥ 8).

Fix (all four):

```glsl
if (mode == 0u) dst = p.q  + (uint64_t(s) * DF_QH  + h) * DF_DH * 4ul;
else if (mode == 1u) dst = p.r + (uint64_t(s) * DF_QH + h) * DF_DR * 4ul;
else if (mode == 2u) dst = p.kd + (uint64_t(s) * DF_KVH + h) * DF_DH * 4ul;
else                 dst = p.vd + (uint64_t(s) * DF_KVH + h) * DF_DH * 4ul;
```

(Alternative, consistent with `dfly2kv_rel`'s use of `stf`: pass element indices, `stf(p.q, (s*QH+h)*DH + t, ov)`.)

### C2. `dfly2kv_rel.comp:15` — r read at ¼ of the element offset (same root cause)

```glsl
uint64_t rr = p.r + (uint64_t(s) * DF_QH + h) * DF_DR;   // ldf(rr,e) = F32(rr + e*4)
```

must be `p.r + (uint64_t(s) * DF_QH + h) * DF_DR * 4ul`. As written it happens to read what C1's broken qk wrote
(so it looks self-consistent), but the overlapping head writes make §rel_all nondeterministic. Fix both.

### C3. `dfly2kv_corr.comp:117-128` — correction SwiGLU uses the backbone width 8192 instead of 2304

`reference_model.py:616` → `inter = hidden_correction_intermediate_size = 2304`; converter
(`todfly2kv_gguf.py:385`) exports `corr.gate_proj/up_proj` as `(2304, 4608)` and `corr.down_proj` as
`(2304, 2304)`. The shader:

```glsl
[[unroll]] for (uint j = 0u; j < 32u; ++j) {                       // 8192 outputs
    float g = df_dot(ad(A_GATE), WFMT, ad(A_INP), c, 2u*DF_D, DF_FF);   // nout=8192 → OOB rows 2304..8191
    float u = df_dot(ad(A_UP),   WFMT, ad(A_INP), c, 2u*DF_D, DF_FF);
    stf(ad(A_ACT), c, df_silu(g) * u);
}
...
float delta = df_dot(ad(A_DOWN), WFMT, ad(A_ACT), o, DF_FF, DF_D);  // nin=8192, tensor has 2304
```

`df_wget` then reads 5.7× past each tensor (row `o*nb`), and `down` sums 8192 stale/scrap activations. The
baseline delta, and therefore every drafted token, is wrong.

Fix: introduce `const uint DF_CI = 2304u;` (correction width == D) and:
`j < 9u`, `DF_D` instead of `DF_FF` in the two gate/up `nout` args, `DF_D` in the down `nin`.

### C4. `dfly2kv_corr.comp:106-113` — correction's second embedding RMSNorm is missing (`A_ENORM` never read)

Reference (`reference_model.py:652-655`): `e0 = embed_normalized(prev_tok)`; `e_n = embed_norm(e0)` where
`embed_norm` is an `I2MRMSNorm` with `corr.embed_norm.weight`. The shader computes only the target gain:

```glsl
float en = (e * inv_e) * F32(ad(A_EMB_GAIN) + i*4).v[0];   // == embed_normalized(tok), i.e. pass #1 only
```

Descriptor word 17 `A_ENORM` (= `corr.embed_norm.weight`) is declared and uploaded but never used — clear
evidence of the omission. Because the result is not renormalized, the concatenated input to SwiGLU/q/r/k/v is
scaled by `rms(gain1·x̂)` and misses `gain2` entirely.

Fix (a third `wg_sum` over the row is required because the norm is over all 2304 dims):

```glsl
// pass 1: e1[i] = (e*inv_e)*token_embd_norm[i]   (store into A_INP's embed half)
// pass 2: g2 = wg_sum(e1^2)/D; en = e1 * rsqrt(g2+eps) * corr.embed_norm[i]
```
(slot 0 is unaffected in *sign* — its `e_prev` is also `embed_normalized(anchor)` per
`reference_model.py:960` — but needs the same second norm.)

### C5. `dfly2kv_corr.comp:192-198` — only 256 of the 1024 blk_k/blk_v elements are appended

```glsl
if (t < DF_KVH * DF_DH) {           // 1024, but local_size_x = 256
    uint g = t >> 7u, d = t & 127u; // g ∈ {0,1} only
    ...
}
```

KV heads 2..7 are never written for any slot; the causal block read (`h/3` = 0..7) then reads uninitialized
scratch for heads 6..23 (18 of 24 query heads). Fix:

```glsl
for (uint i = t; i < DF_KVH * DF_DH; i += 256u) {
    uint g = i >> 7u, d = i & 127u;
    stf(ad(A_BLK_K), (uint64_t(SLOT)*DF_KVH + g)*DF_DH + d, ldf(ad(A_KB), g*DF_DH + d));
    stf(ad(A_BLK_V), (uint64_t(SLOT)*DF_KVH + g)*DF_DH + d, ldf(ad(A_VB), g*DF_DH + d));
}
```

### C6. `dfly2kv_corr.comp:258-282` — block attention uses a per-dim product instead of the 128-dim dot

Reference (`reference_model.py:566-583`, serving path): logits are `q·k_blk` over the whole head
(`"bhqd,bhkd->bhqk"`), softmaxed **once per (head, slot)**, then `read[d] = Σ_u p_u v_u[d]`. The shader computes,
for each output dim `d`:

```glsl
float dot = q * ldf(A_BLK_K, (u*DF_KVH + h/3)*DF_DH + d);   // only the d-th component
s[u] = dot * DF_SCALE + block_rel_bias[...];
...
acc += exp(s[u]-tot) * ldf(A_BLK_V, ..., d);                // softmax over u re-done per dimension
```

This is elementwise attention with a different softmax per dimension — not comparable to the reference. Fix:
compute `logits[h][u]` once (24×8 = 192 dots of 128; e.g. 192 threads each own one (h,u), 128-step inner loop),
stage them in LDS (192 floats, or 24×8), then apply per-head `sink`/bias/tanh-gate and do the `Σ_u p_u v_{u,d}`
accumulation as now. `q·k` must be shared across `d`; the `p_blk` normalization is per head only.

### C7. `dfly2kv_sample.comp:56` + `dfly2kv_corr.comp:92` — `dids` row is one too high for every consumer

Internal chain: sampler writes `dids[SLOT] = d_SLOT` (SLOT = 1..7, `sample:56`); corr slot `s` reads
`dids[s-1]` as `prev_tok` (`corr:92`), which is self-consistent (`dids[s] = d_s`, token at `pos0+s`).

External consumers assume the engine-wide convention **`dids[j]` = draft for `pos0+1+j`**:
* `dspark_handoff.comp:109` H1: verify row `r` (position `pos0+r`) token = `dids[(r-1)*32]`
* `dspark_handoff.comp:126,135` H2: compares `cands[j][0]` with `dids[j]`; `hand[8+j] = dids[j]`
* `engine.rs:8174-8177` host path: `drafts[i] = ids[i*TOPK]`
* `serve.rs:1244,1298` feeds `drafts[j]` at position `pos0+1+j`

Therefore every verify row is fed the token of the **previous** position: row `pos0+1` gets the anchor,
row `pos0+2` gets `d_1`, …, and the last draft `d_7` is never used. Both the handoff accept loop and the host
accept loop then compare misaligned tokens, so acceptance collapses (H2's `acc` is 0 unless the target's argmax
equals the anchor) and `w` drafts are never actually verified. This is the most damaging bug for production.

Fix (keep the internal chain, shift the samples down by one and adjust the prev-token read):

```glsl
// dfly2kv_sample.comp:56
U32(p.dids + uint64_t(SLOT - 1u) * 32u * 4ul).v[0] = id;
// dfly2kv_corr.comp:92
uint tok = SLOT <= 1u ? GU32(ctl).v[DF_CTL_ANCHOR]
                      : U32(ad(A_DIDS)).v[(SLOT - 2u) * 32u];
```
Then `dids[0..w-1] = d_1..d_w` matches H1/H2/`spec_draft_for` and the chain MODE-0 seed dispatch
(`dspark.rs:1240-1245`) becomes unnecessary. (The alternative — rewriting H1/H2/`spec_draft_for` — would break
the shared handoff kernel for DSpark/DFlash-2, whose `dids[0]` really is the first draft.)

### C8. `dfly2kv.glsl:61` — IQ4_NL high nibble read from the wrong byte (OOB within the row)

```glsl
uint q = j < 16u ? (U8(a + 2ul + j) & 15u) : (uint(U8(a + 18ul + j).v[0]) >> 4u);
```
Block is 18 B: `f16 d` + `16 B qs`; element `16+j` is the high nibble of byte `j`
(`todfly2kv_gguf.py:275-276`: `v[:,:,16:] = KVALUES_IQ4NL[q >> 4]`). As written, `a+18+j` with `j=16..31`
reads bytes 34..49 — the *next* block's middle. Fix: `U8(a + 2ul + (j - 16u)) >> 4u`.

Affected call sites today: `dfly2kv_merge.comp:57` (`wo_ud`, IQ4_NL in the shipped tier) only — the corr/mtp
linears are Q8_0. That still corrupts half of each 32-element input block of every `attn_output` projection.
(No arena overrun: the last row may read ≤16 B past the tensor, within the `+64` plan pad.)

### C9. `dfly2kv_corr.comp:166` — `pow(x, 2.0)` with negative `x` is undefined in GLSL

```glsl
if (t < DF_DR) ss = pow(ldf(ad(A_R), h*DF_DR + t), 2.0);
```
GLSL `pow` is undefined for `x < 0`; `r` components are signed, so `nrm`/`factor` can become NaN and the clipped
`r` (hence `rel_all`) NaN. Fix: `float x = ldf(...); ss = x*x;`.

---

## P1 — parity deviations / robustness

### C10. `dfly2kv_corr.comp:137-140` — r projection computes 512 outputs for a 384-row tensor

`for j < 2` → `o ∈ [0,511]`; `corr.attn_r_in` has 384 rows (`(384,4608)`), so `df_wget` reads rows 384..511
(≈627 KB past the tensor into following arena tensors). The extra values are stored to `A_R[384..511]` and never
read (r clip/rel only use 0..383), so this is not a numerical bug, but it is an OOB weight read and wasted work.
Fix: `if (o >= DF_QH * DF_DR) break;` inside the unrolled loop (or loop bound `DF_QH*DF_DR`).

### C11. `dspark.rs:887-895` — `sampled_pairs` candidate row is DFlash-2's layout, not DFly2's

`(ids[(e + 1) * TOPK + c], qs[e * topk + c])`. For DFly2 the sampler reads `cand` row `SLOT-1 = e` and writes
`out_q` row `e` (`sample:26,28,59`); `cand` row `e` = logits row `e` = model row `e+1` = draft `e`. So the ids are
taken from the *next* slot (and for `e = 6`, from row 7, which no DFly2 logits write ever fill — the topk still
ranks the uninitialized row). `spec_accept` then sees `q(draft)=0` and rejects by construction
(`sdk/sample/src/lib.rs:242`: `u*0 < p(d)` → reject). Fix: kind-dependent row
`let row = if self.hp.kind == DraftKind::Dfly2Kv { e } else { e + 1 };`.

### C12. `dfly2kv_attn.comp:166,248` — local window is 1023 keys; the reference serving path reads 1024

Shader: `key0 = p0 - 1023`, then `if (MODE == 0 && dist >= 1024) sc = -1e30` (dist = `p0+row-key`).
Reference serving (`reference_model.py:237-241`): `c_start = ctx_len - sliding_window` → keys
`p0-1024 .. p0-1`, with **no per-row visibility mask**, and the rel bias added only while `dist < 1024`. So the
reference includes key `p0-1024` (and up to `p0-1024+row-1` for higher rows) with zero bias, while the shader
drops it. The shader matches the *training* mask (`dist_ctx < swa`, line 272) and HANDOFF §2.4, so this is a
reference-internal inconsistency — but a bit-parity harness against `draft_one_block` **will** diverge for
`p0 > 1024`. Decide the semantics explicitly (recommend matching the reference serving path, or add the parity
test at `p0 ∈ {1000, 1024, 1025}` and document the intended one).

### C13. `dfly2kv_sample.comp:36-53` — T>0 drafts sample from the top-32 only

Reference (`reference_model.py:986-991`): `softmax(logits/temperature)` over the **full padded vocab**, then
`multinomial`. The shader draws over the 32 candidates only. Consequently the proposal `q` handed to
`spec_accept` (via `out_q`) is a truncated distribution; with the target side also truncating (`run_cands_spec`)
the accepted stream is no longer exactly the target distribution at `T > 0`. If exact sampled equivalence is a
requirement, sample from the full row (or draw a rejection over the residual); otherwise record it as an accepted
approximation in the LOG, since `T = 0` is unaffected (softcap is monotone, so the top-32 argmax is the global
argmax).

### C14. `engine.rs:8072` / `dspark.rs:40` — QSA chunk count misses the ±31 window-alignment slack

`dfly2kv_attn.comp:170` aligns the window start down: `kme = (p0 - QW) & ~31`, so the window holds
`QW + (0..31)` keys; `total = 4*nsel + (p0-kme)` can be `4*kblk + qw + 31`. With
`nctx_qsa = (4*kblk + qw + 255)/256` the context coverage is `256*nctx_qsa`, which is short by up to 31 keys when
`(4*kblk + qw) mod 256 > 225`; the shader's `nk = min(KMAX, total - c*KMAX)` then truncates the last chunk and the
**newest** window keys (the ones nearest the anchor) are never read. Add the slack:
`(4*kblk + qw + 31 + 255)/256`. (For the shipped `kblk=32, qw=1024` it is 5 → 1280 ≥ 1183, so today's bundle is
unaffected; this is a config edge, e.g. `kblk=512` → `(2048+1024+31+255)/256 = 13` vs the current 12 — note the
unit test `dfly2kv_nctx_qsa(512,1024) == 12` would need updating with the fix.)

### C15. `dfly2kv.glsl:55` — `df_wget` F32 branch transposes the matrix (latent), and the header comment is wrong

Converter: F32 linears keep the source C-order flat layout, i.e. `W[o][i]` at `o*nin + i`
(`todfly2kv_gguf.py:326-330,343-344`). The branch uses `i*nout + o`. It is currently unreachable (all 71 linears
are Q8_0 or IQ4_NL), but it contradicts the direct F32 reads in the same file (`q_scale` at `h*128+d`, etc.) and
the comment on lines 4-5. Fix to `F32(base + (uint64_t(o) * nin + i) * 4ul).v[0]`, or delete the branch and
assert `fmt != 0` for linears.

### C16. DFly2 depends on a Q4_K `token_embd`; the corr kernel hardcodes `1296` B/row with no load-time guard

`dfly2kv_corr.comp:93` (`uint64_t(tok) * 1296ul`, `(i>>8)*144`) mirrors `dspark_handoff`'s Q4_K decoder. Today
`engine.rs:7713-7720` (`attach_emb_table`) accepts **only** `GgmlType::Q4_K` with `D=2304`, so the constant is
guaranteed — but if the table is unavailable the whole DFly2 path fails at `write_dfly2kv_desc`
(`dspark.rs:1194`), and there is no assertion of `emb_row_bytes == 1296` next to the hardcoded stride. Add
`ensure!(c.emb_row_bytes == 1296 && c.emb_tab.is_some())` in `write_dfly2kv_desc` (or pass row_bytes via the
descriptor) and document that the DFly2 drafter cannot load against a non-Q4_K target embedding table.

### C17. `dspark.rs:32,836,786-810` — "64 KiB ephemeral scratch" is wrong by ~3 orders of magnitude

`DFLY2KV_SCRATCH = 2*8*8*128*4 = 64 KiB` is asserted by `dfly2kv_zero_state`, the test
(`dfly2kv_cpu_tests::variant_and_zero_state_invariants`) and the load log line, but the loader also allocates
`taps = 4*2048*2304*4 = 75.5 MiB`, `part ≈ 0.6 MiB` (`(nctx+1)*8*24*130*4`), `gu/gup/act ≈ 0.8 MiB`,
`inp 144 KiB`, `proj/qraw/gate 3×96 KiB`, plus two 1 MiB-KiB `part`/`rel`/… buffers. Not a numerical bug, but the
constant is cited as a serving guarantee (HANDOFF §1 "0 bytes of draft context KV") and it does not describe the
actual footprint. Either rename it to `DFLY2KV_BLOCK_SCRATCH` (k_d/v_d + blk_k/v only) and print the real total,
or size the claim from the loader.

---

## P2 — performance risks (will decide whether speculation pays at all)

These are not correctness bugs, but the audit must flag them because a draft round costing more than the target
pass makes the whole mechanism negative-ROI.

1. `dfly2kv.glsl:66-70` / `dfly2kv_merge.comp:55-57` / `dfly2kv_corr.comp:118-148,286-292`: `df_dot` reads `x[i]`
   from **global** memory per output element and decodes weights ~1 element per scalar load. For q_in:
   3072 outputs × 4608 = 14.2 M float loads per slot, ×8 slots, plus the merge's `wo_ud` (8 rows × 2304 × 3072
   = 56 M loads per layer). Stage `A_INP`/`A_CTX`/`A_ACT` into LDS (4608 f32 = 18 KiB) and decode 32-wide blocks
   with `U4`/`U2` loads + `f32x4` dots (the file already has `kv_row32` as a model).
2. `dfly2kv_corr.comp:245-251`: context V read is per-dimension per-key via `ring_vdim` — two BDA loads (data +
   scale) per element, i.e. ~128×1023×2 loads per head × 24 heads × 8 slots. `PR[DF_RE]` (declared, unused) was
   evidently meant for the probabilities; stage those in LDS and read V rows once per (l, u) group.
3. `dfly2kv_attn.comp:294,302`: `swa_vdim`/`qsa_vdim` inside the per-dim loop re-fetch the scale and re-decode
   the KVarN axes for every dim. Hoist `swa_scale`/`kvn_kaxes8` per (key, l) as `attn3` does.
4. `dfly2kv_attn.comp:227,301`: `sealed` (`GU32(p.sealed)`) is re-read inside the key loop; hoist per WG.
5. `dfly2kv_corr.comp:97-108`: the embedding row is Q4_K-decoded twice per slot (sum pass + store pass) and
   `h[SLOT]` is read twice; one pass into LDS (or reuse `A_INP`) halves it.
6. Slot 0 runs the full correction (SwiGLU, q/k/v, context read, block read, o_proj) though only its blk_k/v rows
   are used (`reference_model.py:955-961` discards the hidden). A specialization constant could skip everything
   after C5.
7. Stage C loops the topk over all 8 logits rows for every slot (`dspark.rs:1355-1358`), 7× redundant; only the
   row just written is needed (`p.tick` nout would need a per-slot row base).
8. `dfly2kv_attn.comp` LDS = 36 KiB (QS 12 + S 24 + RED 0.8) → 1 WG/CU on gfx803; `dv[24]`/`a[24]` are 48 live
   scalars per thread in the two heavy phases. Watch the gfx803 scratch/occupancy notes in
   `kernel-kb/hardware/gfx803/` before tuning.

---

## Stale comments / dead code (fix while touching the files)

* `dfly2kv_attn.comp:3` — "pp = 8*row + 3*head-in-group"; actual `pp = 3*row + j`.
* `dfly2kv_merge.comp:6` — "QSA slot 7"; the full slot is `Kind::Full(3)` (`LAYER_IDX 3`).
* `engine.rs:8077` — "the shader's LAYER_IDX 37/39/7"; actual 17/19/3.
* `dspark.rs:31` — `DFLY2KV_FF` comment "correction SwiGLU width"; it is the backbone FF width (correction is
  2304, see C3).
* `dfly2kv.glsl:74-91` (`df_rms`) and `:96` (`df_clip_factor`) are unused; `dfly2kv_corr.comp:63-64`
  (`PR`,`REDU`) unused; `dfly2kv.glsl:34-35` (`DF_DT_NROWS/NOUT`) unused.
* `dfly2kv_sample.comp:11` comment says candidate row = slot-1 (correct) while line 56 writes `dids[SLOT]`
  (C7) — make the two agree.

---

## Cross-checked and correct (no action)

* `df_tau`: `1 + 0.1·log(max((pos+1)/8192, 1))` — matches `_compute_log_scaling_tau` (and fixes HANDOFF's
  off-by-one text).
* l2-clip order: scale → norm over the scaled vector → `min(th/(nrm+eps),1)` → tau last (not inside the norm) —
  matches `_l2_clip_sc_tau_impl`; `k_d` unscaled/unτ, `v_d` unit RMSNorm (no gain), same eps.
* `q_scale`/`r_scale`/`rel_logits_proj`/`intra_rel_bias`/`block_*` GGUF dims vs the converter and the shaders'
  direct-F32 indexing (`h*n+d`, `(h*31)+off`, `h*16+slot`).
* Partial layout `part[((c*8+g)*24 + row*3+j)*130]`, its size `(nctx+1)*8*24*130`, the merge index and the
  buffer sizing at load.
* Wave64-safe reductions: `subgroupMax`/`subgroupAdd` + `subgroupElect` + `RED[pp][sg]` fold guarded by
  `gl_NumSubgroups` (works for 32/64); barriers are in workgroup-uniform control flow (`MODE`/`c`/`g` are
  uniform); `wg_sum`/`wg_max` usage in qk/mtp/corr is uniform.
* Dispatch grids: attn = `NCTX+1`×8 (`dt[12]=5`, `dt[8]=nch_qsa+1`), merge NCTX clamp/loop, qk `(24,8,4)`,
  rel `(4,24,8)`, corr/sample `(1,1,1)`, topk `(nwg,8,1)`+`(1,8,1)`; the 15:05 host writes now satisfy
  `grid.x == NCTX+1` for both modes.
* QSA/tail/sealed addressing matches `attn_qsa.comp` exactly: `tail + res*tres + tslot*(2*tail_cap*2048) +
  kv*(tail_cap*2048) + tail_idx(key)*2048 + head*256`; seal word `res*8+Full(3)`; `sel` row `frow`, slot 3,
  stride `kblk`; `kme` alignment and the `key < kme` sel/window split; KVarN tile/codes/axes and the
  `pool_plane_bytes` V offset.
* SWA ring addressing (`Cache kind 1, slot 17/19, nsw 40, ring 2080`, `idx = pos % RING`, ring set = `res`) and
  the page-table stride `res*MAXPAGES*4`.
* MTP fusion: `enorm(gain·rmsnorm(embed))` + `hnorm(tap3[frow])`, zero-init gate multiply, added to the
  normalized anchor; tap plane 3 = final-norm row (engine 6369-6377), `frow` = batch row of the last committed
  position.
* Stage-B block bias: rel for `row ≥ key`, `intra_rel_bias[(row-key)+15]` clamped, added for all same-block
  pairs (`causal_draft=false`), head id `3g+j`, `DF_SCALE = 128^-0.5`.
* Merge math: online `(m,l,acc)` fold, `lse = M+log L`, `a = acc/L`, `sigmoid(gate)·sigmoid(lse-sink)`, empty
  chunks (`m=-1e30, l=0`) neutral; `lse` is natural log as required.
* Correction: `cstart = max(0, p0+slot-1023)`, `nc = p0-cstart`, plain context softmax (no gate/sink), rel
  `dist = p0+slot-key`, `block_sink` folded as `logaddexp(lse,sink)`, `tanh(block_gate + bias[slot])` applied to
  the block read, o_proj dims (3072→2304), residual order `h + swiglu + attn`.
* Sampler: softcap **then** temperature (`dfly2kv.glsl`/`sample`), monotone softcap ⇒ greedy top-32 argmax ==
  full-vocab argmax, `out_q` confidence offset 224+slot-1 matches `slot_confs`, `out_idx` now `SLOT-1` (in
  bounds), `dids` row bounds (row 7 valid), `cand`/`vals`/`out_q` row `SLOT-1` consistency with the logits row
  written by `dspark.rs:1352` (`hcorr + slot*D` → `logits + (slot-1)*vocab`).

---

## Suggested verification before/after patching

1. Port-level oracle: run `I2MDFly2DraftModel.draft_one_block` (greedy, `w=7`) and the engine for
   `p0 ∈ {1, 255, 1000, 1024, 1025, 2048}`; compare drafts, per-slot logits (top-1 + L2), and
   `ctx_out`/`read` per correction slot. The current C1/C2 bugs make every comparison fail at the first stage.
2. Unit-test the inner products independently: qk output row stride, rel_row, correction SwiGLU width (C3),
   correction embed double-norm (C4), block logits (C6), dids alignment (C7), `sampled_pairs` ids/q pairing (C11).
3. Add the `p0 = 1024±1` window-boundary case to the parity suite (C12) and a `kblk` where
   `(4·kblk+qw) mod 256 > 225` (C14).
4. After C7, assert in a test that `hand[8..8+w] == [d_1..d_w]` and that a fully-accepted round returns
   `acc = w` (currently unreachable).
