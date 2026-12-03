# Exact spec — surgical mixed-precision `Q4_K` for `todfly2kv_gguf.py`

Read-only design (2026-12-02). No repo file edited, no GPU binary run. Paths below are relative to
`bespoke-infer/cores/cherry-inkling2-vulkan/`.

Source of truth inspected:
- `engine/tools/todfly2kv_gguf.py` (current DFly2-KV converter; 71 tensors, SHA
  `48a60f271a7eb7cad3458b7d84bc9332c2b7e7ccb74fc67bea7ba9cc9eec0dbc`).
- `engine/tools/todflash2_gguf.py` (working ggml-faithful `Q4_K`/`Q5_K`/`Q6_K` codec).
- `engine/shaders/mmv7.comp:67-83` (FMT 3 dequant) and
  `engine/shaders/mmv7_q5_q6_dot4.comp:11-13,115-139,167-176` (fmt 3 dot4).
- `engine/src/model.rs:112` (`GgmlType::Q4_K -> fmt 3`), `engine/src/engine.rs:6405-6407`.

---

## 1. Exact `Q4_K` encoder/decoder

`GGML_TYPE_Q4_K = 12`, `QK_K = 256`, `sizeof(block_q4_K) = 144`:
```
offset  0..1   f16 d
offset  2..3   f16 dmin
offset  4..15  uint8 scales[12]        // 6-bit sc[0..7] and mn[0..7], packed as ggml
offset 16..143 uint8 qs[128]           // 8 sub-blocks x 32 nibbles, two 32-value halves per byte row
```
Per 32-value sub-block `c = 0..7`, `j = c >> 1`, `hi = c & 1`:
`y[l] = d * sc[c] * ((qs[32*j + l/4] >> (4*hi)) & 15) - dmin * mn[c]`.
That is exactly `mmv7.comp:67-83` and `mmv7_q5_q6_dot4.comp:11-13,137-138,176`.
No `qh` plane (that is Q5_K at +16..+47); Q4_K `qs` starts at byte 16.

### 1.1 Copy-paste: reuse the verified codec, do not re-derive it

`todfly2kv_gguf.py` already contains byte-identical copies of the four shared helpers
(`_rint`, `_f16_pairs`, `_chunks`, `_make_qkx2`) at lines 114-168; they are identical to
`todflash2_gguf.py:122-168` (verified by diff). Copy these functions **verbatim** from
`todflash2_gguf.py` into `todfly2kv_gguf.py` immediately after `_make_qkx2`:

| Function | Source lines | Role |
|---|---|---|
| `_k_subblocks` | 276-283 | 8 x 32-value groups; weights `sqrt(mean(x_g^2)) + |x|`; `make_qkx2` |
| `_pack_scales` | 286-299 | ggml `scale_min_k4` packing into `scales[12]` |
| `_k_parts` | 302-313 | plain path `ls/lm`, `d=f16(max/63)`, `dmin=f16(max_min/63)` |
| `_k_requant` | 316-327 | requantize with the stored f16 `d/dmin`, nmax 15 |
| `_make_qkx3` | 330-398 | ggml `make_qkx3_quants(use_mad=false)` |
| `_make_qp_quants` | 401-457 | ggml `make_qp_quants` for the 8 6-bit scales/mins |
| `_k_imatrix_parts` | 460-477 | imatrix front half (qw+1e-8, sigma2, `qw*sqrt(sigma2+x^2)`) |
| `_k_requant_imatrix` | 480-492 | imatrix requant with f16 `d/dmin`; d==0 groups keep qkx3 L |
| `_quant_q4_k_imatrix` | 495-519 | full imatrix Q4_K encoder |
| `quant_q4_k` | 559-579 | plain Q4_K encoder |
| `dequant_q4_k` | 674-693 | CPU twin of FMT 3 |

Encoder parameters (already in those functions, do not change):
- plain: `nmax=15, rmin=-1.0, rdelta=0.1, nstep=20` (`_k_parts(...,15,-1.0,0.1,20)`).
- imatrix: `qw += 1e-8`; `sigma2 = 2*sum(x_block^2)/256`; element weight
  `(qw + 1e-8) * sqrt(sigma2 + x^2)`; `_make_qkx3(...,15,-0.9,0.05,36)`;
  `sw[g] = sum of those 8 weights`; `_make_qp_quants(sc, sw, 63)` and same for `mn`.
- nibble packing: `qs[32*k + l] = L[64*k+l] | (L[64*k+32+l] << 4)`, `k=0..3`.
- `imatrix` vector must be keyed by **GGUF tensor name** with shape `(K,)`; in
  `_quant_q4_k_imatrix` it is reshaped `(K/256, 256)` and selected per 256-block via
  `block_index % (K/256)` — unchanged from `todflash2_gguf.py`.

### 1.2 Registration patch in `todfly2kv_gguf.py`

```python
VF32, VF16, VQ8_0 = 0, 1, 8
VIQ4_NL, VQ4_K = 20, 12
QUANT_DT = {'q8_0': VQ8_0, 'iq4_nl': VIQ4_NL, 'q4_k': VQ4_K}
BLOCK = {VQ8_0: (32, 34), VIQ4_NL: (32, 18), VQ4_K: (256, 144)}

ENC = {VQ8_0: quant_q8_0, VIQ4_NL: quant_iq4_nl, VQ4_K: quant_q4_k}
DEC = {VQ8_0: dequant_q8_0, VIQ4_NL: dequant_iq4_nl, VQ4_K: dequant_q4_k}
IMATRIX_DT = (VIQ4_NL, VQ4_K)

FORMAT_TOL = {VF32: 0.0, VF16: 3e-3, VQ8_0: 8e-3, VIQ4_NL: 9e-2, VQ4_K: 8.5e-2}
SELFTEST_GATE = {'q8_0': 5e-3, 'iq4_nl': 4e-2, 'q4_k': 4e-2}
```
In `check()` (`todfly2kv_gguf.py:632`) extend the display map:
```python
    names = {VF32: 'F32', VF16: 'F16', VQ8_0: 'Q8_0', VIQ4_NL: 'IQ4_NL', VQ4_K: 'Q4_K'}
```
`dequant_tensor()` (`:512-525`) needs no change: `BLOCK[dt]` drives it. Its `cols = dims[0]`
is `K` because GGUF dims are fastest-first. Note `dequant_q4_k` must keep
`np.ascontiguousarray(...).view(np.float16)` for `d`/`dmin`; the raw slice is not contiguous.

---

## 2. `--recipe surgical-q4k`: exact 71-tensor classification

Add `--recipe` (choices `('surgical-q4k',)`, default `None`) to `main()`. When set, ignore
`--quant`/`--dynamic` and use `surgical_spec()` below; otherwise keep today's
`tensor_spec(args.quant, args.dynamic)` path. `metadata()`, source SHA, 64-byte alignment,
F32 small-tensor C-order and GGUF dims (fastest-first, `[K, rows]`) are unchanged.
```python
# in main(), after the existing --dynamic argument:
ap.add_argument('--recipe', choices=('surgical-q4k',), default=None,
                help='surgical-q4k: Q4_K backbone/Stage-C, Q8_0 on 9 sensitive projections')
# replace `spec = tensor_spec(args.quant, args.dynamic)`:
spec = surgical_spec() if args.recipe == 'surgical-q4k' else tensor_spec(args.quant, args.dynamic)
```

```python
Q8_NAMES = {
    'mtp.eh_proj.weight',                                  # source mtp_fusion.eh_proj
    'blk.0.attn_r.weight', 'blk.1.attn_r.weight', 'blk.2.attn_r.weight',        # wr_du
    'blk.0.attn_sink.weight', 'blk.1.attn_sink.weight', 'blk.2.attn_sink.weight',  # attn_sink_proj
    'corr.attn_r_in.weight',                               # attention.r_in
    'corr.block_gate.weight',                              # attention.block_gate
}

def surgical_spec():
    """71 tensors; source names/shapes are exactly tensor_spec()'s."""
    spec = tensor_spec('q4_k', 'none')          # gives every 2D linear VQ4_K, all small F32
    out = []
    for name, src, dims, dt, shape in spec:
        if name in Q8_NAMES:
            dt = VQ8_0                          # 9 outlier-sensitive narrow/wide-input projections
        elif dt not in (VQ4_K,):
            dt = VF32                           # norms, scales, biases, mask_embedding, mtp.gate
        out.append((name, src, dims, dt, shape))
    assert len(out) == 71
    bad = [(n, d[0]) for n, _, d, dt, _ in out if dt == VQ4_K and d[0] % 256]
    if bad:
        raise SystemExit(f'surgical-q4k: K % 256 != 0: {bad}')
    return out
```

Equivalent explicit rule over all 71 source tensors (`rows x K`, i.e. `dims = (K, rows)`):

**Q8_0 — 9 tensors, 15,316,992 params (34 B/32 = 16,274,304 B = 15.52 MiB)**
| Source | GGUF names | Shape (rows,K) | K |
|---|---|---|---:|
| `mtp_fusion.eh_proj.weight` | `mtp.eh_proj.weight` | (2304,4608) | 4608 |
| `layers.{i}.self_attn.wr_du.weight` | `blk.{i}.attn_r.weight` x3 | (384,2304) | 2304 |
| `layers.{i}.self_attn.attn_sink_proj.weight` | `blk.{i}.attn_sink.weight` x3 | (24,2304) | 2304 |
| `hidden_correction.attention.r_in.weight` | `corr.attn_r_in.weight` | (384,4608) | 4608 |
| `hidden_correction.attention.block_gate.weight` | `corr.block_gate.weight` | (24,4608) | 4608 |

**Q4_K — 31 tensors, 304,939,008 params (144 B/256 = 171,528,192 B = 163.58 MiB)**
- Stage B, 24 tensors: per layer `wq_du`, `gate_attn`, `wk_dv`, `wv_dv`, `wo_ud`
  (`blk.{i}.attn_q/attn_gate/attn_k/attn_v/attn_output`, K = 2304/2304/2304/2304/3072)
  plus `mlp.gate_proj/up_proj/down_proj` (`blk.{i}.ffn_gate/ffn_up/ffn_down`,
  K = 2304/2304/8192), for `i = 0,1,2`.
- Stage C, 7 tensors: `hidden_correction.gate_proj/up_proj/down_proj`
  (`corr.gate_proj/up_proj/down_proj`, K = 4608/4608/2304) and
  `attention.q_in/o_proj/k_blk_proj/v_blk_proj`
  (`corr.attn_q_in/attn_o/attn_k_blk/attn_v_blk`, K = 4608/3072/4608/4608).
- Imatrix applies to these 31 whenever `--imatrix <npz>` supplies a key.
  Shape check `(K,)` stays as in `main():714-717`.

**F32 (unquantized bucket, `VF16` path available but not selected) — 31 tensors, 112,336 params**
- `mask_embedding` (2304); `mtp_fusion.enorm.weight`, `mtp_fusion.hnorm.weight`,
  `mtp_fusion.gate` (2304 each); `output_norm.weight`,
  `hidden_correction.hidden_norm/embed_norm.weight` (2304 each);
  per layer `attn_norm.weight`, `ffn_norm.weight` (2304 each, 6 total).
- All 12 scale/bias matrices: per layer `q_scale [24,128]`, `r_scale [24,16]`,
  `rel_logits_proj [16,1024]`, `intra_rel_bias [24,31]` (12); correction
  `q_scale [24,128]`, `r_scale [24,16]`, `rel_logits_proj [16,1024]`,
  `block_sink [24]`, `block_rel_bias [24,16]`, `block_gate_bias [24,16]` (6).
- F32 is deliberate: these 31 are <0.45 MiB total and stay byte-exact with the
  current converter. If owner prefers F16, change only these dtypes; `main():721-725`,
  `dequant_tensor()` and `FORMAT_TOL[VF16]` already support it.

**K % 256 audit (all 40 linears, including the 9 Q8_0):**

| K | Total linears | Q4_K subset | 256 divides? |
|---:|---:|---:|---|
| 2304 | 25 | 19 | yes (9 x 256) |
| 3072 | 4 | 4 | yes (12 x 256) |
| 4608 | 8 | 5 | yes (18 x 256) |
| 8192 | 3 | 3 | yes (32 x 256) |

**No tensor violates `K % 256 == 0`** — all 31 Q4_K tensors are legal for both
`mmv7.comp` FMT 3 and `mmv7_q5_q6_dot4.comp` FMT 3. Keep the `bad` check above in
`surgical_spec()` so any future shape drift is flagged by name before writing a file.

---

## 3. Verification, sizes and working set

### 3.1 Commands and gates

```
python engine/tools/todfly2kv_gguf.py --verify-quant
python engine/tools/todfly2kv_gguf.py <ckpt-dir> dfly2kv_surgical_q4k.gguf \
    --recipe surgical-q4k [--imatrix dfly2kv.imatrix.npz] --verify-quant --check
```
- `--verify-quant`: add cases `('q4_k', VQ4_K, 512, False)` and
  `('q4_k+im', VQ4_K, 512, True)` to `quant_selftest():648-649`; gate is
  `SELFTEST_GATE['q4_k'] = 4e-2` block-relative RMSE (`BLOCK[VQ4_K][0] = 256`),
  with finite dequant, rel-L2 and SNR reported. Existing `label.split('+')[0]`
  handles the `+im` case.
- `--check`: unchanged pipeline (`todfly2kv_gguf.py:545-638`): source/config/inventory
  SHA256, 71 names/shapes, 320,368,336 params, all metadata keys, GGUF dims/dtypes,
  64-byte offsets, then per-tensor dequant relative L2 against BF16 source. Q4_K gate =
  `FORMAT_TOL[VQ4_K] = 8.5e-2` (copied from `todflash2_gguf.py:762-763`, its measured
  floor on this engine). Keep `--tol` as override. Print `Q4_K` in the per-format summary.
- `engine/tools/dfly2kv_ref.py` and GPU oracle gates from
  `spec_dfly2_kv_integration.md` §6 remain the downstream acceptance; do not relax them.

### 3.2 Expected size arithmetic (validated against the shipped 205.5 MiB IQ4_NL recipe)

Header = 24 + metadata 1,390 + tensor infos 4,258 = 5,672 B, padded to **5,696 B**
(31 metadata keys, 71 tensors, 64-byte alignment). Each tensor body is 64-byte padded.

| Recipe | Body | File bytes | MiB |
|---|---|---:|---:|
| Current high (Q8_0 mtp+corr, rest IQ4_NL, F32 small) | 215,448,384 B | 215,454,080 | **205.47** (matches KB 205.5 MiB) |
| All IQ4_NL + F32 small | 180,593,472 B | 180,599,168 | 172.23 |
| **surgical-q4k + F32 small** | 188,251,968 B | **188,257,664** | **179.54** (188.26 MB) |
| surgical-q4k + F16 small | 188,027,328 B | 188,033,024 | 179.32 |

Component bytes for surgical-q4k: Q8_0 16,274,304 B; Q4_K 171,528,192 B; F32 small
449,344 B; alignment padding 128 B. Acceptable `--check` size assertion:
`188_000_000 <= size <= 189_000_000` (or exact `188_257_664` with F32 small).

### 3.3 Stage-C working set (Stage C = hidden_correction, 7 sequential slots)

Correction linears only (9 tensors, 59,092,992 params):
- current all-Q8_0 recipe: 62,799,872 B = **59.88 MiB**;
- surgical-q4k (7 Q4_K + `r_in`/`block_gate` Q8_0): 34,179,840 B = **32.60 MiB**;
- plus the six F32 correction scale/bias tensors (82,528 B) = 34,262,368 B = **32.68 MiB**.

That is the computed hot weight working set per correction slot; the 7 slots reuse the
same tensors, so it does not multiply by 7. Non-weight scratch for correction
(`inputs/q/r/blk_k/v`, spec §4.3) is ~1.5 MiB on top. Stage B size is unchanged:
IQ4_NL (18 B/32) and Q4_K (144 B/256) are both 0.5625 B/param, so the 24 backbone
linears stay at 139,345,920 B = 132.91 MiB. Net file saving of ~25.94 MiB is Stage C
(-27.28 MiB) offset by the 6 narrow Stage-B wr_du/sink swaps (+1.34 MiB).

---

## 4. Engine patch for a Q4_K draft LM head

`engine/src/engine.rs:6405-6407`. `head.fmt == 3` currently falls through the `d4`
gate, so a Q4_K head loses dot4 even though `mmv7_q5_q6_dot4.comp` already implements
FMT 3 and `model::fmt_of(Q4_K) = 3`. Functional two-line block (line 6407 split into
two; lines 6405-6406 unchanged):

```rust
                    let d4 = !self.emu && (1..=8).contains(&nout) && !kh.pf() && !pf_fam("dense")
                        && (head.fmt == 2 && mmv7_q8_dot4() && head.k() % 32 == 0
                            || head.fmt == 3 && mmv7_q4_dot4() && head.k() % 256 == 0
                            || matches!(head.fmt, 4 | 5) && mmv7_q56_dot4() && head.k() % 256 == 0);
```
`mmv7_q4_dot4()` (`engine.rs:787-793`) defaults on with `mmv7_q56_dot4()` and can be
disabled with `CHERRY_MMV7_Q4_DOT4=0`. The pipe selector at `engine.rs:6412-6416`
needs **no change**: fmt 2 goes to `mmv7_q8_dot4`, everything else goes to
`mmv7_q5_q6_dot4` with `head.fmt` as specialization constant 8, i.e. 3 for Q4_K.
Update the comment at `engine.rs:6400-6401` to mention `Q4_K (fmt 3) -> FMT = 3`
(documentation only, not required for correctness). The `x_quant` and `g4 = head.k()/32`
setup at `engine.rs:6409-6411` already satisfy the FMT 3 requirement `K % 256 == 0`.
