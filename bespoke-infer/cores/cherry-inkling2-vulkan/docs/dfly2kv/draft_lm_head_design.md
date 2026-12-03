# Exact spec — Phase 2B `draft_lm_head` (hot-vocab `Q4_K` shortlist)

Read-only design (2026-12-02). No repo file edited, no GPU binary run. Paths under `engine/`
are relative to `bespoke-infer/cores/cherry-inkling2-vulkan/`.

Source of truth inspected:
- Target header (GGUF v3, CPU struct reader): `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`
  — 744 tensors, 63 metadata keys, `inkling2_loop.vocab_size = 201024`,
  `vocab_size_unpadded = 200058`. `output.weight` has dims `(2304, 201024)`, **type 13 = Q5_K**,
  offset 0, 318,422,016 B, row bytes 1584. `token_embd.weight` is type 12 = Q4_K.
- `engine/tools/todflash2_gguf.py:582-610,613-659,674-739` — verified Q5_K/Q6_K dequant and Q4_K
  encode/decode codecs (reuse verbatim).
- `engine/src/model.rs:106-123` (`Q4_K -> fmt 3`, `Q5_K -> 4`, `Q6_K -> 5`),
  `engine/src/engine.rs:2746-2805` (`mmv_l_q4`, fmt 3 already gated), `engine.rs:6397-6489`
  (head GEMV + fused softcap + topk), `engine.rs:790-791` (`mmv7_q4_dot4()`),
  `engine/src/dspark.rs:786-889` (`new_dfly2kv`), `dspark.rs:1256-1500` (`record_dfly2kv`),
  `dspark.rs:914-929` (`sampled_pairs`), `dspark.rs:1229-1247` (descriptor table),
  `engine/shaders/topk.comp:71-113`, `engine/shaders/dfly2kv_sample.comp:21-63`,
  `engine/shaders/dfly2kv_corr.comp:76-110`.
- Token evidence: `/mnt/dura/models/inkling2/hf/tokenizer.json` (`model.vocab` 199,998 entries,
  ids 0..199997 contiguous = BPE rank; 60 added tokens, ids 199998..200057 contiguous),
  six u32-LE dumps under `/mnt/dura/models/inkling2/{ref,g2}/` (442,958 occurrences,
  2,593 unique ids, all < 199998).

## 0. Ground-truth correction: the head is Q5_K, not Q6_K

The task text says "dequant `Q6_K`"; the actual `output.weight` in the named mainline GGUF is
**Q5_K (type 13)**. `plan-fast-lm-head.md:4` and `audit_q5k_mmq.md:19` independently confirm it.
Do not hard-code type 14. The offline tool dispatches on the tensor's GGUF type:

| Source type | Block bytes | Row bytes (K=2304) | Dequant source |
|---|---:|---:|---|
| 13 = Q5_K (this file) | 176 | 1584 | `todflash2_gguf.py:696-717` `dequant_q5_k` |
| 14 = Q6_K (other bundles) | 210 | 1890 | `todflash2_gguf.py:720-739` `dequant_q6_k` |
| 12 = Q4_K (target = Q4_K recipe) | 144 | 1296 | `dequant_q4_k`, no re-quant needed |
| **output: 12 = Q4_K** | **144** | **1296** | `todflash2_gguf.py:559-579` `quant_q4_k` |

Every dequant file keeps GGUF dims fastest-first: row `id` starts at
`tensor_offset + id * row_bytes`, columns are the 2304 embedding dims; 2304 = 9 × 256, so
`K % 256 == 0` for both dot4 FMT 3 and the Q4_K codec.

---

## 1. Offline tool: `engine/tools/make_draft_lm_head.py`

Invocation (CPU-only, no GPU binary):

```
python engine/tools/make_draft_lm_head.py \
  /mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf \
  /mnt/dura/models/inkling2/hf/tokenizer.json \
  /mnt/dura/models/inkling2/dfly2kv-draft-head-K32768.gguf \
  --k 32768 --corpus /mnt/dura/models/inkling2/ref/short.tokens \
             /mnt/dura/models/inkling2/ref/long.tokens \
             /mnt/dura/models/inkling2/ref/deep.tokens \
             /mnt/dura/models/inkling2/g2/deep32768.tokens \
             /mnt/dura/models/inkling2/g2/deep131072.tokens \
             /mnt/dura/models/inkling2/g2/deep250000.tokens \
  --check
# repeat with --k 65536 -> ...-K65536.gguf
```

### 1.1 GGUF reader / row-level dequant

1. Parse the v3 header with `struct` (the same 24-byte prefix, metadata, then tensor table as
   `todfly2kv_gguf.py::read_gguf`). Keep the file open; **never map or dequantize all 201,024
   rows**. `output.weight` type must be 12/13/14, dims must be `(2304, 201024)`, and the 64-byte
   data start is computed from `general.alignment` as in `read_gguf`.
2. Copy verbatim from `todflash2_gguf.py`: shared helpers `_rint`, `_f16_pairs`, `_chunks`,
   `_make_qkx2` (lines 122-168), `quant_q4_k` (559-579), `dequant_q4_k` (674-693),
   `dequant_q5_k` (696-717), `dequant_q6_k` (720-739), and the struct constants
   `BLOCK = {Q4_K: (256,144), Q5_K: (256,176), Q6_K: (256,210)}`. No imatrix: the head is
   requantized with the plain path (`_k_parts(...,15,-1.0,0.1,20)`).
3. `read_row(id)`: `f.seek(data_start + id*row_bytes)`, read exactly `row_bytes`, call the
   selected `DEC[type](raw, 1, 2304)` → `(2304,) f32`. Row index **is** the full target token id.

### 1.2 Exact top-K selection (BPE rank + measured frequency)

`tokenizer.json:model.vocab` maps token text → rank and, for this tokenizer, rank == token id
for all 199,998 BPE tokens (verified: id set == `range(199998)`). Added tokens occupy ids
199,998..200,057 in `added_tokens` order. Define:

- `rank[id] = id` for `0 <= id < 199998`; `rank[id] = 199998 + position_in_added_tokens`
  for added tokens. Lower rank = earlier BPE merge = more common in training text.
- `count[id]` = occurrences summed over all `--corpus` u32-LE token dumps
  (`np.fromfile(..., dtype='<u4')`; assert every id < 201024).
- Exclusion list: ids whose added-token text matches `<|unused|>` or `<|unused_NNNNNN|>`
  (the 58 padding/unused added tokens), plus any id >= 200058. Keep
  `<|endoftext|>` (199999) and the `<|message_*|>` / `<|content_*|>` / `<|end_message|>`
  control tokens (200000..200010).
- Selection key, lexicographic: **`(count[id] > 0, -count[id], rank[id], id)`** — first every
  token observed in the corpus, ordered by descending corpus count then BPE rank; then fill the
  remaining slots with unobserved BPE tokens in ascending rank. This makes both signals
  load-bearing and deterministic; no RNG.
- Final `vocab_map` is the selected ids **sorted ascending by full token id**, length `K`.
  Assert `len(set(vocab_map)) == K`, `max(vocab_map) < 200058`, `min(vocab_map) >= 0`.
  With the six dumps above, 2,593 ids are observed; the rest are BPE-rank fill.

### 1.3 Output GGUF (two tensors, no new metadata keys)

`dflash.variant = draft_lm_head`, `general.alignment = 64`, GGUF v3, 64-byte-aligned bodies:

| Tensor | GGUF dims (fastest-first) | GGUF type | Bytes (32K) |
|---|---|---|---:|
| `draft_lm_head.weight` | `(2304, K)` | 12 (Q4_K) | 42,467,328 |
| `draft_lm_head.vocab_map` | `(K,)` | 0 (F32) holding raw `u32` LE words | 131,072 |

`vocab_map` is stored as F32 so the loader's `fmt_of()` needs no UINT32 branch; the engine reads
the words with `U32()`/bit-cast, never as floats. No metadata key is added: `K` is derived from
`draft_lm_head.weight.dims[1]`, so `dfly2kv_tensor_spec()`/`metadata()` and the existing
`--check` metadata assertion stay unchanged.

Merge into the sealable drafter bundle by extending `todfly2kv_gguf.py` with
`--draft-head <path>`: read the two tensors from the head GGUF and append them to the 71-tensor
`out` dict before writing. The surgical-Q4K bundle from Task 1 remains byte-identical when the
flag is absent (71 tensors, 188,257,728 B). With the flag the output has 73 tensors.

### 1.4 `--check` gates (all CPU-only)

- Header: magic/version, tensor count 2 (71+2 after merge), dims/types above, offsets % 64 == 0.
- For each selected id: dequant the source row (Q5_K/Q6_K), requant Q4_K, dequant again;
  report block-relative RMSE (`rel_rmse_block(..., 256)`), relative L2 and SNR dB. **Gate:**
  block-RMSE <= 5%, SNR >= 20 dB (the plain Q4_K selftest floor measured 3.13% / 22.9 dB;
  Q5_K→Q4_K double quantization must stay near it).
- `vocab_map` uniqueness/range/list-order checks from §1.2; print SHA256 of the head GGUF and
  record it in the bundle ledger (ground rule 1).
- Shortlist recall against the full `output.weight`: on the corpus dumps, fraction of positions
  whose target top-1 id is in `vocab_map` must be >= 99.9%; top-32 recall >= 99%. These are
  acceptance gates, not measurements — the GPU owner runs them.

---

## 2. Engine plumbing (exact edits)

### 2.1 `dspark.rs` — load and validate the two tensors

- `dfly2kv_validate_tensors()` (`:485-496`): accept `gguf.tensors.len() == 71 || == 73`. Keep all
  71 existing per-name checks. When 73, additionally require exactly the two new names and:
  `draft_lm_head.weight` dims `(2304, K)`, `fmt_of(info.ty) == 3`, `info.ty == 12`,
  `row_bytes == K/256*144`; `draft_lm_head.vocab_map` dims `(K,)`, type 0, byte length `4K`.
  Assert `K in (32768, 65536)`, `K % 256 == 0`, `K <= hp.vocab`.
- `new_dfly2kv()` (`:786-889`): the generic `names -> plan -> w` loop already uploads every GGUF
  tensor into `w`, so **no new Slice or `Draft` field is needed**. Host-validate the map once at
  load by reading `gguf.bytes("draft_lm_head.vocab_map")` as `u32` LE words: strictly increasing,
  unique, all `< hp.vocab_used`. Use `self.w("draft_lm_head.weight")` and
  `self.w("draft_lm_head.vocab_map").addr` at the dispatch site. Update the load log line
  (`:874`) to print `K` and head MiB.

### 2.2 `engine.rs:6405-6407` — Q4_K (fmt 3) dot4 for the head GEMV

`head.fmt == 3` currently falls through the `d4` gate although `mmv7_q5_q6_dot4.comp` implements
FMT 3 and `fmt_of(Q4_K) = 3`. Split line 6407 into two; lines 6405-6406 unchanged:

```rust
                    let d4 = !self.emu && (1..=8).contains(&nout) && !kh.pf() && !pf_fam("dense")
                        && (head.fmt == 2 && mmv7_q8_dot4() && head.k() % 32 == 0
                            || head.fmt == 3 && mmv7_q4_dot4() && head.k() % 256 == 0
                            || matches!(head.fmt, 4 | 5) && mmv7_q56_dot4() && head.k() % 256 == 0);
```

- `mmv7_q4_dot4()` already exists (`engine.rs:790-791`), defaults ON with `mmv7_q56_dot4()`,
  opt-out `CHERRY_MMV7_Q4_DOT4=0`. No new toggle.
- Pipe selector `:6412-6416` needs **no change**: fmt 2 → `mmv7_q8_dot4`, everything else →
  `mmv7_q5_q6_dot4` with `head.fmt` as specialization word 9 (= 3 for Q4_K).
  `x_quant`/`g4 = head.k()/32` at `:6409-6411` are already legal (`K % 256 == 0`).
- DSpark's own GEMV goes through `mmv_l_q4` (`:2757-2762`), which **already** gates fmt 3;
  it additionally requires `t.rows() >= 512`, `!acc`, `n in 1..=8`, `!pf()` — all true for
  `K >= 32768`, `ko` (`DBLOCK = 8`), raw logits, no prefill. So the shortlist GEMV gets the same
  `mmv7_q5_q6_dot4` FMT = 3 path without a new kernel. The `6405-6407` fix is still mandatory:
  any Q4_K head dispatched through the fused-softcap head block (including an A/B bundle that
  swaps `output.weight` to the shortlist table) must not silently drop to the FP32 path.
- Update the comment at `:6399-6404` to mention `Q4_K (fmt 3) -> FMT = 3` (documentation only).

### 2.3 `dspark.rs:1446-1495` — head GEMV + exact top-K on the shortlist

Replace the `let vocab = ...` / per-slot head+topk block in `record_dfly2kv` as follows. Everything
before line 1446 and the correction GEMVs inside the loop are unchanged.

```rust
        let vocab = c.w.globals["output.weight"].rows(); // 201024: KEEP as logits row base
        let head = self.w("draft_lm_head.weight");        // Q4_K, rows = K
        let khead = head.rows();                          // 32768 or 65536
        let map = self.w("draft_lm_head.vocab_map").addr; // u32[K] stored in F32 words
        let pv = c.bufs.topk_p.addr;
        let pi = pv + (crate::engine::NOUT * crate::engine::TOPK_WGS as usize * TOPK * 4) as u64;
        let p0 = g.pipe("topk", &[0])?;
        let p1 = g.pipe("topk", &[1])?;
        for slot in 1..=w.min(DBLOCK - 1) {
            /* ... unchanged Stage-C slot computation ... */
            let row = slot - 1;
            let lrow = c.mb[0].logits_dev.addr + (row * vocab) as u64 * 4; // FULL stride
            let vrow = d.vals.addr + (row * TOPK) as u64 * 4;
            let crow = self.cand_dev.addr + (row * TOPK) as u64 * 4;
            ko.mmv(rec, head, hc, lrow, false)?; // RAW logits, fmt3 dot4, no double softcap
            let push0 = Push::new().p(lrow).p(pv).p(pi).p(0).p(0).p(self.otick.addr)
                .u(khead as u32).u(crate::engine::TOPK_WGS).u(khead as u32);
            rec.dispatch(g, &p0, &push0, (crate::engine::TOPK_WGS, 1, 1));
            let push1 = Push::new().p(0).p(pv).p(pi).p(vrow).p(crow).p(self.otick.addr)
                .u(0).u(crate::engine::TOPK_WGS);
            rec.dispatch(g, &p1, &push1, (1, 1, 1));
            // NEW: shortlist row index -> real target token id, IN PLACE, before sample.
            let mut map_spec = vec![0u32; 5];
            map_spec[4] = slot as u32;
            let pm = g.pipe("draft_lm_head_map", &map_spec)?;
            let pushm = Push::new().p(self.cand_dev.addr).p(map);
            rec.dispatch(g, &pm, &pushm, (1, 1, 1));
            /* ... unchanged dfly2kv_sample dispatch + copies ... */
        }
```

Red-team details that must not be "simplified":

1. **`let vocab` stays 201024 for `lrow`.** `logits_dev` rows are allocated at full target
   stride; only the *within-row* width is K. Using `khead` for the row base would overlap rows.
2. **`topk` stage 0 push: `vocab = K`, `stride = K`.** At `topk.comp:79-90`, `sl = ceil(K/64)`
   = 512 (32K) or 1024 (64K), and each thread scans 13×256 = 3328 entries, so every shortlist
   row is covered and no sentinel id can win a top-32 slot. Forgetting `stride = K` (leaving
   201024) makes stage 0 read 201k floats per row — past the 42 MiB table into the next row.
   This is the L-006 class of bug.
3. **No `topk.comp` code change is required.** Do not add a `vocab_map` push/spec constant to
   `topk.comp`: that would change the push layout at *every* call site
   (`engine.rs:6485-6488`, `dspark.rs:1192-1196,1483-1487,1584-1589`). A dedicated map shader
   keeps all existing CBs valid. Optionally amend the `topk.comp:23` comment to state that
   `stride` may be a shortlist stride when `vocab = K`.
4. **Do not double-apply the softcap.** The target head fuses `30*tanh(x/30)` into its epilogue;
   `dfly2kv_sample.comp:29` applies the cap again. The shortlist GEMV must use `acc = false`
   (raw logits, as at `dspark.rs:1482`), so the single cap stays in the sampler. If a future
   variant uses the fused-cap head block (`engine.rs:6396-6437`), set its `acc` word to 0 for
   this dispatch.

### 2.4 New shader `engine/shaders/draft_lm_head_map.comp`

```glsl
#version 460
// Map one slot's 32 top-k shortlist row indices to real target token ids, in place, BEFORE
// dfly2kv_sample. topk.comp guarantees 0 <= j < K (no sentinel can win with vocab = K).
#include "common.glsl"
layout(local_size_x = 32) in;
layout(constant_id = 4) const uint SLOT = 1u;   // 1..7, same boot-stable spec as the sampler
layout(push_constant, scalar) uniform P {
    uint64_t cand;  // [8][32] u32, row = slot-1
    uint64_t map;   // u32[K] in F32 tensor words
} p;
void main() {
    uint c = gl_LocalInvocationID.x;
    uint i = (SLOT - 1u) * 32u + c;
    uint j = U32(p.cand + uint64_t(i) * 4ul).v[0];
    U32(p.cand + uint64_t(i) * 4ul).v[0] = U32(p.map + uint64_t(j) * 4ul).v[0];
}
```

Push = 16 B, grid `(1,1,1)`, 32 threads. No clamp: a bad `j` is a bug and must show up as a
mismatch in `--check`/selftest, not be hidden by a fallback. Register the pipe in the same place
as `g.pipe("dfly2kv_sample", ...)`; add 1 to the shader/selftest inventory (8/8 → 9/9 spv-val).

### 2.5 `dfly2kv_sample.comp` — audit, do not remap there

No code change is required, but these invariants are load-bearing and must be asserted in the
selftest:

- `:55-56` reads `cand[row*32 + idx]` — after §2.4 this is the **real target token id**, and
  `dids_dev[row*32]` receives it. Do **not** apply `vocab_map` here: that would remap twice.
- `:58-59` writes `out_q[row*32 + c]` aligned to the same (mapped) candidate order, so
  `sampled_pairs()` remains a valid (id, q) distribution.
- `:57` writes the **shortlist** index to `out_idx`; keep it. It is only a q-alignment index,
  never a token id.

### 2.6 Consumers that break if the remap moves after the sampler

- `dspark.rs:914-924` `sampled_pairs()` reads `cand_rb` (copied from `cand_dev` at `:1498`).
  Shortlist ids there would corrupt serve's target-logit acceptance test.
- `dfly2kv_corr.comp:80-81` Stage-C slot `s >= 2` reads
  `dids_dev[(SLOT-2)*32]` and indexes the Q4_K `token_embd` table (`row = tok*1296`). A
  shortlist index < K would silently embed the wrong token — exactly the double-norm/
  anchor-path failure the L-083/L-087 audits guard.
- `engine.rs:6500-6508` H2 handoff publishes greedy accept from `dids_dev`; also needs real ids.
- `dspark.rs:1229-1247` `write_dfly2kv_desc` points `A_DIDS` at `dids_dev`; no change.

---

## 3. VRAM and Infinity-Cache working set (RX 6900 XT, 128 MiB L3)

| Component | Bytes | MiB |
|---|---:|---:|
| Surgical Stage C: 7 Q4_K + `r_in`/`block_gate` Q8_0 (Task 1) | 34,179,840 | 32.60 |
| Surgical Stage C F32 scale/bias (6 tensors) | 82,528 | 0.079 |
| `draft_lm_head.weight` Q4_K, K = 32768 (1296 B/row) | 42,467,328 | 40.50 |
| `draft_lm_head.vocab_map` u32[32768] | 131,072 | 0.125 |
| **Total hot weights, 32K** | **76,860,768** | **73.30** |

Headroom: 134,217,728 − 76,860,768 = **57,356,960 B = 54.70 MiB** below the 128 MiB Infinity
Cache. Non-weight scratch for one correction slot (`inputs/q/r/blk_k/v`, ~1.5 MiB) and the 8×32
candidate planes (~2 KiB) fit comfortably. The task's "~75 MiB" is this number in decimal MB
(76.86 MB), not MiB; the binary figure is 73.30 MiB.

64K variant: head 84,934,656 B (81.00 MiB) + map 262,144 B (0.25 MiB) + Stage C
34,262,368 B = **119,459,168 B = 113.93 MiB**; only 14.07 MiB headroom — ship 32K first,
treat 64K as an A/B with cache-residency measurement, not a default.

For comparison, the full Q5_K head is 318,422,016 B = 303.67 MiB (9.94 % of the 3.2043 GB
step), far above L3; DRAM floor at 507 GB/s is 628 µs per GEMV vs **84 µs** for the 32K Q4_K
table, before any L3 reuse. The head bytes drop 1584 → 1296 per row and 201024 → 32768 rows.

---

## 4. Verification and ledger

1. CPU: `make_draft_lm_head.py --check` for both K; `--check` on the merged 73-tensor GGUF;
   `dfly2kv_ref.py` oracle with the shortlist head (golden logits/token match, NaN/Inf,
   randomized inputs) — no relaxation of `spec_dfly2_kv_integration.md` §6 gates.
2. GPU owner: `spv-val` all shaders (9/9), `cargo test` (58/58 + new Q4_K-head dot4 and
   remap cases), paired W=1..7 greedy/sampled acceptance A/B, `--bench` tokens/s interleaved
   ≥6 reps at the pinned power limit, `--verify-quant` SNR/RMSE log.
3. Record in `kernel-kb/` (one attempt file) and `engine/LOG.md` with measured bytes, cache
   residency, acceptance rate and tokens/s; if L3 residency or acceptance does not pay for the
   extra 40 MiB, delete the toggle per ground rule 4.
