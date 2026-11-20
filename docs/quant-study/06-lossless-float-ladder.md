# Lossless BF16 / FP16 packing: the tested ladder

2026-11-16. Every technique below was implemented (encoder, CPU decoder, GPU decoder), run on five real data sets
(1.55 billion values), and **verified bit-exact on CPU and GPU against the original bytes**. Only the techniques that
earned a place are on the ladder; what was tested and dropped is listed at the end with the reason.

Background (why the exponent is the only compressible field, why every row of weights looks alike):
[05-bf16-lossless-packing.md](05-bf16-lossless-packing.md). Raw logs, worked example and data-set manifests:
[06-results/](06-results/). Tool: `bespoke-infer/tools/bf16pack/`.

## The ladder at a glance

Size in % of the original 16-bit tensor; GPU = decode into VRAM on VENE's RTX 3090 (output GB/s; a plain copy does
419–422); CPU = one i5-12400F core, scalar code (memcpy does 20.5–22 GB/s).

| Rung | What it is | BF16 weights / tables | Genuine FP16 | GPU decode | CPU decode / core | Random access |
|---|---|---|---|---|---|---|
| — | **floor** (entropy, no access cost) | 65.5–66.0 % | 84.3 % | — | — | — |
| **R0** | **BF16-exact FP16 → BF16** (pre-step, FP16 only) | — | turns BF16-exact FP16 into BF16: T5-XXL 200M values, 100 % exact | conversion in the store, no measurable cost | 7–26 % slower than BF16 output | as the rung it feeds |
| **R1** | **pk4** — group base + 4-bit offsets (the pk12 format) | **75.8–76.1 %** | 94.1 % | 339–415 GB/s | **1.8–2.5 GB/s** | **any value, any row; no directory** |
| **R2** | **pf3z** — 3-bit window codes + escapes (ZipServ's layout) | **70.1–70.3 %** | 89.0 % | **411–468 GB/s** (faster than a copy) | 1.25–1.56 GB/s | per 10,240-value superblock (u32 directory) |
| **R3** | **huf** — per-tensor Huffman, 160-value groups, u16 group offsets | **66.9–67.3 %** | 85.6 % | 200–228 GB/s | 0.79–0.85 GB/s | any 160-value group |
| R3p | **hufpg** — R3 in fixed-size pages, no in-memory index (embedding-like tables only) | 67.1 % (n-gram) | — | not built | 0.52 GB/s | any row, one page read, no RAM index |

How the rungs relate: each step down saves ~5–6 points of size and costs decode simplicity. R1 → R2: −5.8 points,
GPU as fast or faster, CPU ~40 % slower, random access coarser. R2 → R3: −3 points, GPU ~2× slower, CPU ~2× slower.
R3 sits 1.2–1.5 points above the floor; the rest of the gap is the price of random access (the group offsets cost
0.106 bits per value).

## Data sets (all real, extracted by `extract.py`)

| Name | Type | Values | Contents |
|---|---|---|---|
| tower | BF16 | 444M | Qwen3.8 vision tower (Strata's mmproj GGUF): 27 ViT blocks + merger, 110 tensors |
| llm | BF16 | 380M | Qwen3.8 Flash Next BF16 checkpoint: layers 3–6 dense (attention, GDN, HC, shared expert, router), 60M of embed_tokens, 60M of lm_head, 100M of routed experts |
| ngram | BF16 | 128M | the PLE n-gram table: 4 × 200k rows of 160 spread over the 102 GB file |
| sam_fp16 | FP16 (genuine 10-bit mantissas) | 200M | SAM 3.1 multiplex checkpoint, 51 tensors |
| t5_fp16 | FP16 (BF16-exact) | 200M | T5-XXL text encoder (`t5xxl_fp16`), 9 tensors |

Per-dataset results:

| Rung | tower | llm | ngram | t5_fp16 (via R0) | sam_fp16 |
|---|---|---|---|---|---|
| floor | 65.9 % | 66.0 % | 65.5 % | 65.8 % | 84.3 % |
| R1 pk4 | 76.1 % · 380 · 2.49 | 75.9 % · 389 · 2.31 | 75.8 % · 415 · 2.50 | 75.8 % · 406 · 1.84 | 94.1 % · 339 · 1.95 |
| R2 pf3z | 70.3 % · 452 · 1.48 | 70.3 % · 462 · 1.48 | 70.1 % · 466 · 1.56 | 70.3 % · 468 · 1.25 | 89.0 % · 411 · 1.31 |
| R3 huf | 67.2 % · 209 · 0.85 | 67.3 % · 214 · 0.85 | 66.9 % · 228 · 0.85 | 67.1 % · 216 · 0.79 | 85.6 % · 200 · 0.83 |
| R3p hufpg | 69.9 % | 70.3 % | **67.1 %** | 69.4 % | 87.5 % |

(size · GPU GB/s · CPU GB/s per core). T5 without R0 (packed as FP16): pf3z 89.0 %, huf 85.8 % — R0 is worth ~19
points on BF16-exact FP16.

## The rungs in detail

Common to all: each value is split into its exponent field (8 bits BF16, 5 bits FP16) and its sign+mantissa field
(8 bits BF16, 11 bits FP16). **The sign+mantissa field is stored verbatim** (it carries 1 + 6.93 of its 8 bits —
incompressible), as one byte per value for BF16, so a value's sign+mantissa is always at a fixed address. Only the
exponent is coded. Worked example on 8 real values of the vision tower (`ffn_down`, block 0, group 100):
[06-results/example-tower-ffn_down.txt](06-results/example-tower-ffn_down.txt).

### R0 · BF16-exact FP16 → BF16 (FP16 inputs only)

- **Format:** if every FP16 value converts to BF16 and back to the same bits, store the BF16 bits instead and apply any
  rung below. The decoder converts back (one hardware conversion per value).
- **Test:** exact round trip per value, **not** "low 3 mantissa bits are zero": FP16 subnormals with nonzero low bits
  can still be BF16-exact (T5: the low-bit test said 99.9988 %, the round trip 100 %).
- **Where it applies:** FP16 files converted from BF16 checkpoints — T5-XXL here, and our own EXL3 checkpoint's
  hyper-connection weights (quant-study 03, all 659M values exact). Genuine FP16 (SAM 3.1: 12.6 % of values have zero
  low bits, as random) does not qualify.
- **Measured:** T5 → 75.8 / 70.3 / 67.1 % on R1 / R2 / R3 instead of 94.1 / 89.0 / 85.8 % as FP16. GPU decode speed
  unchanged (406 / 468 / 216 GB/s); CPU 7–26 % slower (the conversion).
- **Trade-off:** none worth naming when the test passes; the encoder must check every value.

### R1 · pk4 (group base + 4-bit offsets; the pk12 format generalized)

- **Format:** per group of 160 values: one byte = the group's smallest exponent; per value a 4-bit offset from it.
  A group whose exponents span more than 15 steps is an **exception group**: a flag bit, and its exponents stored raw
  in a side array found through a rank directory (one u32 per 64 groups + popcount). 12.05 bits per BF16 value plus
  exceptions.
- **Decode:** `e = base[g] + offset` — one add; then `bf16 = sign<<15 | e<<7 | mantissa`.
- **Measured:** BF16 75.8–76.1 % (exception groups 0.8–1.4 %), FP16 94.1 %; GPU 339–415 GB/s; CPU 1.8–2.5 GB/s per
  core — the fastest CPU rung.
- **Random access:** any single value (its offset is at `index × 4` bits, its group's base at `index / 160`); no
  directory beyond the exception rank table.
- **Use when:** per-row or per-value access without any directory (CPU reading rows of a table — the n-gram table
  today, 78 GB); an operand decoded inside a GEMV/GEMM where every value must decode independently; the simplest
  correct implementation matters.
- **Do not:** pick it for bulk GPU streams — R2 is smaller and at least as fast there.

### R2 · pf3z (3-bit window codes with escapes; ZipServ's layout)

- **Format:** per tensor, the 7 consecutive exponents that cover the most values (96–97 % of values on weights).
  Per value a 3-bit code: 1–7 = the exponent's position in the window, 0 = escape; escaped exponents (~3 % of values)
  are appended as bytes to an escape list in value order. A u32 per superblock of 64 groups (10,240 values) points
  into the escape list. 11 bits per BF16 value + 8 per escape.
- **Decode:** `e = window + code − 1`, or the next escape byte; a block counts the escapes before each 8-value chunk
  (ballot + popcount + block scan) to find its escape index.
- **Measured:** BF16 70.1–70.3 % (escapes 2.6–3.1 %), FP16 89.0 %; GPU **411–468 GB/s — faster than copying the raw
  tensor** (it reads ~30 % fewer bytes and the decode is free); CPU 1.25–1.56 GB/s per core.
- **Random access:** a superblock (10,240 values). Row-level access would need a per-group escape count (u8 per
  group, +0.05 bits per value) — designed, not built.
- **Use when:** bulk GPU decode of weights (load-time decompression, weight streams, a decode fused into a GEMM — ZipServ
  reports 1.31× over cuBLAS on an RTX 4090 in decode with this layout, arXiv 2603.17435); the best size/speed point on
  the GPU.
- **Do not:** use it for per-row CPU reads (the escape scan makes rows depend on their superblock).

### R3 · huf (per-tensor canonical Huffman, 160-value groups)

- **Format:** per tensor a canonical Huffman code on the exponent, length-limited to 12 bits (package-merge), so one
  4096-entry table decodes any code: `(symbol, length) = T[next 12 bits]`. The exponent codes of each 160-value group
  are contiguous; a u32 bit base per 32 groups + a u16 offset per group locate any group (0.106 bits per value,
  included in the sizes). The code itself is 0.03–0.04 bits above the per-tensor exponent entropy.
- **Decode:** serial within a group: peek 12 bits → table → shift. GPU: one thread per group (table in shared memory),
  then coalesced writes of the 128 groups a block decoded.
- **Measured:** BF16 66.9–67.3 %, FP16 85.6 %; GPU 200–228 GB/s; CPU 0.79–0.85 GB/s per core.
- **Random access:** any 160-value group.
- **Use when:** bytes matter more than decode speed: storage, network or disk transfer, archives, checkpoints,
  prompt-cache spill files, PCIe-bound uploads (200 GB/s of GPU decode is ~8× PCIe 4.0 x16, so a 33 % smaller upload
  wins whenever the copy is on the critical path).
- **Do not:** use it where the decode is on a GPU hot path that R2 can serve at twice the speed for 3 points more.

### R3p · hufpg (R3 in fixed-size pages; embedding-like tables only)

- **Format:** pages of 64 groups with a fixed byte budget (chosen at the best percentile); each page holds 64 u16
  offsets and its groups' codes; a page over budget is spilled (flag bit, exponents raw in a side store). A page's
  address is `page × budget` — **no index in memory**.
- **Measured:** n-gram table **67.1 %** (0.056 % of pages spill) — 0.2 points above R3 with no RAM index. On weights it
  loses (69.4–70.3 %: their rows differ systematically in coded length, so ~2 % of pages spill) — there R2 is better.
- **Use when:** a huge random-access table on disk whose index would not fit in memory (the n-gram table: R3's
  per-group index would be 640 MB of RAM; the owner's rule allows ≤ 500 MiB in memory for the whole table). Against
  pk12 today (75.5 %): 102 GB × 67.1 % ≈ 69 GB instead of 78 GB on disk.
- **Built:** encoder + CPU decoder (verified); no GPU decoder (the table is read on the CPU).

## Tested and dropped

| Technique | Result | Why dropped |
|---|---|---|
| fixw — group base + per-tensor fixed width, no exceptions (the hcpk13 idea) | 82.8–84.8 % BF16 (width 5–7: one zero or subnormal widens a whole tensor), GPU 384–415 GB/s | dominated by R1: larger at the same speed; exceptions cost nothing measurable |
| pal4 — per-tensor 16-exponent palette, 4-bit index, rows with a miss raw (Unweight's palette) | 75.6–75.7 % BF16, GPU 359–391 GB/s | same size as R1, slower (table lookup) |
| pf3r — R2 with a per-group base (row max) and 4-bit escape nibbles | 69.8–70.1 % BF16, GPU 354–403 GB/s, CPU 1.36–1.46 | 0.2–0.4 points smaller than R2 but 13–22 % slower on the GPU, plus group bases and exception groups |
| rANS — 32 interleaved states per 16,384-value tile, per-tensor 12-bit tables | 66.3–66.7 % at 16k tiles; CPU 0.54–0.60 GB/s | at equal access granularity Huffman is smaller: exponent bits per value tower 2.654 (huf + a 16k-tile index) vs 2.666 (rANS incl. tile states); at 160-value granularity the 32 states alone would cost 6.4 bits per value; slower to decode |
| pair — Huffman over adjacent exponent pairs (NeuralZip's idea) | ideal (unbounded code length, no table cost) 0.02–0.03 bits per value below R3's code | at most 0.2 points, before its larger tables — not worth a format |
| conditioning the mantissa on the exponent, the exponent on its column / neighbour | ≤ 0.05 bits per value (05 §6) | not worth a table |

## Caveats

- **CPU numbers are scalar, single-core.** SIMD would raise R1 and R2 several-fold (fixed-position fields); R3's
  serial decode would not gain much. The order between rungs is the point; absolute CPU numbers are a floor.
- **GPU numbers are standalone decode kernels writing BF16 / FP16 to VRAM**, tuned to near bandwidth for R1 / R2
  (8-value chunks, 16-byte stores), not fused into a GEMM. R3's kernel is a straightforward thread-per-group design;
  DFloat11-style per-thread bit offsets could raise it (not tried).
- **The 3090 runs power-capped** (280 W); the copy reference was measured in the same runs.
- The patch path for *almost* BF16-exact FP16 (index + value per non-exact value) exists in the tool but no data set
  needed it; it is not claimed as tested.

## Reproduce

```bash
# data sets (VENE; read-only on the sources)
python3 bespoke-infer/tools/bf16pack/extract.py tower gguf 1e12 /mnt/chonker/projects/Strata-data/mmproj/mmproj-Qwen3.8-Flash-Next-BF16.gguf
python3 bespoke-infer/tools/bf16pack/extract.py ngram rows /mnt/barbara/bespoke/models/flash-next-ngram-bf16/ngram-bf16.bin 160 4 200000
python3 bespoke-infer/tools/bf16pack/extract.py sam_fp16 safetensors fp16 2e8 /mnt/barbara/imgmodels/checkpoints/sam3.1_multiplex_fp16.safetensors
python3 bespoke-infer/tools/bf16pack/extract.py t5_fp16 safetensors fp16 2e8 /mnt/barbara/imgmodels/text_encoders/t5xxl_fp16.safetensors
# llm: layers 3-6 dense tensors (1.6e8), embed_tokens (6e7), lm_head (6e7), layer-3 experts (1e8) of the BF16
# checkpoint, concatenated in that order — exact tensor list in docs/quant-study/06-results/dataset-llm.json

# build and run (GPU work under the lock)
nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler "-O3 -march=native" bespoke-infer/tools/bf16pack/bf16pack.cu -o bf16pack
flock /mnt/barbara/bespoke/gpu.lock ./bf16pack tower            # all formats; or: ./bf16pack tower pk4 pf3z huf
python3 bespoke-infer/tools/bf16pack/example.py tower 3 100     # the worked example
```

Each run prints, per format: bits per value, % of the original, CPU and GPU decode GB/s, `cpu+gpu` when both decodes
matched the original bit for bit, the size breakdown, and notes.

## Addendum: R3p on disk, 4 KiB-aligned (for the n-gram table, WORKPLAN L1)

The R3p pages above are 3,504 bytes and hold only exponent codes; on disk, a row read must stay inside one 4 KiB
block and bring its sign+mantissa bytes with it (the table is read at the drive's IOPS limit, cuda L-160). Measured
on the same n-gram sample (`ng4k.py`): pages of R rows in 4,096 aligned bytes, each row = u16 offset + 160
sign+mantissa bytes + its exponent codes (mean 214.2 B):

| Rows per 4 KiB page | Bytes per row | Pages spilled | Size vs BF16 | Full table |
|---|---|---|---|---|
| 16 | 256.0 | 0.012 % | 80.0 % | 81.9 GB |
| 18 | 227.6 | 0.011 % | 71.1 % | 72.8 GB |
| **19** | **215.6** | **0.178 %** | **67.5 %** | **69.1 GB** |
| pk12 today (unaligned) | 241 | — | 75.3 % | 78 GB |

19 rows per page: every row is one aligned 4 KiB read (pk12 rows straddle two blocks ~6 % of the time).
