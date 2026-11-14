# Host-side tables: n-gram (PLE) table packing (pk12) and the embedding table on the device

WORKPLAN: D.S.W0a (n-gram packing) and D.S.W0b (embedding pinned + GPU-mapped), both high priority.

## Part 1 — PLE n-gram table: lossless packing (pk12)

2026-11-14, forked session. Status: format + packer + reader written and tested; **engine hook not wired**; full
102 GB pass **not run** (needs a quiet window: no benchmark on VENE, see LOG L-113 — disk I/O slows decode).

## Measurements (shard 0, 400M values)

- 32 distinct exponents, exponent entropy 2.56 bits (Huffman ≈ 2.59) → entropy-coded lossless ≈ 10.6 bits per value
  (66 %).
- Exponent spread inside a 160-value row: median 9, p90 12, p99 15; 0.82 % of rows > 15. No zero/denormal exponents.
- Chosen: **fixed 241-byte rows (12 bits per value)**, exceptions raw in a side store. Measured on 2M real rows:
  **76.2 %** of the bf16 size including exceptions, encode ≈ 1.2 GB/s; every row bit-exact (encode-then-decode check
  inline + reader spot check of all exception rows). Projected full table: 102.4 GB → **~78 GB**.
  (Huffman would give ~66 GB / ~68 GB with an offset index, at the cost of variable-length rows and a table-walk decode.)

## Format (`bespoke-infer/crates/model/src/ngram_pack.rs`)

`ngram-pk12.bin`: 32-byte header (`BSPKNG12`, row count u64, row dim u32 = 160, row bytes u32 = 241) + rows. Row:
byte 0 = base exponent (row minimum; `0xFF` = exception), bytes 1..81 = 160 × 4-bit offsets, bytes 81..241 = 160 ×
(sign << 7 | mantissa). `ngram-pk12-exc.bin`: count u64, sorted ids u64, raw 320-byte rows. JSON / sparse-row files are
copied unchanged. Decode: `bits = sign << 15 | (base + off) << 7 | mant` — one add, one shift per value (CPU or GPU).

## Packer (`bespoke-infer/crates/model/src/bin/ngram_pack.rs`)

```bash
nice -n 19 ionice -c3 target/release/ngram_pack /mnt/barbara/bespoke/models/flash-next-ngram-bf16 /mnt/barbara/bespoke/models/flash-next-ngram-pk12
```

Streams the source in 20 MB chunks, drops source pages from the page cache after each chunk (`POSIX_FADV_DONTNEED`,
so the running engine's cached rows are not evicted wholesale), aborts on any decode mismatch, spot-checks through the
reader at the end. Needs ~78 GB free on the target filesystem. Run only in a quiet window (the reads compete with the
engine's n-gram reads on the same NVMe).

## Engine hook (to do — the other session is editing `NgramTable`, so this is left as a patch description)

`crates/model/src/flashnext.rs` `NgramTable`:
1. `open(dir)`: if `dir/ngram-pk12.bin` exists, open `PackedTable` (`packed: Option<PackedTable>`), else the bf16
   file as today. (`complete` ranges: treat the packed table as complete.)
2. One private reader `fn read_row(file_or_packed, id) -> Result<Vec<f32>>` used by `row`, the `prefetch` thread and
   `rows` (today each does `read_exact_at(id * 320)` + bf16 conversion inline; `prefetch` clones the `File`, so give
   `PackedTable` a cheap `try_clone`).
3. `warm`: reads `id * 241 + 32` (and the exception side store when byte 0 is `0xFF`).
4. Gate: identical f32 rows for a random sample of ids (both formats side by side), then kd.sh fingerprints identical
   and sampled `ks.sh` ms per token (expect equal or better: 24 % fewer bytes in the page cache for the same rows → more
   of the table resident → fewer NVMe reads, the cost L-113 measured at 1.0–1.5 ms per verify before batching).

## What it buys / does not

- Buys: ~24 GB less table → more of it stays in the page cache next to 48 GB of pinned experts and the KV host copy;
  smaller NVMe reads on misses. Lossless, exact.
- Does not: let the whole table be pinned + GPU-mapped (78 GB + 48 GB experts + ~16 GB KV host copy > 125 GB). For
  on-GPU n-gram gathers, combine with a pinned hot-row cache (n-gram frequency is heavily skewed) — next design step.

## Part 2 — embedding table pinned + GPU-mapped (W0b)

Today: every decode step, every verify row and every MTP draft reads the token's embedding row on the host
(`ck.row_f32("model.language_model.embed_tokens.weight", token)`: mmap'd bf16 → f32 on the CPU), writes it to a pinned
staging buffer, and the graph copies it in. The read itself is ~0.01 ms (L-113), but it ties token → embedding to the
host: no GPU-side chain of drafts or round can start from a device-side token id while this stays on the CPU.

Plan:
1. At load: allocate the table (248,320 × 2,560 bf16 ≈ 1.27 GB) with `cuMemHostAlloc(DEVICEMAP | PORTABLE)` and
   copy `embed_tokens.weight` in once (file mmaps cannot be relied on for `cuMemHostRegister`); device pointer via
   `cuMemHostGetDevicePointer` (UVA: same address). Cost: 1.27 GB of pinned host RAM, 0 VRAM. (Optional: pack it like
   the n-gram table — per 160-value block base + 4-bit offsets — only to save host RAM; not needed today.)
2. Kernel `emb_gather_bf16(table, ids, n, h, out)`: one block per id, `out[i] = bf16→f32(table[id·h + i])`
   (`__uint_as_float(bits << 16)`, exact). Reads 5 KB per token over PCIe (a few µs).
3. Replace the host copies: `step` (single row), `step_multi2` rows (`emb_m_host` fill), `mtp_run` / `mtp_body`
   (`emb_host`) and `mtp_kv_rows` — the token ids go to the device instead (8 bytes each, or already there once the
   draft chain is on the device). The hc-stream broadcast (`for st in 0..hc` copy) becomes part of the gather kernel.
4. Gate: kd.sh fingerprints identical (same f32 values by construction); ms per round neutral or better.

The n-gram rows are the remaining host dependency per token after this (96 GB table: not pinnable; W0a packing +
a pinned hot-row cache / async prefetch are the next steps there).
