# SD4 · The KV window in VRAM as q8 records (decode at depth; ~400 MiB VRAM)

**Measured.** T4 window at 32k: kv_copy_q8 219 µs vs Strata copy_kernel 126; kv_resolve 148 vs resolve 135. VRAM window
832 MiB (13 streamed layers × 32,768 cells × 2 KiB fp16 K+V).

**Strata (source).** `--kv int8`: VRAM pages hold the int8 records; kv_stream.cu `copy_kernel` (168): one block per
missed block, its runs copied 16 B per thread from the host copy; attention reads int8 (attn_chunk, prompt_attn_i8v3).

**Ours (source).** flashnext.cu header (16-19): with `g_kvq8` every K / V write stores x' = fp16_rn(code · scale) in
VRAM ("attention kernels unchanged") and the host copy holds records [nkv·hd codes][nkv·hd/64 fp16 scales]
(`kvq_rec`, 528 B per cell per K or V vs 1,024 fp16). Writers: the decode append (flashnext.cu ~476-510: quantize, then
x' to the VRAM slot, the record to the host copy), prefill `kv_publish` (7028: staging → slot, fp16 pages), MTP layer
(its pool, P2). Readers: `attn_partial_gqa3(_r)` (`kv8()` loads, flashnext.cu 100 / ~2680: fp16), `attn_partial_v2`,
attn_merge, the MTP draft attention, prefill `attn_q8` (already reads q8 records from the staging copy). Copy:
`kv_copy_q8` (bytes from mapped host + dequant to fp16).

**Port.**
1. Slot format: a page = KVP (4) cells of records (K and V arrays, 528 B per cell each) — `kcache / vcache` become `u8`
   with `kvq_rec` stride; allocation in `KvStream` / the layer's pool sizing (flashnext.rs ~1600-1700, `kv_cell`).
2. Writers: the decode append stores the record (codes + scale) into the slot instead of x'; `kv_publish` copies records
   (the prefill staging copy holds records already for attn_q8 — check its layout matches; else publish from x' by
   re-quantising is NOT allowed: it must be the same codes).
3. `kv_copy_q8` → raw uint4 copy of records (Strata's copy_kernel).
4. Readers: a `kv8q()` load — 8 codes (8 B) + the group's scale → 8 floats = float(fp16_rn(code · float(scale))): the
   exact x' the fp16 path stored, so attention outputs are bit-identical. attn_partial_gqa3 K and V loads, v2, the MTP
   attention, the QSA paths that touch K (none: indexer keys are separate).
5. VRAM: 832 → ~430 MiB; the freed ~400 MiB to the expert cache (+~190 slots) unless SD2d claims it.

**Toggle.** BESPOKE_KV_VRAM_Q8=0 (fp16 window). Load-time only (layouts differ): served A/B ×2 seeds.

**Gate.** Bit-identical decode (dbench 384/384 at a 32k prompt — the deep32k case — and the 8k one); prefill pfab
identical; served dec32k A/B; [kv] counters unchanged.
