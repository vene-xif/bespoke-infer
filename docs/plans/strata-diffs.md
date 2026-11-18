# Plan: close the remaining Strata differences (2026-11-18, after cuda L-186..L-190)

**Per-item implementation plans (source-driven, both engines read):** [SD0](sd/sd0-rebaseline.md) ·
[SD1](sd/sd1-miss-split.md) · [SD2](sd/sd2-drafts.md) · [SD3](sd/sd3-dense-gemm.md) · [SD4](sd/sd4-int8-kv-window.md) ·
[SD5](sd/sd5-moe-combine.md) · [SD6](sd/sd6-hc-projections.md) · [SD7](sd/sd7-first-pass-ngram.md) ·
[SD8](sd/sd8-qsa-scores.md). Where this overview and an item plan differ, the item plan wins (corrections from the
source read: L-167 was a faithful port of Strata's draft rule; SD6 is the HC projections, not the norms; SD4 can be
bit-identical; SD8's one-pass kernel already exists, ungated).

Source of the list: a code read of both engines (2026-11-18 evening) against the gate head-to-head (depth.sh, seeds
11 / 22 × 2): dec8k parity, dec32k +7.4 % (~2.5 ms per round at equal tokens / round), pf32k −14 %. Ordered by expected
impact; each estimate comes from the graph / node traces of L-189 / L-190 and is to be confirmed by its own A/B.

Rules for every item: copy Strata's whole mechanism from its source; prove a port matches Strata's source and config
before rejecting it (memory: strata-method-parity); decode A/Bs in-run (BESPOKE_AB) where the toggle can switch per
window, otherwise served interleaved ×2 seeds; prefill output byte-identical (sim/pfab.sh) or KL-gated; one LOG entry
per item.

## M0 · Re-baseline with Strata on the bf16 PLE table, direct reads (owner 2026-11-18) — first

Strata ran with `--ple-gguf` = the UD GGUF's IQ4_NL table (28.8 GB, page-cache resident on this 128 GB box): its n-gram
reads were RAM reads of a lossy table. Now: its bf16 table (`ple-bf16.gguf`, 102.4 GB, same tensor as ours) copied to
/mnt/barbara (the drive our Huffman pages are on) and `--ple-io direct` in parity/wrap/strata-ud3xxs.json and
strata-dtime-ud3xxs.json (backups *.bak-1118). Re-run the gate h2h (8k / 32k, decode + prefill) and the pf32k node
trace; every estimate below is re-checked against it. Expected: Strata's prefill loses its free n-gram reads (our
first-pass stall stops being a one-sided cost).

## 1 · Miss split between CPU and PCIe (decode, est. 1-1.5 ms per T3 / T4 window)

Strata (expert_source.cpp ~4915-5000): of a layer's `nmiss` missed experts in routing order, the last
`(nmiss · pcie_num) >> 8` (pcie_frac 0.35 → 0 PCIe for 1-2 misses, 1 for 3-5, 2 for 6+) are staged, the rest go to
the CPU pool uncapped; the PCIe groups run after the VRAM groups as a small striding grid (kPcieGroupRows). Ours: the
first 2 misses to the CPU, every further one staged (1.2 vs 0.6 PCIe experts per layer-window; staging 9.1 vs 5.7 ms
per T4 window). Our earlier port (BESPOKE_MOE_PIPE=strata) measured neutral served — never proven equal to the source.
- 1a. Line-by-line check of the port vs Strata: planner order and formula, uncapped CPU share, where the fetch sits on
  the stream, the PCIe group launch shape, the CPU rows copy (P1e overlaps). Fix any mismatch.
- 1b. In-run A/B of the two planners (an arm flag read by gq_uplan2 like BESPOKE_PCIE_FRAC_B, both pipes captured per
  arm), at 8k and 32k, plus the CPU tier's µs / expert per arm (BESPOKE_CPU_STATS) — the CPU side's DRAM contention is
  what decides it (L-174).
- 1c. If the split wins only at some miss counts: Strata's PcieModel (fit of CPU and GPU cost per layer, pick the m that
  minimises max) as the planner input.

## 2 · Drafts: the dropped draft and the per-draft cost (decode, est. 0.8-1.2 ms per window)

Strata (mtp.cpp MtpDrafter::draft): draft j is computed while draft j−1 had p >= min-p and every computed draft is
proposed; the host spin-waits (cpu_pause) on the mapped result after each step-graph launch and prefetches the PLE rows
meanwhile. Ours computes the same chain but drops the last draft when its own p < min-p (~0.6 per window, ~1.1-1.3 ms
each) and waits per draft with cuStreamSynchronize under BESPOKE_CUDA_SCHED=block (sleep + interrupt wake).
- 2a. Spin-wait on a mapped result word in the draft path (the pick / top-k written to mapped memory inside the draft
  graph, as P1a did for verify); the CPU-tier threads keep their cores (wait on the host CPU only).
- 2b. Strata's proposal rule on our sampled path (draft_topk, residual sampling unchanged): propose the last computed
  draft. The L-167 test ran the greedy draft() path with point-mass q — not this. In-run A/B (rule per window).
- 2c. Drafter weights: Strata's q8_0 projections (BESPOKE_GGUF_MTP, L-179) instead of the EXL3 trellis + rotations
  (~140 µs per draft) — re-measure in-run with 2a in place.
- 2d. The MTP layer's experts resident outside the cache (Strata: an 868 MiB drafter region). Needs VRAM: comes after 3.
- 2e. The accepted rows' MTP KV inside the next round's first draft graph (Strata's round graph over T rows) instead of
  loose launches at accept (spec_rollback → mtp_kv_rows).

## 3 · Prefill dense GEMMs (est. 0.55-0.85 s at pf32k)

Strata dequantizes the weight to f16 and runs cuBLAS on f16 activations its producers already wrote (gemm.cu; "Kernel2"
2.19 s). Ours: gg_hg7_256 + dense_gemm3h + gg_hg7bf (~2.96 s) plus f32 → f16 / bf16 conversion passes (~0.29 s).
- 3a. f16 producers (WORKPLAN B3): HC / mixer kernels and the GDN scan write the f16 copy; the GEMMs read it; the
  conversion passes go (~0.29 s). Byte-identical where the f16 values are the same ones the conversion made.
- 3b. Per-shape comparison of our hgemm against the roofline (125 TF f16 on this card) and against cuBLAS on the same
  shapes (a bench only — the engine stays from scratch); tune / rewrite the shapes that lose (B4).

## 4 · KV window in VRAM as int8 (decode at depth; est. 0.1-0.2 ms per window + ~400 MiB VRAM)

Strata keeps the 32k-cell VRAM window int8 (--kv int8) and its miss copy (kv_stream.cu copy_kernel) moves raw 16-byte
chunks. Ours keeps fp16 in VRAM (832 MiB) and kv_copy_q8 reads the host q8 records byte by byte and dequantizes
(219 vs 126 µs per T4 window). Port: int8 VRAM window + raw copies, attention / QSA kernels reading int8 (KL gate). The
freed ~400 MiB goes to expert slots (~190) or to item 2d.

## 5 · Prefill MoE combine (est. ~0.29 s at pf32k)

Strata reads 8,192-token chunks, keeps every row's f32 down output (~840 MB) and runs one moe_combine4 per layer-chunk
with the shared expert fused in (228 ms). Ours: 16k-token passes split into 8,192-row expert chunks, ~20 combines per
layer, each re-reading and re-writing the touched token outputs (gg_combine_tok4l, 517 ms). Options in order: (a) one
combine per layer over all chunks' outputs where VRAM allows (pass sized for it), shared expert fused; (b) Strata's
8,192-token chunk structure. Byte-identical (same additions in the same order) or KL.

## 6 · HC norm and GDN gated norm fusions (prefill, est. ~0.3 s)

Strata fuses the HC norm into its writes (gr_write_norm_rs, gr_mix_r: 1.06 s vs our hc_norm16_rows + hc_upmix2r
1.28 s) and the GDN gated RMSNorm into the chunked scan, writing f16 (our gdn_norm_rows 108 ms as its own pass). Port
both (B7, with 3a).

## 7 · The first prefill pass's n-gram gather (prefill, est. ≤ 0.5 s; re-assess after M0)

Our first pass waits ~0.5 s at the PLE layer (I/O depth 256; later passes hidden). After M0 Strata pays its own reads;
then compare its reader's handling of the first chunk (8,192 tokens, io_uring 256 deep) with ours and port the
difference (io_uring submission instead of 256 pread threads; issue the first chunk's rows at request arrival).

## 8 · QSA block scores (decode, est. ~0.04 ms per window)

qsa_score_r 222 vs block_scores_rows 184 µs per T4 window: compare kernels, port Strata's layout. Low priority.
