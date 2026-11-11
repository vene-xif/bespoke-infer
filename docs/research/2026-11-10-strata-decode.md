# How Strata's decode round works (read from source, 2026-11-10)

Source: VENE `/mnt/chonker/projects/strata` (commit ffa80d73): `src/core/expert_source.cpp`
(`expert_pool_dispatch_multi`), `src/kernels/cuda/verify_kernels.cu`, `src/core/nv_defaults.cpp`,
`src/program/generate.cpp`, `docs/DETAILS.md`, `docs/paper/Strata-Paper.pdf`. Config compared against: the owner's
baseline `strata-gsq-iq3s-512k-plebf16-kvfp16-cc40.json` (`--spec 4 --spec-min-p 0.70 --pcie-frac 0.35
--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97`, env `STRATA_ROUTE_TAIL_SKIP=0`). Not profiled yet.

## Measured from its log (same config, depth sweep request, 8k prompt)
256 tokens in 2,936 ms, 133 of 171 drafts accepted → ~123 windows, **~23.9 ms per window**, ~1.4 drafts per window
(~2.4 rows). Decode hit rate 86–94 % per request; 1.3–3.9 % of routed experts read over PCIe, the rest of the misses
computed on the CPU. Expert cache 8,198 slots in 15.55 GiB.

Ours (same day): verify ~33–36 ms for 3 rows + drafting 6–8 ms → round ~40–44 ms, ~2.5 tokens per round; hit rate
~85–88 %; 7,448 slots of 2.36 MiB.

## Mechanisms (what differs from us)
1. **Fewer rows per window.** It drafts only while the MTP is ≥ 70 % confident (`--spec-min-p 0.70`, up to 3 MTP
   drafts): ~1.4 drafts per window. Fewer rows → fewer distinct experts and misses per window, cheaper verify.
2. **Misses never run on the GPU's SMs.** Per layer the GPU writes the routed ids to pinned memory (doorbell); a
   spinning host thread plans the layer at once: resident experts' groups are published first (the GPU starts on
   them), a share of the misses (`--pcie-frac 0.35`, refined at run time from the CPU's speed: L / (L + 1.85 R)) is
   issued by that thread as **copy-engine DMA** into staging slots, the rest is computed **on the CPU in place** in the
   pinned arena (multi-token kernels, 6 threads). The GPU computes cached experts first and the DMA'd ones when they
   land; the layer waits for the slower side. The paper's finding 9: done by a copy *kernel* (our `moe_stage`), those
   reads sat on the critical path; as DMA they run beside both the CPU and the GPU (+10–16 % for the i-quants).
3. **More experts fit.** VRAM slots sized per layer in bytes (finding 8: +13 % decode on one card) and smaller IQ3_S
   experts (~1.9 MiB average vs our 2.36 MiB fixed slot): 8,198 vs 7,448 slots.
4. **The adaptive cache never blocks a window.** Swaps every window (up to 160, decay 0.97), copies land
   asynchronously; on sm_86 by default `STRATA_ADAPT_NOWAIT=1` (a window starts before the swaps land) and
   `STRATA_ADAPT_LAG=2` (swaps are used two windows later); eviction immediate, admission when the copy lands.
5. **One captured CUDA graph per window size** (2/3/4/5 tokens); the GPU waits on host flags inside the graph
   (`wait_flag_ge_kernel`), the host never sync-waits.
6. **Cheaper dense work per token:** IQ3_S weights with q8_1 activations (dp4a MMVQ, multi-row kernels on by default
   on sm_86), ~3.5 GB of dense weights per token (paper) vs our ~5.2 GB (7-bit dense EXL3 + f16 HC + head). **Corrected 2026-11-11:** from the files, non-expert bytes per token are 4.18 GB (IQ3_S) vs 4.54 GB (ours); the 5.2 GB included routed experts.
7. Extra: prompt-lookup (suffix) drafts where they pay; `STRATA_ROUTE_TAIL_SKIP` (skip misses every row routes at
   rank ≥ 7; approximate) is **off** in the owner's baseline.

## Not yet known
Per-kernel breakdown of its ~24 ms window and its drafting cost (needs nsys on Strata); its plain (T = 1) step time.
