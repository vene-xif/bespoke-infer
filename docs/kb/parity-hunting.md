# Finding a speed gap against a reference engine (decode / prefill parity)

Distilled from the 2026-11-16 parity push (VENE, RTX 3090, UD-IQ3_XXS GGUF, reference engine Strata; WORKLOG
"S · Current-state pass" through "The decode gap located"). The point: find *where* the gap is before porting
anything. Most "port the reference's mechanism" attempts that day were neutral or negative; the gap only showed up
once it was measured on the critical path, per layer, controlling for confounders.

## Method, in order

1. **Matched current state** (S pass): both engines, same quant, same prompts, cold prefills (empty prompt-cache dir per
   run: our `pcache` persists on disk), seeds, depths 8k-200k, peak VRAM via a 1 Hz nvidia-smi log
   (`bespoke-infer/tools/depth.sh`, `depth_points.py`, `depth_inputs.py`). Report per-token *and* per-round: an engine
   that verifies more rows per round looks slower per round while being fine per token.
2. **Drafter vs per-round cost** on identical text (greedy, both engines): rounds and drafts per round compare directly
   (S4). Ours needed 6-14 % fewer rounds → the drafter was not the gap.
3. **Host vs GPU**: `BESPOKE_HOST_TIME=1` splits a verify step into host prep / launch / GPU wait / logits copy. Ours:
   ~27 ms GPU, < 1 ms host → the gap is inside the graph.
4. **Per-layer timeline from node traces** (nsys `--cuda-graph-trace=node`, sqlite): sum per round the MoE spans
   (route kernel → combine kernel) and the time between them. Category totals (kernel time per function) mislead
   when work overlaps across streams; spans on the critical path do not. Ours: MoE +4.5 ms per round, everything else
   −2.7 ms (faster).
5. **Split the hot spans by a suspected cause, controlling for confounders**: staged vs unstaged layers *within the
   same verify-window size* (kernel suffix _1/_2/_4/_8). Without the control, multi-row windows (more experts, more
   misses) inflate the "staged" class. With it: +120-180 µs per staged layer.
6. **Isolate kernels head to head on identical inputs** before porting a kernel: our `gpu-gemv-bench`
   (BESPOKE_GQ_BENCH_T) vs Strata's `build/native_expert_bench <shard holding the layer's experts> L G T 0 0 iters`
   (its .venv ninja). Ours turned out equal or faster — the 2× in the traces was context, not the kernel.
7. **Benchmark decode changes deterministically** (`sim/dbench.sh`: gpu-spec-eval greedy, no CPU tier, identical rounds
   across arms, interleaved reps). Served sampled A/Bs vary ±1 ms per token with the seed: the CPU tier's numerics
   depend on cache history, so arms generate different text.

## Verdicts from the push (VENE / UD-IQ3_XXS)

| Technique | Verdict | Numbers |
|---|---|---|
| Strata's shared-expert fork (own stream) | OPT-IN (BESPOKE_SH_FORK=1) | −4 % on dbench (73.4-73.8 → 70.3-71.2 t/s) |
| Strata's Q6_K MMVQ (q8_1 activations) | OPT-IN (BESPOKE_MMVQ=1) | slower (plain 55.9 → 54.6), decode KL 0.1329 → 0.1358 |
| Strata's draft rule (BESPOKE_SPEC_STRATA) | REJECTED here | dec32k 14.34 / 13.01 vs 12.47 / 12.40 ms |
| Strata's IQ3 tables in global memory | OPT-IN (BESPOKE_GQ_IQ3_GLOBAL=1) | neutral |
| PDL (programmatic dependent launch) | n/a on sm_86 | Strata itself enables it only on sm_90+ |
| Copy-engine staging (dma_pump on the GGUF path) | OPT-IN (BESPOKE_STAGE_DMA=1) | bit-identical, slower: 68.7 vs 73.6 t/s |
| Compute the PCIe share from the mapped store (BESPOKE_GQ_MAPPED) | REJECTED (disabled in code) | served dec8k 13.8 vs 11.4-12.0 ms; faulted without the CPU tier |
| Larger CPU share (cap 3 / 4) / adaptation (A2) | REJECTED here / neutral | dbench plain 51 / 47 vs 56 t/s (cap 2); adapt ±1 % |
| Register cap 3 blocks/SM, 1/2-row expert kernels | ADOPTED (BESPOKE_GQ_LB3=0 off) | +0.6 %; the 4/8-row variants spill 216-680 B under the cap |
| Stage blocks per staged expert | default 4 | 1 / 2 / 8 all slower |
| Size-classed cache slots | not built | only ~5 % more slots (3 small layers); not the lever |
| BF16 tile GEMM for the exact router (prefill) | ADOPTED | prefill KL equal, pf32k +3 % |
| GDN prep Gram products on tensor cores (Strata) | ADOPTED | pf32k +0.7 %, KL within jitter |
| Pinned uploads in the prefill MoE chunk loop | ADOPTED (harmless) | byte-identical, no measurable gain |
| PLE flag (graph launched before the n-gram read) | OPT-IN | the read is 0.05 ms per verify step here |
| More n-gram reader threads / io_uring | not useful | the table's drive (Kingston NV2) caps at ~190k IOPS; we read at ~185k |
| Strata's host thread as a 6th CPU-tier participant (pool pinned 0/1 + 2..10) | REJECTED as tried | shares core 0 with the GPU host thread: dec32k +5-10 %; bench says a free 6th core is −11 % per expert |
| CPU-tier row kernel brought to Strata's per-core speed (cpu L-002) | ADOPTED | one core 263 → 205 µs (1 row); 5-thread post −14..−20 %; served −12 % per expert; decode within noise (tier worth ~1 ms/round, L-168) |
| Pipelined CPU pool pass (no gate/up → down barrier) | ADOPTED (BESPOKE_CPU_PIPE=0 off) | served post −4 % |

**Where the decode gap is (2026-11-16, final measurement of the day):** not in staging — Strata fetches over PCIe in
as many layers (22.2 vs 23.8 per round) at the same cost (384 vs 392 µs). We lose ~40 µs in each non-staged layer (158 vs
117 µs) and 3.1 ms per round waiting for our CPU tier (~181 µs per layer for ~1.8 experts; Strata's CPU rows are
ready when its GPU finishes). Lesson: split the hot path by cause **in both engines** before porting — two days of
staging work (DMA, mapped, blocks, slot sizes) targeted a cost the reference pays too.

## Pitfalls hit (so the next agent doesn't)

- **Graph capture with forked streams**: work forked onto another stream (an event wait) must be joined back before
  `end_capture` or capture fails (`CUDA_ERROR_STREAM_CAPTURE_UNJOINED`). If you stop waiting on a branch per layer, join
  it once at the end of the step — and never wait inside a capture on an event recorded outside it.
- **Frees inside a captured branch**: a buffer allocated on a side stream is freed (stream-ordered) on that stream when
  dropped; if the main stream still reads it, order the free after the reader (main → side event, then drop).
- **Kernel launch shape**: a ported kernel that indexes `32 * threadIdx.y + threadIdx.x` needs a (32, N) block, not a
  flat one — a flat launch gave non-finite logits (Strata's mmvq_q6k).
- **Pageable `clone_htod` syncs the stream** (documented CUDA behaviour) — fine once, harmful in a per-chunk loop.
- **Node-level nsys traces inflate and reorder**: use them for structure and relative sizes, confirm with served /
  deterministic benchmarks.
- **Drift on a shared desktop machine** (VENE: kswapd / kcompactd under the 60 GB pin): only compare arms of one
  interleaved run.
- **Queued gates**: a chain of `until grep -q DONE` waiters stalls silently if one step fails before printing its
  marker (a shell syntax error idled the GPU 3 h) — print markers unconditionally and check for failures.
- **A/B arms through the environment vs the bundle config**: keys the shell config sets in `[core.env]` (BESPOKE_GQ_CPU,
  _THREADS, BESPOKE_CPU_PIN, BESPOKE_HOST_CPUS, BESPOKE_MTP, …) win over the inherited environment — an arm that only
  exports them is a silent no-op (the 2026-11-16 "CPU tier off" arm matched base to the digit). `tools/parity/abl.sh`
  now writes arm values into the run's config copy (`ablcfg.py`).
- **`pgrep -f` / `pkill -f` with a pattern that also appears in your own command line** matches itself.
- **Hardware facts first**: before optimizing an I/O path, measure the device ceiling (`fio` on the actual file). For a
  CPU kernel: the DRAM stream ceiling and the cycle cost of its key instructions (`tools/parity/cpu/{stream,ports}.c`).
- **Before speeding up a stage, measure what it is worth**: a fake mode that answers after a set delay (BESPOKE_CPU_FAKE_US)
  gives the slope and the knee. The CPU tier's −12 % per expert was invisible in decode because it was ~1 ms per round in
  total; a day of node traces had attributed 3.1 ms of GPU waiting to it.
- **Compare compiled code, not source**: Strata's and our row kernels were the same algorithm; LLVM split `vpdpwssd` and
  re-materialized gather masks where GCC did not (kernels.md, CPU expert kernels).

## Pointers

Tools: `bespoke-infer/tools/{depth.sh,depth_points.py,depth_inputs.py,router_check.py}`; `bespoke-infer/tools/parity/{abl.sh,dbench.sh,
crit.py,catprof2.py,catpf.py,ngcold.py,fio-ng.sh,xbench*.sh}`; engine switches listed above; `gpu-gemv-bench`
BESPOKE_GQ_BENCH_T; BESPOKE_VRAM_LOG, BESPOKE_ROUTER_DUMP, BESPOKE_ROUTE_TRACE, BESPOKE_HOST_TIME.
