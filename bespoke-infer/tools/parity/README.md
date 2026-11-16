# Parity-hunting helpers (copied from VENE `/mnt/barbara/bespoke/sim/`, 2026-11-16)

Method and verdicts: `docs/kb/parity-hunting.md`. Paths inside assume VENE (worktree `/mnt/barbara/bespoke/wt-plan`,
models under `/mnt/barbara/bespoke/models`, GPU lock `/mnt/barbara/bespoke/gpu.lock`).

| Script | What |
|---|---|
| abl.sh | served A/B: `abl.sh TAG arm:ENV=V ...` (SEEDS=, POINTS=, COLD=1 evicts the n-gram table first), fresh prompt cache per run |
| dbench.sh | deterministic decode bench (gpu-spec-eval greedy at 8k, no CPU tier), arms interleaved, REPS= |
| crit.py | decode round critical path from an nsys node-trace sqlite (busy per stream, union busy, gaps) |
| catprof2.py / catpf.py | per-round decode / prefill kernel time by category, both engines' kernel names |
| ngcold.py | evict the n-gram table from the page cache (posix_fadvise DONTNEED) |
| fio-ng.sh | random-read ceiling of the n-gram table's drive (fio on the file, read-only) |
| xbench.sh / xbench2.sh | expert kernels head to head: ours (gpu-gemv-bench BESPOKE_GQ_BENCH_T) vs Strata's native_expert_bench |
