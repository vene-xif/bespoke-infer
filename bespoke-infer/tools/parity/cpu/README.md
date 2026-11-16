# CPU expert-tier benches (VENE, 2026-11-17)

Head-to-head of our GGUF CPU tier (`crates/cpu/src/gguf.rs`) against Strata's (`src/kernels/cpu/iq_avx2*.{cpp,inl}`,
`native_expert.cpp`), plus the hardware ceilings. Copy to `/mnt/barbara/bespoke/sim/cpubench/` on VENE; run everything
under `flock /mnt/barbara/bespoke/gpu.lock` (CPU numbers drift ±10 % with other load; compare within one run only).

| file | what |
|---|---|
| `split.cpp` | Strata's `native_gu_rows` / `native_down_rows` timed separately, one thread, IQ3_XXS / IQ4_NL experts streamed from DRAM; `HOT=1`: rows 0..64 of one expert, cache-resident (kernel only). Build line in the file's history: `g++ -O3 -std=c++20 -I$S/include -I$S/third_party/llama.cpp/ggml/include split.cpp $S/build/libstrata_kernels_cpu.a $S/build/ggml/src/libggml-cpu.a $S/build/ggml/src/libggml-base.a -lm -lpthread -fopenmp`. `STRATA_IQ_MT_MIN=1` = its multi-token kernel for one token too (not its default). |
| `ours.sh` / `cmp.sh` | our `cpu_gguf_bench` phase split (`BESPOKE_CPU_PHASES`), one core; `cmp.sh` interleaves arms with Strata |
| `hot.sh` | cache-resident kernel-only comparison (`BESPOKE_GQ_HOT=1` vs `HOT=1`) |
| `ports.c` | single-core throughput of the decode's parts (gathers, per-row ops, decode-only loop, one-gather signed-table variant), cycles from a calibrated `vpaddd` chain (`gcc -O2 -mavx2 -mfma -mavxvnni -mbmi2`) |
| `stream.c` | sustained DRAM read GB/s, threads 1..6, `./stream STREAMS_PER_THREAD [THP 0/1]` |

Strata's throughput bench: `build/kq_cpu_bench --pairs iq3_xxs/iq4_nl --threads 1,5 --nt 1,2,3 --mb 1024`
(`.venv/bin/ninja kq_cpu_bench` in its build dir). Ours: `target/release/cpu_gguf_bench EXPERTS PER_POST ROWS THREADS ITERS`
with `BESPOKE_CPU_PIN`; `BESPOKE_POOL_STATS=1` prints per-participant busy / lag.
