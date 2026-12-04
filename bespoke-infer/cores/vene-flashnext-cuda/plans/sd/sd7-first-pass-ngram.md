# SD7 · The first prefill pass's n-gram gather (≤ 0.5 s at pf32k; re-assess after SD0)

**Measured.** pf32k: the first 16k pass waits 493 ms at the PLE layer (I/O depth 256; L-190): 106k distinct rows, 81k
not in the hot set; later passes' rows are read during the previous pass (~45 ms waits).

**Strata (source).** PleReader (src/ngram/ple_reader.cpp; plan bespoke-infer/cores/vene-flashnext-cuda/plans/ngram-reader.md): one I/O worker, io_uring
256 deep, O_DIRECT, issue / collect; prompt chunks of 8,192 tokens, the next chunk's rows issued one chunk ahead; the
first chunk's rows issued at chunk start. Under SD0 (bf16, direct) Strata pays the same first read.

**Ours (source).** crates/model/src/ngram_reader.rs: 256 pinned pread threads on the O_DIRECT fd (no io_uring: no crate
vendored), page dedupe, row cache; prefill.rs `gather_ngram_rows` (direct: one `rows(&uniq)` request) started at the
pass start (`ng_job`), the PLE layer waits (`ple_wait` flag / `ng_ready`).

**Steps (after SD0's numbers).**
1. Issue the first pass's rows at request arrival: `Backend::prefill_hint(tokens)` called by run_job right after
   tokenisation (before the prompt-cache export / restore and the pass setup), a `prefetch` of the rows into the reader
   with `keep` sized for them (a per-request buffer, not the 20 MiB cache: the rows are needed once).
2. Raw I/O path: io_uring via raw syscalls (`io_uring_setup` / `mmap` of the rings / `io_uring_enter`, libc has the
   numbers) replacing the 256 threads — fewer context switches per read; compare reads/s at depth 256 and 512 with
   a standalone bench (sim/ngbench) first. Keep pread as fallback.
3. If still exposed: Strata's 8,192-token first chunk only for the PLE layer's input (layers 0-1 of the first pass run
   on the whole pass; the pass splits after layer 1) — measure.

**Gate.** pfab byte-identical; fng ×2 fresh prompts; `[ngram io]` collect wait.
