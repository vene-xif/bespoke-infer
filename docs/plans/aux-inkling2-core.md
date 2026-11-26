# aux1 Inkling 2 core (`cores/aux-inkling2-vulkan`) — handoff

Inkling 2 Mini (unsloth UD-IQ3_XXS GGUF, `inkling2_loop`) on aux1's two RX 580s, OpenAI API, up to 8 concurrent
sequences. Requirements: `engine/SPEC.md` (v2). Every attempt and measurement: `engine/LOG.md`. Kernel records:
`bespoke-infer/kernel-kb` (platform `gfx803`).

## Layout

- `engine/` (crate `bespoke-aux-inkling2`): `gpu.rs` (two-device Vulkan runtime, arenas, exact allocation, host
  import, recorder), `model.rs` (hparams, per-card upload), `engine.rs` (the 48-slot forward as seven segments,
  `run_many` pipelining, replay cache, state / page copies), `kv.rs` (page pool with refcounts, checkpoints, parking,
  fork), `tune.rs` (per-shape mat-vec choice, persisted in `~/.cache/aux-inkling2/tune-<pci>.json`), `selftest.rs`
  (kernel tests + bench), `shaders/` (GLSL), `tools/` (reference logits, compare script, table generator).
- `src/main.rs` (binary `aux-inkling2-vulkan`): `serve`, `forward`, `selftest`, `bench-mmv`, `bench-depth`,
  `multi-check` (G3), `state-check` (G4); `src/serve.rs`: the multi-sequence worker on sdk/serve jobs.
- `deploy/`: systemd unit (bespoke-shell: web UI + API on `:8080`; it starts the core on `127.0.0.1:8097` with k6v6 KV,
  8 slots) and `install.sh`. Bundle config: `configs/shell-aux-inkling2.toml` (copied to `~/inkling/` on aux).

## Files on aux1

- Model: `~/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf` (+ `hf/` tokenizer, config, chat template from
  `thinkingmachines/Inkling-2-Mini`). The root-layout GGUF there is unused.
- Reference: `~/inkling/ref/` (llama.cpp upstream + PR #32704 CPU build, `ref_logits`, cases `short`, `long`, `deep`).
- Working dir: `~/inkling/` (binary, compare script, logs).

## Run, test, deploy

```sh
cargo build --release -p aux-inkling2-vulkan              # on cherry; copy to aux (scp, then mv: never overwrite a running binary)
aux-inkling2-vulkan selftest --device 06:00.0             # every format through every mat-vec kernel vs CPU dequant
aux-inkling2-vulkan forward ref/long.tokens out.f32 --chunk 64 && python3 cmp_logits.py ref/long.ref.f32 out.f32 200058 ref/long.tokens
aux-inkling2-vulkan --pool-pages 64 multi-check ref/short.tokens ref/long.tokens      # G3
aux-inkling2-vulkan --pool-pages 64 state-check ref/long.tokens --prompt 600         # G4
aux-inkling2-vulkan bench-depth --depths 0,32768,131072 [--seqs 4]                    # timing only
bespoke-infer/cores/aux-inkling2-vulkan/deploy/install.sh [--enable]                  # systemd on aux1
```
Environment: `AUX_KV=k8v8|k8v6|k6v6` (engine KV format), `AUX_PROF=1` (per-kernel timestamps), `AUX_DEBUG=1`
(submit after every dispatch, NaN / expert-id checks), `AUX_TRACE_FILE=path`, `AUX_EMU=1` (emulate llama.cpp's CPU
rounding), `AUX_NO_REPLAY=1`, `AUX_GEMM_MIN=n`, `AUX_TUNE_DIR`.

## Hazards (read before touching GPU code)

- aux reboots on a GPU hang: compute lockup 120 s, `gpu_recovery=0`, hung-task panic (~6 min outage). Every loop
  bound in a shader must be provably finite; test new kernels with `selftest` / llvmpipe (`--card-a llvmpipe
  --card-b llvmpipe --pool-pages 4`) first.
- Never let VRAM overcommit: allocations are exact; the pool is sized from our own accounting minus 512 MiB.
- Kernels never receive null pointers (llvmpipe speculates loads; a ones buffer replaces missing expert scales).
- Private arrays must be indexed only by fully unrollable loops (scratch otherwise); codebooks live in buffers / LDS.
- `pkill -f` patterns must not match the ssh command line itself (`pkill -f "^\./aux-inkling2-vulkan"`).
- The llama.cpp Vulkan reference exhausted aux's RAM once; references run on the CPU.

## Numbers (2026-11-23)

Decode 65 ms/token (15.3 tok/s) at depth 0, 80 ms at 32k, ~95 ms at 131k; 4 sequences 29.8 tok/s aggregate,
8 sequences 34 tok/s. Prefill ~95-116 tok/s. Pool: 177k tokens (q8, 8 slots), 245k (k6v6, 8 slots), 262k for one
sequence with 4 slots. Quality: within the llama.cpp reference's own noise (LOG L-007, L-012).

## Open items (in rough value order)

1. Decode kernels: the per-lane IQ2 decode loop caps expert mat-vecs at ~50 GB/s of 256; ~18 ms/token is barrier
   idle time (fuse small kernels, drop barriers between independent dispatches).
2. Prefill GEMM at ~15 % of fp32 peak (32-token tiles for experts, 8x8 register blocks); prefill attention kernel.
3. Grouped decode experts across sequences (one read per expert per microbatch).
4. DSpark drafter (SPEC D10, stretch): `dspark-Inkling-2-Mini-Q8_0.gguf` is on aux; reference `src/models/dspark.cpp`.
5. Disk tier for parked sequences; checkpoint slots are a fixed pool (24 x ~37-48 MB per card).
