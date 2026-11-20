# Model-specific layers: GDN, hyper-connections, PLE / n-gram tables

Flash Next mixes 36 Gated DeltaNet (linear attention, recurrent state) layers with 12 full-attention layers. It has
hyper-connections (4 residual streams with mixing matrices around each sublayer) and per-layer embeddings (PLE) fed by
a 51 B-parameter n-gram table read from NVMe.

## Gated DeltaNet (GDN)
- **Verify rollback without snapshots:** the verify writes no state; it saves per-row terms, and one `gdn_commit(keep)`
  replays the kept rows with the same pinned operations (bit-identical state). ADOPTED (L-118, W11 G1: −0.8 … −1.4 ms
  per round; drops a 113 MB snapshot buffer).
- **One kernel family for 1..T rows with pinned arithmetic:** ADOPTED (L-114 / L-116, W0f). The first attempt
  (two launches over all rows, L-076) wasn't bit-identical, so spec ≠ plain; pinning the per-element operation order
  fixed it.
- **Merged same-input projections** (qkv + z as one count-2 launch, a + b as one 96-row GEMV): ADOPTED (L-117, W11 G2;
  qkv / z −0.3 ms per round, ab neutral).
- **Prefill: chunked tensor-core scan** (Strata's gdn_tc_scan method): ADOPTED from 128 tokens (L-085, KL neutral).
  Barrier-free per-token scan v3: REJECTED (L-084).
- **Pitfall:** a "same math" kernel that rounds differently breaks plain == speculative identity. The G1 bug was
  `ple_conv_v` using pinned ops where `ple_conv` didn't (L-117 / L-118). Gate on fingerprints, not on KL.
- **Pitfall (external):** a llama.cpp GDN decay-clamp bug broke Qwen3-Coder-Next near 80k; check decay accumulation at
  depth (WORKPLAN W13 A2).

## Hyper-connections (HC)
- **int8 HC matrices** (per row, then per-32 scales): REJECTED as default (L-014, L-034): fine on prose, not on code.
  *Lesson:* a 4-case KL read can't rank fidelity (L-014).
- **Fused HC chain at T = 1:** ADOPTED, small (L-020): HC time is the GEMVs, not launches.
- **Verify HC rows fused:** ADOPTED (L-030). **Prefill up projection fused with the mix:** ADOPTED (L-098).
- **Restructured row kernels / split-K down + 4-stream up-mix (HC v3):** REJECTED (L-107, L-118: +1 ms per round on
  the 3090; last-block reduce and register arrays cost more than the L2 re-reads saved).

## PLE / n-gram table (51 B parameters off-accelerator)
- **Lossless packed table (pk12):** CONFIG (L-115): 102 → 78 GB, identical outputs.
- **Storage:** native NVMe, not ntfs-3g (L-039: a fresh 8k prompt's ~120K random 320 B reads took 4.6–7.6 s through
  ntfs-3g).
- **Decode:** rows read ahead while drafting (L-038: verify host prep 3.2–3.5 → ~1.0 ms); a round's rows fetched in
  parallel (L-113).
- **Prefill:** distinct rows in file order with 32 threads (L-039); next pass's rows warmed during the current pass
  (L-071). Lazy gather at the PLE layer: REJECTED (L-088).
- **Embedding rows gathered on the device** (from the params buffer): ADOPTED (L-118, W0b; neutral, enables
  device-side draft chains).

## N-gram (PLE) table on the GGUF bundle (L-143 → L-161)
- **Owner rule:** lossless (pk12) and on disk; at most a ≤ 500 MiB hot set in memory.
- **Next-pass rows gathered during the current pass** (Strata's double buffer): ADOPTED (L-159).
- **Page-cache preload** (Strata's `--ple-io ram`): REMOVED (owner, L-160). **Q8_0 table** (+0.0034 KL) and the GGUF's
  IQ4_NL table (+0.0092 KL): REJECTED (lossless only).
- **Hot set** (rows ranked by use over ~140M tokens of chat / agent / code text, `ngram-hot.bin`): ADOPTED at 500 MiB
  (L-161; `BESPOKE_NG_HOT_MIB`, cap 500): serves 26-29 % of a fresh prompt's reads, −2 % fresh-prompt time.
- **Pitfall:** the NV2 drive behind the table tops out at ~200k random reads/s whatever the I/O method (L-160); fresh
  prompts, not the repeated benchmark, show the real cost (sim/fng.sh).
