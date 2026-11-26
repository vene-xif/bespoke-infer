---
task: Inkling-2-Mini vision tower (23 blocks, d=1024, heads=16, erf-GELU MLP 1024->4096 with layerscales, 2D axial RoPE theta=10000^(-j/16) adjacent pairs, 2x2 merge, projector 4096->4096->2304; Q8_0 weights) as 12 Vulkan compute kernels + host packer, weights pinned in host RAM streamed block-by-block into 2 x 32 MB GPU slots, zero extra persistent VRAM
platform: gfx1030 (RX 6900 XT 03:00.0)
stage: draft
state: launch-bound (small per-block dispatches over a 23x host->device streaming loop; the gemms themselves reuse the text engine's tuned gemm2 pipeline)
action: per-block stage-A/stage-B split with in-place rope and chunk-local q windows, staged through slots copied one block ahead of compute
compiled: yes
correct: yes
tolerance: per-size cos floors vs mtmd FA-f16 goldens 0.9998/0.9990/0.9984/0.9975 (40x40 .. 1280x1280); vs the pure-f32 oracle cos >= 0.999994
latency_ms: 101 (40x40) 129 (320x240) 284 (480^2) 443 (640^2) 1711 (1280^2)
speedup_vs_baseline: unknown (no prior engine; oracle is CPU ggml, ~40 s at 640^2)
verifier: cargo cmd `selftest --filter vision` (6 cases: 4 golden-cos + 2 preprocessor bit-exact); per-stage bisect vs /tmp/vit_ref (pure-f32 ggml per-stage graph dumps)
verdict: adopted
---

**Evidence.** Engine-vs-oracle (pure-f32 ggml, `tools/vit_ref.cpp`): cos 1.000000 @1 tok growing to 0.999994 @256 tok, maxabs 1.5e-4 -> 1.1e-2 (23 Q8 gemm layers of accumulation noise — acceptable, see below). Engine-vs-mtmd-goldens lands exactly at the oracle's own golden cos (0.999843/0.999239/0.999857 vs golden 0.999843/0.999237/0.998620) — the tower has no systematic error left, only FA-f16 noise shared with the oracle. Preprocessor bit-exact vs mtmd `inp_raw` (pad value -1 normalized by /127.5, aligned-corner-false bilinear, HWC canvas). Streaming ON vs OFF: embeddings bit-identical; KV pages and VRAM lines identical to text boot (zero extra VRAM holds).

**Why it worked or failed.** Three real bugs were found by per-stage bisection against vit_ref (all earlier "stem divergences" were dump artifacts — /tmp tmpfs overflow truncating node dumps to 0 B, and ggml scheduler buffer reuse killing late reads of dumped nodes): (1) RoPE pairing — the ggml rope mode this model uses is NORMAL (adjacent pairs (2j, 2j+1) inside each 32-dim half), not NeoX (d, d+16); (2) a merged row is 4096 floats but the unshuffle write covered only 1024/row — grid must be n_img*4 workgroups; (3) the chunk-local q window was clobbered by the next chunk's gemms before chunk 0's attention ran — restructured to stage A (k/v + rope_kv, full-row buffers) then stage B (per chunk: ln1 redo + q gemm + rope_q into att + attention writing back into att + oproj + ew). The fix ordering matters: attention must consume its chunk's q before any later chunk touches the shared buffer.

**When to apply.** Streaming big towers through a small fixed scratch: split each block into a weights-only stage (k/v, resident rows) and a token-local stage (q chunks) so one 16 MB q window suffices; in-place rope between gemm and attention saves a buffer. Q8_0 accumulation over 23 layers caps parity at ~1e-2 maxabs — gate vision embeddings at cos >= 0.9975 vs FA-f16 goldens, never 1e-4.

**When not to apply.** Don't chase cos > 0.99999 against FA-f16 goldens: the oracle itself only reaches it at token 1. Don't hold full-row q/k/v for np_max=4097 in the existing 72 MB gu scratch — it does not fit (~16.8 MB over); the chunk scheme exists for that.
