# Engine review 02 · Gated DeltaNet in the verify round (2026-11-14)

Secondary-session review of the CUDA core, GDN element: the 36 linear-attention layers in decode, verify and
speculation rollback. WORKPLAN item D.S.W11. Research notes: `research-2026-11-14.md` (§1, §4).

Shapes (Qwen3.8 Flash Next): 16 key heads, 48 value heads, dk = dv = 128, conv kernel 4 over 10,240 qkv channels.
Recurrent state S = 48 × 128 × 128 f32 = 3 MiB per layer, 108 MiB in all; conv state 120 KB per layer; the PLE block
(layer 1 only) has its own conv history.

## Evidence

nsys kernel / memcpy records already on VENE: `/mnt/barbara/bespoke/prof/bespoke-1114dec/dec8k.sqlite` (8k greedy,
512 tokens, ~211 verify rounds, serving config of 2026-11-14). Per round:

| what | per round | µs each | ms per round |
|---|---|---|---|
| `gdn_step` | 132 (≈ 3.7 per layer: verify rows one by one + rollback replay + plain steps) | 9.1 | 1.20 |
| `conv4_step` | 132 | 1.5 | 0.19 |
| 3 MiB D2D copies (state snapshot before each verify + restore after a rejection) | 37.9 | 8.5 | 0.32 |
| 122,880 B D2D (conv-state snapshot / restore) | 56 | 1.55 | 0.09 |
| 24,576 B D2D (per-row GDN output copies) | 103 | 1.08 | 0.11 |
| t × 192 B and t × 40,960 / 24,576 B D2D (rollback inputs `spec_gdn_in`) | ~60 | ~1.1 | ~0.08 |
| **GDN state work** | | | **≈ 2.0** |

`gdn_step` moves 6 MB (S read + write) in 9.1 µs ≈ 690 GB/s: it is already at bandwidth, so the kernel's occupancy
(48 blocks) is not the problem; the number of times S crosses DRAM per round is. Today a verify of T rows with
rejection costs: snapshot (read + write S) + T × (read + write S) + restore (read + write) + keep × (read + write).
The projections around it (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`) are the rest of
`m_gdn` (~2.5–3 ms per round).

What the field does (research §1): snapshot + restore (vLLM, SGLang, llama.cpp checkpoint ring), per-candidate state
slots (SGLang: 108 MiB × T for us, more traffic than today — rejected), input caching + replay (ReplaySSM, close to
our current replay). Nobody's design avoids the snapshot and the restore the way G1 does; the delayed-update idea
attributed to a "SpecLA" paper in the research notes is unverified.

## G1 · Verify without state writes, one commit kernel (expected −1.2 … −1.5 ms per round)

Prerequisite: W0f (L-114) gated — the pinned-arithmetic `conv4_rows` / `gdn_rows` family is the base, and plain
decode must run the same family (`gdn_core_rows(…, 1)`).

**Observation that makes it cheap.** Per element, the state update of row t is
`S_t[i][j] = fma(kk_t[i], delta_t[j], S_{t-1}[i][j] * decay_t)` (`gdn_rows`: `__fmul_rn` then `__fmaf_rn`). Each element
evolves independently given the row's terms (decay per value head, normalised key per key head, delta per value
column). So a commit can replay the kept rows element by element from those terms — no recomputation of norms,
gates or conv, no register array, exactly the same two rounded operations per element per row → bit-identical to
the state a plain `gdn_rows` write would leave.

**Buffers** (persistent, allocated in `spec_buffers()` outside graph capture; replace `spec_snap` (113 MB) and
`spec_gdn_in`):

- per GDN layer, capacity 8 rows: `g_decay [8][48]`, `g_kk [8][16][128]`, `g_delta [8][48][128]`, `g_raw [8][10240]`
  (the raw qkv rows, input of the conv state) ≈ 0.58 MB per layer, ~21 MB in all;
- PLE (layer 1): the conv history's input rows `[8][hc·h]`.

**Kernels** (`kernels/flashnext.cu`, sharing `__device__` bodies with `conv4_rows` / `gdn_rows` so the arithmetic is
one compiled copy):

1. `conv4_rows_v`: as `conv4_rows` but does not write the conv state; writes each row's raw input to `g_raw[t]`
   (one extra store per element, no extra node).
2. `gdn_rows_v`: as `gdn_rows` (state in registers across the T rows, outputs incl. the gated RMSNorm) but without the
   final state store; per row writes `g_decay[t][hv]` (thread 0), `g_delta[t][hv][j]` (every thread),
   `g_kk[t][hk][i]` (the block with `hv % (nv / nk) == 0`).
3. `gdn_commit` — one launch for all 36 layers: grid (48 value heads, 36 layers), 128 threads; a device table of
   per-layer pointers (S, conv state, terms) built once; argument `keep`. Thread j of block (hv, layer):
   `for i in 0..128 { s = S[i][j]; for t in 0..keep { s = __fmaf_rn(kk[t][hk][i], delta[t][hv][j], __fmul_rn(s, decay[t][hv])); } S[i][j] = s; }`
   (coalesced over j, nothing held across i). Conv state: the same blocks stride over the layer's 10,240 channels:
   new state = the last 3 of `[s0, s1, s2, raw_0 … raw_{keep-1}]`.
4. `ple_commit` (or a third grid dimension of `gdn_commit`): the PLE conv history shifted by the kept rows' inputs.

**Engine** (`engine/src/prefill.rs`):

- `step_body_multi`: drop the in-graph snapshot copy and the four `spec_gdn_in` copies per layer; GDN runs
  `conv4_rows_v` + `gdn_rows_v`; the PLE block runs its stateless variant (today a per-row loop of `ple_core` — the
  PLE element's own review will batch it; until then the per-row path only stops writing the history).
- `spec_rollback(keep)`: always launches the commit — also when `keep == t` (today it returns early: state was
  already written). Graph per (t, keep) as today (`graphs_rb`); body = `gdn_commit(keep)` + `ple_commit(keep)` +
  `hs_m_dev[keep-1] → last_hs`; the MTP KV fill of the kept rows stays as is.
- Plain `step()` keeps writing state directly through `gdn_rows(…, 1)` (same per-element operations as the commit).
- Every consumer of the recurrent state between a verify and its commit must not run: `state_snapshot`,
  `export_checkpoint*`, `reset`, another verify. Add `self.gdn_pending: Option<usize>` set by `step_multi2`, cleared by
  `spec_rollback`; `ensure!` it is None at those entry points (the backend always calls `accept` after `verify`).
- Prefill's short-continuation path (`Backend::prefill` < 32 tokens: `step_multi2` + `spec_rollback(len)`) works
  unchanged (commit with keep = t).

**Exactness.** Outputs of the verify rows: identical to today's `gdn_rows` (same body). State after commit: identical
per element to `gdn_rows` writing it (same two operations in the same order on the same terms). Gate: spec_eval
identical prefix 100 %, kd.sh fingerprints plain == speculative (8k / 32k), KL unchanged, prefill → decode
consistency, checkpoint export / import round trip.

**Cost model.** Verify reads S once (~0.16 ms per round over 36 layers, no write); commit reads + writes S once
(~0.3 ms); stateless conv ~0.05; plain-step rounds as today. ≈ 0.6 ms vs ≈ 2.0 → −1.2 … −1.5 ms per round, and
113 MB of VRAM back to the expert cache (~50 slots).

**Pitfalls** (research §4 and our history): FMA contraction under `--use_fast_math` (L-076 / L-114: every float op in
these kernels pinned); `g_delta` must be the exact f32 delta used in the verify (store it, never recompute);
rows > 8 never reach this path (`step_multi2` caps T at 8); the commit must finish before the next verify reads S
(same stream, graph order — no extra sync).

## G2 · Same-input projections batched (expected −0.3 … −0.5 ms per round)

1. **`in_proj_qkv` + `in_proj_z` in one EXL3 launch.** Both read the GDN input row(s); `exl3_splits(1, 2560, n)` gives
   splits = 2 for n = 10,240 and 6,144, and `gemv_k(2, 2560, n)` selects `batch_gemv16` as for one tensor, so a
   count-2 launch is bit-identical per tensor. New `lin_rows2(a, b, x, t)`:
   - descriptors: a 2-entry device table per GDN layer built at load (do not rely on the sorted `exl3_desc` order);
   - `rot_in_xb` grid (k/128, 2·T) with `s_mat = 0` (both matrices read the same x), xb sized `2 · tk · T · 4` uint2;
   - GEMV grid (n_max / 16 = 640, 2, splits = 2), blocks past a descriptor's `tiles_n` exit (already in the kernel),
     part stride n_max;
   - `rot_out_rows` grid (n_max / 128, 2·T), phase 0, y stride n_max → `y[2][T][10240]`; z is read in place with a
     row stride of 10,240 (stride argument added to `conv4_rows_v` / `gdn_rows_v` / `gdn_core` for z).
   Single-row decode (`gdn()`): the same with T = 1. Saves per layer one `rot_in_xb`, one GEMV and one `rot_out`
   launch and fills the GPU better (1,280 + 768 blocks at once instead of in sequence).
2. **`in_proj_a` + `in_proj_b` as one 96-row dense GEMV.** At load, concatenate the two [48][2560] tensors (f16 since
   L-115; with BESPOKE_HC_PACK=1 pack the concatenation) into `linear_attn.in_proj_ab`. `gemv` / `gemv_t` use one block
   per row while out < 1,024, so each row's reduction is unchanged; a = rows 0..47, b = rows 48..95 of each output row
   (stride 96: stride arguments on the GDN kernels). Prefill: `dense_rows` on two row-views of the f16 tensor (rows are
   contiguous), so the prefill GEMM shapes and split-K stay exactly today's.

Gate: fingerprints identical (decode and prefill); ms per round.

## G3 · Stateless conv fused into the verify kernel (optional; expected −0.05 … −0.1 ms per round)

After G1 the conv is a separate ~1.5 µs launch per layer. `gdn_rows_v` block hv can compute its own channels' conv
outputs (v of head hv: 128 channels; q / k of key head hk: 256 channels, computed by each of the hk's 3 value-head
blocks — redundant but tiny) from the conv state and the raw rows, in the same pinned order as `conv4_rows`; the
block with `hv % 3 == 0` writes `g_raw` for q / k, every block for its v. The gated RMSNorm is already fused.
Watch: `gdn_rows` spills 22 registers today; adding the conv must not lower occupancy — or hold the state in shared
memory (64 KB per block fits the 3090's 99 KB opt-in) instead of registers, same arithmetic. Only after G1 is in and
measured; skip if the gain is below run noise.

## Order

W0f gate → G1 → G2 → (G3).
