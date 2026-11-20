# Prefill MoE: expert GEMM on the unlocked tensor cores, and the MoE's idle time

Written 2026-11-19. Sources read: ours — `kernels/gguf.cu` `gg_moe_gemm3_body` (~1746), `hg7_body` (~2913),
`gg_combine_tok4l` (~1926), `src/prefill.rs` `moe_rows_gg` (~3874-4200); Strata —
`src/prefill/moe_fused_iq.cu` (`native_kernel` ~564, `native_ws_kernel` ~863-1190, `group()` / `experts()` in
`moe_fused.cu` ~700-750, dispatch `native_supported` ~1988), `src/core/nv_defaults.cpp` (the sm_86 table),
`docs/DETAILS.md` ~1606 (the sm_80 opt-in switches).

## Why

Served pf32k traces (2026-11-19, `sim/depth/bnow-nsys`, `sfu-nsys`), kernel time:

| | Ours | Strata |
|---|---|---|
| Expert GEMMs | 3.85 s (gemm3 / gemm3g 3.37, gemmh / gemmhg 0.48) | MMQ default 3.80 (L-146); fused int8 `native_kernel` 3.98 |
| SwiGLU between the GEMMs | 0.12 s + an f32 gate/up buffer | fused into the gate/up epilogue |
| Combine | **0.52 s** | 0.23 s |
| Total kernels | 10.28 s | 10.37 s |

- The MoE is **compute-bound**, not PCIe-bound (L-211): per layer and 16k tokens ~57 ms of wall time, 41 ms of
  expert GEMM, ~9 ms other kernels, ~5-7 ms GPU idle. Expert copies are prefetched during the mixers.
- **gemm3 runs at ~55 TFLOPS: ~40 % of the unlocked 3090's f16 / f32-acc peak (142 TF measured, L-141).** It is a
  two-stage 128 × 128 × 32 tile; half the threads decode the next weight tile between the MMA phases. Our dense hg7
  (CUTLASS's sm80 mainloop) reaches 84-91 TF on the same card.
- int8 is not the route: Strata's fused int8 kernel is slower than its MMQ on this card (3.98 vs 3.80 s), and its
  prompt gain from `STRATA_PF_FUSED=1` (+1-7 %, `sim/sfused.sh`) comes from a larger expert ring, not the kernel.
  Strata's warp-specialized f16 variant (`STRATA_PF_FUSED_WS=1`) needs ~101 KB of shared memory: not on sm_86.
- Expected: ~85 TF on the expert GEMMs (41 → ~27 ms per layer per 16k), plus the combine and idle fixes: ~1.5-2 s
  off a 32k prefill (~12-15 %) at every depth. That alone clears +10 % over Strata at 32k.

## Step 0 · Measure the current kernel (no change)

ncu on `gg_moe_gemm3g_iq2_s` and `gg_moe_gemm3_iq4_nl` at a 16k pass (`sim/kprof.sh` with ncu instead of nsys,
`--set full`, one launch each): tensor-pipe utilization, issue-slot use, stall reasons (barrier / long scoreboard /
math throttle), registers, blocks per SM, shared bank conflicts. Records the baseline the new kernel must beat and
whether the decode or the mainloop is the limit.

## Step 1 · hg8m: hg7's mainloop with warp-specialized weight decode

A new kernel family beside gemm3 (`BESPOKE_PF_MOE_HG8=0` keeps gemm3). Structure from `hg7_body` (consumers) and
Strata's `native_ws_kernel` (producers, named-barrier ring); sized for sm_86's 99 KB of shared memory.

- **Block:** 256 threads = 4 consumer warps + 4 producer warps; 1 block per SM; ≤ 255 registers.
- **Tile:** 128 routed rows × 128 weight rows × BK 32, consumer warp tile 64 × 64 (hg7_128's: `c[4][8][4]`,
  fragments double-buffered across the k step, ldmatrix from XOR-swizzled 64-B rows, `hg4_sw`).
- **Ring:** ST = 4 slots of {x tile 128 × 32 f16 = 8 KB, w tile 128 × 32 f16 = 8 KB} = 64 KB, plus the codebook
  (IQ2_S 8 KB, `GqTab`) and the row list: ~74 KB.
- **Producers:** each thread decodes one 32-value unit of one weight row per stage (as gemm3's threads 0-127 do
  today: `wunit32m<T>`, then `s * (float) q` rounded to f16) into the slot's swizzled w tile, and issues the slot's
  x-row copies by cp.async (rows gathered through the chunk's token list, `gidx`). Raw weight bytes are loaded one
  stage ahead into registers (Strata's issue / take split), L2-prefetched two super-blocks ahead (Strata's `pf_l2`).
- **Handshake:** per slot a "full" barrier (producers `bar.arrive`, consumers `bar.sync`) and an "empty" one (the
  reverse), ids 1-8; the ring continues across work items so the next item's decode overlaps the epilogue
  (Strata's `qtotal` / `nmine` loop).
- **Work items:** the existing GgWork list (expert × 128-row tile × N block); grid over items × N blocks as today.
- **Bit-identity:** the same f16 weight values and x values, and every accumulator sees its k16 MMAs in ascending k
  as in gemm3 → identical output. Gate: `sim/pfab-wt.sh` byte-equal.
- Formats: the gate/up types of the bundle (IQ2_S, IQ3_XXS, IQ4_XS, Q2_0) and the down types (IQ4_NL, Q2_0), as
  gemm3 covers today.

Measure: bench at real shapes (one layer, 16k pass) TFLOPS vs gemm3; then pf32k kernel time and served prefill
interleaved ×2 at 8k / 32k / 128k.

## Step 2 · SwiGLU in the gate/up epilogue

Strata's layout (`native_ws_kernel` GU epilogue): order a tile's decoded weight rows so a consumer warp's 64 columns
are 32 gate features and the same 32 up features (n-tiles j and j + 4), so one thread holds gate and up of a feature
and writes `h = g / (1 + __expf(-g)) * u` as f16 straight into the down GEMM's input. The same expression as
`gg_swiglu_gu_h` on the same f32 values → identical. Removes the `rt × 1,280` f32 buffer (42 MB at 8,192 rows), its
write and read, and the SwiGLU launch.

## Step 3 · Fewer chunks per layer → cheaper combine

The combine (0.52 s vs Strata's 0.23) re-reads and re-writes each touched token's output once per chunk; a 16k pass
has ~16 chunks of ≤ 8,192 rows per layer, each touching ~40 % of the tokens. A combine over the rows of several chunks
in the same order (out read once, the chunk's rows added in chunk, then expert order) gives the same bits.
- Use the memory step 2 frees: raise `BESPOKE_PF_GROUP_ROWS` to 16k / 24k rows (down output `rows × 2,560` f32) where
  the pass reserve allows, A/B at 32k and 256k (VRAM log: no new retries).
- Measure the combine and pass time; keep the smallest chunk that reaches the floor.

## Step 4 · The MoE's idle time (~5-7 ms per layer per 16k)

From the 32k trace (`sim/kprof/mt32.sqlite`):
- **~1.2-1.4 ms after the router:** routing read back, host grouping of 163k entries, table uploads.
  Port Strata's device grouping (`moe_fused.cu` `group()`: `count_kernel` → `scan_kernel` → `place_kernel` into
  per-expert offsets and a row list on the device). The host then reads back only the 512 per-expert counts (2 KB) to
  plan staging and chunks, and the token lists never cross PCIe. Same rows per expert in the same order → identical.
- **~2-4 ms in later chunks:** a chunk's staged-expert copies start only after the previous chunk's GEMMs (its scratch
  allocation event is recorded behind them, `alloc_ev`). Allocate every chunk's staging scratch up front (bounded by
  `BESPOKE_PF_GROUP_STAGED`) and queue all copies on the copy stream at the start of the layer, each chunk waiting on
  its own event. Identical.

Gate for each step: byte-identical (pfab); served prefill 8k / 32k / 128k / 256k interleaved ×2, no regression;
VRAM log at 256k with no new allocation retries.

## Attention (checked 2026-11-19: no gap)

The 1.54 s `attn_tile_cq` in the gpu-forward trace was a harness artifact: gpu-forward uses the q8 records only when
the context exceeds the resident KV (L-154), so it ran the f16 tile kernel. Served pf32k: our `attn_q8b` 950 ms vs
Strata's `prompt_attn_i8v3_kernel` 938 ms: parity. Remaining attention work is how it grows with depth:
`ple-prefill-depth.md` item 5.
