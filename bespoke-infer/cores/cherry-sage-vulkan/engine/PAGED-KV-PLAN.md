# Paged KV cache: 32k blocks, allocated on demand

Replaces `SAGE_KV_CAP`, which was a diagnostic that capped context and should never have stood as the answer.

---

## 1. The problem it solves, measured

At `--ctx 262144` the engine allocates K, V and V-scales for every attention layer up front, sized by `max_ctx`:

    per layer: K f16 268 MB + V int8 134 MB + scales 17 MB = 419 MB
    10 full-attention layers (30 of the 40 are GDN, no growing KV) = 4.19 GB
    plus 126 MB of sparse metadata

A 7,183-token prefill needs 115 MB of that. The difference drives experts out of VRAM:

| ctx | KV allocated | resident experts | prefill |
|---|---|---|---|
| 8,192 | 137 MB | 7,436 / 7,680 (97 %) | **6.32 s** |
| 262,144 | 4.19 GB | 5,791 / 7,680 (75 %) | **24.78 s** |

Host-resident expert weights are read over PCIe at **12.4 GB/s** against **519 GB/s** in VRAM, a 42x penalty, and the
MoE touches ~206 distinct experts per layer at ubatch 2048, four times per prompt. That is the ~18 s difference.

The fix has to keep 262k available *and* allocate only what the sequence uses. Reserving 4.19 GB for a 7k prompt is the
bug; refusing to accept 262k is not an acceptable fix.

## 2. Design

KV becomes a list of **32k-token blocks per attention layer**, allocated when the sequence first reaches them.

- Block bytes per layer: 32,768 tokens x 2 kv heads x 256 dims x (2 B K + 1 B V + 0.125 B scale) = **51 MB**.
- A 7,183-token prefill touches **one** block per layer: 0.51 GB total instead of 4.19 GB. Frees **3.7 GB** for experts,
  which is most of the 5x win already measured, with the full context still reachable.
- At 262k the full 8 blocks would be allocated, costing the same 4.19 GB as today — but only if something fills it.
- No copying on growth. A new block is an independent allocation; nothing is moved, nothing is invalidated.

**Addressing.** A key index becomes a (block, offset) pair:

    blk = key >> 15            // 32768 tokens per block
    off = key & 32767
    k_addr = kbase[blk] + (off * nkv + kh) * HD        // and /2 for packed f16 reads, /4 for int8 quads

`kbase[]` is a per-layer array of block base addresses, at most 8 entries, passed by pointer in the existing push
constants. Indirection cost is not a concern on this card: measured block-table walks retain 99.8-100 % of sequential
bandwidth down to 4 KB blocks, and these are 32k-token blocks.

## 3. What changes

**Host (`crates/vulkan/src/sage.rs`)**

- Replace the single `kc`/`vc`/`vs` slices per layer with `kblk: Vec<Slice>`, `vblk: Vec<Slice>`, `sblk: Vec<Slice>`,
  plus `n_kv_blocks: usize`.
- `fn kv_ensure(&mut self, need: usize) -> Result<()>`: allocate blocks until `need <= n_kv_blocks * 32768`. Allocate
  K, V and scales for the new block on every attention layer, then upload the updated base-address arrays.
- Call it at the top of `prefill_stage` and `step_stage` with `pos + n`.
- Sizing that depends on `max_ctx` today (`nch`, `sp_score`, `sp_sel`, sparse `pages`) keeps using `max_ctx`, because
  those are index spaces, not allocation sizes. This is the mistake `SAGE_KV_CAP` made: it shrank the index-space
  scratch along with the allocation.

**Shaders** — every place that turns a key index into an address:

- `p_attn.comp`: the K read in the staging loop and the V read in the PV loop.
- `p_attn_prep` / the KV append path: the writes.
- `attn_partial.comp`: decode attention reads.
- `p_sp_score` / `p_sp_page`: sparse page scoring and selection (only when `SAGE_SPARSE=1`).

Each gets a `U32 kbases` push-constant pointer and two extra lines per access. Mechanical, but it touches the four
hottest kernels, so it is the part that needs the most care.

## 4. The collision at full context, and what to do about it

4.19 GB of KV plus 12.06 GB of expert weights does not fit in 15.35 GiB. At 262k something must live in host memory.
Two honest options:

- **Evict experts** when a new KV block cannot be allocated. The engine already tracks `resident: Vec<Vec<bool>>` and
  keeps host copies, so this is flag-flipping plus a host-to-VRAM upload of the evicted set.
- **Evict cold KV blocks** to host and fetch them on selection. Only sensible with sparse attention, where cold blocks
  are rarely touched.

Recommendation: evict experts, because the expert working set per layer is small (~206 of 256) and routing skews, so
the eviction cost is bounded and already characterised (the 6.32 s vs 24.78 s measurement *is* that cost curve).

## 5. Validation

1. `cargo test --workspace` (52 tests) — no change expected.
2. Prefill output must be identical to the current build at ctx 8192, where one block covers the whole prompt. Compare
   generated tokens over a 64-token generation, not just the first row.
3. A run that actually crosses a block boundary: prompt of 40k tokens, confirm block 2 is allocated and that logits
   for the first 32k tokens are unchanged.
4. A 262k fill: confirm 8 blocks allocate, VRAM stays within budget, and prefill throughput at 262k is measured and
   reported rather than assumed.

## 6. Relationship to sparse attention

Independent, and both are wanted.

- **Paging** decides where keys live. No quality cost.
- **Sparse attention** decides which keys are attended. This model is dense-trained, so it is an approximation with a
  measured price (`SPARSE-PORT.md`: KL 0.0001 at full budget, 0.0011 at FRAC 0.5 at 261k). It is off by default
  (`SAGE_SPARSE` unset), so every measurement so far is dense. Its 64k-key floor makes it a no-op below 128k keys,
  so it does nothing for a 7k-token prefill either way.

Sparse is where long-context work gets cheaper, because it cuts both compute and KV traffic. Paging is where the
memory goes. Do paging first: it is lossless and it is what the 18 s measurement is asking for.
