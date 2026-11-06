# LOG: exl3 (CPU reference)

> Progress artifact (DESIGN §5.4a). Append-only.

## Summary of closed paths

None.

---

## L-001 · Cross-bitrate decode check on Flash Next

- **Date:** 2026-11-06
- **Change:** First implementation: codebooks (plain, mcg, mul1 with emulated `__hadd` / `__hfma` rounding),
  bitstream windows (integer K: step p ends at (p+1)·K; half-integer KA+0.5: odd steps end at (p+1)/2·(2KA+1), even
  at p/2·(2KA+1)+KA), MSB-first over little-endian u16 pairs, `tensor_core_perm`, 128-block Hadamard sandwich.
- **Hypothesis:** decoding the same tensor from `turboderp/Qwen3.8-Flash-Next-exl3` 3.68bpw_h6_ng8 and 6.05bpw_h6_ng6
  gives cosine close to 1 (both approximate one BF16 tensor); a wrong decode gives ~0.
- **Setup:** cherry, 5 tensors fetched by HTTP range (`tools/fetch_tensors.py`).
- **Result:**

  | tensor | shape | K (3.68 / 6.05) | cosine | rel RMS diff |
  |---|---|---|---|---|
  | layers.0.linear_attn.out_proj | 6144×2560 | 7 / 8 | 0.99988 | 0.0156 |
  | layers.3.self_attn.o_proj | 6144×2560 | 7 / 8 | 0.99993 | 0.0121 |
  | layers.5.experts.17.down_proj | 640×2560 | **3.5** / 6 | 0.99511 | 0.0987 |
  | layers.5.experts.17.gate_proj | 2560×640 | **3.5** / 6 | 0.99440 | 0.1057 |
  | layers.20.shared_expert.up_proj | 2560×640 | 7 / 8 | 0.99994 | 0.0112 |

  RMS of both decodes agree to 3 digits. Finding: the self-calibrated quant puts dense / shared tensors at 7 bits and
  routed experts at 3.5 bits.
- **Verdict:** ADOPTED
- **Why:** integer and half-integer paths and the mul1 codebook are validated. The error sizes match the bitrates.
- **Reopen if:** a bit-exact comparison with exllamav3 (O3) disagrees.
- **Commit:** (this commit)
