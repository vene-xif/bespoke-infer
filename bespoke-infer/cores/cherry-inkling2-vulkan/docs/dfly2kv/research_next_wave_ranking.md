# Next-wave lever ranking — cherry-inkling2-vulkan prefill, main @ 9051c61

## Baseline (AUX_PROF, 4096 tok, 1.86 s / 2202 tok/s)

| bucket | ms | % of 1860 |
|---|---:|---:|
| gemm_gu_situ_q8 | 658.7 | 35.4 |
| gemm_down | 287.2 | 15.4 |
| attn_pf | 229.5 | 12.3 |
| dense GEMMs (q/gate/o/k/v/xq2) | 295.0 | 15.9 |
| non-GEMM (mix, ctrl, conv, qkvr, router, merge, x_quant) | 340.0 | 18.3 |
| other/overhead | ~49.6 | 2.7 |

Quality state: KL 0.003475, gate 0.0055, headroom +0.002025; spec-check 0/128; MoE-down opt is bitwise exact.

## Ranked levers (realistic ms on 4096-tok prefill)

| rank | lever | target ms | realistic save | risk | status / gate |
|---:|---|---:|---:|---|---|
| 1 | dense Q8 regx (xq2 transpose, Wave D) | 295.0 dense wall | 15-20 ms (0.8-1.1%) | medium: 160 VGPR cap, 3-WG occupancy, producer barrier | static gates green; GPU selftest + ABBA pending. Default 0. |
| 2 | gemm_down TK=64 + LUT/pre-mask (L-062) | 287.2 | 3-7 ms (0.2-0.4%) down only | medium: TDR root cause fixed; needs shaderstats + ABBA | static gates green; opt-in bit 26. LUT/pre-mask/aux1 hoist already unconditional. |
| 3 | qkvr 4-row/grid trim (Wave E) | 31.2 | up to 8 ms (0.4%) | low-medium: head remap, 48-row grid contract | static gates green; opt-in bit 25. |
| 4 | attn_pf int8 QK on top of PV-f16 | 229.5 | 10-25 ms (0.5-1.3%) **[INFERENCE]** | high: Q/K quantization quality likely eats the +0.0020 KL; no v_dot path in attn_pf; lowreg staging already rejected (+6.9/+62.7 ms) | no implementation yet; do not start without quality model. |
| 5 | remaining non-GEMM fusions (ctrl_down, conv, ctrl, x_quant) | 340.0 | 5-15 ms (0.3-0.8%) | medium: conv_pf_fused and x_quant3 already rejected (+200/+30 ms); ctrl_down may be the only live target | Tier 2 winners already adopted (-20 ms); losers removed. |
| 6 | wider NVFP4 down loads / SoA / register-resident X | 287.2 | 5-15 ms (0.3-0.8%) **[INFERENCE]** | medium-high: down is NVFP4, not Q8; regx path does not apply directly; needs new producer | speculative; no record yet. |
| 7 | algorithmic attention (sparse/QSA at prefill) | 229.5 + merge | potentially >50 ms | high quality risk; sparse decode was rejected on speed (0.83x) | not a kernel lever; separate quality decision. |

## Lever notes

- attn_pf: packed f16 QK saved -33 ms; adding PV accumulation changed 229 -> 228 ms, i.e. the remaining ~229 ms is mostly K/V staging and softmax, not dot FMAs. int8 QK would have to attack K/V reads or softmax; the rejected lowreg path showed relb reads are Infinity-Cache resident, so LDS staging bought nothing. Treat int8 QK as a quality-gated experiment, not a default.
- gemm_down: the LUT/pre-mask/aux1 hoist is already in the shader and bit-exact; only TK=64 is opt-in. The TDR post-mortem fixed the guard, so the remaining blocker is measurement, not correctness.
- non-GEMM: Tier 2 already promoted mix_fused, ctrl_gf_fused, router_mrow (-20 ms, KL 0). The rejected arms (ctrl_gemm, x_quant3, conv_pf_fused, attn_pf RT=42) should stay dead.
- dense regx is the largest single unshipped kernel lever, but it is still static-only: 2304 OpSDot in both arms and 23,003,200 B arena. Gate: REGX LDS <=9248 B, VGPR <=160, 0 spills/scratch, ABBA >=10 ms.

## True ceiling distance

Current 1.86 s. Hardware ideal for all linear GEMMs at the int8 ceiling is 564 ms for 4096 tok, but this model's MoE uses IQ3_XXS/IQ4_NL, so that is an unattainable lower bound, not a plan. A realistic floor is roughly 1.0-1.15 s: GEMMs ~0.75-0.90 s after format limits, attn_pf ~0.12-0.18 s, non-GEMM ~0.25-0.30 s. That leaves 0.6-0.8 s (32-43%) of headroom, of which only ~40-70 ms is covered by currently queued, low-risk kernel levers. The rest requires either algorithmic attention changes or accepting IQ-format bandwidth limits.

## Recommendation

Ship the three pending opt-ins (dense regx if ABBA passes, gemm_down TK=64 if shaderstats/ABBA pass, qkvr trim if ABBA passes) as one wave: combined realistic gain 26-35 ms (1.4-1.9%), pushing 1.86 s -> ~1.82-1.83 s. Do not pursue int8 QK or conv_pf_fused/x_quant3 again unless a new quality/bandwidth model justifies reopening their dead-end rows. After that wave, the next meaningful jump is algorithmic (prefill sparse attention), not kernel micro-optimization.