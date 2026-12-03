# Spec Red-Team Pass 1 — Control Flow, Barriers, Races, Bounds & Edge Cases

Spec audited: `scratch/spec_pf_moe_dequant_valu.md`. Shaders: `gemm_mmq_v5.comp`, `gemm_mmq_gu_q8.comp` (cherry-inkling2-vulkan). No repo files changed.

## BLOCKER

### B1 — IQ4_NL "1-byte LUT" decode (spec recipe A, lines 60–65) is not bit-exact as written

Spec recipe A defines

```glsl
shared uint IQ4NL_B[256];   // init packs codebook[low nibble] | (codebook[high nibble] << 8)
...
uint sh = hh == 0u ? 0u : 4u;
wp[k4] = int(IQ4NL_B[(b32h(q + 4u * k4) >> (sh + 8u * k4)) & 255u]);
```

but the current decode (`v5.comp:298–308`) builds a **32-bit packed word of four i8 values** from four input bytes, selecting one nibble (`sh = 0` or `4`) from each byte:

```glsl
uint v = b32h(q + 4u * k4);   // 4 input bytes
b0 = codebook[(v >> (sh+0 )) & 15];   // byte 0
b1 = codebook[(v >> (sh+8 )) & 15];   // byte 1
b2 = codebook[(v >> (sh+16)) & 15];   // byte 2
b3 = codebook[(v >> (sh+24)) & 15];   // byte 3
wp[k4] = b0 | (b1<<8) | (b2<<16) | (b3<<24);
```

The proposed line indexes `IQ4NL_B` with `(v >> (sh + 8*k4)) & 255u`. For `sh == 4` that shift crosses the byte boundary, so the index is not a single input byte; and a 256-entry table can only encode **two** codebook values (16 bits), not the four (32 bits) that `wp[k4]` must carry. One SMEM read therefore cannot reproduce the current packed word. Adopting recipe A verbatim would silently change every `wp[k4]` and fail the 0-bit-diff gate.

**Fix (choose one):**
- Drop candidate 12 and keep candidate 11 alone (see M1), or
- Redesign decode to issue four byte-LUT reads and pack explicitly:

```glsl
uint v = b32h(q + 4u * k4);
uint b0 = IQ4NL_B[(v >> 0 ) & 255u];
uint b1 = IQ4NL_B[(v >> 8 ) & 255u];
uint b2 = IQ4NL_B[(v >> 16) & 255u];
uint b3 = IQ4NL_B[(v >> 24) & 255u];
uint m = (sh == 0u) ? 0xFFu : 0xFF00u;   // keep the selected nibble's byte
wp[k4] = int(((b0 & m) >> sh) | (((b1 & m) >> sh) << 8u)
           | (((b2 & m) >> sh) << 16u) | (((b3 & m) >> sh) << 24u));
```

and re-measure VALU (the claimed 18→2 and ~128 VALU/row-half are not attainable with a single read).

The LDS arithmetic itself (+960 B, `16 → 256` entries) is correct; only the decode is broken.

## MAJOR

### M1 — Candidate 11 ("uint pre-masked codebook") is marked subsumed by 12, but 12 is broken

`v5.comp:47,575–576`: `shared int IQ4NL[16]` init stores `int(uintBitsToFloat(...))`. Promote candidate 11 to a standalone, sound lever: change to `shared uint IQ4NL[16]`, init `IQ4NL[t] = uint(int(uintBitsToFloat(U32(p.tabs).v[T_IQ4NL + t]))) & 255u;`, and drop the four `& 255u` in decode (`v5.comp:303–306`). Bit-exact (same two's-complement low byte), 0 LDS change. This is the safe replacement if M1/B1 blocks candidate 12.

### M2 — TK=64 K-tail staging guard can read out of bounds when `kspan` is not a multiple of TK

RAW=0 path (`v5.comp:616–621`) and RAW=1 path (`v5.comp:597–610`) gate the next tile with

```glsl
if (k0 + TK < end) stage(k0 + TK, nb);
```

`stage()` decodes a full `TK`-weight tile starting at `k0+TK`. If `end - (k0+TK) < TK`, that tile extends past `K` and reads garbage weights (no K-bound check exists in `stage32`). For the down path `K=2304`, `KS=1`, `TK=64`: `2304 % 64 == 0`, so safe. But the spec's "enable tk=64 only for fmt 10/11 down with `t.k() % 64 == 0`" only checks the top-level K, not `kspan = K/KS`. 

**Fix:** either require `kspan % TK == 0` in the engine (and document it), or tighten the guard to `if (k0 + 2u*TK <= end) stage(k0 + TK, nb);` (and the RAW=1 equivalents) so a partial tail tile is never staged. Also applies to TK=32.

### M3 — IQ2_XXS aux1 hoist is bit-exact but the spec's "before the l2 loop" scope leaves one redundant read

`gu_q8.comp:328–341`: `aux1` is read at line 330 **inside** the `l2` loop (twice per `h`) and again at line 340 for `wsc`. The offsets match (`aoff + 4u` == `base + 8*ib + 4u`), so hoisting is sound and bit-exact. However, hoisting only before `l2` (as recipe C states) still leaves one read per `h` iteration, because `wsc` is computed per `h`. Since `aux1 >> 28` (the scale) and `sg`'s `aux1 >> (7*l)` are both invariant in `h` only through `l`, and `wsc` is `h`-independent (IQ2_XXS is not `HALF_SCALE`), the read can be hoisted **once per stage call**.

**Fix:** move `uint aux1 = iq2_rd32(blk, r, base + 8u * ib + 4u);` above the `for (h)`/`l2` loops, reuse for `sg` and `wsc`, delete both inner reads. Bit-exact.

## MINOR

### m1 — FP4_HI deletion touches exactly three sites (safe, no other references)

`v5.comp:45` (decl), `v5.comp:102` (`fp4_packed4`), `v5.comp:573` (init). Grep confirms no other use. Deletion is safe; `fp4_packed4` becomes

```glsl
return FP4_LO[b0] | (FP4_LO[b1] << 16);
```

(`FP4_LO` is `shared int`; bitwise shift of a value whose low 16 bits hold two 8-bit fields, no overflow beyond bit 31.)

### m2 — ue4m3 LUT GPU-init barrier uniformity is sound (verified, no issue)

`v5.comp:570–574` init guarded by `FMT == FMT_NVFP4 && t < 256u`. `FMT` is a specialization constant, and `t < 256u` is true for every lane (local size 256), so control flow is uniform. Init happens after the WG-level early returns (`v5.comp:536,545,548`), which are themselves uniform (MOE item index, `g_off`, `m0` are WG-uniform), so a WG that survives to init has all 256 threads present. The first `barrier()` after init (`v5.comp:613` RAW=0 / `:582` RAW=1) publishes `UE4M3` before `stage()` reads it. Bit-exact by construction: init calls the identical `ue4m3()` (`dq.glsl:40–46`) on the same byte input, so each LUT entry equals the inline result bit-for-bit. Subnormals (`e==0`: `m * exp2(-9.0)`), zero (`x==0u`), and `0x7Fu` (returns 0.0) are all handled by the existing branches; max byte 255 maps to `(1+7/8)*exp2(8)*0.5`. No change needed — but keep init in the shader; moving it to host tables would break bit-exactness against RADV `v_exp2_f32`.

### m3 — FP4_HI deletion + ue4m3 LUT net LDS is exactly as the spec table states

fmt 11 TK32: `−1024` (FP4_HI) `+1024` (UE4M3[256] float) = 0 net → 16,896 B. fmt 11 TK64 → 31,744 B (1,024 B headroom). fmt 10 is unaffected by recipe B (ue4m3 not used). Arithmetic confirmed.

### m4 — IQ4_NL byte-LUT LDS arithmetic is correct, but the resulting tile is tight

If candidate 12 were fixed (B1), `shared int IQ4NL[16]` (64 B) → `shared uint IQ4NL_B[256]` (1,024 B) is +960 B, giving fmt 10 TK64 = 28,672 B, exactly the IQ2 gate value (v5 gate is 32,768 B, so still legal). Compiler padding could push it over; the `shaderstats` LDS gate in verification step 2 catches this. Not a spec error.

### m5 — gu_q8 ue4m3 LUT (spec §B) needs an explicit init recipe

Spec says the same LUT is legal in `gu_q8.comp` fmt 11 (`FP4_LUT` init at `:520–524`, use at `:295`). The current init is only `if (FMT == FMT_NVFP4 && t < 16u) FP4_LUT[t] = ...` (16 entries). A 256-entry `UE4M3` LUT requires a separate `if (FMT == FMT_NVFP4 && t < 256u) UE4M3[t] = ue4m3(t);` and a `shared float UE4M3[256]` declaration. The existing barrier at `gu_q8.comp:532` (RAW=1) / `:568` (RAW=0) already publishes it after init, so no new barrier is needed, but the spec's recipe should state the init line and the 14,920 → 15,944 B LDS delta.

### m6 — v5 default `TK = 64` (constant_id 4 default) vs. engine-specialized `TK = 32`

`v5.comp:14` defaults TK to 64 while the engine specializes 32 for down (`spec §baseline`). If a path ever runs the unspecialized default with K=2304, TK=64 is still safe (2304 % 64 == 0); no bounds issue. Document the specialization requirement in the spec to avoid confusion.

### m7 — Candidate 11/12 interaction with `IQ4NL` init and barrier

Current init `v5.comp:575–576` runs `t < 16u`. If the 256-entry LUT is adopted (after fixing B1), init must become `t < 256u` and write `IQ4NL_B[t]` from `T_IQ4NL + (t & 15u)` / `+ (t >> 4u)`. All 256 lanes participate; uniform (see m2). No new barrier needed beyond the existing one.

## Verified OK

- **FP4_HI == FP4_LO identity**: confirmed at `v5.comp:570–573` (`FP4_HI[t] = FP4_LO[t]`); deletion is safe with the `fp4_packed4` update (m1).
- **ue4m3 LUT**: barrier uniformity and bit-exactness vs `exp2` hold (m2); subnormals/zero/max covered.
- **IQ2_XXS aux1 hoist**: bit-exact (same offset `base + 8*ib + 4`); only scope optimization remains (M3).
- **Down v5 TK=64 barrier reduction**: RAW=0 path has one `barrier()` per TK iteration (`v5.comp:620`), so 72 → 36 for K=2304; LDS table values (27,712 / 28,672 / 31,744 B) confirmed by direct array-size arithmetic. No VALU change, `dots()` still flushes q=0 then q=1.
- **NVFP4 (fmt 11) and IQ4_NL (fmt 10) K-tail**: safe for K=2304, TK=64 (2304 % 64 == 0); latent risk for non-divisible `kspan` (M2).

## Bottom line

The spec's only correctness-breaking item is **B1** (IQ4_NL byte-LUT decode cannot be bit-exact as written). Fix B1 before any implementation of candidate 12, or fall back to the sound candidate 11 (M1). All other GO items (ue4m3 LUT, FP4_HI deletion, IQ2_XXS aux1 hoist, TK=64) are control-flow- and barrier-safe for the stated K values; M2 (K-tail guard) and M3 (aux1 hoist scope) are the remaining code-quality items.