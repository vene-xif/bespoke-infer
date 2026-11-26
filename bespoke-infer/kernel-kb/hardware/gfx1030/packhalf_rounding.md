# gfx1030 (Mesa RADV): `packHalf2x16` rounds f32 -> f16 toward zero, not to nearest

The self-test oracle for the KV quantizers (cherry engine LOG L-007, `selftest.rs` `kv_check`) byte-compares the
`kvq` shader's f16 scales against a CPU model. With an exact round-to-nearest-even CPU model, every scale sat
**one f16 LSB above** the GPU's value (46/48 cells differing on the q8_0 case alone). Switching the CPU model to
round-toward-zero made all seven formats byte-exact. Mesa RADV on `gfx1030` lowers `packHalf2x16` to `v_cvt_pkrtk_f16_f32`
variants whose f16 conversion truncates; GLSL's `packHalf2x16` is explicitly "low precision" and leaves the rounding
mode to the implementation, so this is legal — but it is not the RNE a CPU reference tends to assume.

Consequences:
- Scale `d = amax / 127` of a positive float is stored as `trunc16(d)` (magnitude rounded toward zero).
- The stored f16 is then **unpacked exactly** (`unpackHalf2x16`) for dequantization, so quantize/dequantize is
  self-consistent; only cross-implementation byte equality is affected.
- CPU models of quantizers that must match byte-for-byte (self-tests, golden fixtures) must truncate on this card.
- Do not "fix" this by hand-rolling RNE packs in shaders: an explicit bit-level RNE pack costs extra ALU and only
  matters if bytes must be portable across drivers.

Verified 2026-11-25, Mesa 24.x RADV NAVI21, `glslc -O --target-env=vulkan1.3`.
