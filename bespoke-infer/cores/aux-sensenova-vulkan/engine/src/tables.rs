//! Codebook buffer for the dequantization kernels (layout in `shaders/dq.glsl`), built from the SDK's ggml tables.
//! The same device-buffer technique as aux-inkling2's `tables.rs`: a dynamically indexed GLSL const array would
//! spill to per-thread scratch on gfx803 (kernel-kb/hardware/gfx803/compiler-scratch.md).

use bespoke_sdk_weights::gguf_tables::*;

pub fn words() -> Vec<u32> {
    let mut w = Vec::with_capacity(4000);
    let push64 = |w: &mut Vec<u32>, t: &[u64]| {
        for &v in t {
            w.push(v as u32);
            w.push((v >> 32) as u32);
        }
    };
    push64(&mut w, &IQ2XXS_GRID);
    assert_eq!(w.len(), 512);
    push64(&mut w, &IQ2XS_GRID);
    assert_eq!(w.len(), 1536);
    push64(&mut w, &IQ2S_GRID);
    assert_eq!(w.len(), 3584);
    w.extend(IQ3XXS_GRID.iter().copied());
    assert_eq!(w.len(), 3840);
    w.extend(KSIGNS_IQ2XS.iter().map(|&v| v as u32));
    assert_eq!(w.len(), 3968);
    w.extend(KVALUES_IQ4NL.iter().map(|&v| (v as f32).to_bits()));
    w.extend(KVALUES_MXFP4.iter().map(|&v| (v as f32).to_bits()));
    assert_eq!(w.len(), 4000);
    w
}
