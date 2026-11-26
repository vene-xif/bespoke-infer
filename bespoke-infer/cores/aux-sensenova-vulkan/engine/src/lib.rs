//! SenseNova-Loop-9B v3 engine (SPEC.md): one RX 580, looped layers, per-model specialized kernels.
//! Also hosts the Vulkan runtime and hardware ceiling probes used to budget those kernels.

pub mod gpu;
pub mod inventory;
pub mod weights;
pub mod pools;
pub mod probe;
pub mod matvec;
pub mod gemm;
pub mod tables;
pub mod selftest;
pub mod selftest_gemm;
pub mod gdn;
pub mod attn;
pub mod ffn;
pub mod layer;
pub mod mhc;
pub mod head;
pub mod model;
pub mod prefill;
pub mod forward;
pub mod progress;
pub mod hang_probe;
pub mod spirv {
    include!(concat!(env!("OUT_DIR"), "/spirv.rs"));
}
