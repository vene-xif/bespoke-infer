//! cherry Inkling 2 Mini engine (SPEC.md): one RX 6900 XT (gfx1030) running the whole forward pass in a single
//! command buffer, elastic paged KV pool, host tier.

pub mod engine;
pub mod gpu;
pub mod kv;
pub mod model;
pub mod dspark;
pub mod park;
pub mod qsa;
pub mod selftest;
pub mod tables;
pub mod tune;
pub mod vision;

pub mod spirv {
    include!(concat!(env!("OUT_DIR"), "/spirv.rs"));
}
