//! aux1 Inkling 2 Mini engine (SPEC.md): two RX 580s split at physical layer 12, elastic paged KV pool, host tier,
//! pipelined microbatches.

pub mod engine;
pub mod gpu;
pub mod kv;
pub mod model;
pub mod selftest;
pub mod tables;
pub mod tune;

pub mod spirv {
    include!(concat!(env!("OUT_DIR"), "/spirv.rs"));
}
