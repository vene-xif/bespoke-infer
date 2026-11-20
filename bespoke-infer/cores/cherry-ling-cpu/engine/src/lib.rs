//! Ling-3.0-tiny (`bailingmoe3`) CPU engine for CHERRY, in the VENE and Sage cores' shape:
//! this crate owns the GGUF weights, KDA + MLA sequence state, and the decode / prefill step program.
//! The binary in `src/main.rs` only parses arguments and serves the SDK contract.

pub mod model;

pub use model::{Config, LayerKind, Model, Opts};
