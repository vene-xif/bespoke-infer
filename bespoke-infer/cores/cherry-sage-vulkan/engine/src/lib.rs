//! Sage A1.5 engine for CHERRY, in the VENE core's shape: this crate owns the weights, the sequence state and the
//! decode / prefill graphs. The binary in `src/main.rs` only parses arguments and serves the SDK contract.
//!
//! The Vulkan pipeline itself still lives in `crates/vulkan` (`sage.rs`, the pre-core engine). Moving the runtime into
//! `sdk/vk` is a later step; wrapping it here keeps the core's boundary in place meanwhile.

pub mod model;

pub use model::{Model, Opts};
