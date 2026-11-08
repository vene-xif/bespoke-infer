//! Core SDK, Vulkan backend: device + runtime (cribbed from the old engine) and the baseline block set
//! (DESIGN 1b.3: generic, shape-configured, correct before fast). Activations f32, weights f16, KV f16.

pub mod blocks;
pub mod device;
pub mod rt;

pub use blocks::Blocks;
pub use device::Vk;
pub use rt::{Arena, Pipe, Place, Push, Rec, Slice};

pub mod spirv {
    include!(concat!(env!("OUT_DIR"), "/spirv.rs"));
}
