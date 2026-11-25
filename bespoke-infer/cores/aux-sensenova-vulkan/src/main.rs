//! aux-sensenova-vulkan: tensor inventory and Vulkan hardware ceiling probes for the pinned SenseNova model.
use anyhow::Result;
use bespoke_aux_sensenova::inventory;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "aux-sensenova-vulkan", about = "SenseNova-Loop-9B v3 on one RX 580")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List every GGUF tensor in markdown and answer the loop-storage / GPU-bytes / quant-type questions.
    Inventory {
        #[arg(long, value_name = "GGUF")]
        model: PathBuf,
        #[arg(long, value_name = "MD")]
        out: PathBuf,
    },
    /// Streaming VRAM read bandwidth of one device.
    MemBw {
        #[arg(long, default_value = "06:00.0")]
        device: String,
    },
    /// fp32 multiply-add throughput; --variant selects fma(), plain multiply-add, GEMM-style MAC, or all.
    FmaPeak {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, value_parser = ["fma", "mad", "mac"])]
        variant: Option<String>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Inventory { model, out } => inventory::run(&model, &out),
        Cmd::MemBw { device } => bespoke_aux_sensenova::probe::membw(&device),
        Cmd::FmaPeak { device, variant } => bespoke_aux_sensenova::probe::fma_peak(&device, variant.as_deref()),
    }
}
