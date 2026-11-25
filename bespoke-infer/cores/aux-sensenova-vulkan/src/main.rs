//! aux-sensenova-vulkan: tensor inventory of the pinned SenseNova-Loop-9B v3 GGUF (other phases not built yet).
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
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Inventory { model, out } => inventory::run(&model, &out),
    }
}
