//! aux-inkling2-vulkan: forward (oracle logits), bench, serve.

use anyhow::{Context, Result};
use bespoke_aux_inkling2::engine::{Batch, Engine};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[arg(long, default_value = "/home/vene/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf")]
    model: PathBuf,
    /// PCI addresses of card A (x16) and card B (x4)
    #[arg(long, default_value = "06:00.0")]
    card_a: String,
    #[arg(long, default_value = "05:00.0")]
    card_b: String,
    /// KV pool pages per card (default: all free VRAM)
    #[arg(long)]
    pool_pages: Option<usize>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Mat-vec bandwidth benchmark on one device.
    BenchMmv {
        #[arg(long, default_value = "06:00.0")]
        device: String,
    },
    /// Kernel self-tests against CPU references on one device.
    Selftest {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, default_value = "")]
        filter: String,
    },
    /// Logits for every position of a token file (u32 LE), written as f32 [positions, vocab_used].
    Forward {
        tokens: PathBuf,
        out: PathBuf,
        #[arg(long, default_value_t = 64)]
        chunk: usize,
        /// only the last position's logits (prefill speed runs)
        #[arg(long)]
        last_only: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::BenchMmv { device } => {
            let m = bespoke_aux_inkling2::model::Model::open(&cli.model)?;
            bespoke_aux_inkling2::selftest::bench(&m, &device)?;
        }
        Cmd::Selftest { device, filter } => {
            let m = bespoke_aux_inkling2::model::Model::open(&cli.model)?;
            bespoke_aux_inkling2::selftest::run(&m, &device, &filter)?;
        }
        Cmd::Forward { tokens, out, chunk, last_only } => {
            let raw = std::fs::read(&tokens).context("tokens")?;
            let toks: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let t0 = std::time::Instant::now();
            let mut e = Engine::new(&cli.model, [&cli.card_a, &cli.card_b], 1, cli.pool_pages)?;
            eprintln!("loaded in {:.1}s, {} KV pages", t0.elapsed().as_secs_f64(), e.npages());
            let pages: Vec<u32> = (0..(toks.len().div_ceil(256)) as u32).collect();
            anyhow::ensure!(pages.len() <= e.npages(), "prompt too long for the pool");
            e.set_pages(0, &pages);
            e.reset_res(0)?;
            let mut f = std::fs::File::create(&out)?;
            use std::io::Write;
            let t1 = std::time::Instant::now();
            for (ci, ch) in toks.chunks(chunk).enumerate() {
                let p0 = ci * chunk;
                let last = p0 + ch.len() == toks.len();
                let outs = if last_only { if last { vec![ch.len() - 1] } else { vec![] } } else { (0..ch.len()).collect() };
                let b = Batch { rows: ch.iter().enumerate().map(|(i, &t)| (0usize, (p0 + i) as u32, t)).collect(), outs };
                let lg = e.run(&b)?;
                for row in lg {
                    let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                    f.write_all(&bytes)?;
                }
            }
            eprintln!("{} positions in {:.2}s", toks.len(), t1.elapsed().as_secs_f64());
            if e.prof {
                let mut v: Vec<_> = e.profile.iter().collect();
                v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
                for (k, (ns, c)) in v.iter().take(30) {
                    eprintln!("{k:16} {:9.2} ms {c:7}", ns / 1e6);
                }
            }
        }
    }
    Ok(())
}
