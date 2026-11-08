//! Skeleton core: Qwen3.5 on Vulkan (DESIGN 1b.3, docs/recipe/PLAYBOOK.md bootstrap milestones).
//! `forward`: run reference cases and write logits in the oracle layout (milestone 2).
//! `check-hidden`: compare per-layer hidden states with a transformers dump (bring-up aid).

mod model;

use anyhow::{bail, Context, Result};
use bespoke_sdk_vk::Vk;
use bespoke_sdk_weights::Checkpoint;
use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Cli {
    /// Vulkan device name filter.
    #[arg(long, default_value = "")]
    device: String,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run reference cases token by token and write logits (`manifest.json` + `<case>.f32`).
    Forward {
        #[arg(long)]
        model: PathBuf,
        /// Reference set directory (reads `all-cases.json`).
        #[arg(long)]
        refs: PathBuf,
        /// Comma-separated case ids (default: all).
        #[arg(long)]
        cases: Option<String>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Per-layer max / mean abs error vs `refs/hidden/<case>.f32` (from refs/qwen35-0.8b/dump_hidden.py).
    CheckHidden {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        refs: PathBuf,
        #[arg(long)]
        case: String,
    },
}

fn read_cases(refs: &std::path::Path) -> Result<Vec<(String, Vec<u32>)>> {
    let v: Value = serde_json::from_slice(&std::fs::read(refs.join("all-cases.json")).context("all-cases.json")?)?;
    Ok(v["cases"]
        .as_array()
        .context("cases")?
        .iter()
        .map(|c| (c["id"].as_str().unwrap().to_owned(), c["token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()))
        .collect())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let vk = Vk::new(&cli.device)?;
    eprintln!("device: {}", vk.name);
    match cli.cmd {
        Cmd::Forward { model, refs, cases, out } => {
            let want: Option<Vec<String>> = cases.map(|c| c.split(',').map(str::to_owned).collect());
            let cases: Vec<_> = read_cases(&refs)?.into_iter().filter(|(id, _)| want.as_ref().is_none_or(|w| w.contains(id))).collect();
            if cases.is_empty() {
                bail!("no matching cases");
            }
            let ctx = cases.iter().map(|c| c.1.len()).max().unwrap();
            let ck = Checkpoint::open(&model)?;
            let t0 = Instant::now();
            let mut m = model::Model::load(&vk, &ck, ctx)?;
            eprintln!("loaded in {:.1} s (ctx {ctx})", t0.elapsed().as_secs_f64());
            std::fs::create_dir_all(&out)?;
            let vocab = m.cfg.vocab;
            let mut manifest = vec![];
            for (id, ids) in &cases {
                m.reset();
                let mut f = std::io::BufWriter::new(std::fs::File::create(out.join(format!("{id}.f32")))?);
                let t = Instant::now();
                for (pos, &tok) in ids.iter().enumerate() {
                    m.step(&vk, tok, pos)?;
                    let row: Vec<f32> = m.logits.read(0, vocab);
                    for x in &row {
                        f.write_all(&x.to_le_bytes())?;
                    }
                }
                f.flush()?;
                let dt = t.elapsed().as_secs_f64();
                eprintln!("{id}: {} tokens, {:.1} s ({:.1} t/s)", ids.len(), dt, ids.len() as f64 / dt);
                manifest.push(json!({"id": id, "logits_file": format!("{id}.f32"), "shape": [ids.len(), vocab],
                    "positions": (0..ids.len()).collect::<Vec<_>>()}));
            }
            let mf = json!({"engine": "skeleton-qwen35-vulkan", "model": model, "cases": manifest});
            std::fs::write(out.join("manifest.json"), serde_json::to_vec_pretty(&mf)?)?;
        }
        Cmd::CheckHidden { model, refs, case } => {
            let ids = read_cases(&refs)?.into_iter().find(|c| c.0 == case).context("case not found")?.1;
            let shape: Value = serde_json::from_slice(&std::fs::read(refs.join("hidden").join(format!("{case}.json")))?)?;
            let n_l = shape["shape"][0].as_u64().unwrap() as usize;
            let raw = std::fs::read(refs.join("hidden").join(format!("{case}.f32")))?;
            let r: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let ck = Checkpoint::open(&model)?;
            let mut m = model::Model::load(&vk, &ck, ids.len())?;
            let h = m.cfg.hidden;
            let np = ids.len();
            // err[l] = (max abs err, sum abs err, sum abs ref) over all positions
            let mut err = vec![(0f32, 0f64, 0f64); n_l];
            for (pos, &tok) in ids.iter().enumerate() {
                m.step(&vk, tok, pos)?;
                let got: Vec<f32> = m.hidden.read(0, n_l * h);
                for (l, e) in err.iter_mut().enumerate() {
                    let rr = &r[(l * np + pos) * h..(l * np + pos + 1) * h];
                    let gg = &got[l * h..(l + 1) * h];
                    for (a, b) in rr.iter().zip(gg) {
                        e.0 = e.0.max((a - b).abs());
                        e.1 += (a - b).abs() as f64;
                        e.2 += a.abs() as f64;
                    }
                }
            }
            for (l, e) in err.iter().enumerate() {
                println!("layer {l:2} ({}): max abs err {:.3e}, mean rel err {:.3e}", if l == 0 { "embed" } else if m.cfg.full_attn[l - 1] { "attn" } else { "gdn " }, e.0, e.1 / e.2);
            }
        }
    }
    Ok(())
}
