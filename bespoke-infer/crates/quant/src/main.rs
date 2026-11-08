//! `bespoke-quant`: the Bespoke quant kit (WORKPLAN Phase 3). A reusable tool, grown one subcommand at a time.
//!
//! - `q4l-error`: weight-reconstruction error of CPU-tier Q4L encodings vs BF16 for sample experts, next to the
//!   model's current EXL3 encoding of the same experts (first quality read on the CPU format, WORKPLAN 3.5).

use anyhow::{ensure, Context, Result};
use bespoke_cpu::{Q4Mat, IQ4NL};
use bespoke_model::Checkpoint;
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Bespoke quant kit")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Relative weight error (Σ(Ŵ−W)² / ΣW²) of Q4L variants and the current EXL3 encoding, per expert matrix.
    Q4lError {
        /// BF16 checkpoint (fused `experts.gate_up_proj` [E, 2I, H] and `experts.down_proj` [E, H, I]).
        #[arg(long)]
        bf16: PathBuf,
        /// The EXL3 quant (per-expert `experts.N.{gate,up,down}_proj`).
        #[arg(long)]
        exl3: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "0,12,24,36,47")]
        layers: Vec<usize>,
        #[arg(long, value_delimiter = ',', default_value = "0,100,200,300,400,511")]
        experts: Vec<usize>,
    },
}

const P: &str = "model.language_model";

/// Expert `e` of a fused BF16 tensor [E, rows, cols] as f32 rows × cols.
fn bf16_slice(ck: &Checkpoint, name: &str, e: usize, row0: usize, rows: usize) -> Result<(Vec<f32>, usize)> {
    let t = ck.tensor(name)?;
    let shape = t.shape().to_vec();
    ensure!(shape.len() == 3, "{name}: rank {}", shape.len());
    let (r, c) = (shape[1], shape[2]);
    let data = t.data();
    let off = (e * r + row0) * c * 2;
    let bytes = &data[off..off + rows * c * 2];
    Ok((bytes.chunks_exact(2).map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(), c))
}

fn rel_err(w: &[f32], q: &[f32]) -> f64 {
    let (mut e, mut n) = (0f64, 0f64);
    for (&a, &b) in w.iter().zip(q) {
        e += ((a - b) as f64).powi(2);
        n += (a as f64).powi(2);
    }
    e / n.max(1e-30)
}

fn dequant(m: &Q4Mat) -> Vec<f32> {
    let mut out = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows {
        for c in 0..m.cols {
            out[r * m.cols + c] = m.get(r, c);
        }
    }
    out
}

/// A 16-entry codebook fitted to this matrix (k-means over block-normalized values, int8 levels), the any4 idea.
fn learned_codebook(w: &[f32]) -> [i8; 16] {
    let mut vals: Vec<f32> = vec![];
    for b in w.chunks(32) {
        let amax = b.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-12);
        vals.extend(b.iter().map(|&v| v / amax * 127.0));
    }
    let mut c: Vec<f32> = IQ4NL.iter().map(|&x| x as f32).collect();
    for _ in 0..12 {
        let (mut sum, mut cnt) = ([0f64; 16], [0u64; 16]);
        for &v in vals.iter().step_by(7) {
            let (mut bi, mut be) = (0, f32::INFINITY);
            for (i, &cc) in c.iter().enumerate() {
                let e = (cc - v).abs();
                if e < be {
                    be = e;
                    bi = i;
                }
            }
            sum[bi] += v as f64;
            cnt[bi] += 1;
        }
        for i in 0..16 {
            if cnt[i] > 0 {
                c[i] = (sum[i] / cnt[i] as f64) as f32;
            }
        }
    }
    c.sort_by(|a, b| a.total_cmp(b));
    let mut out = [0i8; 16];
    for i in 0..16 {
        out[i] = c[i].round().clamp(-127.0, 127.0) as i8;
    }
    out
}

/// Rows rotated by a 128-point Hadamard along the input dimension (the CPU kernel would rotate activations instead).
fn rotate_rows(w: &[f32], cols: usize) -> Vec<f32> {
    let mut out = w.to_vec();
    for row in out.chunks_mut(cols) {
        for b in row.chunks_mut(128) {
            bespoke_exl3::hadamard128(b);
        }
    }
    out
}

fn q4l_error(bf16: PathBuf, exl3: PathBuf, layers: Vec<usize>, experts: Vec<usize>) -> Result<()> {
    let ckb = Checkpoint::open(&bf16).context("bf16 checkpoint")?;
    let ckq = Checkpoint::open(&exl3).context("exl3 checkpoint")?;
    println!("layer expert matrix  exl3(3.5b)  q4l-iq4nl  q4l-learned  q4l-hadamard   (relative squared error)");
    let mut tot = [0f64; 4];
    let mut n = 0usize;
    for &l in &layers {
        let rows: Vec<(usize, &str, [f64; 4])> = experts
            .par_iter()
            .flat_map(|&e| {
                let mut v = vec![];
                for (mat, name, row0, nrows) in [("gate", "gate_up_proj", 0usize, 640usize), ("up", "gate_up_proj", 640, 640), ("down", "down_proj", 0, 2560)] {
                    let (w, cols) = bf16_slice(&ckb, &format!("{P}.layers.{l}.mlp.experts.{name}"), e, row0, nrows).unwrap();
                    // EXL3 weight() is in × out (y = x W); BF16 is out × in.
                    let lin = ckq.exl3(&format!("{P}.layers.{l}.mlp.experts.{e}.{mat}_proj")).unwrap();
                    let wq = lin.weight();
                    let (k, o) = (lin.in_features, lin.out_features);
                    let mut wt = vec![0f32; o * k];
                    for i in 0..k {
                        for j in 0..o {
                            wt[j * k + i] = wq[i * o + j];
                        }
                    }
                    let e_exl3 = rel_err(&w, &wt);
                    let e_nl = rel_err(&w, &dequant(&Q4Mat::quantize(&w, nrows, cols, IQ4NL)));
                    let cb = learned_codebook(&w);
                    let e_lc = rel_err(&w, &dequant(&Q4Mat::quantize(&w, nrows, cols, cb)));
                    let wr = rotate_rows(&w, cols);
                    let e_h = rel_err(&wr, &dequant(&Q4Mat::quantize(&wr, nrows, cols, IQ4NL)));
                    v.push((e, if mat == "gate" { "gate" } else if mat == "up" { "up" } else { "down" }, [e_exl3, e_nl, e_lc, e_h]));
                }
                v
            })
            .collect();
        for (e, m, r) in rows {
            println!("{l:5} {e:6} {m:6}  {:10.5}  {:9.5}  {:11.5}  {:12.5}", r[0], r[1], r[2], r[3]);
            for i in 0..4 {
                tot[i] += r[i];
            }
            n += 1;
        }
    }
    println!("mean               {:10.5}  {:9.5}  {:11.5}  {:12.5}", tot[0] / n as f64, tot[1] / n as f64, tot[2] / n as f64, tot[3] / n as f64);
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Q4lError { bf16, exl3, layers, experts } => q4l_error(bf16, exl3, layers, experts),
    }
}
