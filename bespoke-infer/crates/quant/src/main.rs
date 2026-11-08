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

mod gptq;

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
        /// Calibration statistics (`bespoke gpu-stats` output): errors weighted by each input feature's mean square,
        /// plus an importance-weighted Q4L encoding.
        #[arg(long)]
        stats: Option<PathBuf>,
    },
    /// Check the GPTQ encoder: output error tr(ΔW H ΔWᵀ) / tr(W H Wᵀ) under the pooled layer Hessian, RTN vs GPTQ.
    GptqCheck {
        #[arg(long)]
        bf16: PathBuf,
        #[arg(long)]
        stats: PathBuf,
        #[arg(long, default_value_t = 0)]
        layer: usize,
        #[arg(long, value_delimiter = ',', default_value = "0,300")]
        experts: Vec<usize>,
        #[arg(long, default_value_t = 0.01)]
        damp: f64,
    },
    /// Encode the CPU tier (WORKPLAN 3.6b): per layer, the `fraction` least-routed experts (by the statistics' counts)
    /// in Q4L with a learned codebook and importance-weighted scales (cold experts' statistics pooled toward the layer
    /// mean). Writes `L{layer}.q4l` files (format in `write_q4l`).
    EncodeQ4l {
        #[arg(long)]
        bf16: PathBuf,
        #[arg(long)]
        stats: PathBuf,
        #[arg(long, default_value_t = 0.4)]
        fraction: f64,
        /// Pseudo-count of layer-mean rows mixed into each expert's statistics.
        #[arg(long, default_value_t = 256.0)]
        prior: f64,
        #[arg(long)]
        out: PathBuf,
        /// Only these layers (default all).
        #[arg(long, value_delimiter = ',')]
        layers: Vec<usize>,
        /// GPTQ-style error feedback with the pooled per-layer Hessians in the statistics dir (hess_gu / hess_dn).
        #[arg(long)]
        gptq: bool,
        /// Relative Hessian damping for --gptq.
        #[arg(long, default_value_t = 0.01)]
        damp: f64,
        /// With --gptq: per-expert Hessians H_e = D_e C D_e (pooled correlation C, D_e = per-expert RMS input,
        /// pooled toward the layer by --prior).
        #[arg(long)]
        scaled: bool,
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
    rel_err_w(w, q, None)
}

/// Relative error with per-input-feature weights `imp` (rows of `cols` = imp.len()).
fn rel_err_w(w: &[f32], q: &[f32], imp: Option<&[f32]>) -> f64 {
    let (mut e, mut n) = (0f64, 0f64);
    for (i, (&a, &b)) in w.iter().zip(q).enumerate() {
        let m = imp.map_or(1.0, |m| m[i % m.len()] as f64);
        e += ((a - b) as f64).powi(2) * m;
        n += (a as f64).powi(2) * m;
    }
    e / n.max(1e-30)
}

/// Per-expert mean squared input features from `gpu-stats` output: (gate/up [L][E][H], down [L][E][I], counts).
struct Stats {
    gu: Vec<f32>,
    dn: Vec<f32>,
    counts: Vec<u64>,
    ne: usize,
    h: usize,
    inter: usize,
}

impl Stats {
    fn open(dir: &std::path::Path) -> Result<Stats> {
        let f32s = |n: &str| -> Result<Vec<f32>> {
            Ok(std::fs::read(dir.join(n))?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        };
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("counts.json"))?)?;
        let u = |k: &str| j[k].as_u64().unwrap_or(0) as usize;
        Ok(Stats { gu: f32s("gu_sq.f32")?, dn: f32s("dn_sq.f32")?, counts: j["counts"].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0)).collect()).unwrap_or_default(),
                   ne: u("experts"), h: u("hidden"), inter: u("inter") })
    }

    /// Mean squares for (layer, expert): gate/up input (down = false) or down input; None if the expert saw no rows.
    fn imp(&self, l: usize, e: usize, down: bool) -> Option<Vec<f32>> {
        let n = self.counts[l * self.ne + e];
        if n == 0 {
            return None;
        }
        let (src, d) = if down { (&self.dn, self.inter) } else { (&self.gu, self.h) };
        let o = (l * self.ne + e) * d;
        Some(src[o..o + d].iter().map(|&v| v / n as f32 + 1e-12).collect())
    }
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

fn q4l_error(bf16: PathBuf, exl3: PathBuf, layers: Vec<usize>, experts: Vec<usize>, stats: Option<PathBuf>) -> Result<()> {
    let ckb = Checkpoint::open(&bf16).context("bf16 checkpoint")?;
    let ckq = Checkpoint::open(&exl3).context("exl3 checkpoint")?;
    let st = stats.map(|d| Stats::open(&d)).transpose()?;
    if st.is_some() {
        return q4l_error_weighted(&ckb, &ckq, st.as_ref().unwrap(), &layers, &experts);
    }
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

/// Importance-weighted errors (weights = per-expert mean squared input features): EXL3, Q4L learned codebook (plain
/// scale search), Q4L learned codebook with importance-weighted scale search.
fn q4l_error_weighted(ckb: &Checkpoint, ckq: &Checkpoint, st: &Stats, layers: &[usize], experts: &[usize]) -> Result<()> {
    println!("layer expert matrix  rows   exl3(3.5b)  q4l-learned  q4l-learned-imp   (importance-weighted relative error)");
    let mut tot = [0f64; 3];
    let mut n = 0usize;
    for &l in layers {
        let rows: Vec<(usize, &str, u64, [f64; 3])> = experts
            .par_iter()
            .flat_map(|&e| {
                let mut v = vec![];
                for (mat, name, row0, nrows) in [("gate", "gate_up_proj", 0usize, 640usize), ("up", "gate_up_proj", 640, 640), ("down", "down_proj", 0, 2560)] {
                    let Some(imp) = st.imp(l, e, mat == "down") else { continue };
                    let (w, cols) = bf16_slice(ckb, &format!("{P}.layers.{l}.mlp.experts.{name}"), e, row0, nrows).unwrap();
                    let lin = ckq.exl3(&format!("{P}.layers.{l}.mlp.experts.{e}.{mat}_proj")).unwrap();
                    let wq = lin.weight();
                    let (k, o) = (lin.in_features, lin.out_features);
                    let mut wt = vec![0f32; o * k];
                    for i in 0..k {
                        for j in 0..o {
                            wt[j * k + i] = wq[i * o + j];
                        }
                    }
                    let cb = learned_codebook(&w);
                    let q0 = dequant(&Q4Mat::quantize(&w, nrows, cols, cb));
                    let q1 = dequant(&Q4Mat::quantize_weighted(&w, nrows, cols, cb, Some(&imp)));
                    let r = [rel_err_w(&w, &wt, Some(&imp)), rel_err_w(&w, &q0, Some(&imp)), rel_err_w(&w, &q1, Some(&imp))];
                    v.push((e, if mat == "gate" { "gate" } else if mat == "up" { "up" } else { "down" }, st.counts[l * st.ne + e], r));
                }
                v
            })
            .collect();
        for (e, m, cnt, r) in rows {
            println!("{l:5} {e:6} {m:6} {cnt:6}  {:10.5}  {:11.5}  {:15.5}", r[0], r[1], r[2]);
            for i in 0..3 {
                tot[i] += r[i];
            }
            n += 1;
        }
    }
    println!("mean                       {:10.5}  {:11.5}  {:15.5}", tot[0] / n as f64, tot[1] / n as f64, tot[2] / n as f64);
    Ok(())
}

impl Stats {
    /// Mean squares pooled with the layer mean: (n·m_e + prior·m_layer) / (n + prior).
    fn imp_pooled(&self, l: usize, e: usize, down: bool, prior: f64) -> Vec<f32> {
        let (src, d) = if down { (&self.dn, self.inter) } else { (&self.gu, self.h) };
        let mut layer = vec![0f64; d];
        let mut tot = 0f64;
        for ee in 0..self.ne {
            let o = (l * self.ne + ee) * d;
            for i in 0..d {
                layer[i] += src[o + i] as f64;
            }
            tot += self.counts[l * self.ne + ee] as f64;
        }
        let n = self.counts[l * self.ne + e] as f64;
        let o = (l * self.ne + e) * d;
        (0..d)
            .map(|i| {
                let me = if n > 0.0 { src[o + i] as f64 / n } else { 0.0 };
                let ml = layer[i] / tot.max(1.0);
                ((n * me + prior * ml) / (n + prior) + 1e-12) as f32
            })
            .collect()
    }
}

/// `L{layer}.q4l`: "Q4L1", u32 expert count, then per expert: u32 id, and for gate, up, down: u32 rows, u32 cols,
/// 16 i8 codebook, rows·cols/32 u16 scales, rows·cols/2 u8 codes (all little-endian).
fn write_q4l(path: &std::path::Path, experts: &[(usize, [Q4Mat; 3])]) -> Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"Q4L1")?;
    f.write_all(&(experts.len() as u32).to_le_bytes())?;
    for (e, mats) in experts {
        f.write_all(&(*e as u32).to_le_bytes())?;
        for m in mats {
            f.write_all(&(m.rows as u32).to_le_bytes())?;
            f.write_all(&(m.cols as u32).to_le_bytes())?;
            f.write_all(&m.codebook.map(|c| c as u8))?;
            for s in &m.scales {
                f.write_all(&s.to_le_bytes())?;
            }
            f.write_all(&m.codes)?;
        }
    }
    Ok(())
}

/// Layer `l` of a [L][n][n] f32 Hessian file.
fn hess_layer(path: &std::path::Path, l: usize, n: usize) -> Result<Vec<f32>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).with_context(|| format!("{}", path.display()))?;
    f.seek(SeekFrom::Start((l * n * n * 4) as u64))?;
    let mut b = vec![0u8; n * n * 4];
    f.read_exact(&mut b)?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn encode_q4l(bf16: PathBuf, stats: PathBuf, fraction: f64, prior: f64, out: PathBuf, layers: Vec<usize>, gptq: bool, damp: f64, scaled: bool) -> Result<()> {
    let ckb = Checkpoint::open(&bf16).context("bf16 checkpoint")?;
    let st = Stats::open(&stats)?;
    std::fs::create_dir_all(&out)?;
    let nl = st.counts.len() / st.ne;
    let layers: Vec<usize> = if layers.is_empty() { (0..nl).collect() } else { layers };
    let n_pick = ((st.ne as f64) * fraction).round() as usize;
    let mut index = serde_json::Map::new();
    for l in layers {
        let t0 = std::time::Instant::now();
        let mut order: Vec<usize> = (0..st.ne).collect();
        order.sort_by_key(|&e| (st.counts[l * st.ne + e], e));
        let mut pick: Vec<usize> = order[..n_pick].to_vec();
        pick.sort();
        let us: Option<(Vec<f64>, Vec<f64>)> = if gptq {
            let (h, i) = (st.h, st.inter);
            let (hg, hd) = (hess_layer(&stats.join("hess_gu.f32"), l, h)?, hess_layer(&stats.join("hess_dn.f32"), l, i)?);
            let (hg, hd) = if scaled { (gptq::correlation(&hg, h), gptq::correlation(&hd, i)) } else { (hg, hd) };
            let ug = gptq::hinv_upper(&hg, h, damp);
            let ud = gptq::hinv_upper(&hd, i, damp);
            Some((ug, ud))
        } else {
            None
        };
        let enc: Vec<(usize, [Q4Mat; 3])> = pick
            .par_iter()
            .map(|&e| {
                let mut m = vec![];
                for (name, row0, nrows, down) in [("gate_up_proj", 0usize, 640usize, false), ("gate_up_proj", 640, 640, false), ("down_proj", 0, 2560, true)] {
                    let (mut w, cols) = bf16_slice(&ckb, &format!("{P}.layers.{l}.mlp.experts.{name}"), e, row0, nrows).unwrap();
                    let cb = learned_codebook(&w);
                    if let Some((ug, ud)) = us.as_ref() {
                        let dinv: Option<Vec<f32>> = scaled.then(|| st.imp_pooled(l, e, down, prior).iter().map(|&m| 1.0 / m.sqrt()).collect());
                        m.push(gptq::gptq_q4l_scaled(&mut w, nrows, cols, if down { ud } else { ug }, dinv.as_deref(), cb));
                    } else {
                        let imp = st.imp_pooled(l, e, down, prior);
                        m.push(Q4Mat::quantize_weighted(&w, nrows, cols, cb, Some(&imp)));
                    }
                }
                let [g, u, d]: [Q4Mat; 3] = m.try_into().ok().unwrap();
                (e, [g, u, d])
            })
            .collect();
        write_q4l(&out.join(format!("L{l}.q4l")), &enc)?;
        index.insert(l.to_string(), serde_json::json!(pick));
        eprintln!("layer {l}: {} experts in {:.0} s", enc.len(), t0.elapsed().as_secs_f64());
        std::fs::write(out.join("index.json"), serde_json::to_vec(&serde_json::json!({"fraction": fraction, "prior": prior, "layers": index}))?)?;
    }
    Ok(())
}

/// tr(D H Dᵀ) / tr(W H Wᵀ) with D = W − Ŵ, rows of `cols`.
fn h_err(w: &[f32], q: &[f32], h: &[f32], cols: usize) -> f64 {
    let rows = w.len() / cols;
    let (mut num, mut den) = (0f64, 0f64);
    let mut hd = vec![0f64; cols];
    let mut hw = vec![0f64; cols];
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let qr = &q[r * cols..(r + 1) * cols];
        for i in 0..cols {
            let (mut a, mut b) = (0f64, 0f64);
            for j in 0..cols {
                let hij = h[i * cols + j] as f64;
                a += hij * (wr[j] - qr[j]) as f64;
                b += hij * wr[j] as f64;
            }
            hd[i] = a;
            hw[i] = b;
        }
        for i in 0..cols {
            num += (wr[i] - qr[i]) as f64 * hd[i];
            den += wr[i] as f64 * hw[i];
        }
    }
    num / den
}

fn gptq_check(bf16: PathBuf, stats: PathBuf, layer: usize, experts: Vec<usize>, damp: f64) -> Result<()> {
    let ckb = Checkpoint::open(&bf16)?;
    let st = Stats::open(&stats)?;
    let (h, i) = (st.h, st.inter);
    let hg = hess_layer(&stats.join("hess_gu.f32"), layer, h)?;
    let hd = hess_layer(&stats.join("hess_dn.f32"), layer, i)?;
    let ug = gptq::hinv_upper(&hg, h, damp);
    let ud = gptq::hinv_upper(&hd, i, damp);
    println!("layer {layer}: expert matrix  rtn  rtn-imp  gptq   (output error under the pooled Hessian)");
    for e in experts {
        for (mat, name, row0, nrows, down) in [("gate", "gate_up_proj", 0usize, 640usize, false), ("down", "down_proj", 0, 2560, true)] {
            let (w, cols) = bf16_slice(&ckb, &format!("{P}.layers.{layer}.mlp.experts.{name}"), e, row0, nrows)?;
            let hm = if down { &hd } else { &hg };
            let cb = learned_codebook(&w);
            let rtn = dequant(&Q4Mat::quantize(&w, nrows, cols, cb));
            let imp: Vec<f32> = (0..cols).map(|c| hm[c * cols + c]).collect();
            let rimp = dequant(&Q4Mat::quantize_weighted(&w, nrows, cols, cb, Some(&imp)));
            let mut wc = w.clone();
            let g = dequant(&gptq::gptq_q4l(&mut wc, nrows, cols, if down { &ud } else { &ug }, cb));
            println!("  {e:4} {mat:5}  {:.5}  {:.5}  {:.5}", h_err(&w, &rtn, hm, cols), h_err(&w, &rimp, hm, cols), h_err(&w, &g, hm, cols));
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::GptqCheck { bf16, stats, layer, experts, damp } => gptq_check(bf16, stats, layer, experts, damp),
        Cmd::Q4lError { bf16, exl3, layers, experts, stats } => q4l_error(bf16, exl3, layers, experts, stats),
        Cmd::EncodeQ4l { bf16, stats, fraction, prior, out, layers, gptq, damp, scaled } => encode_q4l(bf16, stats, fraction, prior, out, layers, gptq, damp, scaled),
    }
}
