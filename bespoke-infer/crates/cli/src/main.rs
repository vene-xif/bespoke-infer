//! `bespoke`: the factory's command-line entry point (DESIGN §9). Only `eval kl` exists so far.

use anyhow::{ensure, Result};
use bespoke_oracle::{score_case, Inputs, LogitSet, Summary, Vocab};
use clap::{Parser, Subcommand};
use serde_json::json;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "bespoke", version, about = "Bespoke model-optimization factory")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run oracles.
    Eval {
        #[command(subcommand)]
        what: Eval,
    },
    /// EXL3 tools.
    Exl3 {
        #[command(subcommand)]
        what: Exl3,
    },
}

#[derive(Subcommand)]
enum Exl3 {
    /// Decode the same linear from two checkpoints (e.g. two bitrates of one model) and compare the weights.
    Compare {
        #[arg(long)]
        a: PathBuf,
        #[arg(long)]
        b: PathBuf,
        /// Tensor prefix, e.g. `model.language_model.layers.0.linear_attn.out_proj`.
        #[arg(long)]
        tensor: String,
    },
}

#[derive(Subcommand)]
enum Eval {
    /// Fidelity of candidate logits vs reference logits: KL, top-1, EAR, next-token NLL.
    Kl {
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        candidate: PathBuf,
        /// Token corpus (`all-cases.json`).
        #[arg(long)]
        inputs: PathBuf,
        /// Valid vocabulary (`vocab.json`).
        #[arg(long)]
        vocab: PathBuf,
        /// Only these cases (comma-separated). Default: every case present in both sets.
        #[arg(long, value_delimiter = ',')]
        cases: Option<Vec<String>>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Exl3 { what: Exl3::Compare { a, b, tensor } } => exl3_compare(a, b, tensor),
        Cmd::Eval { what: Eval::Kl { reference, candidate, inputs, vocab, cases, output } } => {
            eval_kl(reference, candidate, inputs, vocab, cases, output)
        }
    }
}

fn eval_kl(
    reference: PathBuf,
    candidate: PathBuf,
    inputs: PathBuf,
    vocab: PathBuf,
    cases: Option<Vec<String>>,
    output: Option<PathBuf>,
) -> Result<()> {
    let refs = LogitSet::open(&reference, cases.as_deref())?;
    let cands = LogitSet::open(&candidate, cases.as_deref())?;
    let inputs = Inputs::open(&inputs)?;
    let vocab = Vocab::open(&vocab)?;
    let ids: Vec<String> = match cases {
        Some(c) => c,
        None => refs.cases.keys().filter(|k| cands.cases.contains_key(*k)).cloned().collect(),
    };
    ensure!(!ids.is_empty(), "no cases to compare");
    let (mut kl_all, mut ear_all, mut top_all, mut macro_means) = (vec![], vec![], vec![], vec![]);
    let mut out_cases = vec![];
    for id in &ids {
        let input = inputs.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in inputs"))?;
        let r = refs.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in reference"))?;
        let c = cands.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in candidate"))?;
        let s = score_case(input, r, c, &vocab)?;
        eprintln!(
            "{}\tpositions {}\tkl {:.6}\tp99 {:.4}\ttop1 {:.4}\tear {:.5}",
            s.id, s.kld.count, s.kld.mean, s.kld.p99, s.top1_agreement, s.ear.mean
        );
        kl_all.extend(&s.position_kld);
        ear_all.extend(s.rows.iter().map(|r| r.ear));
        top_all.extend(s.rows.iter().map(|r| r.top1));
        if !id.ends_with("_repeat") {
            macro_means.push(s.kld.mean);
        }
        out_cases.push(s);
    }
    let top1 = top_all.iter().filter(|t| **t).count() as f64 / top_all.len() as f64;
    let report = json!({
        "definition": "KL(softmax(reference)||softmax(candidate)), temperature 1, nats; EAR = sum min(p,q)",
        "dtype": "FP64 normalization/accumulation from raw FP32 logits",
        "valid_vocab_size": vocab.ids.len(),
        "vocab_sha256": vocab.sha256,
        "inputs_sha256": inputs.sha256,
        "reference": reference,
        "candidate": candidate,
        "all_rows": Summary::of(&kl_all),
        "all_rows_top1_agreement": top1,
        "all_rows_ear": Summary::of(&ear_all),
        "macro_case_mean_kld": macro_means.iter().sum::<f64>() / macro_means.len() as f64,
        "cases": out_cases,
    });
    let all = Summary::of(&kl_all);
    eprintln!(
        "ALL\tpositions {}\tkl {:.6}\tp99 {:.4}\ttop1 {:.4}\tear {:.5}\tmacro {:.6}",
        all.count,
        all.mean,
        all.p99,
        top1,
        Summary::of(&ear_all).mean,
        report["macro_case_mean_kld"].as_f64().unwrap()
    );
    if let Some(path) = output {
        std::fs::write(path, serde_json::to_string_pretty(&report)? + "\n")?;
    }
    Ok(())
}

fn exl3_compare(a: PathBuf, b: PathBuf, tensor: String) -> Result<()> {
    let ca = bespoke_model::Checkpoint::open(&a)?;
    let cb = bespoke_model::Checkpoint::open(&b)?;
    let la = ca.exl3(&tensor)?;
    let lb = cb.exl3(&tensor)?;
    ensure!(la.in_features == lb.in_features && la.out_features == lb.out_features, "shape mismatch");
    eprintln!(
        "{tensor}: [{} x {}]  a: K={} {:?}  b: K={} {:?}",
        la.in_features,
        la.out_features,
        la.bits.as_f32(),
        la.codebook,
        lb.bits.as_f32(),
        lb.codebook
    );
    let wa = la.weight();
    let wb = lb.weight();
    let (mut dot, mut na, mut nb, mut diff) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in wa.iter().zip(&wb) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
        diff += (x - y) * (x - y);
    }
    let n = wa.len() as f64;
    let report = json!({
        "tensor": tensor,
        "shape": [la.in_features, la.out_features],
        "bits": [la.bits.as_f32(), lb.bits.as_f32()],
        "cosine": dot / (na.sqrt() * nb.sqrt()),
        "rms_a": (na / n).sqrt(),
        "rms_b": (nb / n).sqrt(),
        "rel_rms_diff": (diff / nb).sqrt(),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
