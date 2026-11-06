//! Per-position fidelity metrics between a reference and a candidate distribution.

use crate::refset::{InputCase, RefCase, Vocab};
use crate::stats::Summary;
use anyhow::{ensure, Result};
use rayon::prelude::*;
use serde::Serialize;

/// Metrics of one scored position.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct RowScore {
    /// KL(p || q) in nats, clamped at 0 as in compare.py.
    pub kl: f64,
    /// Whether the argmax (first maximum) agrees.
    pub top1: bool,
    /// Sum over the valid vocabulary of min(p, q) = 1 - total variation distance.
    pub ear: f64,
    /// Next-token NLL under reference and candidate, when the next token is known.
    pub nll: Option<(f64, f64)>,
}

/// Log-softmax over the valid vocabulary, in f64, from raw f32 logits.
fn log_probs(row: &[f32], vocab: &Vocab, out: &mut Vec<f64>) {
    out.clear();
    out.extend(vocab.ids.iter().map(|&t| row[t as usize] as f64));
    let max = out.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    for x in out.iter_mut() {
        *x -= max;
    }
    let lse = out.iter().map(|x| x.exp()).sum::<f64>().ln();
    for x in out.iter_mut() {
        *x -= lse;
    }
}

fn argmax(x: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

/// Score one row pair. `next_col` is the column of the following token, if any.
pub fn score_row(reference: &[f32], candidate: &[f32], vocab: &Vocab, next_col: Option<usize>) -> RowScore {
    let mut p = Vec::new();
    let mut q = Vec::new();
    log_probs(reference, vocab, &mut p);
    log_probs(candidate, vocab, &mut q);
    let mut kl = 0.0;
    let mut ear = 0.0;
    for (a, b) in p.iter().zip(&q) {
        let pa = a.exp();
        kl += pa * (a - b);
        ear += pa.min(b.exp());
    }
    assert!(kl.is_finite() && kl >= -1e-10, "bad KL {kl}");
    RowScore {
        kl: kl.max(0.0),
        top1: argmax(&p) == argmax(&q),
        ear,
        nll: next_col.map(|c| (-p[c], -q[c])),
    }
}

/// Scores of one case.
#[derive(Debug, Serialize)]
pub struct CaseScore {
    pub id: String,
    pub kld: Summary,
    pub top1_agreement: f64,
    pub ear: Summary,
    pub reference_mean_next_token_nll: Option<f64>,
    pub candidate_mean_next_token_nll: Option<f64>,
    pub positions: Vec<usize>,
    pub position_kld: Vec<f64>,
    #[serde(skip)]
    pub rows: Vec<RowScore>,
}

pub fn score_case(input: &InputCase, reference: &RefCase, candidate: &RefCase, vocab: &Vocab) -> Result<CaseScore> {
    let positions = input.positions();
    ensure!(reference.positions == positions && candidate.positions == positions, "case {}: positions differ", input.id);
    for c in [reference, candidate] {
        if let Some(h) = &c.token_ids_sha256 {
            ensure!(input.matches_hash(h), "case {}: token id hash mismatch", input.id);
        }
        ensure!(c.vocab_size > *vocab.ids.last().unwrap() as usize, "case {}: vocab too small", input.id);
    }
    let next_cols: Vec<Option<usize>> = positions
        .iter()
        .map(|&pos| {
            input.token_ids.get(pos + 1).map(|&t| vocab.column(t).expect("next token outside valid vocabulary"))
        })
        .collect();
    // Rows are independent; results are collected in order so aggregation is deterministic.
    let rows: Vec<RowScore> = (0..positions.len())
        .into_par_iter()
        .map(|i| score_row(reference.row(i), candidate.row(i), vocab, next_cols[i]))
        .collect();
    let kls: Vec<f64> = rows.iter().map(|r| r.kl).collect();
    let ears: Vec<f64> = rows.iter().map(|r| r.ear).collect();
    let nlls: Vec<(f64, f64)> = rows.iter().filter_map(|r| r.nll).collect();
    let mean = |v: &mut dyn Iterator<Item = f64>, n: usize| (n > 0).then(|| v.sum::<f64>() / n as f64);
    Ok(CaseScore {
        id: input.id.clone(),
        kld: Summary::of(&kls),
        top1_agreement: rows.iter().filter(|r| r.top1).count() as f64 / rows.len() as f64,
        ear: Summary::of(&ears),
        reference_mean_next_token_nll: mean(&mut nlls.iter().map(|x| x.0), nlls.len()),
        candidate_mean_next_token_nll: mean(&mut nlls.iter().map(|x| x.1), nlls.len()),
        positions,
        position_kld: kls,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab(n: u32) -> Vocab {
        Vocab { ids: (0..n).collect(), sha256: String::new() }
    }

    #[test]
    fn identical_rows_score_perfectly() {
        let row = [0.3f32, -1.0, 2.0, 0.0];
        let s = score_row(&row, &row, &vocab(4), Some(2));
        assert!(s.kl.abs() < 1e-15);
        assert!(s.top1);
        assert!((s.ear - 1.0).abs() < 1e-12);
        let (a, b) = s.nll.unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn known_two_token_case() {
        // p = (0.5, 0.5), q = softmax(0, ln 3) = (0.25, 0.75)
        let p = [0.0f32, 0.0];
        let q = [0.0f32, 3f32.ln()];
        let s = score_row(&p, &q, &vocab(2), None);
        let expect_kl = 0.5 * (0.5f64 / 0.25).ln() + 0.5 * (0.5f64 / 0.75).ln();
        assert!((s.kl - expect_kl).abs() < 1e-7);
        assert!((s.ear - 0.75).abs() < 1e-7);
        // p ties, so its first maximum is index 0; q's maximum is index 1.
        assert!(!s.top1);
    }
}
