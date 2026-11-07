//! CPU sampler (M0). llama.cpp-style chain: penalties → temperature → top-k → top-p → min-p → draw. The draw uses a
//! counter-based RNG keyed by (seed, position), so a fixed seed reproduces output whatever the step boundaries are
//! (DESIGN §4.7). GPU sampling and the full llama.cpp parameter set come later (DESIGN §4.4, §7).

#[derive(Clone, Debug)]
pub struct SamplerParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    /// How many recent tokens the penalties look at (0: all generated tokens).
    pub penalty_last_n: usize,
    pub seed: u64,
}

impl Default for SamplerParams {
    fn default() -> Self {
        // The model's generation_config.json defaults.
        SamplerParams {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            penalty_last_n: 64,
            seed: 0,
        }
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Uniform in [0, 1) for (seed, position).
pub fn uniform(seed: u64, pos: u64) -> f64 {
    (splitmix64(seed ^ splitmix64(pos)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Sample a token. `history` = generated tokens so far (for penalties); `pos` = absolute position of this draw.
pub fn sample(logits: &[f32], p: &SamplerParams, history: &[u32], pos: u64) -> u32 {
    let mut l: Vec<f32> = logits.to_vec();
    // Penalties over the recent window.
    let win = if p.penalty_last_n == 0 { history } else { &history[history.len().saturating_sub(p.penalty_last_n)..] };
    if !win.is_empty() && (p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 || p.repetition_penalty != 1.0) {
        let mut counts = std::collections::HashMap::<u32, u32>::new();
        for &t in win {
            *counts.entry(t).or_default() += 1;
        }
        for (&t, &c) in &counts {
            let v = &mut l[t as usize];
            if p.repetition_penalty != 1.0 {
                *v = if *v > 0.0 { *v / p.repetition_penalty } else { *v * p.repetition_penalty };
            }
            *v -= p.presence_penalty + p.frequency_penalty * c as f32;
        }
    }
    // Greedy.
    if p.temperature <= 0.0 {
        return argmax(&l);
    }
    // Candidates: top-k by logit (k = 0: all), sorted descending, ties by lower id.
    let mut idx: Vec<u32> = (0..l.len() as u32).collect();
    let k = if p.top_k == 0 { idx.len() } else { p.top_k.min(idx.len()) };
    idx.select_nth_unstable_by(k - 1, |&a, &b| l[b as usize].partial_cmp(&l[a as usize]).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    idx.sort_by(|&a, &b| l[b as usize].partial_cmp(&l[a as usize]).unwrap().then(a.cmp(&b)));
    // Temperature softmax over candidates.
    let mx = l[idx[0] as usize];
    let mut probs: Vec<f64> = idx.iter().map(|&t| (((l[t as usize] - mx) / p.temperature) as f64).exp()).collect();
    let z: f64 = probs.iter().sum();
    for q in &mut probs {
        *q /= z;
    }
    // top-p: smallest prefix with mass >= top_p.
    if p.top_p < 1.0 {
        let mut acc = 0.0;
        let mut cut = probs.len();
        for (i, q) in probs.iter().enumerate() {
            acc += q;
            if acc >= p.top_p as f64 {
                cut = i + 1;
                break;
            }
        }
        probs.truncate(cut);
        idx.truncate(cut);
    }
    // min-p relative to the top probability.
    if p.min_p > 0.0 {
        let thr = probs[0] * p.min_p as f64;
        let cut = probs.iter().position(|&q| q < thr).unwrap_or(probs.len()).max(1);
        probs.truncate(cut);
        idx.truncate(cut);
    }
    let z: f64 = probs.iter().sum();
    let mut u = uniform(p.seed, pos) * z;
    for (q, &t) in probs.iter().zip(&idx) {
        if u < *q {
            return t;
        }
        u -= q;
    }
    *idx.last().unwrap()
}

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..l.len() {
        if l[i] > l[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_reproducible() {
        let logits = vec![0.1f32, 2.0, 1.5, -1.0];
        let mut p = SamplerParams { temperature: 0.0, ..Default::default() };
        assert_eq!(sample(&logits, &p, &[], 0), 1);
        p.temperature = 1.0;
        p.seed = 42;
        let a: Vec<u32> = (0..50).map(|i| sample(&logits, &p, &[], i)).collect();
        let b: Vec<u32> = (0..50).map(|i| sample(&logits, &p, &[], i)).collect();
        assert_eq!(a, b);
        assert!(a.iter().any(|&t| t != 1), "temperature 1 should sometimes pick another token");
    }

    #[test]
    fn top_k_one_is_greedy() {
        let logits = vec![0.1f32, 2.0, 1.5, -1.0];
        let p = SamplerParams { top_k: 1, ..Default::default() };
        for i in 0..20 {
            assert_eq!(sample(&logits, &p, &[], i), 1);
        }
    }

    #[test]
    fn presence_penalty_moves_choice() {
        let logits = vec![0.0f32, 2.0, 1.9];
        let p = SamplerParams { temperature: 0.0, presence_penalty: 0.5, ..Default::default() };
        assert_eq!(sample(&logits, &p, &[1], 0), 2);
    }
}
