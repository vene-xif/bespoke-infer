//! CPU sampler (moved from the old server, `crates/serve/src/sampler.rs`). llama.cpp-style chain: penalties →
//! temperature → top-k → top-p → min-p → draw. The draw uses a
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
    /// OpenAI logit_bias: added to the logit of each listed token id before sampling.
    pub logit_bias: Vec<(u32, f32)>,
    /// Test knob (request field `bespoke_ab_arm`): the in-run A/B arm for this whole request, so every arm can decode
    /// the same prompt and seed (calibration plan §6). None: arms switch per window block (BESPOKE_AB) or not at all.
    pub ab_arm: Option<u8>,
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
            logit_bias: vec![],
            ab_arm: None,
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
/// The `k` largest logits' ids (k = 0 or k >= len: all), sorted descending, ties by lower id. Small k: one pass
/// with a sorted buffer (a single compare per logit once it's full).
fn top_k_ids(l: &[f32], k: usize) -> Vec<u32> {
    if k == 0 || k >= l.len() || k > 256 {
        let mut idx: Vec<u32> = (0..l.len() as u32).collect();
        let k = if k == 0 { idx.len() } else { k.min(idx.len()) };
        idx.select_nth_unstable_by(k - 1, |&a, &b| l[b as usize].partial_cmp(&l[a as usize]).unwrap().then(a.cmp(&b)));
        idx.truncate(k);
        idx.sort_by(|&a, &b| l[b as usize].partial_cmp(&l[a as usize]).unwrap().then(a.cmp(&b)));
        return idx;
    }
    let mut buf: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    let mut thr = f32::NEG_INFINITY;
    for (i, &v) in l.iter().enumerate() {
        // Ascending ids: an equal value ranks after the ones already held, so it only enters while not full.
        if buf.len() < k || v > thr {
            let pos = buf.partition_point(|&(bv, _)| bv >= v);
            buf.insert(pos, (v, i as u32));
            buf.truncate(k);
            if buf.len() == k {
                thr = buf[k - 1].0;
            }
        }
    }
    buf.into_iter().map(|(_, i)| i).collect()
}

pub fn sample(logits: &[f32], p: &SamplerParams, history: &[u32], pos: u64) -> u32 {
    // Penalties over the recent window (the logits are copied only when one applies).
    let mut l: std::borrow::Cow<[f32]> = std::borrow::Cow::Borrowed(logits);
    if !p.logit_bias.is_empty() {
        let l = l.to_mut();
        for &(t, b) in &p.logit_bias {
            if let Some(v) = l.get_mut(t as usize) {
                *v += b;
            }
        }
    }
    let win = if p.penalty_last_n == 0 { history } else { &history[history.len().saturating_sub(p.penalty_last_n)..] };
    if !win.is_empty() && (p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 || p.repetition_penalty != 1.0) {
        let l = l.to_mut();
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
    let d = filtered(&l, p);
    draw(&d, uniform(p.seed, pos))
}

/// The sampling distribution `sample` draws from (after penalties, temperature, top-k, top-p, min-p), as
/// (token, probability) pairs in descending order. temperature must be > 0.
pub fn dist(logits: &[f32], p: &SamplerParams, history: &[u32]) -> Vec<(u32, f64)> {
    let mut l: std::borrow::Cow<[f32]> = std::borrow::Cow::Borrowed(logits);
    if !p.logit_bias.is_empty() {
        let l = l.to_mut();
        for &(t, b) in &p.logit_bias {
            if let Some(v) = l.get_mut(t as usize) {
                *v += b;
            }
        }
    }
    let win = if p.penalty_last_n == 0 { history } else { &history[history.len().saturating_sub(p.penalty_last_n)..] };
    if !win.is_empty() && (p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 || p.repetition_penalty != 1.0) {
        let l = l.to_mut();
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
    filtered(&l, p)
}

/// Whether a row's top-32 logits determine `dist` exactly for these parameters (device-side sampling candidates, N.3):
/// temperature > 0, 1 <= top_k and top_k + the negative logit biases <= 32 (a negative bias can only push a token out
/// of the top-k), no positive bias, no penalties.
pub fn cands_exact(p: &SamplerParams) -> bool {
    p.temperature > 0.0
        && p.top_k >= 1
        && p.top_k.saturating_add(p.logit_bias.len()) <= 32
        && p.logit_bias.iter().all(|&(_, b)| b <= 0.0)
        && p.presence_penalty == 0.0
        && p.frequency_penalty == 0.0
        && p.repetition_penalty == 1.0
}

/// `dist` from a row's top-32 (token, logit) candidates (valid when `cands_exact`): the logit biases applied to the
/// candidates, then the same top-k / temperature / top-p / min-p chain.
pub fn dist_cands(cands: &[(u32, f32)], p: &SamplerParams) -> Vec<(u32, f64)> {
    if p.logit_bias.is_empty() {
        return dist_from_cands(cands, p);
    }
    let c: Vec<(u32, f32)> = cands
        .iter()
        .map(|&(t, v)| (t, v + p.logit_bias.iter().filter(|&&(bt, _)| bt == t).map(|&(_, b)| b).sum::<f32>()))
        .collect();
    dist_from_cands(&c, p)
}

/// The same chain over a candidate list (a draft's top-k logits; no penalties).
pub fn dist_from_cands(cands: &[(u32, f32)], p: &SamplerParams) -> Vec<(u32, f64)> {
    let mut c = cands.to_vec();
    c.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    if p.top_k > 0 {
        c.truncate(p.top_k);
    }
    finish(c.iter().map(|x| x.0).collect(), c.iter().map(|x| x.1).collect(), p)
}

fn filtered(l: &[f32], p: &SamplerParams) -> Vec<(u32, f64)> {
    // Candidates: top-k by logit (k = 0: all), sorted descending, ties by lower id.
    let idx = top_k_ids(l, p.top_k);
    let vals: Vec<f32> = idx.iter().map(|&t| l[t as usize]).collect();
    finish(idx, vals, p)
}

fn finish(mut idx: Vec<u32>, vals: Vec<f32>, p: &SamplerParams) -> Vec<(u32, f64)> {
    // Temperature softmax over candidates.
    let mx = vals[0];
    let mut probs: Vec<f64> = vals.iter().map(|&v| (((v - mx) / p.temperature) as f64).exp()).collect();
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
    idx.into_iter().zip(probs.into_iter().map(|q| q / z)).collect()
}

/// Draw from a (token, probability) list with a uniform u in [0, 1).
pub fn draw(d: &[(u32, f64)], u: f64) -> u32 {
    let z: f64 = d.iter().map(|x| x.1).sum();
    let mut u = u * z;
    for &(t, q) in d {
        if u < q {
            return t;
        }
        u -= q;
    }
    d.last().map(|x| x.0).unwrap_or(0)
}

/// One speculative acceptance step: draft `d` drawn from q (a point mass for argmax drafts), target distribution p.
/// Accept with probability min(1, p(d) / q(d)) using `u`; on rejection draw from the residual max(0, p - q) with `ur`
/// (p itself if it vanishes). Returns None when accepted, Some(token) otherwise. The emitted token is distributed as p.
pub fn spec_accept(p: &[(u32, f64)], q: &[(u32, f64)], d: u32, u: f64, ur: f64) -> Option<u32> {
    let prob = |x: &[(u32, f64)], t: u32| x.iter().find(|y| y.0 == t).map(|y| y.1).unwrap_or(0.0);
    if u * prob(q, d) < prob(p, d) {
        return None;
    }
    let mut r: Vec<(u32, f64)> = p.iter().map(|&(t, pv)| (t, (pv - prob(q, t)).max(0.0))).filter(|x| x.1 > 0.0).collect();
    if r.is_empty() {
        r = p.to_vec();
    }
    Some(draw(&r, ur))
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

#[cfg(test)]
mod top_k_tests {
    use super::top_k_ids;

    /// The one-pass buffer gives exactly the full-sort answer, ties included.
    #[test]
    fn matches_full_sort() {
        let mut x = 12345u64;
        for case in 0..50 {
            let n = 1000 + case * 37;
            let l: Vec<f32> = (0..n)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((x >> 40) % 64) as f32 * 0.25 // many ties
                })
                .collect();
            for k in [1usize, 5, 20, 40, 256] {
                let mut idx: Vec<u32> = (0..n as u32).collect();
                idx.sort_by(|&a, &b| l[b as usize].partial_cmp(&l[a as usize]).unwrap().then(a.cmp(&b)));
                idx.truncate(k);
                assert_eq!(top_k_ids(&l, k), idx, "n {n} k {k}");
            }
        }
    }
}

#[cfg(test)]
mod cands_tests {
    use super::*;

    #[test]
    fn top32_candidates_give_the_full_distribution() {
        let mut s = 0x2545_f491u32;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s % 10_000) as f32 / 1000.0
        };
        for case in 0..20 {
            let logits: Vec<f32> = (0..5000).map(|_| rnd()).collect();
            let mut p = SamplerParams { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0,
                                        frequency_penalty: 0.0, repetition_penalty: 1.0, penalty_last_n: 0, seed: 7,
                                        logit_bias: vec![], ab_arm: None };
            // The owner's W1 bias: two tokens pushed down by 100 (here: the current top two on odd cases).
            let mut order: Vec<u32> = (0..logits.len() as u32).collect();
            order.sort_by(|&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap().then(a.cmp(&b)));
            if case % 2 == 1 {
                p.logit_bias = vec![(order[0], -100.0), (order[1], -100.0)];
            }
            assert!(cands_exact(&p));
            let cands: Vec<(u32, f32)> = order[..32].iter().map(|&t| (t, logits[t as usize])).collect();
            assert_eq!(dist(&logits, &p, &[]), dist_cands(&cands, &p), "case {case}");
        }
    }

    #[test]
    fn cands_exact_does_not_overflow_on_bias_count() {
        let mut p = SamplerParams { top_k: usize::MAX, ..Default::default() };
        p.logit_bias = vec![(0, -1.0); 4];
        assert!(!cands_exact(&p)); // usize::MAX + 4 would panic in debug
        let mut p = SamplerParams { top_k: 30, ..Default::default() };
        p.logit_bias = vec![(0, 0.0); 2];
        assert!(cands_exact(&p));
    }
}

#[cfg(test)]
mod spec_tests {
    use super::{draw, spec_accept};

    /// The emitted token (accepted draft or residual draw) is distributed as p for q-sampled and argmax drafts:
    /// chi-square against p on synthetic cases (disjoint supports, point masses, ties, q ⊃ p, p ⊃ q).
    #[test]
    fn emitted_token_is_distributed_as_p() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut u = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let cases: Vec<(Vec<(u32, f64)>, Vec<(u32, f64)>)> = vec![
            (vec![(0, 0.5), (1, 0.3), (2, 0.2)], vec![(0, 0.2), (1, 0.2), (2, 0.6)]),
            (vec![(0, 0.6), (1, 0.4)], vec![(2, 0.7), (3, 0.3)]),                       // disjoint supports
            (vec![(0, 1.0)], vec![(0, 0.3), (1, 0.7)]),                                 // p a point mass
            (vec![(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)], vec![(1, 1.0)]),         // q a point mass (argmax draft)
            (vec![(0, 0.4), (1, 0.4), (2, 0.2)], vec![(0, 0.5), (1, 0.5)]),             // ties
            (vec![(0, 0.7), (1, 0.3)], vec![(0, 0.7), (1, 0.3)]),                       // p = q
            (vec![(5, 0.1), (6, 0.9)], vec![(5, 0.1), (6, 0.8), (7, 0.1)]),             // q ⊃ p
        ];
        let n = 200_000;
        for (ci, (p, q)) in cases.iter().enumerate() {
            for argmax in [false, true] {
                let qq: Vec<(u32, f64)> = if argmax {
                    let m = q.iter().cloned().fold((u32::MAX, -1.0), |a, b| if b.1 > a.1 { b } else { a });
                    vec![(m.0, 1.0)]
                } else {
                    q.clone()
                };
                let mut cnt = std::collections::HashMap::new();
                for _ in 0..n {
                    let d = draw(&qq, u());
                    let t = spec_accept(p, &qq, d, u(), u()).unwrap_or(d);
                    *cnt.entry(t).or_insert(0usize) += 1;
                }
                let mut chi = 0.0;
                for &(t, pv) in p {
                    let e = pv * n as f64;
                    let o = *cnt.get(&t).unwrap_or(&0) as f64;
                    chi += (o - e) * (o - e) / e;
                }
                let outside: usize = cnt.iter().filter(|(t, _)| !p.iter().any(|y| y.0 == **t)).map(|x| *x.1).sum();
                assert_eq!(outside, 0, "case {ci} argmax {argmax}: token outside p's support");
                // df <= 3: chi-square 99.99th percentile is 21.1
                assert!(chi < 21.1, "case {ci} argmax {argmax}: chi-square {chi:.2} {cnt:?}");
            }
        }
    }
}
