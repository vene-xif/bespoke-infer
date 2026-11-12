//! Prompt-lookup (suffix) drafts (WORKPLAN N.3c; Strata's `strata/spec/suffix_drafter.hpp`): propose the tokens
//! that followed the longest earlier occurrence of the sequence's current suffix. When the output quotes its input
//! (edits, refactors, repeated code) the continuation is usually exact and one verify accepts many tokens. No model,
//! microseconds per proposal.
//!
//! Index: every trigram of the history (prompt + accepted output) maps to its `WAYS` most recent end positions; a
//! proposal checks those candidates, extends each match backwards up to `max_match` tokens and takes the longest
//! (most recent on ties). Matches shorter than `min_match` propose nothing.

use std::collections::HashMap;

const WAYS: usize = 4;

pub struct SuffixDrafter {
    min_match: usize,
    max_match: usize,
    hist: Vec<u32>,
    /// trigram key -> end positions (index just past the trigram), most recent first
    table: HashMap<u64, [u32; WAYS]>,
    last_match: usize,
}

fn key(a: u32, b: u32, c: u32) -> u64 {
    ((a as u64) << 42) ^ ((b as u64) << 21) ^ (c as u64) ^ 0x9e37_79b9_7f4a_7c15
}

impl SuffixDrafter {
    pub fn new(min_match: usize, max_match: usize) -> SuffixDrafter {
        SuffixDrafter { min_match: min_match.max(3), max_match, hist: vec![], table: HashMap::new(), last_match: 0 }
    }

    pub fn len(&self) -> usize {
        self.hist.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hist.is_empty()
    }

    /// Length of the match behind the last proposal (0 if none).
    pub fn last_match(&self) -> usize {
        self.last_match
    }

    /// Add tokens to the history (the prompt, then every accepted token).
    pub fn append(&mut self, toks: &[u32]) {
        for &t in toks {
            self.hist.push(t);
            let n = self.hist.len();
            if n >= 3 {
                let k = key(self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]);
                let e = self.table.entry(k).or_insert([u32::MAX; WAYS]);
                e.copy_within(0..WAYS - 1, 1);
                e[0] = n as u32;
            }
        }
    }

    /// Up to `max_k` proposed next tokens (empty when no match of at least `min_match`).
    pub fn propose(&mut self, max_k: usize) -> Vec<u32> {
        self.last_match = 0;
        let n = self.hist.len();
        if n < 4 || max_k == 0 {
            return vec![];
        }
        let Some(cands) = self.table.get(&key(self.hist[n - 3], self.hist[n - 2], self.hist[n - 1])) else { return vec![] };
        let (mut best_len, mut best_end) = (0usize, 0usize);
        for &end in cands.iter() {
            let end = end as usize;
            // The current suffix itself, or a candidate with nothing after it, can't propose.
            if end == u32::MAX as usize || end >= n {
                continue;
            }
            let mut m = 0;
            while m < self.max_match && m < end && self.hist[end - 1 - m] == self.hist[n - 1 - m] {
                m += 1;
            }
            if m > best_len {
                best_len = m;
                best_end = end;
            }
        }
        if best_len < self.min_match {
            return vec![];
        }
        self.last_match = best_len;
        self.hist[best_end..(best_end + max_k).min(n)].to_vec()
    }
}

/// Per round: the MTP's window or a lookup window? (Strata's `strata/spec/draft_policy.hpp`, simplified.) Taken
/// whenever it proposes more than the MTP, a lookup window loses on ordinary text: a long window costs more to verify
/// and pays only when enough of it is accepted. Expected tokens per ms decide:
///   MTP     E = the mean tokens an MTP round has committed (EMA), at the measured cost of its window size;
///   lookup  E(j) = 1 + q + .. + q^j for j <= the proposal, q = the acceptance of lookup drafts whose match was about
///           as long (4 buckets of match length, decayed counts), at the measured cost of j + 1 rows;
/// the lookup window is taken only when its best E / cost beats the MTP's by `margin`. A row count never measured is
/// costed from the nearest measured one at +8 % per row.
pub struct DraftPolicy {
    cost: [f64; 17],
    seen: [bool; 17],
    mtp_e: f64,
    q_hit: [f64; 4],
    q_all: [f64; 4],
    margin: f64,
}

impl Default for DraftPolicy {
    fn default() -> Self {
        DraftPolicy { cost: [0.0; 17], seen: [false; 17], mtp_e: 2.0, q_hit: [3.0; 4], q_all: [4.0; 4], margin: 1.05 }
    }
}

fn bucket(m: usize) -> usize {
    match m {
        0..=4 => 0,
        5..=8 => 1,
        9..=16 => 2,
        _ => 3,
    }
}

impl DraftPolicy {
    fn cost_of(&self, t: usize) -> f64 {
        let t = t.min(16);
        if self.seen[t] {
            return self.cost[t];
        }
        // Nearest measured size, scaled by 8 % per row; 1.0 per row when nothing is known yet.
        let near = (1..=16).filter(|&u| self.seen[u]).min_by_key(|&u| u.abs_diff(t));
        match near {
            Some(u) => self.cost[u] * (1.0 + 0.08 * (t as f64 - u as f64)),
            None => 1.0 + 0.08 * (t as f64 - 1.0),
        }
    }

    pub fn rate(&self, m: usize) -> f64 {
        let b = bucket(m);
        self.q_hit[b] / self.q_all[b]
    }

    /// Lookup drafts to use this round (0 = the MTP's window of `t_mtp` drafts).
    pub fn choose(&self, t_mtp: usize, lookup_k: usize, m: usize) -> usize {
        if lookup_k == 0 {
            return 0;
        }
        let q = self.rate(m);
        let mtp = self.mtp_e / self.cost_of(t_mtp + 1);
        let (mut best, mut best_j, mut e, mut qi) = (0.0, 0, 1.0, 1.0);
        for j in 1..=lookup_k {
            qi *= q;
            e += qi;
            let v = e / self.cost_of(j + 1);
            if v > best {
                best = v;
                best_j = j;
            }
        }
        if best > mtp * self.margin { best_j } else { 0 }
    }

    /// After a round: lookup or MTP, its rows, the drafts accepted / offered, the lookup's match length, its time.
    pub fn observe(&mut self, lookup: bool, rows: usize, accepted: usize, offered: usize, m: usize, ms: f64) {
        let t = rows.min(16);
        self.cost[t] = if self.seen[t] { 0.9 * self.cost[t] + 0.1 * ms } else { ms };
        self.seen[t] = true;
        if lookup {
            let b = bucket(m);
            // Per-draft acceptance up to the first rejection.
            let trials = accepted + (accepted < offered) as usize;
            self.q_hit[b] = 0.98 * self.q_hit[b] + accepted as f64;
            self.q_all[b] = 0.98 * self.q_all[b] + trials as f64;
        } else {
            self.mtp_e = 0.95 * self.mtp_e + 0.05 * (accepted + 1) as f64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposes_the_continuation_of_a_repeat() {
        let mut d = SuffixDrafter::new(3, 32);
        d.append(&[1, 2, 3, 4, 5, 6, 7, 9, 9, 2, 3, 4]);
        assert_eq!(d.propose(3), vec![5, 6, 7]);
        assert_eq!(d.last_match(), 3);
        d.append(&[8]);
        assert!(d.propose(3).is_empty());
    }

    #[test]
    fn policy_prefers_accepted_lookups() {
        let mut p = DraftPolicy::default();
        for _ in 0..50 {
            p.observe(false, 3, 1, 2, 0, 35.0);
            p.observe(true, 8, 7, 7, 12, 45.0);
        }
        assert_eq!(p.choose(2, 7, 12), 7);
        let mut p = DraftPolicy::default();
        for _ in 0..50 {
            p.observe(false, 3, 2, 2, 0, 35.0);
            p.observe(true, 8, 0, 7, 3, 45.0);
        }
        assert_eq!(p.choose(2, 7, 3), 0);
    }

    #[test]
    fn prefers_the_longest_match() {
        let mut d = SuffixDrafter::new(3, 32);
        d.append(&[0, 2, 3, 4, 10, 1, 2, 3, 4, 20, 7, 1, 2, 3, 4]);
        assert_eq!(d.propose(1), vec![20]);
        assert_eq!(d.last_match(), 4);
    }
}
