//! Multi-conversation prompt cache (WORKPLAN 1.2). The engine keeps one live sequence; when a request moves to
//! another conversation, the live one's last turn-start checkpoint (recurrent state + attention KV up to there) is
//! exported here, and a later request that extends a cached prefix imports it instead of prefilling again.
//!
//! Entries live in RAM up to `BESPOKE_PCACHE_RAM_MB` (default 8192), then spill to `BESPOKE_PCACHE_DIR` (default
//! none: dropped) up to `BESPOKE_PCACHE_DISK_GB` (default 64). Least recently used goes first. An entry whose tokens
//! are a prefix of a newly saved one (the same conversation, later turn) is replaced.

use crate::CheckpointBlob;
use std::path::PathBuf;

enum Store {
    /// In RAM, in whatever storage the backend produced (a Vec, or its pinned arena).
    Ram(Box<dyn CheckpointBlob>),
    Disk(PathBuf),
}

struct Entry {
    tokens: Vec<u32>,
    /// Positions the entry can resume from, ascending; the last is tokens.len() (in-prompt checkpoints, N.3e).
    points: Vec<usize>,
    store: Store,
    bytes: usize,
    used: u64,
}

pub struct PromptCache {
    entries: Vec<Entry>,
    clock: u64,
    ram_budget: usize,
    disk_budget: usize,
    dir: Option<PathBuf>,
    seq: u64,
}

impl Default for PromptCache {
    fn default() -> Self {
        Self::from_env()
    }
}

impl PromptCache {
    pub fn from_env() -> Self {
        let num = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let dir = std::env::var("BESPOKE_PCACHE_DIR").ok().filter(|d| !d.is_empty()).map(PathBuf::from);
        if let Some(d) = &dir {
            let _ = std::fs::create_dir_all(d);
            // Spill files from an earlier run describe another process's state: clear them.
            if let Ok(rd) = std::fs::read_dir(d) {
                for e in rd.flatten() {
                    if e.file_name().to_string_lossy().starts_with("pc-") {
                        let _ = std::fs::remove_file(e.path());
                    }
                }
            }
        }
        PromptCache {
            entries: vec![],
            clock: 0,
            ram_budget: num("BESPOKE_PCACHE_RAM_MB", 8192) << 20,
            disk_budget: num("BESPOKE_PCACHE_DISK_GB", 64) << 30,
            dir,
            seq: 0,
        }
    }

    pub fn with_budgets(ram_bytes: usize, disk_bytes: usize, dir: Option<PathBuf>) -> Self {
        PromptCache { entries: vec![], clock: 0, ram_budget: ram_bytes, disk_budget: disk_bytes, dir, seq: 0 }
    }

    /// The longest resumable prefix of `prompt` in the cache (0: none): over every entry, its largest point within
    /// the entry's common prefix with `prompt` (strictly shorter than `prompt`).
    pub fn best(&self, prompt: &[u32]) -> usize {
        self.entries
            .iter()
            .filter_map(|e| {
                let l = e.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len().saturating_sub(1));
                e.points.iter().copied().filter(|&p| p <= l).max()
            })
            .max()
            .unwrap_or(0)
    }

    pub fn contains(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens == tokens)
    }

    /// The data of the entry for exactly `tokens` (a copy), marking it used.
    pub fn get(&mut self, tokens: &[u32]) -> Option<Vec<u8>> {
        self.with_entry(tokens, |b| {
            let mut v = Vec::with_capacity(b.len());
            b.write_to(&mut v).ok().map(|_| v)
        })
        .flatten()
    }

    /// Run `f` on the entry for exactly `tokens` without copying a RAM entry (W1 step 7: the old clone of a ~336 MiB
    /// entry cost as much as the import), marking it used; a disk entry is read first.
    pub fn with_entry<R>(&mut self, tokens: &[u32], f: impl FnOnce(&dyn CheckpointBlob) -> R) -> Option<R> {
        self.clock += 1;
        let clock = self.clock;
        // The entry for exactly `tokens`, or one that extends them with a point at their end (N.3e).
        let n = tokens.len();
        let e = self
            .entries
            .iter_mut()
            .filter(|e| e.tokens.len() >= n && e.tokens[..n] == *tokens && e.points.contains(&n))
            .min_by_key(|e| e.tokens.len())?;
        e.used = clock;
        match &e.store {
            Store::Ram(b) => Some(f(b.as_ref())),
            Store::Disk(p) => std::fs::read(p).ok().map(|v| f(&v)),
        }
    }

    /// Spill / drop least recently used RAM entries until `need` more bytes fit the RAM budget (before an export into
    /// backend storage of that size, e.g. a pinned arena sized like the budget).
    pub fn make_room(&mut self, need: usize) {
        self.enforce_with(need);
    }

    /// Add an entry (replacing entries whose tokens are a prefix of `tokens`), then enforce the budgets.
    pub fn put(&mut self, tokens: Vec<u32>, data: Vec<u8>) {
        self.put_blob(tokens, Box::new(data));
    }

    /// As `put`, for any blob.
    pub fn put_blob(&mut self, tokens: Vec<u32>, data: Box<dyn CheckpointBlob>) {
        self.clock += 1;
        let mut i = 0;
        while i < self.entries.len() {
            let e = &self.entries[i];
            if e.tokens.len() <= tokens.len() && tokens[..e.tokens.len()] == e.tokens[..] {
                let e = self.entries.remove(i);
                if let Store::Disk(p) = e.store {
                    let _ = std::fs::remove_file(p);
                }
            } else {
                i += 1;
            }
        }
        let bytes = data.len();
        let n = tokens.len();
        let mut points: Vec<usize> = data.points().into_iter().filter(|&p| p > 0 && p <= n).collect();
        points.push(n);
        points.sort_unstable();
        points.dedup();
        self.entries.push(Entry { tokens, points, store: Store::Ram(data), bytes, used: self.clock });
        self.enforce();
    }

    fn ram_used(&self) -> usize {
        self.entries.iter().filter(|e| matches!(e.store, Store::Ram(_))).map(|e| e.bytes).sum()
    }

    fn disk_used(&self) -> usize {
        self.entries.iter().filter(|e| matches!(e.store, Store::Disk(_))).map(|e| e.bytes).sum()
    }

    fn enforce(&mut self) {
        self.enforce_with(0);
    }

    fn enforce_with(&mut self, need: usize) {
        // RAM over budget: spill (or drop) the least recently used RAM entries.
        while self.ram_used() + need > self.ram_budget {
            let Some(i) = self.lru(|e| matches!(e.store, Store::Ram(_))) else { break };
            let spilled = match (&self.dir, &self.entries[i].store) {
                (Some(d), Store::Ram(v)) if self.entries[i].bytes <= self.disk_budget => {
                    self.seq += 1;
                    let p = d.join(format!("pc-{}-{}.bin", std::process::id(), self.seq));
                    std::fs::File::create(&p)
                        .and_then(|f| {
                            let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
                            v.write_to(&mut w)?;
                            std::io::Write::flush(&mut w)
                        })
                        .ok()
                        .map(|_| p)
                }
                _ => None,
            };
            match spilled {
                Some(p) => self.entries[i].store = Store::Disk(p),
                None => {
                    self.entries.remove(i);
                }
            }
        }
        while self.disk_used() > self.disk_budget {
            let Some(i) = self.lru(|e| matches!(e.store, Store::Disk(_))) else { break };
            if let Store::Disk(p) = self.entries.remove(i).store {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    fn lru(&self, f: impl Fn(&Entry) -> bool) -> Option<usize> {
        self.entries.iter().enumerate().filter(|(_, e)| f(e)).min_by_key(|(_, e)| e.used).map(|(i, _)| i)
    }

    /// (entries, RAM bytes, disk bytes), for logs.
    pub fn stats(&self) -> (usize, usize, usize) {
        (self.entries.len(), self.ram_used(), self.disk_used())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_match_replace_and_spill() {
        let dir = std::env::temp_dir().join(format!("bespoke-pc-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut c = PromptCache::with_budgets(10, 100, Some(dir.clone()));
        c.put(vec![1, 2, 3], vec![0; 6]);
        assert_eq!(c.best(&[1, 2, 3, 4]), 3);
        assert_eq!(c.best(&[1, 2, 3]), 0); // must be a strict prefix
        // Same conversation, later turn: replaces the shorter entry.
        c.put(vec![1, 2, 3, 4, 5], vec![1; 6]);
        assert_eq!(c.stats().0, 1);
        // Another conversation: RAM over budget (12 > 10) → the older entry spills to disk.
        c.put(vec![9, 9], vec![2; 6]);
        let (n, ram, disk) = c.stats();
        assert_eq!((n, ram, disk), (2, 6, 6));
        assert_eq!(c.get(&[1, 2, 3, 4, 5]).unwrap(), vec![1; 6]);
        assert_eq!(c.best(&[1, 2, 3, 4, 5, 6]), 5);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(test)]
mod tests_points {
    use super::*;

    struct Pts(Vec<u8>, Vec<usize>);
    impl CheckpointBlob for Pts {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
            w.write_all(&self.0)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn points(&self) -> Vec<usize> {
            self.1.clone()
        }
    }

    #[test]
    fn resumes_at_an_inner_point() {
        let mut c = PromptCache::with_budgets(1 << 20, 0, None);
        let toks: Vec<u32> = (0..40).collect();
        c.put_blob(toks.clone(), Box::new(Pts(vec![1; 8], vec![16, 32])));
        // Shares 20 tokens: the point at 16.
        let mut p: Vec<u32> = (0..20).collect();
        p.extend([99, 98, 97]);
        assert_eq!(c.best(&p), 16);
        assert_eq!(c.with_entry(&p[..16], |b| b.len()), Some(8));
        // The whole entry plus more: its end.
        let mut q = toks.clone();
        q.push(7);
        assert_eq!(c.best(&q), 40);
        // Shares 10 tokens: nothing (no point at or below 10).
        let mut r: Vec<u32> = (0..10).collect();
        r.push(500);
        assert_eq!(c.best(&r), 0);
    }
}
