//! Multi-conversation prompt cache (WORKPLAN 1.2). The engine keeps one live sequence; when a request moves to
//! another conversation, the live one's last turn-start checkpoint (recurrent state + attention KV up to there) is
//! exported here, and a later request that extends a cached prefix imports it instead of prefilling again.
//!
//! Entries live in RAM up to `BESPOKE_PCACHE_RAM_MB` (default 8192), then spill to `BESPOKE_PCACHE_DIR` (default
//! none: dropped) up to `BESPOKE_PCACHE_DISK_GB` (default 64). Least recently used goes first. An entry whose tokens
//! are a prefix of a newly saved one (the same conversation, later turn) is replaced.

use std::path::PathBuf;

enum Store {
    Ram(Vec<u8>),
    Disk(PathBuf),
}

struct Entry {
    tokens: Vec<u32>,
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

    /// Length of the longest cached entry that is a strict prefix of `prompt` (0: none).
    pub fn best(&self, prompt: &[u32]) -> usize {
        self.entries
            .iter()
            .filter(|e| e.tokens.len() < prompt.len() && prompt[..e.tokens.len()] == e.tokens[..])
            .map(|e| e.tokens.len())
            .max()
            .unwrap_or(0)
    }

    pub fn contains(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens == tokens)
    }

    /// The data of the entry for exactly `tokens`, marking it used.
    pub fn get(&mut self, tokens: &[u32]) -> Option<Vec<u8>> {
        self.clock += 1;
        let clock = self.clock;
        let e = self.entries.iter_mut().find(|e| e.tokens == tokens)?;
        e.used = clock;
        match &e.store {
            Store::Ram(v) => Some(v.clone()),
            Store::Disk(p) => std::fs::read(p).ok(),
        }
    }

    /// Add an entry (replacing entries whose tokens are a prefix of `tokens`), then enforce the budgets.
    pub fn put(&mut self, tokens: Vec<u32>, data: Vec<u8>) {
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
        self.entries.push(Entry { tokens, store: Store::Ram(data), bytes, used: self.clock });
        self.enforce();
    }

    fn ram_used(&self) -> usize {
        self.entries.iter().filter(|e| matches!(e.store, Store::Ram(_))).map(|e| e.bytes).sum()
    }

    fn disk_used(&self) -> usize {
        self.entries.iter().filter(|e| matches!(e.store, Store::Disk(_))).map(|e| e.bytes).sum()
    }

    fn enforce(&mut self) {
        // RAM over budget: spill (or drop) the least recently used RAM entries.
        while self.ram_used() > self.ram_budget {
            let Some(i) = self.lru(|e| matches!(e.store, Store::Ram(_))) else { break };
            let spilled = match (&self.dir, &self.entries[i].store) {
                (Some(d), Store::Ram(v)) if self.entries[i].bytes <= self.disk_budget => {
                    self.seq += 1;
                    let p = d.join(format!("pc-{}-{}.bin", std::process::id(), self.seq));
                    std::fs::write(&p, v).ok().map(|_| p)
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
