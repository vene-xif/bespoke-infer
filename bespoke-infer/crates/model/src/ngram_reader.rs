//! Strata-style on-drive reader for the paged n-gram table (WORKPLAN P0b, bespoke-infer/cores/vene-flashnext-cuda/plans/ngram-reader.md; Strata's
//! `src/ngram/ple_reader.cpp`): unbuffered (O_DIRECT) aligned 4 KiB page reads on a fixed pool of pinned I/O threads
//! (the queue depth; callers never do I/O), pages deduplicated against the reads already in flight, `prefetch` as soon
//! as a row id is known and `fetch` where the rows are needed, a bounded row cache (clock eviction), an SSD keep-alive
//! read while the table is in use, and counters. Rows of spilled pages are read from the side file directly (0.025 %).
use crate::ngram_pages::{PagedTable, DIM, PAGE, R};
use anyhow::{anyhow, Result};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[repr(C, align(4096))]
struct Page([u8; PAGE]);

/// One page read in flight (or just finished): the bytes once read, and the rows a prefetch wants cached from it.
struct Inflight {
    done: Mutex<Option<Result<Arc<Page>, String>>>,
    cv: Condvar,
    keep: Mutex<Vec<u64>>,
}

/// Bounded row cache, clock eviction (Strata's PleReader row cache).
struct Cache {
    map: HashMap<u64, u32>,
    keys: Vec<u64>,
    data: Vec<[u16; DIM]>,
    refb: Vec<bool>,
    hand: usize,
    cap: usize,
}

impl Cache {
    fn get(&mut self, r: u64) -> Option<[u16; DIM]> {
        let &i = self.map.get(&r)?;
        self.refb[i as usize] = true;
        Some(self.data[i as usize])
    }

    fn insert(&mut self, r: u64, v: &[u16; DIM]) {
        if self.cap == 0 || self.map.contains_key(&r) {
            return;
        }
        let i = if self.keys.len() < self.cap {
            self.keys.push(r);
            self.data.push(*v);
            self.refb.push(false);
            self.keys.len() - 1
        } else {
            while self.refb[self.hand] {
                self.refb[self.hand] = false;
                self.hand = (self.hand + 1) % self.cap;
            }
            let i = self.hand;
            self.hand = (self.hand + 1) % self.cap;
            self.map.remove(&self.keys[i]);
            self.keys[i] = r;
            self.data[i] = *v;
            i
        };
        self.map.insert(r, i as u32);
    }
}

#[derive(Default)]
struct Stats {
    requests: AtomicU64,
    rows: AtomicU64,
    cache_hits: AtomicU64,
    dedup: AtomicU64,
    reads: AtomicU64,
    spill_rows: AtomicU64,
    wait_us: AtomicU64,
    wait_max_us: AtomicU64,
    read_us: AtomicU64,
    read_max_us: AtomicU64,
}

struct Shared {
    pg: PagedTable,
    direct: File,
    /// (decode-time requests, batch requests): page index and its in-flight entry
    q: Mutex<(VecDeque<(u64, Arc<Inflight>)>, VecDeque<(u64, Arc<Inflight>)>)>,
    qcv: Condvar,
    inflight: Mutex<HashMap<u64, Arc<Inflight>>>,
    cache: Mutex<Cache>,
    st: Stats,
    t0: Instant,
    last_req_ms: AtomicU64,
    last_io_ms: AtomicU64,
}

pub struct Reader {
    sh: Arc<Shared>,
    pub depth: usize,
    pub cache_rows: usize,
}

pub(crate) fn cpus_from(spec: &str) -> Vec<usize> {
    let mut v = vec![];
    for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    v.extend(a..=b);
                }
            }
            None => v.extend(part.parse::<usize>().ok()),
        }
    }
    v
}

pub(crate) fn pin(cpus: &[usize]) {
    if cpus.is_empty() {
        return;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

fn now_ms(sh: &Shared) -> u64 {
    sh.t0.elapsed().as_millis() as u64
}

fn max_into(a: &AtomicU64, v: u64) {
    a.fetch_max(v, Relaxed);
}

fn worker(sh: Arc<Shared>, cpus: Vec<usize>) {
    pin(&cpus);
    loop {
        let (p, inf) = {
            let mut q = sh.q.lock().unwrap();
            loop {
                if let Some(j) = q.0.pop_front().or_else(|| q.1.pop_front()) {
                    break j;
                }
                q = sh.qcv.wait(q).unwrap();
            }
        };
        let t = Instant::now();
        let mut page = Box::new(Page([0u8; PAGE]));
        let r = sh.direct.read_exact_at(&mut page.0, (p + 1) * PAGE as u64).map(|_| Arc::<Page>::from(page)).map_err(|e| e.to_string());
        let us = t.elapsed().as_micros() as u64;
        sh.st.reads.fetch_add(1, Relaxed);
        sh.st.read_us.fetch_add(us, Relaxed);
        max_into(&sh.st.read_max_us, us);
        sh.last_io_ms.store(now_ms(&sh), Relaxed);
        // retire the entry and take the rows to cache under the map lock (requests attach rows under it too)
        let keep = {
            let mut m = sh.inflight.lock().unwrap();
            m.remove(&p);
            std::mem::take(&mut *inf.keep.lock().unwrap())
        };
        if let Ok(pg) = &r {
            if !keep.is_empty() {
                let rows: Vec<(u64, [u16; DIM])> = keep
                    .iter()
                    .map(|&id| {
                        let mut o = [0u16; DIM];
                        sh.pg.row_from_page(&pg.0, id, &mut o);
                        (id, o)
                    })
                    .collect();
                let mut c = sh.cache.lock().unwrap();
                for (id, o) in &rows {
                    c.insert(*id, o);
                }
            }
        }
        *inf.done.lock().unwrap() = Some(r);
        inf.cv.notify_all();
    }
}

fn keepalive(sh: Arc<Shared>, every_ms: u64) {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let n_pages = sh.pg.n_rows().div_ceil(R as u64);
    let mut page = Box::new(Page([0u8; PAGE]));
    loop {
        std::thread::sleep(Duration::from_millis(every_ms.min(50).max(5)));
        let now = now_ms(&sh);
        let (lr, li) = (sh.last_req_ms.load(Relaxed), sh.last_io_ms.load(Relaxed));
        if lr == 0 || now.saturating_sub(lr) > 60_000 || now.saturating_sub(li) < every_ms {
            continue;
        }
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let _ = sh.direct.read_exact_at(&mut page.0, (seed % n_pages + 1) * PAGE as u64);
        sh.last_io_ms.store(now_ms(&sh), Relaxed);
    }
}

impl Reader {
    /// The reader on `dir`'s ngram-pg.bin (O_DIRECT); `cache_mib` of decoded rows (320 B each + index).
    pub fn open(dir: &Path, pg: PagedTable, cache_mib: usize) -> Result<Reader> {
        let direct = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(dir.join("ngram-pg.bin"))?;
        let depth: usize = std::env::var("BESPOKE_NGRAM_IO_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(256).max(1);
        let cpus = cpus_from(&std::env::var("BESPOKE_NGRAM_IO_CPUS").or_else(|_| std::env::var("BESPOKE_HOST_CPUS")).unwrap_or_default());
        let cache_rows = (cache_mib << 20) / (DIM * 2 + 24);
        let sh = Arc::new(Shared {
            pg,
            direct,
            q: Mutex::new((VecDeque::new(), VecDeque::new())),
            qcv: Condvar::new(),
            inflight: Mutex::new(HashMap::new()),
            cache: Mutex::new(Cache { map: HashMap::with_capacity(cache_rows), keys: vec![], data: vec![], refb: vec![], hand: 0, cap: cache_rows }),
            st: Stats::default(),
            t0: Instant::now(),
            last_req_ms: AtomicU64::new(0),
            last_io_ms: AtomicU64::new(0),
        });
        for i in 0..depth {
            let (s, c) = (sh.clone(), cpus.clone());
            std::thread::Builder::new().name(format!("ngram-io-{i}")).stack_size(64 << 10).spawn(move || worker(s, c))?;
        }
        let ka: u64 = std::env::var("BESPOKE_NGRAM_KEEPALIVE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        if ka > 0 {
            let (s, c) = (sh.clone(), cpus.clone());
            std::thread::Builder::new().name("ngram-keepalive".into()).stack_size(64 << 10).spawn(move || {
                pin(&c);
                keepalive(s, ka)
            })?;
        }
        eprintln!("[ngram io] direct reads: {depth} in flight, row cache {cache_mib} MiB ({cache_rows} rows), I/O threads on CPUs {cpus:?}");
        Ok(Reader { sh, depth, cache_rows })
    }

    /// Queue the page reads of `rows` (not cached, not spilled); `keep`: the workers cache these rows on completion.
    /// Returns, per row, its in-flight entry.
    fn request(&self, rows: &[u64], batch: bool, keep: bool) -> Vec<Arc<Inflight>> {
        let sh = &self.sh;
        sh.last_req_ms.store(now_ms(sh).max(1), Relaxed);
        let mut out = Vec::with_capacity(rows.len());
        let mut new = vec![];
        {
            let mut m = sh.inflight.lock().unwrap();
            for &r in rows {
                let p = r / R as u64;
                let e = match m.get(&p) {
                    Some(e) => {
                        sh.st.dedup.fetch_add(1, Relaxed);
                        e.clone()
                    }
                    None => {
                        let e = Arc::new(Inflight { done: Mutex::new(None), cv: Condvar::new(), keep: Mutex::new(vec![]) });
                        m.insert(p, e.clone());
                        new.push((p, e.clone()));
                        e
                    }
                };
                if keep {
                    e.keep.lock().unwrap().push(r);
                }
                out.push(e);
            }
        }
        if !new.is_empty() {
            let n = new.len();
            let mut q = sh.q.lock().unwrap();
            if batch {
                // file order: neighbouring pages land together (Strata sorts a request's pages by offset)
                new.sort_unstable_by_key(|(p, _)| *p);
                q.1.extend(new);
            } else {
                q.0.extend(new);
            }
            drop(q);
            // one wake per page (notify_all woke every idle I/O thread on each decode prefetch: a herd on the
            // CPU tier's sibling threads)
            if n >= self.depth {
                sh.qcv.notify_all();
            } else {
                for _ in 0..n {
                    sh.qcv.notify_one();
                }
            }
        }
        out
    }

    /// Rows not cached and on unspilled pages, queued for reading into the cache; returns at once.
    pub fn prefetch(&self, ids: &[u64]) {
        let sh = &self.sh;
        sh.st.requests.fetch_add(1, Relaxed);
        let todo: Vec<u64> = {
            let c = sh.cache.lock().unwrap();
            ids.iter().copied().filter(|r| *r < sh.pg.n_rows() && !c.map.contains_key(r) && sh.pg.page_offset(*r).is_some()).collect()
        };
        if !todo.is_empty() && self.cache_rows > 0 {
            self.request(&todo, false, true);
        }
    }

    /// Rows `ids` (bf16 bits, in order): cached rows, rows already in flight (waited for) and new reads (queued, at
    /// batch priority for large requests), decoded here and cached.
    pub fn fetch(&self, ids: &[u64]) -> Result<Vec<[u16; DIM]>> {
        let sh = &self.sh;
        sh.st.requests.fetch_add(1, Relaxed);
        sh.st.rows.fetch_add(ids.len() as u64, Relaxed);
        let mut out = vec![[0u16; DIM]; ids.len()];
        let mut miss = vec![];
        {
            let mut c = sh.cache.lock().unwrap();
            for (i, &r) in ids.iter().enumerate() {
                match c.get(r) {
                    Some(v) => out[i] = v,
                    None => miss.push(i),
                }
            }
        }
        sh.st.cache_hits.fetch_add((ids.len() - miss.len()) as u64, Relaxed);
        let mut paged = vec![];
        for &i in &miss {
            let r = ids[i];
            if r >= sh.pg.n_rows() {
                return Err(anyhow!("n-gram row {r} out of range"));
            }
            if sh.pg.page_offset(r).is_some() {
                paged.push(i);
            } else {
                sh.st.spill_rows.fetch_add(1, Relaxed);
                out[i] = sh.pg.row_bits(r)?;
            }
        }
        if paged.is_empty() {
            return Ok(out);
        }
        let rows: Vec<u64> = paged.iter().map(|&i| ids[i]).collect();
        let ents = self.request(&rows, rows.len() > 1024, false);
        let t = Instant::now();
        let mut c_new = Vec::with_capacity(paged.len());
        for (k, e) in ents.iter().enumerate() {
            let pg = {
                let mut d = e.done.lock().unwrap();
                while d.is_none() {
                    d = e.cv.wait(d).unwrap();
                }
                d.as_ref().unwrap().clone()
            };
            let i = paged[k];
            match pg {
                Ok(p) => sh.pg.row_from_page(&p.0, ids[i], &mut out[i]),
                // a failed direct read: the buffered path once more, so the error names the row
                Err(e) => out[i] = sh.pg.row_bits(ids[i]).map_err(|e2| anyhow!("n-gram row {}: {e}; {e2}", ids[i]))?,
            }
            c_new.push(i);
        }
        let us = t.elapsed().as_micros() as u64;
        sh.st.wait_us.fetch_add(us, Relaxed);
        max_into(&sh.st.wait_max_us, us);
        if self.cache_rows > 0 {
            let mut c = sh.cache.lock().unwrap();
            for i in c_new {
                c.insert(ids[i], &out[i]);
            }
        }
        Ok(out)
    }

    /// The counters since the last call, as one line (and reset).
    pub fn stats_line(&self) -> String {
        let s = &self.sh.st;
        let g = |a: &AtomicU64| a.swap(0, Relaxed);
        let (req, rows, hits, dedup, reads, spill) = (g(&s.requests), g(&s.rows), g(&s.cache_hits), g(&s.dedup), g(&s.reads), g(&s.spill_rows));
        let (wait, wmax, rus, rmax) = (g(&s.wait_us), g(&s.wait_max_us), g(&s.read_us), g(&s.read_max_us));
        format!(
            "[ngram io] {req} requests, {rows} rows fetched ({hits} cache hits, {spill} spilled), {dedup} rows on pages in flight, \
             {reads} page reads ({:.1} MB, mean {:.0} µs, max {rmax} µs), fetch wait {:.1} ms total, max {wmax} µs; cache {} rows",
            reads as f64 * PAGE as f64 / 1e6,
            rus as f64 / reads.max(1) as f64,
            wait as f64 / 1e3,
            self.sh.cache.lock().unwrap().keys.len()
        )
    }
}
