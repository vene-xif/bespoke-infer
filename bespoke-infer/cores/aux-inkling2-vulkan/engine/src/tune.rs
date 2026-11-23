//! Autotuned kernel choices (bespoke-infer rule: kernels are templates plus tuned parameters). For every distinct
//! mat-vec shape the engine uses, candidates are timed on the card with the real tensor and the fastest is kept.
//! Results persist in a JSON file per card (bundle artifact): `AUX_TUNE_DIR` or ~/.cache/aux-inkling2.

use crate::gpu::{self, Arena, Gpu, Place, Push, Rec};
use crate::model::Tensor;
use anyhow::Result;
use std::collections::BTreeMap;

/// Kernel choice for a mat-vec: 0 = mmv (one row per wave, global loads), r > 0 = mmv3 with r rows per workgroup.
pub type Choice = u32;

#[derive(Default)]
pub struct Tune {
    pub map: BTreeMap<String, Choice>,
    pub path: Option<std::path::PathBuf>,
    pub dirty: bool,
}

pub fn key(t: &Tensor, moe: bool, nb: u32) -> String {
    format!("f{}-k{}-m{}-rb{}-{}-nb{}", t.fmt, t.k(), t.rows(), t.row_bytes, if moe { "moe" } else { "dense" }, nb)
}

impl Tune {
    pub fn load(card: &str) -> Tune {
        let dir = std::env::var("AUX_TUNE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/aux-inkling2"));
        let path = dir.join(format!("tune-{}.json", card.replace(':', "-")));
        let map = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<BTreeMap<String, Choice>>(&b).ok())
            .unwrap_or_default();
        Tune { map, path: Some(path), dirty: false }
    }

    pub fn save(&mut self) {
        if !self.dirty {
            return;
        }
        if let Some(p) = &self.path {
            let _ = std::fs::create_dir_all(p.parent().unwrap());
            let _ = std::fs::write(p, serde_json::to_vec_pretty(&self.map).unwrap());
        }
        self.dirty = false;
    }
}

/// Time candidates for tensor `t` (dense with `nb` rows, or expert mode with 8 pairs) and return the fastest choice.
pub fn tune_one(g: &Gpu, t: &Tensor, moe: bool, nb: u32, tabs: u64, ones: u64) -> Result<Choice> {
    let mut a = Arena::new(Place::DeviceOnly, 0);
    let mut h = Arena::new(Place::Device, 0);
    let k = t.k();
    let m = t.rows();
    let pairs = if moe { 8u32 } else { 1 };
    let x = a.alloc(g, 16 * k.max(64) * 4)?;
    let y = a.alloc(g, (nb.max(pairs) as usize) * m * 4)?;
    let ids = h.alloc(g, 64 * 4)?;
    ids.write(0, &(0..64u32).map(|i| i * 13 % 128).collect::<Vec<_>>());
    let tick = h.alloc(g, 256)?;
    tick.write(0, &[1u32; 4]);
    let fence = g.fence()?;
    let mut best = (f64::MAX, 0u32);
    let mut cands: Vec<Choice> = vec![0];
    for r in [4u32, 8, 16] {
        if r as usize * ((t.row_bytes + 7) / 4) <= 8192 {
            cands.push(r);
        }
    }
    for c in cands {
        let (pipe, wgs) = if c == 0 {
            (g.pipe("mmv", &[t.fmt, if moe { 1 } else { nb }, moe as u32, 0])?, m)
        } else {
            let rw = ((t.row_bytes + 7) / 4) as u32;
            (g.pipe("mmv3", &[t.fmt, if moe { 1 } else { nb }, moe as u32, c, rw, 1, 0, 0])?, m.div_ceil(c as usize))
        };
        let n = if moe { pairs } else { nb };
        let push = Push::new()
            .p(t.addr)
            .p(x.addr)
            .p(y.addr)
            .p(tick.addr)
            .p(ids.addr)
            .p(ones)
            .u(t.row_bytes as u32)
            .u(k as u32)
            .u(m as u32)
            .u(n)
            .u(k as u32)
            .u(m as u32)
            .u(8)
            .u(t.expert_bytes as u32)
            .u(0)
            .u(0)
            .f(1.0)
            .u(0)
            .p(tabs);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, true)?;
        for _ in 0..8 {
            rec.dispatch(g, &pipe, &push, (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, pairs));
        }
        rec.end(g)?;
        gpu::submit(g, g.cq, rec.cb, fence)?;
        gpu::wait(g, fence, 0)?;
        let mut prof = BTreeMap::new();
        rec.profile(g, &mut prof)?;
        let (ns, cnt) = prof.values().next().copied().unwrap_or((f64::MAX, 1));
        // skip the first (cold) run by using the mean of all: fine for ranking
        let per = ns / cnt as f64;
        if per < best.0 {
            best = (per, c);
        }
        unsafe { g.device.free_command_buffers(g.pool, &[rec.cb]) };
    }
    unsafe { g.device.destroy_fence(fence, None) };
    a.free_all(g);
    h.free_all(g);
    Ok(best.1)
}
