//! The prompt path (docs/plans/hy4-core.md P1.5): a chunk of C tokens through every layer with GEMMs. Dense Q8_0
//! weights are dequantized to f16 per use and multiplied by Flash Next's hg7 tile GEMM; routed experts by its grouped
//! hg8 GEMM over the chunk's (expert, rows) items; attention by the token-path kernels in micro-batches. A layer's
//! non-resident experts are copied (DMA, a copy stream) into one half of a staging pool while the previous layer
//! computes from the other half.

use crate::dev::{Dev, A};
use crate::model::{Mat, Model};
#[allow(unused_imports)]
use anyhow::bail;
use anyhow::{ensure, Result};
use bespoke_sdk_weights::gguf::GgmlType;
use cudarc::driver::sys;

/// hg8's dynamic shared memory (Flash Next gguf.rs HG8_SMEM)
const HG8_SMEM: u32 = 101_376;

pub struct PfBuf {
    pub c: usize,
    s: usize,
    mb: usize,
    x: u64,
    post: u64,
    part: u64,
    xa: u64,
    xf: u64,
    y: u64,
    y2: u64,
    x16: u64,
    w16: u64,
    qa: u64,
    qr: u64,
    kvr: u64,
    g: u64,
    q: u64,
    qcat: u64,
    o: u64,
    ob: u64,
    iq: u64,
    ik: u64,
    ivt: u64,
    wt: u64,
    score: u64,
    keys: u64,
    knk: u64,
    ws: u64,
    pos: u64,
    lo: u64,
    nk: u64,
    rl: u64,
    ids: u64,
    rw: u64,
    lat: u64,
    lat16: u64,
    gu: u64,
    h16: u64,
    yd: u64,
    latout: u64,
    gu_r: usize,
    work: u64,
    gidx: u64,
    first: u64,
    perm: u64,
    wsort: u64,
    eg_rows: u64,
    eg_valid: u64,
    eg_r: u64,
    eg_kvo: u64,
    pub stage: [u64; 2],
    pub stage_n: usize,
    copy: sys::CUstream,
    ev_copied: Vec<sys::CUevent>,
    ev_free: [sys::CUevent; 2],
    pub sms: u32,
}

fn ck(r: sys::CUresult, w: &str) -> Result<()> {
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "{w}: {r:?}");
    Ok(())
}

impl PfBuf {
    pub fn new(dev: &Dev, m: &Model, c: usize, stage_n: usize, max_blob: usize) -> Result<PfBuf> {
        let g = &m.g;
        let (e, hc) = (g.n_embd, g.hc);
        let hmax = *g.heads.iter().max().unwrap();
        let s = 1024.min(c);
        let mb = 64usize;
        let f = |n: usize| dev.alloc_zeroed(n * 4);
        let h = |n: usize| dev.alloc_zeroed(n * 2);
        let maxk = g.ix_top_k + g.ix_kpool;
        let gu_r = 8192usize;
        let cols = g.engram.cols() * g.engram.dim;
        let w16_n = (hmax * g.v_mla * e).max(g.n_ff * e).max(cols * e * (hc + 1));
        let mut ev_copied = vec![];
        for _ in 0..g.n_layer {
            let mut ev: sys::CUevent = std::ptr::null_mut();
            ck(unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) }, "cuEventCreate")?;
            ev_copied.push(ev);
        }
        let mut ev_free = [std::ptr::null_mut(); 2];
        for x in ev_free.iter_mut() {
            ck(unsafe { sys::cuEventCreate(x, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) }, "cuEventCreate")?;
        }
        let mut copy: sys::CUstream = std::ptr::null_mut();
        ck(unsafe { sys::cuStreamCreate(&mut copy, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) }, "cuStreamCreate")?;
        let mut sms = 0i32;
        let mut dv: sys::CUdevice = 0;
        ck(unsafe { sys::cuCtxGetDevice(&mut dv) }, "cuCtxGetDevice")?;
        ck(unsafe { sys::cuDeviceGetAttribute(&mut sms, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dv) }, "SM count")?;
        Ok(PfBuf {
            c,
            s,
            mb,
            x: f(c * hc * e)?,
            post: f(c * hc)?,
            part: f(c * 24 * 17)?,
            xa: f(c * e)?,
            xf: f(c * e)?,
            y: f(c * e)?,
            y2: f(c * e)?,
            x16: h((c * e).max(s * hmax * g.v_mla).max(c * g.n_ff.min(s * 16)).max(s * g.n_ff))?,
            w16: h(w16_n)?,
            qa: f(s * g.q_lora)?,
            qr: f(s * g.q_lora)?,
            kvr: f(s * g.kv_row())?,
            g: f(s * hmax * g.v_mla)?,
            q: f(s * hmax * g.k_mla)?,
            qcat: f(s * hmax * g.kv_row())?,
            o: f(s * hmax * g.kv_lora)?,
            ob: f(s * hmax * g.v_mla)?,
            iq: f(s * g.ix_heads * g.ix_dim)?,
            ik: f(s * g.ix_dim)?,
            ivt: f(s * 2 * g.ix_dim)?,
            wt: f(s * g.ix_heads)?,
            score: f(mb * (m.max_ctx / g.ix_kpool + 1))?,
            keys: f(mb * maxk)?,
            knk: f(mb)?,
            ws: f(mb * hmax * maxk.div_ceil(128) * 514)?,
            pos: f(c)?,
            lo: f(c)?,
            nk: f(c)?,
            rl: f(c * g.n_expert)?,
            ids: f(c * g.n_used)?,
            rw: f(c * g.n_used)?,
            lat: f(c * g.n_lat)?,
            lat16: h(c * g.n_lat)?,
            gu: f((gu_r * 2 * g.n_ff_exp).max(s * 2 * g.n_ff))?,
            h16: h((gu_r * g.n_ff_exp).max(s * g.n_ff))?,
            yd: f(c * g.n_used * g.n_lat)?,
            latout: f(c * g.n_lat)?,
            gu_r,
            work: dev.alloc_zeroed(c * g.n_used * 16 + 64 * 1024)?,
            gidx: f(c * g.n_used)?,
            first: f(c + 1)?,
            perm: f(c * g.n_used)?,
            wsort: f(c * g.n_used)?,
            eg_rows: dev.alloc_zeroed(g.engram.layers.len() * c * cols)?,
            eg_valid: f(c)?,
            eg_r: f(s * cols)?,
            eg_kvo: f(s * (hc + 1) * e)?,
            stage: [dev.alloc(stage_n.max(1) * max_blob)?, dev.alloc(stage_n.max(1) * max_blob)?],
            stage_n,
            copy,
            ev_copied,
            ev_free,
            sms: sms as u32,
        })
    }
}

/// gg_hgemm4 / hg7 segment table (kernels/gguf.cu Hg4Seg / Hg4Segs), by value.
fn segs_bytes(segs: &[(u64, u64, usize, usize, usize)], bn: usize) -> (Vec<u8>, i32) {
    let mut b = vec![0u8; 4 * 32 + 8];
    let mut tiles = 0i32;
    for (i, &(w, y, n, ldy, n_off)) in segs.iter().enumerate() {
        let o = i * 32;
        b[o..o + 8].copy_from_slice(&w.to_le_bytes());
        b[o + 8..o + 16].copy_from_slice(&y.to_le_bytes());
        b[o + 16..o + 20].copy_from_slice(&(n as i32).to_le_bytes());
        b[o + 20..o + 24].copy_from_slice(&tiles.to_le_bytes());
        b[o + 24..o + 28].copy_from_slice(&(ldy as i32).to_le_bytes());
        b[o + 28..o + 32].copy_from_slice(&(n_off as i32).to_le_bytes());
        tiles += n.div_ceil(bn) as i32;
    }
    b[128..132].copy_from_slice(&(segs.len() as i32).to_le_bytes());
    (b, tiles)
}

impl Model {
    /// y[m][ldy] (f32) = x16[m][k] (f16) · W16ᵀ for up to 4 f16 weights [n][k] (segments: weight, output, n, ldy)
    fn hg7(&self, x16: u64, m: usize, k: usize, segs: &[(u64, u64, usize, usize, usize)]) -> Result<()> {
        ensure!(k % 32 == 0 && !segs.is_empty() && segs.len() <= 4, "hg7: k {k}, {} segments", segs.len());
        let narrow = segs.iter().all(|s| s.2 <= 128);
        let bn = if narrow || m.div_ceil(128) * segs.iter().map(|s| s.2.div_ceil(256)).sum::<usize>() < 1024 { 128 } else { 256 };
        let (name, threads, smem) = if bn == 256 { ("gg_hg7_256", 256, 98304) } else { ("gg_hg7_128", 128, 49152) };
        let (sb, tiles) = segs_bytes(segs, bn);
        self.dev.launch_struct(name, ((m.div_ceil(128) * tiles as usize) as u32, 1, 1), threads, smem, &[A::P(x16)], &sb, &[A::I(m as i32), A::I(k as i32), A::I(tiles), A::I(4)])
    }

    /// W (Q8_0 [n][k], or a slice of rows) → f16 [n][k] in the weight scratch
    fn deq16(&self, w: u64, row_bytes: usize, k: usize, n: usize, dst: u64) -> Result<()> {
        self.dev.launch("gg_deq_f16_q8_0", (n as u32, 1, 1), 256, 0, &[A::P(w), A::L(row_bytes as i64), A::I(k as i32), A::P(dst)])
    }

    /// A dense quantized linear over m rows of f32 x (ld apart): x → f16, W → f16, hg7. F32 weights: the f32 GEMV.
    fn mm_rows(&self, pf: &PfBuf, mt: &Mat, x: u64, ldx: usize, m: usize, y: u64, ldy: usize, alpha: f32) -> Result<()> {
        if mt.ty == GgmlType::F32 {
            return self.mm_f32(mt, x, ldx, m, y, ldy, alpha);
        }
        ensure!(mt.ty == GgmlType::Q8_0 && alpha == 1.0, "prompt path: {:?} dense weights", mt.ty);
        let tot = m * mt.k;
        self.dev.launch("hy_to_f16", ((tot as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(x), A::L(ldx as i64), A::I(mt.k as i32), A::L(tot as i64), A::P(pf.x16)])?;
        self.deq16(mt.w, mt.row_bytes, mt.k, mt.n, pf.w16)?;
        self.hg7(pf.x16, m, mt.k, &[(pf.w16, y, mt.n, ldy, 0)])
    }

    /// Run `ids` (positions p0 ..) through the prompt path in chunks of up to pf.c tokens; logits of the last row when
    /// `want` > 0 (want must be 1 or 0 here).
    pub(crate) fn prompt(&mut self, ids: &[u32], p0: usize, want: usize) -> Result<Vec<f32>> {
        let c = self.pf.as_ref().unwrap().c;
        let mut out = vec![];
        let mut i = 0;
        while i < ids.len() {
            let n = (ids.len() - i).min(c);
            let last = i + n == ids.len();
            self.prompt_chunk(p0 + i, n, last && want > 0)?;
            if last && want > 0 {
                out = self.dev.dtoh(self.s.logits, self.g.n_vocab)?;
            }
            i += n;
        }
        Ok(out)
    }

    fn prompt_chunk(&mut self, p0: usize, c: usize, logits: bool) -> Result<()> {
        let g = self.g.clone();
        self.dev.bind()?;
        let pf = self.pf.take().unwrap();
        let r = self.prompt_chunk_inner(&pf, &g, p0, c, logits);
        self.pf = Some(pf);
        r
    }

    fn prompt_chunk_inner(&self, pf: &PfBuf, g: &crate::geo::Geo, p0: usize, c: usize, logits: bool) -> Result<()> {
        let (e, hc) = (g.n_embd, g.hc);
        let d = &self.dev;
        // embeddings → x (every stream), positions
        {
            let mut xs = vec![0f32; c * hc * e];
            for r in 0..c {
                let id = self.tokens[p0 + r] as usize;
                ensure!(id < g.n_vocab, "token {id} outside the vocabulary");
                let row = &self.tok_embd[id * self.tok_row..(id + 1) * self.tok_row];
                let x0 = r * hc * e;
                for b in 0..e / 32 {
                    let blk = &row[b * 34..b * 34 + 34];
                    let dd = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    for j in 0..32 {
                        xs[x0 + b * 32 + j] = dd * blk[2 + j] as i8 as f32;
                    }
                }
                for st in 1..hc {
                    xs.copy_within(x0..x0 + e, x0 + st * e);
                }
            }
            d.htod(pf.x, &xs)?;
            let pos: Vec<i32> = (0..c).map(|r| (p0 + r) as i32).collect();
            let lo: Vec<i32> = pos.iter().map(|&p| (p - g.n_swa as i32 + 1).max(0)).collect();
            let nk: Vec<i32> = pos.iter().zip(&lo).map(|(&p, &l)| p - l + 1).collect();
            d.htod(pf.pos, &pos)?;
            d.htod(pf.lo, &lo)?;
            d.htod(pf.nk, &nk)?;
        }
        // Engram rows of the chunk (host reads, deduplicated by row)
        let cols = g.engram.cols();
        let dim = g.engram.dim;
        let nmod = g.engram.layers.len();
        {
            let mut reqs: Vec<(usize, u64)> = Vec::with_capacity(nmod * c * cols);
            let mut valid = vec![0f32; c];
            let mut rows = vec![0u64; cols];
            for m in 0..nmod {
                for r in 0..c {
                    let ok = g.engram.rows_of(m, &self.tokens, p0 + r, &mut rows);
                    if m == 0 {
                        valid[r] = if ok { 1.0 } else { 0.0 };
                    }
                    for (cc, &row) in rows.iter().enumerate() {
                        reqs.push((((m * c + r) * cols + cc) * dim, row));
                    }
                }
            }
            let mut host = vec![0u8; nmod * c * cols * dim];
            self.engram.read_rows(&reqs, &mut host)?;
            d.htod(pf.eg_rows, &host)?;
            d.htod(pf.eg_valid, &valid)?;
        }
        // the experts in VRAM now (host copy of every MoE layer's slot table)
        let slots: Vec<Vec<i32>> = (0..g.n_layer).map(|il| if self.layers[il].dense { Ok(vec![]) } else { d.dtoh::<i32>(self.layers[il].slot, g.n_expert) }).collect::<Result<_>>()?;
        // copy stream: layer il's non-resident experts into stage[il % 2] once compute has freed it
        // each MoE layer's staging map: its non-resident experts in id order
        let stage_of: Vec<Vec<i64>> = (0..g.n_layer)
            .map(|il| {
                let mut k = 0i64;
                (0..if self.layers[il].dense { 0 } else { g.n_expert })
                    .map(|x| {
                        if slots[il][x] < 0 {
                            k += 1;
                            k - 1
                        } else {
                            -1
                        }
                    })
                    .collect()
            })
            .collect();
        let issue = |il: usize, this: &Self| -> Result<()> {
            if this.layers[il].dense { return Ok(()); }
            let (host_off, blob) = (this.layers[il].host_off, this.layers[il].blob);
            let half = il % 2;
            ck(unsafe { sys::cuStreamWaitEvent(pf.copy, pf.ev_free[half], 0) }, "wait free")?;
            let mut map = vec![-1i64; g.n_expert];
            let mut k = 0usize;
            for x in 0..g.n_expert {
                if slots[il][x] < 0 {
                    ensure!(k < pf.stage_n, "layer {il}: {} non-resident experts, the staging holds {}", k + 1, pf.stage_n);
                    let src = unsafe { this.store.ptr.add(host_off + x * blob) };
                    ck(
                        unsafe { sys::cuMemcpyHtoDAsync_v2(pf.stage[half] + (k * blob) as u64, src as *const _, blob, pf.copy) },
                        "stage copy",
                    )?;
                    map[x] = k as i64;
                    k += 1;
                }
            }
            ck(unsafe { sys::cuEventRecord(pf.ev_copied[il], pf.copy) }, "record copied")?;
            debug_assert_eq!(map, stage_of[il]);
            Ok(())
        };
        // start the first two MoE layers' copies
        let moe: Vec<usize> = (0..g.n_layer).filter(|&il| !self.layers[il].dense).collect();
        // (the halves start free)
        for h in 0..2 {
            ck(unsafe { sys::cuEventRecord(pf.ev_free[h], d.cu_stream()) }, "record free")?;
        }
        let mut next_issue = 0usize;
        while next_issue < moe.len().min(2) {
            issue(moe[next_issue], self)?;
            next_issue += 1;
        }
        for il in 0..g.n_layer {
            if let Some(m) = self.layers[il].eg {
                let check = std::env::var("HY4_EG_CHECK").is_ok();
                let xin: Vec<f32> = if check { d.dtoh(pf.x, c * hc * e)? } else { vec![] };
                self.pf_engram(pf, il, m, c)?;
                if check {
                    let xo: Vec<f32> = d.dtoh(pf.x, c * hc * e)?;
                    let (cols, dim) = (g.engram.cols(), g.engram.dim);
                    let (mut num, mut dx) = (0f64, 0f64);
                    let mut w0 = 0;
                    while w0 < c {
                        let t = 8.min(c - w0);
                        d.htod(self.s.x, &xin[w0 * hc * e..(w0 + t) * hc * e])?;
                        d.dtod(self.s.eg_rows + (m * crate::model::W * cols * dim) as u64, pf.eg_rows + ((m * c + w0) * cols * dim) as u64, t * cols * dim)?;
                        d.dtod(self.s.eg_valid, pf.eg_valid + (w0 * 4) as u64, t * 4)?;
                        self.engram_layer(il, m, t)?;
                        let a: Vec<f32> = d.dtoh(self.s.x, t * hc * e)?;
                        for i in 0..t * hc * e {
                            let j = w0 * hc * e + i;
                            num += ((a[i] - xo[j]) as f64).powi(2);
                            dx += ((a[i] - xin[j]) as f64).powi(2);
                        }
                        w0 += t;
                    }
                    eprintln!("HY4_EG_CHECK layer {il}: update rel err {:.3e}", (num / dx.max(1e-30)).sqrt());
                }
            }
            if std::env::var("HY4_PF_TOKATTN").is_ok() {
                self.pf_tok_half(pf, il, p0, c, true)?;
            } else {
                self.pf_attention(pf, il, p0, c)?;
            }
            self.dump_x("pf", il, "a", pf.x, c)?;
            let check = std::env::var("HY4_PF_CHECK").ok().and_then(|v| v.parse::<usize>().ok()) == Some(il);
            let xin: Vec<f32> = if check { d.dtoh(pf.x, c * hc * e)? } else { vec![] };
            if std::env::var("HY4_PF_TOKFFN").is_ok() {
                if !self.layers[il].dense {
                    ck(unsafe { sys::cuStreamWaitEvent(d.cu_stream(), pf.ev_copied[il], 0) }, "wait copied")?;
                }
                self.pf_tok_half(pf, il, p0, c, false)?;
            } else {
                self.pf_ffn(pf, il, c, &slots[il], &stage_of[il])?;
            }
            if check {
                let xo: Vec<f32> = d.dtoh(pf.x, c * hc * e)?;
                let pids: Vec<i32> = d.dtoh(pf.ids, c * g.n_used)?;
                let mut flips = 0usize;
                let mut worst = (0f64, 0usize);
                let mut tot = (0f64, 0f64);
                let mut w0 = 0;
                while w0 < c {
                    let t = 8.min(c - w0);
                    d.htod(self.s.x, &xin[w0 * hc * e..(w0 + t) * hc * e])?;
                    let pos: Vec<i32> = (0..t).map(|r| (p0 + w0 + r) as i32).collect();
                    d.htod(self.s.pos, &pos)?;
                    self.ffn(il, t)?;
                    let a: Vec<f32> = d.dtoh(self.s.x, t * hc * e)?;
                    let tids: Vec<i32> = d.dtoh(self.s.ids, t * g.n_used)?;
                    for r in 0..t {
                        let mut ps: Vec<i32> = pids[(w0 + r) * g.n_used..(w0 + r + 1) * g.n_used].to_vec();
                        let mut ts: Vec<i32> = tids[r * g.n_used..(r + 1) * g.n_used].to_vec();
                        ps.sort();
                        ts.sort();
                        flips += ps.iter().filter(|x| !ts.contains(x)).count();
                        let (mut num, mut dx) = (0f64, 0f64);
                        for i in 0..hc * e {
                            let j = (w0 + r) * hc * e + i;
                            num += ((a[r * hc * e + i] - xo[j]) as f64).powi(2);
                            dx += ((a[r * hc * e + i] - xin[j]) as f64).powi(2);
                        }
                        tot.0 += num;
                        tot.1 += dx;
                        let rel = (num / dx.max(1e-30)).sqrt();
                        if rel > worst.0 {
                            worst = (rel, w0 + r);
                        }
                    }
                    w0 += t;
                }
                eprintln!("HY4_PF_CHECK layer {il}: update rel err {:.3e}, worst token {} {:.3e}, routing flips {flips} of {}", (tot.0 / tot.1).sqrt(), worst.1, worst.0, c * g.n_used);
            }
            self.dump_x("pf", il, "f", pf.x, c)?;
            if !self.layers[il].dense {
                // this layer's half is free once its experts ran; the next-but-one MoE layer's copies may start
                ck(unsafe { sys::cuEventRecord(pf.ev_free[il % 2], d.cu_stream()) }, "record free")?;
                if next_issue < moe.len() {
                    issue(moe[next_issue], self)?;
                    next_issue += 1;
                }
            }
        }
        if logits {
            d.dtod(self.s.x, pf.x + (((c - 1) * hc * e) * 4) as u64, hc * e * 4)?;
            self.head(1, 1)?;
        }
        // the token path's state: nothing else to carry (the caches hold the chunk)
        d.sync()
    }

    /// (debug bisection) a layer half of the chunk through the token path's 8-row windows
    fn pf_tok_half(&self, pf: &PfBuf, il: usize, p0: usize, c: usize, attn: bool) -> Result<()> {
        let (e, hc, d) = (self.g.n_embd, self.g.hc, &self.dev);
        let mut w0 = 0;
        while w0 < c {
            let t = 8.min(c - w0);
            d.dtod(self.s.x, pf.x + (w0 * hc * e * 4) as u64, t * hc * e * 4)?;
            let pos: Vec<i32> = (0..t).map(|r| (p0 + w0 + r) as i32).collect();
            let lo: Vec<i32> = pos.iter().map(|&p| (p - self.g.n_swa as i32 + 1).max(0)).collect();
            let nk: Vec<i32> = pos.iter().zip(&lo).map(|(&p, &l)| p - l + 1).collect();
            d.htod(self.s.pos, &pos)?;
            d.htod(self.s.lo, &lo)?;
            d.htod(self.s.nk, &nk)?;
            if attn { self.attention(il, t)?; } else { self.ffn(il, t)?; }
            d.dtod(pf.x + (w0 * hc * e * 4) as u64, self.s.x, t * hc * e * 4)?;
            w0 += t;
        }
        Ok(())
    }

    fn pf_engram(&self, pf: &PfBuf, il: usize, m: usize, c: usize) -> Result<()> {
        let g = &self.g;
        let (cols, dim, e, hc) = (g.engram.cols(), g.engram.dim, g.n_embd, g.hc);
        let eps = 1.1920929e-07f32;
        let l = &self.layers[il];
        let (lookup, kv, kvb, gate, gamma, hcs) = (l.eg_lookup, l.eg_kv.unwrap(), l.eg_kv_b, l.eg_gate, l.eg_gamma, l.eg_hcs);
        let mut t0 = 0;
        while t0 < c {
            let ts = pf.s.min(c - t0);
            self.dev.launch(
                "hy_engram_rows",
                (cols as u32, ts as u32, 1),
                dim.div_ceil(32) as u32 * 32,
                0,
                &[A::P(pf.eg_rows + ((m * c + t0) * cols * dim) as u64), A::P(pf.eg_valid + (t0 * 4) as u64), A::I(cols as i32), A::I(dim as i32), A::P(lookup), A::F(eps), A::P(pf.eg_r)],
            )?;
            self.mm_rows(pf, &kv, pf.eg_r, cols * dim, ts, pf.eg_kvo, (hc + 1) * e, 1.0)?;
            self.dev.launch(
                "hy_engram_mix",
                (ts as u32, 1, 1),
                512,
                0,
                &[A::P(pf.x + (t0 * hc * e * 4) as u64), A::P(pf.eg_kvo), A::P(kvb), A::I(hc as i32), A::I(e as i32), A::P(gate), A::P(gamma), A::P(hcs), A::P(pf.eg_valid + (t0 * 4) as u64), A::F(eps)],
            )?;
            t0 += ts;
        }
        Ok(())
    }

    fn pf_hc_pre(&self, pf: &PfBuf, c: usize, hcw: &[u64; 3], norm: u64, cur: u64) -> Result<()> {
        let g = &self.g;
        let (e, hc) = (g.n_embd, g.hc);
        let mut t0 = 0;
        while t0 < c {
            let ts = (c - t0).min(65535);
            self.dev.launch("hy_hc_part", (24, ts as u32, 1), 256, 0, &[A::P(pf.x + (t0 * hc * e * 4) as u64), A::I((hc * e) as i32), A::I((2 * hc) as i32), A::P(hcw[0]), A::P(pf.part)])?;
            self.dev.launch(
                "hy_hc_fin",
                (ts as u32, 1, 1),
                512,
                0,
                &[A::P(pf.x + (t0 * hc * e * 4) as u64), A::I(hc as i32), A::I(e as i32), A::I(0), A::P(pf.part), A::P(hcw[2]), A::P(hcw[1]), A::F(g.eps), A::F(g.hc_eps), A::F(g.hc_mag), A::P(cur + (t0 * e * 4) as u64), A::P(pf.post + (t0 * hc * 4) as u64), A::P(norm), A::F(g.eps)],
            )?;
            t0 += ts;
        }
        Ok(())
    }

    fn pf_hc_post(&self, pf: &PfBuf, c: usize, w: u64) -> Result<()> {
        let g = &self.g;
        self.dev.launch("hy_hc_post_norm", (12, c as u32, 1), 256, 0, &[A::P(pf.x), A::I(g.hc as i32), A::I(g.n_embd as i32), A::P(pf.y), A::P(pf.post), A::P(w), A::F(g.eps)])
    }

    fn pf_attention(&self, pf: &PfBuf, il: usize, p0: usize, c: usize) -> Result<()> {
        let g = &self.g;
        let a = &self.layers[il];
        let (e, h, km, kl, r, kr, vm) = (g.n_embd, a.h, g.k_mla, g.kv_lora, g.rope, g.kv_row(), g.v_mla);
        let nope = g.nope();
        let d = &self.dev;
        self.pf_hc_pre(pf, c, &a.hca, a.attn_norm, pf.xa)?;
        let mut t0 = 0;
        while t0 < c {
            let ts = pf.s.min(c - t0);
            let xa = pf.xa + (t0 * e * 4) as u64;
            let pos = pf.pos + (t0 * 4) as u64;
            // xa → f16 once for q_a, kv_a, gate
            let tot = ts * e;
            d.launch("hy_to_f16", ((tot as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(xa), A::L(e as i64), A::I(e as i32), A::L(tot as i64), A::P(pf.x16)])?;
            for (mt, y, n) in [(&a.q_a, pf.qa, g.q_lora), (&a.kv_a, pf.kvr, kr), (&a.gate, pf.g, h * vm)] {
                self.deq16(mt.w, mt.row_bytes, mt.k, mt.n, pf.w16)?;
                self.hg7(pf.x16, ts, e, &[(pf.w16, y, n, n, 0)])?;
            }
            if a.ix {
                self.mm_f32(a.ix_k.as_ref().unwrap(), xa, e, ts, pf.ik, g.ix_dim, 1.0)?;
            }
            self.rmsnorm(pf.qa, g.q_lora, ts, g.q_lora, a.q_a_norm, g.eps, pf.qr, g.q_lora)?;
            self.mm_rows(pf, &a.q_b, pf.qr, g.q_lora, ts, pf.q, h * km, 1.0)?;
            d.launch(
                "hy_kv_store_q8",
                (ts as u32, 1, 1),
                256,
                0,
                &[A::P(pf.kvr), A::I(kl as i32), A::I(r as i32), A::P(a.kv_a_norm), A::F(g.eps), A::P(pos), A::F(a.base), A::P(a.kv), A::I(a.ring as i32), A::I(self.kv_rb as i32)],
            )?;
            d.launch(
                "hy_rope",
                (((h * r / 2) as u32).div_ceil(256), ts as u32, 1),
                256,
                0,
                &[A::P(pf.q), A::I(h as i32), A::L(km as i64), A::L((h * km) as i64), A::I(nope as i32), A::I(r as i32), A::P(pos), A::F(a.base)],
            )?;
            // q_nope → latent per head (k_b), q_pe beside it
            for hh in 0..h {
                let tot = ts * nope;
                d.launch("hy_to_f16", ((tot as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(pf.q + (hh * km * 4) as u64), A::L((h * km) as i64), A::I(nope as i32), A::L(tot as i64), A::P(pf.x16)])?;
                self.deq16(a.k_b.w + (hh * kl * a.k_b.row_bytes) as u64, a.k_b.row_bytes, nope, kl, pf.w16)?;
                self.hg7(pf.x16, ts, nope, &[(pf.w16, pf.qcat + (hh * kr * 4) as u64, kl, h * kr, 0)])?;
            }
            self.ew("hy_copy_cols", ts * h * r, &[A::P(pf.q + (nope * 4) as u64), A::L(km as i64), A::P(pf.qcat + (kl * 4) as u64), A::L(kr as i64), A::I(r as i32), A::L((ts * h * r) as i64)])?;
            let scale = 1.0 / (km as f32).sqrt();
            let maxk = g.ix_top_k + g.ix_kpool;
            let kc = 128usize;
            if a.ix {
                let (dd, ih, kp) = (g.ix_dim, g.ix_heads, g.ix_kpool);
                self.mm_f32(a.ix_q_b.as_ref().unwrap(), pf.qr, g.q_lora, ts, pf.iq, ih * dd, 1.0)?;
                d.launch(
                    "hy_rope",
                    (((ih * r / 2) as u32).div_ceil(256), ts as u32, 1),
                    256,
                    0,
                    &[A::P(pf.iq), A::I(ih as i32), A::L(dd as i64), A::L((ih * dd) as i64), A::I((dd - r) as i32), A::I(r as i32), A::P(pos), A::F(a.base)],
                )?;
                self.rmsnorm(pf.ik, dd, ts, dd, a.ix_k_norm, g.eps, pf.ik, dd)?;
                self.mm_f32(a.ix_val.as_ref().unwrap(), pf.ik, dd, ts, pf.ivt, 2 * dd, 1.0)?;
                self.mm_f32(a.ix_gate.as_ref().unwrap(), pf.ik, dd, ts, pf.ivt + (dd * 4) as u64, 2 * dd, 1.0)?;
                d.launch("hy_store_rows_h", (1, ts as u32, 1), 256, 0, &[A::P(pf.ivt), A::I((2 * dd) as i32), A::P(a.ivg), A::I(self.ix_ring as i32), A::P(pos)])?;
                d.launch(
                    "hy_ix_pool",
                    (ts as u32, 1, 1),
                    dd as u32,
                    0,
                    &[A::P(a.ivg), A::I(self.ix_ring as i32), A::P(pos), A::I(kp as i32), A::I(dd as i32), A::P(a.ix_ape), A::P(a.ix_pnorm), A::F(g.eps), A::I(r as i32), A::F(a.base), A::P(a.pooled)],
                )?;
                self.mm_f32(a.ix_proj.as_ref().unwrap(), xa, e, ts, pf.wt, ih, 1.0 / ((dd * ih) as f32).sqrt())?;
                let top = g.ix_top_k / kp - 1;
                let npool_ld = self.max_ctx / kp + 1;
                let mut m0 = 0;
                while m0 < ts {
                    let mn = pf.mb.min(ts - m0);
                    let pm = pos + (m0 * 4) as u64;
                    d.launch(
                        "hy_ix_score",
                        ((((p0 + t0 + m0 + mn - 1) / kp) as u32).div_ceil(256).max(1), mn as u32, 1),
                        256,
                        ((ih * dd + ih) * 4) as u32,
                        &[A::P(pf.iq + (m0 * ih * dd * 4) as u64), A::P(pf.wt + (m0 * ih * 4) as u64), A::I(ih as i32), A::I(dd as i32), A::P(a.pooled), A::P(pm), A::I(kp as i32), A::P(pf.score), A::L(npool_ld as i64)],
                    )?;
                    d.launch(
                        "hy_ix_select",
                        (mn as u32, 1, 1),
                        1024,
                        0,
                        &[A::P(pf.score), A::L(npool_ld as i64), A::P(pm), A::I(kp as i32), A::I(top as i32), A::P(pf.keys), A::I(maxk as i32), A::P(pf.knk)],
                    )?;
                    let nchunk = maxk.div_ceil(kc);
                    d.launch(
                        "hy_attn",
                        (nchunk as u32, (h as u32).div_ceil(8), mn as u32),
                        256,
                        0,
                        &[A::P(pf.qcat + (m0 * h * kr * 4) as u64), A::I(h as i32), A::P(a.kv), A::I(0), A::P(pf.keys), A::I(maxk as i32), A::P(0), A::P(pf.knk), A::F(scale), A::I(nchunk as i32), A::I(kc as i32), A::P(pf.ws), A::I(self.kv_rb as i32)],
                    )?;
                    d.launch("hy_attn_combine", (h as u32, mn as u32, 1), 512, 0, &[A::I(h as i32), A::I(nchunk as i32), A::I(kc as i32), A::P(pf.knk), A::P(a.sinks), A::P(pf.ws), A::P(pf.o + (m0 * h * kl * 4) as u64)])?;
                    m0 += mn;
                }
            } else {
                let nchunk = g.n_swa.div_ceil(kc);
                let mut m0 = 0;
                while m0 < ts {
                    let mn = pf.mb.min(ts - m0);
                    let o = ((t0 + m0) * 4) as u64;
                    d.launch(
                        "hy_attn",
                        (nchunk as u32, (h as u32).div_ceil(8), mn as u32),
                        256,
                        0,
                        &[A::P(pf.qcat + (m0 * h * kr * 4) as u64), A::I(h as i32), A::P(a.kv), A::I(a.ring as i32), A::P(0), A::I(0), A::P(pf.lo + o), A::P(pf.nk + o), A::F(scale), A::I(nchunk as i32), A::I(kc as i32), A::P(pf.ws), A::I(self.kv_rb as i32)],
                    )?;
                    d.launch("hy_attn_combine", (h as u32, mn as u32, 1), 512, 0, &[A::I(h as i32), A::I(nchunk as i32), A::I(kc as i32), A::P(pf.nk + o), A::P(a.sinks), A::P(pf.ws), A::P(pf.o + (m0 * h * kl * 4) as u64)])?;
                    m0 += mn;
                }
            }
            // latent → value heads (v_b), gate, output
            for hh in 0..h {
                let tot = ts * kl;
                d.launch("hy_to_f16", ((tot as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(pf.o + (hh * kl * 4) as u64), A::L((h * kl) as i64), A::I(kl as i32), A::L(tot as i64), A::P(pf.x16)])?;
                self.deq16(a.v_b.w + (hh * vm * a.v_b.row_bytes) as u64, a.v_b.row_bytes, kl, vm, pf.w16)?;
                self.hg7(pf.x16, ts, kl, &[(pf.w16, pf.ob + (hh * vm * 4) as u64, vm, h * vm, 0)])?;
            }
            self.ew("hy_sigmoid_mul", ts * h * vm, &[A::P(pf.ob), A::P(pf.g), A::L((ts * h * vm) as i64)])?;
            self.mm_rows(pf, &a.wo, pf.ob, h * vm, ts, pf.y + (t0 * e * 4) as u64, e, 1.0)?;
            t0 += ts;
        }
        self.pf_hc_post(pf, c, a.post_attn)
    }

    fn pf_ffn(&self, pf: &PfBuf, il: usize, c: usize, slots: &[i32], staged: &[i64]) -> Result<()> {
        let g = &self.g;
        let f = &self.layers[il];
        let e = g.n_embd;
        let d = &self.dev;
        self.pf_hc_pre(pf, c, &f.hcf, f.ffn_norm, pf.xf)?;
        if f.dense {
            let ff = g.n_ff;
            let mut t0 = 0;
            while t0 < c {
                let ts = pf.s.min(c - t0);
                let xf = pf.xf + (t0 * e * 4) as u64;
                let tot = ts * e;
                d.launch("hy_to_f16", ((tot as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(xf), A::L(e as i64), A::I(e as i32), A::L(tot as i64), A::P(pf.x16)])?;
                // gate and up into the expert scratch (rows of 2 ff), SwiGLU → f16, down
                let (gt, up, dn) = (f.ffn_gate.unwrap(), f.ffn_up.unwrap(), f.ffn_down.unwrap());
                self.deq16(gt.w, gt.row_bytes, e, ff, pf.w16)?;
                self.hg7(pf.x16, ts, e, &[(pf.w16, pf.gu, ff, 2 * ff, 0)])?;
                self.deq16(up.w, up.row_bytes, e, ff, pf.w16)?;
                self.hg7(pf.x16, ts, e, &[(pf.w16, pf.gu + (ff * 4) as u64, ff, 2 * ff, 0)])?;
                let tot = ts * ff;
                d.launch("hy_swiglu_clamp_h", ((tot as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(pf.gu), A::I(ff as i32), A::L(tot as i64), A::F(0.0), A::P(pf.h16)])?;
                self.deq16(dn.w, dn.row_bytes, ff, e, pf.w16)?;
                self.hg7(pf.h16, ts, ff, &[(pf.w16, pf.y + (t0 * e * 4) as u64, e, e, 0)])?;
                t0 += ts;
            }
            return self.pf_hc_post(pf, c, f.post_ffn);
        }
        let (lat, ff, nu, ne) = (g.n_lat, g.n_ff_exp, g.n_used, g.n_expert);
        // router (f32), picks, latent input
        self.mm_f32(f.router.as_ref().unwrap(), pf.xf, e, c, pf.rl, ne, 1.0)?;
        d.launch(
            "hy_router",
            (c as u32, 1, 1),
            512,
            0,
            &[A::P(pf.rl), A::I(ne as i32), A::P(f.router_b), A::I(nu as i32), A::I(g.w_norm as i32), A::F(g.w_scale), A::P(pf.ids), A::P(pf.rw)],
        )?;
        self.mm_rows(pf, f.rdown.as_ref().unwrap(), pf.xf, e, c, pf.lat, lat, 1.0)?;
        let tot = c * lat;
        d.launch("hy_to_f16", ((tot as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(pf.lat), A::L(lat as i64), A::I(lat as i32), A::L(tot as i64), A::P(pf.lat16)])?;
        // the shared expert into y2 (rows of the chunk, sub-batched)
        {
            let (sg, su, sd) = (f.sh_gate.unwrap(), f.sh_up.unwrap(), f.sh_down.unwrap());
            let mut t0 = 0;
            while t0 < c {
                let ts = pf.s.min(c - t0);
                let xf = pf.xf + (t0 * e * 4) as u64;
                let tot = ts * e;
                d.launch("hy_to_f16", ((tot as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(xf), A::L(e as i64), A::I(e as i32), A::L(tot as i64), A::P(pf.x16)])?;
                self.deq16(sg.w, sg.row_bytes, e, ff, pf.w16)?;
                self.hg7(pf.x16, ts, e, &[(pf.w16, pf.gu, ff, 2 * ff, 0)])?;
                self.deq16(su.w, su.row_bytes, e, ff, pf.w16)?;
                self.hg7(pf.x16, ts, e, &[(pf.w16, pf.gu + (ff * 4) as u64, ff, 2 * ff, 0)])?;
                let tot = ts * ff;
                d.launch("hy_swiglu_clamp_h", ((tot as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(pf.gu), A::I(ff as i32), A::L(tot as i64), A::F(0.0), A::P(pf.h16)])?;
                self.deq16(sd.w, sd.row_bytes, ff, e, pf.w16)?;
                self.hg7(pf.h16, ts, ff, &[(pf.w16, pf.y2 + (t0 * e * 4) as u64, e, e, 0)])?;
                t0 += ts;
            }
        }
        // the routed experts: picks sorted by expert into items of <= 128 rows; rows' x gathered by gidx
        let ids: Vec<i32> = d.dtoh(pf.ids, c * nu)?;
        let wts: Vec<f32> = d.dtoh(pf.rw, c * nu)?;
        let mut by_e: Vec<Vec<usize>> = vec![vec![]; ne];
        for (q, &x) in ids.iter().enumerate() {
            by_e[x as usize].push(q);
        }
        let blob = f.blob;
        let (vram, gate_bytes, down_off, g_row, d_row, tg, td) = (f.vram, f.gate_bytes, f.down_off, f.g_row, f.d_row, f.tg, f.td);
        ensure!(gate_bytes == ff * g_row, "layer {il}: gate / up not contiguous");
        let mut work: Vec<u32> = vec![];
        let mut gidx: Vec<i32> = Vec::with_capacity(c * nu);
        let mut wsort: Vec<f32> = Vec::with_capacity(c * nu);
        let mut row_of_q = vec![0i32; c * nu];
        let mut items: Vec<(u64, usize, usize)> = vec![];
        for x in 0..ne {
            if by_e[x].is_empty() {
                continue;
            }
            let base = if slots[x] >= 0 { vram + slots[x] as u64 * blob as u64 } else { { ensure!(staged[x] >= 0, "layer {il}: expert {x} neither resident nor staged"); pf.stage[il % 2] + staged[x] as u64 * blob as u64 } };
            let mut k = 0;
            while k < by_e[x].len() {
                let n = (by_e[x].len() - k).min(128);
                items.push((base, gidx.len(), n));
                for &q in &by_e[x][k..k + n] {
                    row_of_q[q] = gidx.len() as i32;
                    gidx.push((q / nu) as i32);
                    wsort.push(wts[q]);
                }
                k += n;
            }
        }
        // per-token rows for the combine: token t's sorted rows in rank order
        let mut first = vec![0i32; c + 1];
        let mut perm = Vec::with_capacity(c * nu);
        for t in 0..c {
            first[t] = perm.len() as i32;
            for k in 0..nu {
                perm.push(row_of_q[t * nu + k]);
            }
        }
        first[c] = perm.len() as i32;
        d.htod(pf.gidx, &gidx)?;
        d.htod(pf.first, &first)?;
        d.htod(pf.perm, &perm)?;
        d.htod(pf.wsort, &wsort)?;
        // wait for this layer's staged copies
        ck(unsafe { sys::cuStreamWaitEvent(d.cu_stream(), pf.ev_copied[il], 0) }, "wait copied")?;
        // items in batches of <= gu_r rows: gate | up (hg8) → SwiGLU (clamp) f16 → down (hg8) → yd rows
        let lim = g.limit[il];
        let mut i0 = 0;
        while i0 < items.len() {
            let r0 = items[i0].1;
            let mut i1 = i0;
            while i1 < items.len() && items[i1].1 + items[i1].2 - r0 <= pf.gu_r {
                i1 += 1;
            }
            let rows = items[i1 - 1].1 + items[i1 - 1].2 - r0;
            work.clear();
            for &(w, rr0, n) in &items[i0..i1] {
                work.extend_from_slice(&[w as u32, (w >> 32) as u32, (rr0 - r0) as u32, n as u32]);
            }
            d.htod(pf.work, &work)?;
            let ni = i1 - i0;
            let n_gu = 2 * ff;
            let units = ni * (n_gu / 128);
            d.launch(
                &format!("gg_moe_hg8_{}", crate::model::suffix(tg)?),
                ((units as u32).min(pf.sms), 1, 1),
                256,
                HG8_SMEM,
                &[A::P(pf.work), A::I(ni as i32), A::P(pf.lat16), A::P(pf.gu), A::I(n_gu as i32), A::I(lat as i32), A::L(g_row as i64), A::P(pf.gidx + (r0 * 4) as u64), A::I(0)],
            )?;
            let tot = rows * ff;
            d.launch("hy_swiglu_clamp_h", ((tot as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(pf.gu), A::I(ff as i32), A::L(tot as i64), A::F(lim), A::P(pf.h16)])?;
            // down: same items, weights at the blob's down rows
            work.clear();
            for &(w, rr0, n) in &items[i0..i1] {
                let wd = w + down_off as u64;
                work.extend_from_slice(&[wd as u32, (wd >> 32) as u32, (rr0 - r0) as u32, n as u32]);
            }
            d.htod(pf.work, &work)?;
            let units = ni * (lat / 128);
            d.launch(
                &format!("gg_moe_hg8_{}", crate::model::suffix(td)?),
                ((units as u32).min(pf.sms), 1, 1),
                256,
                HG8_SMEM,
                &[A::P(pf.work), A::I(ni as i32), A::P(pf.h16), A::P(pf.yd + (r0 * lat * 4) as u64), A::I(lat as i32), A::I(ff as i32), A::L(d_row as i64), A::P(0), A::I(0)],
            )?;
            i0 = i1;
        }
        d.launch("hy_combine_rows", ((lat as u32).div_ceil(256), c as u32, 1), 256, 0, &[A::P(pf.yd), A::P(pf.first), A::P(pf.perm), A::P(pf.wsort), A::I(lat as i32), A::P(pf.latout)])?;
        self.mm_rows(pf, f.rup.as_ref().unwrap(), pf.latout, lat, c, pf.y, e, 1.0)?;
        self.ew("hy_add", c * e, &[A::P(pf.y), A::P(pf.y2), A::L((c * e) as i64)])?;
        self.pf_hc_post(pf, c, f.post_ffn)
    }
}


impl Model {
    /// Component checks of the prompt path against host f64 references (`vene-hy4-cuda selftest`): the dense hg7 GEMM
    /// (layer 1 q_a, Q8_0) and the expert hg8 gate | up and down (layer 1, expert 0) over random rows.
    pub fn selftest(&mut self) -> Result<()> {
        use bespoke_sdk_weights::gguf_dequant::dequant;
        self.dev.bind()?;
        let pf = self.pf.take().ok_or_else(|| anyhow::anyhow!("no prompt path"))?;
        let res = (|| -> Result<()> {
            let d = &self.dev;
            let mut seed = 12345u64;
            let mut rnd = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
            };
            // dense: q_a of layer 1, m rows
            let l = &self.layers[1];
            let mt = l.q_a;
            let m = 300usize;
            let x: Vec<f32> = (0..m * mt.k).map(|_| rnd()).collect();
            d.htod(pf.xa, &x)?;
            self.mm_rows(&pf, &mt, pf.xa, mt.k, m, pf.qa, mt.n, 1.0)?;
            let y: Vec<f32> = d.dtoh(pf.qa, m * mt.n)?;
            let wraw: Vec<u8> = d.dtoh(mt.w, mt.n * mt.row_bytes)?;
            let mut w = vec![0f32; mt.n * mt.k];
            dequant(mt.ty, &wraw, &mut w)?;
            let (mut num, mut den) = (0f64, 0f64);
            for r in 0..m {
                for n in 0..mt.n {
                    let mut acc = 0f64;
                    for k in 0..mt.k {
                        acc += x[r * mt.k + k] as f64 * w[n * mt.k + k] as f64;
                    }
                    num += (acc - y[r * mt.n + n] as f64).powi(2);
                    den += acc * acc;
                }
            }
            println!("selftest dense hg7 (layer 1 q_a, {m} rows): rel err {:.3e}", (num / den).sqrt());
            // experts: layer 1, expert 0 from the host store, 16 rows, gate | up then down via hg8
            let (lat, ff) = (self.g.n_lat, self.g.n_ff_exp);
            let blob = l.blob;
            let base = unsafe { self.store.ptr.add(l.host_off) };
            let host: &[u8] = unsafe { std::slice::from_raw_parts(base, blob) };
            let wd = d.alloc(blob)?;
            d.htod(wd, host)?;
            let mut wg = vec![0f32; 2 * ff * lat];
            dequant(l.tg, &host[..2 * ff * l.g_row], &mut wg)?;
            let mut wdn = vec![0f32; lat * ff];
            dequant(l.td, &host[l.down_off..l.down_off + lat * l.d_row], &mut wdn)?;
            let rows = 16usize;
            let xl: Vec<f32> = (0..rows * lat).map(|_| rnd()).collect();
            let x16: Vec<u16> = xl.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
            d.htod(pf.lat16, &x16)?;
            let gidx: Vec<i32> = (0..rows as i32).collect();
            d.htod(pf.gidx, &gidx)?;
            let work: Vec<u32> = vec![wd as u32, (wd >> 32) as u32, 0, rows as u32];
            d.htod(pf.work, &work)?;
            d.launch(
                &format!("gg_moe_hg8_{}", crate::model::suffix(l.tg)?),
                (((2 * ff / 128) as u32).min(pf.sms), 1, 1),
                256,
                HG8_SMEM,
                &[A::P(pf.work), A::I(1), A::P(pf.lat16), A::P(pf.gu), A::I((2 * ff) as i32), A::I(lat as i32), A::L(l.g_row as i64), A::P(pf.gidx), A::I(0)],
            )?;
            let gu: Vec<f32> = d.dtoh(pf.gu, rows * 2 * ff)?;
            let (mut num, mut den) = (0f64, 0f64);
            for r in 0..rows {
                for n in 0..2 * ff {
                    let mut acc = 0f64;
                    for k in 0..lat {
                        acc += half::f16::from_f32(xl[r * lat + k]).to_f64() * wg[n * lat + k] as f64;
                    }
                    num += (acc - gu[r * 2 * ff + n] as f64).powi(2);
                    den += acc * acc;
                }
            }
            println!("selftest experts hg8 gate|up (layer 1, expert 0, {rows} rows): rel err {:.3e}", (num / den).sqrt());
            let h: Vec<f32> = (0..rows * ff).map(|_| rnd()).collect();
            let h16: Vec<u16> = h.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
            d.htod(pf.h16, &h16)?;
            let wdd = wd + l.down_off as u64;
            let work: Vec<u32> = vec![wdd as u32, (wdd >> 32) as u32, 0, rows as u32];
            d.htod(pf.work, &work)?;
            d.launch(
                &format!("gg_moe_hg8_{}", crate::model::suffix(l.td)?),
                (((lat / 128) as u32).min(pf.sms), 1, 1),
                256,
                HG8_SMEM,
                &[A::P(pf.work), A::I(1), A::P(pf.h16), A::P(pf.yd), A::I(lat as i32), A::I(ff as i32), A::L(l.d_row as i64), A::P(0), A::I(0)],
            )?;
            let yv: Vec<f32> = d.dtoh(pf.yd, rows * lat)?;
            let (mut num, mut den) = (0f64, 0f64);
            for r in 0..rows {
                for n in 0..lat {
                    let mut acc = 0f64;
                    for k in 0..ff {
                        acc += half::f16::from_f32(h[r * ff + k]).to_f64() * wdn[n * ff + k] as f64;
                    }
                    num += (acc - yv[r * lat + n] as f64).powi(2);
                    den += acc * acc;
                }
            }
            println!("selftest experts hg8 down (layer 1, expert 0, {rows} rows): rel err {:.3e}", (num / den).sqrt());
            // the CPU tier's expert forward (bespoke_cpu::gguf::forward) vs the host reference, layer 1 expert 0, 1-3 rows
            {
                bespoke_cpu::gguf::set_swiglu_limit(self.g.limit[1]);
                let lim = self.g.limit[1] as f64;
                let id = |t: GgmlType| -> u32 { if t == GgmlType::IQ4_XS { 23 } else { 18 } };
                let ge = bespoke_cpu::gguf::GgExp { base, ty_gu: id(l.tg), ty_dn: id(l.td), gu_rb: l.g_row, dn_rb: l.d_row, gate_bytes: l.gate_bytes };
                let pool = bespoke_cpu::SpinPool::new(4);
                for nr in [1usize, 2, 3] {
                    let xs: Vec<f32> = (0..nr * lat).map(|_| rnd()).collect();
                    let jobs = vec![bespoke_cpu::gguf::Job { e: ge, rows: (0..nr).collect(), qs: (0..nr).collect() }];
                    let mut out = vec![0f32; nr * lat];
                    bespoke_cpu::gguf::forward(&pool, &jobs, &xs, lat, ff, out.as_mut_ptr());
                    let (mut num, mut den) = (0f64, 0f64);
                    for r in 0..nr {
                        let mut hh = vec![0f64; ff];
                        for n in 0..ff {
                            let (mut gv, mut uv) = (0f64, 0f64);
                            for k in 0..lat {
                                gv += xs[r * lat + k] as f64 * wg[n * lat + k] as f64;
                                uv += xs[r * lat + k] as f64 * wg[(ff + n) * lat + k] as f64;
                            }
                            let gv = gv.min(lim);
                            let uv = uv.clamp(-lim, lim);
                            hh[n] = gv / (1.0 + (-gv).exp()) * uv;
                        }
                        for n in 0..lat {
                            let mut acc = 0f64;
                            for k in 0..ff {
                                acc += hh[k] * wdn[n * ff + k] as f64;
                            }
                            num += (acc - out[r * lat + n] as f64).powi(2);
                            den += acc * acc;
                        }
                    }
                    println!("selftest cpu tier expert forward ({nr} rows): rel err {:.3e}", (num / den).sqrt());
                }
            }
            // whole layer halves: the token path vs the prompt path on the same random streams (8 rows at positions 0..8)
            let (e, hc) = (self.g.n_embd, self.g.hc);
            let t = 8usize;
            let pos: Vec<i32> = (0..t as i32).collect();
            let lo = vec![0i32; t];
            let nk: Vec<i32> = (1..=t as i32).collect();
            for (buf_pos, buf_lo, buf_nk) in [(self.s.pos, self.s.lo, self.s.nk), (pf.pos, pf.lo, pf.nk)] {
                d.htod(buf_pos, &pos)?;
                d.htod(buf_lo, &lo)?;
                d.htod(buf_nk, &nk)?;
            }
            for il in [0usize, 1, 2, 5] {
                for half in ["attn", "ffn"] {
                    let xr: Vec<f32> = (0..t * hc * e).map(|_| rnd() * 0.5).collect();
                    d.htod(self.s.x, &xr)?;
                    d.htod(pf.x, &xr)?;
                    if half == "attn" {
                        self.attention(il, t)?;
                        self.pf_attention(&pf, il, 0, t)?;
                    } else {
                        self.ffn(il, t)?;
                        if !self.layers[il].dense {
                            // stage this layer's non-resident experts synchronously
                            let l = &self.layers[il];
                            let slots: Vec<i32> = d.dtoh(l.slot, self.g.n_expert)?;
                            let mut map = vec![-1i64; self.g.n_expert];
                            let mut k = 0usize;
                            for x in 0..self.g.n_expert {
                                if slots[x] < 0 {
                                    let src = unsafe { self.store.ptr.add(l.host_off + x * l.blob) };
                                    d.htod_pinned(pf.stage[il % 2] + (k * l.blob) as u64, src, l.blob)?;
                                    map[x] = k as i64;
                                    k += 1;
                                }
                            }
                            d.sync()?;
                            ck(unsafe { sys::cuEventRecord(pf.ev_copied[il], d.cu_stream()) }, "record")?;
                            self.pf_ffn(&pf, il, t, &slots, &map)?;
                        } else {
                            self.pf_ffn(&pf, il, t, &[], &[])?;
                        }
                    }
                    let a: Vec<f32> = d.dtoh(self.s.x, t * hc * e)?;
                    let b: Vec<f32> = d.dtoh(pf.x, t * hc * e)?;
                    let (mut num, mut den, mut dx) = (0f64, 0f64, 0f64);
                    for i in 0..a.len() {
                        num += ((a[i] - b[i]) as f64).powi(2);
                        den += (a[i] as f64).powi(2);
                        dx += ((a[i] - xr[i]) as f64).powi(2);
                    }
                    println!("selftest layer {il} {half}: token vs prompt path rel err {:.3e} (of the update: {:.3e})", (num / den).sqrt(), (num / dx.max(1e-30)).sqrt());
                }
            }
            // long: c rows at positions 0 .. c (token path in windows of 8, then the prompt path), per 256-row block
            let c = 3072usize.min(pf.c);
            let posc: Vec<i32> = (0..c as i32).collect();
            let loc: Vec<i32> = posc.iter().map(|&p| (p - self.g.n_swa as i32 + 1).max(0)).collect();
            let nkc: Vec<i32> = posc.iter().zip(&loc).map(|(&p, &l)| p - l + 1).collect();
            d.htod(pf.pos, &posc)?;
            d.htod(pf.lo, &loc)?;
            d.htod(pf.nk, &nkc)?;
            for (il, half) in [(0usize, "attn"), (2, "attn"), (1, "ffn")] {
                let xr: Vec<f32> = (0..c * hc * e).map(|_| rnd() * 0.5).collect();
                let mut a = vec![0f32; c * hc * e];
                let mut w0 = 0;
                while w0 < c {
                    let t = 8.min(c - w0);
                    d.htod(self.s.x, &xr[w0 * hc * e..(w0 + t) * hc * e])?;
                    d.htod(self.s.pos, &posc[w0..w0 + t])?;
                    d.htod(self.s.lo, &loc[w0..w0 + t])?;
                    d.htod(self.s.nk, &nkc[w0..w0 + t])?;
                    if half == "attn" { self.attention(il, t)?; } else { self.ffn(il, t)?; }
                    let v: Vec<f32> = d.dtoh(self.s.x, t * hc * e)?;
                    a[w0 * hc * e..(w0 + t) * hc * e].copy_from_slice(&v);
                    w0 += t;
                }
                d.htod(pf.x, &xr)?;
                if half == "attn" {
                    self.pf_attention(&pf, il, 0, c)?;
                } else {
                    let l = &self.layers[il];
                    let slots: Vec<i32> = d.dtoh(l.slot, self.g.n_expert)?;
                    let mut map = vec![-1i64; self.g.n_expert];
                    let mut k = 0usize;
                    for x in 0..self.g.n_expert {
                        if slots[x] < 0 {
                            let src = unsafe { self.store.ptr.add(l.host_off + x * l.blob) };
                            d.htod_pinned(pf.stage[il % 2] + (k * l.blob) as u64, src, l.blob)?;
                            map[x] = k as i64;
                            k += 1;
                        }
                    }
                    d.sync()?;
                    ck(unsafe { sys::cuEventRecord(pf.ev_copied[il], d.cu_stream()) }, "record")?;
                    self.pf_ffn(&pf, il, c, &slots, &map)?;
                }
                let b: Vec<f32> = d.dtoh(pf.x, c * hc * e)?;
                let mut line = format!("selftest long layer {il} {half} (update rel err per 256 rows):");
                for b0 in (0..c).step_by(256) {
                    let (mut num, mut dx) = (0f64, 0f64);
                    for i in b0 * hc * e..(b0 + 256).min(c) * hc * e {
                        num += ((a[i] - b[i]) as f64).powi(2);
                        dx += ((a[i] - xr[i]) as f64).powi(2);
                    }
                    line += &format!(" {:.1e}", (num / dx.max(1e-30)).sqrt());
                }
                println!("{line}");
            }
            Ok(())
        })();
        self.pf = Some(pf);
        res
    }
}
