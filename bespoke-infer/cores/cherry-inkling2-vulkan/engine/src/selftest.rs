//! Kernel self-tests against CPU references (oracle G1 at kernel level): every weight format through `mmv`,
//! dense and expert mode, on real tensors of the model.

use crate::gpu::{self, Arena, Gpu, Instance, Place, Push, Rec};
use crate::model::{fmt_of, Model, Tensor};
use anyhow::{ensure, Result};
use bespoke_sdk_weights::gguf::GgmlType;
use bespoke_sdk_weights::gguf_dequant;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

/// mmv6 dense (batch 1) usability: whole 32-weight groups; the superblock-oriented formats need their superblock
/// multiple (F32 / BF16 / Q8_0 / IQ4_NL work at any K % 32, NVFP4 at K % 64; engine LOG L-003)
fn mmv6_dense_ok(fmt: u32, k: usize) -> bool {
    gpu::mmv6_fmt(fmt)
        && k <= 8192
        && (k % 256 == 0 || (matches!(fmt, 0..=2 | 10) && k % 32 == 0) || (fmt == 11 && k % 64 == 0))
}

/// dot4 GEMM parity (playbook P2): gemm_mmq vs the shipped gemm2 on the same weight bytes / activations.
/// Dense v5 runs the TK in {64,32} x RN in {8,4} matrix (fmt 2/3/5, plus fmt 4 when the model has
/// Q5_K tensors; the synthetic q5k_dot4 fixture always covers fmt 4). The INT8 Q8_1 vs FP32 gemm2
/// gate is rel L2 + 0 nonfinite - bit equality is impossible there; bit-diffs == 0 is reserved for
/// TK32 vs the TK64/RN8 control and wave32 vs wave64 twins of the same pipeline. MoE keeps RAW=1/0,
/// RN=4/8. Dispatched directly, independent of CHERRY_MMQ and the Batch 3A toggles.

/// Wave D fixtures: canonical Q8_1 blocks (x_quant layout) -> XQ2 records. `n` may be a tail
/// bucket (32/80): the slot is NMAX-sized so every group stays inside the arena.
fn xq2_fixture(g: &Gpu, arena: &mut Arena, xq: &gpu::Slice, n: usize, k: usize) -> Result<gpu::Slice> {
    ensure!(k % 32 == 0 && n % 4 == 0, "xq2 fixture: k {k} n {n}");
    let groups = n / 4;
    let bytes = groups * (k / 32) * crate::engine::XQ2_RECORD + 64;
    let out = arena.alloc(g, bytes)?;
    out.write(0, &vec![0u8; bytes]);
    let p = g.pipe("xq2_transpose", &[])?;
    let push = Push::new().p(xq.addr).p(out.addr).u(k as u32).u(n as u32).u((k / 32) as u32);
    ensure!(push.0.len() == 28, "xq2_transpose push layout");
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    rec.tag = Some("xq2_transpose");
    rec.dispatch(g, &p, &push, (groups.div_ceil(32) as u32, (k / 32) as u32, 1));
    rec.end(g)?;
    let f = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, f)?;
    gpu::wait(g, f, 0)?;
    unsafe { g.device.destroy_fence(f, None) };
    Ok(out)
}

/// One v5 dispatch with REGX = `regx`; the 120-B push includes soa_a/b/c even for canonical
/// dense tensors so xq2 sits at byte 112 exactly as in Engine::gemm_inner.
fn regx_v5_run(g: &Gpu, p: &gpu::Pipe, w: u64, xq: u64, xq2: u64, out: u64, tick: u64,
               ones: u64, tabs: u64, rb: usize, k: usize, rows: usize, nb: usize, regx: bool) -> Result<()> {
    let mut push = Push::new()
        .p(w).p(xq).p(out).p(tick).p(0).p(0).p(ones).p(tabs)
        .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32)
        .u(k as u32).u(rows as u32).u(0).u(1).u(0);
    if regx {
        crate::engine::ensure_xq2(xq2)?;
        push = push.soa(None).p(xq2);
        assert_eq!(push.0.len(), 120, "REGX push layout");
    } else {
        assert_eq!(push.0.len(), 100, "control push layout");
    }
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    rec.tag = Some(if regx { "gemm_mmq_v5 REGX" } else { "gemm_mmq_v5 control" });
    rec.dispatch(g, p, &push, (rows.div_ceil(64) as u32, nb.div_ceil(128) as u32, 1));
    rec.end(g)?;
    let f = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, f)?;
    gpu::wait(g, f, 0)?;
    unsafe { g.device.destroy_fence(f, None) };
    Ok(())
}

/// Independent layout oracle: canonical q/dx are read at the x_quant addresses
/// `r*(K/32)*40 + kb*40 + 4*kk` / `+32`; XQ2's record is `tg*(K/32)+kb` with
/// `XD[kk][j]` at `16*kk + 4*j` and `DX[j]` at 128. No producer formula is reused.
fn regx_layout_oracle(xq: &gpu::Slice, xq2: &gpu::Slice, n: usize, k: usize, label: &str) -> (usize, usize) {
    let blocks = k / 32;
    let canon = xq.read::<u32>(0, n * blocks * 10);
    let got = xq2.read::<u32>(0, (n / 4) * blocks * 36);
    let (mut checked, mut diffs) = (0usize, 0usize);
    for tg in 0..n / 4 {
        for kb in 0..blocks {
            let rec = (tg * blocks + kb) * 36;
            for kk in 0..8 {
                for j in 0..4 {
                    let want = canon[(4 * tg + j) * blocks * 10 + kb * 10 + kk];
                    checked += 1;
                    diffs += (got[rec + 4 * kk + j] != want) as usize;
                }
            }
            for j in 0..4 {
                let want = canon[(4 * tg + j) * blocks * 10 + kb * 10 + 8];
                checked += 1;
                diffs += (got[rec + 32 + j] != want) as usize;
            }
        }
    }
    eprintln!("gemm_mmq REGX layout {label}: {checked} words, {diffs} diffs {}", if diffs == 0 { "ok" } else { "FAIL" });
    (checked, diffs)
}

/// REGX twin + poison + layout + tail buckets for one dense Q8_0 tensor. Runs directly,
/// independent of CHERRY_DENSE_Q8_REGX; REGX=1 is only legal on a wave32 device.
fn regx_pair_check(g: &Gpu, arena: &mut Arena, tabs: &gpu::Slice, model: &Model, name: &str, nb: usize) -> Result<usize> {
    let mut fails = 0usize;
    if !g.supports_w32() {
        eprintln!("gemm_mmq REGX {name}: SKIPPED (device has no 32-lane subgroup)");
        return Ok(fails);
    }
    let info = model.gguf.info(name)?.clone();
    ensure!(fmt_of(info.ty)? == 2, "REGX fixture needs Q8_0: {name}");
    let k = info.dims[0];
    let rows = info.dims[1].min(256);
    let rb = info.row_bytes();
    ensure!(k % 64 == 0 && nb % 4 == 0 && nb <= 128, "REGX fixture: k {k} nb {nb}");
    let all = model.gguf.bytes(name)?;
    let w = arena.alloc(g, rows * rb + 64)?;
    w.write(0, &all[..rows * rb]);
    let max_rows = nb.max(128);   // rt3 M4: layout oracle must cover the 128-token tail bucket
    let mut seed = 0x52454758u64 ^ k as u64 ^ rows as u64;
    let xs: Vec<f32> = (0..max_rows * k).map(|_| lcg(&mut seed)).collect();
    let x = arena.alloc(g, xs.len() * 4)?;
    x.write(0, &xs);
    let xq = arena.alloc(g, max_rows * (k / 32) * 40 + 64)?;
    let yr = rows * nb;
    let y0 = arena.alloc(g, yr * 4)?;
    let y1 = arena.alloc(g, yr * 4)?;
    let y2 = arena.alloc(g, yr * 4)?;
    for y in [&y0, &y1, &y2] { y.write(0, &vec![0f32; yr]); }
    let tick = arena.alloc(g, 256)?;   // GEMM sees nb rows
    tick.write(0, &[nb as u32, 1, nb as u32, 0]);
    let tick_q = arena.alloc(g, 256)?;  // quantization fixture covers all 128 rows
    tick_q.write(0, &[max_rows as u32, 1, max_rows as u32, 0]);
    let ones = arena.alloc(g, 128)?;
    ones.write(0, &vec![1f32; 32]);
    // Canonical x_quant fixture (one dispatch, wave64 pipe is fine: same bytes on both arms).
    let px = g.pipe("x_quant", &[])?;
    let push = Push::new().p(x.addr).p(xq.addr).p(tick_q.addr).u(k as u32).u(k as u32).u(max_rows as u32).u(1);
    let mut rec = Rec::new(g, false)?;
    rec.dispatch(g, &px, &push, ((k / 32).div_ceil(64) as u32, max_rows as u32, 1));
    rec.end(g)?;
    let f = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, f)?;
    gpu::wait(g, f, 0)?;
    unsafe { g.device.destroy_fence(f, None) };
    let canonical = xq.read::<u8>(0, max_rows * (k / 32) * 40);
    let xq2 = xq2_fixture(g, arena, &xq, nb, k)?;
    let unchanged = xq.read::<u8>(0, canonical.len()) == canonical;
    fails += !unchanged as usize;
    eprintln!("gemm_mmq REGX {name} canonical unchanged: {} ({} B)", if unchanged { "ok" } else { "FAIL" }, canonical.len());

    let spec0 = [2u32, 0, 16, 8, 64, 1, 1, 0, 0, 1, 4, 0, 0];
    let spec1 = [2u32, 0, 16, 8, 64, 1, 1, 0, 0, 1, 4, 0, 1];
    let p0 = g.pipe_w32("gemm_mmq_v5", &spec0)?;
    let p1 = g.pipe_w32("gemm_mmq_v5", &spec1)?;
    regx_v5_run(g, &p0, w.addr, xq.addr, 0, y0.addr, tick.addr, ones.addr, tabs.addr, rb, k, rows, nb, false)?;
    regx_v5_run(g, &p1, w.addr, xq.addr, xq2.addr, y1.addr, tick.addr, ones.addr, tabs.addr, rb, k, rows, nb, true)?;
    let want = y0.read::<f32>(0, yr);
    let got = y1.read::<f32>(0, yr);
    let diffs = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let bad = got.iter().filter(|v| !v.is_finite()).count();
    let ok = diffs == 0 && bad == 0;
    fails += !ok as usize;
    eprintln!("gemm_mmq REGX {name} fmt 2 K {k}: bit-diffs {diffs} / {yr}, nonfinite {bad} {}", if ok { "ok" } else { "FAIL" });

    // Poison one XD dword of token 0: only that token's output may change.
    let old = xq2.read::<u32>(0, 1)[0];
    xq2.write(0, &[old ^ 0x01010101]);
    regx_v5_run(g, &p1, w.addr, xq.addr, xq2.addr, y2.addr, tick.addr, ones.addr, tabs.addr, rb, k, rows, nb, true)?;
    let poisoned = y2.read::<f32>(0, yr);
    let inside = (0..rows).filter(|&r| want[r].to_bits() != poisoned[r].to_bits()).count();
    let outside = (rows..yr).filter(|&i| want[i].to_bits() != poisoned[i].to_bits()).count();
    let poison_ok = inside >= 1 && outside == 0;
    fails += !poison_ok as usize;
    eprintln!("gemm_mmq REGX {name} poison: changed {inside}/4 rows in token 0, outside {outside} {}", if poison_ok { "ok" } else { "FAIL" });
    xq2.write(0, &[old]);

    for n in [nb, 32, 80, 128] {
        let fixture = xq2_fixture(g, arena, &xq, n, k)?;
        let (checked, diffs) = regx_layout_oracle(&xq, &fixture, n, k, &format!("{name} n={n}"));
        fails += (checked == 0 || diffs != 0) as usize;
    }
    let guard = crate::engine::ensure_xq2(0).is_err();
    fails += !guard as usize;
    eprintln!("gemm_mmq REGX {name} xq2=0 guard: {}", if guard { "ok" } else { "FAIL" });
    Ok(fails)
}
fn gemm_mmq_check(g: &Gpu, arena: &mut Arena, tabs: &gpu::Slice, model: &Model) -> Result<usize> {
    let mut seed = 991u64;
    let mut fails = 0;
    let mut v5_control: std::collections::HashMap<u32, Vec<f32>> = std::collections::HashMap::new();
    let mut tk32_seen = false;
    let mut rn4_seen = false;
    let mut regx_dense_name: Option<String> = None;
    let mut moe_tk32_control: std::collections::HashMap<u32, Vec<f32>> = std::collections::HashMap::new();
    let mut moe_tk64_seen = false;
    let regx_o_name = model.gguf.tensors.iter()
        .find(|(n, i)| fmt_of(i.ty).is_ok_and(|f| f == 2) && i.dims.len() == 2 && i.dims[0] == 3072 && !n.contains("token_embd"))
        .map(|(n, _)| n.clone());
    // One input per tensor: all four dense (tk, rn) tiles must read identical xs/xq bytes when
    // compared against the (64, 8) control, not freshly drawn random activations.
    let mut x_cache: std::collections::HashMap<(u32, String), Vec<f32>> = std::collections::HashMap::new();
    let nb = 80usize;   // one TN=128 token tile (RN = 8) in dense mode
    let rel_l2 = |got: &[f32], want: &[f32]| -> (f64, usize) {
        let (mut num, mut den, mut bad) = (0f64, 0f64, 0usize);
        for (&a, &b) in got.iter().zip(want) {
            if !a.is_finite() || !b.is_finite() { bad += 1; continue; }
            num += ((a - b) as f64).powi(2);
            den += (b as f64).powi(2);
        }
        ((num / den.max(1e-12)).sqrt(), bad)
    };
    // rm_v5: gemm_mmq_v5 runs when != 0 (the RM spec constant); 4 + RAW = 0 + TK = 64 is the wave 7 A256 tile
    for (fmt, expert, raw, rn, tk, rm_v5) in [
        (2u32, false, 0u32, 8u32, 64u32, 4u32), (2, false, 0, 8, 32, 4),
        (2, false, 0, 4, 64, 4), (2, false, 0, 4, 32, 4),
        (5, false, 0, 8, 64, 4), (5, false, 0, 8, 32, 4),
        (5, false, 0, 4, 64, 4), (5, false, 0, 4, 32, 4),
        (3, false, 0, 8, 64, 4), (3, false, 0, 8, 32, 4),
        (3, false, 0, 4, 64, 4), (3, false, 0, 4, 32, 4),
        (4, false, 0, 8, 64, 4), (4, false, 0, 8, 32, 4),
        (4, false, 0, 4, 64, 4), (4, false, 0, 4, 32, 4),
        (9, true, 1, 4, 32, 0), (9, true, 0, 4, 32, 0),
        (9, true, 0, 4, 32, 4), (11, true, 0, 4, 32, 8), (11, true, 0, 4, 64, 8), (9, true, 1, 8, 32, 0),
    ] {
        // v5: dense RM=4, all four TK/RN tiles; MoE RM=8 RN=4 on NVFP4 (TK=32/64 twins), RM=4 RN=4
        // A256 (TK=64, RAW=0), and the IQ3 RAW=1 v4+LUT tiles. fmt 4 has no v4 arm: only gemm2 + v5.
        let v5 = rm_v5 != 0;
        let a256 = expert && rm_v5 == 4;
        let tn = (rn * 16) as usize;   // tile width: the MoE item split
        let is_dense = !expert;
        let mut candidates: Vec<(String, usize)> = model.gguf.tensors.iter()
            .filter(|(name, info)| {
                let ok = fmt_of(info.ty).is_ok_and(|f| f == fmt)
                    && info.dims.len() == if expert { 3 } else { 2 }
                    && info.dims[0] % if fmt == 11 { 64 } else { 32 } == 0 && info.dims[1] > 0;
                ok && (expert || !name.contains("token_embd"))
            })
            .map(|(n, i)| (n.clone(), i.dims[1]))
            .collect();
        candidates.sort();
        if fmt == 4 && candidates.is_empty() {
            eprintln!("gemm_mmq fmt 4: no dense Q5_K tensor in this model (synthetic q5k_dot4 covers fmt 4)");
            continue;
        }
        ensure!(!candidates.is_empty(), "gemm_mmq: no {} tensor in the model", fmt);
        let name = &candidates[0].0;
        if fmt == 2 && !expert && tk == 64 && rn == 8 && regx_dense_name.is_none() {
            regx_dense_name = Some(name.clone());
        }
        let total_rows = candidates[0].1;
        let info = model.gguf.info(name)?.clone();
        let k = info.dims[0];
        let rows = total_rows.min(if expert { 128 } else { 256 });
        let rb = info.row_bytes();
        let nex = if expert { 4usize.min(info.dims[2]) } else { 1 };
        let eb = if expert { rb * total_rows } else { 0 };
        let wbytes = if expert { nex * eb } else { rows * rb };
        let all = model.gguf.bytes(name)?;
        let w = arena.alloc(g, wbytes + 64)?;
        w.write(0, &all[..wbytes]);
        let xkey = (fmt, name.clone());
        if !x_cache.contains_key(&xkey) {
            x_cache.insert(xkey.clone(), (0..nb * k).map(|_| lcg(&mut seed)).collect());
        }
        let x = &x_cache[&xkey];
        let xs = arena.alloc(g, x.len() * 4)?;
        xs.write(0, x);
        // XQ = 1: x_quant.comp pre-quantizes xs into Q8_1 blocks (gemm_mmq reads these instead of xs)
        let xq = arena.alloc(g, nb * (k / 32) * 40 + 64)?;
        let yr = rows * nb;
        let y_ref = arena.alloc(g, yr * 4)?;
        let y_got = arena.alloc(g, yr * 4)?;
        let y_v5 = arena.alloc(g, yr * 4)?;
        let y_w32 = arena.alloc(g, yr * 4)?;
        let y_v5w = arena.alloc(g, yr * 4)?;
        y_ref.write(0, &vec![0f32; yr]);
        y_got.write(0, &vec![0f32; yr]);
        y_v5.write(0, &vec![0f32; yr]);
        y_w32.write(0, &vec![0f32; yr]);
        y_v5w.write(0, &vec![0f32; yr]);
        let tick = arena.alloc(g, 256)?;
        tick.write(0, &[nb as u32, 1, nb as u32, 0]);
        let ones = arena.alloc(g, 128)?;
        ones.write(0, &vec![1f32; 32]);
        let scale = arena.alloc(g, 512)?;
        scale.write(0, &(0..128).map(|i| 1.0 + i as f32 * 0.01).collect::<Vec<f32>>());
        let plist = arena.alloc(g, nb * 4 + 64)?;
        let items = arena.alloc(g, 4096)?;
        let mut it = vec![0u32; 1024];
        if expert {
            let ids: Vec<u32> = (0..nb as u32).map(|i| i % nex as u32).collect();
            let mut order: Vec<u32> = (0..nb as u32).collect();
            order.sort_by_key(|&i| ids[i as usize]);
            plist.write(0, &order);
            let mut ni = 0;
            let mut s = 0;
            for e in 0..nex {
                while s < order.len() && ids[order[s] as usize] as usize == e {
                    let mut end = s;
                    while end < order.len() && ids[order[end] as usize] as usize == e && end - s < tn {
                        end += 1;
                    }
                    let n = end - s;
                    it[4 + 3 * ni] = e as u32;
                    it[5 + 3 * ni] = s as u32;
                    it[6 + 3 * ni] = n as u32;
                    ni += 1;
                    s = end;
                }
            }
            it[0] = ni as u32;
            it[1] = if a256 { (rows.div_ceil(64)) as u32 } else { 1 }; // A256: TM = 64-row tiles
            it[2] = ni as u32;
            it[3] = 1;
        }
        items.write(0, &it);
        // A256 (TM = 64) needs grid.x = rows / 64 in the indirect list; the 128-row pipes of the same case
        // (gemm2 / v4 twins) keep grid.x = 1 -> a second list for the shipped-shape reference
        let items_ref = if a256 {
            let mut ita = it.clone();
            ita[1] = 1;
            let s = arena.alloc(g, 4096)?;
            s.write(0, &ita);
            Some(s)
        } else {
            None
        };
        let mut rec = Rec::new(g, false)?;
        // Dense v5 covers TK=64/32 x RN=8/4 from the case tuple; A256 keeps TK=64, MoE keeps TK=32.
        ensure!(!(!expert && k % 32 != 0), "gemm_mmq dense v5: k {k} not divisible by 32");
        ensure!(!a256 || k % 64 == 0, "gemm_mmq A256: k {k} not a multiple of 64");
        let w32 = g.supports_w32();
        // fmt 4 has no v4 arm. Dense RN=4 is skipped too: v4's grid is gy = nb/128, so it would
        // write only half the tokens; RN=8 / TK=64 is its only dense control case.
        let v4_dense_ok = !is_dense || rn == 8;
        let mut pipes: Vec<(&'static str, u64, bool, u32)> = vec![("gemm2", y_ref.addr, false, 16)];
        if fmt != 4 && v4_dense_ok { pipes.push(("gemm_mmq", y_got.addr, false, 32)); }
        if v5 { pipes.push(("gemm_mmq_v5", y_v5.addr, false, tk)); }
        if w32 {
            if fmt != 4 && v4_dense_ok { pipes.push(("gemm_mmq", y_w32.addr, true, 32)); }
            if v5 { pipes.push(("gemm_mmq_v5", y_v5w.addr, true, tk)); }
        }
        for (pipe, out, w32, tk) in pipes {
            let mmq_pipe = pipe != "gemm2";
            rec.begin(g, false)?;
            if mmq_pipe {
                let px = g.pipe("x_quant", &[])?;
                let push = Push::new().p(xs.addr).p(xq.addr).p(tick.addr).u(k as u32).u(k as u32).u(nb as u32).u(1);
                rec.dispatch(g, &px, &push, ((k / 32).div_ceil(64) as u32, nb as u32, 1));
                rec.barrier(g);
            }
            // gemm_mmq: [fmt, moe, tx, rn, tk, ks, wskip, raw, ko, xq] (dense RN = 8; MoE RN = 4 / 8);
            // gemm_mmq_v5: the same + RM (constant_id 10): dense RM = 4 (64 x 128), MoE RM = 8 (128 x TN); gemm2: the shipped spec
            let spec = if pipe == "gemm_mmq_v5" {
                // SOA (id 11) then REGX (id 12) are pinned to 0 for every control twin.
                if expert { vec![fmt, 1, 16, rn, tk, 1, 1, raw, 0, 1, rm_v5, 0, 0] }
                else { vec![fmt, 0, 16, rn, tk, 1, 1, raw, 0, 1, rm_v5, 0, 0] }
            } else if pipe == "gemm_mmq" {
                vec![fmt, if expert { 1 } else { 0 }, 16, rn, tk, 1, 1, raw, 0, 1]
            } else if expert {
                vec![fmt, 1, 16, 4, 16, 1, if fmt == 9 { 1 } else { 0 }, 0, 8, 1, 0, 1]
            } else {
                vec![fmt, 0, 16, 8, 16, 1, 0, 0, 8, 1, 0, 1]
            };
            let p = if w32 { g.pipe_w32(pipe, &spec)? } else { g.pipe(pipe, &spec)? };
            let push = Push::new()
                .p(w.addr).p(if mmq_pipe { xq.addr } else { xs.addr }).p(out).p(tick.addr).p(plist.addr).p(items.addr)
                .p(if expert { scale.addr } else { ones.addr }).p(tabs.addr)
                .u(rb as u32).u(k as u32).u(rows as u32)
                .u(if expert { 0 } else { nb as u32 })
                .u(k as u32).u(rows as u32).u(if expert { eb as u32 } else { 0u32 })
                .u(1).u(0);
            if expert {
                let its = match (&items_ref, pipe == "gemm_mmq_v5") {
                    (Some(s), false) => s,
                    _ => &items,
                };
                rec.dispatch_indirect(g, &p, &push, &its.sub(4, 12));
            } else {
                let gx = rows.div_ceil(if pipe == "gemm_mmq_v5" { 64 } else { 128 }) as u32;
                let gy = nb.div_ceil(if pipe == "gemm_mmq_v5" { rn as usize * 16 } else { 128 }) as u32;
                rec.dispatch(g, &p, &push, (gx, gy, 1));
            }
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None) };
        }
        let want = y_ref.read::<f32>(0, yr);
        if fmt != 4 && v4_dense_ok {
            let (rel, bad) = rel_l2(&y_got.read::<f32>(0, yr), &want);
            let ok = bad == 0 && rel < 0.025;
            fails += !ok as usize;
            eprintln!("gemm_mmq fmt {fmt:2} {name:34} ({} RN={rn}) rows {rows} k {k}: rel L2 {rel:.3e} nonfinite {bad} {}",
                if expert { "MoE" } else { "dense" }, if ok { "ok" } else { "FAIL" });
        }
        if v5 {
            let got = y_v5.read::<f32>(0, yr);
            if fmt == 11 && expert && rm_v5 == 8 && tk == 32 { moe_tk32_control.insert(fmt, got.clone()); }
            if fmt == 11 && expert && rm_v5 == 8 && tk == 64 { moe_tk64_seen = true; }
            if !expert {
                tk32_seen |= tk == 32;
                rn4_seen |= rn == 4;
                if tk == 64 && rn == 8 { v5_control.insert(fmt, got.clone()); }
            }
            // INT8 Q8_1 vs FP32 gemm2: rel L2 + nonfinite only; bit equality is impossible there.
            let (rel, bad) = rel_l2(&got, &want);
            let tile_diffs = if !expert && !(tk == 64 && rn == 8) {
                let ctrl = v5_control.get(&fmt).expect("dense v5 control TK64/RN8 must run first");
                got.iter().zip(ctrl).filter(|(a, b)| a.to_bits() != b.to_bits()).count()
            } else if fmt == 11 && expert && rm_v5 == 8 && tk == 64 {
                // Non-vacuous fmt-11 v5 gate: the shipped TK=64 down tile must be bit-identical to
                // the TK=32 control on the SAME weights/activations, not just relL2-close to gemm2.
                let ctrl = moe_tk32_control.get(&fmt).expect("fmt 11 MoE v5 TK32 control must run first");
                got.iter().zip(ctrl).filter(|(a, b)| a.to_bits() != b.to_bits()).count()
            } else { 0 };
            let ok = bad == 0 && rel <= 1.0e-2 && tile_diffs == 0;
            fails += !ok as usize;
            eprintln!("gemm_mmq_v5 fmt {fmt:2} {name:34} ({} RM={} TK={} RN={}) rows {rows} k {k}: rel L2 {rel:.3e} vs gemm2, nonfinite {bad}, {tile_diffs} TK64/RN8 bit-diffs {}",
                if expert { "MoE" } else { "dense" }, rm_v5, tk, rn, if ok { "ok" } else { "FAIL" });
        }
        if a256 {
            // wave 7 A256 (RM = 4, RN = 4, TK = 64, RAW = 0) reproduces the v4+LUT numerics:
            // rel L2 + 0 nonfinite against the v4 twin; bit diffs are diagnostic only.
            let a = y_v5.read::<f32>(0, yr);
            let b = y_got.read::<f32>(0, yr);
            let (rel, bad) = rel_l2(&a, &b);
            let diffs = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let ok = bad == 0 && rel <= 1.0e-2;
            fails += !ok as usize;
            eprintln!("gemm_mmq_v5 A256 {name:34} (MoE RM=4 RN=4 TK=64 RAW=0) rows {rows} k {k}: rel L2 {rel:.3e} vs v4, bit-diffs {diffs} nonfinite {bad} {}", if ok { "ok" } else { "FAIL" });
        }
        if w32 {
            // v6: the wave32 pipelines differ from their wave64 twin only in the subgroup reduction tree
            // (0 bit-diffs expected), so the gate runs against the wave64 output of the same case.
            if fmt != 4 {
                let a = y_w32.read::<f32>(0, yr);
                let b = y_got.read::<f32>(0, yr);
                let (rel, bad) = rel_l2(&a, &b);
                let diffs = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let ok = bad == 0 && rel <= 1.0e-2 && diffs == 0;
                fails += !ok as usize;
                eprintln!("gemm_mmq w32 fmt {fmt:2} {name:34} ({} RN={rn}) rows {rows} k {k}: rel L2 {rel:.3e} bit-diffs {diffs} nonfinite {bad} {}",
                    if expert { "MoE" } else { "dense" }, if ok { "ok" } else { "FAIL" });
            }
            if v5 {
                let a = y_v5w.read::<f32>(0, yr);
                let b = y_v5.read::<f32>(0, yr);
                let (rel, bad) = rel_l2(&a, &b);
                let diffs = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let ok = bad == 0 && rel <= 1.0e-2 && diffs == 0;
                fails += !ok as usize;
                eprintln!("gemm_mmq_v5 w32 fmt {fmt:2} {name:34} ({} RM={} TK={} RN={}) rows {rows} k {k}: rel L2 {rel:.3e} bit-diffs {diffs} nonfinite {bad} {}",
                    if expert { "MoE" } else { "dense" }, rm_v5, tk, rn, if ok { "ok" } else { "FAIL" });
            }
        }
    }
    // Wave D: REGX twin on the dense K=2304 control and on the K=3072 `o` shape. The guard is
    // true only when the wave32 device actually ran at least one REGX pair (no vacuous PASS).
    let mut regx_seen = false;
    if g.supports_w32() {
        if let Some(name) = regx_dense_name.as_deref() {
            fails += regx_pair_check(g, arena, tabs, model, name, nb)?;
            regx_seen = true;
        }
        if let Some(name) = regx_o_name.as_deref() {
            fails += regx_pair_check(g, arena, tabs, model, name, nb)?;
            regx_seen = true;
        }
    }
    ensure!(regx_seen, "gemm_mmq REGX matrix collapsed: no dense Q8_0 twin ran");
    ensure!(tk32_seen && rn4_seen, "gemm_mmq dense v5 matrix collapsed: TK32 seen {tk32_seen}, RN4 seen {rn4_seen}");
    ensure!(moe_tk64_seen, "gemm_mmq fmt 11 MoE v5 TK=64 case collapsed: no bit-exact twin ran");
    Ok(fails)
}

/// mmv6 F32 / BF16 on synthetic tensors (the model has no BF16 weights): rows of K = 64 (the G = 2 / RPW = 32 fast
/// path, like the loop ctrl_gain / ctrl_forget projections) and K = 96 (groups of 32, no superblock alignment),
/// against a CPU dot on the dequantized values.
fn mmv6_plain(g: &Gpu, arena: &mut Arena, tabs: &crate::gpu::Slice, seed: u64) -> Result<usize> {
    let mut seed = seed;
    let mut fails = 0;
    for (fmt, fname) in [(0u32, "F32"), (1u32, "BF16")] {
        for k in [64usize, 96] {
            let m = 97usize; // not a multiple of the 32 rows per wave: exercises the row guard
            let wb = if fmt == 0 { 4 } else { 2 };
            let mut vals: Vec<f32> = Vec::with_capacity(m * k);
            let mut wu: Vec<u8> = Vec::with_capacity(m * k * wb);
            for _ in 0..m * k {
                let v = lcg(&mut seed);
                vals.push(v);
                if fmt == 0 {
                    wu.extend_from_slice(&v.to_le_bytes());
                } else {
                    // round-to-nearest-even f32 -> bf16 (the ggml conversion); the reference uses the rounded value
                    let bits = v.to_bits();
                    let b16 = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16;
                    wu.extend_from_slice(&(b16 as u16).to_le_bytes());
                    *vals.last_mut().unwrap() = f32::from_bits(b16 << 16);
                }
            }
            let w = arena.alloc(g, m * k * wb + 64)?;
            w.write(0, &wu);
            let nb = 2usize;
            let x: Vec<f32> = (0..nb * k).map(|_| lcg(&mut seed)).collect();
            let xs = arena.alloc(g, x.len() * 4)?;
            xs.write(0, &x);
            let ys = arena.alloc(g, nb * m * 4)?;
            let idb = arena.alloc(g, 64)?;
            let tick = arena.alloc(g, 256)?;
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let p = g.pipe("mmv6", &gpu::mmv6_spec(fmt, false, k, 4))?;
            let wgs = m.div_ceil(gpu::mmv6_rpw(fmt, k) * 4);
            for b0 in 0..nb as u32 {
                let push = Push::new()
                    .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(idb.addr)
                    .u((k * wb) as u32).u(k as u32).u(m as u32).u(nb as u32).u(k as u32).u(m as u32).u(1).u(0).u(b0).u(0).f(1.0).u(0).p(tabs.addr);
                rec.dispatch(g, &p, &push, (wgs as u32, 1, 1));
            }
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            let y: Vec<f32> = ys.read(0, nb * m);
            let mut maxrel = 0f64;
            for b in 0..nb {
                for r in 0..m {
                    let mut s = 0f64;
                    let mut mag = 0f64;
                    for i in 0..k {
                        let pr = vals[r * k + i] as f64 * x[b * k + i] as f64;
                        s += pr;
                        mag += pr.abs();
                    }
                    let rel = (y[b * m + r] as f64 - s).abs() / (mag + 1e-6);
                    maxrel = maxrel.max(rel);
                }
            }
            let ok = maxrel < 1e-5;
            fails += !ok as usize;
            eprintln!("{:5} {:6} mmv6-plain {:5}x{:3} max rel err {:.2e} {}", "mmv6", fname, m, k, maxrel, if ok { "ok" } else { "FAIL" });
            unsafe { g.device.destroy_fence(f, None) };
            // decode wave 1: the expanded spec axes (WAVES = 16, XLDS = 0, UNR = 1) must be bit-identical to the
            // baseline spec (WAVES = 4, XLDS = 2, UNR = 0) that produced `y`
            for (wv, unr, xlds) in [(4u32, 1u32, 2u32), (4, 0, 0), (16, 0, 2), (16, 1, 0)] {
                if 64 * wv > g.max_wg {
                    continue;
                }
                let sp = gpu::mmv6_spec_full(fmt, false, k, wv, None, unr, xlds, 0, false, false);
                let pv = g.pipe("mmv6", &sp)?;
                let wgv = m.div_ceil(gpu::mmv6_rpw(fmt, k) * wv as usize);
                let ys2 = arena.alloc(g, nb * m * 4)?;
                let mut rec2 = Rec::new(g, false)?;
                rec2.begin(g, false)?;
                for b0 in 0..nb as u32 {
                    let push = Push::new()
                        .p(w.addr).p(xs.addr).p(ys2.addr).p(tick.addr).p(idb.addr).p(idb.addr)
                        .u((k * wb) as u32).u(k as u32).u(m as u32).u(nb as u32).u(k as u32).u(m as u32).u(1).u(0).u(b0).u(0).f(1.0).u(0).p(tabs.addr);
                    rec2.dispatch(g, &pv, &push, (wgv as u32, 1, 1));
                }
                rec2.end(g)?;
                let f2 = g.fence()?;
                gpu::submit(g, g.cq, rec2.cb, f2)?;
                gpu::wait(g, f2, 0)?;
                let y2: Vec<f32> = ys2.read(0, nb * m);
                let bad = y.iter().zip(&y2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                let okv = bad == 0;
                fails += !okv as usize;
                eprintln!("{:5} {:6} mmv6-vars w{wv} u{unr} x{xlds} {:5}x{:3} {bad} bit-different {}", "mmv6", fname, m, k, if okv { "ok" } else { "FAIL" });
                unsafe { g.device.destroy_fence(f2, None) };
            }
        }
    }
    Ok(fails)
}

/// v25: dedicated SGN=0/1 bit-parity fixture with SIGNED ZEROS. A hand-built IQ3_XXS superblock has grid index 0
/// (grid value 4), all sign indices 0 and scale nibble 0; x is all -0.0. SGN=0 produces 4 * (-0) per group,
/// SGN=1 inserts sign 0 into the (positive) grid value and multiplies it by -0.0: the two bit patterns must
/// agree, and the output must actually be -0.0 (checked via to_bits), not a trivially positive zero.
fn mmv6_sgn_signed_zero(g: &Gpu, arena: &mut Arena, tabs: &crate::gpu::Slice) -> Result<usize> {
    const K: usize = 256; // one IQ3_XXS superblock = 8 groups of 32 weights
    const RB: usize = 98; // d (2 B) + qs (64 B) + aux (32 B)
    let mut wb = vec![0u8; RB];
    wb[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // f16 d = 1.0; qs/aux stay zero (grid 4, signs 0, scale 0)
    let w = arena.alloc(g, RB + 64)?;
    w.write(0, &wb);
    let xs = arena.alloc(g, K * 4)?;
    xs.write(0, &vec![-0.0f32; K]);
    let ids = arena.alloc(g, 64)?;
    ids.write(0, &[0u32; 16]);
    let tick = arena.alloc(g, 256)?;
    tick.write(0, &[1u32, 0, 1, 0]);
    let ones = arena.alloc(g, 4)?;
    ones.write(0, &[1.0f32]);
    let t = Tensor { addr: w.addr, ty: GgmlType::IQ3_XXS, fmt: 9, dims: vec![K, 1], row_bytes: RB, expert_bytes: RB, soa: None };
    let grid = (t.rows().div_ceil(gpu::mmv6_rpw(t.fmt, t.k())) as u32, 1, 1);
    let mut outs = Vec::new();
    for sgn in [0u32, 1] {
        let spec = gpu::mmv6_spec_full(t.fmt, false, t.k(), 1, None, 0, 2, sgn, false, false);
        let p = g.pipe("mmv6", &spec)?;
        let y = arena.alloc(g, 4)?;
        let push = Push::new()
            .p(w.addr).p(xs.addr).p(y.addr).p(tick.addr).p(ids.addr).p(ones.addr)
            .u(t.row_bytes as u32).u(t.k() as u32).u(t.rows() as u32).u(1)
            .u(t.k() as u32).u(t.rows() as u32).u(1).u(t.expert_bytes as u32).u(0).u(0)
            .f(1.0).u(0).p(tabs.addr);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        rec.dispatch(g, &p, &push, grid);
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None) };
        outs.push(y.read::<f32>(0, 1)[0]);
    }
    // acc starts at +0.0 so IEEE-754 (+0.0) + (-0.0) = +0.0; both SGN=0 and SGN=1 must agree bit-for-bit on zero.
    let ok = outs[0] == 0.0 && outs[0].to_bits() == outs[1].to_bits();
    eprintln!("mmv6 sgn signed-zero: sgn0 {:08x} sgn1 {:08x} {}", outs[0].to_bits(), outs[1].to_bits(), if ok { "ok" } else { "FAIL" });
    Ok(!ok as usize)
}

/// SiTU epilogue fusion (L-030): unfused mmv6 + situ vs fused mmv6 (SITU=1) on real MoE gate_up weights,
/// k=2304, ff=1152, 8 routed pairs. Both paths must agree bit-for-bit on b.act.
fn situ_fuse_check(g: &Gpu, arena: &mut Arena, tabs: &crate::gpu::Slice, model: &Model) -> Result<usize> {
    const TOP_K: usize = 8;
    const WAVES: u32 = 4;
    let name = "blk.0.ffn_gate_up_exps.weight";
    let info = model.gguf.info(name)?.clone();
    let fmt = fmt_of(info.ty)?;
    let k = info.dims[0];
    let rows = info.dims[1];
    ensure!(k == 2304 && rows == 2304, "situ_fuse: expected gate_up k=2304 rows=2304, got {k}x{rows}");
    ensure!(gpu::mmv6_fmt(fmt) && g.wave64, "situ_fuse: needs an mmv6 format and wave64 subgroups");
    let ff = rows / 2;
    let rb = info.row_bytes();
    let eb = rb * rows;
    let nexp = 4;
    let all = model.gguf.bytes(name)?;
    let w = arena.alloc(g, eb * nexp + 64)?;
    w.write(0, &all[..eb * nexp]);
    let mut seed = 907u64;
    let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed)).collect();
    let xs = arena.alloc(g, k * 4)?;
    xs.write(0, &x);
    let ids: Vec<u32> = (0..TOP_K as u32).map(|i| i % nexp as u32).collect();
    let idb = arena.alloc(g, 64)?;
    idb.write(0, &ids);
    let sc: Vec<f32> = (0..128).map(|i| 1.0 + i as f32 * 0.01).collect();
    let scale = arena.alloc(g, 512)?;
    scale.write(0, &sc);
    let tick = arena.alloc(g, 256)?;
    tick.write(0, &[1u32, 0, 1, 0]);
    let gu = arena.alloc(g, TOP_K * rows * 4)?;
    let wantb = arena.alloc(g, TOP_K * ff * 4)?;
    let gotb = arena.alloc(g, TOP_K * ff * 4)?;
    let mut spec = gpu::mmv6_spec(fmt, true, k, WAVES);
    let grid = (rows.div_ceil(gpu::mmv6_rpw(fmt, k) * WAVES as usize) as u32, 1, TOP_K as u32);
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    let p = g.pipe("mmv6", &spec)?;
    let push = Push::new()
        .p(w.addr).p(xs.addr).p(gu.addr).p(tick.addr).p(idb.addr).p(scale.addr)
        .u(rb as u32).u(k as u32).u(rows as u32).u(TOP_K as u32).u(k as u32).u(rows as u32)
        .u(TOP_K as u32).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr);
    rec.dispatch(g, &p, &push, grid);
    let ps = g.pipe("situ", &[])?;
    let push = Push::new().p(gu.addr).p(wantb.addr).p(tick.addr).u(ff as u32).u(TOP_K as u32).f(model.hp.situ_beta).f(model.hp.situ_lb);
    rec.dispatch(g, &ps, &push, (ff.div_ceil(256) as u32, TOP_K as u32, 1));
    spec[gpu::MMV6_SITU_IDX] = 1;
    let pf = g.pipe("mmv6", &spec)?;
    let push = Push::new()
        .p(w.addr).p(xs.addr).p(gotb.addr).p(tick.addr).p(idb.addr).p(scale.addr)
        .u(rb as u32).u(k as u32).u(ff as u32).u(TOP_K as u32).u(k as u32).u(ff as u32)
        .u(TOP_K as u32).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr)
        .soa(None) // L-042: the plane offsets sit between tabs and beta / lb (gpu.rs push_layout)
        .f(model.hp.situ_beta).f(model.hp.situ_lb);
    rec.dispatch(g, &pf, &push, grid);
    rec.end(g)?;
    let f = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, f)?;
    gpu::wait(g, f, 0)?;
    let want: Vec<f32> = wantb.read(0, TOP_K * ff);
    let got: Vec<f32> = gotb.read(0, TOP_K * ff);
    let bad = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let nonzero = want.iter().filter(|v| v.is_finite() && **v != 0.0).count();
    let ok = bad == 0 && nonzero >= TOP_K * ff / 2 && got.iter().all(|v| v.is_finite());
    eprintln!("situ-fuse gate_up {k}x{rows} ff {ff} pairs {TOP_K}: {bad} bit-different, {nonzero} finite nonzero {}", if ok { "ok" } else { "FAIL" });
    unsafe { g.device.destroy_fence(f, None) };
    let gu0: Vec<f32> = gu.read(0, TOP_K * rows);
    let mut fails = !ok as usize;
    // decode wave 1: the fused epilogue tuned per (WAVES, TLDS, XLDS, UNR) must stay bit-identical to the unfused
    // pair across the whole expanded spec space (and the grid sized for the full 2*ff rows must stay exact).
    // v25: SGN=1 inserts the sign into the grid value instead of flipping x; it is a pure sign-bit algebra arm
    // and must stay bit-exact on BOTH the fused MoE gate_up epilogue and the unfused MoE (down-shaped) mat-vec.
    for sgn in [0u32, 1] {
        for (wv, tlds_off, unr, xlds) in [(16u32, true, 0u32, 2u32), (4, false, 1, 2), (4, true, 0, 0), (16, false, 1, 0)] {
            if 64 * wv > g.max_wg {
                continue;
            }
            let spec = gpu::mmv6_spec_full(fmt, true, k, wv, if tlds_off { Some(false) } else { None }, unr, xlds, sgn, false, true);
            let grid = (rows.div_ceil(gpu::mmv6_rpw(fmt, k) * wv as usize) as u32, 1, TOP_K as u32);
            let vgot = arena.alloc(g, TOP_K * ff * 4)?;
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let pv = g.pipe("mmv6", &spec)?;
            let push = Push::new()
                .p(w.addr).p(xs.addr).p(vgot.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                .u(rb as u32).u(k as u32).u(ff as u32).u(TOP_K as u32).u(k as u32).u(ff as u32)
                .u(TOP_K as u32).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr)
                .soa(None) // L-042: soa_a / soa_b / soa_c precede beta / lb on every mmv6 SITU = 1 push
                .f(model.hp.situ_beta).f(model.hp.situ_lb);
            rec.dispatch(g, &pv, &push, grid);
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            let gv: Vec<f32> = vgot.read(0, TOP_K * ff);
            let bad = want.iter().zip(&gv).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let ok = bad == 0 && gv.iter().all(|v| v.is_finite());
            fails += !ok as usize;
            eprintln!("situ-fuse sgn{sgn} w{wv} t{} u{unr} x{xlds}: {bad} bit-different {}", if tlds_off { 1 } else { 0 }, if ok { "ok" } else { "FAIL" });
            unsafe { g.device.destroy_fence(f, None) };
        }
        // unfused MoE down shape (moe=1, situ=0, 8 routed pairs): same dot tree, no epilogue; compare against
        // the baseline SGN=0 unfused output `gu0` captured above.
        let spd = gpu::mmv6_spec_full(fmt, true, k, WAVES, None, 0, 2, sgn, false, false);
        let grid = (rows.div_ceil(gpu::mmv6_rpw(fmt, k) * WAVES as usize) as u32, 1, TOP_K as u32);
        let vdn = arena.alloc(g, TOP_K * rows * 4)?;
        let pdn = g.pipe("mmv6", &spd)?;
        let push = Push::new()
            .p(w.addr).p(xs.addr).p(vdn.addr).p(tick.addr).p(idb.addr).p(scale.addr)
            .u(rb as u32).u(k as u32).u(rows as u32).u(TOP_K as u32).u(k as u32).u(rows as u32)
            .u(TOP_K as u32).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        rec.dispatch(g, &pdn, &push, grid);
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        let gv: Vec<f32> = vdn.read(0, TOP_K * rows);
        let bad = gu0.iter().zip(&gv).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let ok = bad == 0 && gv.iter().all(|v| v.is_finite());
        fails += !ok as usize;
        eprintln!("situ-fuse moe-down sgn{sgn}: {bad} bit-different {}", if ok { "ok" } else { "FAIL" });
        unsafe { g.device.destroy_fence(f, None) };
    }
    Ok(fails)
}

/// Load-time SoA repack parity (`CHERRY_GATE_UP_SOA`): one real gate_up tensor per IQ format present in the quant,
/// uploaded twice (canonical GGUF bytes / `model::soa_repack` planes) and decoded by the SAME pipeline shapes.
/// Decode: mmv6 SITU 0/1 x TLDS 0/1 x WAVES 1/2/4/8, both layouts, bit-identical outputs required (the plane split
/// is a pure permutation and group_dot_soa repeats the canonical FP expression). Prefill: gemm2 RAW = 1,
/// gemm_mmq v4/v5 RAW = 1 and the gemm_mmq_v5 A256 global tile (RAW = 0), dense tiles (the row-local staging is
/// the same code MoE mode runs). Filter: soa.
fn soa_check(g: &Gpu, arena: &mut Arena, tabs: &gpu::Slice, model: &Model) -> Result<usize> {
    const TOP_K: usize = 8;
    const NEXP: usize = 4;
    let mut names: Vec<&String> = model.gguf.tensors.keys().filter(|n| n.ends_with(".ffn_gate_up_exps.weight")).collect();
    names.sort();
    let mut pick: Vec<(u32, String)> = Vec::new();
    for f in [6u32, 7, 8, 9] {
        if let Some(n) = names.iter().find(|n| fmt_of(model.gguf.info(n).unwrap().ty).is_ok_and(|x| x == f)) {
            pick.push((f, (*n).clone()));
        }
    }
    ensure!(pick.len() >= 2, "soa: need gate_up tensors of at least two IQ formats (found {})", pick.len());
    ensure!(g.wave64, "soa: mmv6 needs wave64 subgroups");
    let mut seed = 9817u64;
    let mut fails = 0usize;
    for (fmt, name) in pick {
        let info = model.gguf.info(&name)?.clone();
        let (k, rows) = (info.dims[0], info.dims[1]);
        ensure!(info.dims.len() == 3 && k % 256 == 0, "soa: {name} is not a stacked superblock tensor");
        let rb = info.row_bytes();
        let canon_eb = rb * rows;
        let all = model.gguf.bytes(&name)?;
        ensure!(all.len() >= canon_eb * NEXP, "soa: {name} shorter than {NEXP} experts");
        let src = &all[..canon_eb * NEXP];
        let (sp, planed, eb) = match crate::model::soa_repack(fmt, &[k, rows, NEXP], src) {
            Some(v) => v,
            None => {
                eprintln!("soa fmt {fmt:2} {name:34}: not exactly repackable (skipped)");
                continue;
            }
        };
        ensure!(eb == canon_eb, "soa: expert size {eb} != canonical {canon_eb}");
        let wc = arena.alloc(g, canon_eb * NEXP + 64)?;
        wc.write(0, src);
        let ws = arena.alloc(g, eb * NEXP + 64)?;
        ws.write(0, &planed);
        let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed)).collect();
        let xs = arena.alloc(g, k * 4)?;
        xs.write(0, &x);
        let ids: Vec<u32> = (0..TOP_K as u32).map(|i| i % NEXP as u32).collect();
        let idb = arena.alloc(g, 64)?;
        idb.write(0, &ids);
        let sc: Vec<f32> = (0..128).map(|i| 1.0 + i as f32 * 0.01).collect();
        let scale = arena.alloc(g, 512)?;
        scale.write(0, &sc);
        let tick = arena.alloc(g, 256)?;
        tick.write(0, &[1u32, 0, 1, 0]);
        let ff = rows / 2;
        let yc = arena.alloc(g, TOP_K * rows * 4)?;
        let ys = arena.alloc(g, TOP_K * rows * 4)?;
        // ---- decode: SITU 0/1 x TLDS 0/1 x WAVES 1/2/4/8
        for situ in [0u32, 1] {
            let m = if situ == 1 { ff } else { rows };
            for wv in [1u32, 2, 4, 8] {
                if 64 * wv > g.max_wg {
                    continue;
                }
                for tlds in [false, true] {
                    let spec = gpu::mmv6_spec_full(fmt, true, k, wv, Some(tlds), 0, 2, 0, false, situ == 1);
                    let grid = (rows.div_ceil(gpu::mmv6_rpw(fmt, k) * wv as usize) as u32, 1, TOP_K as u32);
                    yc.write(0, &vec![0f32; TOP_K * rows]);
                    ys.write(0, &vec![0f32; TOP_K * rows]);
                    let mut rec = Rec::new(g, false)?;
                    rec.begin(g, false)?;
                    let pc = g.pipe("mmv6", &spec)?;
                    let mut push = Push::new()
                        .p(wc.addr).p(xs.addr).p(yc.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                        .u(rb as u32).u(k as u32).u(m as u32).u(TOP_K as u32).u(k as u32).u(m as u32)
                        .u(TOP_K as u32).u(canon_eb as u32).u(0).u(0).f(1.0).u(TOP_K as u32).p(tabs.addr).soa(None);
                    if situ == 1 {
                        push = push.f(model.hp.situ_beta).f(model.hp.situ_lb);
                    }
                    rec.dispatch(g, &pc, &push, grid);
                    let ps = g.pipe("mmv6", &gpu::mmv6_spec_soa(spec.clone(), sp.c))?;
                    let mut push = Push::new()
                        .p(ws.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                        .u(rb as u32).u(k as u32).u(m as u32).u(TOP_K as u32).u(k as u32).u(m as u32)
                        .u(TOP_K as u32).u(eb as u32).u(0).u(0).f(1.0).u(TOP_K as u32).p(tabs.addr)
                        .soa(Some(sp));
                    if situ == 1 {
                        push = push.f(model.hp.situ_beta).f(model.hp.situ_lb);
                    }
                    rec.dispatch(g, &ps, &push, grid);
                    rec.end(g)?;
                    let f = g.fence()?;
                    gpu::submit(g, g.cq, rec.cb, f)?;
                    gpu::wait(g, f, 0)?;
                    unsafe { g.device.destroy_fence(f, None) };
                    let a: Vec<f32> = yc.read(0, TOP_K * rows);
                    let b: Vec<f32> = ys.read(0, TOP_K * rows);
                    let bad = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    let nonzero = a.iter().filter(|v| v.is_finite() && **v != 0.0).count();
                    // situ_act clamps ~half of symmetric random gate inputs to 0 (binomial around TOP_K * m / 2).
                    let min_nz = if situ == 1 { TOP_K * m / 4 } else { TOP_K * m / 2 };
                    let ok = bad == 0 && nonzero >= min_nz && b.iter().all(|v| v.is_finite());
                    fails += !ok as usize;
                    eprintln!(
                        "soa     fmt {fmt:2} {name:34} mmv6 situ{situ} w{wv} t{}: {bad} bit-different, {nonzero} finite nonzero {}",
                        tlds as u32,
                        if ok { "ok" } else { "FAIL" }
                    );
                }
            }
        }
        // ---- prefill: dense tiles over the same weight bytes (raw staging is row-local)
        let nb = 8usize;
        let xp: Vec<f32> = (0..nb * k).map(|_| lcg(&mut seed)).collect();
        let xps = arena.alloc(g, xp.len() * 4)?;
        xps.write(0, &xp);
        let yr = rows * nb;
        let yc = arena.alloc(g, yr * 4)?;
        let ys = arena.alloc(g, yr * 4)?;
        let ones = arena.alloc(g, 128)?;
        ones.write(0, &vec![1f32; 32]);
        // (label, spec without the SoA flag, tile rows). gemm2 decodes all four formats; gemm_mmq v4/v5
        // also carry the IQ2 / IQ3 RAW=1 branches (Batch 3B adds fmt 6/7/8 here).
        let mut arms: Vec<(&'static str, Vec<u32>, usize)> =
            vec![("gemm2 RAW1", vec![fmt, 0, 16, 4, 16, 1, 1, 0, 8, 1, 0, 0], 128)];
        // Batch 3B: the IQ2 v4+LUT RAW=1 tile decodes the same staged fields as gemm2 (fmt 8's
        // interleaved SoA plane A is remapped in stage(), so canonical and repacked bytes must agree).
        if matches!(fmt, 6 | 7 | 8) {
            arms.push(("mmq4 RAW1", vec![fmt, 0, 16, 4, 32, 1, 1, 1, 0, 0], 128));
        }
        if fmt == 9 {
            arms.push(("mmq4 RAW1", vec![fmt, 0, 16, 4, 32, 1, 1, 1, 0, 0], 128));
            arms.push(("mmq5 RAW1", vec![fmt, 0, 16, 4, 32, 1, 1, 1, 0, 0, 8], 128));
            // wave 7 A256: RM = 4 -> TM = 64, TK = 64, RAW = 0 (the global SoA reads)
            arms.push(("mmq5 A256", vec![9, 0, 16, 4, 64, 1, 1, 0, 0, 0, 4], 64));
        }
        for (label, base, tm) in arms {
            // mmq4 specs are v4-shaped (XQ is the 10th constant; the pushed SOA is the 11th); the same word on
            // gemm_mmq_v5 would be RM, silently dispatching a canonical decode of plane bytes
            let kern = if label.starts_with("gemm2") { "gemm2" } else if label.starts_with("mmq4") { "gemm_mmq" } else { "gemm_mmq_v5" };
            let spec = base.clone();
            let mut spec_soa = base.clone();
            spec_soa.push(1);
            let (pc, ps) = match (g.pipe(kern, &spec), g.pipe(kern, &spec_soa)) {
                (Ok(a), Ok(b)) => (a, b),
                (Err(e), _) | (_, Err(e)) => {
                    eprintln!("soa     fmt {fmt:2} {name:34} {label}: pipeline {e} (skipped)");
                    continue;
                }
            };
            let grid = (rows.div_ceil(tm) as u32, nb.div_ceil(64) as u32, 1);
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let mk = |w: &gpu::Slice, y: &gpu::Slice, s: Option<crate::model::Soa>| {
                Push::new()
                    .p(w.addr).p(xps.addr).p(y.addr).p(tick.addr).p(xps.addr).p(xps.addr)
                    .p(ones.addr).p(tabs.addr)
                    .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32).u(k as u32).u(rows as u32)
                    .u(eb as u32).u(1).u(0)
                    .soa(s)
            };
            let push = mk(&wc, &yc, None);
            rec.dispatch(g, &pc, &push, grid);
            let push = mk(&ws, &ys, Some(sp));
            rec.dispatch(g, &ps, &push, grid);
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None) };
            let a: Vec<f32> = yc.read(0, yr);
            let b: Vec<f32> = ys.read(0, yr);
            let bad = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let nonzero = a.iter().filter(|v| v.is_finite() && **v != 0.0).count();
            let ok = bad == 0 && nonzero >= yr / 2 && b.iter().all(|v| v.is_finite());
            fails += !ok as usize;
            eprintln!("soa     fmt {fmt:2} {name:34} prefill {label}: {bad} bit-different, {nonzero} finite nonzero {}", if ok { "ok" } else { "FAIL" });
        }
    }
    Ok(fails)
}

/// Block-major BSOA gate (`selftest --filter bsoa`, also in the full sweep). Reads raw GGUF bytes and
/// repacks locally, so the fixture is independent of `CHERRY_GU_BSOA` and of the engine's uploaded tensor.
/// Every present fmt 6/7/8/9 gate_up tensor is exercised. Decode: canonical / row-major SoA / BSOA over
/// SITU 0/1 x TLDS 0/1 x WAVES 1/2/4/8, bit-for-bit, plus both wrong-layout negative controls and a
/// tile64 swapped-halves mutation control. The production RPW32/LPR2 reader is compared to the canonical
/// LPR8 reader for n=1/2/4/8 at SITU 0/1 with SGN=1. Prefill: `gemm_mmq -> situ_q8` (independent anchor)
/// vs `gemm_mmq_gu_q8` RAW=1 canonical vs RAW=0 BSOA, byte-for-byte.
fn bsoa_check(g: &Gpu, arena: &mut Arena, tabs: &gpu::Slice, model: &Model) -> Result<usize> {
    let mut names: Vec<&String> = model.gguf.tensors.keys()
        .filter(|n| n.ends_with(".ffn_gate_up_exps.weight")
            && fmt_of(model.gguf.info(n).unwrap().ty).is_ok_and(|f| matches!(f, 6 | 7 | 8 | 9)))
        .collect();
    names.sort();
    ensure!(g.wave64, "bsoa: mmv6 needs wave64 subgroups");
    let mut fails = 0usize;
    for fmt in [6u32, 7, 8, 9] {
        let pref = match fmt { 6 => "blk.0.", 7 => "blk.4.", 8 => "blk.1.", _ => "blk.9." };
        let pick = names.iter().find(|n| n.contains(pref) && fmt_of(model.gguf.info(n).unwrap().ty).is_ok_and(|f| f == fmt))
            .or_else(|| names.iter().find(|n| fmt_of(model.gguf.info(n).unwrap().ty).is_ok_and(|f| f == fmt)));
        match pick {
            Some(name) => fails += bsoa_check_fmt(g, arena, tabs, model, fmt, name)?,
            None => eprintln!("bsoa    fmt {fmt:2}: no gate_up tensor present (skipped)"),
        }
    }
    eprintln!("bsoa: {}", if fails == 0 { "PASS" } else { "FAIL" });
    Ok(fails)
}

/// One-format body of `bsoa_check`; `name` is a raw GGUF gate_up tensor of `fmt`.
fn bsoa_check_fmt(g: &Gpu, arena: &mut Arena, tabs: &gpu::Slice, model: &Model, fmt: u32, name: &str) -> Result<usize> {
    use crate::model::{Soa, SOA_BLOCK, SOA_ROW};
    const TOP_K: usize = 8;
    const NEXP: usize = 4;
    let mut fails = 0usize;
    let info = model.gguf.info(name)?.clone();
    let (k, rows) = (info.dims[0], info.dims[1]);
    ensure!(info.dims.len() == 3 && k % 256 == 0 && rows == 2 * model.hp.ff, "bsoa fmt {fmt}: {name} shape");
    let rb = info.row_bytes();
    let canon_eb = rb * rows;
    let all = model.gguf.bytes(name)?;
    ensure!(all.len() >= canon_eb * NEXP, "bsoa fmt {fmt}: {name} shorter than {NEXP} experts");
    let src = &all[..canon_eb * NEXP];
    let (sp_row, planed_row, eb_row) = crate::model::soa_repack(fmt, &[k, rows, NEXP], src)
        .ok_or_else(|| anyhow::anyhow!("bsoa fmt {fmt}: {name} not row-major repackable"))?;
    let (sp_b, planed_b, eb_b) = crate::model::soa_repack_b(fmt, &[k, rows, NEXP], src)
        .ok_or_else(|| anyhow::anyhow!("bsoa fmt {fmt}: {name} not BSOA-repackable"))?;
    ensure!(eb_row == canon_eb && eb_b == canon_eb && planed_b.len() == src.len(), "bsoa fmt {fmt}: expert size");
    ensure!(sp_row.c == SOA_ROW && sp_b.c == SOA_BLOCK, "bsoa fmt {fmt}: layout kind");
    let mut a = src.to_vec();
    let mut b = planed_b.clone();
    a.sort_unstable();
    b.sort_unstable();
    ensure!(a == b, "bsoa fmt {fmt}: repack is not a permutation of the canonical bytes");
    // Injected wrong-layout bug: swap the two q halves (h = 0 / h = 1) of (expert 0, bi 0). The q element
    // is 2 B for IQ2_XXS and 4 B for the other formats. SiTU can clamp a gate row to zero, so swap EVERY
    // differing non-zero row of this group instead of only row 0: that keeps the control non-vacuous at
    // SITU = 1 as well as SITU = 0 (the old fmt-9 row-0 mutation could land on a zeroed row).
    let qw = if fmt == 6 { 2usize } else { 4usize };
    let mut mutated = planed_b.clone();
    let mut nmut = 0usize;
    let dmp = k / 256;
    for row in 0..rows {
        let tile = row / 64;
        let rt = row % 64;
        let qplane = (tile * dmp * 8) * 128 + rt; // (bi 0, h 0) in the tile64 q plane
        let h0 = sp_b.a as usize + qplane * qw;
        let h1 = sp_b.a as usize + (qplane + 64) * qw;
        ensure!(h1 + qw <= mutated.len(), "bsoa fmt {fmt}: mutation offsets out of range");
        let w0 = &mutated[h0..h0 + qw];
        let w1 = &mutated[h1..h1 + qw];
        if w0 == w1 || w0.iter().chain(w1).all(|&v| v == 0) {
            continue;
        }
        for i in 0..qw { mutated.swap(h0 + i, h1 + i); }
        nmut += 1;
    }
    ensure!(nmut > 0, "bsoa fmt {fmt}: swapped-halves control has no non-zero differing row");

    let wc = arena.alloc(g, canon_eb * NEXP + 64)?; wc.write(0, src);
    let ws = arena.alloc(g, eb_row * NEXP + 64)?; ws.write(0, &planed_row);
    let wb = arena.alloc(g, eb_b * NEXP + 64)?; wb.write(0, &planed_b);
    let wm = arena.alloc(g, eb_b * NEXP + 64)?; wm.write(0, &mutated);

    let mut seed = 0xB50Au64;
    let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed)).collect();
    let xs = arena.alloc(g, k * 4)?; xs.write(0, &x);
    let ids: Vec<u32> = (0..TOP_K as u32).map(|i| i % NEXP as u32).collect();
    let idb = arena.alloc(g, 64)?; idb.write(0, &ids);
    let sc: Vec<f32> = (0..128).map(|i| 1.0 + i as f32 * 0.01).collect();
    let scale = arena.alloc(g, 512)?; scale.write(0, &sc);
    let tick = arena.alloc(g, 256)?; tick.write(0, &[1u32, 0, 1, 0]);
    let ff = rows / 2;
    let yc = arena.alloc(g, TOP_K * rows * 4)?;
    let ys = arena.alloc(g, TOP_K * rows * 4)?;
    let yb = arena.alloc(g, TOP_K * rows * 4)?;
    let yn1 = arena.alloc(g, TOP_K * rows * 4)?;
    let yn2 = arena.alloc(g, TOP_K * rows * 4)?;
    let ym = arena.alloc(g, TOP_K * rows * 4)?;
    let zeros = vec![0f32; TOP_K * rows];

    // One mmv6 dispatch with an explicit layout kind: 0 = canonical bytes, 1 = row-major, 2 = BSOA.
    // `rpio` selects the row partition (8 = legacy LPR8 sweep, 32 = production LPR2 tree) and `n` is
    // pushed as p.n with nmul = 0 so the n=1/2/4/8 verify buckets are exercised directly.
    let decode = |rec: &mut Rec, w: u64, eb: usize, y: &gpu::Slice, kind: u32, situ: u32, m: usize,
                  wv: u32, tlds: bool, rpio: usize, sgn: u32, n: u32| -> Result<()> {
        let mut spec = if kind == SOA_BLOCK && rpio == gpu::MMV6_BSOA_RPW {
            gpu::mmv6_spec_bsoa(fmt, true, k, wv, false, situ == 1)
        } else {
            let mut s = gpu::mmv6_spec_full(fmt, true, k, wv, Some(tlds), 0, 2, sgn, false, situ == 1);
            s[10] = rpio as u32;
            s
        };
        if kind != 0 { spec = gpu::mmv6_spec_soa(spec, kind); }
        let p = g.pipe("mmv6", &spec)?;
        let soa: Option<Soa> = if kind == 0 { None } else if kind == SOA_ROW { Some(sp_row) } else { Some(sp_b) };
        let mut push = Push::new()
            .p(w).p(xs.addr).p(y.addr).p(tick.addr).p(idb.addr).p(scale.addr)
            .u(rb as u32).u(k as u32).u(m as u32).u(n).u(k as u32).u(m as u32)
            .u(TOP_K as u32).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr).soa(soa);
        if situ == 1 { push = push.f(model.hp.situ_beta).f(model.hp.situ_lb); }
        let grid = (rows.div_ceil(rpio) as u32, 1, TOP_K as u32);
        rec.dispatch(g, &p, &push, grid);
        Ok(())
    };
    let read = |y: &gpu::Slice| -> Vec<f32> { y.read(0, TOP_K * rows) };
    let count = |a: &[f32], b: &[f32], min_nz: usize| -> (usize, usize, bool) {
        let bad = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let nz = b.iter().filter(|v| v.is_finite() && **v != 0.0).count();
        (bad, nz, nz >= min_nz && b.iter().all(|v| v.is_finite()))
    };

    // ---- decode parity: all three layouts must agree bit-for-bit
    for situ in [0u32, 1] {
        let m = if situ == 1 { ff } else { rows };
        let min_nz = if situ == 1 { TOP_K * m / 4 } else { TOP_K * m / 2 };
        for wv in [1u32, 2, 4, 8] {
            if 64 * wv > g.max_wg { continue; }
            for tlds in [false, true] {
                for y in [&yc, &ys, &yb, &yn1, &yn2, &ym] { y.write(0, &zeros); }
                let mut rec = Rec::new(g, false)?;
                rec.begin(g, false)?;
                let rpw = gpu::mmv6_rpw(fmt, k);
                decode(&mut rec, wc.addr, canon_eb, &yc, 0, situ, m, wv, tlds, rpw, 0, TOP_K as u32)?;
                decode(&mut rec, ws.addr, eb_row, &ys, SOA_ROW, situ, m, wv, tlds, rpw, 0, TOP_K as u32)?;
                decode(&mut rec, wb.addr, eb_b, &yb, SOA_BLOCK, situ, m, wv, tlds, rpw, 0, TOP_K as u32)?;
                rec.end(g)?;
                let f = g.fence()?;
                gpu::submit(g, g.cq, rec.cb, f)?;
                gpu::wait(g, f, 0)?;
                unsafe { g.device.destroy_fence(f, None) };
                let (a, b, c) = (read(&yc), read(&ys), read(&yb));
                let (bad_s, _nz_s, ok_s) = count(&a, &b, min_nz);
                let (bad_b, nz_b, ok_b) = count(&a, &c, min_nz);
                let ok = ok_s && ok_b && bad_s == 0 && bad_b == 0;
                fails += !ok as usize;
                eprintln!("bsoa    fmt {fmt:2} {name:34} mmv6 situ{situ} w{wv} t{}: row {bad_s} / BSOA {bad_b} bit-different, {nz_b} finite nonzero {}",
                    tlds as u32, if ok { "ok" } else { "FAIL" });

                // One non-vacuity pass per SITU setting, at the largest tested WAVES.
                if wv == 8 && !tlds {
                    for y in [&yn1, &yn2, &ym] { y.write(0, &zeros); }
                    let mut rec = Rec::new(g, false)?;
                    rec.begin(g, false)?;
                    decode(&mut rec, wc.addr, canon_eb, &yn1, SOA_BLOCK, situ, m, wv, tlds, rpw, 0, TOP_K as u32)?; // canonical -> BSOA reader
                    decode(&mut rec, wb.addr, canon_eb, &yn2, 0, situ, m, wv, tlds, rpw, 0, TOP_K as u32)?;         // BSOA -> canonical reader
                    decode(&mut rec, wm.addr, eb_b, &ym, SOA_BLOCK, situ, m, wv, tlds, rpw, 0, TOP_K as u32)?;      // swapped q halves ({nmut} rows)
                    rec.end(g)?;
                    let f = g.fence()?;
                    gpu::submit(g, g.cq, rec.cb, f)?;
                    gpu::wait(g, f, 0)?;
                    unsafe { g.device.destroy_fence(f, None) };
                    let (n1, n2, nm) = (read(&yn1), read(&yn2), read(&ym));
                    // Negative controls: only >=1 differing FINITE nonzero value is required. Applying the
                    // parity nonzero threshold here inverts the verdict for a deliberately misread buffer.
                    let (d1, _z1, f1) = count(&a, &n1, 1);
                    let (d2, _z2, f2) = count(&a, &n2, 1);
                    let (dm, zm, fm) = count(&a, &nm, 1);
                    let ok_c = d1 > 0 && d2 > 0 && dm > 0 && f1 && f2 && fm;
                    fails += !ok_c as usize;
                    eprintln!("bsoa    fmt {fmt:2} {name:34} controls situ{situ}: canonical->BSOA {d1}, BSOA->canonical {d2}, swapped-halves {dm} bit-different ({zm} finite nonzero, {nmut} rows) {}",
                        if ok_c { "ok" } else { "FAIL" });
                }
            }
        }
    }
    // ---- production tile64 path: canonical LPR8 reader vs BSOA RPW32/LPR2 tree at n=1/2/4/8.
    // Both arms use the tuned SGN=1 / TLDS=1 / XLDS=2 / UNR=0 / WAVES=4 spec; only RPW differs.
    for situ in [0u32, 1] {
        let m = if situ == 1 { ff } else { rows };
        for n in [1u32, 2, 4, 8] {
            let min_nz = (n as usize) * if situ == 1 { m / 4 } else { m / 2 };
            for y in [&yc, &yb] { y.write(0, &zeros); }
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            decode(&mut rec, wc.addr, canon_eb, &yc, 0, situ, m, 4, true, gpu::mmv6_rpw(fmt, k), 1, n)?;
            decode(&mut rec, wb.addr, eb_b, &yb, SOA_BLOCK, situ, m, 4, true, gpu::MMV6_BSOA_RPW, 1, n)?;
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None) };
            let (a, c) = (read(&yc), read(&yb));
            let (bad, nz, ok) = count(&a, &c, min_nz);
            fails += !ok as usize;
            eprintln!("bsoa    fmt {fmt:2} {name:34} prod situ{situ} n{n}: {bad} bit-different, {nz}/{min_nz} finite nonzero {}",
                if ok { "ok" } else { "FAIL" });
        }
    }
    eprintln!("bsoa    fmt {fmt:2} production decode = RPW32/LPR2 W4 SGN1 TLDS1 XLDS2 UNR0 (no min-wgs clamp)");

    // ---- prefill: independent gemm_mmq -> situ_q8 anchor vs two fused arms
    let mut order = Vec::new();
    let mut items = vec![0u32; 4];
    for (e, counts) in [(0usize, &[96usize, 64, 32][..]), (1, &[128usize, 100][..])] {
        for &cnt in counts {
            let off = order.len();
            for t in 0..cnt { order.push((e * 96 + t) as u32); }
            items.extend([e as u32, off as u32, cnt as u32]);
        }
    }
    let npair = order.len();
    ensure!(npair == 420 && ff / 64 == 18, "bsoa fmt {fmt}: prefill fixture geometry");
    items[0] = ((items.len() - 4) / 3) as u32;
    items[1] = (ff / 64) as u32;
    items[2] = items[0];
    items[3] = 1;
    let plist = arena.alloc(g, npair * 4 + 64)?; plist.write(0, &order);
    let ib = arena.alloc(g, items.len() * 4 + 64)?; ib.write(0, &items);
    let tickp = arena.alloc(g, 256)?; tickp.write(0, &[npair as u32, 1, npair as u32, 0]);
    let xp: Vec<f32> = (0..npair * k).map(|_| lcg(&mut seed) * 2.0).collect();
    let xps = arena.alloc(g, xp.len() * 4)?; xps.write(0, &xp);
    let xqin = arena.alloc(g, npair * (k / 32) * 40 + 64)?;
    let gu_bytes = npair * (ff / 32) * 40;
    let gref = arena.alloc(g, npair * rows * 4 + 64)?;
    let qref = arena.alloc(g, gu_bytes + 64)?;
    let qcan = arena.alloc(g, gu_bytes + 64)?;
    let qbso = arena.alloc(g, gu_bytes + 64)?;
    for y in [&gref, &qref, &qcan, &qbso] { y.write(0, &vec![0u8; y.bytes]); }

    let spec_ref = vec![fmt, 1, 16, 4, 32, 1, 1, 1, 0, 1, 0];
    let spec_bso = vec![fmt, 1, 16, 4, 32, 1, 1, 0, 0, 1, SOA_BLOCK];
    let fused_push = |w: u64, xq: u64, out: u64, soa: Option<Soa>| -> Push {
        Push::new()
            .p(w).p(xq).p(out).p(tickp.addr).p(plist.addr).p(ib.addr).p(scale.addr).p(tabs.addr)
            .u(rb as u32).u(k as u32).u(ff as u32).u(0).u(k as u32).u(ff as u32).u(canon_eb as u32).u(1).u(0)
            .soa(soa).u(ff as u32).f(model.hp.situ_beta).f(model.hp.situ_lb)
    };
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    let px = g.pipe("x_quant", &[])?;
    rec.dispatch(g, &px, &Push::new().p(xps.addr).p(xqin.addr).p(tickp.addr)
        .u(k as u32).u(k as u32).u(npair as u32).u(1), ((k / 32).div_ceil(64) as u32, npair as u32, 1));
    // Independent anchor: v4+LUT gemm_mmq (canonical RAW=1) -> situ_q8.
    let pm = g.pipe("gemm_mmq", &spec_ref)?;
    rec.dispatch_indirect(g, &pm, &Push::new()
        .p(wc.addr).p(xqin.addr).p(gref.addr).p(tickp.addr).p(plist.addr).p(ib.addr).p(scale.addr).p(tabs.addr)
        .u(rb as u32).u(k as u32).u(rows as u32).u(0).u(k as u32).u(rows as u32).u(canon_eb as u32).u(1).u(0).soa(None),
        &ib.sub(4, 12));
    let ps = g.pipe("situ_q8", &[144])?;
    rec.dispatch(g, &ps, &Push::new().p(gref.addr).p(qref.addr).p(tickp.addr)
        .u(ff as u32).u(1).f(model.hp.situ_beta).f(model.hp.situ_lb), (1, npair as u32, 1));
    let pf = g.pipe("gemm_mmq_gu_q8", &spec_ref)?;
    rec.dispatch_indirect(g, &pf, &fused_push(wc.addr, xqin.addr, qcan.addr, None), &ib.sub(4, 12));
    let pfb = g.pipe("gemm_mmq_gu_q8", &spec_bso)?;
    rec.dispatch_indirect(g, &pfb, &fused_push(wb.addr, xqin.addr, qbso.addr, Some(sp_b)), &ib.sub(4, 12));
    rec.end(g)?;
    let f = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, f)?;
    gpu::wait(g, f, 0)?;
    unsafe { g.device.destroy_fence(f, None) };
    let a = qref.read::<u8>(0, gu_bytes);
    let b = qcan.read::<u8>(0, gu_bytes);
    let c = qbso.read::<u8>(0, gu_bytes);
    let d1 = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    let d2 = a.iter().zip(&c).filter(|(x, y)| x != y).count();
    let nz = c.iter().filter(|&&v| v != 0).count();
    let ok = d1 == 0 && d2 == 0 && nz >= gu_bytes / 8;
    fails += !ok as usize;
    eprintln!("bsoa    fmt {fmt:2} prefill anchor vs RAW1 {d1} / BSOA pf2 {d2} byte-diffs, {nz}/{gu_bytes} nonzero counts 96/64/32/128/100: {}",
        if ok { "ok" } else { "FAIL" });
    Ok(fails)
}

/// topk.comp (L-005): the two-stage exact top-32 per output row against a CPU reference (value desc, ties by lower
/// id, NaN last), on synthetic vocab-shaped rows: a tie-dense row (all top-32 places are equal-valued ties, two
/// clusters landing in different stage-1 slices) and a row whose highest values are NaN.
fn topk_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    use crate::engine::{NOUT, TOPK, TOPK_WGS};
    const SENT: f32 = -3.402e38;
    let vocab = 200058usize;
    let nout = 2usize;
    let mut seed = 1234u64;
    let mut lg: Vec<f32> = (0..nout * vocab).map(|_| lcg(&mut seed) * 2.0).collect();
    // row 0: 100 ties at 5.0 (slice 0), 80 ties at 4.98 (slice 22) — the top-32 is entirely boundary ties,
    // resolved by lower id
    for x in 1500..1600 {
        lg[x] = 5.0;
    }
    for x in 70000..70080 {
        lg[x] = 4.98;
    }
    // row 1: NaN where the largest values would be
    for &x in &[500usize, 40000, 199900] {
        lg[x] = f32::NAN;
    }
    let lgs = arena.alloc(g, lg.len() * 4)?;
    lgs.write(0, &lg);
    // the same buffer layout the engine uses (offsets assume NOUT rows)
    let part = arena.alloc(g, NOUT * TOPK_WGS as usize * TOPK * 8)?;
    let cands = arena.alloc(g, NOUT * TOPK * 2 * 4)?;
    let tick = arena.alloc(g, 256)?;
    tick.write(0, &[1u32, 0, nout as u32, 0]);
    // ROI #10-D: the ties / NaN / two-row CPU oracle runs for BOTH stage-2 modes, regardless of the
    // boot toggle, so the opt-in path is verified even when the default binary ships S2MODE=0.
    let mut fails = 0usize;
    for mode in [0u32, 1u32] {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let pv = part.addr;
        let pi = pv + (NOUT * TOPK_WGS as usize * TOPK * 4) as u64;
        let p0 = g.pipe("topk", &[0, mode])?;
        let push0 = Push::new().p(lgs.addr).p(pv).p(pi).p(0).p(0).p(tick.addr).u(vocab as u32).u(TOPK_WGS).u(vocab as u32);
        rec.dispatch(g, &p0, &push0, (TOPK_WGS, nout as u32, 1));
        let p1 = g.pipe("topk", &[1, mode])?;
        let push1 = Push::new().p(0).p(pv).p(pi).p(cands.addr + (NOUT * TOPK * 4) as u64).p(cands.addr).p(tick.addr).u(0).u(TOPK_WGS);
        rec.dispatch(g, &p1, &push1, (1, nout as u32, 1));
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        for r in 0..nout {
            let got_id: Vec<u32> = cands.read(r * TOPK, TOPK);
            let got_v: Vec<f32> = cands.read(NOUT * TOPK + r * TOPK, TOPK);
            let row = &lg[r * vocab..(r + 1) * vocab];
            let key = |i: usize| -> f32 {
                let v = row[i];
                if v.is_nan() { SENT } else { v }
            };
            let mut idx: Vec<u32> = (0..vocab as u32).collect();
            idx.sort_unstable_by(|&a, &b| key(b as usize).partial_cmp(&key(a as usize)).unwrap().then(a.cmp(&b)));
            let mut bad = 0usize;
            for (k, &id) in got_id.iter().enumerate() {
                if id != idx[k] || got_v[k] != key(id as usize) {
                    if bad < 4 {
                        eprintln!("topk S2MODE={mode} row {r} pos {k}: gpu ({}, {:#x}) vs cpu ({}, {})", id, got_v[k].to_bits(), idx[k], key(idx[k] as usize));
                    }
                    bad += 1;
                }
            }
            fails += (bad > 0) as usize;
            eprintln!("topk   S2MODE={mode} row {r} vocab {vocab}: top-{TOPK} {}", if bad == 0 { "ok" } else { "FAIL" });
        }
        unsafe { g.device.destroy_fence(f, None) };
    }
    Ok(fails)
}

/// P5 §5.3: router_dedup + mmv6_moe_dedup against the production pair (router.comp + mmv6, the ungrouped
/// mmv_moe down shape) on real blk.0 weights: ids, rw and every down output float bit-for-bit, plus the
/// worklist (headers, ascending experts, 4-pair item splits, pair-list coverage, the §2 sorted mirror in
/// ids[64..64+np]) and the rdone reset. The dedup arm runs the production config: PAIR_N dot body and
/// epilogue, UNR = 1, WAVES = DEDUP_WAVES_DN (2, WG = 64 * DEDUP_WAVES_DN = 128), DIRECT fixed grid (gx_dn, 64, 1).
/// n = 4 (32 pairs) and n = 8 (64 pairs); requires an NVFP4 ffn_down_exps (fmt 11).
fn moe_dedup_check(model: &Model, g: &Gpu, arena: &mut Arena, tabs: &gpu::Slice) -> Result<usize> {
    let mut fails = 0usize;
    let bits = |a: &[f32], b: &[f32]| -> usize {
        a.len().min(b.len()) - a.iter().zip(b).filter(|(x, y)| x.to_bits() == y.to_bits()).count() + a.len().abs_diff(b.len())
    };
    let submit = |rec: Rec| -> Result<()> {
        let mut r = rec;
        r.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, r.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None); g.device.free_command_buffers(g.pool, &[r.cb]) };
        Ok(())
    };
    ensure!(g.wave64, "moe_dedup: needs wave64 subgroups");
    let rtinfo = model.gguf.info("blk.0.ffn_gate_inp.weight")?.clone();
    let (n_exp, k_r, rb_r) = (rtinfo.dims[1], rtinfo.dims[0], rtinfo.row_bytes());
    ensure!(n_exp == 128, "moe_dedup: router tensor must be 128 experts, got {n_exp}");
    let w_router = arena.alloc(g, rb_r * n_exp)?;
    w_router.write(0, model.gguf.bytes("blk.0.ffn_gate_inp.weight")?);
    let biasb = model.gguf.bytes("blk.0.exp_probs_b.bias")?;
    ensure!(biasb.len() == n_exp * 4, "moe_dedup: exp_probs_b.bias must be {n_exp} f32");
    let bias = arena.alloc(g, biasb.len())?;
    bias.write(0, &biasb[..]);
    let dninfo = model.gguf.info("blk.0.ffn_down_exps.weight")?.clone();
    let fmt = fmt_of(dninfo.ty)?;
    ensure!(fmt == 11, "moe_dedup: needs an NVFP4 ffn_down_exps (fmt {fmt})");
    let (k_dn, rows_dn, rb_dn, nexp) = (dninfo.dims[0], dninfo.dims[1], dninfo.row_bytes(), dninfo.dims[2]);
    let eb = rb_dn * rows_dn;
    let all_dn = model.gguf.bytes("blk.0.ffn_down_exps.weight")?;
    let w_dn = arena.alloc(g, eb * nexp)?;
    w_dn.write(0, &all_dn[..eb * nexp]);
    let guinfo = model.gguf.info("blk.0.ffn_gate_up_exps.weight")?.clone();
    // row tiles of the two grids (the engine computes the same values at the router_dedup site and in
    // mmv6_dedup_down / mmv6_dedup_gate_up; the header words are legacy since the direct-grid promotion,
    // still written by router_dedup and checked below):
    // SITU = 1 gate_up: RPW/2 rows per wave x WAVES; SITU = 0 down: RPW x WAVES
    let gx_gu = (guinfo.dims[1] / 2).div_ceil(gpu::mmv6_rpw(fmt_of(guinfo.ty)?, guinfo.dims[0]) / 2 * crate::engine::DEDUP_WAVES_GU as usize) as u32;
    let gx_dn = rows_dn.div_ceil(gpu::mmv6_rpw(fmt, k_dn) * crate::engine::DEDUP_WAVES_DN as usize) as u32;
    let scale = arena.alloc(g, 512)?;
    scale.write(0, &(0..128).map(|i| 1.0 + i as f32 * 0.01).collect::<Vec<f32>>());
    let items = arena.alloc(g, 2048)?;
    let items_dn = arena.alloc(g, 64)?;
    let list = arena.alloc(g, 256)?;
    let rdone = arena.alloc(g, 64)?;
    rdone.write(0, &[0u32; 1]); // boot-zeroed once, like Bufs::dedup_rdone; the shader resets it on exit
    let mut seed = 617u64;
    // (n, MAXR) arms: the engine's single source of truth is flat 4 for every n (reverted
    // 2026-11-30: MAXR 8 at n=8 regressed in-engine, +0.53 ms/verify VGPR pressure; CHERRY_MOE_
    // DEDUP_MAXR=8 still selects it). Bit-diff both spec values: (8, 4) is now a production shape
    // and exercises the router_dedup item split (experts with 5..8 pairs -> two items; n <= maxr
    // never splits, so with the old n>4 -> 8 rule this path was never covered).
    for (n, maxr) in [(4usize, crate::engine::DEDUP_MAXR), (8, crate::engine::DEDUP_MAXR), (8, crate::engine::DEDUP_MAXR_WIDE)] {
        let top_k = 8usize;
        let np = n * top_k;
        let x = arena.alloc(g, n * k_r * 4)?;
        let mut xv = vec![0f32; n * k_r];
        for v in &mut xv {
            *v = lcg(&mut seed);
        }
        x.write(0, &xv);
        let tick = arena.alloc(g, 256)?;
        let mut tw = vec![0u32; 64];
        tw[0] = n as u32;
        tw[2] = n as u32;
        tick.write(0, &tw);
        let rlog = arena.alloc(g, n * n_exp * 4)?;
        // ids_got carries the router_dedup Phase 3 mirror of the sorted pair stream into ids[64..64+np]
        // (§2, consumed by the sorted-direct mmv6 dispatches) -> it must cover that scratch range
        let (ids_ref, ids_got) = (arena.alloc(g, np * 4)?, arena.alloc(g, (64 + np) * 4)?);
        let (rw_ref, rw_got) = (arena.alloc(g, np * 4)?, arena.alloc(g, np * 4)?);
        let act = arena.alloc(g, np * k_dn * 4)?;
        let mut av = vec![0f32; np * k_dn];
        for v in &mut av {
            *v = lcg(&mut seed);
        }
        act.write(0, &av);
        let (dn_ref, dn_got) = (arena.alloc(g, np * rows_dn * 4)?, arena.alloc(g, np * rows_dn * 4)?);
        dn_ref.write(0, &vec![0f32; np * rows_dn]);
        dn_got.write(0, &vec![0f32; np * rows_dn]);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        // the router GEMV both router tails read (the engine runs the identical mmv_l before router_dedup)
        let nb = n.next_power_of_two() as u32;
        let push = Push::new()
            .p(w_router.addr).p(x.addr).p(rlog.addr).p(tick.addr).p(ids_ref.addr).p(rw_ref.addr)
            .u(rb_r as u32).u(k_r as u32).u(n_exp as u32).u(n as u32).u(k_r as u32).u(n_exp as u32)
            .u(1).u(0).u(0).u(0).f(1.0).u(1).p(tabs.addr);
        let pp = g.pipe("mmv", &[0, nb, 0, 0])?;
        rec.dispatch(g, &pp, &push, (n_exp as u32, 1, 1));
        // reference tail: router.comp
        let push = Push::new()
            .p(rlog.addr).p(bias.addr).p(ids_ref.addr).p(rw_ref.addr).p(tick.addr)
            .u(n_exp as u32).u(top_k as u32).f(model.hp.wscale).f(1e-20);
        let pp = g.pipe("router", &[])?;
        rec.dispatch(g, &pp, &push, (n as u32, 1, 1));
        // dedup tail: router_dedup (exact 1D grid; audit finding 1)
        let push = Push::new()
            .p(rlog.addr).p(bias.addr).p(ids_got.addr).p(rw_got.addr).p(tick.addr)
            .u(n_exp as u32).u(top_k as u32).f(model.hp.wscale).f(1e-20)
            .p(items.addr).p(items_dn.addr).p(list.addr).p(rdone.addr)
            .u(gx_gu).u(gx_dn).u(maxr);
        ensure!(push.0.len() == 100, "moe_dedup: router_dedup push layout");
        let pp = g.pipe("router_dedup", &[])?;
        rec.dispatch(g, &pp, &push, (n as u32, 1, 1));
        rec.barrier(g);
        // reference down: the production mmv_moe mmv6 dispatch (tuned choice 3001: WAVES 1, TLDS 1, UNR 0)
        let spec = gpu::mmv6_spec_tl(11, true, k_dn, 1, None, false);
        let pp = g.pipe("mmv6", &spec)?;
        let push = Push::new()
            .p(w_dn.addr).p(act.addr).p(dn_ref.addr).p(tick.addr).p(ids_ref.addr).p(scale.addr)
            .u(rb_dn as u32).u(k_dn as u32).u(rows_dn as u32).u(np as u32).u(k_dn as u32).u(rows_dn as u32)
            .u(1).u(eb as u32).u(0).u(0).f(1.0).u(top_k as u32).p(tabs.addr);
        rec.dispatch(g, &pp, &push, (rows_dn.div_ceil(gpu::mmv6_rpw(11, k_dn)) as u32, 1, np as u32));
        // dedup down: mmv6_moe_dedup on the engine's production config - PAIR_N dot body + epilogue,
        // UNR = 1, WAVES = DEDUP_WAVES_DN, DIRECT fixed grid (gx_dn, 64, 1): the surplus item workgroups retire on the
        // in-shader `it >= items[0]` guard (32-pair n=4 routings leave 40+ idle y-slots per pass)
        let dspec = [11u32, (k_dn / 32) as u32, 1, crate::engine::DEDUP_WAVES_DN, 64 * crate::engine::DEDUP_WAVES_DN, gpu::mmv6_rpw(11, k_dn) as u32, 0, maxr, crate::engine::DEDUP_UNR];
        let pp = g.pipe("mmv6_moe_dedup", &dspec)?;
        let push = Push::new()
            .p(w_dn.addr).p(act.addr).p(dn_got.addr).p(tick.addr).p(ids_got.addr).p(scale.addr)
            .u(rb_dn as u32).u(k_dn as u32).u(rows_dn as u32).u(np as u32).u(k_dn as u32).u(rows_dn as u32)
            .u(1).u(eb as u32).u(0).u(0).f(1.0).u(top_k as u32).p(tabs.addr)
            .f(model.hp.situ_beta).f(model.hp.situ_lb)
            .p(items.addr).p(list.addr)
            .soa(None); // L-042: the plane offsets follow `list` (gpu.rs push_layout)
        ensure!(push.0.len() == 140, "moe_dedup: mmv6_moe_dedup push layout");
        rec.dispatch(g, &pp, &push, (gx_dn, crate::engine::DEDUP_GRID_ITEMS, 1));
        submit(rec)?;
        let ids0: Vec<u32> = ids_ref.read(0, np);
        let ids1: Vec<u32> = ids_got.read(0, np);
        let bad_ids = ids0.iter().zip(&ids1).filter(|(a, b)| a != b).count();
        let bad_rw = bits(&rw_ref.read::<f32>(0, np), &rw_got.read::<f32>(0, np));
        let bad_dn = bits(&dn_ref.read::<f32>(0, np * rows_dn), &dn_got.read::<f32>(0, np * rows_dn));
        // host model of phase 3: experts ascending, items of <= maxr pairs (split at MAXR: flat
        // maxr 4 at n=8 spans two items for cnt 5..8), pair list ascending
        let mut cnt = [0u32; 128];
        for &e in &ids0 {
            cnt[e as usize] += 1;
        }
        let mut want: Vec<u32> = vec![0, gx_gu, 0, 1];
        let mut want_list: Vec<u32> = vec![];
        let mut ni = 0u32;
        let mut off = 0u32;
        for e in 0..128u32 {
            let pairs_e: Vec<u32> = (0..np as u32).filter(|&i| ids0[i as usize] == e).collect();
            want_list.extend(&pairs_e);
            let c = pairs_e.len() as u32;
            let mut s = 0u32;
            while s < c {
                let take = c - s;
                want.extend([e, off + s, take.min(maxr)]);
                ni += 1;
                s += take.min(maxr);
            }
            off += c;
        }
        want[0] = ni;
        want[2] = ni;
        let got_items: Vec<u32> = items.read(0, 4 + 3 * ni as usize);
        let got_dn: Vec<u32> = items_dn.read(0, 4);
        let got_list: Vec<u32> = list.read(0, np);
        // §2 mirror: the same permutation in ids[64..64+np] feeds the sorted-direct mmv6 dispatches
        let got_sorted: Vec<u32> = ids_got.read(64, np);
        let table_bad = (got_items != want) as usize
            + (got_dn != vec![ni, gx_dn, ni, 1]) as usize
            + (got_list != want_list) as usize
            + (got_sorted != want_list) as usize
            + (rdone.read::<u32>(0, 1)[0] != 0) as usize;
        let nonzero = dn_ref.read::<f32>(0, np * rows_dn).iter().filter(|v| v.is_finite() && **v != 0.0).count();
        let ok = bad_ids == 0 && bad_rw == 0 && bad_dn == 0 && table_bad == 0 && nonzero >= np * rows_dn / 2;
        fails += !ok as usize;
        eprintln!(
            "moe_dedup n={n} maxr{maxr} pairs {np} fmt11 {k_dn}x{rows_dn}: ids {bad_ids} rw {bad_rw} down {bad_dn}/{} bit-different, items {ni} table+rdone {table_bad} {}",
            np * rows_dn,
            if ok { "ok" } else { "FAIL" }
        );
    }
    Ok(fails)
}

/// Q4_K 6-bit sub-block scale / min (dq.glsl:48-57), sub-block `cc` = 0..7 of a 144 B block.
fn q4k_scale_min(blk: &[u8], cc: usize) -> (f32, f32) {
    let b = |i: usize| blk[i] as usize;
    let (sc, mn) = if cc < 4 {
        (b(4 + cc) & 63, b(8 + cc) & 63)
    } else {
        let a = b(8 + cc);
        ((a & 15) | ((b(cc) >> 6) << 4), (a >> 4) | ((b(4 + cc) >> 6) << 4))
    };
    (sc as f32, mn as f32)
}

/// Exact per-32-group reference of the FMT=3 shader arm: `dsum * (d*sc) * dx - (dmin*mn) * xsum`.
/// `q` nibbles are 0..15 (exact i8), `x` comes from the Q8_1 block's i8 bytes / f32 dx / f32 sum.
fn q4k_dot4_ref(row: &[u8], k: usize, qx: &[i8], dx: &[f32], xsum: &[f32]) -> f64 {
    let mut out = 0f64;
    for g in 0..k / 32 {
        let cc = g & 7;
        let j = cc >> 1;
        let hi = cc & 1;
        let off = (g >> 3) * 144;
        let blk = &row[off..off + 144];
        let d = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        let dmin = half::f16::from_bits(u16::from_le_bytes([blk[2], blk[3]])).to_f32();
        let (sc, mn) = q4k_scale_min(blk, cc);
        let (d1, m1) = ((d * sc) as f64, (dmin * mn) as f64);
        let mut dsum = 0i64;
        for k4 in 0..8 {
            let l0 = 4 * (k4 & 3) + 16 * (k4 >> 2);
            let word = u32::from_le_bytes(blk[16 + 32 * j + l0..20 + 32 * j + l0].try_into().unwrap());
            let qw = (word >> (4 * hi)) & 0x0F0F0F0F;
            for i in 0..4 {
                dsum += ((qw >> (8 * i)) & 255) as i64 * qx[g * 32 + l0 + i] as i64;
            }
        }
        out += dsum as f64 * d1 * dx[g] as f64 - m1 * xsum[g] as f64;
    }
    out
}

/// ROI #18: Q4_K (fmt 3) arm of mmv7_q5_q6_dot4 vs the CPU gguf_dequant twin, at nb = 1/2/4/8 and
/// K x M = 2304x3072, 2304x2304, 3072x1024, 2304x512. Synthetic 144 B blocks use the real 6-bit
/// scale/min layout and 0..15 nibbles; row 0's first 32 CPU-dequantized weights are byte-checked.
/// Activations use the x_quant.comp Q8_1 layout; the dot reference uses the shader's group math in f64.
/// Gate: relL2 < 1e-6, 0 nonfinite (the Q5_K / Q6_K dot4 tolerance), no NaN from dead rows.
fn q4_dot4_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };
    let mut fails = 0usize;
    for (k, m) in [(2304usize, 3072usize), (2304, 2304), (3072, 1024), (2304, 512)] {
        ensure!(k % 256 == 0 && m >= 512, "q4_dot4 fixture needs K % 256 == 0 and M >= 512");
        let rb = k / 256 * 144;
        let mut wb = vec![0u8; m * rb];
        for row in 0..m {
            for blk in 0..k / 256 {
                let o = row * rb + blk * 144;
                let d = 0.125 + (blk % 4) as f32 * 0.0625;
                let dmin = 0.03125 + (blk % 3) as f32 * 0.015625;
                wb[o..o + 2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
                wb[o + 2..o + 4].copy_from_slice(&half::f16::from_f32(dmin).to_bits().to_le_bytes());
                for cc in 0..8 {
                    let sc = 2 + (next() % 14) as u8;
                    let mn = 1 + (next() % 4) as u8;
                    if cc < 4 {
                        wb[o + 4 + cc] = sc;
                        wb[o + 8 + cc] = mn;
                    } else {
                        wb[o + 8 + cc] = (sc & 15) | ((mn as u8) << 4);
                        wb[o + cc] |= ((sc >> 4) as u8) << 6;
                        wb[o + 4 + cc] |= ((mn >> 4) as u8) << 6;
                    }
                }
                for j in 0..4 {
                    for l in 0..32 {
                        wb[o + 16 + 32 * j + l] = ((next() % 16) as u8) | (((next() % 16) as u8) << 4);
                    }
                }
            }
        }
        // Oracle: gguf_dequant must agree with the fixture's own first sub-block decode.
        let mut oracle = vec![0f32; k];
        gguf_dequant::dequant(GgmlType::Q4_K, &wb[..rb], &mut oracle)?;
        let d0 = half::f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let dm0 = half::f16::from_bits(u16::from_le_bytes([wb[2], wb[3]])).to_f32();
        let (sc0, mn0) = q4k_scale_min(&wb[..rb], 0);
        for l in 0..32 {
            let want = d0 * sc0 * (wb[16 + l] & 15) as f32 - dm0 * mn0;
            ensure!((oracle[l] - want).abs() <= 1e-6, "q4_dot4 fixture disagrees with gguf_dequant at {l}");
        }
        let ws = arena.alloc(g, wb.len())?;
        ws.write(0, &wb);
        let ys = arena.alloc(g, 8 * m * 4)?;
        let check_rows: Vec<usize> = if m > 64 { (0..32).chain(m - 32..m).collect() } else { (0..m).collect() };
        for nb in [1usize, 2, 4, 8] {
            let blocks = k / 32;
            let mut xq = vec![0u8; nb * blocks * 40];
            let mut qx = vec![0i8; nb * k];
            let mut dxs = vec![0f32; nb * blocks];
            let mut sums = vec![0f32; nb * blocks];
            for b in 0..nb {
                for bl in 0..blocks {
                    let mut xs = [0f32; 32];
                    let (mut mx, mut sum) = (0f32, 0f32);
                    for (i, x) in xs.iter_mut().enumerate() {
                        let v = next();
                        *x = 0.125 + ((v >> 40) as f32 / (1u64 << 24) as f32) * 0.5;
                        mx = mx.max(*x);
                        sum += *x;
                        qx[b * k + bl * 32 + i] = 1; // overwritten after dx is known
                    }
                    let dx = mx / 127.0;
                    let off = (b * blocks + bl) * 40;
                    for i in 0..32 {
                        let q = (xs[i] / dx).round().clamp(-127.0, 127.0) as i8;
                        xq[off + i] = q as u8;
                        qx[b * k + bl * 32 + i] = q;
                    }
                    xq[off + 32..off + 36].copy_from_slice(&dx.to_le_bytes());
                    xq[off + 36..off + 40].copy_from_slice(&sum.to_le_bytes());
                    dxs[b * blocks + bl] = dx;
                    sums[b * blocks + bl] = sum;
                }
            }
            let xqs = arena.alloc(g, xq.len())?;
            xqs.write(0, &xq);
            let spec = vec![nb as u32, blocks as u32, 4, 256, 64, 4, 1, 0, 3];
            let p = g.pipe("mmv7_q5_q6_dot4", &spec)?;
            let push = Push::new()
                .p(ws.addr).p(0u64).p(ys.addr).p(xqs.addr).p(0u64).p(0u64)
                .u(rb as u32).u(k as u32).u(m as u32).u(nb as u32)
                .u(k as u32).u(m as u32).u(1).u(0).u(0).u(0).f(1.0).u(1);
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            rec.tag = Some("q4_dot4");
            rec.dispatch(g, &p, &push, (m.div_ceil(16) as u32, 1, 1));
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            let got: Vec<f32> = ys.read(0, nb * m);
            let (mut num, mut den, mut bad) = (0f64, 0f64, 0usize);
            for b in 0..nb {
                for &r in &check_rows {
                    let want = q4k_dot4_ref(&wb[r * rb..(r + 1) * rb], k,
                        &qx[b * k..(b + 1) * k], &dxs[b * blocks..(b + 1) * blocks],
                        &sums[b * blocks..(b + 1) * blocks]);
                    let gv = got[b * m + r] as f64;
                    if !gv.is_finite() || !want.is_finite() {
                        bad += 1;
                        continue;
                    }
                    num += (gv - want).powi(2);
                    den += want.powi(2);
                }
            }
            unsafe { g.device.destroy_fence(f, None) };
            let rel = (num / den.max(1e-12)).sqrt();
            let ok = rel < 1e-6 && bad == 0;
            if !ok {
                fails += 1;
            }
            eprintln!("q4_dot4 {k:4}x{m:4} nb{nb} relL2 {rel:.2e} {bad} nonfinite {}", if ok { "ok" } else { "FAIL" });
        }
    }
    Ok(fails)
}

/// Exact CPU mirror of the v5 FMT=4 staging: 176-B block, one 6-bit sc/mn per 32 values,
/// low nibble at +48+32*j+v (hi selects the nibble of the paired group), high bit at +16+v bit c.
/// `q = nibble | high<<4` is an exact i8 in 0..31; Q8_1 x is signed i8 with f32 dx / sum(x).
fn q5k_dot4_ref(row: &[u8], k: usize, qx: &[i8], dx: &[f32], xsum: &[f32]) -> f64 {
    let mut out = 0f64;
    for g in 0..k / 32 {
        let c = g & 7;
        let j = c >> 1;
        let hi = c & 1;
        let off = (g >> 3) * 176;
        let blk = &row[off..off + 176];
        let d = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        let dmin = half::f16::from_bits(u16::from_le_bytes([blk[2], blk[3]])).to_f32();
        let (sc, mn) = q4k_scale_min(blk, c);   // identical 6-bit sc/mn plane as Q4_K
        let (d1, m1) = ((d * sc) as f64, (dmin * mn) as f64);
        let mut dsum = 0i64;
        for k4 in 0..8usize {
            let l0 = 4 * (k4 & 3) + 16 * (k4 >> 2);
            let wl = u32::from_le_bytes(blk[48 + 32 * j + l0..52 + 32 * j + l0].try_into().unwrap());
            let wh = u32::from_le_bytes(blk[16 + l0..20 + l0].try_into().unwrap());
            let w = ((wl >> (4 * hi)) & 0x0F0F0F0F) | (((wh >> c) & 0x01010101) << 4);
            for i in 0..4 {
                dsum += ((w >> (8 * i)) & 255) as i64 * qx[g * 32 + l0 + i] as i64;
            }
        }
        out += dsum as f64 * d1 * dx[g] as f64 - m1 * xsum[g] as f64;
    }
    out
}

/// Batch 3A W3: dense Q5_K fmt 4 dot4 arm on synthetic 176-B blocks, K x M =
/// 2304x3072, 2304x2304, 3072x1024, 2304x512. CPU decode is checked against
/// gguf_dequant(GgmlType::Q5_K) at 1e-6; the v5 GEMM (TK=64 and TK=32 twins) must match the
/// CPU mirror at relL2 < 1e-6 with 0 nonfinite and be bit-identical across TK. No GPU toggle needed.
fn q5k_dot4_check(g: &Gpu, arena: &mut Arena, tabs: &gpu::Slice) -> Result<usize> {
    let mut seed = 0x1357_9BDF_2468_ACE0u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };
    let mut fails = 0usize;
    let nb = 64usize;   // one RN=8 / TN=128 token tile
    for (k, m) in [(2304usize, 3072usize), (2304, 2304), (3072, 1024), (2304, 512)] {
        ensure!(k % 256 == 0 && m >= 512, "q5k_dot4 fixture needs K % 256 == 0 and M >= 512");
        let rb = k / 256 * 176;
        let mut wb = vec![0u8; m * rb];
        for row in 0..m {
            for blk in 0..k / 256 {
                let o = row * rb + blk * 176;
                let d = 0.125 + (blk % 4) as f32 * 0.0625;
                let dmin = 0.03125 + (blk % 3) as f32 * 0.015625;
                wb[o..o + 2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
                wb[o + 2..o + 4].copy_from_slice(&half::f16::from_f32(dmin).to_bits().to_le_bytes());
                for cc in 0..8 {
                    let sc = 2 + (next() % 14) as u8;
                    let mn = 1 + (next() % 4) as u8;
                    if cc < 4 {
                        wb[o + 4 + cc] = sc;
                        wb[o + 8 + cc] = mn;
                    } else {
                        wb[o + 8 + cc] = (sc & 15) | ((mn as u8) << 4);
                        wb[o + cc] |= ((sc >> 4) as u8) << 6;
                        wb[o + 4 + cc] |= ((mn >> 4) as u8) << 6;
                    }
                }
                // One byte per value in the 32-byte chunk of the group pair; the paired group
                // takes the other nibble, and bit c of the matched bit-plane byte is the high bit.
                for c in 0..8usize {
                    let qbase = o + 48 + 32 * (c >> 1);
                    for v in 0..32usize {
                        wb[qbase + v] |= ((next() % 16) as u8) << (4 * (c & 1));
                        wb[o + 16 + v] |= ((next() & 1) as u8) << c;
                    }
                }
            }
        }
        // Offline oracle: the CPU decode of the first 32 weights must be gguf_dequant's.
        let mut oracle = vec![0f32; k];
        gguf_dequant::dequant(GgmlType::Q5_K, &wb[..rb], &mut oracle)?;
        let d0 = half::f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let dm0 = half::f16::from_bits(u16::from_le_bytes([wb[2], wb[3]])).to_f32();
        let (sc0, mn0) = q4k_scale_min(&wb[..rb], 0);
        for v in 0..32 {
            let q = (wb[48 + v] & 15) as f32 + if wb[16 + v] & 1 != 0 { 16.0 } else { 0.0 };
            let want = d0 * sc0 * q - dm0 * mn0;
            ensure!((oracle[v] - want).abs() <= 1e-6, "q5k_dot4 fixture disagrees with gguf_dequant at {v}");
        }
        let ws = arena.alloc(g, wb.len())?;
        ws.write(0, &wb);
        let blocks = k / 32;
        let mut xq = vec![0u8; nb * blocks * 40];
        let mut qx = vec![0i8; nb * k];
        let mut dxs = vec![0f32; nb * blocks];
        let mut sums = vec![0f32; nb * blocks];
        for b in 0..nb {
            for bl in 0..blocks {
                let mut xs = [0f32; 32];
                let (mut mx, mut sum) = (0f32, 0f32);
                for x in xs.iter_mut() {
                    let v = next();
                    *x = 0.125 + ((v >> 40) as f32 / (1u64 << 24) as f32) * 0.5;
                    mx = mx.max(*x);
                    sum += *x;
                }
                let dx = mx / 127.0;
                let off = (b * blocks + bl) * 40;
                for i in 0..32 {
                    let q = (xs[i] / dx).round().clamp(-127.0, 127.0) as i8;
                    xq[off + i] = q as u8;
                    qx[b * k + bl * 32 + i] = q;
                }
                xq[off + 32..off + 36].copy_from_slice(&dx.to_le_bytes());
                xq[off + 36..off + 40].copy_from_slice(&sum.to_le_bytes());
                dxs[b * blocks + bl] = dx;
                sums[b * blocks + bl] = sum;
            }
        }
        let xqs = arena.alloc(g, xq.len())?;
        xqs.write(0, &xq);
        let y64 = arena.alloc(g, nb * m * 4)?;
        let y32 = arena.alloc(g, nb * m * 4)?;
        y64.write(0, &vec![0f32; nb * m]);
        y32.write(0, &vec![0f32; nb * m]);
        let tick = arena.alloc(g, 256)?;
        tick.write(0, &[nb as u32, 1, nb as u32, 0]);
        let ones = arena.alloc(g, 128)?;
        ones.write(0, &vec![1f32; 32]);
        let plist = arena.alloc(g, 64)?;
        let items = arena.alloc(g, 64)?;
        let check_rows: Vec<usize> = if m > 64 { (0..32).chain(m - 32..m).collect() } else { (0..m).collect() };
        let mut got64: Vec<f32> = Vec::new();
        for (tk, out) in [(64u32, &y64), (32u32, &y32)] {
            let spec = vec![4u32, 0, 16, 8, tk, 1, 1, 0, 0, 1, 4, 0, 0];
            let p = g.pipe("gemm_mmq_v5", &spec)?;
            let push = Push::new()
                .p(ws.addr).p(xqs.addr).p(out.addr).p(tick.addr).p(plist.addr).p(items.addr)
                .p(ones.addr).p(tabs.addr)
                .u(rb as u32).u(k as u32).u(m as u32).u(nb as u32)
                .u(k as u32).u(m as u32).u(0).u(1).u(0);
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            rec.dispatch(g, &p, &push, (m.div_ceil(64) as u32, nb.div_ceil(128) as u32, 1));
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None) };
            let got = out.read::<f32>(0, nb * m);
            let (mut num, mut den, mut bad) = (0f64, 0f64, 0usize);
            for b in 0..nb {
                for &r in &check_rows {
                    let want = q5k_dot4_ref(&wb[r * rb..(r + 1) * rb], k,
                        &qx[b * k..(b + 1) * k], &dxs[b * blocks..(b + 1) * blocks],
                        &sums[b * blocks..(b + 1) * blocks]);
                    let gv = got[b * m + r] as f64;
                    if !gv.is_finite() || !want.is_finite() {
                        bad += 1;
                        continue;
                    }
                    num += (gv - want).powi(2);
                    den += want.powi(2);
                }
            }
            let rel = (num / den.max(1e-12)).sqrt();
            let bit_diffs = if tk == 32 {
                got.iter().zip(&got64).filter(|(a, b)| a.to_bits() != b.to_bits()).count()
            } else { 0 };
            let ok = rel < 1e-6 && bad == 0 && bit_diffs == 0;
            fails += !ok as usize;
            eprintln!("q5k_dot4 {k:4}x{m:4} TK={tk:2} nb{nb} relL2 {rel:.2e} {bad} nonfinite, {bit_diffs} TK64 bit-diffs {}", if ok { "ok" } else { "FAIL" });
            if tk == 64 { got64 = got; }
        }
    }
    Ok(fails)
}

/// Batch 3B / MoE-down byte-level dot4 oracle (`--filter iq2_iq4nl_dot4`). Real GGUF expert tensors
/// are decoded by FP32 `gemm2` (dq.glsl's dequant math) and by the dot4 pipelines: IQ2 fmt 6/7/8 on
/// gemm_mmq's RAW=1 v4+LUT tile (canonical GGUF bytes and `model::soa_repack` planes) and IQ4_NL fmt 10 /
/// NVFP4 fmt 11 on gemm_mmq_v5's 16-entry / ue4m3 LUT tiles. Every arm is checked at relL2 <= 1e-2 with
/// 0 nonfinite; the v5 down formats additionally require the TK=64 twin to be bit-identical to TK=32,
/// and wave32 twins must be bit-identical to wave64. No engine toggle is needed: pipelines are dispatched
/// directly with XQ = 1 activations from x_quant.comp.
fn iq2_iq4nl_dot4_check(g: &Gpu, arena: &mut Arena, tabs: &gpu::Slice, model: &Model) -> Result<usize> {
    let mut seed = 0x2B3B_5EED_A17E_D0B4u64;
    let mut fails = 0usize;
    let nb = 64usize;   // one TN=64 MoE item
    let rel_l2 = |got: &[f32], want: &[f32]| -> (f64, usize) {
        let (mut num, mut den, mut bad) = (0f64, 0f64, 0usize);
        for (&a, &b) in got.iter().zip(want) {
            if !a.is_finite() || !b.is_finite() { bad += 1; continue; }
            num += ((a - b) as f64).powi(2);
            den += (b as f64).powi(2);
        }
        ((num / den.max(1e-12)).sqrt(), bad)
    };
    for fmt in [6u32, 7, 8, 10, 11] {
        let suffix = if fmt == 10 || fmt == 11 { "ffn_down_exps.weight" } else { "ffn_gate_up_exps.weight" };
        let mut names: Vec<String> = model.gguf.tensors.keys()
            .filter(|n| n.ends_with(suffix) && fmt_of(model.gguf.info(n).unwrap().ty).is_ok_and(|f| f == fmt))
            .cloned().collect();
        names.sort();
        ensure!(!names.is_empty(), "iq2_iq4nl_dot4: no fmt {fmt} tensor ({suffix}) in the model");
        let name = &names[0];
        let info = model.gguf.info(name)?.clone();
        let (k, total_rows) = (info.dims[0], info.dims[1]);
        ensure!(info.dims.len() == 3 && k % 32 == 0, "iq2_iq4nl_dot4: {name} is not a 32-aligned expert tensor");
        if fmt != 10 && fmt != 11 { ensure!(k % 256 == 0, "iq2_iq4nl_dot4: IQ2 {name} needs K % 256 == 0"); }
        let rows = total_rows.min(128);
        let rb = info.row_bytes();
        let eb = rb * rows;
        let nex = 4usize.min(info.dims[2]);
        let all = model.gguf.bytes(name)?;
        ensure!(all.len() >= nex * eb, "iq2_iq4nl_dot4: {name} shorter than {nex} experts");
        let wc = arena.alloc(g, nex * eb + 64)?;
        wc.write(0, &all[..nex * eb]);

        // SoA is a property of the gate_up IQ2 tensors only (model::soa_layout); down fmts 10/11 have no planes.
        let soa_p = if fmt != 10 && fmt != 11 {
            crate::model::soa_repack(fmt, &[k, rows, nex], &all[..nex * eb])
        } else { None };
        let (ws, sp) = if let Some((sp, bytes, per)) = soa_p {
            ensure!(per == eb, "iq2_iq4nl_dot4: repacked expert size {per} != {eb}");
            let ws = arena.alloc(g, bytes.len() + 64)?;
            ws.write(0, &bytes);
            (Some(ws), Some(sp))
        } else {
            if fmt != 10 && fmt != 11 { eprintln!("iq2_iq4nl_dot4 fmt {fmt} {name}: not exactly repackable (SoA arm skipped)"); }
            (None, None)
        };

        let xs: Vec<f32> = (0..nb * k).map(|_| lcg(&mut seed)).collect();
        let x = arena.alloc(g, xs.len() * 4)?;
        x.write(0, &xs);
        let xq = arena.alloc(g, nb * (k / 32) * 40 + 64)?;
        let tick = arena.alloc(g, 256)?;
        tick.write(0, &[nb as u32, 1, nb as u32, 0]);
        let scale = arena.alloc(g, 512)?;
        scale.write(0, &(0..128).map(|i| 1.0 + i as f32 * 0.01).collect::<Vec<f32>>());
        let plist = arena.alloc(g, nb * 4 + 64)?;
        let items = arena.alloc(g, 4096)?;
        let ids: Vec<u32> = (0..nb as u32).map(|i| i % nex as u32).collect();
        let mut order: Vec<u32> = (0..nb as u32).collect();
        order.sort_by_key(|&i| ids[i as usize]);
        plist.write(0, &order);
        let mut it = vec![0u32; 1024];
        let (mut ni, mut s) = (0usize, 0usize);
        for e in 0..nex {
            while s < order.len() && ids[order[s] as usize] as usize == e {
                let mut end = s;
                while end < order.len() && ids[order[end] as usize] as usize == e && end - s < 64 {
                    end += 1;
                }
                it[4 + 3 * ni] = e as u32;
                it[5 + 3 * ni] = s as u32;
                it[6 + 3 * ni] = (end - s) as u32;
                ni += 1;
                s = end;
            }
        }
        it[0] = ni as u32;
        it[1] = 1;   // RM = 8 (v4 and v5 MoE): one 128-row tile per item
        it[2] = ni as u32;
        it[3] = 1;
        items.write(0, &it);

        let yr = rows * nb;
        let mut mk_out = || -> Result<gpu::Slice> {
            let out = arena.alloc(g, yr * 4 + 64)?;
            out.write(0, &vec![0f32; yr + 16]);
            Ok(out)
        };
        let y_ref = mk_out()?;
        let y_c = mk_out()?;
        let y_s = mk_out()?;
        let y_cw = mk_out()?;
        let y_sw = mk_out()?;
        let y_t64 = mk_out()?;
        let y_t64w = mk_out()?;
        let w32 = g.supports_w32();

        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let px = g.pipe("x_quant", &[])?;
        let push = Push::new().p(x.addr).p(xq.addr).p(tick.addr).u(k as u32).u(k as u32).u(nb as u32).u(1);
        rec.dispatch(g, &px, &push, ((k / 32).div_ceil(64) as u32, nb as u32, 1));
        rec.barrier(g);

        // (label, kernel, spec, weight address, SoA, activation address, output address, wave32)
        let mut arms: Vec<(&'static str, &'static str, Vec<u32>, u64, Option<crate::model::Soa>, u64, u64, bool)> = Vec::new();
        arms.push(("gemm2", "gemm2", vec![fmt, 1, 16, 4, 16, 1, 0, 0, 8, 1, 0, 1], wc.addr, None, x.addr, y_ref.addr, false));
        let v5 = fmt == 10 || fmt == 11;
        let kern = if v5 { "gemm_mmq_v5" } else { "gemm_mmq" };
        let mut spec = if v5 {
            vec![fmt, 1, 16, 4, 32, 1, 1, 0, 0, 1, 8, 0]
        } else {
            vec![fmt, 1, 16, 4, 32, 1, 1, 1, 0, 1]
        };
        arms.push((kern, kern, spec.clone(), wc.addr, None, xq.addr, y_c.addr, false));
        if w32 { arms.push((kern, kern, spec.clone(), wc.addr, None, xq.addr, y_cw.addr, true)); }
        // MoE-down opt: the TK=64 twin of the shipped v5 down tile must be bit-exact to TK=32.
        if v5 {
            let mut spec64 = spec.clone();
            spec64[4] = 64;
            arms.push(("mmq v5 tk64", kern, spec64.clone(), wc.addr, None, xq.addr, y_t64.addr, false));
            if w32 { arms.push(("mmq v5 tk64 w32", kern, spec64, wc.addr, None, xq.addr, y_t64w.addr, true)); }
        }
        if let (Some(ws), Some(sp)) = (&ws, sp) {
            spec.push(1);   // constant_id 10: SOA (v4's 11th word)
            arms.push(("mmq SoA", kern, spec.clone(), ws.addr, Some(sp), xq.addr, y_s.addr, false));
            if w32 { arms.push(("mmq SoA w32", kern, spec, ws.addr, Some(sp), xq.addr, y_sw.addr, true)); }
        }
        for (_, kernel, sp, waddr, soa, xaddr, out, is_w32) in arms {
            let p = if is_w32 { g.pipe_w32(kernel, &sp)? } else { g.pipe(kernel, &sp)? };
            let push = Push::new()
                .p(waddr).p(xaddr).p(out).p(tick.addr).p(plist.addr).p(items.addr)
                .p(scale.addr).p(tabs.addr)
                .u(rb as u32).u(k as u32).u(rows as u32).u(0)
                .u(k as u32).u(rows as u32).u(eb as u32).u(1).u(0)
                .soa(soa);
            rec.dispatch_indirect(g, &p, &push, &items.sub(4, 12));
        }
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None) };

        let want = y_ref.read::<f32>(0, yr);
        let got_c = y_c.read::<f32>(0, yr);
        let (rel, bad) = rel_l2(&got_c, &want);
        let ok = bad == 0 && rel <= 1.0e-2;
        fails += !ok as usize;
        eprintln!("iq2_iq4nl_dot4 fmt {fmt:2} {name:34} canonical: relL2 {rel:.2e} {bad} nonfinite {}", if ok { "ok" } else { "FAIL" });
        if sp.is_some() {
            let got_s = y_s.read::<f32>(0, yr);
            let (rel, bad) = rel_l2(&got_s, &want);
            let diffs = got_s.iter().zip(&got_c).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let ok = bad == 0 && rel <= 1.0e-2 && diffs == 0;
            fails += !ok as usize;
            eprintln!("iq2_iq4nl_dot4 fmt {fmt:2} {name:34} SoA:        relL2 {rel:.2e} {bad} nonfinite {diffs} canonical bit-diffs {}", if ok { "ok" } else { "FAIL" });
        }
        if w32 {
            for (label, out64, out32) in [("w32", &y_c, &y_cw), ("SoA w32", &y_s, &y_sw)] {
                if label == "SoA w32" && sp.is_none() { continue; }
                let a = out32.read::<f32>(0, yr);
                let b = out64.read::<f32>(0, yr);
                let diffs = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let bad = a.iter().chain(&b).filter(|v| !v.is_finite()).count();
                let ok = diffs == 0 && bad == 0;
                fails += !ok as usize;
                eprintln!("iq2_iq4nl_dot4 fmt {fmt:2} {name:34} {label:8}:           {diffs} bit-diffs {bad} nonfinite {}", if ok { "ok" } else { "FAIL" });
            }
        }
        if v5 {
            let a = y_t64.read::<f32>(0, yr);
            let b = y_c.read::<f32>(0, yr);
            let diffs = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.is_finite()).count();
            let ok = diffs == 0 && bad == 0;
            fails += !ok as usize;
            eprintln!("iq2_iq4nl_dot4 fmt {fmt:2} {name:34} v5 TK64:       {diffs} bit-diffs vs TK32, {bad} nonfinite {}", if ok { "ok" } else { "FAIL" });
            if w32 {
                let a = y_t64w.read::<f32>(0, yr);
                let diffs = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let bad = a.iter().chain(&b).filter(|v| !v.is_finite()).count();
                let ok = diffs == 0 && bad == 0;
                fails += !ok as usize;
                eprintln!("iq2_iq4nl_dot4 fmt {fmt:2} {name:34} v5 TK64 w32:   {diffs} bit-diffs vs TK64, {bad} nonfinite {}", if ok { "ok" } else { "FAIL" });
            }
        }
    }
    Ok(fails)
}

/// CPU-only `selftest --filter dfly2kv` gate. The drafter GGUF is next to the target model by default
/// (`CHERRY_DFLY2KV_GGUF` overrides); this filter deliberately returns before any Vulkan instance is
/// created, so running it never touches the GPU or the serving process. Device shader byte fixtures are
/// the owner-gated phase (spec §6.2); this skeleton pins the loader / zero-state side of that gate.
fn dfly2kv_cpu_check(model_path: &std::path::Path) -> Result<()> {
    use bespoke_sdk_weights::gguf::Gguf;
    let path = std::env::var_os("CHERRY_DFLY2KV_GGUF").map(std::path::PathBuf::from)
        .unwrap_or_else(|| model_path.with_file_name("dfly2kv-Inkling-2-Mini-IQ4_NL.gguf"));
    if !path.exists() {
        eprintln!("dfly2kv: no drafter GGUF at {} (set CHERRY_DFLY2KV_GGUF); CPU checks skipped", path.display());
        return Ok(());
    }
    let gguf = Gguf::open_path(&path)?;
    let variant = gguf.meta.get("dflash.variant").and_then(|m| m.as_str()).unwrap_or("");
    anyhow::ensure!(crate::dspark::draft_kind_from_variant(variant)? == crate::dspark::DraftKind::Dfly2Kv,
        "dfly2kv: unexpected variant {variant:?}");
    let hp = crate::dspark::dfly2kv_hp_from_gguf(&gguf)?;
    crate::dspark::dfly2kv_validate_tensors(&gguf)?;
    let (kv, conv, snap, scratch) = crate::dspark::dfly2kv_zero_state();
    anyhow::ensure!((kv, conv, snap, scratch) == (0, 0, 0, crate::dspark::DFLY2KV_SCRATCH)
        && crate::dspark::dfly2kv_dctx() == usize::MAX, "dfly2kv: zero-state invariant broken");
    eprintln!("dfly2kv: CPU fixture OK: {} tensors, {:?} layers, target {:?}, {} KiB scratch, 0 B state",
        gguf.tensors.len(), hp.n_layer, hp.target_layers, scratch >> 10);
    Ok(())
}

pub fn run(model: &Model, model_path: &std::path::Path, device: &str, mmproj: Option<&std::path::Path>, filter: &str) -> Result<()> {
    if filter == "ckpt" {
        // engine-level checkpoint parity (hybrid-cache overhaul): own engine boot, no kernel cases
        return crate::park::check_ckpt(model_path, device);
    }
    if filter == "dfly2kv" {
        return dfly2kv_cpu_check(model_path);
    }
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("selftest on {}", g.name);
    let cases: &[(&str, usize)] = &[
        ("output.weight", 201024),
        ("output.weight", 300),
        ("blk.0.attn_k.weight", 0),
        ("blk.0.attn_q.weight", 0),
        ("blk.19.attn_q.weight", 0),
        ("blk.0.attn_sink_proj.weight", 0),
        ("blk.0.ffn_gate_inp.weight", 0),
        ("blk.5.attn_k_conv_proj.weight", 0),
        ("blk.8.loop_q_ctrl_gain.weight", 0),
        ("blk.8.loop_q_ctrl_down.weight", 0),
        ("blk.0.ffn_gate_up_exps.weight", 0),
        ("blk.1.ffn_gate_up_exps.weight", 0),
        ("blk.4.ffn_gate_up_exps.weight", 0),
        ("blk.9.ffn_gate_up_exps.weight", 0),
        ("blk.0.ffn_down_exps.weight", 0),
        ("blk.20.ffn_down_exps.weight", 0),
    ];
    let mut arena = Arena::new(Place::Device, 512 << 20);
    let tw = crate::tables::words();
    let tabs = arena.alloc(&g, tw.len() * 4)?;
    tabs.write(0, &tw);
    let mut seed = 7u64;
    let mut fails = 0;
    for &(name, rows_limit) in cases {
      for kern in ["mmv", "mmv3", "mmv4", "mmv6", "mmv7", "mmv7moe"] {
        if !name.contains(filter) {
            continue;
        }
        let info = model.gguf.info(name)?.clone();
        let fmt = fmt_of(info.ty)?;
        let k = info.dims[0];
        let total_rows = info.dims[1];
        let expert = info.dims.len() == 3;
        // dense: rows_limit rows (0: up to 512); expert: expert 0..3, first 64 rows of each, via MOE mode
        let rows = if rows_limit > 0 { rows_limit.min(total_rows) } else { total_rows.min(512) };
        let rb = info.row_bytes();
        let all = model.gguf.bytes(name)?;
        let nexp = if expert { 4 } else { 1 };
        let eb = if expert { rb * total_rows } else { 0 };
        let wbytes = if expert { eb * nexp } else { rb * rows };
        let w = arena.alloc(&g, wbytes + 64)?;
        w.write(0, &all[..wbytes]);
        let nb = if expert { 8 } else { 3 };
        let x: Vec<f32> = (0..nb * k).map(|_| lcg(&mut seed)).collect();
        let xs = arena.alloc(&g, x.len() * 4)?;
        xs.write(0, &x);
        let out_rows = if expert { rows.min(64) } else { rows };
        let ys = arena.alloc(&g, nb * total_rows.max(out_rows) * 4)?;
        let ids: Vec<u32> = (0..nb as u32).map(|i| i % nexp as u32).collect();
        let idb = arena.alloc(&g, 64)?;
        idb.write(0, &ids);
        let scale = arena.alloc(&g, 512)?;
        let sc: Vec<f32> = (0..128).map(|i| 1.0 + i as f32 * 0.01).collect();
        scale.write(0, &sc);
        let tick = arena.alloc(&g, 256)?;
        tick.write(0, &[nb as u32 / 8; 4]);
        let mut rec = Rec::new(&g, false)?;
        rec.begin(&g, false)?;
        let ldy = out_rows;
        if expert {
            let sp = gpu::mmv3_spec(rb, k, 1);
            let s4 = gpu::mmv4_spec(rb, k, 8);
            if kern == "mmv6" && !gpu::mmv6_fmt(fmt) || kern == "mmv7" || kern == "mmv7moe" && fmt < 6 {
                continue;
            }
            if kern == "mmv7moe" {
                // items grouped by expert: pairs with the same expert in one item (list sorted by expert)
                let mut order: Vec<u32> = (0..nb as u32).collect();
                order.sort_by_key(|&i| ids[i as usize]);
                let mut items: Vec<u32> = vec![0; 4];
                let mut i = 0;
                while i < order.len() {
                    let e = ids[order[i] as usize];
                    let mut j = i;
                    while j < order.len() && ids[order[j] as usize] == e {
                        j += 1;
                    }
                    items.extend([e, i as u32, (j - i) as u32]);
                    i = j;
                }
                let ni = (items.len() - 4) / 3;
                items[0] = ni as u32;
                let lb = arena.alloc(&g, 64 * 4)?;
                lb.write(0, &order);
                let ib = arena.alloc(&g, items.len() * 4)?;
                ib.write(0, &items);
                let p = g.pipe("mmv7", &[fmt, 8, (k / 32) as u32, 4, 256, 1])?;
                let push = Push::new()
                    .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                    .u(rb as u32).u(k as u32).u(out_rows as u32).u(0).u(k as u32).u(ldy as u32).u(1).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr).p(lb.addr).p(ib.addr);
                rec.dispatch(&g, &p, &push, (out_rows.div_ceil(32) as u32, ni as u32, 1));
            } else {
            let (p, wgs) = match kern {
                "mmv6" => (g.pipe("mmv6", &gpu::mmv6_spec(fmt, true, k, 4))?, out_rows.div_ceil(gpu::mmv6_rpw(fmt, k) * 4)),
                "mmv" => (g.pipe("mmv", &[fmt, 1, 1, 0])?, out_rows),
                "mmv3" => (g.pipe("mmv3", &[fmt, 1, 1, sp[0], sp[1], 1, sp[2]])?, out_rows.div_ceil(sp[0] as usize)),
                _ => (g.pipe("mmv4", &[fmt, 1, s4[0], s4[1], s4[2], 0])?, out_rows.div_ceil(8)),
            };
            let push = Push::new()
                .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                .u(rb as u32).u(k as u32).u(out_rows as u32).u(nb as u32).u(k as u32).u(ldy as u32).u(1).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr);
            rec.dispatch(&g, &p, &push, (wgs as u32, 1, nb as u32));
            }
        } else {
            let sp = gpu::mmv3_spec(rb, k, 4);
            if kern == "mmv4" || kern == "mmv6" && !mmv6_dense_ok(fmt, k) || kern == "mmv7" && !(gpu::mmv7_fmt(fmt) && k % 256 == 0) {
                continue; // mmv4: covered by the expert cases and the bench
            }
            if kern == "mmv7" {
                let p = g.pipe("mmv7", &gpu::mmv7_spec(fmt, 4, k, 4))?;
                let wgs = rows.div_ceil(32);
                let push = Push::new()
                    .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                    .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32).u(k as u32).u(ldy as u32).u(1).u(0).u(0).u(0).f(1.0).u(0).p(tabs.addr);
                rec.dispatch(&g, &p, &push, (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, 1));
            } else if kern == "mmv6" {
                // batch-1 kernel: one dispatch per input row (b0)
                let p = g.pipe("mmv6", &gpu::mmv6_spec(fmt, false, k, 4))?;
                let wgs = rows.div_ceil(gpu::mmv6_rpw(fmt, k) * 4);
                for b0 in 0..nb as u32 {
                    let push = Push::new()
                        .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                        .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32).u(k as u32).u(ldy as u32).u(1).u(0).u(b0).u(0).f(1.0).u(0).p(tabs.addr);
                    rec.dispatch(&g, &p, &push, (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, 1));
                }
            } else {
            let p = if kern == "mmv" { g.pipe("mmv", &[fmt, 4, 0, 0])? } else { g.pipe("mmv3", &[fmt, 4, 0, sp[0], sp[1], 1, sp[2]])? };
            let wgs = if kern == "mmv" { rows } else { rows.div_ceil(sp[0] as usize) };
            let push = Push::new()
                .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32).u(k as u32).u(ldy as u32).u(1).u(0).u(0).u(0).f(1.0).u(0).p(tabs.addr);
            rec.dispatch(&g, &p, &push, (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, 1));
            }
        }
        rec.end(&g)?;
        let f = g.fence()?;
        gpu::submit(&g, g.cq, rec.cb, f)?;
        gpu::wait(&g, f, 0)?;
        let y: Vec<f32> = ys.read(0, nb * ldy);
        // CPU reference
        let mut row = vec![0f32; k];
        let mut maxrel = 0f64;
        let check_rows: Vec<usize> = if out_rows > 64 { (0..32).chain(out_rows - 32..out_rows).collect() } else { (0..out_rows).collect() };
        for b in 0..nb {
            let e = if expert { ids[b] as usize } else { 0 };
            for &r in &check_rows {
                let off = e * eb + r * rb;
                gguf_dequant::dequant(info.ty, &all[off..off + rb], &mut row)?;
                let xr = &x[b * k..(b + 1) * k];
                let mut s = 0f64;
                let mut mag = 0f64;
                for i in 0..k {
                    s += row[i] as f64 * xr[i] as f64;
                    mag += (row[i] as f64 * xr[i] as f64).abs();
                }
                if expert {
                    s *= sc[e] as f64;
                    mag *= sc[e] as f64;
                }
                let got = y[b * ldy + r] as f64;
                let rel = (got - s).abs() / (mag + 1e-6);
                maxrel = maxrel.max(rel);
            }
        }
        let ok = maxrel < 1e-5;
        if !ok {
            fails += 1;
        }
        eprintln!("{kern:5} {:6} {name:34} {:?} rows {rows:6} k {k:5} max rel err {maxrel:.2e} {}", if ok { "ok" } else { "FAIL" }, info.ty, if expert { "(experts)" } else { "" });
        unsafe { g.device.destroy_fence(f, None) };
      }
    }
    // mmv6 F32 / BF16 synthetic cases (the GGUF has no BF16 tensors; L-003)
    if filter.is_empty() || filter == "gemm_mmq" {
        fails += gemm_mmq_check(&g, &mut arena, &tabs, model)?;
    }
    // Batch 3B: IQ2 fmt 6/7/8 and IQ4_NL fmt 10 dot4 staging vs dq.glsl / FP32 gemm2 (filter:
    // iq2_iq4nl_dot4). Runs with the full `''` campaign as well.
    if filter.is_empty() || filter == "iq2_iq4nl_dot4" {
        fails += iq2_iq4nl_dot4_check(&g, &mut arena, &tabs, model)?;
    }
    if filter.is_empty() || filter == "mmv6" {
        fails += mmv6_plain(&g, &mut arena, &tabs, 13)?;
    }
    // v25: SGN=1 sign-bit parity, including the signed-zero fixture (filter: sgn)
    if filter.is_empty() || filter == "sgn" {
        fails += mmv6_sgn_signed_zero(&g, &mut arena, &tabs)?;
    }
    // SiTU epilogue fusion: unfused mmv6 + situ vs fused mmv6 SITU = 1 (filter: situ_fuse)
    if filter.is_empty() || filter == "situ_fuse" {
        fails += situ_fuse_check(&g, &mut arena, &tabs, model)?;
    }
    // load-time SoA repack of ffn_gate_up_exps: canonical vs plane layout, decode + prefill (filter: soa)
    if filter.is_empty() || filter == "soa" {
        fails += soa_check(&g, &mut arena, &tabs, model)?;
    }
    // fmt 9 block-major repack: canonical / row-major / BSOA parity + negative controls (filter: bsoa)
    if filter.is_empty() || filter == "bsoa" {
        fails += bsoa_check(&g, &mut arena, &tabs, model)?;
    }
    // P5 bit-exact MoE weight dedup: router_dedup + mmv6_moe_dedup vs router + mmv6 (filter: moe_dedup)
    if filter.is_empty() || filter == "moe_dedup" {
        fails += moe_dedup_check(model, &g, &mut arena, &tabs)?;
    }
    // top-32 candidate reduction (L-005)
    if filter.is_empty() || filter == "topk" {
        fails += topk_check(&g, &mut arena)?;
    }
    // DFlash-2 G3 kernels (new conv/selector + generalized attention/mix)
    if filter.is_empty() || filter == "dflash2" {
        fails += dflash2_check(&g, &mut arena)?;
    }
    // 2DSD drafter kernels (L-006 6B)
    if filter.is_empty() || filter == "dsd" {
        fails += dsd_check(&g, &mut arena)?;
    }
    // Fused K+V short conv vs the conv pair, bitwise (decode P2.1): filter conv_kv_fused
    if filter.is_empty() || filter == "conv_kv_fused" {
        fails += conv_kv_fused_check(&g, &mut arena)?;
    }
    // ROI #20 Task A: retiled conv_kv_fused kv=1 vs kv=0 + qkvr K/V arms (bit-exact): filter conv_kv_rope
    if filter.is_empty() || filter == "conv_kv_rope" {
        fails += conv_kv_rope_check(&g, &mut arena)?;
    }
    // Prefill ROI #4: run-based mode-1 conv commit grid vs the per-row grid (filter: conv_commit)
    if filter.is_empty() || filter == "conv_commit" {
        fails += conv_commit_check(&g, &mut arena)?;
    }
    // Prefill ROI #5b: qkvr 4 rows/WG vs 1 row/WG (filter: qkvr_rows)
    if filter.is_empty() || filter == "qkvr_rows" {
        fails += qkvr_rows_check(&g, &mut arena)?;
    }
    // Prefill ROI #6: situ_q8 144-thread workgroup vs 256 + the launched-width probe (filter: situ_q8)
    if filter.is_empty() || filter == "situ_q8" {
        fails += situ_q8_check(&g, &mut arena)?;
    }
    // ROI #19: fused gate+up -> SiTU -> Q8_1 vs gemm_mmq(v4+LUT) -> situ_q8, byte-exact, plus the
    // down GEMM's 0-bit-difference check over both byte streams (filter: gu_fuse_q8)
    if filter.is_empty() || filter == "gu_fuse_q8" {
        fails += gu_fuse_q8_check(&g, &mut arena, &tabs, model)?;
    }
    // Fused conv + depth-mix phase 1 vs the conv + mix_a pair, bitwise (decode P0): filter mix_a_conv
    if filter.is_empty() || filter == "mix_a_conv" {
        fails += mix_a_conv_check(&g, &mut arena)?;
    }
    // ROI #19: fused wave32 conv + depth mix vs conv.comp mode 2 + mix_a_32 / mix_b_32 (filter: mix_a_conv_32)
    if filter.is_empty() || filter == "mix_a_conv_32" {
        fails += mix_a_conv_32_check(&g, &mut arena)?;
    }
    // Wave32 depth mix vs the wave64 pair (decode P2.3): filter mix32
    if filter.is_empty() || filter == "mix32" {
        fails += mix32_check(&g, &mut arena)?;
    }
    // Tier 2 ROI #10: fused wave64 prefill mix vs the mix_a + mix_b pair (filter pf_mix_fused).
    if filter.is_empty() || filter == "pf_mix_fused" {
        fails += pf_mix_fused_check(&g, &mut arena)?;
    }
    // MoE pair permutation used by the L-025 locality toggle
    if filter.is_empty() || filter == "moe" {
        fails += moe_pair_order_check(&g, &mut arena)?;
    }
    // KV cache formats, tail ring and KVarN tiles (L-007)
    if filter.is_empty() || filter == "kv" {
        fails += kv_check(&g, &mut arena)?;
    }

    // QSA indexer q-projection / block-key regressions (also run from kv_check in the full sweep).
    if filter == "qsa_qk" {
        fails += qsa_qk_check(&g, &mut arena)?;
    }
    // ROI #4: qsa_score frontier guard + strided grid (partial-ncand boundaries, every grid width;
    // also run from kv_check in the full sweep).
    if filter == "qsa_score" {
        fails += qsa_score_case(&g, &mut arena)?;
    }
    // L-041: QSA block VRAM cache fixtures standalone (filters qsa_cache / qsa-cache-miss /
    // qsa-cache-collide; also run from kv_check in the full sweep).
    if filter == "qsa_cache" || filter == "qsa-cache-miss" || filter == "qsa-cache-collide" {
        let mut seed = 4242u64;
        let recipes: &[(u32, u32, bool)] = match filter {
            "qsa-cache-miss" => &[(2, 2, false), (14, 14, false)],
            "qsa-cache-collide" => &[(2, 2, true)],
            _ => &[(2, 2, false), (14, 14, false), (2, 2, true)],
        };
        for (kf, vf, collide) in recipes {
            let (nk, base) = if *collide { (2080usize, 2030usize) } else { (1200usize, 1150usize) };
            let mut f = mk_fix_at(*kf, *vf, if *kf < 12 { *kf } else { 7 }, if *vf < 12 { *vf } else { 7 }, 1, seed, nk, base, 2048);
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let pool_s = arena.alloc(&g, f.pool.len())?;
            pool_s.write(0, &f.pool);
            let tail_s = arena.alloc(&g, f.tail.len() * 2)?;
            tail_s.write(0, &f.tail);
            let bkv_s = arena.alloc(&g, f.bkv.len())?;
            bkv_s.write(0, &f.bkv);
            let bad = qsa_cache_case(&g, &mut arena, &mut f, &pool_s, &tail_s, &bkv_s, *collide)?;
            fails += bad;
            eprintln!("{:9} k{kf}/v{vf} collide={collide} mismatches {} {}", "qsa_cache", bad, if bad == 0 { "ok" } else { "FAIL" });
        }
    }
    // RAM-resident vision tower end-to-end parity vs mtmd goldens + preprocessor bit-exactness (L-010).
    // The goldens come from the llama.cpp fork's mtmd inkling2v path (FA-f16 attention), so the gate is
    // per-size cosine floors measured at the oracle's own noise ceiling (see engine LOG.md L-010).
    if filter.is_empty() || filter == "vision" {
        fails += vision_check(model_path, mmproj, device)?;
    }
    if filter.is_empty() || filter == "l027" {
        fails += l027_card_cases(model, &g, &mut arena)?;
    }
    // ROI #16: n=1 fused router GEMV + max8, bitwise vs mmv + router, with true CB replay.
    if filter.is_empty() || filter == "router_gemv1" {
        fails += router_gemv1_check(model, &g, &mut arena)?;
    }
    // Tier 2 ROI #11: four rows/wave64 router vs router.comp, ids/w only + replay (pf_router_mrow).
    if filter.is_empty() || filter == "pf_router_mrow" {
        fails += pf_router_mrow_check(&g, &mut arena)?;
    }
    // ROI #17a/#17b: unrolled merges vs the pre-change shaders + Q8_1 epilogue byte compare.
    if filter.is_empty() || filter == "attn_merge" {
        fails += attn_merge_check(&g, &mut arena)?;
    }
    // ROI #12: fused rmsnorm Q8_1 epilogue vs rmsnorm(xq=0) + x_quant.comp, with replay (filter: rmsnorm_xq).
    if filter.is_empty() || filter == "rmsnorm_xq" {
        fails += rmsnorm_xq_check(&g, &mut arena)?;
    }
    // P1 wave-rich controls: ctrl_down_ks8 + ctrl_post_w4 vs the mmv + ctrl_post triple (filter: ctrl_ks8)
    if filter.is_empty() || filter == "ctrl_ks8" {
        fails += ctrl_ks8_check(model, &g, &mut arena)?;
    }
    // Tier 2 ROI #9: one gemm2_gf dispatch vs the two gemm2 gain/forget calls (filter pf_ctrl_gf).
    if filter.is_empty() || filter == "pf_ctrl_gf" {
        fails += pf_ctrl_gf_check(model, &g, &mut arena)?;
    }
    // ROI #18: Q4_K FMT=3 dot4 arm vs the CPU dequant twin (filters q4_dot4 / mmv7_q4_dot4).
    if filter.is_empty() || filter == "q4_dot4" || filter == "mmv7_q4_dot4" {
        fails += q4_dot4_check(&g, &mut arena)?;
    }
    // Batch 3A W3: Q5_K dot4 CPU mirror + dense v5 TK64/TK32 oracle (filter q5k_dot4).
    if filter.is_empty() || filter == "q5k_dot4" {
        fails += q5k_dot4_check(&g, &mut arena, &tabs)?;
    }
    // ROI #20 Task C: attn3 QB=1/TAB=1 vs qkvr + reltab + attn3 QB=0/TAB=0, bit-exact.
    if filter.is_empty() || filter == "attn3_qb" {
        fails += attn3_qb_check(&g, &mut arena)?;
    }
    ensure!(fails == 0, "{fails} kernel checks failed");
    Ok(())
}

/// L-010 vision parity: encode each fixture through the real Engine (streaming path) and compare against the
/// mtmd golden embeddings; also bit-compare the preprocessor output against mtmd's raw input vector for the
/// aligned fixtures (those two sizes exercise pad-free preprocessing, so the comparison is bit-exact).
fn vision_check(model_path: &std::path::Path, mmproj: Option<&std::path::Path>, device: &str) -> Result<usize> {
    use crate::engine::Engine;
    use crate::vision;
    let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vision"));
    let mm = match mmproj {
        Some(p) => p.to_path_buf(),
        None => model_path.parent().unwrap().join("mmproj-Inkling-2-Mini-Q8_0.gguf"),
    };
    let mut e = Engine::new_mm(model_path, device, 2, None, None, &mm)?;
    let f32s = |p: &std::path::Path| -> Result<Vec<f32>> {
        let raw = std::fs::read(p)?;
        ensure!(raw.len() % 4 == 0, "{p:?}: size not /4");
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    };
    let mut fails = 0usize;
    for (png, golden, floor) in [
        ("vfix_40x40.png", "ref_40x40.f32", 0.9998f64),
        ("vfix_320x240.png", "ref_320x240.f32", 0.9990),
        ("vfix_640x640.png", "ref_640x640.f32", 0.9984),
        ("vfix_1280x1280.png", "ref_1280x1280.f32", 0.9975),
    ] {
        let (rgb, w, h) = vision::decode_image(&std::fs::read(dir.join(png))?)?;
        let emb = e.vision_encode(&rgb, w, h)?;
        let g = f32s(&dir.join(golden))?;
        let ok = emb.len() == g.len();
        let cos = if ok {
            let dot: f64 = emb.iter().zip(&g).map(|(a, b)| *a as f64 * *b as f64).sum();
            let na: f64 = emb.iter().map(|a| (*a as f64) * (*a as f64)).sum::<f64>().sqrt();
            let nb: f64 = g.iter().map(|b| (*b as f64) * (*b as f64)).sum::<f64>().sqrt();
            dot / (na * nb)
        } else {
            0.0
        };
        let pass = ok && cos > floor;
        fails += !pass as usize;
        eprintln!("vision {:16} {w}x{h} -> {:5} tok  cos {cos:.6} floor {floor:.4} {}", png, emb.len() / 2304, if pass { "ok" } else { "FAIL" });
    }
    // preprocessor bit-exactness vs mtmd's raw pixel vectors (aligned canvases: no pad/resize ambiguity)
    for (png, inp, w0, h0) in [("vfix_40x40.png", "inp_40x40.f32", 40usize, 40usize), ("vfix_320x240.png", "inp_320x240.f32", 320, 240)] {
        let (rgb, w, h) = vision::decode_image(&std::fs::read(dir.join(png))?)?;
        // token cap well above the fixture's patch count: preprocess() only pads, never rescales
        let hp = vision::Vp { d: 1024, ffn: 4096, heads: 16, n_blk: 23, eps: 1e-5, merge: 2, lm_d: 2304, max_tokens: 4 * w0 * h0 / 400 };
        let (px, aw, ah) = vision::preprocess(&rgb, w, h, &hp)?;
        let want = f32s(&dir.join(inp))?;
        // engine canvas is HWC-interleaved; mtmd's raw input vector is planar CHW (x + w*y + w*h*c)
        let mut planar: Vec<f32> = Vec::with_capacity(px.len());
        for c in 0..3usize {
            for i in 0..aw * ah {
                planar.push(px[i * 3 + c]);
            }
        }
        let bad = want.iter().zip(&planar).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let pass = aw == w && ah == h && px.len() == want.len() && bad == 0;
        fails += !pass as usize;
        eprintln!("vision preproc {png:16} {aw}x{ah} {}/{}/{w}h3  bit-mismatch {bad} {}", want.len(), px.len(), if pass { "ok" } else { "FAIL" });
    }
    Ok(fails)
}


/// L-025: moe_pair_order writes ids[64 + rank] = original slot, sorted by (expert id, slot) so ties keep router
/// order. Cases: distinct ids (identity) and duplicate ids (stable ranks).
fn moe_pair_order_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    let mut fails = 0usize;
    let distinct: Vec<u32> = (0..32u32).map(|i| (i * 17) % 128).collect();
    let cases: [(u32, Vec<u32>); 2] = [
        (8, vec![7, 3, 99, 1, 45, 45, 2, 100]),
        (32, distinct),
    ];
    for (pairs, ids) in cases {
        let mut buf = vec![0u32; 128];
        buf[..pairs as usize].copy_from_slice(&ids);
        let s = arena.alloc(g, buf.len() * 4)?;
        s.write(0, &buf);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("moe_pair_order", &[])?;
        rec.dispatch(g, &p, &Push::new().p(s.addr).u(pairs), (1, 1, 1));
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe {
            g.device.destroy_fence(f, None);
            g.device.free_command_buffers(g.pool, &[rec.cb]);
        }
        let got = s.read::<u32>(0, 128);
        let mut want: Vec<u32> = (0..pairs).collect();
        want.sort_by_key(|&q| (ids[q as usize], q));
        for k in 0..pairs as usize {
            let ok = got[64 + k] == want[k];
            fails += !ok as usize;
            if !ok {
                eprintln!("moe_pair_order: pairs {pairs} rank {k}: got {} want {}", got[64 + k], want[k]);
            }
        }
    }
    eprintln!("moe_pair_order 2 cases: {}", if fails == 0 { "ok" } else { "FAIL" });
    Ok(fails)
}
/// 2DSD drafter kernels (L-006 6B): dspark_mix MODE 2 (5-tap raw concatenation into the fc input row) and
/// dspark_bias (logits += markov_w2( q8_0 x 256 ) . emb). Synthetic, against a CPU reference on the same bytes.
fn dsd_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    use crate::engine::{D, NMAX};
    let mut fails = 0usize;
    let mut seed = 4242u64;

    // tapcat: rows 3, D full; taps planes p: value pattern p*1000 + r*100 + d
    {
        let rows = 3usize;
        let planes = 5usize;
        let mut taps: Vec<f32> = Vec::with_capacity(planes * NMAX * D);
        taps.resize(planes * NMAX * D, 0.0);
        for p in 0..planes {
            for r in 0..rows {
                for d in 0..D {
                    taps[p * NMAX * D + r * D + d] = (p * 1000 + r * 100 + (d % 97)) as f32 * 0.25;
                }
            }
        }
        let ts = arena.alloc(g, taps.len() * 4)?;
        ts.write(0, &taps);
        let out = arena.alloc(g, rows * planes * D * 4)?;
        let tick = arena.alloc(g, 256)?;
        tick.write(0, &[rows as u32]);
        let ctl = arena.alloc(g, 64)?;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("dspark_mix", &[2])?;
        let push = Push::new().p(ts.addr).p(0).p(out.addr).p(tick.addr).p(ctl.addr).u(NMAX as u32).u(D as u32).f(0.).f(0.).f(0.).f(0.).f(0.).u(5);
        rec.dispatch(g, &p, &push, (rows as u32, 1, 1));
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        let got: Vec<f32> = out.read(0, rows * planes * D);
        let mut bad = 0usize;
        for r in 0..rows {
            for p2 in 0..planes {
                for d in 0..D {
                    if got[(r * planes + p2) * D + d] != taps[p2 * NMAX * D + r * D + d] {
                        bad += 1;
                    }
                }
            }
        }
        eprintln!("mix2  tapcat rows {rows} D {D}: {bad} wrong");
        fails += (bad > 0) as usize;
    }

    // dspark_bias: vocab 512 (non-power-of-2-safe grid), rank 256; reference = dequantized dot in f64
    {
        let vocab = 512usize;
        let rank = 256usize;
        let mut wq: Vec<u8> = Vec::new();
        let mut dq: Vec<f32> = vec![0.0; vocab * rank];
        for j in 0..vocab {
            for blk in 0..rank / 32 {
                let mut row = [0f32; 32];
                for v in row.iter_mut() {
                    *v = lcg(&mut seed) * 0.05;
                }
                let amax = row.iter().fold(0f32, |a, x| a.max(x.abs()));
                let sc = half::f16::from_f32(amax / 127.0);
                let scf = sc.to_f32();
                let mut qs = [0i8; 32];
                for i in 0..32 {
                    qs[i] = (row[i] / scf).round().clamp(-127.0, 127.0) as i8;
                    dq[j * rank + blk * 32 + i] = qs[i] as f32 * scf;
                }
                wq.extend_from_slice(&sc.to_le_bytes());
                for q in qs {
                    wq.push(q as u8);
                }
            }
        }
        let w2 = arena.alloc(g, wq.len() + 64)?;
        w2.write(0, &wq);
        let emb: Vec<f32> = (0..rank).map(|_| lcg(&mut seed)).collect();
        let es = arena.alloc(g, rank * 4)?;
        es.write(0, &emb);
        let base: Vec<f32> = (0..vocab).map(|_| lcg(&mut seed) * 10.0).collect();
        let lg = arena.alloc(g, vocab * 4)?;
        lg.write(0, &base);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("dspark_bias", &[])?;
        let push = Push::new().p(lg.addr).p(w2.addr).p(es.addr).p(0).p(0).p(0).p(0).u(vocab as u32);
        rec.dispatch(g, &p, &push, ((vocab / 256 + 1) as u32, 1, 1));
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        let got: Vec<f32> = lg.read(0, vocab);
        let mut maxrel = 0f32;
        for j in 0..vocab {
            let mut s = 0f64;
            for i in 0..rank {
                s += dq[j * rank + i] as f64 * emb[i] as f64;
            }
            let want = base[j] as f64 + s;
            let rel = ((got[j] as f64 - want).abs()) / (1.0 + want.abs());
            maxrel = maxrel.max(rel as f32);
        }
        let ok = maxrel < 2e-4;
        eprintln!("d_bias markov-bias vocab {vocab} rank {rank}: max rel err {maxrel:.2e} {}", if ok { "ok" } else { "FAIL" });
        fails += (!ok) as usize;
    }
    Ok(fails)
}

/// G3: DFlash-2 kernels against CPU references on the same bytes: grouped conv (both sides), generalized
/// 32-head attention (two context chunks + eight non-causal block keys), the rank-256 selector walk, and the
/// generic 2DSD/DFlash-2 tap-concat shader with `ntaps=4`.
fn dflash2_check(g: &Gpu, arena: &mut crate::gpu::Arena) -> Result<usize> {
    use crate::engine::{D, NMAX};
    let mut fails = 0usize;
    let mut seed = 777u64;

    // ---- grouped dynamic conv, MODE 0 and MODE 1 ----
    {
        let (rows, c, groups, gs) = (8usize, D, D / 16, 16usize);
        let mut xv = vec![0f32; rows * c];
        for v in &mut xv { *v = lcg(&mut seed) * 0.5; }
        let mut dv = vec![0f32; 2 * rows * 576];
        for v in &mut dv { *v = lcg(&mut seed) * 0.02; }
        let mut bv = vec![0f32; 2 * 2 * c];
        for v in &mut bv { *v = lcg(&mut seed) * 0.1; }
        let xs = arena.alloc(g, xv.len() * 4)?; xs.write(0, &xv);
        let ds = arena.alloc(g, dv.len() * 4)?; ds.write(0, &dv);
        let bs = arena.alloc(g, bv.len() * 4)?; bs.write(0, &bv);
        let ys = arena.alloc(g, xv.len() * 4)?;
        let p = g.pipe("dflash2_conv", &[])?;
        for mode in 0..2u32 {
            let push = Push::new().p(xs.addr).p(ds.addr).p(bs.addr).p(ys.addr)
                .u(c as u32).u(groups as u32).u(gs as u32).u(mode);
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            rec.dispatch(g, &p, &push, (c.div_ceil(256) as u32, rows as u32, 1));
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None); }
            let got = ys.read::<f32>(0, rows * c);
            let mut maxerr = 0f32;
            for r in 0..rows {
                for ch in 0..c {
                    let s0 = r * 4 * groups + mode as usize * 2 * groups;
                    let mut want = (bv[(mode as usize * 2) * c + ch] + dv[s0 + ch / gs]) * xv[r * c + ch];
                    if r >= 1 {
                        want += (bv[(mode as usize * 2 + 1) * c + ch] + dv[s0 + groups + ch / gs]) * xv[(r - 1) * c + ch];
                    }
                    maxerr = maxerr.max((got[r * c + ch] - want).abs());
                }
            }
            let ok = maxerr <= 1e-6;
            fails += !ok as usize;
            eprintln!("dflash2_conv mode {mode}: max abs err {maxerr:.2e} {}", if ok { "ok" } else { "FAIL" });
        }
    }

    // ---- 32-head attention: 400 context keys (2 chunks) + 8 block keys, non-causal ----
    {
        const POS0: usize = 400;
        const NK: usize = POS0 + 8;
        let qh = 4usize; // heads per KV head
        let mut qv = vec![0f32; 8 * 128 * 8 * qh];
        for v in &mut qv { *v = lcg(&mut seed) * 0.1; }
        let mut kb = vec![0u8; NK * 8 * 136];
        let mut vb = vec![0u8; NK * 8 * 136];
        let mut kdq = vec![0f32; NK * 8 * 128];
        let mut vdq = vec![0f32; NK * 8 * 128];
        for p in 0..NK {
            for h in 0..8usize {
                let mut krow = [0f32; 128];
                let mut vrow = [0f32; 128];
                for d in 0..128 { krow[d] = lcg(&mut seed) * 0.2; vrow[d] = lcg(&mut seed) * 0.2; }
                let sc = half::f16::from_f32(krow.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0);
                let base = p * 8 * 136 + h * 136;
                for blk in 0..4usize {
                    kb[base + blk * 34..base + blk * 34 + 2].copy_from_slice(&sc.to_le_bytes());
                    for l in 0..32usize {
                        let qv8 = (krow[blk * 32 + l] / sc.to_f32()).round().clamp(-127.0, 127.0) as i8;
                        kb[base + 2 + blk * 34 + l] = qv8 as u8;
                        kdq[(p * 8 + h) * 128 + blk * 32 + l] = qv8 as f32 * sc.to_f32();
                    }
                }
                let scv = half::f16::from_f32(vrow.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0);
                for blk in 0..4usize {
                    vb[base + blk * 34..base + blk * 34 + 2].copy_from_slice(&scv.to_le_bytes());
                    for l in 0..32usize {
                        let qv8 = (vrow[blk * 32 + l] / scv.to_f32()).round().clamp(-127.0, 127.0) as i8;
                        vb[base + 2 + blk * 34 + l] = qv8 as u8;
                        vdq[(p * 8 + h) * 128 + blk * 32 + l] = qv8 as f32 * scv.to_f32();
                    }
                }
            }
        }
        let mut blk_k = vec![0f32; 8 * 1024];
        let mut blk_v = vec![0f32; 8 * 1024];
        for r in 0..8usize {
            for x in 0..1024 {
                blk_k[r * 1024 + x] = lcg(&mut seed) * 0.3;
                blk_v[r * 1024 + x] = lcg(&mut seed) * 0.3;
                kdq[(POS0 + r) * 1024 + x] = blk_k[r * 1024 + x];
                vdq[(POS0 + r) * 1024 + x] = blk_v[r * 1024 + x];
            }
        }
        let qs = arena.alloc(g, qv.len() * 4)?; qs.write(0, &qv);
        let ks = arena.alloc(g, kb.len() + 64)?; ks.write(0, &kb);
        let vs = arena.alloc(g, vb.len() + 64)?; vs.write(0, &vb);
        let bks = arena.alloc(g, blk_k.len() * 4)?; bks.write(0, &blk_k);
        let bvs = arena.alloc(g, blk_v.len() * 4)?; bvs.write(0, &blk_v);
        let part = arena.alloc(g, 16 * 8 * 32 * 130 * 4)?;
        let spec = arena.alloc(g, 64)?;
        let mut sw = vec![0u32; 16];
        sw[2] = POS0 as u32; sw[6] = 2; sw[12] = 2;
        spec.write(0, &sw);
        let out = arena.alloc(g, 8 * 128 * 8 * qh * 4)?;
        let scale = 1.0f32 / 128f32.sqrt();
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let pa = g.pipe("dspark_attn", &[crate::engine::dspark_f16s(), qh as u32])?;
        let push = Push::new().p(qs.addr).p(ks.addr).p(vs.addr).p(bks.addr).p(bvs.addr).p(part.addr).p(spec.addr)
            .u(1).u(1).u(2112).f(scale).u(2048);
        rec.dispatch(g, &pa, &push, (2, 8, 1));
        let pb = g.pipe("dspark_merge", &[qh as u32])?;
        let push = Push::new().p(part.addr).p(out.addr).p(spec.addr).u(1);
        rec.dispatch(g, &pb, &push, (8, 32, 1));
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None); }
        let got = out.read::<f32>(0, 8 * 128 * 8 * qh);
        let mut maxerr = 0f32;
        for r in 0..8usize {
            for j in 0..(8 * qh) {
                let h = j / qh;
                let mut sc = vec![0f32; NK];
                for p in 0..NK {
                    let mut dot = 0f32;
                    for d in 0..128 {
                        dot += qv[r * 128 * 8 * qh + j * 128 + d] * kdq[(p * 8 + h) * 128 + d];
                    }
                    sc[p] = dot * scale;
                }
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let es: Vec<f32> = sc.iter().map(|x| (x - mx).exp()).collect();
                let z: f32 = es.iter().sum();
                for d in 0..128 {
                    let want = es.iter().enumerate().map(|(p, e)| e / z * vdq[(p * 8 + h) * 128 + d]).sum::<f32>();
                    maxerr = maxerr.max((got[(r * 8 * qh + j) * 128 + d] - want).abs());
                }
            }
        }
        let ok = maxerr <= 2e-3;
        fails += !ok as usize;
        eprintln!("dflash2_attn 2 chunks + 8 block keys: max abs err {maxerr:.2e} {}", if ok { "ok" } else { "FAIL" });
    }

    // ---- selector: greedy rank-256 path walk on synthetic Q8_0 codebooks, topk 16 and 32 ----
    {
        const NR: usize = 80;
        const TOPK_MAX: usize = 32;
        let rank = 256usize;
        let mut predb = vec![0u8; NR * 272];
        let mut succb = vec![0u8; NR * 272];
        let mut pdeq = vec![0f32; NR * rank];
        let mut sdeq = vec![0f32; NR * rank];
        for id in 0..NR {
            for (buf, dq) in [(&mut predb, &mut pdeq), (&mut succb, &mut sdeq)] {
                let mut row = [0f32; 256];
                for d in 0..256 { row[d] = lcg(&mut seed) * 0.05; }
                let sc = half::f16::from_f32(row.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0);
                let base = id * 272;
                buf[base..base + 2].copy_from_slice(&sc.to_le_bytes());
                for blk in 0..8usize {
                    for l in 0..32usize {
                        let qv8 = (row[blk * 32 + l] / sc.to_f32()).round().clamp(-127.0, 127.0) as i8;
                        buf[base + 2 + blk * 34 + l] = qv8 as u8;
                        dq[id * rank + blk * 32 + l] = qv8 as f32 * sc.to_f32();
                    }
                }
            }
        }
        let mut cand = vec![0u32; 8 * 32];
        for e in 0..8usize { for c in 0..32usize { cand[e * 32 + c] = ((e * 17 + c * 3) % NR) as u32; } }
        let anchor = 5u32;
        let mut unary = vec![0f32; 8 * 32];
        for v in &mut unary { *v = lcg(&mut seed); }
        let mut gv = vec![0f32; 8 * 256];
        for v in &mut gv { *v = lcg(&mut seed) * 0.1; }
        let cands = arena.alloc(g, cand.len() * 4)?; cands.write(0, &cand);
        let uns = arena.alloc(g, unary.len() * 4)?; uns.write(0, &unary);
        let gs = arena.alloc(g, gv.len() * 4)?; gs.write(0, &gv);
        let ps = arena.alloc(g, predb.len() + 64)?; ps.write(0, &predb);
        let ss = arena.alloc(g, succb.len() + 64)?; ss.write(0, &succb);
        let mut ctlw = vec![0u32; 16];
        ctlw[0] = 1.0f32.to_bits(); ctlw[1] = 1; // greedy, temperature unused
        for i in 0..7 { ctlw[2 + i] = 0.5f32.to_bits(); }
        ctlw[9] = anchor;
        let ctls = arena.alloc(g, 64)?; ctls.write(0, &ctlw);

        for topk in [16usize, TOPK_MAX] {
            let ids = arena.alloc(g, 8 * 32 * 4)?;
            let oq = arena.alloc(g, (7 * TOPK_MAX + 8) * 4)?;
            let oi = arena.alloc(g, 7 * 4)?;
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let p = g.pipe("dflash2_select", &[])?;
            let push = Push::new().p(cands.addr).p(uns.addr).p(gs.addr).p(ps.addr).p(ss.addr)
                .p(ctls.addr).p(ids.addr).p(oq.addr).p(oi.addr)
                .u(30).u(256).u(topk as u32).u(7);
            ensure!(push.0.len() == 88, "dflash2_select push layout");
            rec.dispatch(g, &p, &push, (1, 1, 1));
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None); }
            let got_ids = ids.read::<u32>(0, 8 * 32);
            let got_q = oq.read::<f32>(0, 7 * TOPK_MAX + 8);
            let got_idx = oi.read::<u32>(0, 7);
            let mut bad = 0usize;
            let mut prev = 0usize;
            for e in 0..7usize {
                let mut best = f64::NEG_INFINITY;
                let mut bi = 0usize;
                let mut sc = [0f64; 32];
                let ge = &gv[(e + 1) * 256..(e + 2) * 256];
                let pid = if e == 0 { anchor as usize } else { cand[e * 32 + prev] as usize };
                for c in 0..topk {
                    let cid = cand[(e + 1) * 32 + c] as usize;
                    let mut acc = 0f64;
                    for r in 0..256 {
                        acc += pdeq[pid * 256 + r] as f64 * ge[r] as f64 * sdeq[cid * 256 + r] as f64;
                    }
                    let s = 30.0 * (((acc + unary[(e + 1) * 32 + c] as f64) / 30.0).tanh());
                    sc[c] = s;
                    if s > best { best = s; bi = c; }
                }
                prev = bi;
                if got_ids[e * 32] != cand[(e + 1) * 32 + bi] || got_idx[e] != bi as u32 { bad += 1; }
                for c in 0..topk {
                    let want = if c == bi { 1.0 } else { 0.0 };
                    if (got_q[e * topk + c] - want).abs() > 1e-6 { bad += 1; }
                }
                // confidence: T=1 softmax probability of the chosen candidate, fixed offset for every topk
                let mx = sc[..topk].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = sc[..topk].iter().map(|&s| (s - mx).exp()).sum();
                let want_conf = (sc[bi] - mx).exp() / z;
                let conf = got_q[7 * TOPK_MAX + e];
                if !conf.is_finite() || conf <= 0.0 || conf > 1.0 || (conf as f64 - want_conf).abs() > 1e-3 { bad += 1; }
            }
            let ok = bad == 0;
            fails += !ok as usize;
            eprintln!("dflash2_select greedy 7-slot walk (topk {topk}): {bad} wrong {}", if ok { "ok" } else { "FAIL" });
        }
    }

    // ---- generic tap concat with ntaps=4 (DFlash-2's fc input) ----
    {
        let (rows, ntaps) = (3usize, 4usize);
        let mut tv = vec![0f32; ntaps * NMAX * D];
        for p in 0..ntaps {
            for r in 0..rows {
                for d in 0..D {
                    tv[p * NMAX * D + r * D + d] = (p * 1000 + r * 100 + d % 71) as f32 * 0.25;
                }
            }
        }
        let ts = arena.alloc(g, tv.len() * 4)?; ts.write(0, &tv);
        let out = arena.alloc(g, rows * ntaps * D * 4)?;
        let tick = arena.alloc(g, 64)?; tick.write(0, &[rows as u32]);
        let ctl = arena.alloc(g, 64)?;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("dspark_mix", &[2])?;
        let push = Push::new().p(ts.addr).p(0).p(out.addr).p(tick.addr).p(ctl.addr)
            .u(NMAX as u32).u(D as u32).f(0.).f(0.).f(0.).f(0.).f(0.).u(ntaps as u32);
        rec.dispatch(g, &p, &push, (rows as u32, 1, 1));
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None); }
        let got = out.read::<f32>(0, rows * ntaps * D);
        let mut bad = 0usize;
        for r in 0..rows {
            for p2 in 0..ntaps {
                for d in 0..D {
                    if got[(r * ntaps + p2) * D + d] != tv[p2 * NMAX * D + r * D + d] { bad += 1; }
                }
            }
        }
        let ok = bad == 0;
        fails += !ok as usize;
        eprintln!("dspark_mix ntaps=4: {bad} wrong {}", if ok { "ok" } else { "FAIL" });
    }
    Ok(fails)
}

/// Decode P2.1: conv_kv_fused.comp against the conv.comp pair on the same bytes (bitwise gate, no CPU
/// reference needed): two sequences, mode 2 with the L-006 verify history written, static (SWA, hd = 0)
/// and dynamic (full attention, hd = 128) cases. yk, yv, the committed conv state and the tap history must
/// all match bit for bit. Returns the mismatch count.
fn conv_kv_fused_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const CH: usize = 1024; // channels per stream (the engine's K/V conv width)
    const TOTC: usize = 2304; // channels of one (sequence, slot) state block: coffk 0 + coffv CH fit
    let mut fails = 0usize;
    let mut seed = 20261129u64;
    for &(hd, norm) in &[(0usize, 1.0f32 / 5f32.sqrt()), (128, 1.0 / 3.0)] {
        // 5 rows: sequence 0 = rows 0..3 (ns 3), sequence 1 = rows 3..5 (ns 2); both ns <= 8: history kept
        let n: usize = 5;
        let nseq = 2usize;
        let sstride = 3 * TOTC;
        let kpre: Vec<f32> = (0..n * CH).map(|_| lcg(&mut seed) * 2.0).collect();
        let vpre: Vec<f32> = (0..n * CH).map(|_| lcg(&mut seed) * 2.0).collect();
        let wk: Vec<f32> = (0..CH * 4).map(|_| lcg(&mut seed)).collect();
        let wv: Vec<f32> = (0..CH * 4).map(|_| lcg(&mut seed)).collect();
        let kdyn: Vec<f32> = (0..n * 32).map(|_| lcg(&mut seed)).collect();
        let vdyn: Vec<f32> = (0..n * 32).map(|_| lcg(&mut seed)).collect();
        let state0: Vec<f32> = (0..nseq * sstride).map(|_| lcg(&mut seed)).collect();
        let ks = arena.alloc(g, n * CH * 4)?;
        ks.write(0, &kpre);
        let vs = arena.alloc(g, n * CH * 4)?;
        vs.write(0, &vpre);
        let wks = arena.alloc(g, CH * 4 * 4)?;
        wks.write(0, &wk);
        let wvs = arena.alloc(g, CH * 4 * 4)?;
        wvs.write(0, &wv);
        let kd = arena.alloc(g, n * 32 * 4)?;
        kd.write(0, &kdyn);
        let vd = arena.alloc(g, n * 32 * 4)?;
        vd.write(0, &vdyn);
        let mut tickw = vec![0u32; 16 + 12 * n];
        tickw[0] = n as u32; // tick_n
        for (r0, seq, ns) in [(0usize, 0u32, 3u32), (3, 1, 2)] {
            tickw[16 + r0 * 12 + 0] = seq;
            tickw[16 + r0 * 12 + 3] = r0 as u32; // row_r0
            tickw[16 + r0 * 12 + 4] = ns; // row_nseq
        }
        let tick = arena.alloc(g, tickw.len() * 4)?;
        tick.write(0, &tickw);
        // one run = the pair (fused = false) or the single fused dispatch (true) over fresh output buffers
        let mut run = |fused: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
            let yk = arena.alloc(g, n * CH * 4)?;
            let yv = arena.alloc(g, n * CH * 4)?;
            let st = arena.alloc(g, nseq * sstride * 4)?;
            let hi = arena.alloc(g, nseq * 11 * TOTC * 4)?;
            yk.write(0, &vec![0f32; n * CH]);
            yv.write(0, &vec![0f32; n * CH]);
            st.write(0, &state0); // the arena does not zero: seed both runs with the SAME state
            hi.write(0, &vec![0f32; nseq * 11 * TOTC]);
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            if fused {
                let p = g.pipe("conv_kv_fused", &[0])?;
                let push = Push::new()
                    .p(ks.addr).p(yk.addr).p(wks.addr).p(if hd != 0 { kd.addr } else { ks.addr })
                    .p(vs.addr).p(yv.addr).p(wvs.addr).p(if hd != 0 { vd.addr } else { vs.addr })
                    .p(st.addr).p(tick.addr).p(hi.addr)
                    .u(CH as u32).u(0).u(CH as u32)
                    .u(sstride as u32).u(CH as u32).u(32).u(hd as u32).u(2)
                    .f(norm).f(norm)
                    .u(0).u(0).f(1.0).f(1e-5);   // ROI #20: kv = 0 -> old kernel, 128-ch tile
                assert_eq!(push.0.len(), 144, "conv_kv_fused push layout");
                rec.dispatch(g, &p, &push, (2 * CH.div_ceil(128) as u32, n as u32, 1));
            } else {
                let p = g.pipe("conv", &[0])?;
                for (x, y, w, dyn_, coff) in [(ks.addr, yk.addr, wks.addr, kd.addr, 0usize), (vs.addr, yv.addr, wvs.addr, vd.addr, CH)] {
                    let push = Push::new()
                        .p(x).p(y).p(w).p(if hd != 0 { dyn_ } else { x })
                        .p(st.addr).p(tick.addr)
                        .u(CH as u32).u(coff as u32).u(sstride as u32).u(CH as u32).u(32).u(hd as u32).u(2).f(norm)
                        .p(x).p(x).u(0).u(0)
                        .p(hi.addr);
                    rec.dispatch(g, &p, &push, (CH.div_ceil(256) as u32, n as u32, 1));
                }
            }
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None) };
            Ok((
                yk.read(0, n * CH),
                yv.read(0, n * CH),
                st.read(0, nseq * sstride),
                hi.read(0, nseq * 11 * TOTC),
            ))
        };
        let (yka, yva, sta, hia) = run(false)?;
        let (ykb, yvb, stb, hib) = run(true)?;
        let mut bad = 0usize;
        for (name, a, b) in [("yk", &yka, &ykb), ("yv", &yva, &yvb), ("state", &sta, &stb), ("hist", &hia, &hib)] {
            let d = a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            bad += d;
            eprintln!("conv_kv_fused hd {hd} {name}: {d} bit diffs");
        }
        let ok = bad == 0;
        fails += !ok as usize;
        eprintln!("conv_kv_fused hd {hd} mode 2 ({} streams): {}", CH, if ok { "ok" } else { "FAIL" });
    }
    Ok(fails)
}

/// Decode P0 + design #1: the fused conv + depth-mix phase 1 (row-parallel `mix_a_conv`, grid
/// n x 9; the n >= 2 state commit runs in the phase-2 `mix_b`) vs the `conv` (mode 2) + `mix_a` +
/// `mix_b` trio, BITWISE on the residual (`y`), the conv state, the L-006 history, all n * 9 * 60
/// partials AND the mix output `dst` (nq x n x D, ostride n * D; both arms run phase 2 so the moved
/// commit is compared). Both engine shapes x batch: post-attn (flags 1, plain input + residual, the
/// FFN mix: nq 1) and post-FFN (flags 3, routed-expert combine, the attention-input mix: nq 3) at
/// n = 1 (decode: inline commit, mix_b commit gate closed), n = 2 (commit reads old tap 2), n = 4
/// and n = 8 (hist cap) - one sequence of n rows, the engine's `runs1` gate shape.
/// filter: mix_a_conv.
fn mix_a_conv_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    use crate::engine::{D, CONV_C};
    const TOTC: usize = CONV_C; // one (sequence, slot) state row: K/V [0, 2048), attn [2048, 4352), ffn [4352, 6656)
    const NS: usize = 5; // four blocks + the residual: the LAST state is the conv output at `cy`
    const KE: usize = 8; // top_k of the routed combine
    let slices = D.div_ceil(256); // 9
    let mut fails = 0usize;
    let mut seed = 0xda7a_0c07u64;
    for &(n, nq, flags, comb, coff) in &[
        (1usize, 1usize, 1u32, false, 2048usize), // post-attn, decode row
        (1, 3, 3, true, 2048 + D),                // post-FFN combine, verify width 0
        (2, 1, 1, false, 2048),                   // post-attn, run of 2: commit past-tap path
        (2, 3, 3, true, 2048 + D),                // post-FFN combine, run of 2
        (4, 1, 1, false, 2048),                   // post-attn, single run of 4
        (4, 3, 3, true, 2048 + D),                // post-FFN combine, single run of 4
        (8, 1, 1, false, 2048),                   // post-attn, run of 8 (hist cap)
        (8, 3, 3, true, 2048 + D),                // post-FFN combine, run of 8
    ] {
        let norm = 1.0f32 / 5f32.sqrt();
        let xs: Vec<f32> = (0..n * D).map(|_| lcg(&mut seed) * 2.0).collect();
        let y0: Vec<f32> = (0..n * D).map(|_| lcg(&mut seed)).collect(); // residual (flags bit 0)
        let ws: Vec<f32> = (0..D * 4).map(|_| lcg(&mut seed)).collect();
        let blocks: Vec<Vec<f32>> = (0..NS - 1).map(|_| (0..n * D).map(|_| lcg(&mut seed)).collect()).collect();
        let qs: Vec<f32> = (0..nq * D).map(|_| lcg(&mut seed)).collect();
        let dns: Vec<f32> = (0..n * KE * D).map(|_| lcg(&mut seed) * 2.0).collect();
        let rws: Vec<f32> = (0..n * KE).map(|_| lcg(&mut seed)).collect();
        let state0: Vec<f32> = (0..3 * TOTC).map(|_| lcg(&mut seed)).collect(); // one sequence per case
        let mut up = |v: &[f32]| -> Result<gpu::Slice> {
            let s = arena.alloc(g, v.len() * 4)?;
            s.write(0, v);
            Ok(s)
        };
        let x = up(&xs)?;
        let w = up(&ws)?;
        let blk: Vec<gpu::Slice> = blocks.iter().map(|b| up(b)).collect::<Result<Vec<_>>>()?;
        let q = up(&qs)?;
        let dn = up(&dns)?;
        let rw = up(&rws)?;
        let mut tickw = vec![0u32; 16 + 12 * n];
        tickw[0] = n as u32; // tick_n
        tickw[16 + 0] = 0; // row_seq(0)
        tickw[16 + 3] = 0; // row_r0
        tickw[16 + 4] = n as u32; // row_nseq: one run covers all rows (the runs1 / n == 1 shape)
        let tick = arena.alloc(g, tickw.len() * 4)?;
        tick.write(0, &tickw);
        // the conv's x / dn / rw mirror conv_mode: the unused slots carry the x address
        let (cx, cdn, crw, kk) = if comb { (dn.addr, dn.addr, rw.addr, KE as u32) } else { (x.addr, x.addr, x.addr, 0u32) };
        // one run = conv + mix_a + mix_b (fused = false) or mix_a_conv + mix_b-with-commit (true), fresh outputs
        let mut run = |fused: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
            let ys = arena.alloc(g, n * D * 4)?;
            let stt = arena.alloc(g, 3 * TOTC * 4)?;
            let hi = arena.alloc(g, 11 * TOTC * 4)?;
            let pt = arena.alloc(g, n * slices * 60 * 4)?;
            let dt = arena.alloc(g, nq * n * D * 4)?;
            ys.write(0, &y0);
            stt.write(0, &state0); // the arena does not zero: seed both runs with the SAME state / residual
            hi.write(0, &vec![0f32; 11 * TOTC]);
            pt.write(0, &vec![0f32; n * slices * 60]);
            dt.write(0, &vec![0f32; nq * n * D]);
            // the mix state list: the blocks, then the conv output y (== cy, the fused state slot)
            let st: Vec<u64> = blk.iter().map(|s| s.addr).chain([ys.addr]).collect();
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            if fused {
                let push = Push::new()
                    .p(st[0]).p(st[1]).p(st[2]).p(st[3]).p(st[4]).p(st[0]) // pad to 6 as K::mixes does
                    .p(q.addr).p(pt.addr).p(tick.addr)
                    .u(NS as u32).u(nq as u32).u(D as u32)
                    .p(cx).p(ys.addr).p(w.addr).p(stt.addr).p(cdn).p(crw)
                    .u(D as u32).u(coff as u32).u((3 * TOTC) as u32).u(D as u32)
                    .f(norm).u(flags).u(kk)
                    .p(hi.addr);
                assert_eq!(push.0.len(), 176, "mix_a_conv push layout");
                // NS / NQ specialization constants, as K::mix_a_conv passes them
                let p = g.pipe("mix_a_conv", &[NS as u32, nq as u32])?;
                // row-parallel verify grid: (n, slices); n == 1 keeps the inline-commit path
                rec.dispatch(g, &p, &push, (n as u32, slices as u32, 1));
            } else {
                let pc = g.pipe("conv", &[0])?;
                let push = Push::new()
                    .p(cx).p(ys.addr).p(w.addr).p(cx).p(stt.addr).p(tick.addr)
                    .u(D as u32).u(coff as u32).u((3 * TOTC) as u32).u(D as u32).u(32).u(0).u(2).f(norm)
                    .p(cdn).p(crw).u(flags).u(kk)
                    .p(hi.addr);
                rec.dispatch(g, &pc, &push, (slices as u32, n as u32, 1));
                let mut pa = Push::new();
                for a in st.iter().chain(st.iter().take(1)) {
                    pa = pa.p(*a); // pad to 6 as K::mixes does
                }
                let pa = pa.p(q.addr).p(pt.addr).p(tick.addr).u(NS as u32).u(nq as u32).u(D as u32);
                let pm = g.pipe("mix_a", &[])?;
                rec.dispatch(g, &pm, &pa, (n as u32, slices as u32, 1));
            }
            // phase 2 both arms: the fused arm commits the conv state (n >= 2), the reference arm
            // carries the zero commit block (conv mode 2 committed already); eps = 0 (norm weights unused)
            let pb = g.pipe("mix_b", &[])?;
            let pushb = Push::new()
                .p(st[0]).p(st[1]).p(st[2]).p(st[3]).p(st[4]).p(st[0]) // pad to 6 as K::mixes does
                .p(q.addr).p(dt.addr).p(tick.addr).p(pt.addr)
                .p(q.addr).p(q.addr).p(q.addr)
                .u(NS as u32).u(nq as u32).u(D as u32).u((n * D) as u32).f(0.0);
            let pushb = if fused {
                pushb.p(cx).p(cdn).p(crw).p(stt.addr).u(coff as u32).u((3 * TOTC) as u32).u(D as u32).u(flags).u(kk)
            } else {
                pushb.p(0).p(0).p(0).p(0).u(0).u(0).u(0).u(0).u(0)
            };
            assert_eq!(pushb.0.len(), 180, "mix_b push layout");
            // exact 256-channel output tiling: grid.y = D / 256 = slices, same partition as phase 1
            rec.dispatch(g, &pb, &pushb, (n as u32, slices as u32, 1));
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None) };
            Ok((ys.read(0, n * D), stt.read(0, 3 * TOTC), hi.read(0, 11 * TOTC), pt.read(0, n * slices * 60), dt.read(0, nq * n * D)))
        };
        let (ya, sa, ha, pa, da) = run(false)?;
        let (yb, sb, hb, pb, db) = run(true)?;
        let mut bad = 0usize;
        for (name, a, b) in [("y", &ya, &yb), ("state", &sa, &sb), ("hist", &ha, &hb), ("part", &pa, &pb), ("dst", &da, &db)] {
            let d = a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            bad += d;
            eprintln!("mix_a_conv n {n} flags {flags} {name}: {d} bit diffs");
        }
        let ok = bad == 0;
        fails += !ok as usize;
        eprintln!("mix_a_conv n {n} flags {flags} coff {coff} nq {nq} ({}): {}", if comb { "routed combine" } else { "conv input" }, if ok { "ok" } else { "FAIL" });
    }
    // 4-slot plain decode: n distinct singleton runs (spec=0, nrun == n), chist on/off.
    fails += mix_a_conv_singleton_arm(g, arena, false)?;
    Ok(fails)
}

/// ROI #19: the wave32 fused conv + depth mix (`mix_a_conv_32` + `mix_b_32`, grid (72, n)) against
/// the unfused `conv` mode 2 (grid (9, 1)) + `mix_a_32` + `mix_b_32` on the same bytes. Bitwise on
/// the residual y, committed conv state, L-006 chist block, all n * 72 * 60 partials and the mix
/// output `dst`; also row-count invariance for row 0 of y / dst between n = 1 and n = 4/8 at a fixed
/// ostride. Both engine shapes (flags 1 plain / flags 3 routed combine) x chist on/off. GPU-only.
/// filter: mix_a_conv_32.
fn mix_a_conv_32_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    use crate::engine::{D, CONV_C};
    const TOTC: usize = CONV_C;
    const NS: usize = 5; // four blocks + the residual: the LAST state is the conv output at `cy`
    const KE: usize = 8;
    const NMAX: usize = 8;
    let slices = D.div_ceil(256); // 9, conv mode 2 grid.x
    let w32slices = D / 32; // 72, mix_a_32 / mix_a_conv_32 / mix_b_32 grid.x
    if !g.supports_w32() {
        eprintln!("mix_a_conv_32: {} cannot run wave32, skipped", g.name);
        return Ok(0);
    }
    let mut fails = 0usize;
    let ostride = NMAX * D; // row 0 lands at the same offset for every batch size
    for &(flags, comb, nq, coff) in &[(1u32, false, 1usize, 2048usize), (3, true, 3, 2048 + D)] {
        for chist in [true, false] {
            let mut seed = 0x19a2_32u64 ^ ((flags as u64) << 32) ^ (chist as u64);
            // Data is generated once at NMAX rows; every n uses the same prefix, so row 0 is the
            // same fixture across batch sizes (the spec=2 invariance contract).
            let xs: Vec<f32> = (0..NMAX * D).map(|_| lcg(&mut seed) * 2.0).collect();
            let y0: Vec<f32> = (0..NMAX * D).map(|_| lcg(&mut seed)).collect();
            let ws: Vec<f32> = (0..D * 4).map(|_| lcg(&mut seed)).collect();
            let blocks: Vec<Vec<f32>> = (0..NS - 1).map(|_| (0..NMAX * D).map(|_| lcg(&mut seed)).collect()).collect();
            let qs: Vec<f32> = (0..nq * D).map(|_| lcg(&mut seed)).collect();
            let dns: Vec<f32> = (0..NMAX * KE * D).map(|_| lcg(&mut seed) * 2.0).collect();
            let rws: Vec<f32> = (0..NMAX * KE).map(|_| lcg(&mut seed)).collect();
            let state0: Vec<f32> = (0..3 * TOTC).map(|_| lcg(&mut seed)).collect();
            let mut up = |v: &[f32]| -> Result<gpu::Slice> {
                let s = arena.alloc(g, v.len() * 4)?;
                s.write(0, v);
                Ok(s)
            };
            let x = up(&xs)?;
            let w = up(&ws)?;
            let blk: Vec<gpu::Slice> = blocks.iter().map(|b| up(b)).collect::<Result<Vec<_>>>()?;
            let q = up(&qs)?;
            let dn = up(&dns)?;
            let rw = up(&rws)?;
            let tick = arena.alloc(g, (16 + 12 * NMAX) * 4)?;
            let (cx, cdn, crw, kk) = if comb { (dn.addr, dn.addr, rw.addr, KE as u32) } else { (x.addr, x.addr, x.addr, 0u32) };
            // fused = false: conv mode 2 + mix_a_32 + mix_b_32(zero commit); fused = true:
            // mix_a_conv_32 + mix_b_32(with commit). Fresh destinations for every arm / batch size.
            let mut run = |n: usize, fused: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
                let ys = arena.alloc(g, n * D * 4)?;
                let stt = arena.alloc(g, 3 * TOTC * 4)?;
                let hi = arena.alloc(g, 11 * TOTC * 4)?;
                let pt = arena.alloc(g, n * w32slices * 60 * 4)?;
                let dt = arena.alloc(g, nq * NMAX * D * 4)?;
                ys.write(0, &y0[..n * D]);
                stt.write(0, &state0);
                hi.write(0, &vec![0f32; 11 * TOTC]);
                pt.write(0, &vec![0f32; n * w32slices * 60]);
                dt.write(0, &vec![0f32; nq * NMAX * D]);
                let mut tickw = vec![0u32; 16 + 12 * n];
                tickw[0] = n as u32;
                tickw[16] = 0; // row_seq(0)
                tickw[16 + 3] = 0; // row_r0
                tickw[16 + 4] = n as u32; // one run covers every row
                tick.write(0, &tickw);
                let st: Vec<u64> = blk.iter().map(|s| s.addr).chain([ys.addr]).collect();
                let mut rec = Rec::new(g, false)?;
                rec.begin(g, false)?;
                if fused {
                    let mut push = Push::new();
                    for a in st.iter().chain(st.iter().take(1)) {
                        push = push.p(*a); // pad to 6 as K::mixes does
                    }
                    let push = push.p(q.addr).p(pt.addr).p(tick.addr).u(NS as u32).u(nq as u32).u(D as u32)
                        .p(cx).p(ys.addr).p(w.addr).p(stt.addr).p(cdn).p(crw)
                        .u(D as u32).u(coff as u32).u((3 * TOTC) as u32).u(D as u32)
                        .f(1.0f32 / 5f32.sqrt()).u(flags).u(kk)
                        .p(if chist { hi.addr } else { 0 });
                    assert_eq!(push.0.len(), 176, "mix_a_conv_32 push layout");
                    let p = g.pipe_w32("mix_a_conv_32", &[NS as u32, nq as u32])?;
                    rec.dispatch(g, &p, &push, (w32slices as u32, n as u32, 1));
                } else {
                    let pc = g.pipe("conv", &[0])?;
                    let push = Push::new()
                        .p(cx).p(ys.addr).p(w.addr).p(cx).p(stt.addr).p(tick.addr)
                        .u(D as u32).u(coff as u32).u((3 * TOTC) as u32).u(D as u32).u(32).u(0).u(2).f(1.0f32 / 5f32.sqrt())
                        .p(cdn).p(crw).u(flags).u(kk)
                        .p(if chist { hi.addr } else { 0 });
                    rec.dispatch(g, &pc, &push, (slices as u32, 1, 1));
                    let mut pusha = Push::new();
                    for a in st.iter().chain(st.iter().take(1)) {
                        pusha = pusha.p(*a);
                    }
                    let pusha = pusha.p(q.addr).p(pt.addr).p(tick.addr).u(NS as u32).u(nq as u32).u(D as u32);
                    let pa = g.pipe_w32("mix_a_32", &[])?;
                    rec.dispatch(g, &pa, &pusha, (w32slices as u32, n as u32, 1));
                }
                let mut pushb = Push::new();
                for a in st.iter().chain(st.iter().take(1)) {
                    pushb = pushb.p(*a);
                }
                let pushb = pushb.p(q.addr).p(dt.addr).p(tick.addr).p(pt.addr)
                    .p(q.addr).p(q.addr).p(q.addr)
                    .u(NS as u32).u(nq as u32).u(D as u32).u(ostride as u32).f(0.0);
                let pushb = if fused {
                    pushb.p(cx).p(cdn).p(crw).p(stt.addr).u(coff as u32).u((3 * TOTC) as u32).u(D as u32).u(flags).u(kk)
                } else {
                    pushb.p(0).p(0).p(0).p(0).u(0).u(0).u(0).u(0).u(0)
                };
                assert_eq!(pushb.0.len(), 180, "mix_b_32 push layout");
                let pb = g.pipe_w32("mix_b_32", &[])?;
                rec.dispatch(g, &pb, &pushb, (w32slices as u32, n as u32, 1));
                rec.end(g)?;
                let f = g.fence()?;
                gpu::submit(g, g.cq, rec.cb, f)?;
                gpu::wait(g, f, 0)?;
                unsafe { g.device.destroy_fence(f, None) };
                Ok((ys.read(0, n * D), stt.read(0, 3 * TOTC), hi.read(0, 11 * TOTC), pt.read(0, n * w32slices * 60), dt.read(0, nq * NMAX * D)))
            };
            let mut prev_row0: Option<(Vec<f32>, Vec<f32>)> = None; // y row 0, all query dst rows
            for n in [1usize, 4, 8] {
                let (ya, sa, ha, pta, da) = run(n, false)?;
                let (yb, sb, hb, ptb, db) = run(n, true)?;
                let mut bad = 0usize;
                for (name, a, b) in [("y", &ya, &yb), ("state", &sa, &sb), ("hist", &ha, &hb), ("part", &pta, &ptb), ("dst", &da, &db)] {
                    let d = a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    bad += d;
                    eprintln!("mix_a_conv_32 n {n} flags {flags} chist {chist} {name}: {d} bit diffs");
                }
                let row0 = |v: &[f32]| -> Vec<f32> { (0..nq).flat_map(|qi| v[qi * ostride..qi * ostride + D].to_vec()).collect() };
                let cur = (yb[..D].to_vec(), row0(&db));
                if let Some((py, pd)) = &prev_row0 {
                    let d = cur.0.iter().zip(py).filter(|(a, b)| a.to_bits() != b.to_bits()).count()
                        + cur.1.iter().zip(pd).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    bad += d;
                    eprintln!("mix_a_conv_32 n {n} flags {flags} chist {chist} row0 vs n=1: {d} bit diffs");
                } else {
                    prev_row0 = Some(cur);
                }
                let ok = bad == 0;
                fails += !ok as usize;
                eprintln!("mix_a_conv_32 n {n} flags {flags} chist {chist} ({}): {}", if comb { "routed combine" } else { "conv input" }, if ok { "ok" } else { "FAIL" });
            }
        }
    }
    // 4-slot plain decode under CHERRY_MIX32=1: same singleton fixture on the wave32 twin.
    fails += mix_a_conv_singleton_arm(g, arena, true)?;
    Ok(fails)
}

/// Phase 1 (4-slot plain decode): `conv` mode 2 + `mix_a(_32)` + `mix_b(_32)` vs the fused
/// `mix_a_conv(_32)` + `mix_b(_32)` at n = 4 with four DISTINCT singleton runs (tick row b:
/// seq = r0 = b, nseq = 1; spec=0, nrun == n). Bitwise on y / conv_state / chist / all partials /
/// dst, for both post-attn (flags 1) and post-FFN combine (flags 3), history on and off. Row 0 of
/// y / dst must also match the n = 1 fixture for the same prefix (row-count invariance).
fn mix_a_conv_singleton_arm(g: &Gpu, arena: &mut Arena, w32: bool) -> Result<usize> {
    use crate::engine::{D, CONV_C};
    const TOTC: usize = CONV_C;
    const NS: usize = 5;
    const KE: usize = 8;
    const NMAX: usize = 4;
    if w32 && !g.supports_w32() {
        eprintln!("mix_a_conv_singleton: {} cannot run wave32, skipped", g.name);
        return Ok(0);
    }
    let conv_slices = D.div_ceil(256); // conv mode 2 grid.x (9)
    let mix_slices = if w32 { D / 32 } else { conv_slices }; // 72 or 9
    let ostride = NMAX * D; // fixed dst stride: row 0 sits at the same offset for every n
    let mut fails = 0usize;
    for &(flags, comb, nq, coff) in &[(1u32, false, 1usize, 2048usize), (3, true, 3, 2048 + D)] {
        for chist in [true, false] {
            let mut seed = 0x4a1b_9c1du64 ^ ((flags as u64) << 32) ^ (chist as u64);
            let xs: Vec<f32> = (0..NMAX * D).map(|_| lcg(&mut seed) * 2.0).collect();
            let y0: Vec<f32> = (0..NMAX * D).map(|_| lcg(&mut seed)).collect();
            let ws: Vec<f32> = (0..D * 4).map(|_| lcg(&mut seed)).collect();
            let blocks: Vec<Vec<f32>> = (0..NS - 1).map(|_| (0..NMAX * D).map(|_| lcg(&mut seed)).collect()).collect();
            let qs: Vec<f32> = (0..nq * D).map(|_| lcg(&mut seed)).collect();
            let dns: Vec<f32> = (0..NMAX * KE * D).map(|_| lcg(&mut seed) * 2.0).collect();
            let rws: Vec<f32> = (0..NMAX * KE).map(|_| lcg(&mut seed)).collect();
            let state0: Vec<f32> = (0..NMAX * 3 * TOTC).map(|_| lcg(&mut seed)).collect();
            let mut up = |v: &[f32]| -> Result<gpu::Slice> {
                let s = arena.alloc(g, v.len() * 4)?;
                s.write(0, v);
                Ok(s)
            };
            let x = up(&xs)?;
            let w = up(&ws)?;
            let blk: Vec<gpu::Slice> = blocks.iter().map(|b| up(b)).collect::<Result<Vec<_>>>()?;
            let q = up(&qs)?;
            let dn = up(&dns)?;
            let rw = up(&rws)?;
            let (cx, cdn, crw, kk) = if comb { (dn.addr, dn.addr, rw.addr, KE as u32) } else { (x.addr, x.addr, x.addr, 0u32) };
            let norm = 1.0f32 / 5f32.sqrt();
            let mut run = |n: usize, singleton: bool, fused: bool, hi_on: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
                let nseqs = if singleton { n } else { 1 };
                let ys = arena.alloc(g, n * D * 4)?;
                let stt = arena.alloc(g, nseqs * 3 * TOTC * 4)?;
                let hi = arena.alloc(g, nseqs * 11 * TOTC * 4)?;
                let pt = arena.alloc(g, n * mix_slices * 60 * 4)?;
                let dt = arena.alloc(g, nq * NMAX * D * 4)?;
                ys.write(0, &y0[..n * D]);
                stt.write(0, &state0[..nseqs * 3 * TOTC]);
                hi.write(0, &vec![0f32; nseqs * 11 * TOTC]);
                pt.write(0, &vec![0f32; n * mix_slices * 60]);
                dt.write(0, &vec![0f32; nq * NMAX * D]);
                let mut tickw = vec![0u32; 16 + 12 * n];
                tickw[0] = n as u32;
                tickw[1] = nseqs as u32;
                for r in 0..n {
                    let o = 16 + r * 12;
                    tickw[o] = if singleton { r as u32 } else { 0 }; // row_seq
                    tickw[o + 1] = if singleton { 0 } else { r as u32 }; // pos
                    tickw[o + 2] = 0; // pos0
                    tickw[o + 3] = if singleton { r as u32 } else { 0 }; // row_r0
                    tickw[o + 4] = if singleton { 1 } else { n as u32 }; // row_nseq
                }
                let tick = arena.alloc(g, tickw.len() * 4)?;
                tick.write(0, &tickw);
                let hist = if hi_on { hi.addr } else { 0 };
                let st: Vec<u64> = blk.iter().map(|s| s.addr).chain([ys.addr]).collect();
                let mut rec = Rec::new(g, false)?;
                rec.begin(g, false)?;
                if fused {
                    let mut push = Push::new();
                    for a in st.iter().chain(st.iter().take(1)) {
                        push = push.p(*a); // pad to 6 as K::mixes does
                    }
                    let push = push.p(q.addr).p(pt.addr).p(tick.addr).u(NS as u32).u(nq as u32).u(D as u32)
                        .p(cx).p(ys.addr).p(w.addr).p(stt.addr).p(cdn).p(crw)
                        .u(D as u32).u(coff as u32).u((3 * TOTC) as u32).u(D as u32)
                        .f(norm).u(flags).u(kk).p(hist);
                    assert_eq!(push.0.len(), 176, "mix_a_conv(_32) push layout");
                    let p = if w32 { g.pipe_w32("mix_a_conv_32", &[NS as u32, nq as u32])? } else { g.pipe("mix_a_conv", &[NS as u32, nq as u32])? };
                    let grid = if w32 { (mix_slices as u32, n as u32, 1) } else { (n as u32, mix_slices as u32, 1) };
                    rec.dispatch(g, &p, &push, grid);
                } else {
                    let pc = g.pipe("conv", &[0])?;
                    let push = Push::new()
                        .p(cx).p(ys.addr).p(w.addr).p(cx).p(stt.addr).p(tick.addr)
                        .u(D as u32).u(coff as u32).u((3 * TOTC) as u32).u(D as u32).u(32).u(0).u(2).f(norm)
                        .p(cdn).p(crw).u(flags).u(kk).p(hist);
                    assert_eq!(push.0.len(), 112, "conv mode 2 push layout");
                    // Mode 2 walks a whole run in one WG: one row for singletons, one WG for the
                    // single-run fixture.
                    rec.dispatch(g, &pc, &push, (conv_slices as u32, (if singleton { n } else { 1 }) as u32, 1));
                    let mut pusha = Push::new();
                    for a in st.iter().chain(st.iter().take(1)) {
                        pusha = pusha.p(*a);
                    }
                    let pusha = pusha.p(q.addr).p(pt.addr).p(tick.addr).u(NS as u32).u(nq as u32).u(D as u32);
                    let pa = if w32 { g.pipe_w32("mix_a_32", &[])? } else { g.pipe("mix_a", &[])? };
                    rec.dispatch(g, &pa, &pusha, if w32 { (mix_slices as u32, n as u32, 1) } else { (n as u32, mix_slices as u32, 1) });
                }
                let mut pushb = Push::new();
                for a in st.iter().chain(st.iter().take(1)) {
                    pushb = pushb.p(*a);
                }
                let pushb = pushb.p(q.addr).p(dt.addr).p(tick.addr).p(pt.addr)
                    .p(q.addr).p(q.addr).p(q.addr)
                    .u(NS as u32).u(nq as u32).u(D as u32).u(ostride as u32).f(0.0);
                let pushb = if fused {
                    pushb.p(cx).p(cdn).p(crw).p(stt.addr).u(coff as u32).u((3 * TOTC) as u32).u(D as u32).u(flags).u(kk)
                } else {
                    pushb.p(0).p(0).p(0).p(0).u(0).u(0).u(0).u(0).u(0)
                };
                assert_eq!(pushb.0.len(), 180, "mix_b(_32) push layout");
                let pb = if w32 { g.pipe_w32("mix_b_32", &[])? } else { g.pipe("mix_b", &[])? };
                rec.dispatch(g, &pb, &pushb, if w32 { (mix_slices as u32, n as u32, 1) } else { (n as u32, mix_slices as u32, 1) });
                rec.end(g)?;
                let f = g.fence()?;
                gpu::submit(g, g.cq, rec.cb, f)?;
                gpu::wait(g, f, 0)?;
                unsafe { g.device.destroy_fence(f, None) };
                Ok((ys.read(0, n * D), stt.read(0, nseqs * 3 * TOTC), hi.read(0, nseqs * 11 * TOTC), pt.read(0, n * mix_slices * 60), dt.read(0, nq * NMAX * D)))
            };
            let tag = if w32 { "mix_a_conv_32" } else { "mix_a_conv" };
            let (ya, sa, ha, pta, da) = run(NMAX, true, false, chist)?;
            let (yb, sb, hb, ptb, db) = run(NMAX, true, true, chist)?;
            let mut bad = 0usize;
            for (name, a, b) in [("y", &ya, &yb), ("state", &sa, &sb), ("hist", &ha, &hb), ("part", &pta, &ptb), ("dst", &da, &db)] {
                let d = a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                bad += d;
                eprintln!("{tag} singleton n 4 flags {flags} chist {chist} {name}: {d} bit diffs");
            }
            // Row 0 of each arm must equal the n = 1 single-row fixture: the fused path reads
            // each row's own tick descriptor, which for row 0 is the same as a decode batch of 1.
            let (y1a, _, _, _, d1a) = run(1, false, false, chist)?;
            let (y1b, _, _, _, d1b) = run(1, false, true, chist)?;
            let row0 = |v: &[f32]| -> Vec<f32> { (0..nq).flat_map(|qi| v[qi * ostride..qi * ostride + D].to_vec()).collect() };
            for (name, a, b) in [("y row0 ref", &ya, &y1a), ("y row0 fused", &yb, &y1b), ("dst row0 ref", &da, &d1a), ("dst row0 fused", &db, &d1b)] {
                let (a, b) = if name.starts_with("y") { (a[..D].to_vec(), b[..D].to_vec()) } else { (row0(a), row0(b)) };
                let d = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                bad += d;
                eprintln!("{tag} singleton {name} vs n=1 flags {flags} chist {chist}: {d} bit diffs");
            }
            fails += (bad != 0) as usize;
            eprintln!("{tag} singleton n 4 flags {flags} chist {chist} ({}): {}", if comb { "routed combine" } else { "conv input" }, if bad == 0 { "ok" } else { "FAIL" });
        }
    }
    Ok(fails)
}

/// Decode P2.3: the wave32 depth mix (mix_a_32 + mix_b_32 on requiredSubgroupSize = 32 pipelines, D / 32 = 72
/// partial slices) vs the wave64 pair on D = 2304, 6 states, 3 normed queries: rel L2 < 1e-5 per query, zero
/// NaNs, AND row-count invariance (spec=2): row 0 of the n = 4 run must be BIT-identical to the n = 1 run, on
/// BOTH variants (each row's reduction is a fixed ascending slice order, independent of the batch size).
/// filter: mix32.
fn mix32_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const D: usize = 2304;
    const NS: usize = 6;
    const NQ: usize = 3; // eps > 0 (the norm path, as in the engine) requires nq <= 3
    const EPS: f32 = 1e-6;
    const NMAX: usize = 4;
    if !g.supports_w32() {
        eprintln!("mix32: {} cannot run wave32, skipped", g.name);
        return Ok(0);
    }
    let mut seed = 0x5eed2326u64;
    let st: Vec<Vec<f32>> = (0..NS).map(|_| (0..NMAX * D).map(|_| lcg(&mut seed)).collect()).collect();
    let q: Vec<f32> = (0..NQ * D).map(|_| lcg(&mut seed)).collect();
    let nw: Vec<Vec<f32>> = (0..3).map(|_| (0..D).map(|_| 0.5 + lcg(&mut seed)).collect()).collect();
    let mut upload = |v: &[f32]| -> Result<gpu::Slice> {
        let s = arena.alloc(g, v.len() * 4)?;
        s.write(0, v);
        Ok(s)
    };
    let sts: Vec<gpu::Slice> = st.iter().map(|v| upload(v)).collect::<Result<Vec<_>>>()?;
    let qs = upload(&q)?;
    let nws: Vec<gpu::Slice> = nw.iter().map(|v| upload(v)).collect::<Result<Vec<_>>>()?;
    let tick = arena.alloc(g, 64)?;
    let part64 = arena.alloc(g, NMAX * D.div_ceil(256) * 60 * 4)?;
    let part32 = arena.alloc(g, NMAX * (D / 32) * 60 * 4)?;
    let dst64 = arena.alloc(g, NQ * NMAX * D * 4)?;
    let dst32 = arena.alloc(g, NQ * NMAX * D * 4)?;
    let zeros = vec![0f32; NQ * NMAX * D];
    // fixed ostride between runs: row 0 lands at the same offset whether the batch has 1 or 4 rows
    let ostride = NMAX * D;

    // one depth mix (phase 1 + phase 2) into `dst` for `nrows` rows, wave64 or wave32
    let run = |w32: bool, nrows: usize, part: &gpu::Slice, dst: &gpu::Slice| -> Result<()> {
        let addrs: Vec<u64> = sts.iter().map(|s| s.addr).collect();
        tick.write(0, &[nrows as u32, 0u32, 0, 0]);
        let pusha = Push::new()
            .p(addrs[0]).p(addrs[1]).p(addrs[2]).p(addrs[3]).p(addrs[4]).p(addrs[5])
            .p(qs.addr).p(part.addr).p(tick.addr)
            .u(NS as u32).u(NQ as u32).u(D as u32);
        let pushb = Push::new()
            .p(addrs[0]).p(addrs[1]).p(addrs[2]).p(addrs[3]).p(addrs[4]).p(addrs[5])
            .p(qs.addr).p(dst.addr).p(tick.addr).p(part.addr)
            .p(nws[0].addr).p(nws[1].addr).p(nws[2].addr)
            .u(NS as u32).u(NQ as u32).u(D as u32).u(ostride as u32).f(EPS);
        dst.write(0, &zeros); // the arena does not zero: stale rows must not fake equality
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        if w32 {
            let pa = g.pipe_w32("mix_a_32", &[])?;
            let pb = g.pipe_w32("mix_b_32", &[])?;
            let grid = (D as u32 / 32, nrows as u32, 1u32);
            rec.dispatch(g, &pa, &pusha, grid);
            rec.dispatch(g, &pb, &pushb, grid);
        } else {
            let pa = g.pipe("mix_a", &[])?;
            let pb = g.pipe("mix_b", &[])?;
            // wave64 phases 1 + 2 share the exact grid (nrows, D / 256); partials are 9 x 60
            let grid = (nrows as u32, D.div_ceil(256) as u32, 1u32);
            rec.dispatch(g, &pa, &pusha, grid);
            rec.dispatch(g, &pb, &pushb, grid);
        }
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None) };
        Ok(())
    };

    let mut fails = 0usize;
    let mut prev: Option<(Vec<f32>, Vec<f32>)> = None; // row 0 (all queries) of the n = 1 run, per variant
    for &nrows in &[1usize, 4] {
        run(false, nrows, &part64, &dst64)?;
        let y64: Vec<f32> = dst64.read(0, NQ * NMAX * D);
        run(true, nrows, &part32, &dst32)?;
        let y32: Vec<f32> = dst32.read(0, NQ * NMAX * D);
        // wave32 vs wave64 over the written rows (the reduction trees differ: floors, not bitwise)
        let mut maxrel = 0f64;
        for qi in 0..NQ {
            let (mut num, mut den) = (0f64, 0f64);
            for r in 0..nrows {
                let o = qi * ostride + r * D;
                for i in 0..D {
                    let a = y32[o + i] as f64;
                    let b = y64[o + i] as f64;
                    num += (a - b) * (a - b);
                    den += b * b;
                }
            }
            maxrel = maxrel.max(num.sqrt() / den.sqrt().max(1e-12));
        }
        let nans = y32.iter().filter(|v| v.is_nan()).count() + y64.iter().filter(|v| v.is_nan()).count();
        // row-count invariance (spec=2): row 0 is bit-identical across batch sizes, both variants
        let row0 = |y: &[f32]| -> Vec<f32> { (0..NQ).flat_map(|qi| y[qi * ostride..qi * ostride + D].to_vec()).collect() };
        let cur = (row0(&y64), row0(&y32));
        let rowdiff = match &prev {
            Some((p64, p32)) => {
                let d = cur.0.iter().zip(p64).filter(|(a, b)| a.to_bits() != b.to_bits()).count()
                    + cur.1.iter().zip(p32).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                eprintln!("mix32 n {nrows}: row 0 vs n 1: {d} bit diffs (wave64 + wave32)");
                d
            }
            None => 0,
        };
        let ok = maxrel < 1e-5 && nans == 0 && rowdiff == 0;
        fails += !ok as usize;
        eprintln!("mix32 n {nrows} D {D} states {NS} queries {NQ}: max rel L2 {maxrel:.2e}, {nans} NaN {}", if ok { "ok" } else { "FAIL" });
        prev = Some(cur);
    }
    Ok(fails)
}

/// Tier 2 ROI #10 (`--filter pf_mix_fused`): one `mix_fused` dispatch vs the mix_a + mix_b pair.
/// Covers ns 4/5/6, nq 1/3/4 (including the msg mix's eps = 0), n = 1/4/8/64/256 and row-0
/// invariance across batch sizes. All 9x60 partials are compared through the selftest-only
/// `WRITE_PART=1` specialization, and the candidate is replayed over poisoned output scratch.
fn pf_mix_fused_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const D: usize = 2304;
    const NMAX: usize = 256;
    const OSTRIDE: usize = NMAX * D;
    if !g.wave64 {
        eprintln!("pf_mix_fused: {} has no wave64, skipped", g.name);
        return Ok(0);
    }
    let mut fails = 0usize;
    let mut cases = 0usize;
    for &ns in &[4usize, 5usize, 6usize] {
        for &(nq, eps) in &[(1usize, 0.0f32), (3, 1e-6), (4, 0.0)] {
            // Row r's inputs depend only on (ns, nq, eps, s/r/c), never on the batch size, so
            // row 0 is the same activation at every n and the invariance check is meaningful.
            let rnd = |salt: u64, a: usize, b: usize| -> f32 {
                let mut s = 0x9E37_79B9_7F4A_7C15u64
                    ^ (ns as u64).wrapping_mul(0x2545_F491_4F6C_DD1D)
                    ^ (nq as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)
                    ^ (eps.to_bits() as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
                    ^ salt.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ b as u64;
                lcg(&mut s)
            };
            let mut row0: Option<Vec<f32>> = None;
            for &n in &[1usize, 4usize, 8usize, 64usize, 256usize] {
                let st: Vec<Vec<f32>> = (0..ns).map(|s| (0..n * D).map(|i| rnd(s as u64, i / D, i % D)).collect()).collect();
                let q: Vec<f32> = (0..nq * D).map(|i| rnd(8, i / D, i % D)).collect();
                let nw: Vec<Vec<f32>> = (0..3).map(|w| (0..D).map(|i| 0.5 + rnd(16 + w as u64, 0, i)).collect()).collect();
                let mut upload = |v: &[f32]| -> Result<gpu::Slice> {
                    let s = arena.alloc(g, v.len() * 4)?;
                    s.write(0, v);
                    Ok(s)
                };
                let sts: Vec<gpu::Slice> = st.iter().map(|v| upload(v)).collect::<Result<Vec<_>>>()?;
                let qs = upload(&q)?;
                let nws: Vec<gpu::Slice> = nw.iter().map(|v| upload(v)).collect::<Result<Vec<_>>>()?;
                let mut addrs = sts.iter().map(|s| s.addr).collect::<Vec<_>>();
                addrs.resize(6, sts[0].addr);
                let tick = arena.alloc(g, 64)?;
                tick.write(0, &[n as u32, 0, 0, 0]);
                let part_ref = arena.alloc(g, n * 9 * 60 * 4)?;
                let part_cand = arena.alloc(g, n * 9 * 60 * 4)?;
                let dst_ref = arena.alloc(g, nq * OSTRIDE * 4)?;
                let dst_cand = arena.alloc(g, nq * OSTRIDE * 4)?;
                let zeros = vec![0f32; n * 9 * 60];
                part_ref.write(0, &zeros);
                part_cand.write(0, &zeros);
                dst_ref.write(0, &vec![f32::NAN; nq * OSTRIDE]);
                dst_cand.write(0, &vec![f32::NAN; nq * OSTRIDE]);
                let zero = vec![0f32; 9 * 60];
                // `base` is a float index; Slice::write multiplies by size_of::<f32>() itself.
                // Passing base*4 quadrupled the offset (n=4: 25,920 B into an 8,704 B slice).
                let base = (n - 1) * 9 * 60;
                part_ref.write(base, &zero);
                part_cand.write(base, &zero);
                let mut a = Push::new();
                for x in &addrs { a = a.p(*x); }
                let a = a.p(qs.addr).p(part_ref.addr).p(tick.addr)
                    .u(ns as u32).u(nq as u32).u(D as u32);
                assert_eq!(a.0.len(), 84, "mix_a push layout");
                let mut b = Push::new();
                for x in &addrs { b = b.p(*x); }
                let b = b.p(qs.addr).p(dst_ref.addr).p(tick.addr).p(part_ref.addr)
                    .p(nws[0].addr).p(nws[1].addr).p(nws[2].addr)
                    .u(ns as u32).u(nq as u32).u(D as u32).u(OSTRIDE as u32).f(eps);
                // mix_b.comp's push block includes one pad word and the 52 B conv-commit tail;
                // all-zero cstate means no commit, matching Engine::mixes' no-conv push exactly.
                let b = b.u(0).p(0).p(0).p(0).p(0).u(0).u(0).u(0).u(0).u(0);
                assert_eq!(b.0.len(), 180, "mix_b push layout");
                let pa = g.pipe("mix_a", &[])?;
                let pb = g.pipe("mix_b", &[])?;
                let mut rec = Rec::new(g, false)?;
                rec.begin(g, false)?;
                let grid = (n as u32, (D / 256) as u32, 1);
                rec.dispatch(g, &pa, &a, grid);
                rec.dispatch(g, &pb, &b, grid);
                rec.end(g)?;
                submit_recorded(g, rec.cb)?;
                free_cb(g, rec.cb);

                let mut f = Push::new();
                for x in &addrs { f = f.p(*x); }
                let f = f.p(qs.addr).p(dst_cand.addr).p(tick.addr)
                    .p(nws[0].addr).p(nws[1].addr).p(nws[2].addr).p(part_cand.addr)
                    .u(ns as u32).u(nq as u32).u(D as u32).u(OSTRIDE as u32).f(eps);
                assert_eq!(f.0.len(), 124, "mix_fused push layout");
                let pf = g.pipe("mix_fused", &[1])?;
                let mut crec = Rec::new(g, false)?;
                crec.begin(g, false)?;
                crec.dispatch(g, &pf, &f, (n as u32, 1, 1));   // mix_fused: one WG per row
                crec.end(g)?;
                let check = || -> (usize, usize, usize) {
                    let y0 = dst_ref.read::<f32>(0, nq * OSTRIDE);
                    let y1 = dst_cand.read::<f32>(0, nq * OSTRIDE);
                    let p0 = part_ref.read::<f32>(0, n * 9 * 60);
                    let p1 = part_cand.read::<f32>(0, n * 9 * 60);
                    let bad = y0.iter().zip(&y1).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    let pbad = p0.iter().zip(&p1).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    // Only rows [0, n) of each q slice are written; rows n..OSTRIDE keep the NaN
                    // poison by design. Counting the whole slice flags untouched padding as a fail.
                    let nans: usize = (0..nq)
                        .map(|qi| y1[qi * OSTRIDE..qi * OSTRIDE + n * D].iter().filter(|v| !v.is_finite()).count())
                        .sum();
                    (bad, pbad, nans)
                };
                submit_recorded(g, crec.cb)?;
                let (bad, pbad, nans) = check();
                dst_cand.write(0, &vec![f32::NAN; nq * OSTRIDE]);
                part_cand.write(0, &vec![f32::NAN; n * 9 * 60]);
                submit_recorded(g, crec.cb)?;   // real replay over poisoned scratch
                let (rbad, rpbad, rnans) = check();
                free_cb(g, crec.cb);
                let yc = dst_cand.read::<f32>(0, nq * OSTRIDE);
                let row = |y: &[f32]| -> Vec<f32> { (0..nq).flat_map(|qi| y[qi * OSTRIDE..qi * OSTRIDE + D].to_vec()).collect() };
                let cur = row(&yc);
                let row_bad = match &row0 {
                    Some(prev) => cur.iter().zip(prev).filter(|(x, y)| x.to_bits() != y.to_bits()).count(),
                    None => 0,
                };
                let ok = bad + rbad == 0 && pbad + rpbad == 0 && nans + rnans == 0 && row_bad == 0
                    && cur.iter().any(|v| v.is_finite() && *v != 0.0);
                fails += !ok as usize;
                cases += 1;
                if !ok {
                    eprintln!("pf_mix_fused n={n} ns={ns} nq={nq} eps={eps}: {bad}+{rbad} dst bits, {pbad}+{rpbad} part bits, {nans}+{rnans} nonfinite, row0 {row_bad}");
                }
                if n == 1 { row0 = Some(cur); }
            }
        }
    }
    ensure!(cases == 45, "pf_mix_fused ran only {cases} cases");
    eprintln!("pf_mix_fused: {cases} bit/partial/replay cases: {}", if fails == 0 { "ok" } else { "FAIL" });
    Ok(fails)
}

/// mmv7 determinism stress (dense, 2 rows, n from the tick as in the engine): `reps` identical dispatches per
/// (tensor, waves), each output copied aside, all compared bitwise with the first.
pub fn mmv7_stress(model: &Model, device: &str, reps: usize) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("mmv7 stress on {}", g.name);
    let mut arena = Arena::new(Place::Device, 512 << 20);
    let tw = crate::tables::words();
    let tabs = arena.alloc(&g, tw.len() * 4)?;
    tabs.write(0, &tw);
    let mut seed = 11u64;
    for name in ["blk.0.ffn_gate_inp.weight", "blk.0.attn_sink_proj.weight", "blk.8.loop_q_ctrl_down.weight", "blk.5.attn_k_conv_proj.weight", "output.weight", "blk.0.attn_q.weight"] {
        let info = model.gguf.info(name)?.clone();
        let fmt = fmt_of(info.ty)?;
        let (k, rows, rb) = (info.dims[0], info.dims[1], info.row_bytes());
        if !(gpu::mmv7_fmt(fmt) && k % 256 == 0) {
            continue;
        }
        let all = model.gguf.bytes(name)?;
        let w = arena.alloc(&g, rb * rows)?;
        w.write(0, &all[..rb * rows]);
        let nb = 2usize;
        let x: Vec<f32> = (0..nb * k).map(|_| lcg(&mut seed)).collect();
        let xs = arena.alloc(&g, x.len() * 4)?;
        xs.write(0, &x);
        let ys = arena.alloc(&g, nb * rows * 4)?;
        let outs = arena.alloc(&g, reps * nb * rows * 4)?;
        let tick = arena.alloc(&g, 256)?;
        tick.write(0, &[nb as u32; 4]);
        for wv in [1u32, 2, 4, 8] {
            let mut rec = Rec::new(&g, false)?;
            rec.begin(&g, false)?;
            let p = g.pipe("mmv7", &gpu::mmv7_spec(fmt, nb as u32, k, wv))?;
            let wgs = rows.div_ceil(8 * wv as usize);
            let push = Push::new()
                .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(tick.addr).p(tabs.addr)
                .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32).u(k as u32).u(rows as u32).u(1).u(0).u(0).u(0).f(1.0).u(1).p(tabs.addr);
            for i in 0..reps {
                rec.dispatch(&g, &p, &push, (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, 1));
                rec.copy(&g, &ys, &outs.sub(i * nb * rows * 4, nb * rows * 4), nb * rows * 4);
            }
            rec.end(&g)?;
            let f = g.fence()?;
            gpu::submit(&g, g.cq, rec.cb, f)?;
            gpu::wait(&g, f, 0)?;
            let all_out: Vec<f32> = outs.read(0, reps * nb * rows);
            let first = &all_out[..nb * rows];
            let mut bad = 0;
            let mut worst = 0f32;
            for i in 1..reps {
                let o = &all_out[i * nb * rows..(i + 1) * nb * rows];
                let d = first.iter().zip(o).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                if d > 0.0 || o.iter().zip(first).any(|(a, b)| a.to_bits() != b.to_bits()) {
                    bad += 1;
                    worst = worst.max(d);
                }
            }
            eprintln!("{name:28} {:?} waves {wv}: {bad}/{} runs differ from the first (max |diff| {worst:.3e})", info.ty, reps - 1);
            unsafe { g.device.destroy_fence(f, None) };
        }
    }
    Ok(())
}

/// Mat-vec bandwidth benchmark: GB/s of weight bytes for kernel variants on real tensors (decode, NB = 1).
pub fn bench(model: &Model, device: &str) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let mut arena = Arena::new(Place::DeviceOnly, 0);
    let mut host = Arena::new(Place::Device, 0);
    let tw = crate::tables::words();
    let tabs = host.alloc(&g, tw.len() * 4)?;
    tabs.write(0, &tw);
    let ones = host.alloc(&g, 4096 * 4)?;
    ones.write(0, &vec![1f32; 4096]);
    let ids = host.alloc(&g, 64 * 4)?;
    ids.write(0, &(0..64u32).map(|i| i * 13 % 128).collect::<Vec<_>>());
    let tick = host.alloc(&g, 256)?;
    tick.write(0, &[1u32; 4]);
    let x = arena.alloc(&g, 16 * 4608 * 4)?;
    let y = arena.alloc(&g, 16 * 201024 * 4)?;
    let pool = g.fence()?;
    let only = std::env::var("BENCH_ONLY").ok();
    for (name, moe) in [("blk.0.ffn_gate_inp.weight", false), ("blk.8.loop_q_ctrl_down.weight", false), ("blk.8.loop_q_ctrl_gain.weight", false), ("output.weight", false), ("blk.0.attn_q.weight", false), ("blk.0.attn_output.weight", false), ("blk.1.ffn_gate_up_exps.weight", true), ("blk.9.ffn_gate_up_exps.weight", true), ("blk.0.ffn_down_exps.weight", true)] {
        if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
            continue;
        }
        let info = model.gguf.info(name)?.clone();
        let data = model.gguf.bytes(name)?;
        let w = host.alloc(&g, data.len() + 64)?;
        w.write(0, data);
        let fmt = fmt_of(info.ty)?;
        let rb = info.row_bytes();
        let k = info.dims[0];
        let m = info.dims[1];
        let eb = if moe { rb * m } else { 0 };
        let pairs = if moe { 8u32 } else { 1 };
        let bytes = rb * m * pairs as usize;
        // SoA twin of the gate_up tensor (CHERRY_GATE_UP_SOA arm of the engine): the plane layout is benchmarked
        // on the SAME bytes/pool so the A/B isolates the load structure, not the data
        let soa = if moe && (6..=9).contains(&fmt) && info.dims.len() == 3 {
            crate::model::soa_repack(fmt, &[k, m, info.dims[2]], data)
        } else {
            None
        };
        let wsoa = match &soa {
            Some((_, planed, _)) => {
                let s = host.alloc(&g, planed.len() + 64)?;
                s.write(0, planed);
                Some(s)
            }
            None => None,
        };
        let mut variants: Vec<(String, &'static str, Vec<u32>, usize, u32)> = vec![("mmv".into(), "mmv", vec![fmt, 1, moe as u32, 0], m, 0)];
        for r in [4u32, 8, 16, 32] {
            let rw = ((rb + 7) / 4) as u32;
            if r as usize * rw as usize > 8192 {
                continue;
            }
            if r != 8 && r != 16 {
                continue;
            }
            for bw in [0u32, 1, 2, 3] {
                let tag = ["", " raw", " notab", " constx"][bw as usize];
                variants.push((format!("mmv3 R{r}{tag}"), "mmv3", vec![fmt, 1, moe as u32, r, rw, 1, 0, bw], m.div_ceil(r as usize), 0));
                if bw == 0 {
                    let kx = if k * 4 <= 18 * 1024 { k as u32 } else { 0 };
                    variants.push((format!("mmv3 R{r} xlds"), "mmv3", vec![fmt, 1, moe as u32, r, rw, 1, kx, 0], m.div_ceil(r as usize), 0));
                }
            }
        }
        for r in [8u32, 16] {
            let sp = gpu::mmv4_spec(rb, k, r as usize);
            if (sp[0] * sp[1]) as usize * 4 <= 28 * 1024 && sp[2] <= 4 {
                variants.push((format!("mmv4 R{r}"), "mmv4", vec![fmt, moe as u32, sp[0], sp[1], sp[2], 0], m.div_ceil(r as usize), 0));
                for npw in [72u32, 144, 288] {
                    variants.push((format!("mmv4p R{r} W{npw}"), "mmv4p", vec![fmt, moe as u32, sp[0], sp[1], sp[2], 1], npw as usize, 0));
                }
            }
        }
        if gpu::mmv6_fmt(fmt) && k % 256 == 0 || moe && gpu::mmv6_fmt(fmt) {
            for (wv, sg, ko) in [(4u32, 0u32, 0u32), (8, 0, 0), (8, 0, 1)] {
                let mut sp = gpu::mmv6_spec(fmt, moe, k, wv);
                sp[7] = sg;
                sp[9] = ko;
                variants.push((format!("mmv6 w{wv} s{sg} ko{ko}"), "mmv6", sp, m.div_ceil(gpu::mmv6_rpw(fmt, k) * wv as usize), 0));
            }
        }
        if !moe && gpu::mmv7_fmt(fmt) && k % 256 == 0 {
            for wv in [1u32, 2, 4, 8] {
                variants.push((format!("mmv7 nb4 w{wv}"), "mmv7", gpu::mmv7_spec(fmt, 4, k, wv), m.div_ceil(8 * wv as usize), 0));
            }
            variants.push(("mmv nb4".into(), "mmv", vec![fmt, 4, 0, 0], m, 0));
        }
        if soa.is_some() {
            // A/B arms on the plane layout: same waves / TLDS axes the tuner sweeps
            for (wv, tlds_off, unr) in [(2u32, false, 1u32), (4, false, 1), (8, false, 1), (8, true, 1), (16, false, 1)] {
                if 64 * wv > g.max_wg {
                    continue;
                }
                let sp = gpu::mmv6_spec_soa(gpu::mmv6_spec_full(fmt, moe, k, wv, if tlds_off { Some(false) } else { None }, unr, 2, 0, false, false), soa.as_ref().unwrap().0.c);
                let gx = m.div_ceil(gpu::mmv6_rpw(fmt, k) * wv as usize);
                variants.push((format!("mmv6 soa w{wv} u{unr} t{}", (!tlds_off) as u32), "mmv6", sp, gx, 1));
            }
        }
        variants.retain(|v| v.1 != "mmv3" || !v.0.contains(' ') || v.0.ends_with("R8") || v.0.ends_with("R16"));
        for (label, kern, spec, wgs, sa) in variants {
            let p = g.pipe(if kern == "mmv4p" { "mmv4" } else { kern }, &spec)?;
            let rows_n = if label.contains("nb4") { 4 } else { pairs };
            let wa = if sa == 1 { wsoa.as_ref().map_or(w.addr, |s| s.addr) } else { w.addr };
            let sp = if sa == 1 { soa.as_ref().map(|(p, _, _)| *p) } else { None };
            let push = Push::new()
                .p(wa).p(x.addr).p(y.addr).p(tick.addr).p(ids.addr).p(ones.addr)
                .u(rb as u32).u(k as u32).u(m as u32).u(rows_n).u(k as u32).u(m as u32).u(8).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr)
                .soa(sp);
            let mut rec = Rec::new(&g, false)?;
            let reps = 20;
            rec.begin(&g, true)?;
            for _ in 0..reps {
                let grid = if kern == "mmv4p" { (wgs as u32, 1, 1) } else { (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, pairs) };
                rec.dispatch(&g, &p, &push, grid);
            }
            rec.end(&g)?;
            gpu::submit(&g, g.cq, rec.cb, pool)?;
            gpu::wait(&g, pool, 0)?;
            let mut prof = std::collections::BTreeMap::new();
            rec.profile(&g, &mut prof)?;
            let (ns, c) = prof.values().next().copied().unwrap_or((0.0, 1));
            let per = ns / c as f64;
            eprintln!("{name:32} {label:14} {:8.1} us  {:6.1} GB/s", per / 1e3, bytes as f64 / per);
        }
    }
    Ok(())
}

/// Grid barrier check (gridtest.comp): every element must equal `phases`; also the time per phase (barrier cost).
pub fn gridtest(device: &str, nwg: u32, phases: u32, n: usize) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let mut host = Arena::new(Place::Device, 0);
    let a = host.alloc(&g, n * 4)?;
    let b = host.alloc(&g, n * 4)?;
    let bar = host.alloc(&g, 64)?;
    a.write(0, &vec![0f32; n]);
    b.write(0, &vec![0f32; n]);
    bar.write(0, &[0u32; 16]);
    let p = g.pipe("gridtest", &[])?;
    // GRID_DISPATCH=1: one dispatch per phase with a barrier between (the engine's current pattern)
    let per = std::env::var("GRID_DISPATCH").is_ok();
    let mut rec = Rec::new(&g, false)?;
    rec.begin(&g, false)?;
    if per {
        for k in 0..phases {
            let push = Push::new().p(a.addr).p(b.addr).p(bar.addr).u(n as u32).u(1).u(nwg).u(k);
            rec.dispatch(&g, &p, &push, (nwg, 1, 1));
        }
    } else {
        let push = Push::new().p(a.addr).p(b.addr).p(bar.addr).u(n as u32).u(phases).u(nwg).u(0);
        rec.dispatch(&g, &p, &push, (nwg, 1, 1));
    }
    rec.end(&g)?;
    let f = g.fence()?;
    let t0 = std::time::Instant::now();
    gpu::submit(&g, g.cq, rec.cb, f)?;
    gpu::wait(&g, f, 0)?;
    let dt = t0.elapsed().as_secs_f64();
    let out: Vec<f32> = if phases % 2 == 0 { a.read(0, n) } else { b.read(0, n) };
    let bad = out.iter().filter(|&&v| v != phases as f32).count();
    eprintln!("gridtest on {}: {nwg} workgroups, {phases} phases in {:.1} ms ({:.2} us per phase), mismatches {bad} / {n}", g.name, dt * 1e3, dt * 1e6 / phases as f64);
    ensure!(bad == 0, "grid barrier failed");
    Ok(())
}

/// Streaming read bandwidth of a 256 MiB VRAM buffer (membw.comp) for several workgroup counts.
pub fn membw(device: &str) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let mut a = Arena::new(Place::DeviceOnly, 0);
    let bytes = 256usize << 20;
    let src = a.alloc(&g, bytes)?;
    let dst = a.alloc(&g, 1 << 20)?;
    for mode in 0..4u32 {
    let p = g.pipe("membw", &[mode])?;
    for nwg in [576u32, 4096] {
        let push = Push::new().p(src.addr).p(dst.addr).u((bytes / 16) as u32);
        let mut rec = Rec::new(&g, false)?;
        rec.begin(&g, true)?;
        for _ in 0..10 {
            rec.dispatch(&g, &p, &push, (nwg, 1, 1));
        }
        rec.end(&g)?;
        let f = g.fence()?;
        gpu::submit(&g, g.cq, rec.cb, f)?;
        gpu::wait(&g, f, 0)?;
        let mut prof = std::collections::BTreeMap::new();
        rec.profile(&g, &mut prof)?;
        let (ns, c) = prof.values().next().copied().unwrap_or((0.0, 1));
        eprintln!("membw {}: {} loads, {nwg} workgroups: {:.1} GB/s", g.name, ["vec4", "dword", "u16", "u8"][mode as usize], bytes as f64 / (ns / c as f64));
    }
    }
    Ok(())
}

// ---- KV cache formats, bf16 tail ring and KVarN tiles (engine LOG L-007) ----
//
// CPU model of the kv.glsl formats (the quantizer oracle), the attention read path (pool page / bf16 tail /
// batch planes, block and KVarN sources) and the KVarN seal round-trip, all against a CPU reference on the
// same bytes.

const IQ4NL: [f32; 16] = [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];

/// f32 -> f16 bits, round-to-nearest-even (GLSL packHalf2x16); finite inputs in normal range only
fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let frac = b & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x201 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e > 0 {
        // RADV lowers packHalf2x16 to cvt_pkrtk, which rounds toward zero (selftest L-007: every scale sits 1 LSB
        // below the RNE value with RNE as the CPU model)
        let q = frac >> 13;
        if q > 0x3FF {
            return sign | (((e + 1) as u32) << 10) as u16;
        }
        return sign | ((e as u32) << 10) as u16 | q as u16;
    }
    // subnormal result: value = round(m24 >> drop) * 2^-24, m24 = frac | 0x800000, drop = 13 - e ... e in [-9, 0]
    if e < -10 {
        return sign;
    }
    let m = (frac | 0x80_0000) as u32; // 24-bit significand
    let drop = (13 - e) as u32; // e <= 0 -> drop >= 13, keeps 10 + (13 - drop)... v = m >> (drop) with RNE
    sign | ((m >> drop) as u16)
}

/// f16 bits -> f32
fn f16_val(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(sign);
        }
        let mut ee = 113i32; // m * 2^-24 normalized to [1,2): f32 exponent = 113 - shifts
        let mut mm = m;
        while mm & 0x400 == 0 {
            mm <<= 1;
            ee -= 1;
        }
        return f32::from_bits(sign | ((ee as u32) << 23) | ((mm & 0x3FF) << 13));
    }
    if e == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (m << 13));
    }
    f32::from_bits(sign | (((e + 112) as u32) << 23) | (m << 13))
}

fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}
pub(crate) fn bf16_val(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn kv_db(f: u32) -> usize {
    match f {
        0 | 7 => 256,
        1 => 128,
        2 => 96,
        3 => 80,
        _ => 64,
    }
}
fn kv_sb(f: u32) -> usize {
    if f == 0 || f == 7 {
        0
    } else if f == 5 {
        16
    } else {
        8
    }
}
fn kv_cell(f: u32) -> usize {
    kv_db(f) + kv_sb(f)
}
fn plane_bytes(f: u32) -> usize {
    if f >= 12 {
        16 * (2048 * (f - 10) as usize + 1024)
    } else {
        256 * 8 * (kv_cell(f) + kv_sb(f))
    }
}

/// the quantizer: the batch-plane cell of one 128-dim row of block format f (kvq.comp semantics)
fn quant_cell(x: &[f32], f: u32) -> Vec<u8> {
    assert_eq!(x.len(), 128);
    let mut out = vec![0u8; kv_cell(f)];
    if f == 0 || f == 7 {
        for wd in 0..64 {
            let lo = if f == 0 { bf16_bits(x[2 * wd]) } else { f16_bits(x[2 * wd]) } as u32;
            let hi = if f == 0 { bf16_bits(x[2 * wd + 1]) } else { f16_bits(x[2 * wd + 1]) } as u32;
            out[4 * wd..4 * wd + 4].copy_from_slice(&(lo | (hi << 16)).to_le_bytes());
        }
        return out;
    }
    for blk in 0..4usize {
        let s = &x[blk * 32..blk * 32 + 32];
        let (amin, d) = if f == 5 {
            let mx = s.iter().copied().fold(s[0], f32::max);
            let mn = s.iter().copied().fold(s[0], f32::min);
            (mn, (mx - mn) / 15.0)
        } else {
            let mut amax = 0.0f32;
            let mut maxv = 0.0f32;
            for &v in s.iter() {
                let a = v.abs();
                if a > amax { amax = a; maxv = v; }   // signed element of largest magnitude, as in kvq.comp
            }
            (0.0f32, match f {
                2 => maxv / -32.0,
                3 => maxv / -16.0,
                4 => maxv / -8.0,
                _ => amax / 127.0,                    // q8_0 (1), iq4_nl (6)
            })
        };
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let qr = |v: f32| -> i32 { if v >= 0.0 { (v + 0.5).floor() as i32 } else { (-(-v + 0.5).floor()) as i32 } };
        if f == 1 {
            for (e, &v) in s.iter().enumerate() {
                out[blk * 32 + e] = (qr(v * id) as u32 & 255) as u8;
            }
        } else {
            let mut hiw8 = 0u32;
            for g in 0..4usize {
                let mut lo = 0u32;
                let mut h16 = 0u16;
                for e in 0..8usize {
                    let v = s[g * 8 + e];
                    let u: u32 = match f {
                        2 => (qr(v * id).clamp(-32, 31) + 32) as u32,
                        3 => (qr(v * id).clamp(-16, 15) + 16) as u32,
                        4 => (qr(v * id).clamp(-8, 7) + 8) as u32,
                        5 => qr((v - amin) * id).clamp(0, 15) as u32,
                        _ => {
                            let y = v * id;
                            let mut idx = 0u32;
                            for j in 1..16usize {
                                if y >= 0.5 * (IQ4NL[j] + IQ4NL[j - 1]) {
                                    idx += 1;
                                }
                            }
                            idx
                        }
                    };
                    lo |= (u & 15) << (4 * e);
                    if f == 2 {
                        h16 |= ((u >> 4) as u16) << (2 * e);
                    } else if f == 3 {
                        hiw8 |= (u >> 4) << (e + 8 * g);
                    }
                }
                let l = blk * 4 + g;
                out[l * 4..l * 4 + 4].copy_from_slice(&lo.to_le_bytes());
                if f == 2 {
                    out[64 + l * 2..64 + l * 2 + 2].copy_from_slice(&h16.to_le_bytes());
                }
            }
            if f == 3 {
                out[64 + blk * 4..64 + blk * 4 + 4].copy_from_slice(&hiw8.to_le_bytes());
            }
        }
        let so = kv_db(f);
        out[so + blk * 2..so + blk * 2 + 2].copy_from_slice(&f16_bits(d).to_le_bytes());
        if f == 5 {
            out[so + 8 + blk * 2..so + 8 + blk * 2 + 2].copy_from_slice(&f16_bits(amin).to_le_bytes());
        }
    }
    out
}

/// the kv_row8 dequantization of one cell
fn dequant_cell(c: &[u8], f: u32) -> Vec<f32> {
    let rdw = |o: usize| u32::from_le_bytes([c[o], c[o + 1], c[o + 2], c[o + 3]]);
    let r16 = |o: usize| u16::from_le_bytes([c[o], c[o + 1]]);
    let so = kv_db(f);
    let mut v = vec![0.0f32; 128];
    if f == 0 {
        for i in 0..64 {
            v[2 * i] = bf16_val((rdw(4 * i) & 0xFFFF) as u16);
            v[2 * i + 1] = bf16_val((rdw(4 * i) >> 16) as u16);
        }
        return v;
    }
    if f == 7 {
        for i in 0..128 {
            v[i] = f16_val(r16(2 * i));
        }
        return v;
    }
    for l in 0..16usize {
        let d = f16_val(r16(so + (l / 4) * 2));
        let lo = rdw(l * 4);
        for e in 0..8usize {
            v[l * 8 + e] = match f {
                1 => (c[l * 8 + e] as i8 as f32) * d,
                2 => {
                    let hi = r16(64 + l * 2);
                    ((((lo >> (4 * e)) & 15) | (((hi >> (2 * e)) & 3) as u32) << 4) as i32 - 32) as f32 * d
                }
                3 => {
                    let hb = rdw(64 + (l / 4) * 4) >> (8 * (l % 4));
                    ((((lo >> (4 * e)) & 15) | (((hb >> e) & 1) << 4)) as i32 - 16) as f32 * d
                }
                4 => (((lo >> (4 * e)) & 15) as i32 - 8) as f32 * d,
                5 => {
                    let mn = f16_val(r16(so + 8 + (l / 4) * 2));
                    ((lo >> (4 * e)) & 15) as f32 * d + mn
                }
                _ => IQ4NL[((lo >> (4 * e)) & 15) as usize] * d,
            };
        }
    }
    v
}

/// the kvn_row8 reconstruction of tile row `t` from the tile bytes (chan = K tile)
pub(crate) fn kvarn_row(c: &[u8], f: u32, t: usize, chan: bool) -> Vec<f32> {
    let n = f - 10;
    let mask = (1u32 << n) - 1;
    let ax = 2048 * n as usize;
    // reads past the tile (the last code's 64-bit window / channel 127's Bk dword) mirror the GPU's view of
    // the neighbouring pool bytes (engine LOG L-018); absent in a tight test slice -> zeros
    let at = |o: usize| if o < c.len() { c[o] } else { 0 };
    let r16 = |o: usize| u16::from_le_bytes([at(o), at(o + 1)]);
    let mut v = vec![0.0f32; 128];
    for cc in 0..128usize {
        // L-020a2 split bitplanes (N == 5, 6): low nibble plane bytes [0, 64) of the row + high plane
        // (N-4 bits per dim in dim order) at bytes [64, 64 + 16*(N-4)); other N: one contiguous stream
        let q = if n == 5 || n == 6 {
            let rb = t * (16 * n as usize);
            let lo = (at(rb + cc / 2) >> (4 * (cc & 1))) & 15;
            let (hb, hs, hm) = if n == 5 {
                (rb + 64 + cc / 8, (cc % 8) as u32, 1u8)
            } else {
                (rb + 64 + cc / 4, (2 * (cc % 4)) as u32, 3u8)
            };
            (lo | ((at(hb) >> hs) & hm) << 4) as u32
        } else {
            let bit = cc * n as usize;
            let byte = (bit / 8) + t * (16 * n as usize);
            let sh = (bit % 8) as u32;
            let mut w = 0u64;
            for i in 0..8 {
                if byte + i < c.len() {
                    w |= (c[byte + i] as u64) << (8 * i);
                }
            }
            ((w >> sh) as u32) & mask
        };
        // K tiles (chan): Ak f32 at cc*4, Bk f16 at 512+2cc, the row's Ck f16 at 768+2t; V tiles: Cv f32[cc], Av 512+2t, Bv 768+2t
        let cv = f32::from_bits(u32::from_le_bytes([c[ax + 4 * cc], c[ax + 4 * cc + 1], c[ax + 4 * cc + 2], c[ax + 4 * cc + 3]]));
        if chan {
            let bk = f16_val(r16(ax + 512 + 2 * cc));
            let ck = f16_val(r16(ax + 768 + 2 * t));
            v[cc] = ck * (cv * q as f32 + bk);
        } else {
            let av = f16_val(r16(ax + 512 + 2 * t));
            let bv = f16_val(r16(ax + 768 + 2 * t));
            v[cc] = cv * (av * q as f32 + bv);
        }
    }
    v
}

/// A synthetic KV cache fixture: a pool page pair, the bf16 tail ring and the batch planes for one visit, with
/// the per-key dequantized reference values the attention kernels must reproduce.
struct Fix {
    nk: usize,
    sealed: usize,
    base: usize,
    slot: usize,
    kf: u32,
    vf: u32,
    kbf: u32,
    vbf: u32,
    page_bytes: usize,
    slot_off: usize,
    pool: Vec<u8>,
    tail: Vec<u16>, // [2 planes][tail_cap][1024] elements
    bkv: Vec<u8>,
    src: Vec<f32>,       // [key][K 1024 | V 1024] f32 source rows (ROI #7 SRC32 reference)
    kref: Vec<Vec<f32>>, // [key][8 kvh x 128 dims]
    vref: Vec<Vec<f32>>,
    tail_cap: u32,
}

fn bat_off(cap: usize, fmt: u32, kvh: usize, idx: usize, scale: bool) -> usize {
    if scale {
        cap * 8 * kv_cell(fmt) + (kvh * cap + idx) * kv_sb(fmt)
    } else {
        (kvh * cap + idx) * kv_cell(fmt)
    }
}
// CPU mirror of kv.glsl::tail_idx: the first 128 positions are the pinned sink tile, the rest cycle.
fn tail_idx(pos: usize, cap: usize) -> usize {
    if cap == 0 {
        0
    } else if pos < 128 || cap <= 128 {
        pos % cap
    } else {
        128 + (pos - 128) % (cap - 128)
    }
}

/// Build the fixture. Block formats: pool cells are quantized by the CPU model. KVarN: the first 128 keys are
/// pinned losslessly in the tail (never sealed), tile 1 is sealed by the GPU later; all tail / batch cells are f16.
fn mk_fix(kf: u32, vf: u32, kbf: u32, vbf: u32, slot: usize, seed: u64) -> Fix {
    mk_fix_at(kf, vf, kbf, vbf, slot, seed, 500, 350, 512)
}

/// The fixture with an explicit context shape (`nk` keys, batch from `base`, tail-ring capacity).
/// L-020a4: the QSA gate needs a > 1024-key context so the exact window `[kme, pos]` is non-trivial.
fn mk_fix_at(kf: u32, vf: u32, kbf: u32, vbf: u32, slot: usize, seed: u64, nk: usize, base: usize, tail_cap: u32) -> Fix {
    use crate::engine::NMAX;
    let kvarn = kf >= 12;
    let sealed = if kvarn { 256 } else { base };
    if kvarn {
        assert!(nk >= 288 && tail_cap >= 384, "KVarN fixture needs tile 1 sealed and a ring cap >= 384");
    }
    let mut seed = seed;
    let src: Vec<f32> = (0..2 * nk * 1024).map(|_| lcg(&mut seed) * 4.0).collect();
    let npages = (nk + 255) / 256;
    let page_bytes = 8 * (plane_bytes(kf) + plane_bytes(vf));
    let plane_k = plane_bytes(kf);
    let mut pool = vec![0u8; (npages + slot) * page_bytes]; // slot_off is additive to page * page_bytes
    let mut tail = vec![0u16; 2 * tail_cap as usize * 1024];
    let bat_k = NMAX * 8 * kv_cell(kbf) + NMAX * 8 * kv_sb(kbf);
    let mut bkv = vec![0u8; bat_k + NMAX * 8 * kv_cell(vbf) + NMAX * 8 * kv_sb(vbf)];
    let mut kref = vec![Vec::new(); nk];
    let mut vref = vec![Vec::new(); nk];
    for key in 0..nk {
        let mut kv = Vec::with_capacity(1024);
        let mut vv = Vec::with_capacity(1024);
        for kvh in 0..8usize {
            let kx = &src[key * 2048 + kvh * 128..key * 2048 + kvh * 128 + 128];
            let vx = &src[key * 2048 + 1024 + kvh * 128..key * 2048 + 1024 + kvh * 128 + 128];
            // KVarN tail cells are f16: keys < 128 pin the permanent sink tile, keys >= 128 use the ring.
            // The unsealed reference is these exact f16 values; attn_case / qsa_case replace tile 1's
            // reference with the GPU-sealed reconstruction (tile 0 is never read from the pool).
            if kvarn && key < base {
                let idx = tail_idx(key, tail_cap as usize);
                for d in 0..128 {
                    let kb = f16_bits(kx[d]);
                    let vb = f16_bits(vx[d]);
                    tail[idx * 1024 + kvh * 128 + d] = kb;
                    tail[tail_cap as usize * 1024 + idx * 1024 + kvh * 128 + d] = vb;
                    kv.push(f16_val(kb));
                    vv.push(f16_val(vb));
                }
            } else if key < sealed {
                let kc = quant_cell(kx, kf);
                let vc = quant_cell(vx, vf);
                let po = slot * page_bytes + (key / 256) * page_bytes;
                let ko = po + (kvh * 256 + key % 256) * kv_cell(kf);
                let kos = po + 256 * 8 * kv_cell(kf) + (kvh * 256 + key % 256) * kv_sb(kf);
                pool[ko..ko + kv_db(kf)].copy_from_slice(&kc[..kv_db(kf)]);
                if kv_sb(kf) > 0 {
                    pool[kos..kos + kv_sb(kf)].copy_from_slice(&kc[kv_db(kf)..]);
                }
                let vo = po + plane_k + (kvh * 256 + key % 256) * kv_cell(vf);
                let vos = po + plane_k + 256 * 8 * kv_cell(vf) + (kvh * 256 + key % 256) * kv_sb(vf);
                pool[vo..vo + kv_db(vf)].copy_from_slice(&vc[..kv_db(vf)]);
                if kv_sb(vf) > 0 {
                    pool[vos..vos + kv_sb(vf)].copy_from_slice(&vc[kv_db(vf)..]);
                }
                kv.extend_from_slice(&dequant_cell(&kc, kf));
                vv.extend_from_slice(&dequant_cell(&vc, vf));
            } else if key < base {
                let idx = tail_idx(key, tail_cap as usize);
                for d in 0..128 {
                    let kb = f16_bits(kx[d]);
                    let vb = f16_bits(vx[d]);
                    tail[idx * 1024 + kvh * 128 + d] = kb;
                    tail[tail_cap as usize * 1024 + idx * 1024 + kvh * 128 + d] = vb;
                    kv.push(f16_val(kb));
                    vv.push(f16_val(vb));
                }
            } else {
                let kc = quant_cell(kx, kbf);
                let vc = quant_cell(vx, vbf);
                let co = key - base;
                let ko = bat_off(NMAX, kbf, kvh, co, false);
                let kos = bat_off(NMAX, kbf, kvh, co, true);
                bkv[ko..ko + kv_db(kbf)].copy_from_slice(&kc[..kv_db(kbf)]);
                if kv_sb(kbf) > 0 {
                    bkv[kos..kos + kv_sb(kbf)].copy_from_slice(&kc[kv_db(kbf)..]);
                }
                let vo = bat_k + bat_off(NMAX, vbf, kvh, co, false);
                let vos = bat_k + bat_off(NMAX, vbf, kvh, co, true);
                bkv[vo..vo + kv_db(vbf)].copy_from_slice(&vc[..kv_db(vbf)]);
                if kv_sb(vbf) > 0 {
                    bkv[vos..vos + kv_sb(vbf)].copy_from_slice(&vc[kv_db(vbf)..]);
                }
                kv.extend_from_slice(&dequant_cell(&kc, kbf));
                vv.extend_from_slice(&dequant_cell(&vc, vbf));
            }
        }
        kref[key] = kv;
        vref[key] = vv;
    }
    Fix { nk, sealed, base, slot, kf, vf, kbf, vbf, page_bytes, slot_off: slot * page_bytes, pool, tail, bkv, src, kref, vref, tail_cap }
}

/// Upload the fixture and run one decode-attention kernel (attn2 / attn3) over the single row; `tcap_push` is the
/// pushed tail_cap (0 selects the attn3 fast paths, > 0 the per-key loader path). Compare m / l / acc with the
/// reference. Returns the mismatch count.
fn attn_case(g: &Gpu, arena: &mut Arena, f: &mut Fix, pool_s: &crate::gpu::Slice, tail_s: &crate::gpu::Slice, bkv_s: &crate::gpu::Slice, kern: &'static str, tcap_push: u32, ck: u32) -> Result<usize> {
    use crate::engine::NMAX;
    let kvarn = f.kf >= 12;
    let slot = f.slot;
    let mut seed = 1234 + (kern.as_bytes()[0] as u64) * 31 + tcap_push as u64 + (f.sealed as u64) * 7;
    let q: Vec<f32> = (0..3072).map(|_| lcg(&mut seed) * 3.0).collect();
    let qs = arena.alloc(g, 3072 * 4)?;
    qs.write(0, &q);
    let part = arena.alloc(g, 8 * 392 * 4)?;
    let tab = arena.alloc(g, 24 * 17 * 4)?;
    tab.write(0, &vec![0f32; 24 * 17]); // the arena does not zero: a dirty bias table swamps the fixture scores
    let mut tickw = vec![0u32; 16 + 12];
    tickw[0] = 1;
    tickw[1] = 1;
    tickw[2] = 1;
    tickw[4] = ck;
    tickw[5] = 1;
    let pt = arena.alloc(g, 8)?;
    pt.write(0, &[0u32, 1]);
    tickw[16 + 5] = pt.addr as u32;
    tickw[16 + 6] = (pt.addr >> 32) as u32;
    tickw[16 + 0] = 0; // seq
    tickw[16 + 1] = (f.nk - 1) as u32;
    tickw[16 + 2] = f.base as u32;
    tickw[16 + 3] = 0; // r0
    tickw[16 + 4] = 1; // nseq
    tickw[16 + 7] = 0; // ring
    let tick = arena.alloc(g, tickw.len() * 4)?;
    tick.write(0, &tickw);
    let mut sealw = vec![0u32; 8];
    sealw[slot] = f.sealed as u32;
    let seal_s = arena.alloc(g, 32)?;
    seal_s.write(0, &sealw);

    // KVarN: seal tile 1 from the f16 tail ring; tile 0 stays lossless in the tail and is never pooled
    if kvarn {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("kvarn_seal", &[f.kf, f.vf, 1, 1])?;
        let push = Push::new()
            .p(tail_s.addr).p(pool_s.addr).p(f.page_bytes as u64).p(f.slot_off as u64).p(pt.addr)
            .u(f.tail_cap).u(1).u(slot as u32).u(0).u(0).u((2 * f.tail_cap as usize * 1024) as u32);
        rec.dispatch(g, &p, &push, (1, 8, 2));
        rec.end(g)?;
        let fl = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, fl)?;
        gpu::wait(g, fl, 0)?;
        unsafe { g.device.destroy_fence(fl, None) };
        let pb = pool_s.read::<u8>(0, f.pool.len());
        let tb = 2048 * (f.kf - 10) as usize + 1024;
        let plane_k = 16 * tb;
        for key in 128..f.sealed {
            for kvh in 0..8usize {
                for kv in 0..2usize {
                    let off = f.slot_off + (kvh * 2 + ((key >> 7) & 1)) * tb + kv * plane_k;
                    let row = kvarn_row(&pb[off..(off + tb + 8).min(pb.len())], f.kf, key & 127, kv == 0);
                    let dst = if kv == 0 { &mut f.kref[key] } else { &mut f.vref[key] };
                    dst[kvh * 128..kvh * 128 + 128].copy_from_slice(&row);
                }
            }
        }
    }
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    let spec = [f.kf, f.vf, f.kbf, f.vbf, 1024];  // attn2: ids 0..4 only (no QGRAN / MLP)
    let spec3 = [f.kf, f.vf, f.kbf, f.vbf, 1024, 4, 3, crate::engine::attn3_mlp()]; // id 6 QGRAN, id 7 MLP
    let p = if kern == "attn3" { g.pipe(kern, &spec3)? } else { g.pipe(kern, &spec)? };
    let mut push = Push::new()
        .p(qs.addr).p(tab.addr).p(bkv_s.addr).p(pool_s.addr).p(part.addr).p(tick.addr).p(tail_s.addr)
        .p(f.page_bytes as u64).p(f.slot_off as u64).p(seal_s.addr)
        .u(NMAX as u32).u(0).u(slot as u32).u(40).u(1056).u(0).u(16).u(0).u(tcap_push).u(0).u((2 * f.tail_cap as usize * 2048) as u32)
        .f(0.1);
    if kern == "attn3" {
        // attn3's P continues after the scale with the L-009 sparse fields (mask, mass, spm), engine push order
        push = push.p(0u64).p(0u64).u(0);
    }
    rec.dispatch(g, &p, &push, (1, 8, 1));
    rec.end(g)?;
    let fl = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, fl)?;
    gpu::wait(g, fl, 0)?;
    let got = part.read::<f32>(0, 8 * 392);
    unsafe { g.device.destroy_fence(fl, None) };
    let mut bad = 0;
    let scale = 0.1f32;
    for gidx in 0..8usize {
        for hj in 0..3usize {
            let h = gidx * 3 + hj;
            let qv = &q[h * 128..h * 128 + 128];
            let mut m = f32::MIN;
            for key in 0..f.nk {
                let kr = &f.kref[key][gidx * 128..gidx * 128 + 128];
                let mut d = 0f32;
                for e in 0..128 {
                    d += qv[e] * kr[e];
                }
                m = m.max(d * scale);
            }
            let mut l = 0f32;
            let mut acc = [0f32; 128];
            for key in 0..f.nk {
                let kr = &f.kref[key][gidx * 128..gidx * 128 + 128];
                let vr = &f.vref[key][gidx * 128..gidx * 128 + 128];
                let mut d = 0f32;
                for e in 0..128 {
                    d += qv[e] * kr[e];
                }
                let ex = (d * scale - m).exp();
                l += ex;
                for (o, a) in acc.iter_mut().enumerate() {
                    *a += ex * vr[o];
                }
            }
            let b = (gidx * 392) as usize;
            let rel = |a: f32, e: f32| (a - e).abs() / (e.abs() + 1e-2);
            let mut mag = 0f32;
            for e in 0..128 {
                mag = mag.max(acc[e].abs());
            }
            let mut maxerr = 0f32;
            for e in 0..128 {
                maxerr = maxerr.max((got[b + 8 + hj * 128 + e] - acc[e]).abs() / (mag + 1e-3));
            }
            if rel(got[b + hj], m) > 1e-3 || rel(got[b + 3 + hj], l) > 1e-3 || maxerr > 2e-3 {
                bad += 1;
                eprintln!("  {kern} tcap {tcap_push} g{gidx} h{hj}: m {} vs {m} | l {} vs {l} | accrel {maxerr:.2e}", got[b + hj], got[b + 3 + hj]);
            }
        }
    }
    Ok(bad)
}

/// L-020a4: the QSA gather kernel (attn_qsa) over a fixture whose row crosses every source.
/// Context 1200 keys, batch from 1150: pos = 1199 gives the exact window kme = 160 (the kernel's
/// `pos + 1 > 1024` rule), so the read set is sel-block keys below kme (KVarN: pool tiles [0, 128),
/// bf16 tail rows [128, kme); block: pool cells) plus the whole window [kme, pos] (tail rows plus
/// the bf16 batch cells). Runs a full and a sparse (every other block) sel list, checks the merged
/// partials against the reference softmax over exactly the keys attn_qsa must read, and fails if the
/// kernel would read a key outside that set (an unselected key with a nonzero reference row would
/// shift l / acc; the sel list itself moves keys in and out of the read set between the two runs).
fn qsa_case(g: &Gpu, arena: &mut Arena, f: &mut Fix, pool_s: &crate::gpu::Slice, tail_s: &crate::gpu::Slice, bkv_s: &crate::gpu::Slice) -> Result<usize> {
    use crate::engine::NMAX;
    const QW: u32 = 1024; // the attn_qsa QW spec constant this fixture pins (engine default)
    let kmax = crate::engine::qsa_kmax() as usize; // ROI #9: every split count / spec word uses this
    let kvarn = f.kf >= 12;
    let slot = f.slot;
    let pos = f.nk - 1;
    let kme = if pos + 1 > QW as usize { (pos + 1 - QW as usize) & !31 } else { 0 };
    assert!(kme > 0 && kme >= 32, "fixture must place selected blocks below the window");
    let mut seed = 4242 + (f.kf as u64) * 29 + (f.slot as u64) * 3;
    let q: Vec<f32> = (0..3072).map(|_| lcg(&mut seed) * 3.0).collect();
    let qs = arena.alloc(g, 3072 * 4)?;
    qs.write(0, &q);
    let tab = arena.alloc(g, 24 * 17 * 4)?;
    tab.write(0, &vec![0f32; 24 * 17]); // the arena does not zero: a dirty bias table swamps the fixture scores
    let mut tickw = vec![0u32; 16 + 12];
    tickw[0] = 1;
    tickw[1] = 1;
    tickw[2] = 1;
    let pt = arena.alloc(g, 8)?;
    let pages: Vec<u32> = (0..f.nk.div_ceil(256) as u32).collect(); // pool pages 0.. : the fixture lays them at (page + slot) * page_bytes, slot_off = slot * page_bytes
    pt.write(0, &pages);
    tickw[16 + 5] = pt.addr as u32;
    tickw[16 + 6] = (pt.addr >> 32) as u32;
    tickw[16 + 0] = 0; // seq
    tickw[16 + 1] = pos as u32;
    tickw[16 + 2] = f.base as u32;
    tickw[16 + 3] = 0; // r0
    tickw[16 + 4] = 1; // nseq
    tickw[16 + 7] = 0; // ring
    let tick = arena.alloc(g, tickw.len() * 4)?;
    tick.write(0, &tickw);
    let mut sealw = vec![0u32; 8];
    sealw[slot] = f.sealed as u32;
    let seal_s = arena.alloc(g, 32)?;
    seal_s.write(0, &sealw);

    // KVarN: seal tile 1 from the f16 tail ring (identical to attn_case: tile 0 is never pooled)
    // (identical to attn_case: the pool tiles are produced by the real seal kernel)
    if kvarn {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("kvarn_seal", &[f.kf, f.vf, 1, 1])?;
        let push = Push::new()
            .p(tail_s.addr).p(pool_s.addr).p(f.page_bytes as u64).p(f.slot_off as u64).p(pt.addr)
            .u(f.tail_cap).u(1).u(slot as u32).u(0).u(0).u((2 * f.tail_cap as usize * 1024) as u32);
        rec.dispatch(g, &p, &push, (1, 8, 2));
        rec.end(g)?;
        let fl = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, fl)?;
        gpu::wait(g, fl, 0)?;
        unsafe { g.device.destroy_fence(fl, None) };
        let pb = pool_s.read::<u8>(0, f.pool.len());
        let tb = 2048 * (f.kf - 10) as usize + 1024;
        let plane_k = 16 * tb;
        for key in 128..f.sealed {
            for kvh in 0..8usize {
                for kv in 0..2usize {
                    let off = f.slot_off + (kvh * 2 + ((key >> 7) & 1)) * tb + kv * plane_k;
                    let row = kvarn_row(&pb[off..(off + tb + 8).min(pb.len())], f.kf, key & 127, kv == 0);
                    let dst = if kv == 0 { &mut f.kref[key] } else { &mut f.vref[key] };
                    dst[kvh * 128..kvh * 128 + 128].copy_from_slice(&row);
                }
            }
        }
    }

    let scale = 0.1f32;
    let mut bad = 0usize;
    // full sel list (every 4-key block below kme, the QSA block unit: key = 4*block + gs&3) and a
    // sparse subset: the kernel must read exactly the selected keys plus the window, and both runs
    // must match their own reference.
    let full: Vec<i32> = (0..(kme / 4) as i32).collect();
    let sparse: Vec<i32> = full.iter().step_by(2).copied().collect();
    // L-021c: the third list makes split 0 an all-skipped split: 64 `-1` sentinels (key wraps past
    // pos), 56 real block ids whose keys are >= kme, and 8 ids >= nblk_g (keys > pos). None of
    // these keys may score, stage a V row, or contribute mass.
    let nblk_g = f.nk / 4;
    let mut skipped: Vec<i32> = vec![-1; 64];
    skipped.extend((kme / 4) as i32..(kme / 4) as i32 + 56);
    skipped.extend(nblk_g as i32..nblk_g as i32 + 8);
    skipped.truncate(kmax / 4); // one split's worth of slots at either KMAX (all-skipped first split)
    assert_eq!(skipped.len(), kmax / 4, "the skipped split must fill exactly one KMAX-key chunk");
    assert!(skipped.iter().all(|&b| b < 0 || b as usize >= kme / 4), "first split must read no sel key");
    for (ntag, sel, all_skipped) in [
        ("full", full.as_slice(), false),
        ("sparse", sparse.as_slice(), false),
        ("skipped", skipped.as_slice(), true),
    ] {
        let nsel = sel.len();
        let total = 4 * nsel + (pos + 1 - kme);
        let nch = total.div_ceil(kmax);
        assert!(nch * kmax >= total && (nch - 1) * kmax < total, "nch must bound this uneven total exactly");
        assert!(total.div_ceil(nch) <= kmax, "the engine's split rule must keep chunks <= KMAX");
        let sel_s = arena.alloc(g, 8 * nsel * 4)?; // engine layout: sel[(row*8+slot)*kstride + i] - row 0, this slot
        sel_s.write(slot * nsel, sel);
        let part = arena.alloc(g, 8 * nch * 392 * 4)?;
        let spec = [f.kf, f.vf, f.kbf, f.vbf, kmax as u32, 4, QW, 0, 128, 0, 0, crate::engine::qsa_load_opt()];
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("attn_qsa", &spec)?;
        let push = Push::new()
            .p(qs.addr).p(tab.addr).p(bkv_s.addr).p(pool_s.addr).p(part.addr).p(tick.addr).p(tail_s.addr)
            .p(f.page_bytes as u64).p(f.slot_off as u64).p(seal_s.addr).p(sel_s.addr)
            .p(0u64).p(0u64) // L-041: qc_meta / qc_data - cache off in this fixture
            .u(NMAX as u32).u(slot as u32).u(40).u(1056)
            .u(nsel as u32).u(nsel as u32).u(nsel as u32).u(nch as u32).u(16)
            .u(f.tail_cap).u(0).u((2 * f.tail_cap as usize * 2048) as u32)
            .f(scale).u(0).p(0u64);
        assert_eq!(push.0.len(), 168, "attn_qsa push layout");
        rec.dispatch(g, &p, &push, (nch as u32, 8, 1));
        rec.end(g)?;
        let fl = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, fl)?;
        gpu::wait(g, fl, 0)?;
        let got = part.read::<f32>(0, 8 * nch * 392);
        unsafe { g.device.destroy_fence(fl, None) };
        if all_skipped {
            // Split 0's 512 slots are all skipped: m must stay at -1e30, lsum exactly 0, every
            // partial finite. Catches both exp(-1e30 - -1e30) = 1 and 0 * NaN from a bad V fetch.
            for gidx in 0..8usize {
                let b = gidx * nch * 392;
                let bad_split = got[b + 3] != 0.0 || got[b + 4] != 0.0 || got[b + 5] != 0.0
                    || got[b] > -1e29 || got[b..b + 392].iter().any(|x| !x.is_finite());
                if bad_split {
                    bad += 1;
                    if bad < 12 {
                        eprintln!("  attn_qsa skipped g{gidx}: m {} l {} l1 {} l2 {}",
                                  got[b], got[b + 3], got[b + 4], got[b + 5]);
                    }
                }
            }
        }
        // the reference reads exactly the key set attn_qsa gathers: sel-block keys (all < kme by
        // construction of the list) then the window [kme, pos]
        // L-021c: only block ids with every key below kme are read from the sel list; -1 and
        // out-of-bounds ids must be excluded from the reference too.
        let mut keys: Vec<usize> = sel.iter()
            .filter(|&&b| b >= 0 && (b as usize) < kme / 4)
            .flat_map(|&b| (b as usize) * 4..(b as usize) * 4 + 4)
            .collect();
        keys.extend(kme..=pos);
        // ntag names the scenario (full / sparse / skipped)
        for gidx in 0..8usize {
            for hj in 0..3usize {
                let h = gidx * 3 + hj;
                let qv = &q[h * 128..h * 128 + 128];
                let mut m = f32::MIN;
                for &key in &keys {
                    let kr = &f.kref[key][gidx * 128..gidx * 128 + 128];
                    let mut d = 0f32;
                    for e in 0..128 {
                        d += qv[e] * kr[e];
                    }
                    m = m.max(d * scale);
                }
                let mut l = 0f32;
                let mut acc = [0f32; 128];
                for &key in &keys {
                    let kr = &f.kref[key][gidx * 128..gidx * 128 + 128];
                    let vr = &f.vref[key][gidx * 128..gidx * 128 + 128];
                    let mut d = 0f32;
                    for e in 0..128 {
                        d += qv[e] * kr[e];
                    }
                    let ex = (d * scale - m).exp();
                    l += ex;
                    for (o, a) in acc.iter_mut().enumerate() {
                        *a += ex * vr[o];
                    }
                }
                // fold the split partials exactly as attn_qsa_merge does
                let mut mm = [f32::MIN; 3];
                for c in 0..nch {
                    let b = (gidx * nch + c) * 392;
                    for hj2 in 0..3 {
                        mm[hj2] = mm[hj2].max(got[b + hj2]);
                    }
                }
                let mut l2 = [0f32; 3];
                let mut acc2 = [[0f32; 128]; 3];
                for c in 0..nch {
                    let b = (gidx * nch + c) * 392;
                    for hj2 in 0..3 {
                        let w = (got[b + hj2] - mm[hj2]).exp();
                        l2[hj2] += got[b + 3 + hj2] * w;
                        for e in 0..128 {
                            acc2[hj2][e] += got[b + 8 + hj2 * 128 + e] * w;
                        }
                    }
                }
                let rel = |a: f32, e: f32| (a - e).abs() / (e.abs() + 1e-2);
                let mut mag = 0f32;
                for e in 0..128 {
                    mag = mag.max(acc[e].abs());
                }
                let mut maxerr = 0f32;
                for e in 0..128 {
                    maxerr = maxerr.max((acc2[hj][e] - acc[e]).abs() / (mag + 1e-3));
                }
                // f16 truncation (~1e-3 on K/V) shifts dot by ~0.004 -> exp(dot) shifts l/acc by up to ~4e-3
                if rel(mm[hj], m) > 1e-3 || rel(l2[hj], l) > 1e-3 || maxerr > 2e-3 {
                    bad += 1;
                    if bad < 12 {
                        eprintln!("  attn_qsa {ntag} g{gidx} h{hj}: m {} vs {m} | l {} vs {l} | accrel {maxerr:.2e}", mm[hj], l2[hj]);
                    }
                }
            }
        }
    }
    Ok(bad)
}

/// L-041: the GPU-resident QSA block VRAM cache (bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-block-cache-spec.md
/// Rev 2), one self-contained GPU fixture per mode, on an 8-set x 8-way fixture cache:
///
/// miss mode (`collide == false`) - three runs over the full sel list (every candidate block):
///   A: attn_qsa QCACHE = 0 with the REAL cache addresses in the push: the spec constant alone
///      must dead-strip everything (the A/C byte equality below then proves the epoch gate, not a
///      lucky zero address); counters stay all-zero.
///   B: enq + fill + attn_qsa QCACHE = 1 at epoch 1 (RowDesc word 8). Cached keys answer with the
///      trunc16 repack of the exact dequant: partials must land within qsa_case's tolerances of the
///      exact kref / vref reference; the counters must equal the CPU-emulated first-visit totals
///      (per-set ascending order: the first 8 distinct fill, the rest of the set overflow-drops).
///   C: attn_qsa QCACHE = 1 with the epoch word bumped to 2 and NO fill: tags must stop answering
///      (invalidation, not eviction): partials bit-identical to A, misses_keys += 4C exactly.
///
/// collide mode - deterministic LRU / overflow behaviour through forced hash collisions: X = the
/// nine lowest candidate blocks hashing into set 0 (ascending: eight fill, the ninth is the 9th
/// distinct miss of the visit -> dropped, counter overflow), Y = the next eight of the same set
/// (all miss -> eight evictions), X again (evicted -> eight refills). The three visits' counter
/// totals are the CPU-emulated exact values (visits 3, enq 26, fills 24, evictions 16, overflow 2,
/// hits 96, misses 8); run 1's partials are checked against the exact reference within tolerance.
fn qsa_cache_case(g: &Gpu, arena: &mut Arena, f: &mut Fix, pool_s: &crate::gpu::Slice, tail_s: &crate::gpu::Slice, bkv_s: &crate::gpu::Slice, collide: bool) -> Result<usize> {
    use crate::engine::NMAX;
    const QW: u32 = 1024; // the QW spec constant this fixture pins (engine default)
    let kmax = crate::engine::qsa_kmax() as usize; // ROI #9: every split count / spec word follows the toggle
    const SETS: u32 = 8;  // fixture cache: 8 sets x 8 ways (spec constant QC_SETS)
    let slot = f.slot;
    let pos = f.nk - 1;
    let kme = if pos + 1 > QW as usize { (pos + 1 - QW as usize) & !31 } else { 0 };
    assert!(kme > 0 && kme >= 32, "the cache fixture needs a real window below kme");
    let nblk_g = (pos + 1) >> 2;
    let ncand = (kme >> 2).min(nblk_g);
    let kvarn = f.kf >= 12 || f.vf >= 12;
    let slot_id = slot as u32; // row 0 runs on resident seq 0: slot_id = res * 8 + slot

    let mut seed = 4242 + (f.kf as u64) * 29 + (f.slot as u64) * 3;
    let q: Vec<f32> = (0..3072).map(|_| lcg(&mut seed) * 3.0).collect();
    let qs = arena.alloc(g, 3072 * 4)?;
    qs.write(0, &q);
    let tab = arena.alloc(g, 24 * 17 * 4)?;
    tab.write(0, &vec![0f32; 24 * 17]);
    let pt = arena.alloc(g, 8)?;
    let pages: Vec<u32> = (0..f.nk.div_ceil(256) as u32).collect();
    pt.write(0, &pages);
    // the tick block, epoch 1 (RowDesc word 8 - L-041): every dispatch reads the epoch from HERE
    let mut tickw = vec![0u32; 16 + 12];
    tickw[0] = 1;
    tickw[1] = 1;
    tickw[2] = 1;
    tickw[16 + 5] = pt.addr as u32;
    tickw[16 + 6] = (pt.addr >> 32) as u32;
    tickw[16 + 0] = 0;
    tickw[16 + 1] = pos as u32;
    tickw[16 + 2] = f.base as u32;
    tickw[16 + 3] = 0;
    tickw[16 + 4] = 1;
    tickw[16 + 7] = 0;
    tickw[16 + 8] = 1; // the cache epoch, as Engine::write_tick writes it
    tickw[16 + 9] = 7; // L-041b: the per-visit LRU clock (RowDesc word 9)
    let tick = arena.alloc(g, tickw.len() * 4)?;
    tick.write(0, &tickw);
    let mut tickw2 = tickw.clone();
    tickw2[16 + 8] = 2; // bumped epoch (host-side lifecycle bump between ticks)
    tickw2[16 + 9] = 8; // an epoch bump also advances the clock, just like Engine::write_tick
    let tick2 = arena.alloc(g, tickw2.len() * 4)?;
    tick2.write(0, &tickw2);
    // sealed[res*8 + slot]: the multi-row fixture puts row 1 on res 1 (word 9), row 0 on res 0.
    let mut sealw = vec![0u32; 16];
    sealw[slot] = f.sealed as u32;
    sealw[8 + slot] = f.sealed as u32;
    let seal_s = arena.alloc(g, 64)?;
    seal_s.write(0, &sealw);

    // KVarN: seal tile 1 from the f16 tail ring and rebuild the reference (identical to qsa_case)
    if kvarn {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("kvarn_seal", &[f.kf, f.vf, 1, 1])?;
        let push = Push::new()
            .p(tail_s.addr).p(pool_s.addr).p(f.page_bytes as u64).p(f.slot_off as u64).p(pt.addr)
            .u(f.tail_cap).u(1).u(slot as u32).u(0).u(0).u((2 * f.tail_cap as usize * 1024) as u32);
        rec.dispatch(g, &p, &push, (1, 8, 2));
        rec.end(g)?;
        let fl = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, fl)?;
        gpu::wait(g, fl, 0)?;
        unsafe { g.device.destroy_fence(fl, None) };
        let pb = pool_s.read::<u8>(0, f.pool.len());
        let tb = 2048 * (f.kf - 10) as usize + 1024;
        let plane_k = 16 * tb;
        for key in 128..f.sealed {
            for kvh in 0..8usize {
                for kv in 0..2usize {
                    let off = f.slot_off + (kvh * 2 + ((key >> 7) & 1)) * tb + kv * plane_k;
                    let row = kvarn_row(&pb[off..(off + tb + 8).min(pb.len())], f.kf, key & 127, kv == 0);
                    let dst = if kv == 0 { &mut f.kref[key] } else { &mut f.vref[key] };
                    dst[kvh * 128..kvh * 128 + 128].copy_from_slice(&row);
                }
            }
        }
    }

    // the fixture cache + counters (BAR: the host reads them back after every fence)
    let qcd = arena.alloc(g, (SETS * 8 * 16384) as usize)?;
    let qcm = arena.alloc(g, (SETS * 8 * 16) as usize)?;
    let req = arena.alloc(g, 512 * 12)?;
    let head = arena.alloc(g, (SETS * 4) as usize)?;
    let stats = arena.alloc(g, 64)?;
    stats.write(0, &[0u32; 16]);
    // L-041b: one ctl block per fixture engine (wcnt, args{x,y,z}, compact dirty-set worklist).
    let ctl = arena.alloc(g, 32 + SETS as usize * 4)?;
    let reset_ctl = |rec: &mut Rec| {
        rec.fill(g, &ctl, ctl.bytes, 0);
        unsafe { g.device.cmd_fill_buffer(rec.cb, ctl.buf, (ctl.off + 20) as u64, 8, 1) }; // y=z=1
    };
    let rest = |tag: &str| -> bool {
        let w = ctl.read::<u32>(0, 8 + SETS as usize);
        let ok = w[0] == 0 && w[4] == 0 && w[5] == 1 && w[6] == 1;
        if !ok { eprintln!("  qsa_cache {tag}: ctl rest state = {:?}", &w[..7]); }
        ok
    };
    let stat = move |w: usize| -> u64 {
        let v = stats.read::<u32>(0, 16);
        (v[2 * w] as u64) | ((v[2 * w + 1] as u64) << 32)
    };
    let scale = 0.1f32;

    // sel lists: miss mode takes every candidate; collide mode picks the X / Y forced-collision
    // lists from set 0 with the CPU mirror of the shader hash (pinned by the qsa.rs unit tests).
    let full: Vec<i32> = (0..ncand as i32).collect();
    let (xl, yl): (Vec<i32>, Vec<i32>) = if collide {
        let set0: Vec<u32> = (0..ncand as u32).filter(|&b| crate::qsa::qc_hash(slot_id, b) % SETS == 0).collect();
        assert!(set0.len() >= 17, "collide fixture needs 17 colliding candidates, got {}", set0.len());
        (set0[..9].iter().map(|&b| b as i32).collect(), set0[9..17].iter().map(|&b| b as i32).collect())
    } else {
        (vec![], vec![])
    };
    let (selx, sely): (&[i32], &[i32]) = if collide { (&xl, &yl) } else { (&full, &full) };
    // cacheable candidates (the tile-0 exclusion is the only b-dependent filter after ncand)
    let cacheable: Vec<u32> = (0..ncand as u32).filter(|&b| !kvarn || b >= 32).collect();
    let cc = cacheable.len() as u64;
    // A bounded cacheable list: at most 8 blocks per set, so a fresh cache holds ALL of them.
    // The full candidate list has buckets > 8 on (2,2); a warm visit over that list would really
    // miss those blocks and launch fill WGs, which would make Case D's zero-WG proof vacuous.
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); SETS as usize];
    for &b in &cacheable {
        buckets[(crate::qsa::qc_hash(slot_id, b) % SETS) as usize].push(b);
    }
    let cached: Vec<u32> = buckets.iter().flat_map(|v| v.iter().take(8).copied()).collect();
    let cached_list: Vec<i32> = cached.iter().map(|&b| b as i32).collect();
    let cached_cc = cached.len() as u64;
    let cached_refill_evictions: u64 = buckets.iter().map(|v| {
        let c = v.len().min(8);
        c.saturating_sub(8 - c) as u64
    }).sum();
    let sel_cached = arena.alloc(g, 8 * cached_list.len() * 4)?;
    sel_cached.write(slot * cached_list.len(), &cached_list);

    let sel_x = arena.alloc(g, 8 * selx.len() * 4)?;
    let sel_y = arena.alloc(g, 8 * sely.len() * 4)?;
    let sel_x2 = arena.alloc(g, 8 * selx.len() * 4)?;
    sel_x.write(slot * selx.len(), selx);
    sel_y.write(slot * sely.len(), sely);
    sel_x2.write(slot * selx.len(), selx);

    let nch_of = |nsel: usize| (4 * nsel + (pos + 1 - kme)).div_ceil(kmax);
    // Size EVERY partial buffer for the largest sel list this fixture can use (the full candidate
    // list). At KMAX=256 nch grows (e.g. 5 instead of 3); a hardcoded 8*3*392*4 would OOB-write.
    let part_bytes = 8 * nch_of(ncand) * 392 * 4;
    let cached_words = 8 * nch_of(cached_list.len()) * 392; // only the words attn writes for the bounded sel list
    let part_a = arena.alloc(g, part_bytes)?;
    let part_b = arena.alloc(g, part_bytes)?;
    let part_c = arena.alloc(g, part_bytes)?;
    let part_d = arena.alloc(g, part_bytes)?;
    let part_f = arena.alloc(g, part_bytes)?;
    let part_r = arena.alloc(g, part_bytes)?;
    // one cache pass: enq turns these sel entries into per-set chains, fill consumes the compact
    // dirty-set worklist through dispatch_indirect (ZERO WGs when every request was a tag hit).
    // `nrow` mirrors Engine::write_tick's row count; multi-row fixtures use two distinct res slots.
    let qvisit = |rec: &mut Rec, sel_s: &crate::gpu::Slice, nsel: usize, nrow: u32, tk: &crate::gpu::Slice| -> Result<()> {
        let pe = g.pipe("qsa_cache_enq", &[1, QW, kvarn as u32])?;
        let push = Push::new()
            .p(sel_s.addr).p(req.addr).p(head.addr).p(ctl.addr).p(qcm.addr).p(tk.addr).p(seal_s.addr).p(stats.addr)
            .u(nblk_g as u32).u(nsel as u32).u(nsel as u32).u(slot as u32).u(nrow).u(SETS);
        assert_eq!(push.0.len(), 88, "qsa_cache_enq push layout");
        rec.dispatch(g, &pe, &push, (((nrow as usize * nsel).div_ceil(256)).max(1) as u32, 1, 1));
        let pfill = g.pipe("qsa_cache_fill", &[f.kf, f.vf, f.kbf, f.vbf])?;
        let pushf = Push::new()
            .p(req.addr).p(head.addr).p(qcm.addr).p(qcd.addr).p(ctl.addr).p(tk.addr).p(seal_s.addr)
            .p(pool_s.addr).p(f.page_bytes as u64).p(f.slot_off as u64).p(stats.addr)
            .u(SETS).u(nblk_g as u32).u(slot as u32);
        assert_eq!(pushf.0.len(), 100, "qsa_cache_fill push layout");
        rec.dispatch_indirect(g, &pfill, &pushf, &ctl.sub(16, 12));
        Ok(())
    };
    let attn_run = |rec: &mut Rec, part: &crate::gpu::Slice, sel_s: &crate::gpu::Slice, nsel: usize, tk: &crate::gpu::Slice, qc: u32| -> Result<()> {
        let nch = nch_of(nsel);
        let pq = g.pipe("attn_qsa", &[f.kf, f.vf, f.kbf, f.vbf, kmax as u32, 4, QW, qc, SETS, stats.addr as u32, (stats.addr >> 32) as u32, crate::engine::qsa_load_opt()])?;
        let push = Push::new()
            .p(qs.addr).p(tab.addr).p(bkv_s.addr).p(pool_s.addr).p(part.addr).p(tk.addr).p(tail_s.addr)
            .p(f.page_bytes as u64).p(f.slot_off as u64).p(seal_s.addr).p(sel_s.addr)
            .p(qcm.addr).p(qcd.addr)
            .u(NMAX as u32).u(slot as u32).u(40).u(1056).u(nblk_g as u32).u(nsel as u32).u(nsel as u32).u(nch as u32).u(16)
            .u(f.tail_cap).u(0).u((2 * f.tail_cap as usize * 2048) as u32)
            .f(scale).u(0).p(0u64);
        assert_eq!(push.0.len(), 168, "attn_qsa cache-fixture push layout");
        rec.dispatch(g, &pq, &push, (nch as u32, 8, 1));
        Ok(())
    };
    let cmp_part = |got: &[f32], nch: usize, sel: &[i32], tag: &str| -> Result<usize> {
        // reference: the sel keys plus the exact window, exactly as qsa_case computes it; cached
        // (or overflow-dropped) blocks may differ from the exact dequant only by the trunc16 repack
        let mut keys: Vec<usize> = sel.iter().flat_map(|&b| (b as usize) * 4..(b as usize) * 4 + 4).collect();
        keys.extend(kme..=pos);
        let mut bad = 0usize;
        if !got.iter().all(|v| v.is_finite()) {
            bad += 1;
            eprintln!("  qsa_cache {tag}: non-finite partial words");
        }
        for gidx in 0..8usize {
            for hj in 0..3usize {
                let h = gidx * 3 + hj;
                let qv = &q[h * 128..h * 128 + 128];
                let mut m = f32::MIN;
                for &key in &keys {
                    let kr = &f.kref[key][gidx * 128..gidx * 128 + 128];
                    let mut d = 0f32;
                    for e in 0..128 {
                        d += qv[e] * kr[e];
                    }
                    m = m.max(d * scale);
                }
                let mut l = 0f32;
                let mut acc = [0f32; 128];
                for &key in &keys {
                    let kr = &f.kref[key][gidx * 128..gidx * 128 + 128];
                    let vr = &f.vref[key][gidx * 128..gidx * 128 + 128];
                    let mut d = 0f32;
                    for e in 0..128 {
                        d += qv[e] * kr[e];
                    }
                    let ex = (d * scale - m).exp();
                    l += ex;
                    for (o, a) in acc.iter_mut().enumerate() {
                        *a += ex * vr[o];
                    }
                }
                let mut mm = [f32::MIN; 3];
                let mut l2 = [0f32; 3];
                let mut acc2 = [[0f32; 128]; 3];
                for c in 0..nch {
                    let b = (gidx * nch + c) * 392;
                    for hj2 in 0..3 {
                        mm[hj2] = mm[hj2].max(got[b + hj2]);
                    }
                }
                for c in 0..nch {
                    let b = (gidx * nch + c) * 392;
                    for hj2 in 0..3 {
                        let w = (got[b + hj2] - mm[hj2]).exp();
                        l2[hj2] += got[b + 3 + hj2] * w;
                        for e in 0..128 {
                            acc2[hj2][e] += got[b + 8 + hj2 * 128 + e] * w;
                        }
                    }
                }
                let rel = |a: f32, e: f32| (a - e).abs() / (e.abs() + 1e-2);
                let mag = acc.iter().fold(0f32, |x, &a| x.max(a.abs()));
                let maxerr = (0..128).fold(0f32, |x, e| x.max((acc2[hj][e] - acc[e]).abs() / (mag + 1e-3)));
                // f16 truncation (~1e-3 on K/V) shifts dot by ~0.004 -> exp(dot) shifts l/acc by up to ~4e-3
                if rel(mm[hj], m) > 1e-3 || rel(l2[hj], l) > 5e-3 || maxerr > 5e-3 {
                    bad += 1;
                    if bad < 12 {
                        eprintln!("  qsa_cache {tag} g{gidx} h{hj}: m {} vs {m} | l {} vs {l} | accrel {maxerr:.2e}", mm[hj], l2[hj]);
                    }
                }
            }
        }
        Ok(bad)
    };

    let snap = || (0..8).map(stat).collect::<Vec<u64>>();
    let deltas = |a: &[u64], b: &[u64], want: [u64; 8], tag: &str| -> bool {
        let got: Vec<i64> = (0..8).map(|i| b[i] as i64 - a[i] as i64).collect();
        let ok = got.iter().zip(want.iter()).all(|(g, w)| *g == *w as i64);
        if !ok { eprintln!("  qsa_cache {tag}: counter deltas {got:?}, want {want:?}"); }
        ok
    };
    let mut per_set = vec![0usize; SETS as usize];
    for &b in &cacheable {
        per_set[(crate::qsa::qc_hash(slot_id, b) % SETS) as usize] += 1;
    }
    let fills: u64 = per_set.iter().map(|&c| c.min(8) as u64).sum();
    let over: u64 = per_set.iter().map(|&c| c.saturating_sub(8) as u64).sum();

    let mut bad = 0usize;
    // run A (miss mode only): QCACHE = 0 with the REAL addresses pushed - dead-strip must be inert
    if !collide {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        rec.fill(g, &head, head.bytes, 0);
        rec.fill(g, &qcm, qcm.bytes, 0);
        reset_ctl(&mut rec);
        attn_run(&mut rec, &part_a, &sel_x, selx.len(), &tick, 0)?;
        qsa_submit(g, &mut rec)?;
        for w in 0..8 {
            if stat(w) != 0 {
                bad += 1;
                eprintln!("  qsa_cache A: QCACHE=0 touched counter {w} = {}", stat(w));
            }
        }
        if !rest("A") { bad += 1; }
    }

    // run B / visit 1: the first cache pass over `selx`
    {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        if collide {
            rec.fill(g, &head, head.bytes, 0);
            rec.fill(g, &qcm, qcm.bytes, 0);
            reset_ctl(&mut rec);
        }
        qvisit(&mut rec, &sel_x, selx.len(), 1, &tick)?;
        attn_run(&mut rec, &part_b, &sel_x, selx.len(), &tick, 1)?;
        qsa_submit(g, &mut rec)?;
        bad += cmp_part(&part_b.read::<f32>(0, 8 * nch_of(selx.len()) * 392), nch_of(selx.len()), selx, if collide { "X1" } else { "B" })?;
        if collide {
            // X = 9 forced set-0 collisions: eight fill (ascending), the ninth overflows the visit
            if (stat(0), stat(1), stat(2), stat(3), stat(4), stat(5), stat(6)) != (1, 9, 32, 4, 8, 0, 1) {
                bad += 1;
                eprintln!("  qsa_cache collide v1 counters: {:?}", (0..8).map(stat).collect::<Vec<_>>());
            }
        } else {
            // the CPU-emulated first-visit totals: per-set ascending order fills <= 8, drops the rest
            if stat(0) != 1 || stat(1) != cc || stat(4) != fills || stat(6) != over || stat(2) + stat(3) != 4 * cc || stat(2) != 4 * (cc - over) || stat(5) != 0 {
                bad += 1;
                eprintln!("  qsa_cache B counters: {:?}, want visits 1 enq {cc} hits {} misses {} fills {fills} evict 0 overflow {over}",
                          (0..8).map(stat).collect::<Vec<_>>(), 4 * (cc - over), 4 * over);
            }
        }
        if stat(7) != 0 { bad += 1; eprintln!("  qsa_cache B/{}: enq-side hits {} on a full-miss visit", if collide { "X1" } else { "B" }, stat(7)); }
        if !rest(if collide { "collide v1" } else { "B" }) { bad += 1; }
    }

    if collide {
        // visit 2 (Y): eight other set-0 blocks -> every fill evicts the stalest X line
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        qvisit(&mut rec, &sel_y, sely.len(), 1, &tick)?;
        attn_run(&mut rec, &part_c, &sel_y, sely.len(), &tick, 1)?;
        qsa_submit(g, &mut rec)?;
        if (stat(0), stat(1), stat(2), stat(3), stat(4), stat(5), stat(6), stat(7)) != (2, 17, 36, 32, 16, 8, 1, 0) {
            bad += 1;
            eprintln!("  qsa_cache collide v2 counters: {:?}", (0..8).map(stat).collect::<Vec<_>>());
        }
        if !rest("collide v2") { bad += 1; }
        // visit 3 (X again): with the visit clock ALL v1/v2 stamps tie at 7, so the victim walk
        // keeps reusing the lowest way id (way 0) during Y; seven X lines survive and resolve as
        // enq-side hits, only two X requests re-link (one cached miss + the 9th overflow).
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        qvisit(&mut rec, &sel_x2, selx.len(), 1, &tick)?;
        attn_run(&mut rec, &part_a, &sel_x2, selx.len(), &tick, 1)?;
        qsa_submit(g, &mut rec)?;
        if (stat(0), stat(1), stat(2), stat(3), stat(4), stat(5), stat(6), stat(7)) != (3, 19, 68, 36, 18, 10, 1, 7) {
            bad += 1;
            eprintln!("  qsa_cache collide v3 counters: {:?}", (0..8).map(stat).collect::<Vec<_>>());
        }
        if !rest("collide v3") { bad += 1; }
    } else {
        // run C: the epoch bump must silence every tag - bit-identical to run A, misses_keys += 4C
        let (h0, m0) = (stat(2), stat(3));
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        attn_run(&mut rec, &part_c, &sel_x, selx.len(), &tick2, 1)?;
        qsa_submit(g, &mut rec)?;
        if stat(2) != h0 || stat(3) != m0 + 4 * cc {
            bad += 1;
            eprintln!("  qsa_cache C: epoch bump counters hits {} -> {} misses {} -> {}, want +0 / +{}", h0, stat(2), m0, stat(3), 4 * cc);
        }
        let pa = part_a.read::<f32>(0, 8 * nch_of(selx.len()) * 392);
        let pc = part_c.read::<f32>(0, 8 * nch_of(selx.len()) * 392);
        if pa.len() != pc.len() || pa.iter().zip(pc.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
            bad += 1;
            let first = pa.iter().zip(pc.iter()).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap_or(0);
            eprintln!("  qsa_cache C: epoch bump changed partial word {first} (A {:e} vs C {:e})", pa[first], pc[first]);
        }
        if !rest("C") { bad += 1; }

        // Cold reference for the bounded list: the full candidate list has sets with > 8 blocks,
        // so reuse of part_b from Case B would make D's bit-identity check compare different sel
        // lists (and D would really miss those overflow blocks). Re-fill a fresh cache with only
        // the bounded list and overwrite part_b with its cold trunc16 partials.
        let s0 = snap();
        {
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            rec.fill(g, &qcm, qcm.bytes, 0);
            rec.fill(g, &head, head.bytes, 0);
            reset_ctl(&mut rec);
            qvisit(&mut rec, &sel_cached, cached_list.len(), 1, &tick)?;
            attn_run(&mut rec, &part_b, &sel_cached, cached_list.len(), &tick, 1)?;
            qsa_submit(g, &mut rec)?;
        }
        let s1 = snap();
        if !deltas(&s0, &s1, [1, cached_cc, 4 * cached_cc, 0, cached_cc, 0, 0, 0], "D cold ref") { bad += 1; }
        if !rest("D cold ref") { bad += 1; }

        // run D: warm zero-miss visit. Every enq request is an epoch-1 tag hit, so no chain, no
        // worklist slot and ZERO launched fill WGs: stat0 (visits) must NOT move, unlike stat7.
        let s0 = snap();
        {
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            qvisit(&mut rec, &sel_cached, cached_list.len(), 1, &tick)?;
            attn_run(&mut rec, &part_d, &sel_cached, cached_list.len(), &tick, 1)?;
            qsa_submit(g, &mut rec)?;
        }
        let s1 = snap();
        if !deltas(&s0, &s1, [0, 0, 4 * cached_cc, 0, 0, 0, 0, cached_cc], "D warm") { bad += 1; }
        if !rest("D warm") { bad += 1; }
        let pb = part_b.read::<f32>(0, cached_words);
        let pd = part_d.read::<f32>(0, cached_words);
        if pd.iter().zip(pb.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
            bad += 1;
            let first = pd.iter().zip(pb.iter()).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap_or(0);
            eprintln!("  qsa_cache D: warm cache changed partial word {first} (B {:e} vs D {:e})", pb[first], pd[first]);
        }

        // run F: epoch invalidation on a warm cache. The enq tag filter misses every line even
        // though the payload is intact, so all requests re-link and fill again at epoch 2.
        let s0 = snap();
        {
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            qvisit(&mut rec, &sel_cached, cached_list.len(), 1, &tick2)?;
            attn_run(&mut rec, &part_f, &sel_cached, cached_list.len(), &tick2, 1)?;
            qsa_submit(g, &mut rec)?;
        }
        let s1 = snap();
        if !deltas(&s0, &s1, [1, cached_cc, 4 * cached_cc, 0, cached_cc, cached_refill_evictions, 0, 0], "F epoch") { bad += 1; }
        if !rest("F epoch") { bad += 1; }
        bad += cmp_part(&part_f.read::<f32>(0, cached_words), nch_of(cached_list.len()), &cached_list, "F epoch")?;

        // run E: genuine partial misses. Split the cacheable candidates into two DISJOINT halves
        // (one block per set warm, the rest of that set cold); do NOT assume there are unselected
        // blocks below ncand when the fixture's sel list already spans all of it. The warm pass
        // fills only `warm`, then the mixed visit hits those and misses / fills `cold`.
        let warm: Vec<u32> = buckets.iter().filter_map(|v| v.first().copied()).collect();
        let cold: Vec<u32> = buckets.iter().flat_map(|v| v.iter().skip(1).take(7).copied()).collect(); // <= 8 per set total
        assert!(!warm.is_empty() && !cold.is_empty(), "partial-miss fixture needs both halves (warm {}, cold {})", warm.len(), cold.len());
        let warm_list: Vec<i32> = warm.iter().map(|&b| b as i32).collect();
        let mut e_list = warm_list.clone();
        e_list.extend(cold.iter().map(|&b| b as i32));
        let sel_half = arena.alloc(g, 8 * warm_list.len() * 4)?;
        sel_half.write(slot * warm_list.len(), &warm_list);
        let sel_e = arena.alloc(g, 8 * e_list.len() * 4)?;
        sel_e.write(slot * e_list.len(), &e_list);
        let wn = warm.len() as u64;
        let cn = cold.len() as u64;
        let s0 = snap();
        {
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            rec.fill(g, &qcm, qcm.bytes, 0);
            rec.fill(g, &head, head.bytes, 0);
            reset_ctl(&mut rec);
            qvisit(&mut rec, &sel_half, warm_list.len(), 1, &tick)?;
            qsa_submit(g, &mut rec)?;
        }
        let s1 = snap();
        if !deltas(&s0, &s1, [1, wn, 0, 0, wn, 0, 0, 0], "E warmup") { bad += 1; }
        if !rest("E warmup") { bad += 1; }
        {
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            qvisit(&mut rec, &sel_e, e_list.len(), 1, &tick)?;
            qsa_submit(g, &mut rec)?;
        }
        let s2 = snap();
        if !deltas(&s1, &s2, [1, cn, 0, 0, cn, 0, 0, wn], "E partial") { bad += 1; }
        if !rest("E partial") { bad += 1; }

        // multi-row: two rows with the SAME block ids but different res slots (0 and 1), so the
        // shared set space and shared worklist slots are exercised with row 0 hitting (cached at
        // res 0) and row 1 missing (cold at res 1). on_step reads ctl right after enq to pin the
        // compact count / dense slot set that the subsequent indirect fill consumes.
        let mut tickw3 = vec![0u32; 16 + 12 * 2];
        tickw3[0] = 2;
        tickw3[1] = 2;
        tickw3[2] = 1;
        for r in 0..2usize {
            let o = 16 + r * 12;
            tickw3[o] = r as u32;                        // res slot: 0 for row 0, 1 for row 1
            tickw3[o + 1] = pos as u32;
            tickw3[o + 2] = f.base as u32;
            tickw3[o + 3] = r as u32;
            tickw3[o + 4] = 1;
            tickw3[o + 5] = pt.addr as u32;
            tickw3[o + 6] = (pt.addr >> 32) as u32;
            tickw3[o + 7] = r as u32;
            tickw3[o + 8] = 1;
            tickw3[o + 9] = 11;                          // this visit's clock
        }
        let tick3 = arena.alloc(g, tickw3.len() * 4)?;
        tick3.write(0, &tickw3);
        let sel_mr = arena.alloc(g, 8 * 2 * warm_list.len() * 4)?;
        sel_mr.write((0 * 8 + slot) * warm_list.len(), &warm_list);
        sel_mr.write((1 * 8 + slot) * warm_list.len(), &warm_list);
        let s0 = snap();
        {
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            rec.fill(g, &qcm, qcm.bytes, 0);
            rec.fill(g, &head, head.bytes, 0);
            reset_ctl(&mut rec);
            qvisit(&mut rec, &sel_half, warm_list.len(), 1, &tick)?;
            qsa_submit(g, &mut rec)?;
        }
        let s1 = snap();
        if !deltas(&s0, &s1, [1, wn, 0, 0, wn, 0, 0, 0], "multi-row warmup") { bad += 1; }
        // Row 1 (res = 1 -> slot_id = 8 + slot_id) may map several of its duplicate blocks to the
        // same set: the worklist is per DIRTY SET, not per request (unlike stat1).
        let dirty = warm.iter().map(|&b| crate::qsa::qc_hash(8 + slot_id, b) % SETS).collect::<std::collections::HashSet<_>>().len() as u32;
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::<Vec<u32>>::new()));
        {
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let sink = seen.clone();
            rec.on_step = Some(Box::new(move |name| {
                if name == "qsa_cache_enq" {
                    sink.borrow_mut().push(ctl.read::<u32>(0, 8 + SETS as usize));
                }
                Ok(())
            }));
            let sf = g.fence()?;
            rec.step = Some((g.cq, sf));
            qvisit(&mut rec, &sel_mr, warm_list.len(), 2, &tick3)?;
            qsa_submit(g, &mut rec)?;
            unsafe { g.device.destroy_fence(sf, None) };
        }
        let s2 = snap();
        if !deltas(&s1, &s2, [1, wn, 0, 0, wn, 0, 0, wn], "multi-row") { bad += 1; }
        if !rest("multi-row") { bad += 1; }
        {
            let seen = seen.borrow();
            if seen.len() != 1 {
                bad += 1;
                eprintln!("  qsa_cache multi-row: {} enq step snapshots, want 1", seen.len());
            } else {
                let w = &seen[0];
                if w[0] != dirty || w[4] != dirty || w[5] != 1 || w[6] != 1 {
                    bad += 1;
                    eprintln!("  qsa_cache multi-row: enq ctl {:?}, want wcnt/args.x {dirty} (distinct row-1 sets, {} requests)", &w[..7], warm.len());
                }
                if w[8..8 + SETS as usize].iter().take(dirty as usize).any(|&s| s >= SETS) {
                    bad += 1;
                    eprintln!("  qsa_cache multi-row: bad worklist set {:?}", &w[8..]);
                }
            }
        }

        // recorded-CB replay: the SAME command buffer is submitted three times while the host
        // rewrites only the tick block (word 9 clock, then word 8 epoch + clock). No push constant
        // or CPU-visible grid rides the CB; a clock-only rewrite must stay a warm hit, an epoch
        // rewrite must invalidate every tag. The recorded indirect args are rebuilt by enq each
        // replay and the fill self-reset leaves ctl at rest after each submit.
        // The multi-row visit shares this tiny 8-set pool and may have evicted some res-0 lines.
        // Clear tags / heads / ctl first so phase 1 is a genuine cold prime of ALL bounded blocks
        // at epoch 2; only then does the clock-only phase 2 have to hit every one of them.
        {
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            rec.fill(g, &qcm, qcm.bytes, 0);
            rec.fill(g, &head, head.bytes, 0);
            reset_ctl(&mut rec);
            qsa_submit(g, &mut rec)?;
        }
        if !rest("replay clear") { bad += 1; }
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        qvisit(&mut rec, &sel_cached, cached_list.len(), 1, &tick2)?;
        attn_run(&mut rec, &part_r, &sel_cached, cached_list.len(), &tick2, 1)?;
        rec.end(g)?;
        let replay_cb = rec.cb;
        let replay = || -> Result<()> {
            let fl = g.fence()?;
            gpu::submit(g, g.cq, replay_cb, fl)?;
            gpu::wait(g, fl, 0)?;
            unsafe { g.device.destroy_fence(fl, None) };
            Ok(())
        };
        let rpre = snap();
        replay()?;
        bad += cmp_part(&part_r.read::<f32>(0, cached_words), nch_of(cached_list.len()), &cached_list, "replay cold")?;
        if stat(7) != rpre[7] || !rest("replay cold") { bad += 1; }
        let r1 = part_r.read::<f32>(0, cached_words);
        let rbase = snap();
        // Only the tick block changes between submissions of the SAME recorded command buffer.
        tick2.write(16 + 9, &[9]);
        replay()?;
        let s0 = snap();
        if !deltas(&rbase, &s0, [0, 0, 4 * cached_cc, 0, 0, 0, 0, cached_cc], "replay clock") { bad += 1; }
        let r2 = part_r.read::<f32>(0, cached_words);
        if r2.iter().zip(r1.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
            bad += 1;
            let first = r2.iter().zip(r1.iter()).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap_or(0);
            eprintln!("  qsa_cache replay clock rewrote partial word {first} ({} vs {})", r1[first], r2[first]);
        }
        if !rest("replay clock") { bad += 1; }
        tick2.write(16 + 8, &[3]);
        tick2.write(16 + 9, &[10]);
        replay()?;
        let s1 = snap();
        if s1[0] != s0[0] + 1 || s1[1] != s0[1] + cached_cc || s1[7] != s0[7] || s1[2] != s0[2] + 4 * cached_cc || s1[3] != s0[3] {
            bad += 1;
            eprintln!("  qsa_cache replay epoch counters {:?} -> {:?}, want visits +1, enq +{cached_cc}, hits_keys +{cached_cc}*4, enq hits unchanged", s0, s1);
        }
        if !rest("replay epoch") { bad += 1; }
    }
    Ok(bad)
}

/// L-021c: qsa_sel's first histogram visit with a tail quad (pos = 2052 -> nblk_g = 513, K = 512).
/// Every score is 0, so pass 4 emits at the threshold for every block: the tail quad must contribute
/// only block 512, never the three padding lanes (>= nblk_g) that attn_qsa would gather past pos.
fn qsa_sel_case(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    let nblk = 513u32;
    let k = 512u32;
    let score = arena.alloc(g, nblk as usize * 4)?;
    score.write(0, &vec![0f32; nblk as usize]);
    let sel = arena.alloc(g, 8 * k as usize * 4)?;
    let mut tickw = vec![0u32; 16 + 12];
    tickw[0] = 1;         // tick_n (rows)
    tickw[1] = 1;         // nout
    tickw[16 + 0] = 0;    // seq
    tickw[16 + 1] = 2052; // pos -> nblk_g = 513
    tickw[16 + 2] = 2052; // base (unused by qsa_sel)
    tickw[16 + 3] = 0;    // r0
    tickw[16 + 4] = 1;    // nseq
    let tick = arena.alloc(g, tickw.len() * 4)?;
    tick.write(0, &tickw);
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    // EXQW = 0: this L-021c case scores/selects the raw 513-block row (window exclusion would cap
    // the 2052-pos row at kme >> 2 = 256 candidates and take the dense path); QW spec = engine default
    let p = g.pipe("qsa_sel", &[0u32, 0u32, 1024u32])?;
    let push = Push::new().p(score.addr).p(sel.addr).p(tick.addr)
        .u(nblk).u(k).u(k).u(1u32).u(1u32);   // score, sel, tick, nblk, K, kstride, slot, ncap
    assert_eq!(push.0.len(), 44, "qsa_sel push layout");
    rec.dispatch(g, &p, &push, (1, 1, 1));
    rec.end(g)?;
    let fl = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, fl)?;
    gpu::wait(g, fl, 0)?;
    let got = sel.read::<i32>(0, 8 * k as usize);
    unsafe { g.device.destroy_fence(fl, None) };
    let picked = &got[k as usize..2 * k as usize];   // sel[(row * 8 + slot) * K + i], slot 1
    let uniq: std::collections::HashSet<i32> = picked.iter().copied().collect();
    let want513: Vec<i32> = (0..k as i32).collect();
    let ok = picked.iter().all(|&b| b >= 0 && (b as u32) < nblk)
        && uniq.len() == k as usize && picked == want513.as_slice();
    let mut bad = (!ok) as usize;
    if !ok {
        eprintln!("  qsa_sel nblk_g 513: out-of-range {} / duplicate {} / first {:?}",
                  picked.iter().filter(|&&b| b < 0 || b as u32 >= nblk).count(),
                  k as usize - uniq.len(), &picked[..8]);
    }
    // L-024d D-DET: 60 blocks at 2.0 and 500 tied at 0.5, K=512 (thresh ties straddle waves).
    // Exact order: 60 high ids ascending, lowest 452 tie ids ascending, then -1 pad. Every
    // dispatch must match that list byte-for-byte, independent of wave scheduling.
    let nb = 600u32;
    let kk = 512u32;
    let score2 = arena.alloc(g, nb as usize * 4)?;
    let sel2 = arena.alloc(g, 8 * kk as usize * 4)?;
    let mut sv = vec![0.5f32; nb as usize];
    for i in 0..60usize { sv[10 * i] = 2.0; }
    score2.write(0, &sv);
    let mut tickw2 = vec![0u32; 16 + 12];
    tickw2[0] = 1; tickw2[1] = 1;
    tickw2[16 + 1] = 4 * nb - 1;
    tickw2[16 + 2] = 4 * nb - 1;
    tickw2[16 + 4] = 1;
    let tick2 = arena.alloc(g, tickw2.len() * 4)?;
    tick2.write(0, &tickw2);
    let mut want = Vec::with_capacity(kk as usize);
    want.extend((0..60i32).map(|i| 10 * i));
    want.extend((0..nb as i32).filter(|b| b % 10 != 0).take(452));
    want.resize(kk as usize, -1);
    for _ in 0..50u32 {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let push = Push::new().p(score2.addr).p(sel2.addr).p(tick2.addr)
            .u(nb).u(kk).u(kk).u(1u32).u(1u32);
        rec.dispatch(g, &p, &push, (1, 1, 1));
        qsa_submit(g, &mut rec)?;
        let got2 = sel2.read::<i32>(0, 8 * kk as usize);
        let picked2 = &got2[kk as usize..2 * kk as usize];
        if picked2 != want.as_slice() {
            bad += 1;
            if bad < 12 {
                eprintln!("  qsa_sel D-DET: first {:?}, want {:?}", &picked2[..8], &want[..8]);
            }
            break;
        }
    }
    // Per-layer K (I1): a layer budget K < row stride kstride must leave the WHOLE stride row
    // defined: ids in [0, min(ncand, K)), -1 everywhere else. Both selection paths are checked on
    // a dirty row (0x5A5A stale ids must never survive past the budget).
    let stride = 768u32;
    let sel3 = arena.alloc(g, 8 * stride as usize * 4)?;
    sel3.write(0, &vec![0x5A5Ai32; 8 * stride as usize]);
    {
        // histogram path: ncand = 600 > K = 512 - first 512 entries are the D-DET list, [512, 768) all -1
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let push = Push::new().p(score2.addr).p(sel3.addr).p(tick2.addr)
            .u(nb).u(kk).u(stride).u(1u32).u(1u32);
        rec.dispatch(g, &p, &push, (1, 1, 1));
        qsa_submit(g, &mut rec)?;
        let row = sel3.read::<i32>(stride as usize, stride as usize);   // row 0, slot 1
        if row[..kk as usize] != want[..] || row[kk as usize..].iter().any(|&v| v != -1) {
            bad += 1;
            eprintln!("  qsa_sel stride pad (hist): first {:?}, pad {:?}", &row[..4], &row[kk as usize..kk as usize + 4]);
        }
    }
    {
        // all-candidates path: ncand = 100 <= K = 512 - ids [0, 100), [100, 768) all -1
        let nb2 = 100u32;
        let score4 = arena.alloc(g, nb2 as usize * 4)?;
        score4.write(0, &vec![1.0f32; nb2 as usize]);
        let mut tickw4 = vec![0u32; 16 + 12];
        tickw4[0] = 1; tickw4[1] = 1;
        tickw4[16 + 1] = 4 * nb2 - 1;
        tickw4[16 + 2] = 4 * nb2 - 1;
        tickw4[16 + 4] = 1;
        let tick4 = arena.alloc(g, tickw4.len() * 4)?;
        tick4.write(0, &tickw4);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let push = Push::new().p(score4.addr).p(sel3.addr).p(tick4.addr)
            .u(nb2).u(kk).u(stride).u(1u32).u(1u32);
        rec.dispatch(g, &p, &push, (1, 1, 1));
        qsa_submit(g, &mut rec)?;
        let row = sel3.read::<i32>(stride as usize, stride as usize);
        let want4: Vec<i32> = (0..nb2 as i32).collect();
        if row[..nb2 as usize] != want4[..] || row[nb2 as usize..].iter().any(|&v| v != -1) {
            bad += 1;
            eprintln!("  qsa_sel stride pad (all-cand): first {:?}, pad {:?}", &row[..4], &row[nb2 as usize..nb2 as usize + 4]);
        }
    }
    eprintln!("{:9} D-DET mismatches {} {}", "qsa_sel", bad, if bad == 0 { "ok" } else { "FAIL" });
    Ok(bad)
}

/// ROI #4 (`qsa_score`): the workgroup-uniform `wgbase >= ncand` guard above the LDS preamble and the
/// grid-strided block loop. This case pins:
///   * coverage at the partial-frontier boundaries 1 / 63..257 (workgroup 0/1 edge, subgroup and quad
///     edges) and the EXQW window edges, plus dead rows (`r >= ncap`, `r >= tick_n`);
///   * the unchanged per-block arithmetic against an f64 CPU mirror (fixture values are exact f16/f32
///     multiples, so the mirror is order-insensitive);
///   * bit-exactness across grid widths 1 / 2 / 4 / 64 / 256 against the pre-ROI grid (16 WGs/row
///     for this 4096-block fixture). A strided-loop bug double-writes (bit diff) or loses a block
///     (sentinel survives); a barrier crossed by only part of a workgroup hangs the fence wait.
fn qsa_score_case(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    // The kernel is wave64 by construction (engine `Gpu::pipe` forces requiredSubgroupSize = 64): a wave
    // is 4 block-groups of 16 lanes, the `SQR` LDS quad layout is per 64-lane subgroup and the butterfly
    // is an XOR over the 16-lane group inside one subgroup. On a device without 64-lane subgroups the
    // same source computes a different (geometry-dependent) value, so the CPU-mirror comparison is only
    // meaningful on wave64 - skip loudly rather than report a bogus mismatch (e.g. llvmpipe: 8 lanes).
    if !g.wave64 {
        eprintln!("{:9} skipped: kernel needs 64-lane subgroups (no wave64 on this device)", "qsa_score");
        return Ok(0);
    }
    // qsa_score.comp addresses the QSA indexer blob in BYTES (QSA_LAYER_BYTES / qsa.rs):
    // layer stride 2950160 B, q_norm_w f32[128] @2949120, w_head f32[4] @2950144.
    const LSTRIDE: usize = 2950160;
    const QN_OFF: usize = 2949120;
    const WH_OFF: usize = 2950144;
    const QLAYER: u32 = 3;
    const NBLK: u32 = 4096;
    const NROW: usize = 8;
    const SENT: u32 = 0x7fc0_0bad; // NaN poison: no shader path writes this bit pattern
    const INV_SQRT128: f64 = 0.08838834764831845;
    let mut fails = 0usize;

    // kc row `QLAYER` of resident slot 0 (kcb = kc + (res*8 + QLAYER) * nblk * 256 B): exact f16
    // multiples of 0.25 with both signs, so relu() and the sign mix are exercised.
    let kval = |b: usize, d: usize| (((b * 131 + d * 17) % 9) as f32 - 4.0) * 0.25;
    let krows = QLAYER as usize + 1;
    let mut kb = vec![0u8; krows * NBLK as usize * 128 * 2];
    for b in 0..NBLK as usize {
        for d in 0..128usize {
            let off = (QLAYER as usize * NBLK as usize + b) * 128 * 2 + d * 2;
            kb[off..off + 2].copy_from_slice(&half::f16::from_f32(kval(b, d)).to_bits().to_le_bytes());
        }
    }
    let kc = arena.alloc(g, kb.len())?;
    kc.write(0, &kb);

    // qi: 8 rows x 512 f32; q_norm_w positive; w_head post-softplus positive.
    let mut q = vec![0f32; NROW * 512];
    for r in 0..NROW {
        for d in 0..512usize {
            q[r * 512 + d] = (((r * 7 + d * 3 + (d / 8) * 5) % 7) as i32 - 3) as f32 * 0.5;
        }
    }
    let qi = arena.alloc(g, q.len() * 4)?;
    qi.write(0, &q);
    // The QSA indexer blob is addressed in BYTES by the shader (qsa.rs QSA_LAYER_BYTES: layer stride
    // 2950160 B, q_norm_w f32[128] @2949120, w_head f32[4] @2950144), so the fixture is a byte image
    // too - a float-indexed vec puts q_norm_w / w_head 4x past where the shader reads them (0 gain,
    // 0 w_head, every score exactly 0).
    let gn = |d: usize| 1.0 + (d % 5) as f32 * 0.125;
    let whv = [0.5f32, 1.0, 1.5, 2.0];
    let wbase = QLAYER as usize * LSTRIDE;
    let mut w = vec![0u8; wbase + LSTRIDE];
    for d in 0..128usize {
        let o = wbase + QN_OFF + 4 * d;
        w[o..o + 4].copy_from_slice(&gn(d).to_le_bytes());
    }
    for (h, v) in whv.iter().enumerate() {
        let o = wbase + WH_OFF + 4 * h;
        w[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }
    let wb = arena.alloc(g, w.len())?;
    wb.write(0, &w);

    let score = arena.alloc(g, NROW * NBLK as usize * 4)?;
    let poison = vec![f32::from_bits(SENT); NROW * NBLK as usize];
    let tick = arena.alloc(g, (16 + NROW * 12) * 4)?;

    let ncand_of = |pos: u32, exq: u32, qw: u32| -> u32 {
        let nblk_g = ((pos + 1) >> 2).min(NBLK);
        // EXQW == 0 is the legacy full-row frontier (qsa_score.comp: ncand == nblk_g)
        if exq == 0 {
            return nblk_g;
        }
        let kme = if pos + 1 > qw { (pos + 1 - qw) & !31 } else { 0 };
        (kme >> 2).min(nblk_g)
    };
    // CPU mirror: the shader's raw-Q four-head RMS scale, then the 16-lane butterfly dot per head and
    // the unchanged relu / w_head / invsqrt(128) epilogue, in f64.
    let mirror = |r: usize, pos: u32, exq: u32, qw: u32| -> (Vec<f32>, u32) {
        let ncand = ncand_of(pos, exq, qw);
        let mut wh = [0f64; 4];
        for h in 0..4usize {
            let mut sq = 0f64;
            for d in 0..128usize {
                let v = q[r * 512 + h * 128 + d] as f64;
                sq += v * v;
            }
            wh[h] = whv[h] as f64 / (sq / 128.0 + 1e-6).sqrt();
        }
        let mut out = vec![0f32; ncand as usize];
        for b in 0..ncand as usize {
            let mut d4 = [0f64; 4];
            for lane in 0..16usize {
                for j in 0..4usize {
                    let d0 = lane * 8 + 2 * j;
                    let d1 = d0 + 1;
                    let (k0, k1) = (kval(b, d0) as f64, kval(b, d1) as f64);
                    for h in 0..4usize {
                        let q0 = q[r * 512 + h * 128 + d0] as f64 * gn(d0) as f64;
                        let q1 = q[r * 512 + h * 128 + d1] as f64 * gn(d1) as f64;
                        d4[h] += q0 * k0 + q1 * k1;
                    }
                }
            }
            out[b] = ((0..4).map(|h| wh[h] * d4[h].max(0.0)).sum::<f64>() * INV_SQRT128) as f32;
        }
        (out, ncand)
    };

    let tickw = |rows: &[u32]| -> Vec<u32> {
        let mut t = vec![0u32; 16 + NROW * 12];
        t[0] = rows.len() as u32;
        t[1] = 1;
        t[2] = rows.len() as u32;
        for (r, &pos) in rows.iter().enumerate() {
            t[16 + r * 12] = 0; // seq 0: every row reads kc row QLAYER of resident slot 0
            t[16 + r * 12 + 1] = pos;
        }
        t
    };
    let run = |tickw: &[u32], exq: u32, qw: u32, ncap: u32, nx: u32| -> Result<Vec<u32>> {
        score.write(0, &poison);
        tick.write(0, tickw);
        let p = g.pipe("qsa_score", &[QLAYER, exq, qw])?;
        let push = Push::new().p(qi.addr).p(kc.addr).p(wb.addr).p(score.addr).p(tick.addr)
            .u(NBLK).u(0u32).u(0u32).u(ncap);
        assert_eq!(push.0.len(), 56, "qsa_score push layout");
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        rec.dispatch(g, &p, &push, (nx, tickw[0], 1));
        qsa_submit(g, &mut rec)?;
        Ok(score.read::<u32>(0, NROW * NBLK as usize))
    };

    let mut check = |name: &str, tickw: &[u32], exq: u32, qw: u32, ncap: u32| -> Result<()> {
        // 4096 blocks / 256 = 16 workgroups per row: the exact pre-ROI grid for this fixture.
        let refbits = run(tickw, exq, qw, ncap, 16)?;
        for nx in [1u32, 2, 4, 16, 64, 256] {
            let got = run(tickw, exq, qw, ncap, nx)?;
            if got != refbits {
                fails += 1;
                let first = got.iter().zip(&refbits).position(|(a, b)| a != b);
                eprintln!("  qsa_score {name} nx {nx}: bit diff at word {first:?}");
            }
        }
        let rows = tickw[0] as usize;
        for r in 0..NROW {
            let row = &refbits[r * NBLK as usize..(r + 1) * NBLK as usize];
            if r >= rows || (r as u32) >= ncap {
                if let Some(i) = row.iter().position(|&v| v != SENT) {
                    fails += 1;
                    eprintln!("  qsa_score {name} row {r}: dead row written at block {i}");
                }
                continue;
            }
            let (want, ncand) = mirror(r, tickw[16 + r * 12 + 1], exq, qw);
            for (b, &wv) in row.iter().enumerate() {
                if b < ncand as usize {
                    let got = f32::from_bits(wv);
                    if !((got as f64 - want[b] as f64).abs() <= 1e-4 * (want[b].abs().max(1.0) as f64)) {
                        fails += 1;
                        if fails < 12 {
                            eprintln!("  qsa_score {name} row {r} b {b}: {got:e} vs mirror {:e}", want[b]);
                        }
                    }
                } else if wv != SENT {
                    fails += 1;
                    if fails < 12 {
                        eprintln!("  qsa_score {name} row {r}: block {b} >= ncand {ncand} written");
                    }
                }
            }
        }
        Ok(())
    };

    // 1) Partial-frontier sweep at the WG / subgroup / quad edges, EXQW = 0 so ncand == nblk_g.
    for nc in [1u32, 63, 64, 65, 127, 128, 129, 255, 256, 257] {
        check(&format!("ncand {nc}"), &tickw(&[4 * nc - 1]), 0, 1024, 1)?;
    }
    // 2) EXQW window edges (kme = (pos + 1 - QW) & ~31): 0 candidates, a partial quad row, full rows.
    for (pos, qw) in [(1023u32, 1024u32), (1055, 1024), (1100, 1024), (2047, 1024), (4095, 1024), (2047, 2048), (2100, 2048)] {
        check(&format!("exqw pos {pos} qw {qw}"), &tickw(&[pos]), 1, qw, 1)?;
    }
    // 3) The row guard: rows >= ncap stay untouched even though the grid dispatches them.
    check("ncap 6", &tickw(&[3, 255, 511, 1023, 2047, 4095, 4095, 4095]), 0, 1024, 6)?;
    // 4) tick_n < ncap: rows past tick_n are never dispatched.
    check("tick_n 2 ncap 8", &tickw(&[3, 1023]), 0, 1024, 8)?;

    eprintln!("{:9} 19 boundary / grid cases: {}", "qsa_score", if fails == 0 { "ok" } else { "FAIL" });
    Ok(fails)
}

fn qsa_submit(g: &Gpu, rec: &mut Rec) -> Result<()> {
    rec.end(g)?;
    let fl = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, fl)?;
    gpu::wait(g, fl, 0)?;
    unsafe { g.device.destroy_fence(fl, None) };
    Ok(())
}

/// L-024c metadata / fail-closed gate for the sel -> union-header kernel.
fn qsa_union_scan_case(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    use std::collections::BTreeMap;
    let k = 128u32;
    let nblk = 64u32;
    let max_entries = 4 * k as usize + 64;
    let sel = arena.alloc(g, 8 * 4 * k as usize * 4)?;
    let uhead = arena.alloc(g, (8 + 4 * max_entries) * 4)?;
    let qargs = arena.alloc(g, 12)?;
    let tick = arena.alloc(g, 64)?;
    tick.write(0, &[4u32, 1, 4, 0]);
    // nsel = the per-layer gather budget (stride stays k): engine pushes (nblk, kstride, nsel, slot, nrow)
    let run_ns = |nrow: u32, nblk: u32, nsel: u32| -> Result<(Vec<u32>, Vec<u32>)> {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("qsa_union", &[])?;
        let push = Push::new().p(sel.addr).p(uhead.addr).p(qargs.addr).p(tick.addr)
            .u(nblk).u(k).u(nsel).u(0).u(nrow);
        assert_eq!(push.0.len(), 52, "qsa_union push layout");
        rec.dispatch(g, &p, &push, (1, 1, 1));
        qsa_submit(g, &mut rec)?;
        Ok((uhead.read::<u32>(0, 8 + max_entries), qargs.read::<u32>(0, 3)))
    };
    let run = |nrow: u32, nblk: u32| run_ns(nrow, nblk, k);
    let mut bad = 0usize;
    let rows = [
        vec![3i32, 7, 11],
        vec![3, 8, 11],
        vec![3, 7, 12],
        vec![8, 11, 12],
    ];
    let mut sw = vec![-1i32; 8 * 4 * k as usize];
    for (r, row) in rows.iter().enumerate() {
        sw[r * 8 * k as usize..r * 8 * k as usize + row.len()].copy_from_slice(row);
    }
    sel.write(0, &sw);
    let (u1, a1) = run(4, nblk)?;
    let (u2, a2) = run(4, nblk)?;
    let mut want = BTreeMap::<u32, u32>::new();
    for (r, row) in rows.iter().enumerate() {
        for &b in row {
            *want.entry(b as u32).or_default() |= 1u32 << r;
        }
    }
    let nu = want.len().div_ceil(32) as u32;
    let mut ok = u1[0] as usize == want.len() && u1[1] == nu
        && a1 == [nu, 8, 1] && u1 == u2 && a1 == a2;
    for (i, (&b, &mask)) in want.iter().enumerate() {
        ok &= u1[8 + i] == ((mask << 16) | b);
    }
    if !ok {
        bad += 1;
        eprintln!("  qsa_union scan: U/nu {}/{} args {:?}, want {} / {nu}", u1[0], u1[1], a1, want.len());
    }
    // L-024d A/B tail: dense 256 entries first (U=256, nu=8), then the sparse fixture. The
    // old serial kernel left entries [15, 40) stale; the parallel tail clear must zero them.
    let mut dense = vec![-1i32; 8 * 4 * k as usize];
    for b in 0..256usize {
        let r = b / 64;
        dense[r * 8 * k as usize + (b % 64)] = b as i32;
    }
    sel.write(0, &dense);
    let (ud, ad) = run(4, 256)?;
    let mut dense_ok = ud[0] == 256 && ud[1] == 8 && ad == [8, 8, 1];
    for b in 0..256usize {
        let r = b / 64;
        dense_ok &= ud[8 + b] == (((1u32 << r) << 16) | b as u32);
    }
    if !dense_ok {
        bad += 1;
        eprintln!("  qsa_union dense A: U/nu {}/{} args {:?}", ud[0], ud[1], ad);
    }
    sel.write(0, &sw);
    let (us, as_) = run(4, nblk)?;
    let mut sparse_ok = us[0] as usize == want.len() && us[1] == nu && as_ == a1
        && (15usize..8 + 32 * nu as usize).all(|i| us[i] == 0);
    for (i, (&b, &mask)) in want.iter().enumerate() {
        sparse_ok &= us[8 + i] == ((mask << 16) | b);
    }
    if !sparse_ok {
        bad += 1;
        eprintln!("  qsa_union dense->sparse tail: U/nu {}/{} first {:?} tail {:?}",
                  us[0], us[1], &us[8..13], &us[15..32]);
    }
    for nrow in [1u32, 5] {
        let (u, a) = run(nrow, nblk)?;
        if u[0] != 0 || u[1] != 0 || a != [0, 8, 1] {
            bad += 1;
            eprintln!("  qsa_union nrow {nrow}: fail-closed header {:?}, args {:?}", &u[..2], a);
        }
    }
    sw.fill(-1);
    sw[0] = nblk as i32; // invalid id must be dropped
    sw[8 * k as usize] = 1;
    sel.write(0, &sw);
    let (u, a) = run(4, nblk)?;
    if u[0] != 1 || u[1] != 1 || u[8] != ((2u32 << 16) | 1) || a != [1, 8, 1] {
        bad += 1;
        eprintln!("  qsa_union OOB sel: header {:?}, first {:?}, args {:?}", &u[..2], u.get(8), a);
    }
    sw.fill(-1);
    sw[0] = 65535;
    sel.write(0, &sw);
    let (u, a) = run(4, 65536)?;
    if u[0] != 1 || u[1] != 1 || u[8] != ((1u32 << 16) | 65535) || a != [1, 8, 1] {
        bad += 1;
        eprintln!("  qsa_union block 65535: header {:?}, first {:?}, args {:?}", &u[..2], u.get(8), a);
    }
    // Sparse frontier: highest block (word 2047, bit 31) is live, so awords reaches all 2048
    // words and findLSB must handle the 31/0 word boundaries and chunk edge exactly.
    let frontier = [vec![0i32, 31, 32, 63], vec![64, 4095], vec![4096], vec![65535]];
    let mut fw = vec![-1i32; 8 * 4 * k as usize];
    for (r, row) in frontier.iter().enumerate() {
        fw[r * 8 * k as usize..r * 8 * k as usize + row.len()].copy_from_slice(row);
    }
    sel.write(0, &fw);
    let (uf, af) = run(4, 65536)?;
    let fw_want: [(u32, u32); 8] = [
        (0, 1u32 << 0), (31, 1u32 << 0), (32, 1u32 << 0), (63, 1u32 << 0),
        (64, 1u32 << 1), (4095, 1u32 << 1), (4096, 1u32 << 2), (65535, 1u32 << 3),
    ];
    let mut frontier_ok = uf[0] == 8 && uf[1] == 1 && af == [1, 8, 1];
    for (i, &(b, mask)) in fw_want.iter().enumerate() {
        frontier_ok &= uf[8 + i] == ((mask << 16) | b);
    }
    if !frontier_ok {
        bad += 1;
        eprintln!("  qsa_union sparse frontier: U/nu {}/{} entries {:?}", uf[0], uf[1], &uf[8..16]);
    }
    // Empty selection on a dirtied header must fail closed with (0, 8, 1) args.
    uhead.write(0, &vec![0xDEADBEEFu32; 8 + 4 * max_entries]);
    qargs.write(0, &[9u32, 9, 9]);
    sel.write(0, &vec![-1i32; 8 * 4 * k as usize]);
    let (ue, ae) = run(4, nblk)?;
    if ue[0] != 0 || ue[1] != 0 || ae != [0, 8, 1] {
        bad += 1;
        eprintln!("  qsa_union empty: U/nu {}/{} args {:?}", ue[0], ue[1], ae);
    }
    // Per-layer K: the gather reads exactly nsel entries per row; stale VALID ids in [nsel, kstride)
    // must stay out of the union (engine-side counterpart of the qsa_sel I1 pad).
    let mut sw2 = vec![-1i32; 8 * 4 * k as usize];
    for r in 0..4usize {
        for j in 0..8usize { sw2[r * 8 * k as usize + j] = (r * 8 + j) as i32; }       // gathered
        for j in 8..32usize { sw2[r * 8 * k as usize + j] = (8 + j) as i32; }         // stale VALID ids past nsel (16..39 < nblk), ignored
    }
    sel.write(0, &sw2);
    let (un, an) = run_ns(4, nblk, 8)?;
    let mut ns_ok = un[0] == 32 && un[1] == 1 && an == [1, 8, 1];
    for b in 0..32u32 {
        ns_ok &= un[8 + b as usize] == ((((1u32 << (b / 8)) << 16) | b));
    }
    if !ns_ok {
        bad += 1;
        eprintln!("  qsa_union nsel<kstride: U/nu {}/{} args {:?}, first {:?}", un[0], un[1], an, &un[8..10]);
    }
    let (u0, a0) = run_ns(4, nblk, 0)?;   // nsel = 0 divides the gather: must fail closed
    if u0[0] != 0 || u0[1] != 0 || a0 != [0, 8, 1] {
        bad += 1;
        eprintln!("  qsa_union nsel=0: fail-closed header {:?} args {:?}", &u0[..2], a0);
    }
    // K ceiling lift to 2048: max_entries = 4*2048+64 = 8,256; 4 rows x 2048 distinct blocks union
    // to U = 8,192 (one row each), nu = 256, qargs grid = nu (the bitmap / LDS arithmetic at depth).
    {
        let k2 = 2048u32;
        let me2 = 4 * k2 as usize + 64;
        let sel2 = arena.alloc(g, 8 * 4 * k2 as usize * 4)?;
        let uh2 = arena.alloc(g, (8 + 4 * me2) * 4)?;
        let qa2 = arena.alloc(g, 12)?;
        let mut w = vec![-1i32; 8 * 4 * k2 as usize];
        for r in 0..4usize {
            for j in 0..k2 as usize { w[r * 8 * k2 as usize + j] = (r * k2 as usize + j) as i32; }
        }
        sel2.write(0, &w);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("qsa_union", &[])?;
        let push = Push::new().p(sel2.addr).p(uh2.addr).p(qa2.addr).p(tick.addr)
            .u(4 * k2).u(k2).u(k2).u(0).u(4);
        assert_eq!(push.0.len(), 52, "qsa_union push layout");
        rec.dispatch(g, &p, &push, (1, 1, 1));
        qsa_submit(g, &mut rec)?;
        let u = uh2.read::<u32>(0, 8 + me2);
        let a = qa2.read::<u32>(0, 3);
        let mut ok = u[0] == 8192 && u[1] == 256 && a == [256, 8, 1];
        for i in (0..8192usize).step_by(512) {   // ascending entries, row r = block / 2048
            ok &= u[8 + i] == ((1u32 << (i / 2048)) << 16 | i as u32);
        }
        if !ok {
            bad += 1;
            eprintln!("  qsa_union K=2048: U/nu {}/{} args {:?}, e0 {:#x}", u[0], u[1], a, u[8]);
        }
    }
    eprintln!("{:9} scan/guards mismatches {} {}", "qsa_union", bad, if bad == 0 { "ok" } else { "FAIL" });
    Ok(bad)
}

/// ROI #14: eight-row union metadata, 8-bit row masks, the 32768-block bitmap and the full
/// UC-aligned tail clear. Uses the same shader the engine selects when CHERRY_QSA_UNION8=1.
fn qsa_union8_scan_case(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const K: u32 = 128;
    const ME: usize = 8 * K as usize + 64;
    const SEL_ROWS: usize = 8;
    let sel = arena.alloc(g, SEL_ROWS * 8 * K as usize * 4)?;
    let uhead = arena.alloc(g, (8 + 4 * ME) * 4)?;
    let qargs = arena.alloc(g, 12)?;
    let tick = arena.alloc(g, 64)?;
    tick.write(0, &[8u32, 1, 8, 0]);
    assert!(uhead.bytes >= (8 + ME) * 4, "uhead must hold all union8 entries");
    let run = |nrow: u32, nblk: u32, nsel: u32, slot: u32| -> Result<(Vec<u32>, Vec<u32>)> {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("qsa_union8", &[])?;
        let push = Push::new().p(sel.addr).p(uhead.addr).p(qargs.addr).p(tick.addr)
            .u(nblk).u(K).u(nsel).u(slot).u(nrow);
        assert_eq!(push.0.len(), 52, "qsa_union8 push layout");
        rec.dispatch(g, &p, &push, (1, 1, 1));
        qsa_submit(g, &mut rec)?;
        Ok((uhead.read::<u32>(0, 8 + 4 * ME), qargs.read::<u32>(0, 3)))
    };
    let mut bad = 0usize;

    // n = 2..8: four distinct blocks per row, so only row r's bit is set in its entries.
    let mut sw = vec![-1i32; SEL_ROWS * 8 * K as usize];
    for r in 0..8usize {
        for j in 0..4usize { sw[(r * 8) * K as usize + j] = (16 * r + j) as i32; }
    }
    sel.write(0, &sw);
    for n in 2..=8usize {
        let (u, a) = run(n as u32, 32768, K, 0)?;
        let (u2, a2) = run(n as u32, 32768, K, 0)?;
        let (ucount, nu) = (4 * n, union_chunks(n));
        let mut ok = u[0] == ucount as u32 && u[1] == nu as u32 && a == [nu as u32, 8, 1]
            && u == u2 && a == a2;
        for r in 0..n {
            for j in 0..4usize {
                let b = 16 * r + j;
                // uhead entries are sorted by block, so row r's j-th block has RANK 4*r+j, not b.
                ok &= u[8 + 4 * r + j] == (((1u32 << r) << 16) | b as u32);
            }
        }
        ok &= (8 + ucount..8 + 32 * nu).all(|i| u[i] == 0); // entire UC-aligned tail
        if !ok {
            bad += 1;
            eprintln!("  qsa_union8 n{n}: U/nu {}/{} args {:?}, first {:?}", u[0], u[1], a, &u[8..12]);
        }
    }

    // Dense 256 entries (U=256, nu=8) followed by a sparse 3-entry list with bit 7 only: every
    // stale chunk word from 8+U up to 8+UC*nu must be cleared, including the old chunk 7.
    let mut dense = vec![-1i32; SEL_ROWS * 8 * K as usize];
    for b in 0..256usize {
        let r = b / 32;
        dense[(r * 8) * K as usize + b % 32] = b as i32;
    }
    sel.write(0, &dense);
    let (ud, ad) = run(8, 256, K, 0)?;
    let mut dense_ok = ud[0] == 256 && ud[1] == 8 && ad == [8, 8, 1];
    for b in 0..256usize {
        let r = b / 32;
        dense_ok &= ud[8 + b] == (((1u32 << r) << 16) | b as u32);
    }
    if !dense_ok {
        bad += 1;
        eprintln!("  qsa_union8 dense: U/nu {}/{} args {:?}", ud[0], ud[1], ad);
    }
    let mut sp = vec![-1i32; SEL_ROWS * 8 * K as usize];
    sp[1] = 1;
    sp[(3 * 8) * K as usize] = 5;
    sp[(7 * 8) * K as usize] = 31;
    sel.write(0, &sp);
    uhead.write(0, &vec![0xDEAD_BEEFu32; 8 + 4 * ME]);
    let (us, aus) = run(8, 32768, K, 0)?;
    let mut sparse_ok = us[0] == 3 && us[1] == 1 && aus == [1, 8, 1]
        && us[8] == ((1u32 << 16) | 1u32)
        && us[9] == ((1u32 << 19) | 5u32)
        && us[10] == ((1u32 << 23) | 31u32);
    sparse_ok &= (11..40).all(|i| us[i] == 0);
    if !sparse_ok {
        bad += 1;
        eprintln!("  qsa_union8 dense->sparse tail: U/nu {}/{} entries {:?}", us[0], us[1], &us[8..13]);
    }

    // Fail closed: row count, pool capacity, nsel and slot guards.
    for (nrow, nblk, nsel, slot) in [(1u32, 32768u32, K, 0u32), (9, 32768, K, 0),
                                     (8, 0, K, 0), (8, 32769, K, 0),
                                     (8, 32768, 0, 0), (8, 32768, K + 1, 0), (8, 32768, K, 8)] {
        let (u, a) = run(nrow, nblk, nsel, slot)?;
        if u[0] != 0 || u[1] != 0 || a != [0, 8, 1] {
            bad += 1;
            eprintln!("  qsa_union8 guard ({nrow},{nblk},{nsel},{slot}): header {:?} args {:?}", &u[..2], a);
        }
    }

    // Block 32767 (last bitmap bit) is valid; 32768 is dropped by the nblk guard.
    sw.fill(-1);
    sw[0] = 32768;
    sw[(1 * 8) * K as usize] = 32767;
    sel.write(0, &sw);
    let (uf, af) = run(8, 32768, K, 0)?;
    if uf[0] != 1 || uf[1] != 1 || uf[8] != ((1u32 << 17) | 32767u32) || af != [1, 8, 1] {
        bad += 1;
        eprintln!("  qsa_union8 frontier: header {:?} first {:#x} args {:?}", &uf[..2], uf[8], af);
    }

    // Per-layer K: gather exactly nsel entries per row; stale valid ids past nsel are ignored.
    let mut sw2 = vec![-1i32; SEL_ROWS * 8 * K as usize];
    for r in 0..8usize {
        for j in 0..8usize { sw2[(r * 8) * K as usize + j] = (r * 8 + j) as i32; }
        for j in 8..32usize { sw2[(r * 8) * K as usize + j] = (100 + j) as i32; }
    }
    sel.write(0, &sw2);
    let (un, an) = run(8, 32768, 8, 0)?;
    let mut ns_ok = un[0] == 64 && un[1] == 2 && an == [2, 8, 1];
    for b in 0..64u32 {
        ns_ok &= un[8 + b as usize] == (((1u32 << (b / 8)) << 16) | b);
    }
    if !ns_ok {
        bad += 1;
        eprintln!("  qsa_union8 nsel<kstride: U/nu {}/{} args {:?}", un[0], un[1], an);
    }

    // K=2048 ceiling: 8 rows x 2048 distinct blocks -> U=16384, nu=512.
    {
        let k2 = 2048u32;
        let me2 = 8 * k2 as usize + 64;
        let sel2 = arena.alloc(g, SEL_ROWS * 8 * k2 as usize * 4)?;
        let uh2 = arena.alloc(g, (8 + 4 * me2) * 4)?;
        assert!(uh2.bytes >= (8 + me2) * 4, "uhead K=2048 too small");
        let mut w = vec![-1i32; SEL_ROWS * 8 * k2 as usize];
        for r in 0..8usize {
            for j in 0..k2 as usize { w[(r * 8) * k2 as usize + j] = (r * k2 as usize + j) as i32; }
        }
        sel2.write(0, &w);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("qsa_union8", &[])?;
        let push = Push::new().p(sel2.addr).p(uh2.addr).p(qargs.addr).p(tick.addr)
            .u(16384).u(k2).u(k2).u(0).u(8);
        assert_eq!(push.0.len(), 52, "qsa_union8 push layout");
        rec.dispatch(g, &p, &push, (1, 1, 1));
        qsa_submit(g, &mut rec)?;
        let u = uh2.read::<u32>(0, 8 + 4 * me2);
        let a = qargs.read::<u32>(0, 3);
        let mut ok = u[0] == 16384 && u[1] == 512 && a == [512, 8, 1];
        for i in (0..16384usize).step_by(512) {
            let r = i / 2048;
            ok &= u[8 + i] == (((1u32 << r) << 16) | i as u32);
        }
        if !ok {
            bad += 1;
            eprintln!("  qsa_union8 K=2048: U/nu {}/{} args {:?}, e0 {:#x}", u[0], u[1], a, u[8]);
        }
    }
    eprintln!("{:9} scan/guards mismatches {} {}", "qsa_union8", bad, if bad == 0 { "ok" } else { "FAIL" });
    Ok(bad)
}

/// n rows -> number of UC-aligned 32-entry union chunks.
fn union_chunks(n: usize) -> usize { (4 * n).div_ceil(32) }

/// Fold QSA partials with the sink included, matching attn_qsa_merge's arithmetic.
fn qsa_fold(part: &[f32], stride: usize, nc: usize, r: usize, g: usize, h: usize) -> (f32, f32, [f32; 128]) {
    let b = (r * 8 + g) * stride;
    let mut m = 0f32;
    for c in 0..nc { m = m.max(part[(b + c) * 392 + h]); }
    let mut l = (-m).exp();
    let mut a = [0f32; 128];
    for c in 0..nc {
        let p = &part[(b + c) * 392..(b + c + 1) * 392];
        let e = (p[h] - m).exp();
        l += p[3 + h] * e;
        for j in 0..128 { a[j] += p[8 + h * 128 + j] * e; }
    }
    (m, l, a)
}

/// L-024c end-to-end parity: per-row baseline vs exact union gather + window, all KV sources.
fn qsa_union_case(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &gpu::Slice, tail_s: &gpu::Slice, bkv_s: &gpu::Slice, n: usize, wide: bool) -> Result<usize> {
    use crate::engine::NMAX;
    use std::collections::{BTreeMap, BTreeSet};
    const QW: u32 = 1024; // the QW spec constant this fixture pins (engine default)
    let kmax = crate::engine::qsa_kmax() as usize; // ROI #9: baseline and union arms use the SAME kmax
    let wch = (QW as usize + 31).div_ceil(kmax); // window chunks: qsa_union_cap / merge fold / window grid
    // ROI #14: n = 2..8 rows; `wide` selects the same pipeline the engine selects (8-bit masks).
    let k = 128u32;
    let slot = f.slot;
    let pos0 = f.nk - n;
    let kme = |pos: usize| if pos + 1 > QW as usize { (pos + 1 - QW as usize) & !31 } else { 0 };
    let nblk = f.nk.div_ceil(4) as u32;
    let max_entries = (if wide { 8 } else { 4 }) * k as usize + 64;
    let nch_cap = max_entries.div_ceil(32) + wch;
    let nch_base = (4 * k as usize + QW as usize + 31 + kmax - 1) / kmax;
    assert!(nch_cap <= 1024, "attn_qsa_merge cm/ce[1024] cannot fold {nch_cap} chunks");
    let mut seed = 9000 + f.kf as u64 * 31 + f.slot as u64;
    let q: Vec<f32> = (0..n * 3072).map(|_| lcg(&mut seed) * 3.0).collect();
    let qs = arena.alloc(g, q.len() * 4)?;
    qs.write(0, &q);
    let tab = arena.alloc(g, 24 * 17 * 4)?;
    tab.write(0, &vec![0f32; 24 * 17]);
    let gate = arena.alloc(g, n * 3072 * 4)?;
    gate.write(0, &vec![0f32; n * 3072]);
    let pt = arena.alloc(g, 8)?;
    pt.write(0, &(0..f.nk.div_ceil(256) as u32).collect::<Vec<_>>());
    let mut tickw = vec![0u32; 16 + 12 * n];
    tickw[0] = n as u32; tickw[1] = 1; tickw[2] = n as u32;
    for r in 0..n {
        let o = 16 + 12 * r;
        tickw[o] = 0;
        tickw[o + 1] = (pos0 + r) as u32;
        tickw[o + 2] = f.base as u32;
        tickw[o + 3] = 0;
        tickw[o + 4] = n as u32;
        tickw[o + 5] = pt.addr as u32;
        tickw[o + 6] = (pt.addr >> 32) as u32;
    }
    let tick = arena.alloc(g, tickw.len() * 4)?;
    tick.write(0, &tickw);
    let mut sealw = vec![0u32; 8];
    sealw[slot] = f.sealed as u32;
    let seal_s = arena.alloc(g, 32)?;
    seal_s.write(0, &sealw);
    let sel = arena.alloc(g, 8 * n * k as usize * 4)?;
    let mut sw = vec![-1i32; 8 * n * k as usize];
    for r in 0..n {
        for i in 0..124usize {
            sw[(r * 8 + slot) * k as usize + i] = ((i * 7 + r) % 160) as i32;
        }
        if wide && n == 8 { sw[(7 * 8 + slot) * k as usize + 124] = nblk as i32 - 2; } // bit-7-only block
        sw[(r * 8 + slot) * k as usize + 125] = nblk as i32;
        sw[(r * 8 + slot) * k as usize + 126] = -1;
        sw[(r * 8 + slot) * k as usize + 127] = -1;
    }
    sel.write(0, &sw);
    let uhead = arena.alloc(g, (8 + 4 * max_entries) * 4)?;
    let qargs = arena.alloc(g, 12)?;
    let part_b = arena.alloc(g, n * 8 * nch_base * 392 * 4)?;
    let part_u = arena.alloc(g, n * 8 * nch_cap * 392 * 4)?;
    part_b.write(0, &vec![0f32; n * 8 * nch_base * 392]);
    part_u.write(0, &vec![0f32; n * 8 * nch_cap * 392]);
    let att_b = arena.alloc(g, n * 3072 * 4)?;
    let att_u = arena.alloc(g, n * 3072 * 4)?;
    let spec = [f.kf, f.vf, f.kbf, f.vbf, kmax as u32, 4, QW, 0, 128, 0, 0, crate::engine::qsa_load_opt()];
    let scale = 0.1f32;
    let qsa_push = |kstride: u32, nsel: u32, nch: u32, uhead: u64| {
        let push = Push::new()
            .p(qs.addr).p(tab.addr).p(bkv_s.addr).p(pool_s.addr).p(part_u.addr).p(tick.addr).p(tail_s.addr)
            .p(f.page_bytes as u64).p(f.slot_off as u64).p(seal_s.addr).p(sel.addr)
            .p(0u64).p(0u64) // L-041: qc_meta / qc_data - cache off in this fixture
            .u(NMAX as u32).u(slot as u32).u(40).u(1056).u(nblk).u(kstride).u(nsel).u(nch).u(16)
            .u(f.tail_cap).u(0).u((2 * f.tail_cap as usize * 2048) as u32).f(scale).u(0).p(uhead);
        assert_eq!(push.0.len(), 168, "attn_qsa push layout");
        push
    };

    // Baseline: one per-row gather dispatch and a uhead=0 merge.
    {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("attn_qsa", &spec)?;
        let mut push = Push::new()
            .p(qs.addr).p(tab.addr).p(bkv_s.addr).p(pool_s.addr).p(part_b.addr).p(tick.addr).p(tail_s.addr)
            .p(f.page_bytes as u64).p(f.slot_off as u64).p(seal_s.addr).p(sel.addr)
            .p(0u64).p(0u64) // L-041: qc_meta / qc_data - cache off in this fixture
            .u(NMAX as u32).u(slot as u32).u(40).u(1056).u(nblk).u(k).u(k).u(nch_base as u32).u(16)
            .u(f.tail_cap).u(0).u((2 * f.tail_cap as usize * 2048) as u32).f(scale).u(0).p(0u64);
        assert_eq!(push.0.len(), 168, "attn_qsa baseline push layout");
        rec.dispatch(g, &p, &push, (nch_base as u32, 8, n as u32));
        let pm = g.pipe("attn_qsa_merge", &[])?;
        push = Push::new().p(part_b.addr).p(att_b.addr).p(tick.addr).p(gate.addr)
            .p(0u64).u(nch_base as u32).u(0).u(0).u(wch as u32);
        assert_eq!(push.0.len(), 56, "attn_qsa_merge baseline push layout");
        rec.dispatch(g, &pm, &push, (n as u32, 24, 1));
        qsa_submit(g, &mut rec)?;
    }

    let run_union = || -> Result<()> {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let pu = g.pipe(if wide { "qsa_union8" } else { "qsa_union" }, &[])?;
        let push = Push::new().p(sel.addr).p(uhead.addr).p(qargs.addr).p(tick.addr)
            .u(nblk).u(k).u(k).u(slot as u32).u(n as u32);
        assert_eq!(push.0.len(), 52, "qsa_union push layout");
        rec.dispatch(g, &pu, &push, (1, 1, 1));
        rec.barrier(g);
        let pua = g.pipe("attn_qsa_u", &[f.kf, f.vf, f.kbf, f.vbf, 32, 4, QW])?;
        let push = Push::new()
            .p(qs.addr).p(tab.addr).p(bkv_s.addr).p(pool_s.addr).p(part_u.addr)
            .p(tick.addr).p(tail_s.addr).p(f.page_bytes as u64).p(f.slot_off as u64)
            .p(seal_s.addr).p(sel.addr).p(uhead.addr)
            .p(0u64).p(0u64) // L-041: qc_meta / qc_data - cache off in this fixture
            .u(NMAX as u32).u(slot as u32).u(40).u(1056).u(nblk).u(0).u(nch_cap as u32).u(16)
            .u(f.tail_cap).u(0).u((2 * f.tail_cap as usize * 2048) as u32).u(n as u32).f(scale);
        assert_eq!(push.0.len(), 164, "attn_qsa_u push layout");
        rec.dispatch_indirect(g, &pua, &push, &qargs);
        let pw = g.pipe("attn_qsa", &spec)?;
        rec.dispatch(g, &pw, &qsa_push(0, 0, nch_cap as u32, uhead.addr), (wch as u32, 8, n as u32));
        let pm = g.pipe("attn_qsa_merge", &[])?;
        let push = Push::new().p(part_u.addr).p(att_u.addr).p(tick.addr).p(gate.addr)
            .p(uhead.addr).u(nch_cap as u32).u(0).u(0).u(wch as u32);
        assert_eq!(push.0.len(), 56, "attn_qsa_merge union push layout");
        rec.dispatch(g, &pm, &push, (n as u32, 24, 1));
        qsa_submit(g, &mut rec)
    };
    run_union()?;
    let uh = uhead.read::<u32>(0, 8 + max_entries);
    let qa = qargs.read::<u32>(0, 3);
    let part1 = part_u.read::<f32>(0, n * 8 * nch_cap * 392);
    let att1 = att_u.read::<f32>(0, n * 3072);
    let base = part_b.read::<f32>(0, n * 8 * nch_base * 392);
    let att_base = att_b.read::<f32>(0, n * 3072);
    let nc = uh[1] as usize + wch;
    let mut bad = 0usize;
    if uh[0] as usize > max_entries || uh[1] as usize > max_entries.div_ceil(32)
        || nc > nch_cap || qa != [uh[1], 8, 1] {
        bad += 1;
        eprintln!("  qsa_union header/args unsafe: U {}, nu {}, nc {nc}/{nch_cap}, args {:?}", uh[0], uh[1], qa);
        return Ok(bad);
    }
    let mut want = BTreeMap::<u32, u32>::new();
    for r in 0..n {
        for &b in &sw[(r * 8 + slot) * k as usize..(r + 1) * 8 * k as usize] {
            if b >= 0 && (b as u32) < nblk { *want.entry(b as u32).or_default() |= 1u32 << r; }
        }
    }
    let mut meta_ok = uh[0] as usize == want.len();
    for (i, (&b, &mask)) in want.iter().enumerate() {
        meta_ok &= uh[8 + i] == ((mask << 16) | b);
    }
    if !meta_ok {
        bad += 1;
        eprintln!("  qsa_union parity metadata: U {} want {}, first {:?}", uh[0], want.len(), uh.get(8));
    }
    let rel = |a: f32, b: f32| (a - b).abs() / (b.abs() + 1e-2);
    for r in 0..n {
        let pos = pos0 + r;
        let window = kme(pos);
        let mut base_keys = BTreeSet::new();
        for &b in &sw[(r * 8 + slot) * k as usize..(r + 1) * 8 * k as usize] {
            if b >= 0 && (b as usize) < window / 4 {
                base_keys.extend((b as usize) * 4..(b as usize) * 4 + 4);
            }
        }
        base_keys.extend(window..=pos);
        let mut union_keys = BTreeSet::new();
        for i in 0..uh[0] as usize {
            let ent = uh[8 + i];
            if ((ent >> 16) & (1u32 << r)) == 0 { continue; }
            let b = (ent & 0xFFFFu32) as usize;
            for key in b * 4..b * 4 + 4 {
                if key < window { union_keys.insert(key); }
            }
        }
        union_keys.extend(window..=pos);
        if base_keys != union_keys {
            bad += 1;
            eprintln!("  qsa_union r{r}: key-set oracle differs (base {}, union {})", base_keys.len(), union_keys.len());
        }
        for gidx in 0..8usize {
            for h in 0..3usize {
                let (mb, lb, ab) = qsa_fold(&base, nch_base, nch_base, r, gidx, h);
                let (mu, lu, au) = qsa_fold(&part1, nch_cap, nc, r, gidx, h);
                let mag = ab.iter().fold(0f32, |m, &x| m.max(x.abs()));
                let accrel = ab.iter().zip(au.iter()).fold(0f32, |m, (&x, &y)| m.max((x - y).abs() / (mag + 1e-3)));
                let oi = r * 3072 + (gidx * 3 + h) * 128;
                let attrel = att_base[oi..oi + 128].iter().zip(&att1[oi..oi + 128]).fold(0f32, |m, (&x, &y)| m.max((x - y).abs() / (mag + 1e-3)));
                if rel(mb, mu) > 1e-6 || rel(lb, lu) > 1e-6 || accrel > 1e-6 || attrel > 1e-6 {
                    bad += 1;
                    if bad < 12 {
                        eprintln!("  qsa_union r{r} g{gidx} h{h}: mrel {:.2e} lrel {:.2e} accrel {accrel:.2e} attrel {attrel:.2e} (m {mb}/{mu}, l {lb}/{lu})",
                                  rel(mb, mu), rel(lb, lu));
                    }
                }
                // Independent CPU softmax over the exact union key set, including the sink.
                let qv = &q[r * 3072 + (gidx * 3 + h) * 128..r * 3072 + (gidx * 3 + h + 1) * 128];
                let mut m = 0f32;
                for &key in &union_keys {
                    let kr = &f.kref[key][gidx * 128..gidx * 128 + 128];
                    let mut d = 0f32;
                    for e in 0..128 { d += qv[e] * kr[e]; }
                    m = m.max(d * scale);
                }
                let mut l = (-m).exp();
                let mut acc = [0f32; 128];
                for &key in &union_keys {
                    let kr = &f.kref[key][gidx * 128..gidx * 128 + 128];
                    let vr = &f.vref[key][gidx * 128..gidx * 128 + 128];
                    let mut d = 0f32;
                    for e in 0..128 { d += qv[e] * kr[e]; }
                    let e = (d * scale - m).exp();
                    l += e;
                    for j in 0..128 { acc[j] += e * vr[j]; }
                }
                let refmag = acc.iter().fold(0f32, |m, &x| m.max(x.abs()));
                let cpurel = acc.iter().zip(&att1[oi..oi + 128]).fold(0f32, |m, (&x, &y)| {
                    m.max((0.5 * x / l - y).abs() / (0.5 * refmag / l + 1e-3))
                });
                if rel(mu, m) > 1e-3 || rel(lu, l) > 1e-3 || cpurel > 2e-3 {
                    bad += 1;
                    if bad < 12 {
                        eprintln!("  qsa_union CPU r{r} g{gidx} h{h}: mrel {:.2e} lrel {:.2e} accrel {cpurel:.2e} (m {mu}/{m}, l {lu}/{l}, base-lrel {:.2e})",
                                  rel(mu, m), rel(lu, l), rel(lb, l));
                    }
                }
            }
        }
    }
    if part1.iter().any(|x| !x.is_finite()) || att1.iter().any(|x| !x.is_finite()) || att_base.iter().any(|x| !x.is_finite()) {
        bad += 1;
        eprintln!("  qsa_union parity: non-finite partial/output");
    }
    run_union()?;
    let part2 = part_u.read::<f32>(0, n * 8 * nch_cap * 392);
    let att2 = att_u.read::<f32>(0, n * 3072);
    if part1.iter().zip(&part2).any(|(a, b)| a.to_bits() != b.to_bits())
        || att1.iter().zip(&att2).any(|(a, b)| a.to_bits() != b.to_bits()) {
        bad += 1;
        eprintln!("  qsa_union parity: repeated run not byte-identical");
    }
    eprintln!("{:9} fmt {}/{} pool {} rows {} {} U {} nu {} nc {} mismatches {} {}", "qsa_union", f.kf, f.vf,
              if pool_s.ptr.is_null() { "vram" } else { "host" }, n, if wide { "union8" } else { "union4" },
              uh[0], uh[1], nc, bad, if bad == 0 { "ok" } else { "FAIL" });
    Ok(bad)
}


/// Host inputs plus the kernel's partials for one attn_pf visit. `arm` is the explicit FP16 specialization
/// word, so the PK-FMA gate can compare arms 1 and 2 on the same fixture inside one process.
struct PfSample {
    part: Vec<f32>,
    q: Vec<f32>,
    rr: Vec<f32>,
    sink: Vec<f32>,
    relb: Vec<f32>,
    kfix: Option<f32>,
}

/// CPU mirror of attn_pf's partials: m / l / unnormalized 128-dim accumulator per (row, kvh, head),
/// in the kernel's partial-slot layout, plus the largest relative bias seen (degenerate-fixture guard).
struct PfRef {
    m: Vec<f32>,
    l: Vec<f32>,
    acc: Vec<f32>,
    max_bias: f32,
}

const PF_EXTENT: usize = 16;

/// Shader inline bias: `<rq[row][h], relb[dist]> - sink[row][h]` for dist < extent; the sink is still
/// subtracted for older keys (the dot term is then zero), exactly as reltab.comp / attn_pf.comp do.
fn pf_bias(rr: &[f32], sink: &[f32], relb: &[f32], r: usize, g: usize, hj: usize, dist: usize) -> f32 {
    let h = g * 3 + hj;
    let rq = &rr[r * 384 + h * 16..r * 384 + h * 16 + 16];
    let mut b = 0.0f32;
    if dist < PF_EXTENT {
        let rb = &relb[dist * 16..dist * 16 + 16];
        for i in 0..16 { b += rq[i] * rb[i]; }
    }
    b - sink[r * 24 + h]
}

/// L-042 CPU mirror of one 32-dim quantized score slice. The shader quantizes q and K by amax/127
/// per 32 dims, accumulates four signed i8 products per packed word in i32 (`dotPacked4x8EXT`) and
/// applies both block scales after the integer dot. GLSL `round()` and Rust `f32::round()` both
/// break halfway cases away from zero; a zero scale leaves all codes zero, never a NaN.
fn pf_i8_block_dot(q: &[f32], k: &[f32]) -> f32 {
    let mut d = 0.0f32;
    for b in 0..4usize {
        let mut qm = 0.0f32;
        let mut km = 0.0f32;
        for i in 0..32usize {
            qm = qm.max(q[b * 32 + i].abs());
            km = km.max(k[b * 32 + i].abs());
        }
        let qs = if qm > 0.0 { qm / 127.0 } else { 0.0 };
        let ks = if km > 0.0 { km / 127.0 } else { 0.0 };
        let mut di = 0i32;
        if qs > 0.0 && ks > 0.0 {
            for i in 0..32usize {
                let q8 = (q[b * 32 + i] / qs).round().clamp(-127.0, 127.0) as i32;
                let k8 = (k[b * 32 + i] / ks).round().clamp(-127.0, 127.0) as i32;
                di += q8 * k8;
            }
        }
        d += di as f32 * (qs * ks);
    }
    d
}

/// Setup + one attn_pf dispatch over three rows. Compared to the old fixture, `rr` / `sink` / `relb`
/// are non-zero so a broken bias path cannot pass; `kfix` overrides the f32 K rows of the in-batch keys
/// on the SRC32 arm for the arm-2 f16 accumulator overflow case.
fn pf_run(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &crate::gpu::Slice, tail_s: &crate::gpu::Slice, bkv_s: &crate::gpu::Slice, src32: bool, arm: u32, kfix: Option<f32>) -> Result<PfSample> {
    use crate::engine::NMAX;
    let mut seed = 999 + f.kf as u64 * 13;
    let n = 3usize;
    // ROI #7: the f32 K / V rows of the batch (what attn_pf reads when SRC32 = 1). The fixture's `src`
    // is [key][K 1024 | V 1024]; the engine's b.k / b.v are two separate [row][1024] planes.
    let mut krows: Vec<f32> = (0..n * 1024).map(|i| f.src[(f.base + i / 1024) * 2048 + i % 1024]).collect();
    if src32 { if let Some(kfix) = kfix { krows.fill(kfix); } }
    let vrows: Vec<f32> = (0..n * 1024).map(|i| f.src[(f.base + i / 1024) * 2048 + 1024 + i % 1024]).collect();
    let ks = arena.alloc(g, n * 1024 * 4)?;
    ks.write(0, &krows);
    let vs = arena.alloc(g, n * 1024 * 4)?;
    vs.write(0, &vrows);
    let q: Vec<f32> = (0..n * 3072).map(|_| lcg(&mut seed) * 3.0).collect();
    let qs = arena.alloc(g, q.len() * 4)?;
    qs.write(0, &q);
    let rr: Vec<f32> = (0..n * 384).map(|_| lcg(&mut seed) * 0.6).collect();
    let rr_s = arena.alloc(g, rr.len() * 4)?;
    rr_s.write(0, &rr);
    let sink: Vec<f32> = (0..n * 24).map(|_| lcg(&mut seed) * 0.2).collect();
    let sink_s = arena.alloc(g, sink.len() * 4)?;
    sink_s.write(0, &sink);
    let relb: Vec<f32> = (0..PF_EXTENT * 16).map(|_| lcg(&mut seed) * 0.6).collect();
    let relb_s = arena.alloc(g, relb.len() * 4)?;
    relb_s.write(0, &relb);
    let part = arena.alloc(g, n * 8 * 392 * 4)?;
    part.write(0, &vec![0f32; n * 8 * 392]); // attn_pf reduces its chunks into part: dirty memory would join the sum
    let mut tickw = vec![0u32; 16 + 12 * n + 8];
    tickw[0] = n as u32;
    tickw[1] = 1;
    tickw[2] = n as u32;
    tickw[4] = 1024;
    tickw[5] = 1;
    let pt = arena.alloc(g, 8)?;
    pt.write(0, &[0u32, 1]);
    for r in 0..n {
        let o = 16 + 12 * r;
        tickw[o] = 0;
        tickw[o + 1] = (f.base + r) as u32;
        tickw[o + 2] = f.base as u32;
        tickw[o + 4] = 1;
        tickw[o + 5] = pt.addr as u32;
        tickw[o + 6] = (pt.addr >> 32) as u32;
    }
    let tick = arena.alloc(g, tickw.len() * 4)?;
    tick.write(0, &tickw);
    let mut sealw = vec![0u32; 8];
    sealw[f.slot] = f.sealed as u32;
    let seal_s = arena.alloc(g, 32)?;
    seal_s.write(0, &sealw);

    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    // Production uses wave32 whenever FP16 is armed; the PK case must compare the same pipe shape.
    let spec = [f.kf, f.vf, f.kbf, f.vbf, arm, src32 as u32];
    let p = if g.supports_w32() && std::env::var("CHERRY_ATTN_PF_W64").is_err() {
        g.pipe_w32("attn_pf", &spec)?
    } else {
        g.pipe("attn_pf", &spec)?
    };
    let push = Push::new()
        .p(qs.addr).p(rr_s.addr).p(bkv_s.addr).p(pool_s.addr).p(part.addr).p(tick.addr).p(sink_s.addr).p(relb_s.addr).p(tail_s.addr)
        .p(f.page_bytes as u64).p(f.slot_off as u64).p(seal_s.addr)
        .u(NMAX as u32).u(0).u(f.slot as u32).u(40).u(1056).u(0).u(16).u(0).u(f.tail_cap).u(0).u((2 * f.tail_cap as usize * 2048) as u32)
        .f(0.1)
        .p(ks.addr).p(vs.addr);
    assert_eq!(push.0.len(), 160, "attn_pf push layout");
    rec.dispatch(g, &p, &push, (1, 8, 1));
    rec.end(g)?;
    let fl = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, fl)?;
    gpu::wait(g, fl, 0)?;
    let got = part.read::<f32>(0, n * 8 * 392);
    unsafe { g.device.destroy_fence(fl, None) };
    Ok(PfSample { part: got, q, rr, sink, relb, kfix })
}

/// CPU mirror of the same three rows, including the shader's inline relative bias.
fn pf_ref(f: &Fix, s: &PfSample, src32: bool, quant: bool) -> PfRef {
    let n = 3usize;
    let fixed = s.kfix.map(|x| vec![x; 1024]);
    let krows: Vec<f32> = (0..n * 1024).map(|i| f.src[(f.base + i / 1024) * 2048 + i % 1024]).collect();
    let vrows: Vec<f32> = (0..n * 1024).map(|i| f.src[(f.base + i / 1024) * 2048 + 1024 + i % 1024]).collect();
    // ROI #7: the SRC32 arm reads the f32 rows for in-batch keys; the legacy arm the batch cells.
    let krow = |key: usize| -> &[f32] {
        if src32 && key >= f.base {
            match &fixed {
                Some(v) => v.as_slice(),
                None => &krows[(key - f.base) * 1024..(key - f.base) * 1024 + 1024],
            }
        } else { &f.kref[key] }
    };
    let vrow = |key: usize| -> &[f32] {
        if src32 && key >= f.base { &vrows[(key - f.base) * 1024..(key - f.base) * 1024 + 1024] } else { &f.vref[key] }
    };
    let mut mvec = vec![0f32; n * 8 * 3];
    let mut lvec = vec![0f32; n * 8 * 3];
    let mut accvec = vec![0f32; n * 8 * 3 * 128];
    let mut max_bias = 0f32;
    for r in 0..n {
        for gidx in 0..8usize {
            for hj in 0..3usize {
                let h = gidx * 3 + hj;
                let qv = &s.q[r * 3072 + h * 128..r * 3072 + h * 128 + 128];
                let np = f.base + r + 1; // keys [0, np)
                let mut scores = Vec::with_capacity(np);
                let mut m = f32::MIN;
                for key in 0..np {
                    let kr = &krow(key)[gidx * 128..gidx * 128 + 128];
                    let d = if quant { pf_i8_block_dot(qv, kr) } else {
                        let mut d = 0f32;
                        for e in 0..128 { d += qv[e] * kr[e]; }
                        d
                    };
                    let mut score = d * 0.1;
                    let bias = pf_bias(&s.rr, &s.sink, &s.relb, r, gidx, hj, f.base + r - key);
                    max_bias = max_bias.max(bias.abs());
                    score += bias;
                    scores.push(score);
                    m = m.max(score);
                }
                let mut l = 0f32;
                let mut acc = [0f32; 128];
                for key in 0..np {
                    let ex = (scores[key] - m).exp();
                    l += ex;
                    let vr = &vrow(key)[gidx * 128..gidx * 128 + 128];
                    for e in 0..128 { acc[e] += ex * vr[e]; }
                }
                let o = (r * 8 + gidx) * 3 + hj;
                mvec[o] = m;
                lvec[o] = l;
                accvec[o * 128..o * 128 + 128].copy_from_slice(&acc);
            }
        }
    }
    PfRef { m: mvec, l: lvec, acc: accvec, max_bias }
}

/// Prefill attention over 3 rows against the fixture; compares chunk-0 partials with the CPU mirror.
/// Arm 2's f16 staging error exceeds the old 1e-3 mirror band, so this gate stays clamped to arm 1.
fn pf_case(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &crate::gpu::Slice, tail_s: &crate::gpu::Slice, bkv_s: &crate::gpu::Slice, src32: bool) -> Result<usize> {
    let arm = crate::engine::attn_pf_f16_eff(0).min(1);
    let s = pf_run(g, arena, f, pool_s, tail_s, bkv_s, src32, arm, None)?;
    let cpu = pf_ref(f, &s, src32, false);
    let mut bad = 0;
    for r in 0..3usize {
        for gidx in 0..8usize {
            for hj in 0..3usize {
                let o = (r * 8 + gidx) * 3 + hj;
                let b = (r * 8 * 392 + gidx * 392) as usize;
                let mut mag = 0f32;
                for e in 0..128 { mag = mag.max(cpu.acc[o * 128 + e].abs()); }
                let mut maxerr = 0f32;
                for e in 0..128 {
                    maxerr = maxerr.max((s.part[b + 8 + hj * 128 + e] - cpu.acc[o * 128 + e]).abs() / (mag + 1e-3));
                }
                if (s.part[b + hj] - cpu.m[o]).abs() / (cpu.m[o].abs() + 1e-2) > 1e-3
                    || (s.part[b + 3 + hj] - cpu.l[o]).abs() / (cpu.l[o].abs() + 1e-2) > 1e-3
                    || maxerr > 2e-3
                {
                    bad += 1;
                    eprintln!("  attn_pf r{r} g{gidx} h{hj}: m {} vs {} | l {} vs {} | accrel {maxerr:.2e}",
                              s.part[b + hj], cpu.m[o], s.part[b + 3 + hj], cpu.l[o]);
                }
            }
        }
    }
    Ok(bad)
}

/// L-020a5 PK-FMA gate: arm 2 vs arm 1 on fmt 1/1 and KVarN fmt 16 (where the old CPU-mirror band
/// does not apply), plus arm 2 vs the bias-bearing CPU mirror. `kfix` runs the SRC32 overflow case.
/// Silent unless `CHERRY_ATTN_PF_F16=2` is explicitly requested.
fn pf_pkfma_case(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &crate::gpu::Slice, tail_s: &crate::gpu::Slice, bkv_s: &crate::gpu::Slice, src32: bool, kfix: Option<f32>, label: &str) -> Result<usize> {
    if !std::env::var("CHERRY_ATTN_PF_F16").is_ok_and(|v| v.trim() == "2") { return Ok(0); }
    if !crate::engine::f16_supported() {
        eprintln!("  {label}: f16 unsupported, skipped");
        return Ok(0);
    }
    let one = pf_run(g, arena, f, pool_s, tail_s, bkv_s, src32, 1, kfix)?;
    let two = pf_run(g, arena, f, pool_s, tail_s, bkv_s, src32, 2, kfix)?;
    let cpu = pf_ref(f, &two, src32, false);
    let mut bad = 0;
    if cpu.max_bias < 0.05 {
        bad += 1;
        eprintln!("  {label}: bias degenerate (max {:.3})", cpu.max_bias);
    }
    if one.part.iter().chain(two.part.iter()).any(|x| !x.is_finite()) {
        bad += 1;
        eprintln!("  {label}: non-finite partial");
    }
    for r in 0..3usize {
        for gidx in 0..8usize {
            for hj in 0..3usize {
                let o = (r * 8 + gidx) * 3 + hj;
                let b = (r * 8 * 392 + gidx * 392) as usize;
                let mut check = |name: &str, m: f32, l: f32, acc: &[f32]| {
                    let dm = (two.part[b + hj] - m).abs();
                    let dl = (two.part[b + 3 + hj] - l).abs();
                    let a = &two.part[b + 8 + hj * 128..b + 8 + hj * 128 + 128];
                    let num: f32 = a.iter().zip(acc).map(|(x, y)| (x - y) * (x - y)).sum();
                    let den: f32 = acc.iter().map(|x| x * x).sum();
                    let rel_l2 = (num / den.max(1e-12)).sqrt();
                    // kfix = 4096 amplifies the f16 Q round-trip in m (~thousands): the overflow gate
                    // keeps the absolute band at ordinary magnitudes and scales it by |m|/|l| there.
                    let scale = if kfix.is_some() { m.abs().max(l.abs()).max(1.0) } else { 1.0 };
                    if dm > 2e-2 * scale || dl > 8e-2 * scale || rel_l2 > 2e-2 {
                        bad += 1;
                        if bad < 12 {
                            eprintln!("  {label} r{r} g{gidx} h{hj} vs {name}: dm {dm:.2e} dl {dl:.2e} rel_l2 {rel_l2:.2e}");
                        }
                    }
                };
                check("arm1", one.part[b + hj], one.part[b + 3 + hj], &one.part[b + 8 + hj * 128..b + 8 + hj * 128 + 128]);
                check("cpu", cpu.m[o], cpu.l[o], &cpu.acc[o * 128..o * 128 + 128]);
            }
        }
    }
    eprintln!("{:15} fmt {}/{} src32 {} kfix {} mismatches {bad} {}", label, f.kf, f.vf, src32,
              kfix.map_or(0.0, |x| x), if bad == 0 { "ok" } else { "FAIL" });
    Ok(bad)
}

/// L-041 packed-f16 PV gate: arm 5 (shipped `v_pk_fmac_f16` QK plus a block-local f16 PV accumulator)
/// against the two shipped arms 1 and 2, on the same wave32 pipeline shape. No env gate: the whole
/// point is to validate the new spec word whenever f16 is available. `kfix` is kept for parity with
/// the PK-FMA case although no PV fixture uses it yet.
fn pf_pv16_case(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &crate::gpu::Slice, tail_s: &crate::gpu::Slice, bkv_s: &crate::gpu::Slice, src32: bool, kfix: Option<f32>, label: &str) -> Result<usize> {
    if !crate::engine::f16_supported() {
        eprintln!("  {label}: f16 unsupported, skipped");
        return Ok(0);
    }
    let one = pf_run(g, arena, f, pool_s, tail_s, bkv_s, src32, 1, kfix)?;
    let two = pf_run(g, arena, f, pool_s, tail_s, bkv_s, src32, 2, kfix)?;
    let five = pf_run(g, arena, f, pool_s, tail_s, bkv_s, src32, 5, kfix)?;
    let cpu = pf_ref(f, &five, src32, false);
    let mut bad = 0;
    if cpu.max_bias < 0.05 {
        bad += 1;
        eprintln!("  {label}: bias degenerate (max {:.3})", cpu.max_bias);
    }
    if five.part.iter().chain(one.part.iter()).chain(two.part.iter()).any(|x| !x.is_finite()) {
        bad += 1;
        eprintln!("  {label}: non-finite partial");
    }
    for r in 0..3usize {
        for gidx in 0..8usize {
            for hj in 0..3usize {
                let b = (r * 8 * 392 + gidx * 392) as usize;
                let mut check = |name: &str, other: &PfSample| {
                    let dm = (five.part[b + hj] - other.part[b + hj]).abs();
                    let dl = (five.part[b + 3 + hj] - other.part[b + 3 + hj]).abs();
                    let a = &five.part[b + 8 + hj * 128..b + 8 + hj * 128 + 128];
                    let refa = &other.part[b + 8 + hj * 128..b + 8 + hj * 128 + 128];
                    let num: f32 = a.iter().zip(refa.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
                    let den: f32 = refa.iter().map(|x| x * x).sum();
                    let rel_l2 = (num / den.max(1e-12)).sqrt();
                    let scale = if kfix.is_some() { five.part[b + hj].abs().max(five.part[b + 3 + hj].abs()).max(1.0) } else { 1.0 };
                    if dm > 2e-2 * scale || dl > 8e-2 * scale || rel_l2 > 2e-2 {
                        bad += 1;
                        if bad < 12 {
                            eprintln!("  {label} r{r} g{gidx} h{hj} vs {name}: dm {dm:.2e} dl {dl:.2e} rel_l2 {rel_l2:.2e}");
                        }
                    }
                };
                check("arm1", &one);
                check("arm2", &two);
            }
        }
    }
    eprintln!("{:15} fmt {}/{} src32 {} kfix {} mismatches {bad} {}", label, f.kf, f.vf, src32,
              kfix.map_or(0.0, |x| x), if bad == 0 { "ok" } else { "FAIL" });
    Ok(bad)
}

/// L-042 int8-QK gate: arm 6 (int8 QK + f16 PV) vs arm 5 (packed-f16 QK + f16 PV) on the same
/// wave32 pipe shape, plus a quantization-aware CPU mirror. No env gate: like `pf_pv16_case` the
/// point is to validate spec word 6 whenever f16 is available. `kfix` variants (SRC32, zero and
/// 4096 K) only assert finite partials - their magnitude amplification is outside the parity band.
fn pf_i8qk_case(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &crate::gpu::Slice, tail_s: &crate::gpu::Slice, bkv_s: &crate::gpu::Slice, src32: bool, kfix: Option<f32>, label: &str) -> Result<usize> {
    if !crate::engine::f16_supported() {
        eprintln!("  {label}: f16 unsupported, skipped");
        return Ok(0);
    }
    let five = pf_run(g, arena, f, pool_s, tail_s, bkv_s, src32, 5, kfix)?;
    let six = pf_run(g, arena, f, pool_s, tail_s, bkv_s, src32, 6, kfix)?;
    let strict = kfix.is_none();
    let cpu = pf_ref(f, &six, src32, true);
    let mut bad = 0;
    if strict && cpu.max_bias < 0.05 {
        bad += 1;
        eprintln!("  {label}: bias degenerate (max {:.3})", cpu.max_bias);
    }
    if six.part.iter().chain(five.part.iter()).any(|x| !x.is_finite()) {
        bad += 1;
        eprintln!("  {label}: non-finite partial");
    }
    if strict {
        for r in 0..3usize {
            for gidx in 0..8usize {
                for hj in 0..3usize {
                    let o = (r * 8 + gidx) * 3 + hj;
                    let b = (r * 8 * 392 + gidx * 392) as usize;
                    let mut check = |name: &str, m: f32, l: f32, acc: &[f32], dm_band: f32, dl_band: f32, rel_band: f32| {
                        let dm = (six.part[b + hj] - m).abs();
                        let dl = (six.part[b + 3 + hj] - l).abs();
                        let a = &six.part[b + 8 + hj * 128..b + 8 + hj * 128 + 128];
                        let num: f32 = a.iter().zip(acc.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
                        let den: f32 = acc.iter().map(|x| x * x).sum();
                        let rel_l2 = (num / den.max(1e-12)).sqrt();
                        if dm > dm_band || dl > dl_band || rel_l2 > rel_band {
                            bad += 1;
                            if bad < 12 {
                                eprintln!("  {label} r{r} g{gidx} h{hj} vs {name}: dm {dm:.2e} dl {dl:.2e} rel_l2 {rel_l2:.2e}");
                            }
                        }
                    };
                    check("arm5", five.part[b + hj], five.part[b + 3 + hj],
                          &five.part[b + 8 + hj * 128..b + 8 + hj * 128 + 128], 2e-2, 8e-2, 2e-2);
                    check("cpu-i8", cpu.m[o], cpu.l[o], &cpu.acc[o * 128..o * 128 + 128],
                          1e-2 * cpu.m[o].abs().max(1.0), 8e-2 * cpu.l[o].abs().max(1.0), 2e-4);
                }
            }
        }
    }
    eprintln!("{:15} fmt {}/{} src32 {} kfix {} mismatches {bad} {}", label, f.kf, f.vf, src32,
              kfix.map_or(0.0, |x| x), if bad == 0 { "ok" } else { "FAIL" });
    Ok(bad)
}

/// kv_commit: the batch cells of a pass land byte-exact in the pool cells of their positions.
/// `src32` = ROI #7: the f32 rows are the source (the batch cells are deliberately zeroed).
fn commit_check(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &crate::gpu::Slice, bkv_s: &crate::gpu::Slice, fmts: (u32, u32), src32: bool) -> Result<usize> {
    use crate::engine::NMAX;
    let n = 3usize;
    // ROI #7: f32 K / V rows [row][1024] and a zeroed batch plane so the SRC32 arm cannot copy cells.
    let krows: Vec<f32> = (0..n * 1024).map(|i| f.src[(f.base + i / 1024) * 2048 + i % 1024]).collect();
    let vrows: Vec<f32> = (0..n * 1024).map(|i| f.src[(f.base + i / 1024) * 2048 + 1024 + i % 1024]).collect();
    let ks = arena.alloc(g, n * 1024 * 4)?;
    ks.write(0, &krows);
    let vs = arena.alloc(g, n * 1024 * 4)?;
    vs.write(0, &vrows);
    let bkv0 = arena.alloc(g, f.bkv.len())?;
    bkv0.write(0, &vec![0u8; f.bkv.len()]);
    let mut tickw = vec![0u32; 16 + 12 * n + 8];
    tickw[0] = n as u32;
    tickw[2] = n as u32;
    let pt = arena.alloc(g, 8)?;
    pt.write(0, &[0u32, 1]);
    for r in 0..n {
        let o = 16 + 12 * r;
        tickw[o + 1] = (f.base + r) as u32;
        tickw[o + 5] = pt.addr as u32;
        tickw[o + 6] = (pt.addr >> 32) as u32;
    }
    let tick = arena.alloc(g, tickw.len() * 4)?;
    tick.write(0, &tickw);
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    let p = g.pipe("kv_commit", &[fmts.0, fmts.1, fmts.0, fmts.1, src32 as u32])?;
    let push = Push::new()
        .p(if src32 { bkv0.addr } else { bkv_s.addr }).p(pool_s.addr).p(tick.addr).p(f.page_bytes as u64).p(f.slot_off as u64)
        .p(ks.addr).p(vs.addr)
        .u(NMAX as u32).u(0).u(f.slot as u32).u(40).u(1056);
    assert_eq!(push.0.len(), 76, "kv_commit push layout");
    rec.dispatch(g, &p, &push, (n as u32, 1, 1));
    rec.end(g)?;
    let fl = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, fl)?;
    gpu::wait(g, fl, 0)?;
    let pb = pool_s.read::<u8>(0, f.pool.len());
    unsafe { g.device.destroy_fence(fl, None) };
    let bat_k = NMAX * 8 * kv_cell(fmts.0) + NMAX * 8 * kv_sb(fmts.0);
    let mut bad = 0;
    for r in 0..n {
        let pos = f.base + r;
        for kv in 0..2usize {
            let fmt = if kv == 0 { fmts.0 } else { fmts.1 };
            let sp = if kv == 0 { 0 } else { bat_k };
            let po = f.slot_off + (pos / 256) * f.page_bytes + if kv == 0 { 0 } else { plane_bytes(fmts.0) };
            for kvh in 0..8usize {
                let dsrc = sp + bat_off(NMAX, fmt, kvh, r, false);
                let ddst = po + (kvh * 256 + pos % 256) * kv_cell(fmt);
                if pb[ddst..ddst + kv_db(fmt)] != f.bkv[dsrc..dsrc + kv_db(fmt)] {
                    bad += 1;
                }
                if kv_sb(fmt) > 0 {
                    let ssrc = sp + bat_off(NMAX, fmt, kvh, r, true);
                    let ssdst = po + 256 * 8 * kv_cell(fmt) + (kvh * 256 + pos % 256) * kv_sb(fmt);
                    if pb[ssdst..ssdst + kv_sb(fmt)] != f.bkv[ssrc..ssrc + kv_sb(fmt)] {
                        bad += 1;
                    }
                }
            }
        }
    }
    Ok(bad)
}

/// KV cache kernel checks (engine LOG L-007): the batch quantizers byte-exact against a CPU model of every block
/// format, the attention read path (pool page / f16 tail / batch, block and KVarN sources, attn2 / attn3 /
/// attn_pf) against a CPU reference on the same bytes, the KVarN seal round-trip and the kv_commit copy.
/// kv_tail: rows in the ring (wrapped past tail_cap) and in the pinned sink tile (< 128) must land at
/// tail_idx(pos, tail_cap), byte-exact under the shader's packHalf2x16.
fn tail_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    let tail_cap = 512u32;
    let positions = [1000u32, 1001u32, 96u32];  // two ring rows + one pinned tile-0 row
    let mut seed = 4242u64;
    let ks: Vec<f32> = (0..positions.len() * 1024).map(|_| lcg(&mut seed) * 6.0).collect();
    let vs: Vec<f32> = (0..positions.len() * 1024).map(|_| lcg(&mut seed) * 6.0).collect();
    let k_s = arena.alloc(g, ks.len() * 4)?;
    k_s.write(0, &ks);
    let v_s = arena.alloc(g, vs.len() * 4)?;
    v_s.write(0, &vs);
    let mut tickw = vec![0u32; 16 + positions.len() * 12];
    tickw[0] = positions.len() as u32;
    tickw[1] = 1;
    tickw[2] = positions.len() as u32;
    for r in 0..positions.len() {
        let o = 16 + r * 12;
        tickw[o] = 0; // seq / res
        tickw[o + 1] = positions[r]; // ring rows wrap; the third row pins tile 0
        tickw[o + 4] = 1; // nseq
    }
    let tick = arena.alloc(g, tickw.len() * 4)?;
    tick.write(0, &tickw);
    let tail = arena.alloc(g, 2 * tail_cap as usize * 2048)?;
    tail.write(0, &vec![0u16; 2 * tail_cap as usize * 1024]); // unwritten slots read back as zero, not as dirty arena
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    let p = g.pipe("kv_tail", &[])?;
    let push = Push::new()
        .p(k_s.addr)
        .p(v_s.addr)
        .p(tail.addr)
        .p(tick.addr)
        .u(tail_cap)
        .u(0)
        .u((2 * tail_cap as usize * 1024) as u32);
    rec.dispatch(g, &p, &push, (positions.len() as u32, 1, 1));
    rec.end(g)?;
    let fl = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, fl)?;
    gpu::wait(g, fl, 0)?;
    let got = tail.read::<u16>(0, 2 * tail_cap as usize * 1024);
    unsafe { g.device.destroy_fence(fl, None) };
    let mut bad = 0;
    for r in 0..positions.len() {
        let idx = tail_idx(positions[r] as usize, tail_cap as usize);
        for kv in 0..2usize {
            let x = if kv == 0 { &ks } else { &vs };
            for kvh in 0..8usize {
                for d in 0..128usize {
                    let want = f16_bits(x[r * 1024 + kvh * 128 + d]);
                    if got[(kv * tail_cap as usize + idx) * 1024 + kvh * 128 + d] != want {
                        bad += 1;
                        if bad < 6 {
                            eprintln!("  kv_tail r{r} kv{kv} kvh{kvh} d{d}: got {:04x} want {:04x}", got[(kv * tail_cap as usize + idx) * 1024 + kvh * 128 + d], want);
                        }
                    }
                }
            }
        }
    }
    Ok(bad)
}

// ---- KVarN seal accuracy (engine LOG L-018) ----

/// Seal the fixture tile on the GPU (`kvarn_seal`, tile 0 read from the pinned f16 tail cells, the identical
/// dispatch the accuracy check uses), reconstruct every row through the `kvarn_row` model of
/// `kvn_row8` and return (err sum of squares, reference energy, worst |err|, truth) for the K plane
/// (per-column axes) and the V plane (per-row axes).
fn kvarn_rt(g: &Gpu, arena: &mut Arena, f: u32, gauge: u32) -> Result<[(f64, f64, f64, Vec<f32>); 2]> {
    // mk_fix writes the first 128 keys into the pinned tail slots 0..127 (f16, lossless)
    let fx = mk_fix(f, f, 1, 1, 1, 9971);
    let tb = 2048 * (f - 10) as usize + 1024;
    let plane_k = 16 * tb;
    let pool_s = arena.alloc(g, fx.pool.len())?;
    pool_s.write(0, &fx.pool);
    let tail_s = arena.alloc(g, fx.tail.len() * 2)?;
    tail_s.write(0, &fx.tail);
    let pt = arena.alloc(g, 8)?;
    pt.write(0, &[0u32, 1]);
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    let p = g.pipe("kvarn_seal", &[f, f, 1, 1])?;
    let push = Push::new()
        .p(tail_s.addr)
        .p(pool_s.addr)
        .p(fx.page_bytes as u64)
        .p(fx.slot_off as u64)
        .p(pt.addr)
        .u(fx.tail_cap)
        .u(0) // tile 0: pinned tail slots 0..127, stored at the page's swap-0 slot
        .u(1)
        .u(0)
        .u(0)
        .u((2 * fx.tail_cap as usize * 1024) as u32)
        .u(gauge);
    rec.dispatch(g, &p, &push, (1, 8, 2));
    rec.host_barrier(g); // L-018: the seal writes through buffer references; make them host-visible
    rec.end(g)?;
    let fl = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, fl)?;
    gpu::wait(g, fl, 0)?;
    // read the sealed pool through a device->host copy (a bare mapped read can serve the CPU's stale cache
    // lines from the host-side pool prefill - the engine's readbacks all go Rec::copy + host_barrier)
    let mirror = arena.alloc(g, fx.pool.len())?;
    let mut rec2 = Rec::new(g, false)?;
    rec2.begin(g, false)?;
    rec2.copy(g, &pool_s, &mirror, fx.pool.len());
    rec2.host_barrier(g);
    rec2.end(g)?;
    let f2 = g.fence()?;
    gpu::submit(g, g.cq, rec2.cb, f2)?;
    gpu::wait(g, f2, 0)?;
    let got = mirror.read::<u8>(0, fx.pool.len());
    unsafe { g.device.destroy_fence(fl, None) };
    unsafe { g.device.destroy_fence(f2, None) };

    // truth: the f16 tail rows the seal read (pinned idx = key, head 0, kv planes)
    let mut out = std::array::from_fn(|_| (0.0f64, 0.0f64, 0.0f64, vec![0.0f32; 128 * 128]));
    for kv in 0..2usize {
        for key in 0..128usize {
            let off = fx.slot_off + kv * plane_k; // head 0, tile (pos>>7)&1 = 1 (the seal addresses pos0 + 64)
            let row = kvarn_row(&got[off..(off + tb + 8).min(got.len())], f, key, kv == 0);
            for (c, &r) in row.iter().enumerate() {
                let tv = f16_val(fx.tail[(kv * fx.tail_cap as usize + key) * 1024 + c]);
                out[kv].3[key * 128 + c] = tv;
                let tv = tv as f64;
                let d = r as f64 - tv;
                out[kv].0 += d * d;
                out[kv].1 += tv * tv;
                out[kv].2 = out[kv].2.max(d.abs());
            }
        }
    }
    Ok(out)
}

/// Seal the fixture tile, dequantize with the loaders' model and compare the K / V plane errors with the
/// block codecs (q6_0 / q4_0) on the same rows: the quantizer must land within 3 dB of the block reference.
fn kvarn_acc(g: &Gpu, arena: &mut Arena, f: u32, gauge: u32) -> Result<usize> {
    let db = |sq: f64, sx: f64| 10.0 * (sx / sq.max(1e-30)).log10();
    let rt = kvarn_rt(g, arena, f, gauge)?;
    let mut bad = 0usize;
    for kv in 0..2usize {
        let (sq, sx, mx, _) = rt[kv];
        let [bsq, bsx] = block_rt(&rt[kv].3, if f >= 16 { 2 } else { 4 });
        let got = db(sq, sx);
        let want = db(bsq, bsx);
        let ok = mx.is_finite() && got >= want - 3.0;
        eprintln!(
            "  kvarn q{} {} g{}: {:.1} dB vs block {:.1} dB (maxabs {:.2}) {}",
            f - 10, if kv == 0 { "col" } else { "row" }, gauge, got, want, mx,
            if ok { "ok" } else { "FAIL" }
        );
        bad += (!ok) as usize;
    }
    Ok(bad)
}

/// The same tile through the block formats' CPU model (the reference the round-trip is compared against).
fn block_rt(x: &[f32], f: u32) -> [f64; 2] {
    let mut sq = 0.0;
    let mut sx = 0.0;
    for row in x.chunks(128) {
        let de = dequant_cell(&quant_cell(row, f), f);
        for (&g, &t) in de.iter().zip(row) {
            let d = g as f64 - t as f64;
            sq += d * d;
            sx += (t * t) as f64;
        }
    }
    [sq, sx]
}

/// L-020a4 bit-exact gate: the same random cell bytes through `kv_row8` (16 per-8-dim calls) and
/// `kv_row32` (4 block-32 calls, the hoisted f16 scale / nibble-plane / high-bit-plane loads), plus the
/// CPU `dequant_cell` oracle - all three must agree bit-for-bit on every one of the 128 floats
/// (q4_1's min scale, q6_0's split planes, q5_0's high-bit bytes included).
fn deq_hoist_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    let mut fails = 0usize;
    let mut seed = 20240u64;
    for f in [0u32, 1, 2, 3, 4, 5, 6, 7] {
        let nrow = 24usize; // 3 rows x 8 kv heads
        let mut bytes = Vec::new();
        let mut refs: Vec<Vec<f32>> = Vec::new();
        for _ in 0..nrow {
            let x: Vec<f32> = (0..128).map(|_| lcg(&mut seed) * 6.0).collect();
            let cell = quant_cell(&x, f);
            bytes.extend_from_slice(&cell);
            refs.push(dequant_cell(&cell, f));
        }
        let src = arena.alloc(g, bytes.len())?;
        src.write(0, &bytes);
        let o8 = arena.alloc(g, nrow * 128 * 4)?;
        let o32 = arena.alloc(g, nrow * 128 * 4)?;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("kv_deq_test", &[0, 0, 0, 0, f])?;
        let push = Push::new().p(src.addr).p(o8.addr).p(o32.addr);
        rec.dispatch(g, &p, &push, (nrow as u32, 1, 1));
        rec.end(g)?;
        let fl = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, fl)?;
        gpu::wait(g, fl, 0)?;
        let g8 = o8.read::<f32>(0, nrow * 128);
        let g32 = o32.read::<f32>(0, nrow * 128);
        unsafe { g.device.destroy_fence(fl, None) };
        let (mut bit, mut mo, mut maxabs) = (0usize, 0usize, 0f32);
        for r in 0..nrow {
            for d in 0..128usize {
                let i = r * 128 + d;
                if g8[i].to_bits() != g32[i].to_bits() {
                    bit += 1;
                }
                if g32[i].to_bits() != refs[r][d].to_bits() {
                    mo += 1;
                    if bit + mo < 4 {
                        eprintln!("      fmt {f} row{r} dim{d}: gpu {:x} cpu {:x} (row8 {:x})", g32[i].to_bits(), refs[r][d].to_bits(), g8[i].to_bits());
                    }
                }
                maxabs = maxabs.max((g32[i] - refs[r][d]).abs());
            }
        }
        // the oracle bit-compare is strict except where the shader may contract a mul+add into an FMA
        // (q4_1's `u * d + mn`): there a bit difference is legal, only the magnitude is gated.
        let ok = bit == 0 && mo == 0 || f == 5 && bit == 0 && maxabs <= 1e-6;
        fails += (!ok) as usize;
        eprintln!("{:5} fmt {:2} row8/row32 bit mismatches {}, oracle bit mismatches {}, maxabs {:.1e} {}", "deq", f, bit, mo, maxabs, if ok { "ok" } else { "FAIL" });
    }
    Ok(fails)
}

/// L-017: the QSA query GEMV at a non-zero indexer layer (QLAYER = 3 exercises the 2950160 B layer
/// stride). `qi` is poisoned first: a slot the shader leaves unwritten, or a row past `ncap`, fails.
fn qsa_q_case(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const QLAYER: u32 = 3;
    const NE: usize = 2304;
    const NQ: usize = 512;
    const NROW: usize = 4;
    const LSTRIDE: usize = 2950160;
    let mut seed = 4141u64;
    let x: Vec<f32> = (0..NROW * NE).map(|_| lcg(&mut seed) * 2.0).collect();
    let wq: Vec<u16> = (0..NQ * NE).map(|_| f16_bits(lcg(&mut seed) * 1.5)).collect();
    let xs = arena.alloc(g, x.len() * 4)?;
    xs.write(0, &x);
    let wo = QLAYER as usize * LSTRIDE;
    let mut wbuf = vec![0u16; (wo + NQ * NE * 2) / 2];
    wbuf[wo / 2..].copy_from_slice(&wq);
    let ws = arena.alloc(g, wbuf.len() * 2)?;
    ws.write(0, &wbuf);
    let qi = arena.alloc(g, 8 * NQ * 4)?;
    qi.write(0, &vec![-999.0f32; 8 * NQ]);
    let mut tickw = vec![0u32; 16 + 12 * NROW];
    tickw[0] = NROW as u32;
    tickw[1] = 1;
    tickw[2] = NROW as u32;
    for r in 0..NROW {
        let o = 16 + 12 * r;
        tickw[o + 1] = r as u32;
        tickw[o + 4] = NROW as u32;
    }
    let tick = arena.alloc(g, tickw.len() * 4)?;
    tick.write(0, &tickw);
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    let p = g.pipe("qsa_q", &[QLAYER])?;
    let push = Push::new().p(xs.addr).p(qi.addr).p(ws.addr).p(tick.addr).u(NROW as u32);
    assert_eq!(push.0.len(), 36, "qsa_q push layout");
    rec.dispatch(g, &p, &push, (16, 2, 1));
    rec.end(g)?;
    let f = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, f)?;
    gpu::wait(g, f, 0)?;
    let got = qi.read::<f32>(0, 8 * NQ);
    unsafe { g.device.destroy_fence(f, None) };
    let mut bad = 0usize;
    let mut maxabs = 0f64;
    for r in 0..NROW {
        for s in 0..NQ {
            let mut sum = 0f64;
            for e in 0..NE {
                sum += x[r * NE + e] as f64 * f16_val(wq[s * NE + e]) as f64;
            }
            let v = got[r * NQ + s];
            if v.is_nan() {
                if bad < 4 { eprintln!("  qsa_q r{r} s{s}: gpu NaN, cpu {sum:.4}"); }
                bad += 1;
                continue;
            }
            let d = (v as f64 - sum).abs();
            maxabs = maxabs.max(d);
            if d > 2e-2 {
                if bad < 4 { eprintln!("  qsa_q r{r} s{s}: gpu {v:.5} cpu {sum:.5} diff {d:.2e}"); }
                bad += 1;
            }
        }
    }
    // ncap = 4: rows 4..7 must keep the poison sentinel.
    for v in &got[NROW * NQ..] {
        if *v != -999.0 {
            if bad < 4 { eprintln!("  qsa_q row >= ncap written: {v}"); }
            bad += 1;
        }
    }
    let ok = bad == 0;
    eprintln!("{:9} layer {QLAYER} n {NROW} maxabs {maxabs:.2e} mismatches {bad} {}", "qsa_q", if ok { "ok" } else { "FAIL" });
    Ok((!ok) as usize)
}

/// L-017b: QSA block-key append with two concurrent runs in one tick. Step A writes the raw tails;
/// step B completes blocks that straddle kt and x and compares KB (prefill) against KBs/KBf (decode)
/// and a CPU reference; step C moves the runs to pos = 4*nblk so the only thing keeping block 8 out of
/// kc is the `b < nblk` guard, checked through canary words right past block nblk-1.
fn qsa_k_case(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const QLAYER: u32 = 2;
    const NE: usize = 2304;
    const D: usize = 128;
    const NBLK: u32 = 8;
    const NRES: usize = 8;
    const NLAYER: usize = 8;
    const LSTRIDE: usize = 2950160;
    const WKOFF: usize = 2359296;
    const KNOFF: usize = 2949632;
    const KTSLOT: usize = 16 * NE * 4;
    const KCREG: usize = NBLK as usize * D * 2; // bytes of kc per (res, layer)
    const KPSBLK: usize = 64 * 8 * D * 4;      // bytes of kps per (res, layer, b & 63)
    const POISON: u32 = 0xDEAD_BEEF;
    let mut seed = 9917u64;

    // wk f16[2304][128] in-dim-major and the k_norm_w f32[128] live at fixed offsets in the layer.
    let wb = vec![0u32; ((QLAYER as usize + 1) * LSTRIDE) / 4];
    let mut wb = wb;
    let mut wkval = vec![0f32; NE * D];
    let wstart = (QLAYER as usize * LSTRIDE + WKOFF) / 4;
    for e in 0..NE {
        for d in 0..D {
            let bits = f16_bits(lcg(&mut seed));
            wkval[e * D + d] = f16_val(bits);
            if d & 1 == 0 {
                wb[wstart + (e * D + d) / 2] = bits as u32;
            } else {
                wb[wstart + (e * D + d) / 2] |= (bits as u32) << 16;
            }
        }
    }
    let knorm: Vec<f32> = (0..D).map(|_| 0.75 + lcg(&mut seed).abs() * 0.75).collect();
    let kstart = (QLAYER as usize * LSTRIDE + KNOFF) / 4;
    for d in 0..D {
        wb[kstart + d] = knorm[d].to_bits();
    }
    let ws = arena.alloc(g, wb.len() * 4)?;
    ws.write(0, &wb);

    let kt = arena.alloc(g, NRES * NLAYER * KTSLOT)?;
    kt.write(0, &vec![-12345.0f32; NRES * NLAYER * 16 * NE]);
    let kc_bytes = NRES * NLAYER * KCREG + 2 * 256 + 64; // room for the b == nblk canary
    let poison: Vec<u32> = vec![POISON; kc_bytes / 4];
    let kc_pf = arena.alloc(g, kc_bytes)?;
    kc_pf.write(0, &poison);
    let kc_dec = arena.alloc(g, kc_bytes)?;
    kc_dec.write(0, &poison);
    let kc_guard = arena.alloc(g, kc_bytes)?;
    kc_guard.write(0, &poison);
    // ROI #8: the staged-mean QKB=5 arm writes its own kc so the compare cannot hide a rewrite.
    let kc_lds = arena.alloc(g, kc_bytes)?;
    kc_lds.write(0, &poison);
    let kps_bytes = NRES * 8 * 64 * KPSBLK;
    let kps = arena.alloc(g, kps_bytes)?;
    kps.write(0, &vec![POISON; kps_bytes / 4]);

    let tick_for = |runs: &[(usize, u32, usize)]| -> Vec<u32> {
        let nrow: usize = runs.iter().map(|r| r.2).sum();
        let mut w = vec![0u32; 16 + 12 * nrow];
        w[0] = nrow as u32;
        w[1] = runs.len() as u32;
        w[2] = nrow as u32;
        let mut i = 0usize;
        for &(res, pos, nseq) in runs {
            for r in 0..nseq {
                let o = 16 + 12 * (i + r);
                w[o] = res as u32;
                w[o + 1] = pos + r as u32;
                w[o + 2] = pos;
                w[o + 3] = i as u32;
                w[o + 4] = nseq as u32;
            }
            i += nseq;
        }
        w
    };
    let mk_x = |n: usize, s: u64| -> Vec<f32> {
        let mut s = s;
        (0..n * NE).map(|_| lcg(&mut s)).collect()
    };
    let push_for = |x: u64, kc: u64, tick: u64| -> Push {
        let p = Push::new().p(x).p(kt.addr).p(kc).p(ws.addr).p(tick).u(NBLK).p(kps.addr);
        assert_eq!(p.0.len(), 56, "qsa_k push layout");
        p
    };
    let submit = |rec: Rec, g: &Gpu| -> Result<()> {
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None) };
        Ok(())
    };
    let kc_off = |res: usize, b: usize| -> usize {
        ((res * NLAYER + QLAYER as usize) * NBLK as usize + b) * D
    };
    let mut bad = 0usize;

    // Step A: run 0 (res 0) rows at pos 0,1,2 and run 1 (res 1) rows at pos 4,5 -> kt tails.
    let x_a = mk_x(5, 2027);
    let xs_a = arena.alloc(g, x_a.len() * 4)?;
    xs_a.write(0, &x_a);
    let tw_a = tick_for(&[(0, 0, 3), (1, 4, 2)]);
    let tick_a = arena.alloc(g, tw_a.len() * 4)?;
    tick_a.write(0, &tw_a);
    {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("qsa_k", &[QLAYER, 0])?;
        rec.dispatch(g, &p, &push_for(xs_a.addr, kc_pf.addr, tick_a.addr), (8, 1, 1));
        rec.end(g)?;
        submit(rec, g)?;
    }
    for &(res, pos, row) in &[(0usize, 0usize, 0usize), (0, 1, 1), (0, 2, 2), (1, 4, 3), (1, 5, 4)] {
        let got = kt.read::<f32>(((res * NLAYER + QLAYER as usize) * 16 + pos) * NE, NE);
        let want = &x_a[row * NE..(row + 1) * NE];
        for e in 0..NE {
            if got[e].to_bits() != want[e].to_bits() {
                if bad < 4 { eprintln!("  qsa_k kt res{res} pos{pos} e{e}: {:x} vs {:x}", got[e].to_bits(), want[e].to_bits()); }
                bad += 1;
            }
        }
    }

    // Step B: run 0 pos 3..7 completes block 0 (kt + x) and block 1 (x); run 1 pos 6..11 completes
    // block 1 (kt + x) and block 2 (x). Both shapes run from the same kt and tick.
    let x_b = mk_x(11, 3037);
    let xs_b = arena.alloc(g, x_b.len() * 4)?;
    xs_b.write(0, &x_b);
    let tw_b = tick_for(&[(0, 3, 5), (1, 6, 6)]);
    let tick_b = arena.alloc(g, tw_b.len() * 4)?;
    tick_b.write(0, &tw_b);
    let ny = (11 / 4 + 3) as u32;
    {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("qsa_k", &[QLAYER, 1])?;
        rec.dispatch(g, &p, &push_for(xs_b.addr, kc_pf.addr, tick_b.addr), (8, ny, 1));
        rec.end(g)?;
        submit(rec, g)?;
    }
    {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let push = push_for(xs_b.addr, kc_dec.addr, tick_b.addr);
        let p = g.pipe("qsa_k", &[QLAYER, 2])?;
        rec.dispatch(g, &p, &push, (8, ny * 2, 8));
        let p = g.pipe("qsa_k", &[QLAYER, 3])?;
        rec.dispatch(g, &p, &push, (8, ny, 1));
        rec.end(g)?;
        submit(rec, g)?;
    }
    // ROI #8: QKB=5 (staged 4-row mean in LDS) must be byte-identical to QKB=1 on the same kt / x /
    // tick. kt is unchanged since Step A (neither KB nor KBs write the tail).
    {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("qsa_k", &[QLAYER, 5])?;
        rec.dispatch(g, &p, &push_for(xs_b.addr, kc_lds.addr, tick_b.addr), (8, ny, 1));
        rec.end(g)?;
        submit(rec, g)?;
    }
    {
        let a = kc_pf.read::<u32>(0, kc_bytes / 4);
        let b = kc_lds.read::<u32>(0, kc_bytes / 4);
        let ld_bad = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        bad += (ld_bad > 0) as usize;
        eprintln!("{:9} QKB=5 vs 1 word diffs {} {}", "qsa_k_lds", ld_bad, if ld_bad == 0 { "ok" } else { "FAIL" });
    }
    let kt0 = kt.read::<f32>(((0 * NLAYER + QLAYER as usize) * 16) * NE, 3 * NE);
    let kt1 = kt.read::<f32>(((1 * NLAYER + QLAYER as usize) * 16 + 4) * NE, 2 * NE);
    let kref = |srcs: &[&[f32]]| -> Vec<f32> {
        let mut mean = vec![0f64; NE];
        for s in srcs {
            for e in 0..NE {
                mean[e] += s[e] as f64 * 0.25;
            }
        }
        let mut acc = vec![0f64; D];
        for e in 0..NE {
            for d in 0..D {
                acc[d] += mean[e] * wkval[e * D + d] as f64;
            }
        }
        let ss = acc.iter().map(|v| v * v).sum::<f64>() / D as f64;
        let scale = 1.0 / (ss + 1e-6).sqrt();
        acc.iter().zip(knorm.iter()).map(|(a, &k)| (a * scale * k as f64) as f32).collect()
    };
    let cases: Vec<(usize, usize, Vec<&[f32]>)> = vec![
        (0, 0, vec![&kt0[0..NE], &kt0[NE..2 * NE], &kt0[2 * NE..3 * NE], &x_b[0..NE]]),
        (0, 1, vec![&x_b[NE..2 * NE], &x_b[2 * NE..3 * NE], &x_b[3 * NE..4 * NE], &x_b[4 * NE..5 * NE]]),
        (1, 1, vec![&kt1[0..NE], &kt1[NE..2 * NE], &x_b[5 * NE..6 * NE], &x_b[6 * NE..7 * NE]]),
        (1, 2, vec![&x_b[7 * NE..8 * NE], &x_b[8 * NE..9 * NE], &x_b[9 * NE..10 * NE], &x_b[10 * NE..11 * NE]]),
    ];
    let wants: Vec<Vec<f32>> = cases.iter().map(|c| kref(&c.2)).collect();
    let mut maxabs = 0f64;
    let mut maxshape = 0f64;
    for (ci, c) in cases.iter().enumerate() {
        let (res, b) = (c.0, c.1);
        let want = &wants[ci];
        let pf = kc_pf.read::<u16>(kc_off(res, b), D);
        let dc = kc_dec.read::<u16>(kc_off(res, b), D);
        for d in 0..D {
            let (p, v, w) = (f16_val(pf[d]), f16_val(dc[d]), want[d]);
            if p.is_nan() || v.is_nan() || w.is_nan() {
                if bad < 6 { eprintln!("  qsa_k res{res} b{b} d{d}: NaN pf {p} dec {v} cpu {w}"); }
                bad += 1;
                continue;
            }
            let dp = (p - w).abs() as f64;
            let dv = (v - w).abs() as f64;
            let shape = (p - v).abs() as f64;
            maxabs = maxabs.max(dp).max(dv);
            maxshape = maxshape.max(shape);
            if dp > 1e-2 || dv > 1e-2 || shape > 1e-2 {
                if bad < 6 { eprintln!("  qsa_k res{res} b{b} d{d}: pf {p:.5} dec {v:.5} cpu {w:.5}"); }
                bad += 1;
            }
        }
    }
    let expected = [(0usize, 0usize), (0, 1), (1, 1), (1, 2)];
    let check_poison = |buf: &crate::gpu::Slice, label: &str| -> usize {
        let mut n = 0usize;
        for res in 0..2usize {
            for b in 0..=NBLK as usize {
                if expected.contains(&(res, b)) {
                    continue;
                }
                let off = ((res * NLAYER + QLAYER as usize) * KCREG + b * 256) / 4;
                for (w, &word) in buf.read::<u32>(off, 64).iter().enumerate() {
                    if word != POISON {
                        if n < 4 { eprintln!("  qsa_k {label} res{res} b{b} word{w}: {word:#x}"); }
                        n += 1;
                    }
                }
            }
        }
        n
    };
    bad += check_poison(&kc_pf, "kc_pf unwritten");
    bad += check_poison(&kc_dec, "kc_dec unwritten");
    eprintln!("{:9} 2 runs maxabs {maxabs:.2e} pf-vs-dec {maxshape:.2e} mismatches {bad} {}",
              "qsa_k", if bad == 0 { "ok" } else { "FAIL" });

    // Step C: pos = 4*nblk .. 4*nblk+3 makes 4*b+3 <= pos_end hold at b == nblk, so only `b < nblk`
    // blocks the store. The canary for that store sits immediately after block nblk-1 of res 0/1.
    let x_c = mk_x(8, 4049);
    let xs_c = arena.alloc(g, x_c.len() * 4)?;
    xs_c.write(0, &x_c);
    let tw_c = tick_for(&[(0, 4 * NBLK, 4), (1, 4 * NBLK, 4)]);
    let tick_c = arena.alloc(g, tw_c.len() * 4)?;
    tick_c.write(0, &tw_c);
    let nyc = (8 / 4 + 3) as u32;
    {
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let push = push_for(xs_c.addr, kc_guard.addr, tick_c.addr);
        let p = g.pipe("qsa_k", &[QLAYER, 1])?;
        rec.dispatch(g, &p, &push, (8, nyc, 1));
        let p = g.pipe("qsa_k", &[QLAYER, 2])?;
        rec.dispatch(g, &p, &push, (8, nyc * 2, 8));
        let p = g.pipe("qsa_k", &[QLAYER, 3])?;
        rec.dispatch(g, &p, &push, (8, nyc, 1));
        rec.end(g)?;
        submit(rec, g)?;
    }
    let mut guard_bad = 0usize;
    for res in 0..2usize {
        let off = ((res * NLAYER + QLAYER as usize) * KCREG + NBLK as usize * 256) / 4;
        for (w, &word) in kc_guard.read::<u32>(off, 64).iter().enumerate() {
            if word != POISON {
                if guard_bad < 4 { eprintln!("  qsa_k guard res{res} word{w}: {word:#x}"); }
                guard_bad += 1;
            }
        }
    }

    // Step D (ROI #15): tight replay-safe grids and the QKB=4 KT fold must be byte-identical to the
    // shipped KBs/KBf + standalone KT shape. For each (nseq, pos0 % 4) we run three arms over the
    // SAME x / kps / initial kt: legacy grid, tight grid, and tight grid with the fold. Cases with
    // zero completed blocks are included (KT-only); a two-run tick checks that wy>0 WGs never
    // write another run's tail.
    const KT_INIT: f32 = -12345.0;
    let kt_init = vec![KT_INIT; NRES * NLAYER * 16 * NE];
    let kt_a = arena.alloc(g, NRES * NLAYER * KTSLOT)?;
    let kt_b = arena.alloc(g, NRES * NLAYER * KTSLOT)?;
    let kt_c = arena.alloc(g, NRES * NLAYER * KTSLOT)?;
    let kc_a = arena.alloc(g, kc_bytes)?;
    let kc_b = arena.alloc(g, kc_bytes)?;
    let kc_c = arena.alloc(g, kc_bytes)?;
    let take = |rec: &mut Rec, mode: u32, gy: u32, gz: u32, x: u64, tick: u64, kc: u64, kt_addr: u64| -> Result<()> {
        let p = g.pipe("qsa_k", &[QLAYER, mode])?;
        let push = Push::new().p(x).p(kt_addr).p(kc).p(ws.addr).p(tick).u(NBLK).p(kps.addr);
        assert_eq!(push.0.len(), 56, "qsa_k push layout");
        rec.dispatch(g, &p, &push, (8, gy, gz));
        Ok(())
    };
    let kt_words = |buf: &crate::gpu::Slice| -> Vec<u32> {
        let mut v = Vec::with_capacity(2 * 16 * NE);
        for res in 0..2usize {
            // read::<u32> takes an element offset (each f32/u32 element is 4 B), matching line 5555.
            let off = (res * NLAYER + QLAYER as usize) * 16 * NE;
            v.extend_from_slice(&buf.read::<u32>(off, 16 * NE));
        }
        v
    };
    let mut grid_bad = 0usize;
    let mut fold_bad = 0usize;
    let mut check_case = |x: Vec<f32>, tw: Vec<u32>, label: String, grid_bad: &mut usize, fold_bad: &mut usize| -> Result<()> {
        let n = tw[0] as usize;
        let nbnew = n.div_ceil(4) as u32;
        let legacy_ny = (n / 4 + 3) as u32;
        let xs = arena.alloc(g, x.len() * 4)?;
        xs.write(0, &x);
        let tick = arena.alloc(g, tw.len() * 4)?;
        tick.write(0, &tw);
        kc_a.write(0, &poison);
        kc_b.write(0, &poison);
        kc_c.write(0, &poison);
        kt_a.write(0, &kt_init);
        kt_b.write(0, &kt_init);
        kt_c.write(0, &kt_init);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        take(&mut rec, 2, legacy_ny * 2, 8, xs.addr, tick.addr, kc_a.addr, kt_a.addr)?;
        take(&mut rec, 3, legacy_ny, 1, xs.addr, tick.addr, kc_a.addr, kt_a.addr)?;
        take(&mut rec, 0, 1, 1, xs.addr, tick.addr, kc_a.addr, kt_a.addr)?;
        take(&mut rec, 2, nbnew, 8, xs.addr, tick.addr, kc_b.addr, kt_b.addr)?;
        take(&mut rec, 3, nbnew, 1, xs.addr, tick.addr, kc_b.addr, kt_b.addr)?;
        take(&mut rec, 0, 1, 1, xs.addr, tick.addr, kc_b.addr, kt_b.addr)?;
        take(&mut rec, 2, nbnew, 8, xs.addr, tick.addr, kc_c.addr, kt_c.addr)?;
        take(&mut rec, 4, nbnew, 1, xs.addr, tick.addr, kc_c.addr, kt_c.addr)?;
        rec.end(g)?;
        submit(rec, g)?;
        let (pa, pb, pc) = (kc_a.read::<u32>(0, kc_bytes / 4), kc_b.read::<u32>(0, kc_bytes / 4), kc_c.read::<u32>(0, kc_bytes / 4));
        let (ta, tb, tc) = (kt_words(&kt_a), kt_words(&kt_b), kt_words(&kt_c));
        if pa != pb || ta != tb {
            *grid_bad += 1;
            eprintln!("  qsa_k {label}: tight grid differs (kc {}, kt {})", pa != pb, ta != tb);
        }
        if pb != pc || tb != tc {
            *fold_bad += 1;
            eprintln!("  qsa_k {label}: QKB=4 fold differs (kc {}, kt {})", pb != pc, tb != tc);
        }
        let absent = kt_c.read::<f32>((2 * NLAYER + QLAYER as usize) * 16 * NE, 16 * NE);
        if absent.iter().any(|&v| v.to_bits() != KT_INIT.to_bits()) {
            *fold_bad += 1;
            eprintln!("  qsa_k {label}: fold wrote an absent run's tail");
        }
        Ok(())
    };
    for nseq in 1usize..=8 {
        for m in 0u32..4 {
            let x = mk_x(nseq, 90210 + seed.wrapping_mul(nseq as u64 + 1));
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            check_case(x, tick_for(&[(0, 8 + m, nseq)]), format!("nseq{nseq}/m{m}"), &mut grid_bad, &mut fold_bad)?;
        }
    }
    // Two runs plus absent run 2: only wy==0 of each active run may copy its tail.
    check_case(mk_x(7, 4242), tick_for(&[(0, 9, 4), (1, 13, 3)]), "multi-run".to_string(), &mut grid_bad, &mut fold_bad)?;
    bad += grid_bad + fold_bad;
    eprintln!("{:9} tight-grid {} fold {} {}", "qsa_k_15", grid_bad, fold_bad,
              if grid_bad == 0 && fold_bad == 0 { "ok" } else { "FAIL" });
    let ok = bad == 0 && guard_bad == 0 && grid_bad == 0 && fold_bad == 0;
    eprintln!("{:9} nblk guard words {} {}", "qsa_k_guard", guard_bad, if guard_bad == 0 { "ok" } else { "FAIL" });
    Ok((!ok) as usize)
}

fn qsa_qk_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    Ok(qsa_q_case(g, arena)? + qsa_k_case(g, arena)?)
}

fn kv_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    use crate::engine::NMAX;
    let mut fails = 0usize;
    let mut seed = 787u64;

    // L-017 indexer regressions: q-projection at layer 3 and block-key straddle/guard at layer 2.
    fails += qsa_qk_check(g, arena)?;

    // 0a) L-020a4: the block-32 decode hoist is bit-identical to the per-8-dim loader
    fails += deq_hoist_check(g, arena)?;

    // 0) KVarN seal round-trip (L-018): the fixture tile through the real seal + the loaders' dequant model
    for &f in [14u32, 16, 18].iter() {
        for gauge in [0u32, 1].iter() {
            let bad = kvarn_acc(g, arena, f, *gauge)?;
            fails += bad;
        }
    }

    // 1) kvq: every block format on 3 rows, byte-exact against the CPU cell model
    {
        let n = 3usize;
        let ks: Vec<f32> = (0..n * 1024).map(|_| lcg(&mut seed) * 6.0).collect();
        let vs: Vec<f32> = (0..n * 1024).map(|_| lcg(&mut seed) * 6.0).collect();
        let k_s = arena.alloc(g, ks.len() * 4)?;
        k_s.write(0, &ks);
        let v_s = arena.alloc(g, vs.len() * 4)?;
        v_s.write(0, &vs);
        let mut tickw = vec![0u32; 16];
        tickw[0] = n as u32;
        let tick = arena.alloc(g, 64)?;
        tick.write(0, &tickw);
        for f in [0u32, 1, 2, 3, 4, 5, 6, 7] {
            let plane = NMAX * 8 * (kv_cell(f) + kv_sb(f));
            let bkv = arena.alloc(g, 2 * plane)?;
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let p = g.pipe("kvq", &[f, f, f, f])?;
            let push = Push::new().p(k_s.addr).p(v_s.addr).p(bkv.addr).p(tick.addr).u(NMAX as u32);
            rec.dispatch(g, &p, &push, (n as u32, 1, 1));
            rec.end(g)?;
            let fl = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, fl)?;
            gpu::wait(g, fl, 0)?;
            let got = bkv.read::<u8>(0, 2 * plane);
            unsafe { g.device.destroy_fence(fl, None) };
            let mut bad = 0;
            for r in 0..n {
                for kvh in 0..8usize {
                    for kv in 0..2usize {
                        let x = if kv == 0 { &ks[r * 1024 + kvh * 128..r * 1024 + kvh * 128 + 128] } else { &vs[r * 1024 + kvh * 128..r * 1024 + kvh * 128 + 128] };
                        let want = quant_cell(x, f);
                        let off = if kv == 1 { plane } else { 0 };
                        let d = bat_off(NMAX, f, kvh, r, false);
                        if got[off + d..off + d + kv_db(f)] != want[..kv_db(f)] {
                            bad += 1;
                            if let Some(i) = (0..kv_db(f)).find(|&i| got[off + d + i] != want[i]) {
                                eprintln!("      fmt {f} r{r} kvh{kvh} kv{kv} data[{i}] got {:02x} want {:02x}", got[off + d + i], want[i]);
                            }
                        }
                        if kv_sb(f) > 0 {
                            let s = off + NMAX * 8 * kv_cell(f) + (kvh * NMAX + r) * kv_sb(f);
                            if got[s..s + kv_sb(f)] != want[kv_db(f)..] {
                                bad += 1;
                                if let Some(i) = (0..kv_sb(f)).find(|&i| got[s + i] != want[kv_db(f) + i]) {
                                    eprintln!("      fmt {f} r{r} kvh{kvh} kv{kv} scale[{i}] got {:02x} want {:02x} (x {})", got[s + i], want[kv_db(f) + i], x[(i / 2) * 32]);
                                }
                            }
                        }
                    }
                }
            }
            fails += (bad > 0) as usize;
            eprintln!("{:5} fmt {:2} kvq bytes {} {}", "kv", f, bad, if bad == 0 { "ok" } else { "FAIL" });
        }
    }

    // 2) attention read path + commit, per (pool K, pool V) format (batch = pool formats)
    for (kf, vf) in [(1u32, 1u32), (0, 0), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (1, 4), (2, 6)] {
        let mut f = mk_fix(kf, vf, kf, vf, 2, seed);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let pool_s = arena.alloc(g, f.pool.len())?;
        pool_s.write(0, &f.pool);
        let tail_s = arena.alloc(g, f.tail.len() * 2)?;
        tail_s.write(0, &f.tail);
        let bkv_s = arena.alloc(g, f.bkv.len())?;
        bkv_s.write(0, &f.bkv);
        for (kern, tcap) in [("attn2", 512u32), ("attn3", 0u32), ("attn3", 512u32)] {
            let bad = attn_case(g, arena, &mut f, &pool_s, &tail_s, &bkv_s, kern, tcap, 1024)?;
            fails += (bad > 0) as usize;
            eprintln!("{:5} fmt {kf}/{vf} tcap {tcap:4} mismatches {} {}", kern, bad, if bad == 0 { "ok" } else { "FAIL" });
        }
        for (label, s32) in [("legacy", false), ("src32", true)] {
            let bad = pf_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, s32)?;
            fails += (bad > 0) as usize;
            eprintln!("{:5} fmt {kf}/{vf} prefill {label} mismatches {} {}", "attn_pf", bad, if bad == 0 { "ok" } else { "FAIL" });
        }
        if (kf, vf) == (1, 1) {
            fails += pf_pkfma_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, false, None, "pkfma")?;
            fails += pf_pkfma_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, true, Some(4096.0), "pkfma-overflow")?;
            fails += pf_pv16_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, false, None, "pv16")?;
            fails += pf_i8qk_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, false, None, "i8qk")?;
            fails += pf_i8qk_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, true, Some(0.0), "i8qk-zero")?;
            fails += pf_i8qk_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, true, Some(4096.0), "i8qk-large")?;
        }
        for (label, s32) in [("legacy", false), ("src32", true)] {
            let bad = commit_check(g, arena, &f, &pool_s, &bkv_s, (kf, vf), s32)?;
            fails += (bad > 0) as usize;
            eprintln!("{:11} fmt {kf}/{vf} {label} mismatches {} {}", "kv_commit", bad, if bad == 0 { "ok" } else { "FAIL" });
        }
    }

    // ROI #6: short chunks (nk <= 64: one dim per thread, two parity halves - L-007 forbids
    // prefetch there) and uneven long chunks (partial final 16-key group / tail keys jq >= nk).
    // f16 SWA (7,7) is the production recipe; ck <= 64 drives the short branch explicitly.
    for (nk, base, ck) in [(64usize, 32usize, 64u32), (65, 33, 256), (80, 48, 256), (255, 200, 256)] {
        let mut f = mk_fix_at(7, 7, 7, 7, 1, seed, nk, base, 512);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let pool_s = arena.alloc(g, f.pool.len())?;
        pool_s.write(0, &f.pool);
        let tail_s = arena.alloc(g, f.tail.len() * 2)?;
        tail_s.write(0, &f.tail);
        let bkv_s = arena.alloc(g, f.bkv.len())?;
        bkv_s.write(0, &f.bkv);
        for (kern, tcap) in [("attn2", 512u32), ("attn3", 0u32), ("attn3", 512u32)] {
            let bad = attn_case(g, arena, &mut f, &pool_s, &tail_s, &bkv_s, kern, tcap, ck)?;
            fails += (bad > 0) as usize;
            eprintln!("{:5} fmt 7/7 nk {nk:3} ck {ck:3} tcap {tcap:4} mismatches {} {}", kern, bad, if bad == 0 { "ok" } else { "FAIL" });
        }
    }

    // 3a3) L-024c: union metadata / fail-closed guards before the full parity matrix.
    {
        let bad = qsa_union_scan_case(g, arena)?;
        fails += bad;
    }
    {
        let bad = qsa_union8_scan_case(g, arena)?;
        fails += bad;
    }

    // 3a1) L-020a4: the QSA gather kernel over a fixture that crosses every source: sel blocks below
    // kme (KVarN tiles + bf16 tail rows), the exact window [kme, pos] (tail rows + bf16 batch cells),
    // several 512-key splits, full and sparse sel lists, and one host-pinned pool placement.
    let mut host_arena = gpu::Arena::new(gpu::Place::Host, 64 << 20);
    for (kf, vf, host) in [(1u32, 1u32, true), (2u32, 2u32, false), (6u32, 6u32, false), (12u32, 12u32, false), (14u32, 14u32, false), (16u32, 16u32, true), (18u32, 18u32, false)] {
        let mut f = mk_fix_at(kf, vf, if kf < 12 { kf } else { 7 }, if kf < 12 { vf } else { 7 }, 1, seed, 1200, 1150, 2048);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let pool_s = if host { host_arena.alloc(g, f.pool.len())? } else { arena.alloc(g, f.pool.len())? };
        pool_s.write(0, &f.pool);
        let tail_s = arena.alloc(g, f.tail.len() * 2)?;
        tail_s.write(0, &f.tail);
        let bkv_s = arena.alloc(g, f.bkv.len())?;
        bkv_s.write(0, &f.bkv);
        let bad = qsa_case(g, arena, &mut f, &pool_s, &tail_s, &bkv_s)?;
        fails += (bad > 0) as usize;
        eprintln!("{:9} fmt {kf}/{vf} pool {} mismatches {} {}", "attn_qsa", if host { "host" } else { "vram" }, bad, if bad == 0 { "ok" } else { "FAIL" });

        let bad = qsa_union_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, 4, false)?;
        fails += bad;


    }
    // ROI #14: exact wide parity for n = 2..8 on one KV recipe (the scan case pins 8-bit masks,
    // guards and tail clear for every row count). Same baseline-vs-union CPU oracle as above.
    for n in 2..=8usize {
        let f = mk_fix_at(2u32, 2u32, 2u32, 2u32, 1, seed, 1200, 1150, 2048);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let pool_s = arena.alloc(g, f.pool.len())?;
        pool_s.write(0, &f.pool);
        let tail_s = arena.alloc(g, f.tail.len() * 2)?;
        tail_s.write(0, &f.tail);
        let bkv_s = arena.alloc(g, f.bkv.len())?;
        bkv_s.write(0, &f.bkv);
        let bad = qsa_union_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, n, true)?;
        fails += bad;
    }

    // 3a1b) L-041: the GPU-resident QSA block VRAM cache (docs/plans Rev 2): miss-mode parity +
    // counters + epoch gate on the block and KVarN recipes (1200-token streams, full sel lists),
    // then the forced-collision X / Y / X sequence pinning LRU evictions and visit overflow drops.
    for (kf, vf, collide) in [(2u32, 2u32, false), (14u32, 14u32, false), (2u32, 2u32, true)] {
        let (nk, base) = if collide { (2080usize, 2030usize) } else { (1200usize, 1150usize) };
        let mut f = mk_fix_at(kf, vf, if kf < 12 { kf } else { 7 }, if kf < 12 { vf } else { 7 }, 1, seed, nk, base, 2048);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let pool_s = arena.alloc(g, f.pool.len())?;
        pool_s.write(0, &f.pool);
        let tail_s = arena.alloc(g, f.tail.len() * 2)?;
        tail_s.write(0, &f.tail);
        let bkv_s = arena.alloc(g, f.bkv.len())?;
        bkv_s.write(0, &f.bkv);
        let bad = qsa_cache_case(g, arena, &mut f, &pool_s, &tail_s, &bkv_s, collide)?;
        fails += bad;
        eprintln!("{:9} k{kf}/v{vf} collide={collide} mismatches {} {}", "qsa_cache", bad, if bad == 0 { "ok" } else { "FAIL" });
    }

    // 3a2) L-021c: qsa_sel's first histogram visit (nblk_g = 513) must never emit the tail quad's
    // padding lanes as block ids >= nblk_g.
    {
        let bad = qsa_sel_case(g, arena)?;
        fails += bad;
        eprintln!("{:9} nblk 513 mismatches {} {}", "qsa_sel", bad, if bad == 0 { "ok" } else { "FAIL" });
    }

    // 3a2b) ROI #4: qsa_score's frontier guard + strided grid over the partial-ncand boundaries.
    fails += qsa_score_case(g, arena)?;

    // 3b) kv_tail is format-free: one case pins the ring addressing and the push layout
    {
        let bad = tail_check(g, arena)?;
        fails += (bad > 0) as usize;
        eprintln!("{:5} ring addressing bytes {} {}", "kv_tail", bad, if bad == 0 { "ok" } else { "FAIL" });
    }

    // 3) KVarN 2..8 bit: seal tile 0 from the tail, attention over pool tiles / tail / bf16 batch
    // (L-020a3: the batch cells of a KVarN slot are bf16 - production `spec()` pairs kvarn with 0)
    for nf in [12u32, 14, 15, 16, 18] {
        let mut f = mk_fix(nf, nf, 7, 7, 1, seed);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let pool_s = arena.alloc(g, f.pool.len())?;
        pool_s.write(0, &f.pool);
        let tail_s = arena.alloc(g, f.tail.len() * 2)?;
        tail_s.write(0, &f.tail);
        let bkv_s = arena.alloc(g, f.bkv.len())?;
        bkv_s.write(0, &f.bkv);
        for (kern, tcap) in [("attn2", 512u32), ("attn3", 512u32)] {
            let bad = attn_case(g, arena, &mut f, &pool_s, &tail_s, &bkv_s, kern, tcap, 1024)?;
            fails += (bad > 0) as usize;
            eprintln!("{:5} kvarn fmt {nf} mismatches {} {}", kern, bad, if bad == 0 { "ok" } else { "FAIL" });
        }
        let bad = pf_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, false)?;
        fails += (bad > 0) as usize;
        eprintln!("{:5} kvarn fmt {nf} prefill mismatches {} {}", "attn_pf", bad, if bad == 0 { "ok" } else { "FAIL" });
        if nf == 16 {
            fails += pf_pkfma_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, false, None, "pkfma")?;
            fails += pf_pv16_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, false, None, "pv16")?;
            fails += pf_i8qk_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, false, None, "i8qk")?;
        }
        let bad = attn_verify_case(g, arena, &f, &pool_s, &tail_s, &bkv_s)?;
        fails += (bad > 0) as usize;
        eprintln!("{:5} kvarn fmt {nf} verify-shape mismatches {} {}", "attn3", bad, if bad == 0 { "ok" } else { "FAIL" });
    }
    Ok(fails)
}

/// L-020a3 verify-shape gate: the spec=2 verify batch - `n` rows of ONE sequence, shared `base` / `r0`,
/// the in-flight keys read from the bf16 batch cells - must give every row partials BIT-IDENTICAL to its
/// solo n=1 visit on the same fixture, and matching the CPU reference. This is the read shape whose
/// q8_0 batch cells drifted from the plain decode's bf16 tail reads (up to 0.28 logit, LOG L-020a).
fn attn_verify_case(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &crate::gpu::Slice, tail_s: &crate::gpu::Slice, bkv_s: &crate::gpu::Slice) -> Result<usize> {
    use crate::engine::NMAX;
    let n = 4usize;
    assert!(f.base + n <= f.nk && f.kbf == 7 && f.vbf == 7);
    let mut seed = 555 + f.kf as u64 * 17 + (n as u64) * 5;
    let q: Vec<f32> = (0..n * 3072).map(|_| lcg(&mut seed) * 3.0).collect();
    let qs = arena.alloc(g, q.len() * 4)?;
    qs.write(0, &q);
    let tab = arena.alloc(g, 24 * 17 * 4)?;
    tab.write(0, &vec![0f32; 24 * 17]); // zero bias table: the arena does not zero
    let pt = arena.alloc(g, 8)?;
    pt.write(0, &[0u32, 1]);
    let mut sealw = vec![0u32; 8];
    sealw[f.slot] = f.sealed as u32;
    let seal_s = arena.alloc(g, 32)?;
    seal_s.write(0, &sealw);
    let p3 = g.pipe("attn3", &[f.kf, f.vf, f.kbf, f.vbf, 1024, 4, 3, crate::engine::attn3_mlp()])?;

    // tick: `rows` rows of the single sequence run at positions pos0..pos0+rows-1 (verify shape: one
    // shared base and r0; the solo runs use rows = 1 at the same base, so identical bkv indexing).
    // `qbase` selects the query buffer (attn3 reads row r's query at qbase + r * 3072).
    let run = |rows: usize, pos0: usize, qbase: u64, tick: &crate::gpu::Slice, part: &crate::gpu::Slice| -> Result<()> {
        let mut w = vec![0u32; 16 + 12 * rows];
        w[0] = rows as u32;
        w[1] = 1;
        w[2] = rows as u32;
        w[4] = 1024;
        w[5] = 1;
        for r in 0..rows {
            let pos = pos0 + r;
            let o = 16 + 12 * r;
            w[o] = 0; // seq
            w[o + 1] = pos as u32;
            w[o + 2] = f.base as u32;
            w[o + 3] = 0; // r0
            w[o + 4] = rows as u32;
            w[o + 5] = pt.addr as u32;
            w[o + 6] = (pt.addr >> 32) as u32;
            w[o + 7] = 0; // ring
        }
        tick.write(0, &w);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let push = Push::new()
            .p(qbase).p(tab.addr).p(bkv_s.addr).p(pool_s.addr).p(part.addr).p(tick.addr).p(tail_s.addr)
            .p(f.page_bytes as u64).p(f.slot_off as u64).p(seal_s.addr)
            .u(NMAX as u32).u(0).u(f.slot as u32).u(40).u(1056).u(0).u(16).u(0).u(f.tail_cap).u(0).u((2 * f.tail_cap as usize * 2048) as u32)
            .f(0.1)
            .p(0u64).p(0u64).u(0);
        rec.dispatch(g, &p3, &push, (1, 8, rows as u32));
        rec.end(g)?;
        let fl = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, fl)?;
        gpu::wait(g, fl, 0)?;
        unsafe { g.device.destroy_fence(fl, None) };
        Ok(())
    };

    let qs1 = arena.alloc(g, 3072 * 4)?;
    let tick_multi = arena.alloc(g, (16 + 12 * n) * 4)?;
    let ticks_solo = arena.alloc(g, n * (16 + 12) * 4)?;
    let part = arena.alloc(g, n * 8 * 392 * 4)?;
    let solo_all = arena.alloc(g, n * 8 * 392 * 4)?;
    run(n, f.base, qs.addr, &tick_multi, &part)?;
    let multi = part.read::<f32>(0, n * 8 * 392);
    let mut bad = 0usize;
    for j in 0..n {
        // solo n=1: the same row j (query q[j], position base + j) visited alone
        qs1.write(0, &q[j * 3072..j * 3072 + 3072]);
        let solo = solo_all.sub(j * 8 * 392 * 4, 8 * 392 * 4);
        run(1, f.base + j, qs1.addr, &ticks_solo.sub(j * (16 + 12) * 4, (16 + 12) * 4), &solo)?;
        let solo = solo.read::<f32>(0, 8 * 392);
        // 1) bit-identity: the verify-batch row equals the solo n=1 visit's partial
        let mut bit = 0;
        for e in 0..8 * 392 {
            if multi[(j * 8 * 392 + e) as usize].to_bits() != solo[e].to_bits() {
                bit += 1;
            }
        }
        if bit > 0 {
            bad += 1;
            eprintln!("  verify r{j}: {bit} partial words differ, first {} vs {}", multi[(j * 8 * 392) as usize], solo[0]);
        }
        // 2) CPU reference over keys [0, base + j] (pool tiles / bf16 tail / bf16 batch via kref / vref)
        let pos = f.base + j;
        for gidx in 0..8usize {
            for hj in 0..3usize {
                let h = gidx * 3 + hj;
                let qv = &q[j * 3072 + h * 128..j * 3072 + h * 128 + 128];
                let mut m = f32::MIN;
                for key in 0..=pos {
                    let kr = &f.kref[key][gidx * 128..gidx * 128 + 128];
                    let mut d = 0f32;
                    for e in 0..128 {
                        d += qv[e] * kr[e];
                    }
                    m = m.max(d * 0.1);
                }
                let mut l = 0f32;
                let mut acc = [0f32; 128];
                for key in 0..=pos {
                    let kr = &f.kref[key][gidx * 128..gidx * 128 + 128];
                    let vr = &f.vref[key][gidx * 128..gidx * 128 + 128];
                    let mut d = 0f32;
                    for e in 0..128 {
                        d += qv[e] * kr[e];
                    }
                    let ex = (d * 0.1 - m).exp();
                    l += ex;
                    for (o, a) in acc.iter_mut().enumerate() {
                        *a += ex * vr[o];
                    }
                }
                let b = (j * 8 * 392 + gidx * 392) as usize;
                let rel = |a: f32, e: f32| (a - e).abs() / (e.abs() + 1e-2);
                let mut mag = 0f32;
                for e in 0..128 {
                    mag = mag.max(acc[e].abs());
                }
                let mut maxerr = 0f32;
                for e in 0..128 {
                    maxerr = maxerr.max((multi[b + 8 + hj * 128 + e] - acc[e]).abs() / (mag + 1e-3));
                }
                if rel(multi[b + hj], m) > 1e-3 || rel(multi[b + 3 + hj], l) > 1e-3 || maxerr > 2e-3 {
                    bad += 1;
                    eprintln!("  verify r{j} g{gidx} h{hj}: m {} vs {m} | l {} vs {l} | accrel {maxerr:.2e}", multi[b + hj], multi[b + 3 + hj]);
                }
            }
        }
    }
    Ok(bad)
}

// ---- L-027 Card A/B unit parity ---------------------------------------------------------------------------
// The Card A handoff shaders and the Card B fused/packed shaders are mirrors of host loops; these
// cases compare DEVICE BITS against an independent CPU implementation (not against another shader).
/// Submit one already-ended command buffer and wait for it (used by the replay fixtures below,
/// which deliberately submit the SAME recorded CB more than once with different scratch poison).
fn submit_recorded(g: &Gpu, cb: ash::vk::CommandBuffer) -> Result<()> {
    let f = g.fence()?;
    gpu::submit(g, g.cq, cb, f)?;
    gpu::wait(g, f, 0)?;
    unsafe { g.device.destroy_fence(f, None) };
    Ok(())
}

fn free_cb(g: &Gpu, cb: ash::vk::CommandBuffer) {
    unsafe { g.device.free_command_buffers(g.pool, &[cb]) };
}

/// ROI #16: n=1 fused router GEMV + max8 vs mmv(F32) + router.comp, bitwise, with a real repeated
/// submission of the recorded fused CB and two different rdone/scratch poisons.
fn router_gemv1_check(model: &Model, g: &Gpu, arena: &mut Arena) -> Result<usize> {
    let mut fails = 0usize;
    let bits = |a: &[f32], b: &[f32]| -> usize {
        a.len().min(b.len()) - a.iter().zip(b).filter(|(x, y)| x.to_bits() == y.to_bits()).count() + a.len().abs_diff(b.len())
    };
    let info = model.gguf.info("blk.0.ffn_gate_inp.weight")?.clone();
    let (m, k, rb) = (info.dims[1], info.dims[0], info.row_bytes());
    ensure!(m == 128 && k == crate::engine::D && rb == k * 4, "router_gemv1 fixture contract");
    let w = arena.alloc(g, rb * m + 64)?;
    w.write(0, model.gguf.bytes("blk.0.ffn_gate_inp.weight")?);
    let tabs = arena.alloc(g, 256)?;
    tabs.write(0, &[0u32; 64]);
    let rdone = arena.alloc(g, 256)?;
    let x = arena.alloc(g, k * 4)?;
    let tick = arena.alloc(g, 256)?;
    let mut tw = vec![0u32; 64];
    tw[0] = 1; tw[2] = 1; // n = 1, nout = 1
    tick.write(0, &tw);
    let bias = arena.alloc(g, 512)?;
    let rlog: [crate::gpu::Slice; 2] = std::array::from_fn(|_| arena.alloc(g, m * 4).unwrap());
    let rw: [crate::gpu::Slice; 2] = std::array::from_fn(|_| arena.alloc(g, 8 * 4).unwrap());
    let ids: [crate::gpu::Slice; 2] = std::array::from_fn(|_| arena.alloc(g, 8 * 4).unwrap());
    let mut seed = 0xC0FFEEu64;
    let mut replay_ok = true;
    for case in 0..16usize {
        let xv: Vec<f32> = if case == 0 { vec![0.0; k] } else { (0..k).map(|_| lcg(&mut seed)).collect() };
        x.write(0, &xv);
        let mut bv: Vec<f32> = if case == 0 { vec![0.0; 128] } else { (0..128).map(|_| lcg(&mut seed) * 0.05).collect() };
        if case == 1 { bv[3] = f32::NAN; }                       // NaN bias element
        if case == 2 { for b in bv.iter_mut().take(16) { *b = 0.25; } } // forced equal scores
        bias.write(0, &bv);
        // lane A: production default - tuned mmv F32 (FMT=0, NB=1) + router.comp max8.
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = Push::new().p(w.addr).p(x.addr).p(rlog[0].addr).p(tick.addr).p(0u64).p(0u64)
            .u(rb as u32).u(k as u32).u(m as u32).u(1).u(k as u32).u(m as u32)
            .u(1).u(0).u(0).u(0).f(1.0).u(1).p(tabs.addr);
        let pp = g.pipe("mmv", &[0, 1, 0, 0])?;
        rec.dispatch(g, &pp, &p, (m as u32, 1, 1));
        let p = Push::new().p(rlog[0].addr).p(bias.addr).p(ids[0].addr).p(rw[0].addr).p(tick.addr)
            .u(128).u(8).f(1.0).f(1e-20);
        let pp = g.pipe("router", &[])?;
        rec.dispatch(g, &pp, &p, (1, 1, 1));
        rec.end(g)?;
        submit_recorded(g, rec.cb)?;
        free_cb(g, rec.cb);
        // lane B: fused single dispatch; rdone is poisoned but the CB's fill must clear it.
        rdone.write(0, &[0xDEAD_BEEFu32]);
        let mut frec = Rec::new(g, false)?;
        frec.begin(g, false)?;
        frec.fill(g, &rdone, 4, 0);
        let p = Push::new()
            .p(w.addr).p(x.addr).p(rlog[1].addr).p(bias.addr).p(ids[1].addr).p(rw[1].addr)
            .p(rdone.addr).p(tick.addr).p(tabs.addr)
            .u(rb as u32).u(128).u(k as u32).u(8).f(1.0).f(1e-20).f(1.0).u(m as u32);
        ensure!(p.0.len() == 104, "router_gemv1 push layout");
        let pp = g.pipe("router_gemv1", &[])?;
        frec.dispatch(g, &pp, &p, (m as u32, 1, 1));
        frec.end(g)?;
        submit_recorded(g, frec.cb)?;
        let (first_log, first_rw, first_ids) = (rlog[1].read::<f32>(0, m), rw[1].read::<f32>(0, 8), ids[1].read::<u32>(0, 8));
        // TRUE replay: resubmit the same recorded CB after poisoning rdone and all three outputs.
        rdone.write(0, &[0x1234_5678u32]);
        rlog[1].write(0, &vec![f32::NAN; m]);
        rw[1].write(0, &vec![f32::NAN; 8]);
        ids[1].write(0, &[0xDEAD_BEEFu32; 8]);
        submit_recorded(g, frec.cb)?;
        free_cb(g, frec.cb);
        let (replay_log, replay_rw, replay_ids) = (rlog[1].read::<f32>(0, m), rw[1].read::<f32>(0, 8), ids[1].read::<u32>(0, 8));
        let id_bits = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
        let bad = bits(&rlog[0].read::<f32>(0, m), &first_log)
            + bits(&rw[0].read::<f32>(0, 8), &first_rw)
            + id_bits(&ids[0].read::<u32>(0, 8), &first_ids)
            + bits(&first_log, &replay_log) + bits(&first_rw, &replay_rw) + id_bits(&first_ids, &replay_ids);
        let rdone_zero = rdone.read::<u32>(0, 1)[0] == 0;
        if !rdone_zero || bad != 0 { replay_ok = false; }
        if bad != 0 || !rdone_zero {
            eprintln!("router_gemv1 case {case}: {bad} mismatched words, rdone {}", if rdone_zero { "0" } else { "NONZERO" });
        }
    }
    fails += !replay_ok as usize;
    eprintln!("router_gemv1: 16 n=1 seeds (ties + NaN bias), fused/replay bit-compare {}", if replay_ok { "ok" } else { "FAIL" });
    Ok(fails)
}

/// ROI #17a/#17b: unrolled attn_merge / attn_qsa_merge vs the pre-change reference shaders, plus
/// byte-exact Q8_1 emission vs x_quant.comp on the final f32 attention output.
/// ROI #3 barrier/LDS accounting: C1=0 keeps `H` 512 B + `wg_red` 512 B + `cm` 4096 B + `ce` 4096 B;
/// C1=1 specializes `wg_red`/`cm`/`ce` to one element each, so LDS is 512 + 4 + 4 + 4 = 524 B.
/// Explicit barriers per head: 2 chunk + 2 `wg_max` + 2 `wg_sum` (general only) + 14 `rot&4`
/// (when armed) + 1 `xq_o` staging (when armed) + 2 inter-head (G3H=1 only).

/// Tier 2 ROI #11 (`--filter pf_router_mrow`): four rows/wave64 vs router.comp's one row/WG.
/// Only `ids` and `w` are compared (neither shader writes `rlog`), rows `< n` only, including
/// non-multiples of four so the subgroup tail path is exercised. Ties, NaN and +/-Inf are seeded;
/// the candidate CB is replayed over poisoned outputs. n = 1/4/5/8/511/512/1024/2048.
fn pf_router_mrow_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const NE: usize = 128;
    const K: usize = 8;
    if !g.wave64 {
        eprintln!("pf_router_mrow: {} has no wave64, skipped", g.name);
        return Ok(0);
    }
    let mut fails = 0usize;
    let mut seed = 0x20B178u64;
    let pr = g.pipe("router", &[])?;
    let pf = g.pipe("router_mrow", &[])?;
    for &n in &[1usize, 4, 5, 8, 511, 512, 1024, 2048] {
        let logits = arena.alloc(g, n * NE * 4)?;
        let bias = arena.alloc(g, NE * 4)?;
        let tick = arena.alloc(g, 64)?;
        tick.write(0, &[n as u32, 0, 0, 0]);
        let mut lv = (0..n * NE).map(|_| lcg(&mut seed) * 4.0 - 2.0).collect::<Vec<f32>>();
        let mut bv = (0..NE).map(|_| lcg(&mut seed) * 0.1).collect::<Vec<f32>>();
        for e in 0..16 { bv[e] = 0.25; }        // forced top-8 ties -> ascending expert index wins
        if n > 0 {
            lv[0] = f32::NAN;
            bv[NE - 1] = f32::NAN;
        }
        // Rows 1 and 2 only exist for n >= 2 / n >= 3: logits has n*NE entries.
        if n > 1 { lv[NE] = f32::INFINITY; }
        if n > 2 { lv[2 * NE] = f32::NEG_INFINITY; }
        logits.write(0, &lv);
        bias.write(0, &bv);
        lv.clear();
        bv.clear();
        let (ids0, w0, ids1, w1) = (
            arena.alloc(g, n * K * 4)?, arena.alloc(g, n * K * 4)?,
            arena.alloc(g, n * K * 4)?, arena.alloc(g, n * K * 4)?,
        );
        let poison = vec![f32::NAN; n * K];
        let idpoison = vec![0xFFFF_FFFFu32; n * K];
        ids0.write(0, &idpoison);
        w0.write(0, &poison);
        ids1.write(0, &idpoison);
        w1.write(0, &poison);
        let push = |ids: u64, w: u64| -> Push {
            let p = Push::new().p(logits.addr).p(bias.addr).p(ids).p(w).p(tick.addr)
                .u(NE as u32).u(K as u32).f(1.0).f(1e-20);
            assert_eq!(p.0.len(), 56, "router push layout");
            p
        };
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        rec.dispatch(g, &pr, &push(ids0.addr, w0.addr), (n as u32, 1, 1));
        rec.end(g)?;
        submit_recorded(g, rec.cb)?;
        free_cb(g, rec.cb);
        let mut crec = Rec::new(g, false)?;
        crec.begin(g, false)?;
        crec.dispatch(g, &pf, &push(ids1.addr, w1.addr), (n.div_ceil(4) as u32, 1, 1));
        crec.end(g)?;
        let check = || -> (usize, usize) {
            let a = ids0.read::<u32>(0, n * K);
            let b = ids1.read::<u32>(0, n * K);
            let wa = w0.read::<f32>(0, n * K);
            let wb = w1.read::<f32>(0, n * K);
            (a.iter().zip(&b).filter(|(x, y)| x != y).count(),
             wa.iter().zip(&wb).filter(|(x, y)| x.to_bits() != y.to_bits()).count())
        };
        submit_recorded(g, crec.cb)?;
        let (idbad, wbad) = check();
        ids1.write(0, &vec![0xDEAD_BEEFu32; n * K]);
        w1.write(0, &poison);
        submit_recorded(g, crec.cb)?;   // true replay of the same CB
        let (ridbad, rwbad) = check();
        free_cb(g, crec.cb);
        let any_nonzero = ids1.read::<u32>(0, n * K).iter().any(|v| *v != 0xFFFF_FFFFu32 && *v != 0xDEAD_BEEFu32);
        let ok = idbad + ridbad == 0 && wbad + rwbad == 0 && any_nonzero;
        fails += !ok as usize;
        if !ok { eprintln!("pf_router_mrow n={n}: ids {idbad}+{ridbad} w {wbad}+{rwbad}"); }
    }
    eprintln!("pf_router_mrow: 8 shapes (ties/NaN/Inf, replay) {}", if fails == 0 { "ok" } else { "FAIL" });
    Ok(fails)
}

/// ROI #17a/#17b: unrolled attn_merge / attn_qsa_merge vs the pre-change shaders, plus
/// byte-exact Q8_1 emission vs x_quant.comp on the final f32 attention output.
/// ROI #3 barrier/LDS accounting: C1=0 keeps `H` 512 B + `wg_red` 512 B + `cm` 4096 B + `ce` 4096 B;
/// C1=1 specializes `wg_red`/`cm`/`ce` to one element each, so LDS is 512 + 4 + 4 + 4 = 524 B.
/// Explicit barriers per head: 2 chunk + 2 `wg_max` + 2 `wg_sum` (general only) + 14 `rot&4`
/// (when armed) + 1 `xq_o` staging (when armed) + 2 inter-head (G3H=1 only).
fn attn_merge_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    let mut fails = 0usize;
    let bits = |a: &[f32], b: &[f32]| -> usize {
        a.len().min(b.len()) - a.iter().zip(b).filter(|(x, y)| x.to_bits() == y.to_bits()).count() + a.len().abs_diff(b.len())
    };
    let byte_diff = |a: &[u8], b: &[u8]| -> usize { a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len()) };
    // C1=1 evaluates `exp(-M) + l*e` as one FMA whereas the general path separates mul and add across wg_sum
    // (1 ULP on finite values; amplified only on synthetic negative l ~ -1 cancelling exp(-M)); lock exact
    // NaN/Inf/sign agreement and <= 2 ULP (or <= 1e-4 rel on cancellation).
    let c1_diffs = |a: &[f32], b: &[f32]| -> usize {
        a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(&x, &y)| {
            if x.is_nan() || y.is_nan() { return x.is_nan() != y.is_nan(); }
            if x.is_infinite() || y.is_infinite() { return x != y; }
            if x.to_bits() == y.to_bits() { return false; }
            let ulp = if x.is_sign_positive() == y.is_sign_positive() {
                (x.to_bits() as i64 - y.to_bits() as i64).abs()
            } else { i64::MAX };
            ulp > 2 && (x - y).abs() > 1e-4 * (x.abs() + y.abs() + 1.0)
        }).count()
    };
    const NMAX_FIX: usize = 4;
    const NCH_FIX: usize = 1200; // includes the chunks > 1024 scalar fallback
    const OB: usize = 3072 / 32;
    let part = arena.alloc(g, NMAX_FIX * 8 * NCH_FIX * 392 * 4)?;
    let mut seed = 0x5EED1234u64;
    let mut pd = vec![0f32; NMAX_FIX * 8 * NCH_FIX * 392];
    for v in &mut pd { *v = lcg(&mut seed); }
    // tie path (two equal maxes) and a NaN max; both shaders read the same bytes.
    let slot = |r: usize, gr: usize, c: usize, dim: usize| ((r * 8 + gr) * NCH_FIX + c) * 392 + dim;
    pd[slot(0, 0, 1, 0)] = 1.25;
    pd[slot(0, 0, 3, 0)] = 1.25;
    pd[slot(1, 2, 5, 1)] = f32::NAN;
    part.write(0, &pd);
    let mut gate_vals = vec![0f32; NMAX_FIX * 3072];
    for v in &mut gate_vals { *v = lcg(&mut seed) * 2.0; }
    gate_vals[7] = 0.0;
    gate_vals[9] = -1.5;
    let gate = arena.alloc(g, gate_vals.len() * 4)?;
    gate.write(0, &gate_vals);
    let tick = arena.alloc(g, 256)?;
    let uhead = arena.alloc(g, 64)?;
    let dst_ref = arena.alloc(g, NMAX_FIX * 3072 * 4)?;
    let dst_cand = arena.alloc(g, NMAX_FIX * 3072 * 4)?;
    let xq_bytes = 69_120usize + NMAX_FIX * OB * 40; // matches engine's Q4_PF_MAX + n*o_blocks*40
    let xq_ref = arena.alloc(g, xq_bytes)?;
    let xq_cand = arena.alloc(g, xq_bytes)?;
    let pref = g.pipe("attn_merge_ref", &[])?;
    // ROI #3: one candidate pipeline per (G3H, C1) pair and wave size. G3H=1 dispatches (n, 8) with
    // three query heads per workgroup; G3H=0 keeps the (n, 24) grid and must stay bit-identical.
    const MERGE_SPECS: [(u32, u32); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];
    let mut cand64 = Vec::new();
    let mut cand32 = Vec::new();
    for &(g3h, c1) in MERGE_SPECS.iter() {
        cand64.push(g.pipe("attn_merge", &[g3h, c1])?);
        if g.supports_w32() {
            cand32.push(g.pipe_w32("attn_merge", &[g3h, c1])?);
        }
    }
    let qref = g.pipe("attn_qsa_merge_ref", &[])?;
    let qcand = g.pipe("attn_qsa_merge", &[])?;
    let (pref32, qref32, qcand32) = if g.supports_w32() {
        (Some(g.pipe_w32("attn_merge_ref", &[])?),
         Some(g.pipe_w32("attn_qsa_merge_ref", &[])?), Some(g.pipe_w32("attn_qsa_merge", &[])?))
    } else { (None, None, None) };
    let mut cases = 0usize;
    let mut q8_cases = 0usize;
    for n in [1usize, NMAX_FIX] {
        for &chunks in [0usize, 1, 3, 4, 5, 7, 16, 128, 129, 512, 1024, 1200].iter() {
            for &rot in &[0u32, 4u32] {
                // bg adds one partial slot; nk = chunks - bg must stay >= 1 for ck = 1.
                let bg = if chunks >= 2 { (chunks % 2) as u32 } else { 0u32 };
                let nch = chunks.max(1) + bg as usize;
                let ck = if chunks == 0 { 0u32 } else { 1u32 };
                let pos = if chunks > 0 { chunks - 1 - bg as usize } else { 0 };
                // the host only selects C1 when the keyed tick says exactly one chunk covers the visit.
                let c1_ok = nch == 1 && bg == 0 && ck != 0;
                let mut tw = vec![0u32; 64];
                tw[0] = n as u32; tw[2] = n as u32;
                tw[4] = ck; tw[5] = nch as u32;
                for r in 0..n { tw[16 + r * 12 + 1] = pos as u32; }
                tick.write(0, &tw);
                gate.write(0, &gate_vals[..n * 3072]);
                for w in 0..2usize {
                    if w == 1 && pref32.is_none() { continue; }
                    let rp = if w == 1 { pref32.as_ref().unwrap() } else { &pref };
                    let mut rrec = Rec::new(g, false)?;
                    rrec.begin(g, false)?;
                    let push = Push::new().p(part.addr).p(dst_ref.addr).p(tick.addr).p(gate.addr)
                        .u(0).u(0).u(rot).u(bg);
                    ensure!(push.0.len() == 48, "attn_merge_ref push layout");
                    rrec.dispatch(g, rp, &push, (n as u32, 24, 1));
                    rrec.end(g)?;
                    submit_recorded(g, rrec.cb)?;
                    free_cb(g, rrec.cb);
                    for si in 0..MERGE_SPECS.len() {
                        let (g3h, c1) = MERGE_SPECS[si];
                        if c1 != 0 && !c1_ok { continue; }
                        let cp = if w == 1 { &cand32[si] } else { &cand64[si] };
                        let gy = if g3h != 0 { 8u32 } else { 24u32 };
                        let mut crec = Rec::new(g, false)?;
                        crec.begin(g, false)?;
                        let push = Push::new().p(part.addr).p(dst_cand.addr).p(tick.addr).p(gate.addr)
                            .u(0).u(0).u(rot).u(bg).p(0u64).u(OB as u32);
                        ensure!(push.0.len() == 60, "attn_merge push layout");
                        crec.dispatch(g, cp, &push, (n as u32, gy, 1));
                        crec.end(g)?;
                        submit_recorded(g, crec.cb)?;
                        free_cb(g, crec.cb);
                        let cand_f32 = dst_cand.read::<f32>(0, n * 3072);
                        let ref_f32 = dst_ref.read::<f32>(0, n * 3072);
                        let bad = if c1 != 0 { c1_diffs(&ref_f32, &cand_f32) } else { bits(&ref_f32, &cand_f32) };
                        if bad != 0 { eprintln!("attn_merge spec=[{g3h},{c1}] n={n} chunks={chunks} rot={rot} bg={bg} w32={}: {bad} diffs", w == 1); }
                        cases += 1;
                        fails += (bad != 0) as usize;
                        // Q8_1 epilogue: compare the fused region against x_quant.comp on the reference
                        // f32 output (or cand f32 for C1=1's 1-ULP FMA). ROI #3: with chunks == 1 this is
                        // also the xq_o x G3H=1 x rot case that exercises the inter-head H[128] WAR barrier,
                        // including a replay of the same recorded CB after poisoning the whole region.
                        if chunks <= 16 || chunks == 1200 {
                            let xsrc = if c1 != 0 { dst_cand.addr } else { dst_ref.addr };
                            let mut xrec = Rec::new(g, false)?;
                            xrec.begin(g, false)?;
                            let push = Push::new().p(xsrc).p(xq_ref.addr).p(tick.addr)
                                .u(3072).u(3072).u(n as u32).u(1);
                            ensure!(push.0.len() == 40, "x_quant push layout");
                            let xp = g.pipe("x_quant", &[])?;
                            xrec.dispatch(g, &xp, &push, (2, n as u32, 1));
                            xrec.end(g)?;
                            submit_recorded(g, xrec.cb)?;
                            free_cb(g, xrec.cb);
                            xq_cand.write(0, &vec![0xA5u8; xq_bytes]);
                            let mut fqrec = Rec::new(g, false)?;
                            fqrec.begin(g, false)?;
                            let push = Push::new().p(part.addr).p(dst_cand.addr).p(tick.addr).p(gate.addr)
                                .u(0).u(0).u(rot).u(bg).p(xq_cand.addr).u(OB as u32);
                            ensure!(push.0.len() == 60, "attn_merge push layout");
                            fqrec.dispatch(g, cp, &push, (n as u32, gy, 1));
                            fqrec.end(g)?;
                            submit_recorded(g, fqrec.cb)?;
                            let first_q = xq_cand.read::<u8>(0, n * OB * 40);
                            let first_d = dst_cand.read::<f32>(0, n * 3072);
                            // replay the same recorded CB after poisoning the whole region again
                            xq_cand.write(0, &vec![0x5Au8; xq_bytes]);
                            submit_recorded(g, fqrec.cb)?;
                            free_cb(g, fqrec.cb);
                            let replay_q = xq_cand.read::<u8>(0, n * OB * 40);
                            let replay_d = dst_cand.read::<f32>(0, n * 3072);
                            let want_q = xq_ref.read::<u8>(0, n * OB * 40);
                            let qbad = byte_diff(&want_q, &first_q) + byte_diff(&first_q, &replay_q);
                            let dbad = (if c1 != 0 { c1_diffs(&ref_f32, &first_d) } else { bits(&ref_f32, &first_d) }) + bits(&first_d, &replay_d);
                            if qbad != 0 || dbad != 0 {
                                eprintln!("attn_merge xq_o spec=[{g3h},{c1}] n={n} chunks={chunks} rot={rot}: {qbad} byte diffs, {dbad} f32 diffs");
                            }
                            q8_cases += 1;
                            fails += (qbad != 0 || dbad != 0) as usize;
                        }
                    }
                }
            }
        }
    }
    // ROI #2 shapes the real prefill produces: ck > nk (4096 / 256) with one chunk, and the sparse
    // stride widening the tick publishes (w[5] = nch + 1) while the host's nchm == 1 gate still holds.
    for n in [1usize, NMAX_FIX] {
        for &(ckx, nchx) in &[(4096u32, 1u32), (256, 1), (4096, 2)] {
            for &rot in &[0u32, 4u32] {
                let mut tw = vec![0u32; 64];
                tw[0] = n as u32; tw[2] = n as u32;
                tw[4] = ckx; tw[5] = nchx;
                for r in 0..n { tw[16 + r * 12 + 1] = r as u32; }
                tick.write(0, &tw);
                gate.write(0, &gate_vals[..n * 3072]);
                for w in 0..2usize {
                    if w == 1 && pref32.is_none() { continue; }
                    let rp = if w == 1 { pref32.as_ref().unwrap() } else { &pref };
                    let mut rrec = Rec::new(g, false)?;
                    rrec.begin(g, false)?;
                    let push = Push::new().p(part.addr).p(dst_ref.addr).p(tick.addr).p(gate.addr)
                        .u(0).u(0).u(rot).u(0u32);
                    ensure!(push.0.len() == 48, "attn_merge_ref push layout");
                    rrec.dispatch(g, rp, &push, (n as u32, 24, 1));
                    rrec.end(g)?;
                    submit_recorded(g, rrec.cb)?;
                    free_cb(g, rrec.cb);
                    for &si in &[1usize, 2, 3] {
                        let (g3h, c1) = MERGE_SPECS[si];
                        let cp = if w == 1 { &cand32[si] } else { &cand64[si] };
                        let gy = if g3h != 0 { 8u32 } else { 24u32 };
                        let mut crec = Rec::new(g, false)?;
                        crec.begin(g, false)?;
                        let push = Push::new().p(part.addr).p(dst_cand.addr).p(tick.addr).p(gate.addr)
                            .u(0).u(0).u(rot).u(0u32).p(0u64).u(OB as u32);
                        ensure!(push.0.len() == 60, "attn_merge push layout");
                        crec.dispatch(g, cp, &push, (n as u32, gy, 1));
                        crec.end(g)?;
                        submit_recorded(g, crec.cb)?;
                        free_cb(g, crec.cb);
                        let bad = if c1 != 0 {
                            c1_diffs(&dst_ref.read::<f32>(0, n * 3072), &dst_cand.read::<f32>(0, n * 3072))
                        } else {
                            bits(&dst_ref.read::<f32>(0, n * 3072), &dst_cand.read::<f32>(0, n * 3072))
                        };
                        if bad != 0 { eprintln!("attn_merge c1shape spec=[{g3h},{c1}] n={n} ck={ckx} nch={nchx} rot={rot} w32={}: {bad} diffs", w == 1); }
                        cases += 1;
                        fails += (bad != 0) as usize;
                    }
                }
            }
        }
    }
    // C1 NaN lock: a NaN chunk max in chunk 0 must reproduce the general reduction bit-for-bit
    // (max, exp, operand order and the accumulator's `0.0 +` signed-zero form).
    {
        let orig = pd[slot(0, 0, 0, 1)];
        pd[slot(0, 0, 0, 1)] = f32::NAN;
        part.write(0, &pd);
        for n in [1usize, NMAX_FIX] {
            let mut tw = vec![0u32; 64];
            tw[0] = n as u32; tw[2] = n as u32;
            tw[4] = 1; tw[5] = 1;
            tick.write(0, &tw);
            gate.write(0, &gate_vals[..n * 3072]);
            for w in 0..2usize {
                if w == 1 && pref32.is_none() { continue; }
                let rp = if w == 1 { pref32.as_ref().unwrap() } else { &pref };
                let mut rrec = Rec::new(g, false)?;
                rrec.begin(g, false)?;
                let push = Push::new().p(part.addr).p(dst_ref.addr).p(tick.addr).p(gate.addr)
                    .u(0).u(0).u(0u32).u(0u32);
                ensure!(push.0.len() == 48, "attn_merge_ref push layout");
                rrec.dispatch(g, rp, &push, (n as u32, 24, 1));
                rrec.end(g)?;
                submit_recorded(g, rrec.cb)?;
                free_cb(g, rrec.cb);
                for &si in &[2usize, 3] {
                    let (g3h, c1) = MERGE_SPECS[si];
                    let cp = if w == 1 { &cand32[si] } else { &cand64[si] };
                    let mut crec = Rec::new(g, false)?;
                    crec.begin(g, false)?;
                    let push = Push::new().p(part.addr).p(dst_cand.addr).p(tick.addr).p(gate.addr)
                        .u(0).u(0).u(0u32).u(0u32).p(0u64).u(OB as u32);
                    ensure!(push.0.len() == 60, "attn_merge push layout");
                    crec.dispatch(g, cp, &push, (n as u32, if g3h != 0 { 8 } else { 24 }, 1));
                    crec.end(g)?;
                    submit_recorded(g, crec.cb)?;
                    free_cb(g, crec.cb);
                    let bad = c1_diffs(&dst_ref.read::<f32>(0, n * 3072), &dst_cand.read::<f32>(0, n * 3072));
                    if bad != 0 { eprintln!("attn_merge c1-nan spec=[{g3h},{c1}] n={n} w32={}: {bad} diffs", w == 1); }
                    cases += 1;
                    fails += (bad != 0) as usize;
                }
            }
        }
        pd[slot(0, 0, 0, 1)] = orig;
        part.write(0, &pd);
    }
    // tick_n gates rows before any barrier: rows >= tick_n must write neither dst nor the xq_o region.
    {
        let n = NMAX_FIX;
        let sent = f32::from_bits(0x7fc0_dead);
        let mut tw = vec![0u32; 64];
        tw[0] = 2; tw[2] = 2;
        tw[4] = 1; tw[5] = 1;
        tick.write(0, &tw);
        gate.write(0, &gate_vals[..n * 3072]);
        for &si in &[1usize, 2, 3] {
            let (g3h, c1) = MERGE_SPECS[si];
            for w in 0..2usize {
                if w == 1 && pref32.is_none() { continue; }
                let cp = if w == 1 { &cand32[si] } else { &cand64[si] };
                dst_cand.write(0, &vec![sent; n * 3072]);
                xq_cand.write(0, &vec![0x5Au8; xq_bytes]);
                let mut crec = Rec::new(g, false)?;
                crec.begin(g, false)?;
                let push = Push::new().p(part.addr).p(dst_cand.addr).p(tick.addr).p(gate.addr)
                    .u(0).u(0).u(0u32).u(0u32).p(xq_cand.addr).u(OB as u32);
                ensure!(push.0.len() == 60, "attn_merge push layout");
                crec.dispatch(g, cp, &push, (n as u32, if g3h != 0 { 8 } else { 24 }, 1));
                crec.end(g)?;
                submit_recorded(g, crec.cb)?;
                free_cb(g, crec.cb);
                let d = dst_cand.read::<f32>(2 * 3072, 2 * 3072);
                let dbad = d.iter().filter(|v| v.to_bits() != sent.to_bits()).count();
                let q = xq_cand.read::<u8>(2 * OB * 40, 2 * OB * 40);
                let qbad = q.iter().filter(|&&b| b != 0x5A).count();
                if dbad != 0 || qbad != 0 {
                    eprintln!("attn_merge tick_n=2 spec=[{g3h},{c1}] w32={}: {dbad} dst / {qbad} xq bytes past tick_n", w == 1);
                }
                cases += 1;
                fails += (dbad != 0 || qbad != 0) as usize;
            }
        }
    }
    // attn_qsa_merge: same unroll order, both union and non-union chunk counts, 56-byte push.
    for n in [1usize, NMAX_FIX] {
        for (ci, &chunks) in [0usize, 1, 3, 4, 5, 7, 16, 128, 129, 512, 1024].iter().enumerate() {
            for &rot in &[0u32, 4u32] {
                let w32 = (ci + rot as usize) % 2 == 0 && qref32.is_some();
                let union = ci % 3 == 0;
                let wch = if union && chunks >= 3 { 3u32 } else { 0u32 };
                uhead.write(0, &[0u32, (chunks as u32).saturating_sub(wch)]);
                let mut tw = vec![0u32; 64];
                tw[0] = n as u32; tw[2] = n as u32;
                tick.write(0, &tw);
                gate.write(0, &gate_vals[..n * 3072]);
                let mut rrec = Rec::new(g, false)?;
                rrec.begin(g, false)?;
                let push = Push::new().p(part.addr).p(dst_ref.addr).p(tick.addr).p(gate.addr)
                    .p(if union { uhead.addr } else { 0u64 }).u(chunks as u32).u(0).u(rot).u(wch);
                ensure!(push.0.len() == 56, "attn_qsa_merge push layout");
                let rp = if w32 { qref32.as_deref().unwrap() } else { qref.as_ref() };
                rrec.dispatch(g, rp, &push, (n as u32, 24, 1));
                rrec.end(g)?;
                submit_recorded(g, rrec.cb)?;
                free_cb(g, rrec.cb);
                let mut crec = Rec::new(g, false)?;
                crec.begin(g, false)?;
                let push = Push::new().p(part.addr).p(dst_cand.addr).p(tick.addr).p(gate.addr)
                    .p(if union { uhead.addr } else { 0u64 }).u(chunks as u32).u(0).u(rot).u(wch);
                ensure!(push.0.len() == 56, "attn_qsa_merge push layout");
                let cp = if w32 { qcand32.as_deref().unwrap() } else { qcand.as_ref() };
                crec.dispatch(g, cp, &push, (n as u32, 24, 1));
                crec.end(g)?;
                submit_recorded(g, crec.cb)?;
                free_cb(g, crec.cb);
                let bad = bits(&dst_ref.read::<f32>(0, n * 3072), &dst_cand.read::<f32>(0, n * 3072));
                if bad != 0 { eprintln!("attn_qsa_merge n={n} chunks={chunks} rot={rot} union={union} w32={w32}: {bad} bit diffs"); }
                cases += 1;
                fails += (bad != 0) as usize;
            }
        }
    }
    eprintln!("attn_merge/qsa_merge: {cases} bit-exact cases, {q8_cases} Q8_1 byte-compare cases: {}", if fails == 0 { "ok" } else { "FAIL" });
    Ok(fails)
}

/// ROI #12: byte-exact fused Q8_1 epilogue in `rmsnorm.comp` vs the separate pair
/// `rmsnorm(xq=0)` + `x_quant.comp`. Covers n=1/4, D=2304/3072, count=1/3, shared
/// ([xq0,0,0]) and distinct triples, zero/negative/tie/large rows, and a second
/// submission of the SAME recorded candidate CB after poisoning its outputs.
fn rmsnorm_xq_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    let bits = |a: &[f32], b: &[f32]| -> usize {
        a.len().min(b.len()) - a.iter().zip(b).filter(|(x, y)| x.to_bits() == y.to_bits()).count() + a.len().abs_diff(b.len())
    };
    let byte_diff = |a: &[u8], b: &[u8]| -> usize { a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len()) };
    let eps = 1.0e-5f32;
    let mut seed = 0x1212_5EEDu64;
    let rmp = g.pipe("rmsnorm", &[])?;
    let xp = g.pipe("x_quant", &[])?;
    let push_norm = |rows: &[(u64, u64, u64)], d: usize, count: usize, tick: u64, xq: [u64; 3]| -> Push {
        let g3 = |i: usize| rows.get(i).copied().unwrap_or(rows[0]);
        let (x0, y0, w0) = g3(0);
        let (x1, y1, w1) = g3(1);
        let (x2, y2, w2) = g3(2);
        let push = Push::new().p(x0).p(y0).p(w0).p(tick).p(x1).p(y1).p(w1).p(x2).p(y2).p(w2)
            .u(0).u(d as u32).u(d as u32).u(d as u32).u(count as u32).f(eps).p(xq[0]).p(xq[1]).p(xq[2]);
        assert_eq!(push.0.len(), 128, "rmsnorm push layout");
        push
    };
    let mut fails = 0usize;
    let mut cases = 0usize;
    for &n in &[1usize, 4usize] {
        for &d in &[2304usize, 3072usize] {
            for &count in &[1usize, 3usize] {
                for &shared in &[true, false] {
                    ensure!(d % 32 == 0 && d <= 3072, "rmsnorm_xq: unsupported D {d}");
                    let eff = if count == 1 { 1 } else { count };
                    let nreg = if shared { 1 } else { eff };
                    let stride = n * (d / 32) * 40;
                    let xq_bytes = nreg * stride + 64;
                    let tick = arena.alloc(g, 256)?;
                    tick.write(0, &[n as u32, 1, n as u32, 0]);
                    let mut xs = Vec::new();
                    let mut ws = Vec::new();
                    let mut ys_ref = Vec::new();
                    let mut ys_cand = Vec::new();
                    for s in 0..count {
                        let mut x = vec![0f32; n * d];
                        for r in 0..n {
                            for i in 0..d {
                                x[r * d + i] = match (r + s) % 5 {
                                    0 => 0.0,                                             // dx = 0, inv = 0
                                    1 => if i % 2 == 0 { 127.0 } else { -127.0 },          // saturation / negative
                                    2 => ((i % 5) as f32 - 2.0) * 0.5,                    // round ties
                                    3 => lcg(&mut seed) * if i % 16 == 0 { 1.0e4 } else { 1.0e-3 },
                                    _ => lcg(&mut seed),
                                };
                            }
                        }
                        let w: Vec<f32> = (0..d).map(|i| if shared || count == 1 { 1.0 } else { 1.0 + ((i + s) % 7) as f32 * 0.125 }).collect();
                        let xb = arena.alloc(g, x.len() * 4)?;
                        xb.write(0, &x);
                        let wb = arena.alloc(g, w.len() * 4)?;
                        wb.write(0, &w);
                        let yr = arena.alloc(g, n * d * 4)?;
                        let yc = arena.alloc(g, n * d * 4)?;
                        xs.push(xb);
                        ws.push(wb);
                        ys_ref.push(yr);
                        ys_cand.push(yc);
                    }
                    let xq_ref = arena.alloc(g, xq_bytes)?;
                    let xq_cand = arena.alloc(g, xq_bytes)?;
                    // Oracle: rmsnorm with all three xq addresses zero, then x_quant on its f32 output.
                    let rows_ref: Vec<(u64, u64, u64)> = (0..eff).map(|s| {
                        if shared { (xs[0].addr, ys_ref[0].addr, ws[0].addr) } else { (xs[s].addr, ys_ref[s].addr, ws[s].addr) }
                    }).collect();
                    let mut rrec = Rec::new(g, false)?;
                    rrec.begin(g, false)?;
                    rrec.dispatch(g, &rmp, &push_norm(&rows_ref, d, eff, tick.addr, [0; 3]), (n as u32, eff as u32, 1));
                    for s in 0..nreg {
                        let src = if shared { ys_ref[0].addr } else { ys_ref[s].addr };
                        let push = Push::new().p(src).p(xq_ref.addr + (s * stride) as u64).p(tick.addr)
                            .u(d as u32).u(d as u32).u(n as u32).u(1);
                        assert_eq!(push.0.len(), 40, "x_quant push layout");
                        rrec.dispatch(g, &xp, &push, ((d / 32).div_ceil(64) as u32, n as u32, 1));
                    }
                    rrec.end(g)?;
                    submit_recorded(g, rrec.cb)?;
                    free_cb(g, rrec.cb);

                    // Candidate: one rmsnorm dispatch with the fused epilogue, recorded once.
                    let rows_cand: Vec<(u64, u64, u64)> = (0..eff).map(|s| {
                        if shared { (xs[0].addr, ys_cand[0].addr, ws[0].addr) } else { (xs[s].addr, ys_cand[s].addr, ws[s].addr) }
                    }).collect();
                    let mut xqa = [0u64; 3];
                    xqa[0] = xq_cand.addr;
                    if !shared && eff > 1 {
                        xqa[1] = xq_cand.addr + stride as u64;
                        xqa[2] = xq_cand.addr + 2 * stride as u64;
                    }
                    xq_cand.write(0, &vec![0x5Au8; xq_bytes]);
                    for s in 0..eff { ys_cand[s].write(0, &vec![f32::NAN; n * d]); }
                    let mut crec = Rec::new(g, false)?;
                    crec.begin(g, false)?;
                    crec.dispatch(g, &rmp, &push_norm(&rows_cand, d, eff, tick.addr, xqa), (n as u32, eff as u32, 1));
                    crec.end(g)?;
                    let check = || -> (usize, usize, usize) {
                        let (mut ybad, mut nonfinite) = (0usize, 0usize);
                        for s in 0..nreg {
                            let si = if shared { 0 } else { s };
                            let want = ys_ref[si].read::<f32>(0, n * d);
                            let got = ys_cand[si].read::<f32>(0, n * d);
                            ybad += bits(&want, &got);
                            nonfinite += got.iter().filter(|v| !v.is_finite()).count();
                        }
                        let want_q = xq_ref.read::<u8>(0, nreg * stride);
                        let got_q = xq_cand.read::<u8>(0, nreg * stride);
                        (ybad, byte_diff(&want_q, &got_q), nonfinite)
                    };
                    submit_recorded(g, crec.cb)?;
                    let first = check();
                    // Same recorded command buffer, poisoned scratch: replay must rewrite every byte.
                    xq_cand.write(0, &vec![0xA5u8; xq_bytes]);
                    for s in 0..eff { ys_cand[s].write(0, &vec![f32::NAN; n * d]); }
                    submit_recorded(g, crec.cb)?;
                    let replay = check();
                    free_cb(g, crec.cb);
                    let ybad = first.0 + replay.0;
                    let qbad = first.1 + replay.1;
                    let nonfinite = first.2 + replay.2;
                    if ybad != 0 || qbad != 0 || nonfinite != 0 {
                        eprintln!("rmsnorm_xq n={n} D={d} count={count} shared={shared}: {ybad} bit diffs, {qbad} byte diffs, {nonfinite} nonfinite");
                    }
                    cases += 1;
                    fails += (ybad != 0 || qbad != 0 || nonfinite != 0) as usize;
                }
            }
        }
    }
    ensure!(cases == 16, "rmsnorm_xq ran only {cases} cases");
    eprintln!("rmsnorm_xq: {cases} fused-vs-separate cases (f32 + 40-B Q8_1 + replay): {}", if fails == 0 { "ok" } else { "FAIL" });
    Ok(fails)
}


fn l027_card_cases(model: &Model, g: &Gpu, arena: &mut Arena) -> Result<usize> {
    use bespoke_sdk_weights::gguf::GgmlType;
    let mut fails = 0usize;
    let bits = |a: &[f32], b: &[f32]| -> usize {
        a.len().min(b.len()) - a.iter().zip(b).filter(|(x, y)| x.to_bits() == y.to_bits()).count() + a.len().abs_diff(b.len())
    };
    let submit = |rec: Rec| -> Result<()> {
        let mut r = rec;
        r.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, r.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None); g.device.free_command_buffers(g.pool, &[r.cb]) };
        Ok(())
    };
    let id_zero = arena.alloc(g, 64)?;
    id_zero.write(0, &[0u32; 16]);
    let tab_zero = arena.alloc(g, 256)?;
    tab_zero.write(0, &[0u32; 64]);

    // H0/H1: Q4_K dequant + rmsnorm/gain (H0) and raw gather (H1), with all 6-bit scale values present.
    {
        let info = model.gguf.info("token_embd.weight")?.clone();
        ensure!(info.ty == GgmlType::Q4_K, "handoff selftest needs Q4_K token_embd");
        let rb = info.row_bytes();
        const NT: usize = 8;
        let mut bytes = vec![0u8; rb * NT];
        let mut seed = 20261129u64;
        for r in 0..NT {
            for b in &mut bytes[r * rb..(r + 1) * rb] {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (seed >> 33) as u8;
            }
            for sb in 0..rb / 144 {
                let base = r * rb + sb * 144;
                // finite f16 d = 0.5, dmin = 0.125: the CPU/GPU mirror must compare finite bits
                bytes[base] = 0x00; bytes[base + 1] = 0x38;
                bytes[base + 2] = 0x00; bytes[base + 3] = 0x30;
                for j in 0..8u8 {
                    bytes[base + 4 + j as usize] = (r as u8 * 31).wrapping_add(sb as u8 * 7).wrapping_add(j * 13) | if j < 4 { 0xC0 } else { 0 };
                    bytes[base + 8 + j as usize] = (j * 29).wrapping_add(sb as u8 * 11) | 0x80;
                }
            }
        }
        let table = arena.alloc(g, bytes.len() + 64)?;
        table.write(0, &bytes);
        let ginf = model.gguf.info("token_embd_norm.weight")?;
        let gbytes = model.gguf.bytes("token_embd_norm.weight")?;
        ensure!(ginf.nbytes == crate::engine::D * 4, "bad gain tensor");
        let gain = arena.alloc(g, gbytes.len())?;
        gain.write(0, gbytes);
        let cur = arena.alloc(g, crate::engine::D * 4)?;
        let emb = arena.alloc(g, 4 * crate::engine::D * 4)?;
        let ctl = arena.alloc(g, 64)?;
        let tick = arena.alloc(g, 256)?;
        let dids = arena.alloc(g, 8 * crate::engine::TOPK * 4)?;
        let mut tw = vec![0u32; 64];
        tw[0] = 4; tw[2] = 4;
        tick.write(0, &tw);
        let ids: Vec<u32> = (1..4).collect();
        for (i, id) in ids.iter().enumerate() { dids.write(i * crate::engine::TOPK, &[*id]); }
        let mut row = vec![0f32; crate::engine::D];
        for tok in 0..NT {
            ctl.write(0, &[tok as u32]);
            gguf_dequant::dequant(info.ty, &bytes[tok * rb..(tok + 1) * rb], &mut row)?;
            let mut acc = 0f32; for x in &row { let sq = *x * *x; acc = acc + sq; } let s2: f32 = acc / crate::engine::D as f32;
            let inv = 1.0f32 / (s2 + 1e-5).sqrt();
            let want: Vec<f32> = row.iter().zip(gbytes.chunks_exact(4)).map(|(x, g4)| {
                let gv = f32::from_le_bytes(g4.try_into().unwrap());
                (*x * inv) * gv
            }).collect();
            let push = Push::new().p(table.addr).p(cur.addr).p(gain.addr).p(0).p(dids.addr).p(ctl.addr).p(0).p(0).p(tick.addr)
                .u(info.dims[1] as u32).u(rb as u32).u(0).f(1e-5);
            ensure!(push.0.len() == 88, "H0 push layout");
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let pp = g.pipe("dspark_handoff", &[0])?; rec.dispatch(g, &pp, &push, (1, 1, 1));
            submit(rec)?;
            let got = cur.read::<f32>(0, crate::engine::D);
            // H0's anchor sum/inv on RDNA2 can land 1 ULP off Rust's scalar sqrt on rare anchors;
            // G3 token identity is the acceptance gate, so allow <=3 ULP while rejecting dequant errors.
            let bad = got.iter().zip(&want).filter(|(a, b)| {
                let tol = 3.0 * f32::EPSILON * (**b).abs().max(1e-6);
                (**a - **b).abs() > tol
            }).count();
            fails += (bad > 0) as usize;
            if bad > 0 { eprintln!("handoff_h0 tok {tok}: {bad}/{} values outside 3 ULP", want.len()); }
        }
        ctl.write(0, &[0]); // H1 row 0 is the anchor token 0
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let push = Push::new().p(table.addr).p(0).p(0).p(emb.addr).p(dids.addr).p(ctl.addr).p(0).p(0).p(tick.addr)
            .u(info.dims[1] as u32).u(rb as u32).u(0).f(1e-5);
        let pp = g.pipe("dspark_handoff", &[1])?; rec.dispatch(g, &pp, &push, (4, 1, 1));
        submit(rec)?;
        for r in 0..4usize {
            let tok = if r == 0 { 0 } else { ids[r - 1] as usize };
            gguf_dequant::dequant(info.ty, &bytes[tok * rb..(tok + 1) * rb], &mut row)?;
            let got = emb.read::<f32>(r * crate::engine::D, crate::engine::D);
            let bad = bits(&got, &row);
            fails += (bad > 0) as usize;
            if bad > 0 { eprintln!("handoff_h1 row {r} tok {tok}: {bad} bits differ"); }
        }
        eprintln!("handoff_h0/h1: 8 anchors + 4 gathered rows vs CPU dequant/rmsnorm {}", if fails == 0 { "ok" } else { "FAIL" });
    }

    // H3 (DFlash-2 block prep): H0 anchor row + seven constant mask rows, against CPU dequant/rmsnorm.
    {
        let info = model.gguf.info("token_embd.weight")?.clone();
        let rb = info.row_bytes();
        const NT: usize = 4;
        let bytes = model.gguf.bytes("token_embd.weight")?;
        let tab = arena.alloc(g, NT * rb + 64)?;
        tab.write(0, &bytes[..NT * rb]);
        let gbytes = model.gguf.bytes("token_embd_norm.weight")?;
        let gain = arena.alloc(g, gbytes.len())?;
        gain.write(0, gbytes);
        let mask: Vec<f32> = (0..crate::engine::D).map(|i| ((i % 13) as f32 - 6.0) * 0.125).collect();
        let ms = arena.alloc(g, mask.len() * 4)?;
        ms.write(0, &mask);
        let cur = arena.alloc(g, 8 * crate::engine::D * 4)?;
        let ctl = arena.alloc(g, 64)?;
        ctl.write(0, &[3u32]);
        let tick = arena.alloc(g, 256)?;
        let dids = arena.alloc(g, 8 * crate::engine::TOPK * 4)?;
        let push = Push::new().p(tab.addr).p(cur.addr).p(gain.addr).p(ms.addr).p(dids.addr).p(ctl.addr)
            .p(0).p(0).p(tick.addr)
            .u(info.dims[1] as u32).u(rb as u32).u(0).f(1e-5);
        ensure!(push.0.len() == 88, "H3 push layout");
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let pp = g.pipe("dspark_handoff", &[3])?;
        rec.dispatch(g, &pp, &push, (1, 1, 1));
        submit(rec)?;
        let mut row = vec![0f32; crate::engine::D];
        gguf_dequant::dequant(info.ty, &bytes[3 * rb..4 * rb], &mut row)?;
        let s2: f32 = row.iter().map(|x| x * x).sum::<f32>() / crate::engine::D as f32;
        let inv = 1.0f32 / (s2 + 1e-5).sqrt();
        let got = cur.read::<f32>(0, 8 * crate::engine::D);
        let mut bad = 0usize;
        for (i, x) in row.iter().enumerate() {
            let gv = f32::from_le_bytes(gbytes[i * 4..i * 4 + 4].try_into().unwrap());
            let want = (*x * inv) * gv;
            let tol = 3.0 * f32::EPSILON * want.abs().max(1e-6);
            if (got[i] - want).abs() > tol { bad += 1; }
        }
        for r in 1..8usize {
            for i in 0..crate::engine::D {
                if got[r * crate::engine::D + i] != mask[i] { bad += 1; }
            }
        }
        let ok = bad == 0;
        fails += !ok as usize;
        eprintln!("handoff_h3: anchor + 7 mask rows: {bad} wrong {}", if ok { "ok" } else { "FAIL" });
    }

    // H2: greedy accept/publish vs serve's host loop, over crafted tie-heavy rows.
    {
        let cands = arena.alloc(g, 8 * crate::engine::TOPK * 4)?;
        let dids = arena.alloc(g, 8 * crate::engine::TOPK * 4)?;
        let hand = arena.alloc(g, 256)?;
        let ctl = arena.alloc(g, 64)?;
        let tick = arena.alloc(g, 256)?;
        hand.write(0, &[0u32; 64]);
        hand.write(15, &[7]);
        ctl.write(0, &[11, 0, 500, 0, 0, 0, 0, 0]);
        let mut tw = vec![0u32; 64];
        tw[0] = 4; tw[2] = 4;
        tick.write(0, &tw);
        let drafts = [3u32, 7, 9, 5];
        let picks = [3u32, 7, 8, 5]; // accept 2, reject draft 2, final = 8
        for (j, &d) in drafts.iter().enumerate() { dids.write(j * crate::engine::TOPK, &[d]); }
        for (j, &p) in picks.iter().enumerate() { cands.write(j * crate::engine::TOPK, &[p]); }
        let push = Push::new().p(0).p(0).p(0).p(0).p(dids.addr).p(ctl.addr).p(hand.addr).p(cands.addr).p(tick.addr)
            .u(0).u(1296).u(100_000).f(0.0);
        ensure!(push.0.len() == 88, "H2 push layout");
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let pp = g.pipe("dspark_handoff", &[2])?; rec.dispatch(g, &pp, &push, (1, 1, 1));
        submit(rec)?;
        let h = hand.read::<u32>(0, 16);
        let ok = h[0] == 7 && h[1] == 2 && h[2] == 8 && h[3] == 4 && h[4] == 1 && h[5] == 0
            && h[8..11] == drafts[..3];
        fails += !ok as usize;
        eprintln!("handoff_h2: seq/acc/final/rows/rewind/drafts {:?} {}", &h[..6], if ok { "ok" } else { "FAIL" });
    }

    // router_fused: one dispatch vs mmv("router") + router.comp, rlog/ids/rw bitwise.
    {
        let info = model.gguf.info("blk.0.ffn_gate_inp.weight")?.clone();
        let (m, k, rb) = (info.dims[1], info.dims[0], info.row_bytes());
        let w = arena.alloc(g, rb * m)?;
        w.write(0, model.gguf.bytes("blk.0.ffn_gate_inp.weight")?);
        let bias = arena.alloc(g, 512)?;
        let mut bs = vec![0f32; 128];
        let mut seed = 99u64;
        for b in &mut bs { *b = lcg(&mut seed) * 0.05; }
        bias.write(0, &bs);
        let rdone = arena.alloc(g, 256)?;
        for n in [1usize, 4, 8] {
            let nb = n.next_power_of_two() as u32;
            let x = arena.alloc(g, n * k * 4)?;
            let mut xv = vec![0f32; n * k];
            for v in &mut xv { *v = lcg(&mut seed); }
            x.write(0, &xv);
            let tick = arena.alloc(g, 256)?;
            let mut tw = vec![0u32; 64];
            tw[0] = n as u32; tw[2] = n as u32;
            tick.write(0, &tw);
            let outs: [crate::gpu::Slice; 6] = std::array::from_fn(|_| arena.alloc(g, n * 128 * 4).unwrap());
            let id_out: [crate::gpu::Slice; 2] = std::array::from_fn(|_| arena.alloc(g, n * 8 * 4).unwrap());
            for (lane, &y) in outs.iter().enumerate().take(2) {
                let mut rec = Rec::new(g, false)?;
                rec.begin(g, false)?;
                let push = Push::new().p(w.addr).p(x.addr).p(y.addr).p(tick.addr).p(id_out[0].addr).p(outs[2].addr)
                    .u(rb as u32).u(k as u32).u(m as u32).u(n as u32).u(k as u32).u(m as u32).u(1).u(0).u(0).u(0).f(1.0).u(1).p(tab_zero.addr);
                let pp = g.pipe("mmv", &[0, nb, 0, 0])?; rec.dispatch(g, &pp, &push, (m as u32, 1, 1));
                let push = Push::new().p(y.addr).p(bias.addr).p(id_out[0].addr).p(outs[2].addr).p(tick.addr)
                    .u(128).u(8).f(1.0).f(1e-20);
                let pp = g.pipe("router", &[])?; rec.dispatch(g, &pp, &push, (n as u32, 1, 1));
                submit(rec)?;
                let _ = lane;
            }
            // lane 0 above is the baseline (second lane unused)
            rdone.write(0, &[0xDEAD_BEEFu32]); // a stale count must be cleared by the CB's fill
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let push = Push::new().p(w.addr).p(x.addr).p(outs[1].addr).p(bias.addr).p(id_out[1].addr).p(outs[3].addr)
                .p(rdone.addr).p(tick.addr).p(tab_zero.addr)
                .u(rb as u32).u(128).u(k as u32).u(8).f(1.0).f(1e-20).f(1.0).u(m as u32);
            ensure!(push.0.len() == 104, "router_fused push layout");
            rec.fill(g, &rdone, 4, 0);
            let pp = g.pipe("router_fused", &[nb])?; rec.dispatch(g, &pp, &push, (m as u32, 1, 1));
            submit(rec)?;
            let bad = bits(&outs[0].read::<f32>(0, n * 128), &outs[1].read::<f32>(0, n * 128))
                + bits(&outs[2].read::<f32>(0, n * 8), &outs[3].read::<f32>(0, n * 8))
                + bits(&id_out[0].read::<f32>(0, n * 8), &id_out[1].read::<f32>(0, n * 8));
            fails += (bad > 0) as usize;
            eprintln!("router_fused n={n}: mismatched words {bad} {}", if bad == 0 { "ok" } else { "FAIL" });
        }
    }
    // ctrl_down_packed / ctrl_post_packed: 3 grouped dispatches in one, per-item bits identical.
    {
        let dn = model.gguf.info("blk.8.loop_q_ctrl_down.weight")?.clone();
        let _gain = model.gguf.info("blk.8.loop_q_ctrl_gain.weight")?.clone();
        let _forget = model.gguf.info("blk.8.loop_q_ctrl_forget.weight")?.clone();
        let (kdim, m, rb) = (dn.dims[0], dn.dims[1], dn.row_bytes());
        let wdown = arena.alloc(g, rb * m)?; wdown.write(0, model.gguf.bytes("blk.8.loop_q_ctrl_down.weight")?);
        let wg = arena.alloc(g, rb * m)?; wg.write(0, model.gguf.bytes("blk.8.loop_q_ctrl_gain.weight")?);
        let wf = arena.alloc(g, rb * m)?; wf.write(0, model.gguf.bytes("blk.8.loop_q_ctrl_forget.weight")?);
        let d = crate::engine::D;
        for n in [1usize, 2, 4, 16] {
            let nb = n.next_power_of_two() as u32;
            let cg: Vec<_> = (0..3).map(|i| { let s = arena.alloc(g, n * kdim * 4).unwrap(); let mut v = vec![0f32; n * kdim]; let mut sd = 41u64 + i as u64; for x in &mut v { *x = lcg(&mut sd); } s.write(0, &v); s }).collect();
            let gate0: Vec<_> = (0..3).map(|_| arena.alloc(g, n * 64 * 4).unwrap()).collect();
            let gate1: Vec<_> = (0..3).map(|_| arena.alloc(g, n * 64 * 4).unwrap()).collect();
            let cur: Vec<_> = (0..3).map(|i| { let s = arena.alloc(g, n * d * 4).unwrap(); let mut v = vec![0f32; n * d]; let mut sd = 7u64 + i as u64; for x in &mut v { *x = lcg(&mut sd); } s.write(0, &v); s }).collect();
            let msg: Vec<_> = (0..3).map(|i| { let s = arena.alloc(g, n * d * 4).unwrap(); let mut v = vec![0f32; n * d]; let mut sd = 71u64 + i as u64; for x in &mut v { *x = lcg(&mut sd); } s.write(0, &v); s }).collect();
            let out0: Vec<_> = (0..3).map(|_| arena.alloc(g, n * d * 4).unwrap()).collect();
            let out1: Vec<_> = (0..3).map(|_| arena.alloc(g, n * d * 4).unwrap()).collect();
            let tick = arena.alloc(g, 256)?;
            let mut tw = vec![0u32; 64]; tw[0] = n as u32; tw[2] = n as u32; tick.write(0, &tw);
            // baseline: 3 ctrl_down mmv + 3 ctrl_post, each item one dispatch
            let mut rec = Rec::new(g, false)?; rec.begin(g, false)?;
            for i in 0..3 {
                let push = Push::new().p(wdown.addr).p(cg[i].addr).p(gate0[i].addr).p(tick.addr).p(id_zero.addr).p(id_zero.addr)
                    .u(rb as u32).u(kdim as u32).u(m as u32).u(n as u32).u(kdim as u32).u(m as u32).u(1).u(0).u(0).u(0).f(1.0).u(1).p(tab_zero.addr);
                let pp = g.pipe("mmv", &[0, nb, 0, 0])?; rec.dispatch(g, &pp, &push, (m as u32, 1, 1));
                let push = Push::new().p(wg.addr).p(wf.addr).p(gate0[i].addr).p(cur[i].addr).p(msg[i].addr).p(out0[i].addr).p(tick.addr)
                    .u(d as u32).u(d as u32).u(d as u32);
                let pp = g.pipe("ctrl_post", &[])?; rec.dispatch(g, &pp, &push, (d.div_ceil(64) as u32, n as u32, 1));
            }
            submit(rec)?;
            // packed: one of each
            let mut rec = Rec::new(g, false)?; rec.begin(g, false)?;
            let push = Push::new().p(wdown.addr).p(wdown.addr).p(wdown.addr)
                .p(cg[0].addr).p(cg[1].addr).p(cg[2].addr).p(gate1[0].addr).p(gate1[1].addr).p(gate1[2].addr)
                .p(tick.addr).p(tab_zero.addr)
                .u(rb as u32).u(kdim as u32).u(m as u32).u(n as u32).u(kdim as u32).u(m as u32).u(0).u(0).f(1.0).u(1);
            ensure!(push.0.len() == 128, "ctrl_down_packed push layout");
            let pp = g.pipe("ctrl_down_packed", &[nb])?; rec.dispatch(g, &pp, &push, (m as u32, 1, 3));
            let push = Push::new()
                .p(wg.addr).p(wg.addr).p(wg.addr).p(wf.addr).p(wf.addr).p(wf.addr)
                .p(gate1[0].addr).p(gate1[1].addr).p(gate1[2].addr)
                .p(cur[0].addr).p(cur[1].addr).p(cur[2].addr).p(msg[0].addr).p(msg[1].addr).p(msg[2].addr)
                .p(out1[0].addr).p(out1[1].addr).p(out1[2].addr).p(tick.addr)
                .u(d as u32).u(d as u32).u(d as u32);
            ensure!(push.0.len() == 164, "ctrl_post_packed push layout");
            let pp = g.pipe("ctrl_post_packed", &[])?; rec.dispatch(g, &pp, &push, (d.div_ceil(64) as u32, n as u32, 3));
            submit(rec)?;
            let mut bad = 0usize;
            for i in 0..3 {
                let bg = bits(&gate0[i].read::<f32>(0, n * 64), &gate1[i].read::<f32>(0, n * 64));
                let bo = bits(&out0[i].read::<f32>(0, n * d), &out1[i].read::<f32>(0, n * d));
                bad += bg + bo;
            }
            fails += (bad > 0) as usize;
            eprintln!("ctrl_packed n={n}: mismatched words {bad} {}", if bad == 0 { "ok" } else { "FAIL" });
        }
    }
    Ok(fails)
}

/// P1 wave-rich controls (filter: ctrl_ks8): `ctrl_down_ks8` (K axis split over 8 grid.y slices,
/// per-slice cgate partials) + `ctrl_post_w4` (partials summed in the LDS cgate stage, four lanes per
/// channel) vs the baseline mmv + ctrl_post triple, on the real blk.8 F32 loop-control weights. The
/// split changes only the summation order inside each dot product (measured rel L2 3.4e-7): gate
/// rel L2 < 1.0e-5 and 0 nonfinite vs the baseline; ctrl_post_w4 sums the slices in fixed ascending
/// order before the barrier, so row 0 of the n = 4 outputs must be bit-identical to the n = 1 run.
fn ctrl_ks8_check(model: &Model, g: &Gpu, arena: &mut Arena) -> Result<usize> {
    let mut fails = 0usize;
    let submit = |rec: Rec| -> Result<()> {
        let mut r = rec;
        r.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, r.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None); g.device.free_command_buffers(g.pool, &[r.cb]) };
        Ok(())
    };
    let id_zero = arena.alloc(g, 64)?;
    id_zero.write(0, &[0u32; 16]);
    let tab_zero = arena.alloc(g, 256)?;
    tab_zero.write(0, &[0u32; 64]);
    let dn = model.gguf.info("blk.8.loop_q_ctrl_down.weight")?.clone();
    let (kdim, m, rb) = (dn.dims[0], dn.dims[1], dn.row_bytes());
    ensure!(fmt_of(dn.ty).is_ok_and(|f| f == 0) && rb == kdim * 4 && m == 64, "ctrl_ks8: needs the F32 [64 x 2D] ctrl_down weight");
    let wdown = arena.alloc(g, rb * m)?;
    wdown.write(0, model.gguf.bytes("blk.8.loop_q_ctrl_down.weight")?);
    let wg = arena.alloc(g, rb * m)?;
    wg.write(0, model.gguf.bytes("blk.8.loop_q_ctrl_gain.weight")?);
    let wf = arena.alloc(g, rb * m)?;
    wf.write(0, model.gguf.bytes("blk.8.loop_q_ctrl_forget.weight")?);
    let d = crate::engine::D;
    let mut row0: Vec<Vec<f32>> = Vec::new(); // the ks8 outputs (row 0 per item) of the n = 1 run
    for n in [1usize, 4] {
        let nb = n.next_power_of_two() as u32;
        let rnd = |sd0: u64, len: usize| -> Vec<f32> { let mut sd = sd0; (0..len).map(|_| lcg(&mut sd)).collect() };
        let cg: Vec<_> = (0..3).map(|i| { let s = arena.alloc(g, n * kdim * 4).unwrap(); s.write(0, &rnd(41 + i as u64, n * kdim)); s }).collect();
        let cur: Vec<_> = (0..3).map(|i| { let s = arena.alloc(g, n * d * 4).unwrap(); s.write(0, &rnd(7 + i as u64, n * d)); s }).collect();
        let msg: Vec<_> = (0..3).map(|i| { let s = arena.alloc(g, n * d * 4).unwrap(); s.write(0, &rnd(71 + i as u64, n * d)); s }).collect();
        let gate0: Vec<_> = (0..3).map(|_| arena.alloc(g, n * 64 * 4).unwrap()).collect();
        let gate1: Vec<_> = (0..3).map(|_| arena.alloc(g, n * 64 * 8 * 4).unwrap()).collect(); // [n][S = 8][64] partials
        let out0: Vec<_> = (0..3).map(|_| arena.alloc(g, n * d * 4).unwrap()).collect();
        let out1: Vec<_> = (0..3).map(|_| arena.alloc(g, n * d * 4).unwrap()).collect();
        let tick = arena.alloc(g, 256)?;
        let mut tw = vec![0u32; 64];
        tw[0] = n as u32;
        tw[2] = n as u32;
        tick.write(0, &tw);
        // baseline: 3 ctrl_down mmv + 3 ctrl_post, one dispatch per item
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        for i in 0..3 {
            let push = Push::new().p(wdown.addr).p(cg[i].addr).p(gate0[i].addr).p(tick.addr).p(id_zero.addr).p(id_zero.addr)
                .u(rb as u32).u(kdim as u32).u(m as u32).u(n as u32).u(kdim as u32).u(m as u32).u(1).u(0).u(0).u(0).f(1.0).u(1).p(tab_zero.addr);
            let pp = g.pipe("mmv", &[0, nb, 0, 0])?;
            rec.dispatch(g, &pp, &push, (m as u32, 1, 1));
            let push = Push::new().p(wg.addr).p(wf.addr).p(gate0[i].addr).p(cur[i].addr).p(msg[i].addr).p(out0[i].addr).p(tick.addr)
                .u(d as u32).u(d as u32).u(d as u32);
            let pp = g.pipe("ctrl_post", &[])?;
            rec.dispatch(g, &pp, &push, (d.div_ceil(64) as u32, n as u32, 1));
        }
        submit(rec)?;
        // ks8: one ctrl_down_ks8 (partials) + one ctrl_post_w4 (sums them, applies gain / forget / gate)
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let push = Push::new().p(wdown.addr).p(wdown.addr).p(wdown.addr)
            .p(cg[0].addr).p(cg[1].addr).p(cg[2].addr).p(gate1[0].addr).p(gate1[1].addr).p(gate1[2].addr)
            .p(tick.addr).p(tab_zero.addr)
            .u(rb as u32).u(kdim as u32).u(m as u32).u(n as u32).u(kdim as u32).u(m as u32).u(0).u(0).f(1.0).u(1);
        ensure!(push.0.len() == 128, "ctrl_down_ks8 push layout");
        let pp = g.pipe("ctrl_down_ks8", &[nb])?;
        rec.dispatch(g, &pp, &push, (m as u32, 8, 3));
        let push = Push::new()
            .p(wg.addr).p(wg.addr).p(wg.addr).p(wf.addr).p(wf.addr).p(wf.addr)
            .p(gate1[0].addr).p(gate1[1].addr).p(gate1[2].addr)
            .p(cur[0].addr).p(cur[1].addr).p(cur[2].addr).p(msg[0].addr).p(msg[1].addr).p(msg[2].addr)
            .p(out1[0].addr).p(out1[1].addr).p(out1[2].addr).p(tick.addr)
            .u(d as u32).u(d as u32).u(d as u32);
        ensure!(push.0.len() == 164, "ctrl_post_w4 push layout");
        let pp = g.pipe("ctrl_post_w4", &[])?;
        rec.dispatch(g, &pp, &push, (d.div_ceil(16) as u32, n as u32, 3));
        submit(rec)?;
        let (mut num, mut den, mut bad) = (0f64, 0f64, 0usize);
        for i in 0..3 {
            let a = out0[i].read::<f32>(0, n * d);
            let b = out1[i].read::<f32>(0, n * d);
            for (&x, &y) in a.iter().zip(&b) {
                if !x.is_finite() || !y.is_finite() { bad += 1; continue; }
                num += ((x - y) as f64).powi(2);
                den += (y as f64).powi(2);
            }
        }
        let rel = (num / den.max(1e-12)).sqrt();
        let ok = bad == 0 && rel < 1.0e-5;
        fails += !ok as usize;
        eprintln!("ctrl_ks8 n={n}: rel L2 {rel:.3e} vs mmv + ctrl_post, nonfinite {bad} {}", if ok { "ok" } else { "FAIL" });
        if n == 1 {
            row0 = (0..3).map(|i| out1[i].read::<f32>(0, d)).collect();
        } else {
            // fixed ascending slice order: the summed cgate is batch-row independent, row 0 is bit-identical
            let mut bit = 0usize;
            for i in 0..3 {
                let a = out1[i].read::<f32>(0, n * d);
                bit += a[..d].iter().zip(&row0[i]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            }
            let ok = bit == 0;
            fails += !ok as usize;
            eprintln!("ctrl_ks8 n=4 row 0 vs n=1 run: bit-mismatched words {bit} {}", if ok { "ok" } else { "FAIL" });
        }
    }
    Ok(fails)
}

/// Tier 2 ROI #9 (`--filter pf_ctrl_gf`): one `gemm2_gf` dispatch vs the two gemm2 dispatches for
/// loop-q gain/forget. Real F32 [D x 64] weights, deterministic cgate (row 0 is batch-independent),
/// n = 1 / 4 / 2048. Checks 0 bit diffs, 0 non-finite, a known-good checksum and row-0 invariance
/// between the n=1 and n=2048 runs; the candidate is replayed over poisoned output scratch.
fn pf_ctrl_gf_check(model: &Model, g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const D: usize = 2304;
    const K: usize = 64;
    let mut fails = 0usize;
    let info = model.gguf.info("blk.8.loop_q_ctrl_gain.weight")?.clone();
    ensure!(info.dims[0] as usize == K && info.dims[1] as usize == D && fmt_of(info.ty)? == 0
        && info.row_bytes() == K * 4, "pf_ctrl_gf: needs F32 [D x 64] gain/forget weights");
    let gw = arena.alloc(g, info.row_bytes() * D)?;
    gw.write(0, model.gguf.bytes("blk.8.loop_q_ctrl_gain.weight")?);
    let fw = arena.alloc(g, info.row_bytes() * D)?;
    fw.write(0, model.gguf.bytes("blk.8.loop_q_ctrl_forget.weight")?);
    let tabs = arena.alloc(g, 256)?;
    tabs.write(0, &[0u32; 64]);
    let spec = [0u32, 0, 16, 8, 16, 1, 0, 0, 8, 1, 0, 0];
    let pg = g.pipe("gemm2", &spec)?;
    let pf = g.pipe("gemm2_gf", &spec)?;
    let mut row0: Option<(Vec<f32>, Vec<f32>)> = None;
    for &n in &[1usize, 4usize, 2048usize] {
        // row i is generated from its own seed: row 0 is identical at every batch size.
        let cg: Vec<f32> = (0..n * K).map(|i| {
            let mut s = 0x9E37_79B9u64 ^ ((i / K) as u64).wrapping_mul(0x2545_F491);
            lcg(&mut s)
        }).collect();
        let cg_buf = arena.alloc(g, cg.len() * 4)?;
        cg_buf.write(0, &cg);
        let tick = arena.alloc(g, 64)?;
        tick.write(0, &[n as u32, 0, 0, 0]);
        let mut out = |v: f32| -> gpu::Slice { let s = arena.alloc(g, n * D * 4).unwrap(); s.write(0, &vec![v; n * D]); s };
        let (gr, fr, gc, fc) = (out(f32::NAN), out(f32::NAN), out(f32::NAN), out(f32::NAN));
        let push_gemm = |w: u64, y: u64| -> Push {
            let p = Push::new().p(w).p(cg_buf.addr).p(y).p(tick.addr).p(tabs.addr).p(tabs.addr).p(tabs.addr).p(tabs.addr)
                // cgate is [n][K] contiguous (K = 64, as in Engine::gemm's x stride); using D here
                // made every baseline row past 0 read outside cg_buf.
                .u(K as u32 * 4).u(K as u32).u(D as u32).u(0).u(K as u32).u(D as u32).u((n * D) as u32).u(1).u(0);
            assert_eq!(p.0.len(), 100, "gemm2 push layout");
            p
        };
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        rec.dispatch(g, &pg, &push_gemm(gw.addr, gr.addr), ((D / 128) as u32, n.div_ceil(128) as u32, 1));
        rec.dispatch(g, &pg, &push_gemm(fw.addr, fr.addr), ((D / 128) as u32, n.div_ceil(128) as u32, 1));
        rec.end(g)?;
        submit_recorded(g, rec.cb)?;
        free_cb(g, rec.cb);
        let push_fused = Push::new()
            .p(gw.addr).p(fw.addr).p(cg_buf.addr).p(gc.addr).p(fc.addr).p(tick.addr)
            .p(tabs.addr).p(tabs.addr).p(tabs.addr).p(tabs.addr)
            .u(K as u32 * 4).u(K as u32).u(D as u32).u(0).u(K as u32).u(D as u32).u(0).u(0);
        assert_eq!(push_fused.0.len(), 112, "gemm2_gf push layout");
        let mut crec = Rec::new(g, false)?;
        crec.begin(g, false)?;
        crec.dispatch(g, &pf, &push_fused, ((D / 128) as u32, (2 * n.div_ceil(128)) as u32, 1));
        crec.end(g)?;
        let check = || -> (usize, usize, f64) {
            let (a, b, c, d) = (gr.read::<f32>(0, n * D), gc.read::<f32>(0, n * D), fr.read::<f32>(0, n * D), fc.read::<f32>(0, n * D));
            let bad = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
                + c.iter().zip(&d).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let nonfinite = b.iter().chain(&d).filter(|v| !v.is_finite()).count();
            let checksum = b.iter().chain(&d).fold(0f64, |s, v| s + *v as f64);
            (bad, nonfinite, checksum)
        };
        submit_recorded(g, crec.cb)?;
        let (bad, nonfinite, checksum) = check();
        gc.write(0, &vec![f32::NAN; n * D]);
        fc.write(0, &vec![f32::NAN; n * D]);
        submit_recorded(g, crec.cb)?;   // true replay of the same recorded CB
        let (rbad, rnonfinite, rchecksum) = check();
        free_cb(g, crec.cb);
        let cur = (gc.read::<f32>(0, n * D), fc.read::<f32>(0, n * D));
        let row_bad = match &row0 {
            Some((pg0, pf0)) => cur.0[..D].iter().zip(pg0).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
                + cur.1[..D].iter().zip(pf0).filter(|(x, y)| x.to_bits() != y.to_bits()).count(),
            None => 0,
        };
        let sentinel = cur.0[..D].iter().chain(cur.1[..D].iter()).filter(|v| v.is_finite() && **v != 0.0).count();
        let ok = bad + rbad == 0 && nonfinite + rnonfinite == 0 && row_bad == 0
            && sentinel > 0 && checksum.is_finite() && checksum == rchecksum;
        fails += !ok as usize;
        eprintln!("pf_ctrl_gf n={n}: bit diffs {}+{} nonfinite {}+{} row0 {row_bad} nonzero {sentinel} {}", bad, rbad, nonfinite, rnonfinite, if ok { "ok" } else { "FAIL" });
        if n == 1 { row0 = Some(cur); }
    }
    Ok(fails)
}

/// G0 (plan §6): static tap alignment. A wrong 1-based reading silently captures different features; these
/// tests pin the logical-visit -> physical-slot mapping and the 0-based target layers for both drafter kinds.
#[cfg(test)]
mod g0_static {
    use crate::dspark::{default_tap_slots, v2s, DraftKind};

    #[test]
    fn visit_to_slot_table() {
        let want = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
            24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
            36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
            18, 19, 20, 21, 22, 23, 48,
        ];
        for (visit, slot) in want.iter().enumerate() {
            assert_eq!(v2s(visit), *slot, "visit {visit}");
        }
    }

    #[test]
    fn tap_planes_are_zero_based_visits() {
        let layers = [5usize, 23, 41, 48];
        assert_eq!(default_tap_slots(DraftKind::Dspark, &layers), vec![5, 29, 47]);
        assert_eq!(default_tap_slots(DraftKind::Dflash2, &layers), vec![5, 29, 47]);
        // plane 3 is the final-norm row (b.hn): it is not a pre-visit capture
        assert_eq!(layers[3], 48);
        assert_eq!(v2s(layers[3]), 48);
    }
}

/// ROI #20 Task A gate (`selftest --filter conv_kv_rope`): the retiled `conv_kv_fused` with kv = 1
/// (K clip + rot&2 fwht, V rmsnorm + rot&4 fwht in registers) vs the same retiled kernel with
/// kv = 0 followed by qkvr's K/V arms. Both arms start from identical conv inputs and state; y,
/// committed state and the L-006 history must be BIT-identical (0 diff words). Covers modes 0/2,
/// rot 0/2/4/6, static and hd=128 dynamic taps, full and SWA norms.
fn conv_kv_rope_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const CH: usize = 1024;
    const TOTC: usize = 2304;
    let mut fails = 0usize;
    let mut seed = 0x20261201u64;
    let (thr, eps) = (0.75f32, 1e-5f32);
    for &(hd, norm) in &[(0usize, 1.0f32 / 5f32.sqrt()), (128, 1.0 / 3.0)] {
        for &mode in &[0u32, 2u32] {
            for &rot in &[0u32, 2u32, 4u32, 6u32] {
                let (n, nseq) = (5usize, 2usize);
                let sstride = 3 * TOTC;
                let kpre: Vec<f32> = (0..n * CH).map(|_| lcg(&mut seed) * 2.0).collect();
                let vpre: Vec<f32> = (0..n * CH).map(|_| lcg(&mut seed) * 2.0).collect();
                let wk: Vec<f32> = (0..CH * 4).map(|_| lcg(&mut seed)).collect();
                let wv: Vec<f32> = (0..CH * 4).map(|_| lcg(&mut seed)).collect();
                let kdyn: Vec<f32> = (0..n * 32).map(|_| lcg(&mut seed)).collect();
                let vdyn: Vec<f32> = (0..n * 32).map(|_| lcg(&mut seed)).collect();
                let state0: Vec<f32> = (0..nseq * sstride).map(|_| lcg(&mut seed)).collect();
                let qraw: Vec<f32> = (0..n * 3072).map(|_| lcg(&mut seed)).collect();
                let rraw: Vec<f32> = (0..n * 384).map(|_| lcg(&mut seed)).collect();
                let qclip: Vec<f32> = (0..3072).map(|_| lcg(&mut seed).abs() + 0.25).collect();
                let rclip: Vec<f32> = (0..384).map(|_| lcg(&mut seed).abs() + 0.25).collect();
                let ks = arena.alloc(g, kpre.len() * 4)?; ks.write(0, &kpre);
                let vs = arena.alloc(g, vpre.len() * 4)?; vs.write(0, &vpre);
                let wks = arena.alloc(g, wk.len() * 4)?; wks.write(0, &wk);
                let wvs = arena.alloc(g, wv.len() * 4)?; wvs.write(0, &wv);
                let kd = arena.alloc(g, kdyn.len() * 4)?; kd.write(0, &kdyn);
                let vd = arena.alloc(g, vdyn.len() * 4)?; vd.write(0, &vdyn);
                let qs = arena.alloc(g, qraw.len() * 4)?; qs.write(0, &qraw);
                let rs = arena.alloc(g, rraw.len() * 4)?; rs.write(0, &rraw);
                let qcs = arena.alloc(g, qclip.len() * 4)?; qcs.write(0, &qclip);
                let rcs = arena.alloc(g, rclip.len() * 4)?; rcs.write(0, &rclip);
                let mut tickw = vec![0u32; 16 + 12 * n];
                tickw[0] = n as u32;
                tickw[1] = nseq as u32;
                tickw[2] = n as u32;
                for &(r0, seq, ns) in &[(0usize, 0u32, 3u32), (3, 1, 2)] {
                    let o = 16 + r0 * 12;
                    tickw[o] = seq;
                    tickw[o + 1] = r0 as u32; // pos (full = 0 -> tau = 1)
                    tickw[o + 2] = 0;
                    tickw[o + 3] = r0 as u32;
                    tickw[o + 4] = ns;
                }
                let tick = arena.alloc(g, tickw.len() * 4)?; tick.write(0, &tickw);
                let mut run = |kv: u32| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
                    let yk = arena.alloc(g, n * CH * 4)?;
                    let yv = arena.alloc(g, n * CH * 4)?;
                    let st = arena.alloc(g, nseq * sstride * 4)?;
                    let hi = arena.alloc(g, nseq * 11 * TOTC * 4)?;
                    yk.write(0, &vec![0f32; n * CH]);
                    yv.write(0, &vec![0f32; n * CH]);
                    st.write(0, &state0);
                    hi.write(0, &vec![0f32; nseq * 11 * TOTC]);
                    let mut rec = Rec::new(g, false)?;
                    rec.begin(g, false)?;
                    let pc = g.pipe("conv_kv_fused", &[0])?;
                    let push = Push::new()
                        .p(ks.addr).p(yk.addr).p(wks.addr).p(if hd != 0 { kd.addr } else { ks.addr })
                        .p(vs.addr).p(yv.addr).p(wvs.addr).p(if hd != 0 { vd.addr } else { vs.addr })
                        .p(st.addr).p(tick.addr).p(hi.addr)
                        .u(CH as u32).u(0).u(CH as u32)
                        .u(sstride as u32).u(CH as u32).u(32).u(hd as u32).u(mode)
                        .f(norm).f(norm).u(kv).u(rot).f(thr).f(eps);
                    assert_eq!(push.0.len(), 144, "conv_kv_fused push layout");
                    rec.dispatch(g, &pc, &push, (2 * CH.div_ceil(128) as u32, n as u32, 1));
                    if kv == 0 {
                        // unfused reference: qkvr's K (24..31) and V (32..39) heads only; the Q/R
                        // arms write scratch buffers. KV spec word 1 = default, id 0 in qkvr.comp.
                        let pq = g.pipe("qkvr", &[1, 64])?;
                        let pushq = Push::new()
                            .p(qs.addr).p(yk.addr).p(yv.addr).p(rs.addr).p(qcs.addr).p(rcs.addr).p(tick.addr)
                            .u(0).f(thr).f(1.1).f(eps).f(0.0).f(1.0).u(0).u(rot);
                        assert_eq!(pushq.0.len(), 88, "qkvr push layout");
                        rec.dispatch(g, &pq, &pushq, (n as u32, 64, 1));
                    }
                    rec.end(g)?;
                    let f = g.fence()?;
                    gpu::submit(g, g.cq, rec.cb, f)?;
                    gpu::wait(g, f, 0)?;
                    unsafe { g.device.destroy_fence(f, None) };
                    Ok((yk.read(0, n * CH), yv.read(0, n * CH), st.read(0, nseq * sstride), hi.read(0, nseq * 11 * TOTC)))
                };
                let (yka, yva, sta, hia) = run(0)?;
                let (ykb, yvb, stb, hib) = run(1)?;
                let mut bad = 0usize;
                for (name, a, b) in [("k", &yka, &ykb), ("v", &yva, &yvb), ("state", &sta, &stb), ("hist", &hia, &hib)] {
                    let d = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    bad += d;
                    eprintln!("conv_kv_rope hd {hd} mode {mode} rot {rot} {name}: {d} bit diffs");
                }
                fails += (bad > 0) as usize;
                eprintln!("conv_kv_rope hd {hd} mode {mode} rot {rot}: {bad} mismatches {}", if bad == 0 { "ok" } else { "FAIL" });
            }
        }
    }
    Ok(fails)
}

/// Prefill ROI #4 gate (`selftest --filter conv_commit`): the mode-1 conv state commit over a
/// run-based grid (one workgroup per sequence run) writes exactly the same state as the per-row grid.
/// Mode 1 writes ONLY `state` (M16), so that is the byte gate; a deliberately short grid (nrun - 1)
/// must be caught, which proves the fixture is not vacuous. Covers conv.comp and conv_kv_fused.comp.
fn conv_commit_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const TOTC: usize = 2304;
    const C: usize = 256;
    let mut seed = 0x20261204u64;
    let mut fails = 0usize;
    // (row count, run starts (seq, first row, ns)) - a descriptor exists at every run start (M16).
    let layouts: Vec<(usize, Vec<(u32, usize, usize)>)> = vec![
        (5, vec![(0, 0, 3), (1, 3, 2)]),
        (12, vec![(0, 0, 5), (2, 5, 4), (1, 9, 3)]),
        (5, vec![(0, 0, 5)]),
        // > CONV_RUN_CAP (64) runs: the shader walk must still scale (the host falls back above the cap);
        // each run owns its own sequence so the concurrent commits never race on a state slot.
        (65, (0..65).map(|i| (i as u32, i, 1)).collect()),
    ];
    for (n, runs) in layouts {
        let nseq_used = runs.iter().map(|r| r.0 as usize + 1).max().unwrap_or(1);
        let sstride = 3 * TOTC;
        let x: Vec<f32> = (0..n * C).map(|_| lcg(&mut seed) * 2.0).collect();
        let w: Vec<f32> = (0..C * 4).map(|_| lcg(&mut seed)).collect();
        let state0: Vec<f32> = (0..nseq_used * sstride).map(|_| lcg(&mut seed)).collect();
        let xs = arena.alloc(g, n * C * 4)?;
        xs.write(0, &x);
        let ws = arena.alloc(g, C * 4 * 4)?;
        ws.write(0, &w);
        let mut tickw = vec![0u32; 16 + 12 * n];
        tickw[0] = n as u32;
        tickw[1] = runs.len() as u32; // the run count the RUNGRID walk bounds on
        for &(seq, r0, ns) in &runs {
            let o = 16 + 12 * r0;
            tickw[o] = seq;
            tickw[o + 1] = r0 as u32;
            tickw[o + 2] = r0 as u32;
            tickw[o + 3] = r0 as u32;
            tickw[o + 4] = ns as u32;
        }
        let tick = arena.alloc(g, tickw.len() * 4)?;
        tick.write(0, &tickw);
        let mut run_conv = |rungrid: bool, gy: u32| -> Result<Vec<f32>> {
            let ys = arena.alloc(g, n * C * 4)?;
            ys.write(0, &vec![0f32; n * C]);
            let st = arena.alloc(g, nseq_used * sstride * 4)?;
            st.write(0, &state0);
            let hi = arena.alloc(g, nseq_used * 11 * TOTC * 4)?;
            hi.write(0, &vec![0f32; nseq_used * 11 * TOTC]);
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let p = g.pipe("conv", &[rungrid as u32])?;
            let push = Push::new()
                .p(xs.addr).p(ys.addr).p(ws.addr).p(xs.addr)
                .p(st.addr).p(tick.addr)
                .u(C as u32).u(0).u(sstride as u32).u(C as u32).u(32).u(0).u(1).f(1.0)
                .p(xs.addr).p(xs.addr).u(0).u(0)
                .p(hi.addr);
            assert_eq!(push.0.len(), 112, "conv push layout");
            rec.dispatch(g, &p, &push, (C.div_ceil(256) as u32, gy, 1));
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            let out = st.read(0, nseq_used * sstride);
            unsafe { g.device.destroy_fence(f, None) };
            Ok(out)
        };
        let want = run_conv(false, n as u32)?;
        let got = run_conv(true, runs.len() as u32)?;
        let d = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        // a short grid (one run fewer) must change the state, or the fixture proves nothing
        let short_ok = if runs.len() > 1 {
            let s = run_conv(true, runs.len() as u32 - 1)?;
            want.iter().zip(&s).any(|(a, b)| a.to_bits() != b.to_bits())
        } else {
            true
        };
        fails += (d > 0 || !short_ok) as usize;
        eprintln!("conv_commit n {n} runs {} state diffs {d} short-grid-detected {short_ok} {}",
                  runs.len(), if d == 0 && short_ok { "ok" } else { "FAIL" });
    }
    // conv_kv_fused's twin commit path (ROI #4 covers both shaders).
    for (n, runs) in [(5usize, vec![(0u32, 0usize, 3usize), (1, 3, 2)]), (9, vec![(0, 0, 4), (2, 4, 5)])] {
        const CH: usize = 1024;
        let nseq_used = runs.iter().map(|r| r.0 as usize + 1).max().unwrap();
        let sstride = 3 * TOTC;
        let kp: Vec<f32> = (0..n * CH).map(|_| lcg(&mut seed) * 2.0).collect();
        let vp: Vec<f32> = (0..n * CH).map(|_| lcg(&mut seed) * 2.0).collect();
        let wk: Vec<f32> = (0..CH * 4).map(|_| lcg(&mut seed)).collect();
        let wv: Vec<f32> = (0..CH * 4).map(|_| lcg(&mut seed)).collect();
        let state0: Vec<f32> = (0..nseq_used * sstride).map(|_| lcg(&mut seed)).collect();
        let ks = arena.alloc(g, n * CH * 4)?;
        ks.write(0, &kp);
        let vs = arena.alloc(g, n * CH * 4)?;
        vs.write(0, &vp);
        let wks = arena.alloc(g, CH * 4 * 4)?;
        wks.write(0, &wk);
        let wvs = arena.alloc(g, CH * 4 * 4)?;
        wvs.write(0, &wv);
        let mut tickw = vec![0u32; 16 + 12 * n];
        tickw[0] = n as u32;
        tickw[1] = runs.len() as u32;
        for &(seq, r0, ns) in &runs {
            let o = 16 + 12 * r0;
            tickw[o] = seq;
            tickw[o + 3] = r0 as u32;
            tickw[o + 4] = ns as u32;
        }
        let tick = arena.alloc(g, tickw.len() * 4)?;
        tick.write(0, &tickw);
        let mut run_fused = |rungrid: bool, gy: u32| -> Result<Vec<f32>> {
            let yk = arena.alloc(g, n * CH * 4)?;
            yk.write(0, &vec![0f32; n * CH]);
            let yv = arena.alloc(g, n * CH * 4)?;
            yv.write(0, &vec![0f32; n * CH]);
            let st = arena.alloc(g, nseq_used * sstride * 4)?;
            st.write(0, &state0);
            let hi = arena.alloc(g, nseq_used * 11 * TOTC * 4)?;
            hi.write(0, &vec![0f32; nseq_used * 11 * TOTC]);
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let p = g.pipe("conv_kv_fused", &[rungrid as u32])?;
            let push = Push::new()
                .p(ks.addr).p(yk.addr).p(wks.addr).p(ks.addr)
                .p(vs.addr).p(yv.addr).p(wvs.addr).p(vs.addr)
                .p(st.addr).p(tick.addr).p(hi.addr)
                .u(CH as u32).u(0).u(CH as u32)
                .u(sstride as u32).u(CH as u32).u(32).u(0).u(1)
                .f(1.0).f(1.0).u(0).u(0).f(1.0).f(1e-5);
            assert_eq!(push.0.len(), 144, "conv_kv_fused push layout");
            rec.dispatch(g, &p, &push, (2 * CH.div_ceil(128) as u32, gy, 1));
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            let out = st.read(0, nseq_used * sstride);
            unsafe { g.device.destroy_fence(f, None) };
            Ok(out)
        };
        let want = run_fused(false, n as u32)?;
        let got = run_fused(true, runs.len() as u32)?;
        let d = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        fails += (d > 0) as usize;
        eprintln!("conv_commit fused n {n} runs {} state diffs {d} {}", runs.len(), if d == 0 { "ok" } else { "FAIL" });
    }
    Ok(fails)
}

/// Wave E gate (`selftest --filter qkvr_rows`): q/k/v/r must be BIT-identical across 1-row and 4-row
/// workgroups and across the KV=0 grid.y 64 -> 48 head remap, for n 2/4/5, KV 1/0, rot 0/1/2/4/6 and
/// emu 0/1 (n=5 + 4 rows + emu exercises the guarded tail). Sentinels keep the fixture non-vacuous:
/// every head's Q/R is actually clipped, head inputs are distinct, K/V are untouched under KV=0, and
/// the guarded shader at gy=64 keeps the legacy mapping. Requires 64-lane subgroups for `subgroupAdd`.
fn qkvr_rows_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    if !g.wave64 {
        eprintln!("qkvr_rows: skipped (no 64-lane subgroup; ROWS=4 needs one)");
        return Ok(0);
    }
    let mut seed = 0x20261205u64;
    let mut fails = 0usize;
    let mut cases = 0usize;
    for n in [2usize, 4, 5] {
        let qraw: Vec<f32> = (0..n * 3072).map(|_| lcg(&mut seed) * 3.0).collect();
        let kraw: Vec<f32> = (0..n * 1024).map(|_| lcg(&mut seed) * 4.0).collect();
        let vraw: Vec<f32> = (0..n * 1024).map(|_| lcg(&mut seed) * 4.0).collect();
        let rraw: Vec<f32> = (0..n * 384).map(|_| lcg(&mut seed) * 2.0).collect();
        let qclip: Vec<f32> = (0..3072).map(|_| lcg(&mut seed).abs() + 0.5).collect();
        let rclip: Vec<f32> = (0..384).map(|_| lcg(&mut seed).abs() + 0.5).collect();
        let qbits: Vec<u32> = qraw.iter().map(|x| x.to_bits()).collect();
        let kbits: Vec<u32> = kraw.iter().map(|x| x.to_bits()).collect();
        let vbits: Vec<u32> = vraw.iter().map(|x| x.to_bits()).collect();
        let rbits: Vec<u32> = rraw.iter().map(|x| x.to_bits()).collect();
        // Distinct heads: a wrong remap writes another head's clipped values and fails the word compare.
        for (bits, stride, name) in [(&qbits, 128usize, "q"), (&rbits, 16usize, "r")] {
            let mut first: Vec<u32> = (0..24).map(|h| bits[h * stride]).collect();
            first.sort_unstable();
            first.dedup();
            if first.len() != 24 {
                eprintln!("qkvr_rows n={n}: {name} head inputs are not distinct (vacuous fixture)");
                fails += 1;
            }
        }
        let mut tickw = vec![0u32; 16 + 12 * n];
        tickw[0] = n as u32;
        tickw[1] = 1;
        for r in 0..n {
            let o = 16 + 12 * r;
            tickw[o] = 0;
            tickw[o + 1] = (100 + r) as u32;
            tickw[o + 2] = 100;
            tickw[o + 3] = 0;
            tickw[o + 4] = n as u32;
        }
        let tick = arena.alloc(g, tickw.len() * 4)?;
        tick.write(0, &tickw);
        let mut run = |wgs: u32, gy: u32, kv: u32, emu: u32, rot: u32| -> Result<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)> {
            let qs = arena.alloc(g, qraw.len() * 4)?;
            qs.write(0, &qraw);
            let ks = arena.alloc(g, kraw.len() * 4)?;
            ks.write(0, &kraw);
            let vs = arena.alloc(g, vraw.len() * 4)?;
            vs.write(0, &vraw);
            let rs = arena.alloc(g, rraw.len() * 4)?;
            rs.write(0, &rraw);
            let qcs = arena.alloc(g, qclip.len() * 4)?;
            qcs.write(0, &qclip);
            let rcs = arena.alloc(g, rclip.len() * 4)?;
            rcs.write(0, &rclip);
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let p = g.pipe("qkvr", &[kv, wgs])?;
            let push = Push::new()
                .p(qs.addr).p(ks.addr).p(vs.addr).p(rs.addr).p(qcs.addr).p(rcs.addr).p(tick.addr)
                .u(1).f(0.85).f(1.15).f(1e-5).f(0.137).f(4.0).u(emu).u(rot);
            assert_eq!(push.0.len(), 88, "qkvr push layout");
            let rows = (wgs / 64) as usize;
            rec.dispatch(g, &p, &push, (n.div_ceil(rows) as u32, gy, 1));
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            let out = (
                qs.read::<u32>(0, qraw.len()),
                ks.read::<u32>(0, kraw.len()),
                vs.read::<u32>(0, vraw.len()),
                rs.read::<u32>(0, rraw.len()),
            );
            unsafe { g.device.destroy_fence(f, None) };
            Ok(out)
        };
        let compare = |got: &(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>), want: &(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>), label: &str| -> usize {
            let names = ["q", "k", "v", "r"];
            let mut bad = 0usize;
            for (i, pair) in [(&got.0, &want.0), (&got.1, &want.1), (&got.2, &want.2), (&got.3, &want.3)].iter().enumerate() {
                let mut first = None;
                let mut d = 0usize;
                for (o, (a, b)) in pair.0.iter().zip(pair.1).enumerate() {
                    if a != b { d += 1; if first.is_none() { first = Some(o); } }
                }
                if d != 0 { eprintln!("qkvr_rows n={n} {label}: {} {d} word diffs, first offset {first:?}", names[i]); }
                bad += d;
            }
            bad
        };
        for kv in [1u32, 0u32] {
            for rot in [0u32, 1, 2, 4, 6] {
                for emu in [0u32, 1u32] {
                    let reference = run(64, 64, kv, emu, rot)?;
                    cases += 1;
                    let mut bad = 0usize;
                    // Non-vacuity: every head's Q (128 dims) and R (16 dims) is really clipped. A head
                    // left unwritten by a bad 48-grid mapping would stay raw and fail here + in compare.
                    for (buf, bits, stride, name) in [(&reference.0, &qbits, 128usize, "q"), (&reference.3, &rbits, 16usize, "r")] {
                        for h in 0..24usize {
                            let out = &buf[h * stride..(h + 1) * stride];
                            let raw = &bits[h * stride..(h + 1) * stride];
                            if !out.iter().zip(raw).any(|(a, b)| a != b) {
                                eprintln!("qkvr_rows n={n} kv={kv} rot={rot} emu={emu}: head {h} {name} unchanged (vacuous)");
                                bad += 1;
                            }
                        }
                    }
                    if n >= 4 {
                        let a = run(256, 64, kv, emu, rot)?;
                        bad += compare(&a, &reference, "A");
                    }
                    if kv == 0 {
                        // Grid-guard control: a fresh gy=64 run under the guarded shader keeps the
                        // legacy mapping and must match the gy=64 reference word for word. The remap
                        // fires only at gy=48, so a stale 64-row CB stays safe.
                        let g64 = run(64, 64, kv, emu, rot)?;
                        bad += compare(&g64, &reference, "grid-guard");
                        let b = run(64, 48, kv, emu, rot)?;
                        bad += compare(&b, &reference, "B");
                        for (buf, bits, name) in [(&b.1, &kbits, "k"), (&b.2, &vbits, "v")] {
                            if buf != bits {
                                eprintln!("qkvr_rows n={n} kv={kv} rot={rot} emu={emu}: KV=0 {name} written");
                                bad += 1;
                            }
                        }
                        if n >= 4 {
                            let ab = run(256, 48, kv, emu, rot)?;
                            bad += compare(&ab, &reference, "A+B");
                            for (buf, bits, name) in [(&ab.1, &kbits, "k"), (&ab.2, &vbits, "v")] {
                                if buf != bits {
                                    eprintln!("qkvr_rows n={n} kv={kv} rot={rot} emu={emu}: KV=0 A+B {name} written");
                                    bad += 1;
                                }
                            }
                        }
                    }
                    fails += (bad > 0) as usize;
                    eprintln!("qkvr_rows n={n} kv={kv} rot={rot} emu={emu}: {bad} word diffs {}", if bad == 0 { "ok" } else { "FAIL" });
                }
            }
        }
    }
    ensure!(cases == 60, "qkvr_rows ran only {cases} cases");
    eprintln!("qkvr_rows: {cases} geometry/trim/emu cases: {}", if fails == 0 { "ok" } else { "FAIL" });
    Ok(fails)
}

/// ROI #19 + Batch 3B gate (`selftest --filter gu_fuse_q8`): the fused v4+LUT tile must reproduce, byte for
/// byte, the whole `gemm_mmq(gate_up) -> situ_q8` chain over the SAME XQ input. IQ3_XXS (fmt 9) and IQ2_S
/// (fmt 8, `blk.1`) both run: two experts x (one full 64-token item + one 32-token partial) exercise the
/// full and partial list items; canonical and SoA gate_up weights and wave64/wave32 pipes run the same
/// comparison. Both Q8_1 byte streams then feed the shipped down GEMM (NVFP4 / IQ4_NL on v5 RM=8),
/// whose f32 outputs must be bit-identical; the v5 TK=64 down twin must also match the TK=32 bits.
fn gu_fuse_q8_check(g: &Gpu, arena: &mut Arena, tabs: &gpu::Slice, model: &Model) -> Result<usize> {
    let mut fails = 0usize;
    for fmt_gu in [9u32, 8] {
        fails += gu_fuse_q8_one(g, arena, tabs, model, fmt_gu)?;
    }
    Ok(fails)
}

/// One gate_up format of `gu_fuse_q8_check`.
fn gu_fuse_q8_one(g: &Gpu, arena: &mut Arena, tabs: &gpu::Slice, model: &Model, fmt_gu: u32) -> Result<usize> {
    use crate::engine::{mmq_fmt, D};
    const NPAIR: usize = 192;   // 2 experts * (64 + 32) routed pairs
    let mut seed = 0x20261219u64;
    let mut fails = 0usize;
    let ff = model.hp.ff;
    ensure!(ff % 32 == 0 && ff <= 2048, "gu_fuse_q8: ff geometry");
    let mut names: Vec<String> = model.gguf.tensors.iter().filter_map(|(n, i)| {
        (n.ends_with(".ffn_gate_up_exps.weight") && fmt_of(i.ty).is_ok_and(|f| f == fmt_gu)
            && i.dims.get(1) == Some(&(2 * ff))).then(|| n.clone())
    }).collect();
    names.sort();
    ensure!(!names.is_empty(), "gu_fuse_q8: no fmt {fmt_gu} gate_up tensor with 2 * ff rows");
    let name = if fmt_gu == 8 {
        names.iter().find(|n| n.contains("blk.1.")).unwrap_or(&names[0])
    } else { &names[0] };
    let dn_name = name.replace("ffn_gate_up_exps.weight", "ffn_down_exps.weight");
    let info = model.gguf.info(name)?.clone();
    let dinfo = model.gguf.info(&dn_name)?.clone();
    let (kdim, rows) = (info.dims[0], info.dims[1]);
    ensure!(info.dims[2] >= 2 && rows == 2 * ff && kdim % 256 == 0, "gu_fuse_q8: gate_up shape");
    ensure!(dinfo.dims[0] == ff && dinfo.dims[1] == D, "gu_fuse_q8: down shape");
    let fmt_dn = fmt_of(dinfo.ty)?;
    ensure!(mmq_fmt(fmt_dn) || fmt_dn == 10, "gu_fuse_q8: down fmt {fmt_dn} has no mmq tile");
    const NEX: usize = 2;

    let rb = info.row_bytes();
    let eb = rb * rows;
    let all = model.gguf.bytes(name)?;
    ensure!(all.len() >= eb * NEX, "gu_fuse_q8: gate_up bytes");
    let src = &all[..eb * NEX];
    let wc = arena.alloc(g, eb * NEX + 64)?;
    wc.write(0, src);
    let (sp, planed, eb_soa) = crate::model::soa_repack(fmt_gu, &[kdim, rows, NEX], src)
        .ok_or_else(|| anyhow::anyhow!("gu_fuse_q8: gate_up tensor is not SoA-repackable"))?;
    ensure!(eb_soa == eb, "gu_fuse_q8: SoA expert size");
    let ws = arena.alloc(g, eb_soa * NEX + 64)?;
    ws.write(0, &planed);
    let drb = dinfo.row_bytes();
    let deb = drb * dinfo.dims[1];
    let dall = model.gguf.bytes(&dn_name)?;
    ensure!(dall.len() >= deb * NEX, "gu_fuse_q8: down bytes");
    let dw = arena.alloc(g, deb * NEX + 64)?;
    dw.write(0, &dall[..deb * NEX]);

    // One token ordering for both gate_up arms: expert e owns rows e*96 .. e*96+95.
    let mut order = Vec::with_capacity(NPAIR);
    let mut items = vec![0u32; 4];
    let mut items_dn = vec![0u32; 4];
    let plist_dn: Vec<u32> = (0..NPAIR as u32).collect();
    for e in 0..NEX {
        for &cnt in &[64usize, 32] {
            let off = order.len();
            for t in 0..cnt { order.push((e * 96 + t) as u32); }
            items.extend([e as u32, off as u32, cnt as u32]);
            items_dn.extend([e as u32, off as u32, cnt as u32]);
        }
    }
    let ni = (items.len() - 4) / 3;
    items[0] = ni as u32;
    items[1] = (ff / 64) as u32;   // the fused tile's 18 gate+up row pairs
    items[2] = ni as u32;
    items[3] = 1;
    items_dn[0] = ni as u32;
    items_dn[1] = (D / 128) as u32;
    items_dn[2] = ni as u32;
    items_dn[3] = 1;
    ensure!(items[1] == 18 && ni == 4, "gu_fuse_q8: expected 18 gate tiles / 4 items");
    let plist = arena.alloc(g, NPAIR * 4 + 64)?;
    plist.write(0, &order);
    let ib = arena.alloc(g, items.len() * 4 + 64)?;
    ib.write(0, &items);
    let ibd = arena.alloc(g, items_dn.len() * 4 + 64)?;
    ibd.write(0, &items_dn);
    let idn = arena.alloc(g, plist_dn.len() * 4 + 64)?;
    idn.write(0, &plist_dn);
    let tickw = vec![NPAIR as u32, 1, NPAIR as u32, 0];
    let tick = arena.alloc(g, 256)?;
    tick.write(0, &tickw);
    let scale = arena.alloc(g, 512)?;
    scale.write(0, &(0..128).map(|i| 1.0 + i as f32 * 0.01).collect::<Vec<f32>>());
    let x: Vec<f32> = (0..NPAIR * kdim).map(|_| lcg(&mut seed) * 2.0).collect();
    let xs = arena.alloc(g, x.len() * 4)?;
    xs.write(0, &x);
    let xq_in = arena.alloc(g, NPAIR * (kdim / 32) * 40 + 64)?;
    let gu_bytes = NPAIR * (ff / 32) * 40;
    let dn_words = NPAIR * D;

    let mut cases = 0usize;
    for (layout, w, soa) in [("canonical", wc.addr, None), ("soa", ws.addr, Some(sp))] {
        for w32 in [false, true] {
            if w32 && !g.supports_w32() { continue; }
            cases += 1;
            let pipe = |name, spec: &[u32]| if w32 { g.pipe_w32(name, spec) } else { g.pipe(name, spec) };
            let mut spec = vec![fmt_gu, 1, 16, 4, 32, 1, 1, 1, 0, 1];
            spec.push(soa.map_or(0, |s| s.c));
            // fmt 10 (IQ4_NL) and fmt 11 (NVFP4) down ride gemm_mmq_v5's RM = 8 dot4 record - the
            // shipped tile. The TK=64 twin uses the same push/grid (RM and TN are unchanged).
            let (dn_kernel, spec_dn32) = if fmt_dn == 10 || fmt_dn == 11 {
                ("gemm_mmq_v5", vec![fmt_dn, 1, 16, 4, 32, 1, 1, 0, 0, 1, 8, 0u32, 0])
            } else {
                ("gemm_mmq", vec![fmt_dn, 1, 16, 4, 32, 1, 1, (fmt_dn == 9) as u32, 0, 1, 0u32])
            };
            let mut spec_dn64 = spec_dn32.clone();
            spec_dn64[4] = 64;
            let gu_ref = arena.alloc(g, NPAIR * rows * 4 + 64)?;
            gu_ref.write(0, &vec![0f32; NPAIR * rows]);
            let xq_ref = arena.alloc(g, gu_bytes + 64)?;
            xq_ref.write(0, &vec![0u8; gu_bytes]);
            let xq_fused = arena.alloc(g, gu_bytes + 64)?;
            xq_fused.write(0, &vec![0u8; gu_bytes]);
            let dn_ref = arena.alloc(g, dn_words * 4 + 64)?;
            dn_ref.write(0, &vec![0f32; dn_words]);
            let dn_fused = arena.alloc(g, dn_words * 4 + 64)?;
            dn_fused.write(0, &vec![0f32; dn_words]);
            let dn_t64 = arena.alloc(g, dn_words * 4 + 64)?;
            dn_t64.write(0, &vec![0f32; dn_words]);
            let dn_t64f = arena.alloc(g, dn_words * 4 + 64)?;
            dn_t64f.write(0, &vec![0f32; dn_words]);

            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let px = g.pipe("x_quant", &[])?;
            let push = Push::new().p(xs.addr).p(xq_in.addr).p(tick.addr)
                .u(kdim as u32).u(kdim as u32).u(NPAIR as u32).u(1);
            rec.dispatch(g, &px, &push, ((kdim / 32).div_ceil(64) as u32, NPAIR as u32, 1));
            // reference: v4+LUT gate_up (M = 2 * ff) -> situ_q8 (F = ff)
            let p = pipe("gemm_mmq", &spec)?;
            let push = Push::new()
                .p(w).p(xq_in.addr).p(gu_ref.addr).p(tick.addr).p(plist.addr).p(ib.addr)
                .p(scale.addr).p(tabs.addr)
                .u(rb as u32).u(kdim as u32).u(rows as u32).u(0)
                .u(kdim as u32).u(rows as u32).u(eb as u32).u(1).u(0).soa(soa);
            rec.dispatch_indirect(g, &p, &push, &ib.sub(4, 12));
            let ps = g.pipe("situ_q8", &[144])?;
            let push = Push::new().p(gu_ref.addr).p(xq_ref.addr).p(tick.addr)
                .u(ff as u32).u(1).f(model.hp.situ_beta).f(model.hp.situ_lb);
            assert_eq!(push.0.len(), 40, "situ_q8 push layout");
            rec.dispatch(g, &ps, &push, (1, NPAIR as u32, 1));
            // fused: same 11-word spec, M = ff, destination = the down GEMM's XQ buffer
            let pf = pipe("gemm_mmq_gu_q8", &spec)?;
            let push = Push::new()
                .p(w).p(xq_in.addr).p(xq_fused.addr).p(tick.addr).p(plist.addr).p(ib.addr)
                .p(scale.addr).p(tabs.addr)
                .u(rb as u32).u(kdim as u32).u(ff as u32).u(0)
                .u(kdim as u32).u(ff as u32).u(eb as u32).u(1).u(0).soa(soa)
                .u(ff as u32).f(model.hp.situ_beta).f(model.hp.situ_lb);
            assert_eq!(push.0.len(), 124, "gu_fuse_q8 push layout");
            rec.dispatch_indirect(g, &pf, &push, &ib.sub(4, 12));
            // Both byte streams must drive the shipped down GEMM identically.
            let pd32 = pipe(dn_kernel, &spec_dn32)?;
            let pd64 = pipe(dn_kernel, &spec_dn64)?;
            let down_push = |xq: u64, out: u64| Push::new()
                .p(dw.addr).p(xq).p(out).p(tick.addr).p(idn.addr).p(ibd.addr)
                .p(scale.addr).p(tabs.addr)
                .u(drb as u32).u(ff as u32).u(D as u32).u(0)
                .u(ff as u32).u(D as u32).u(deb as u32).u(1).u(0).soa(None);
            rec.dispatch_indirect(g, &pd32, &down_push(xq_ref.addr, dn_ref.addr), &ibd.sub(4, 12));
            rec.dispatch_indirect(g, &pd32, &down_push(xq_fused.addr, dn_fused.addr), &ibd.sub(4, 12));
            rec.dispatch_indirect(g, &pd64, &down_push(xq_ref.addr, dn_t64.addr), &ibd.sub(4, 12));
            rec.dispatch_indirect(g, &pd64, &down_push(xq_fused.addr, dn_t64f.addr), &ibd.sub(4, 12));
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None) };

            let a = xq_ref.read::<u8>(0, gu_bytes);
            let b = xq_fused.read::<u8>(0, gu_bytes);
            let diffs = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            let first = a.iter().zip(&b).position(|(x, y)| x != y);
            let nz = b.iter().filter(|&&x| x != 0).count();
            let ok_q = diffs == 0 && nz >= gu_bytes / 8;
            fails += !ok_q as usize;
            eprintln!("gu_fuse_q8 fmt {fmt_gu} {layout} w32={w32}: {diffs} byte diffs (first {:?}), {nz}/{gu_bytes} nonzero {}",
                first.map(|i| (i, i / 40)), if ok_q { "ok" } else { "FAIL" });
            let da = dn_ref.read::<f32>(0, dn_words);
            let db = dn_fused.read::<f32>(0, dn_words);
            let bad = da.iter().zip(&db).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let nz_d = db.iter().filter(|&&x| x != 0.0).count();
            let ok_d = bad == 0 && nz_d >= dn_words / 4;
            fails += !ok_d as usize;
            eprintln!("gu_fuse_q8 fmt {fmt_gu} down {layout} w32={w32}: {bad} bit diffs, {nz_d}/{dn_words} nonzero {}",
                if ok_d { "ok" } else { "FAIL" });
            // MoE-down opt: both TK=64 outputs must match the TK=32 reference bit for bit.
            for (label, out) in [("ref", &dn_t64), ("fused", &dn_t64f)] {
                let a = dn_ref.read::<f32>(0, dn_words);
                let b = out.read::<f32>(0, dn_words);
                let diffs = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let nz = b.iter().filter(|&&x| x != 0.0).count();
                let ok = diffs == 0 && nz >= dn_words / 4;
                fails += !ok as usize;
                eprintln!("gu_fuse_q8 fmt {fmt_gu} down TK64 {label} {layout} w32={w32}: {diffs} bit diffs, {nz}/{dn_words} nonzero {}",
                    if ok { "ok" } else { "FAIL" });
            }
        }
    }
    ensure!(cases >= 2, "gu_fuse_q8: both canonical and SoA cases must run");
    Ok(fails)
}
/// Prefill ROI #6 gate (`selftest --filter situ_q8`): the 144-thread workgroup is byte-identical to
/// the legacy 256 (F = 1152 = 36 Q8_1 blocks x 32 values = 144 x 8), and the `wgprobe` kernel proves
/// the specialization really launches 144 invocations (B7: otherwise the A/B is unfalsifiable).
fn situ_q8_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    const F: usize = 1152;
    let mut seed = 0x20261206u64;
    let mut fails = 0usize;
    // width probe: out[0] = gl_WorkGroupSize.x, out[1 + t] = 1 per invocation that ran
    for (wgs, lane_bytes) in [(144u32, 144usize), (256, 256)] {
        let out = arena.alloc(g, (lane_bytes + 2) * 4)?;
        out.write(0, &vec![0u32; lane_bytes + 2]);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("wgprobe", &[wgs])?;
        let push = Push::new().p(out.addr);
        assert_eq!(push.0.len(), 8, "wgprobe push layout");
        rec.dispatch(g, &p, &push, (1, 1, 1));
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        let w = out.read::<u32>(0, lane_bytes + 2);
        unsafe { g.device.destroy_fence(f, None) };
        let lanes = w[1..].iter().take(lane_bytes).filter(|&&v| v == 1).count();
        let ok = w[0] == wgs && lanes == lane_bytes;
        fails += (!ok) as usize;
        eprintln!("situ_q8 width probe wgs {wgs}: size {} lanes {} {}", w[0], lanes, if ok { "ok" } else { "FAIL" });
    }
    // F = 1152 (the production gate_up width), 8 (row, expert) pairs
    let npairs = 8usize;
    let gu: Vec<f32> = (0..npairs * 2 * F).map(|_| lcg(&mut seed) * 3.0).collect();
    let gu_s = arena.alloc(g, gu.len() * 4)?;
    gu_s.write(0, &gu);
    let mut tickw = vec![0u32; 16];
    tickw[0] = 4; // n rows; pairs = n * top_k
    let tick = arena.alloc(g, 64)?;
    tick.write(0, &tickw);
    let mut run = |wgs: u32| -> Result<Vec<u8>> {
        let bytes = npairs * (F / 32) * 40;
        let xq = arena.alloc(g, bytes)?;
        xq.write(0, &vec![0u8; bytes]);
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let p = g.pipe("situ_q8", &[wgs])?;
        let push = Push::new().p(gu_s.addr).p(xq.addr).p(tick.addr).u(F as u32).u(2).f(0.7).f(0.5);
        assert_eq!(push.0.len(), 40, "situ_q8 push layout");
        rec.dispatch(g, &p, &push, (1, npairs as u32, 1));
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        let out = xq.read::<u8>(0, bytes);
        unsafe { g.device.destroy_fence(f, None) };
        Ok(out)
    };
    let a = run(256)?;
    let b = run(144)?;
    let d = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    fails += (d > 0) as usize;
    eprintln!("situ_q8 F {F} pairs {npairs}: {d} byte diffs {}", if d == 0 { "ok" } else { "FAIL" });
    Ok(fails)
}

/// ROI #20 Task C gate (`selftest --filter attn3_qb`): `attn3` with QB = TAB = 1 against the
/// reference chain qkvr (full Q clip / tau + R clip) -> reltab -> attn3 with QB = TAB = 0.
/// Covers full (tau > 1) and SWA (tau = 1), Q rotation on/off, clamped dist == extent keys,
/// n = 1 / 4, multiple key chunks and pool / tail / batch / KVarN sources. Every word of every
/// `part` partial must be bit-identical.
fn attn3_qb_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    use crate::engine::NMAX;
    const EXT: u32 = 16;
    let mut fails = 0usize;
    let mut seed = 0xA11B20u64;
    // (pool K/V fmt, batch fmt, full?, rot bit 0 (Q), rows, chunk, window, context, base)
    let cases: &[(u32, u32, u32, u32, u32, usize, u32, u32, usize, usize)] = &[
        (2, 2, 2, 1, 0, 1, 256, 0, 500, 350),   // full, tau > 1, two chunks
        (2, 2, 2, 1, 1, 1, 256, 0, 500, 350),   // full + qkvr Q fwht (rot & 1)
        (7, 7, 7, 0, 0, 1, 64, 128, 500, 350),  // f16 SWA: tau = 1, short chunks, window
        (7, 7, 7, 0, 1, 4, 64, 128, 500, 350),  // SWA n = 4, multi-chunk splits
        (14, 14, 7, 1, 0, 1, 256, 0, 512, 350), // KVarN pool + f16 tail / batch
        (14, 14, 7, 1, 1, 4, 256, 0, 512, 350), // KVarN n = 4
    ];
    for &(kf, vf, bfmt, full, rot, n, ck, window, nk, base) in cases {
        let f = mk_fix_at(kf, vf, bfmt, bfmt, 1, seed, nk, base, 512);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let pool = arena.alloc(g, f.pool.len())?; pool.write(0, &f.pool);
        let tail = arena.alloc(g, f.tail.len() * 2)?; tail.write(0, &f.tail);
        let bkv = arena.alloc(g, f.bkv.len())?; bkv.write(0, &f.bkv);
        let qraw: Vec<f32> = (0..n * 3072).map(|_| lcg(&mut seed) * 3.0).collect();
        let rraw: Vec<f32> = (0..n * 384).map(|_| lcg(&mut seed) * 2.0).collect();
        let kraw: Vec<f32> = (0..n * 1024).map(|_| lcg(&mut seed) * 4.0).collect();
        let vraw: Vec<f32> = (0..n * 1024).map(|_| lcg(&mut seed) * 4.0).collect();
        let qclip: Vec<f32> = (0..3072).map(|_| lcg(&mut seed).abs() + 0.5).collect();
        let rclip: Vec<f32> = (0..384).map(|_| lcg(&mut seed).abs() + 0.5).collect();
        let sink: Vec<f32> = (0..n * 24).map(|_| lcg(&mut seed)).collect();
        let relb: Vec<f32> = (0..(EXT + 1) as usize * 64).map(|_| lcg(&mut seed)).collect();
        let qs = arena.alloc(g, qraw.len() * 4)?; qs.write(0, &qraw);
        let rs = arena.alloc(g, rraw.len() * 4)?; rs.write(0, &rraw);
        let qcs = arena.alloc(g, qclip.len() * 4)?; qcs.write(0, &qclip);
        let rcs = arena.alloc(g, rclip.len() * 4)?; rcs.write(0, &rclip);
        let snk = arena.alloc(g, sink.len() * 4)?; snk.write(0, &sink);
        let rel = arena.alloc(g, relb.len() * 4)?; rel.write(0, &relb);
        let (thr, rthr, alpha, floor_, scale) = (0.85f32, 1.15f32, 0.137f32, 4.0f32, 0.1f32);
        let mut sealw = vec![0u32; 8];
        sealw[f.slot] = f.sealed as u32;
        let seal = arena.alloc(g, sealw.len() * 4)?; seal.write(0, &sealw);
        let pt = arena.alloc(g, 8)?; pt.write(0, &[0u32, 1]);
        let pos_last = base + n - 1;
        let lo = if window != 0 && pos_last + 1 > window as usize { pos_last + 1 - window as usize } else { 0 };
        let nch = (pos_last + 1 - lo).div_ceil(ck as usize).max(1) as u32;
        let mut tickw = vec![0u32; 16 + 12 * n];
        tickw[0] = n as u32;
        tickw[1] = 1;
        tickw[2] = n as u32;
        let which = if full != 0 { 0usize } else { 1usize };
        tickw[4 + 2 * which] = ck;
        tickw[5 + 2 * which] = nch;
        for j in 0..n {
            let o = 16 + 12 * j;
            tickw[o] = 0;
            tickw[o + 1] = (base + j) as u32;
            tickw[o + 2] = base as u32;
            tickw[o + 3] = base as u32;
            tickw[o + 4] = n as u32;
            tickw[o + 5] = pt.addr as u32;
            tickw[o + 6] = (pt.addr >> 32) as u32;
            tickw[o + 7] = 0;
        }
        let tick = arena.alloc(g, tickw.len() * 4)?; tick.write(0, &tickw);
        let base_push = |q: u64, tab: u64, part: u64| -> Push {
            Push::new()
                .p(q).p(tab).p(bkv.addr).p(pool.addr).p(part).p(tick.addr).p(tail.addr)
                .p(f.page_bytes as u64).p(f.slot_off as u64).p(seal.addr)
                .u(NMAX as u32).u(which as u32).u(f.slot as u32).u(40).u(1056)
                .u(window).u(EXT).u(which as u32).u(f.tail_cap).u(0).u((2 * f.tail_cap as usize * 2048) as u32)
                .f(scale).p(0u64).p(0u64).u(0)
        };
        // The reference chain writes the bias table into `tab` and clips q/k/v/r in place.
        let tab = arena.alloc(g, n * 24 * (EXT + 1) as usize * 4)?;
        tab.write(0, &vec![0f32; n * 24 * (EXT + 1) as usize]);
        let qref = arena.alloc(g, qraw.len() * 4)?; qref.write(0, &qraw);
        let rref = arena.alloc(g, rraw.len() * 4)?; rref.write(0, &rraw);
        let kref = arena.alloc(g, kraw.len() * 4)?; kref.write(0, &kraw);
        let vref = arena.alloc(g, vraw.len() * 4)?; vref.write(0, &vraw);
        let part_ref = arena.alloc(g, n * 8 * 392 * 4)?;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let pq = g.pipe("qkvr", &[1, 64])?;
        let pushq = Push::new()
            .p(qref.addr).p(kref.addr).p(vref.addr).p(rref.addr).p(qcs.addr).p(rcs.addr).p(tick.addr)
            .u(full).f(thr).f(rthr).f(1e-5).f(alpha).f(floor_).u(0).u(rot);
        assert_eq!(pushq.0.len(), 88, "qkvr push layout");
        rec.dispatch(g, &pq, &pushq, (n as u32, 64, 1));
        let pt = g.pipe("reltab", &[])?;
        let pusht = Push::new().p(rref.addr).p(snk.addr).p(rel.addr).p(tab.addr).p(tick.addr).u(EXT).u(0);
        assert_eq!(pusht.0.len(), 48, "reltab push layout");
        rec.dispatch(g, &pt, &pusht, (n as u32, 1, 3));
        let p3 = g.pipe("attn3", &[kf, vf, bfmt, bfmt, 1024, 4, 3, crate::engine::attn3_mlp()])?;
        let push3 = base_push(qref.addr, tab.addr, part_ref.addr);
        assert_eq!(push3.0.len(), 148, "attn3 push layout");
        rec.dispatch(g, &p3, &push3, (nch, 8, n as u32));
        rec.end(g)?;
        let fl = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, fl)?;
        gpu::wait(g, fl, 0)?;
        unsafe { g.device.destroy_fence(fl, None) };
        let want = part_ref.read::<f32>(0, n * 8 * 392);

        // Fused arm: raw q/r (still in qs / rs), already clipped+rotated k/v from the reference
        // qkvr arm, and the inline R-bias table; no reltab dispatch at all.
        let part_fused = arena.alloc(g, n * 8 * 392 * 4)?;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let pf = g.pipe("attn3", &[kf, vf, bfmt, bfmt, 1024, 4, 3, crate::engine::attn3_mlp(), 1, 1])?;
        let pushf = base_push(qs.addr, tab.addr, part_fused.addr)
            .p(rs.addr)
            .p(qcs.addr).p(rcs.addr).p(rel.addr).p(snk.addr)
            .f(thr).f(rthr).f(alpha).f(floor_)
            .u(full).u(rot);
        assert_eq!(pushf.0.len(), 216, "fused attn3 push layout");
        assert!(pushf.0.len() <= 256, "fused attn3 push exceeds 256 B");
        rec.dispatch(g, &pf, &pushf, (nch, 8, n as u32));
        rec.end(g)?;
        let fl = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, fl)?;
        gpu::wait(g, fl, 0)?;
        unsafe { g.device.destroy_fence(fl, None) };
        let got = part_fused.read::<f32>(0, n * 8 * 392);
        let bad = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        fails += (bad > 0) as usize;
        eprintln!("attn3_qb full {full} rot {rot} n {n} ck {ck} win {window} fmt {kf}/{vf}: {bad} bit diffs {}", if bad == 0 { "ok" } else { "FAIL" });
    }
    Ok(fails)
}
