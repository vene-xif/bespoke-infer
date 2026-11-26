//! Device pools for one 64k slot: q8_0 full-attention KV, zeroed GDN recurrent/conv state and prefill scratch.
//!
//! Every execution has its own state: the loop's second visit to physical blocks 4..27 reuses weights but not KV or
//! GDN state. The maps below are derived from the loaded tensors (`attn_q.weight` marks a full-attention block), and
//! checked against the 14/42 split in `budget.md`. No paging: with one slot each KV buffer stays contiguous.

use crate::gpu::{self, Arena, Gpu, Instance, Place, Slice};
use crate::weights::Weights;
use anyhow::{bail, ensure, Result};
use ash::vk;
use bespoke_sdk_weights::gguf::GgmlType;
use std::path::Path;
use std::time::Instant;

const EXECUTIONS: usize = 56;
const FULL_ATTN_EXECS: usize = 14;
const GDN_EXECS: usize = 42;
const ALIGN: usize = 256;
/// 3.5 GiB: below `maxMemoryAllocationSize` (4 GiB) on gfx803.
const MAX_BUF: usize = 0xE000_0000;
const RESERVE: usize = 512 << 20;

const KV_HEADS: usize = 4;
const HEAD_DIM: usize = 256;
/// q8_0: one f16 scale + 32 i8 values per 32 values → 34/32 bytes per value.
const KV_TOKEN_BYTES: usize = KV_HEADS * HEAD_DIM * 34 / 32;
/// f32 [32 v heads][128][128] per GDN execution.
const GDN_STATE_BYTES: usize = 32 * 128 * 128 * 4;
const PATTERN: usize = 4096;

/// Scratch table (f32; C = `--chunk` tokens). Widths are from `tensors.md`: `attn_qkv.weight` is 4096×8192 and
/// full-attention `attn_q.weight` is 4096×8192, so 8192 is the largest attention/GDN in-projection output width.
///
/// | buffer | count | shape | bytes each |
/// |---|---:|---|---:|
/// | hidden | 3 | [2 mHC streams][4096][C] | 98_304·C |
/// | FFN intermediate | 2 | [12288][C] | 49_152·C |
/// | attention/GDN projection | 1 | [8192][C] | 32_768·C |
/// | logits (last position only) | 1 | [248320] | 993_280 |
/// | **total** | 7 | | **229_376·C + 993_280** |
const HIDDEN: usize = 4096;
const FFN: usize = 12288;
const PROJ: usize = 8192;
const LOGITS: usize = 248320;
/// K or V. Indexes the two entries of `Pools::kv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvKind {
    K,
    V,
}

/// Scratch buffers for one prefill chunk; kernels take device addresses via `Slice::at`.
#[derive(Clone, Copy, Debug)]
pub struct Scratch {
    pub hidden: [Slice; 3],
    pub ffn: [Slice; 2],
    pub proj: Slice,
    pub logits: Slice,
}

pub struct Pools {
    /// [K, V]; each buffer holds `14 × ctx × 1088` bytes, one contiguous slot per attention execution.
    pub kv: [Slice; 2],
    /// `42 × 2 MiB`, zero-initialized; one 2 MiB slot per GDN execution.
    pub gdn_state: Slice,
    /// `42 × channels × (kernel-1) × 4`, zero-initialized.
    pub gdn_conv: Slice,
    pub scratch: Scratch,
    pub ctx: u32,
    pub chunk: u32,
    pub conv_channels: usize,
    pub conv_bytes: usize,
    pub attn_exec: Vec<u32>,
    pub gdn_exec: Vec<u32>,
    pub kv_bytes: usize,
    pub gdn_state_bytes: usize,
    pub gdn_conv_bytes: usize,
    pub scratch_bytes: usize,
    pub total_bytes: usize,
    /// Heap − weights − pools; negative when the 512 MiB reserve cannot be met.
    pub free_after: i128,
    /// Keeps the underlying Vulkan buffers and device memory alive with the slices.
    arenas: Vec<Arena>,
}

impl Pools {
    /// Allocate all pools on `g`, print exact VRAM accounting and refuse to start below the 512 MiB reserve.
    pub fn alloc(g: &Gpu, w: &Weights, ctx: u32, chunk: u32) -> Result<Pools> {
        ensure!(ctx > 0 && chunk > 0, "ctx and chunk must be positive (got {ctx}, {chunk})");
        let (attn_exec, gdn_exec) = exec_maps(w)?;
        ensure!(attn_exec.len() == FULL_ATTN_EXECS && gdn_exec.len() == GDN_EXECS, "unexpected execution split");

        let conv = w.get("blk.0.ssm_conv1d.weight");
        ensure!(conv.ty == GgmlType::F32 && conv.dims.len() == 2, "unexpected conv weight {:?} {:?}", conv.ty, conv.dims);
        let [kernel, channels] = [conv.dims[0], conv.dims[1]];
        ensure!(kernel == 4 && channels > 0, "conv weight {:?}: expected kernel 4", conv.dims);
        let conv_bytes = channels * (kernel - 1) * 4;

        let kv_bytes = (FULL_ATTN_EXECS * ctx as usize * KV_TOKEN_BYTES).next_multiple_of(ALIGN);
        ensure!(kv_bytes <= MAX_BUF, "one KV buffer would be {kv_bytes} bytes, above the {MAX_BUF} byte cap");
        let gdn_state_bytes = GDN_EXECS * GDN_STATE_BYTES;
        let gdn_conv_bytes = GDN_EXECS * conv_bytes;
        let hidden = (2 * HIDDEN * chunk as usize * 4).next_multiple_of(ALIGN);
        let ffn = (FFN * chunk as usize * 4).next_multiple_of(ALIGN);
        let proj = (PROJ * chunk as usize * 4).next_multiple_of(ALIGN);
        let logits = (LOGITS * 4).next_multiple_of(ALIGN);
        let scratch_sizes = [hidden, hidden, hidden, ffn, ffn, proj, logits];
        let scratch_bytes: usize = scratch_sizes.iter().sum();
        let total_bytes = 2 * kv_bytes + gdn_state_bytes + gdn_conv_bytes + scratch_bytes;
        let heap = g.vram_total() as usize;
        let free_after = heap as i128 - w.padded_bytes as i128 - total_bytes as i128;

        eprintln!("Pool accounting (ctx {ctx}, chunk {chunk}):");
        eprintln!("  KV K:      {kv_bytes:>13} bytes ({} MiB)", kv_bytes >> 20);
        eprintln!("  KV V:      {kv_bytes:>13} bytes ({} MiB)", kv_bytes >> 20);
        eprintln!("  GDN state: {gdn_state_bytes:>13} bytes ({} MiB)", gdn_state_bytes >> 20);
        eprintln!("  GDN conv:  {gdn_conv_bytes:>13} bytes ({} MiB)", gdn_conv_bytes >> 20);
        eprintln!("  scratch:   {scratch_bytes:>13} bytes ({} MiB)", scratch_bytes >> 20);
        eprintln!("  pools:     {total_bytes:>13} bytes ({} MiB)", total_bytes >> 20);
        eprintln!("  device heap: {heap} bytes; weights: {} bytes; reserve: {RESERVE} bytes", w.padded_bytes);
        eprintln!("  free after pools (heap − weights − pools): {free_after} bytes ({} MiB)", free_after >> 20);
        if free_after < RESERVE as i128 {
            bail!(
                "pool-check: {} bytes ({} MiB) short of the {} byte reserve",
                RESERVE as i128 - free_after,
                (RESERVE as i128 - free_after) >> 20,
                RESERVE
            );
        }

        eprintln!("Attention exec → slot: {attn_exec:?}");
        eprintln!("GDN exec → slot:       {gdn_exec:?}");

        let mut kv = Arena::new(Place::DeviceOnly, kv_bytes);
        let k = kv.alloc(g, kv_bytes)?;
        let v = kv.alloc(g, kv_bytes)?;
        let mut state_arena = Arena::new(Place::DeviceOnly, gdn_state_bytes);
        let state = state_arena.alloc(g, gdn_state_bytes)?;
        let mut conv_arena = Arena::new(Place::DeviceOnly, gdn_conv_bytes);
        let conv_state = conv_arena.alloc(g, gdn_conv_bytes)?;
        let mut scratch_arena = Arena::new(Place::DeviceOnly, scratch_bytes);
        let s: Vec<Slice> = scratch_sizes.iter().map(|&n| scratch_arena.alloc(g, n)).collect::<Result<Vec<_>>>()?;
        let scratch = Scratch {
            hidden: [s[0], s[1], s[2]],
            ffn: [s[3], s[4]],
            proj: s[5],
            logits: s[6],
        };

        // DeviceOnly buffers cannot be written by memcpy; stage one zeroed host buffer and copy both states over.
        let zero_bytes = gdn_state_bytes + gdn_conv_bytes;
        let mut staging = Arena::new(Place::Host, 0);
        staging.new_chunk(g, zero_bytes)?;
        let zeros = staging.alloc(g, zero_bytes)?;
        // SAFETY: `zeros` is an exclusively owned, mapped host allocation.
        unsafe { std::ptr::write_bytes(zeros.ptr, 0, zeros.bytes) };
        copy(g, &[
            Region { src: zeros.buf, src_off: 0, dst: state.buf, dst_off: state.off as u64, bytes: gdn_state_bytes as u64 },
            Region {
                src: zeros.buf,
                src_off: gdn_state_bytes as u64,
                dst: conv_state.buf,
                dst_off: conv_state.off as u64,
                bytes: gdn_conv_bytes as u64,
            },
        ])?;
        staging.free_all(g);

        Ok(Pools {
            kv: [k, v],
            gdn_state: state,
            gdn_conv: conv_state,
            scratch,
            ctx,
            chunk,
            conv_channels: channels,
            conv_bytes,
            attn_exec,
            gdn_exec,
            kv_bytes,
            gdn_state_bytes,
            gdn_conv_bytes,
            scratch_bytes,
            total_bytes,
            free_after,
            arenas: vec![kv, state_arena, conv_arena, scratch_arena],
        })
    }
    /// Bytes actually reserved in Vulkan arenas; must match the planned pool total.
    pub fn allocated_bytes(&self) -> usize {
        self.arenas.iter().map(|a| a.allocated).sum()
    }

    /// `(buffer index 0=K / 1=V, byte offset)` of token `pos` for execution `exec`.
    pub fn kv_offset(&self, exec: usize, kind: KvKind, pos: u32) -> Result<(usize, usize)> {
        let slot = self.attn_exec.iter().position(|&e| e as usize == exec).ok_or_else(|| anyhow::anyhow!("exec {exec} is not a full-attention execution"))?;
        ensure!(pos < self.ctx, "token position {pos} outside ctx {}", self.ctx);
        Ok((kind as usize, (slot * self.ctx as usize + pos as usize) * KV_TOKEN_BYTES))
    }

    /// GDN slot (state and conv use the same index) for execution `exec`.
    pub fn gdn_slot(&self, exec: usize) -> Result<usize> {
        self.gdn_exec.iter().position(|&e| e as usize == exec).ok_or_else(|| anyhow::anyhow!("exec {exec} is not a GDN execution"))
    }

    /// Verify zero-initialized state slots and round-trip a 4 KiB pattern through both KV buffers and the last state slot.
    pub fn check_patterns(&self, g: &Gpu) -> Result<()> {
        let mut host = Arena::new(Place::Host, 0);
        host.new_chunk(g, 2 * PATTERN)?;
        let src = host.alloc(g, PATTERN)?;
        let dst = host.alloc(g, PATTERN)?;
        let last = self.gdn_exec.len() - 1;
        for (label, slice, stride) in [
            ("gdn_state", self.gdn_state, GDN_STATE_BYTES),
            ("gdn_conv", self.gdn_conv, self.conv_bytes),
        ] {
            let off = last * stride;
            copy(g, &[Region { src: slice.buf, src_off: (slice.off + off) as u64, dst: dst.buf, dst_off: dst.off as u64, bytes: 64 }])?;
            ensure!(dst.read::<u8>(0, 64).iter().all(|&b| b == 0), "{label} slot {last} is not zero-initialized");
            println!("OK {label}: slot {last} starts with 64 zero bytes");
        }
        for (i, (buf, name)) in self.kv.iter().zip(["K", "V"]).enumerate() {
            let pattern: Vec<u8> = (0..PATTERN).map(|j| ((j * 37 + i * 11 + 1) & 0xff) as u8).collect();
            let off = buf.bytes - PATTERN;
            roundtrip(g, &src, &dst, buf.sub(off, PATTERN), off, &pattern, &format!("KV {name} tail"))?;
        }
        let pattern: Vec<u8> = (0..PATTERN).map(|j| ((j * 53 + 7) & 0xff) as u8).collect();
        let off = (last + 1) * GDN_STATE_BYTES - PATTERN;
        roundtrip(g, &src, &dst, self.gdn_state.sub(off, PATTERN), off, &pattern, &format!("GDN state slot {last} tail"))?;
        host.free_all(g);
        Ok(())
    }
    /// Debug map: device address ranges for every pool slice, to identify a faulting GPU address.
    pub fn print_map(&self) {
        for (name, s) in [
            ("KV_K", self.kv[0]),
            ("KV_V", self.kv[1]),
            ("GDN_state", self.gdn_state),
            ("GDN_conv", self.gdn_conv),
            ("scratch_hidden0", self.scratch.hidden[0]),
            ("scratch_hidden1", self.scratch.hidden[1]),
            ("scratch_hidden2", self.scratch.hidden[2]),
            ("scratch_ffn0", self.scratch.ffn[0]),
            ("scratch_ffn1", self.scratch.ffn[1]),
            ("scratch_proj", self.scratch.proj),
            ("scratch_logits", self.scratch.logits),
        ] {
            eprintln!("MAP {name:<17} addr=0x{:016x} bytes={} end=0x{:016x}", s.addr, s.bytes, s.addr + s.bytes as u64);
        }
    }

    /// Fill KV with valid random q8_0 blocks (f16 scale 0.0625, random i8) and GDN state/conv with small f32 noise.
    /// Host-staged and copied in 1 MiB chunks; no prefix computation, so a probe can start at any position.
    pub fn random_fill(&self, g: &Gpu) -> Result<()> {
        const CHUNK: usize = 1 << 20;
        let mut host = Arena::new(Place::Host, 0);
        host.new_chunk(g, CHUNK)?;
        let src = host.alloc(g, CHUNK)?;
        for (salt, buf) in self.kv.iter().enumerate() {
            for off in (0..buf.bytes).step_by(CHUNK) {
                let n = CHUNK.min(buf.bytes - off);
                // One noise call per 4 bytes; position inside the 34-byte q8_0 block still decides scale vs quant.
                for q in 0..n / 4 {
                    let r = noise((off + q * 4) as u64 ^ (salt as u64 * 0x9e3779b97f4a7c15)).to_le_bytes();
                    for j in 0..4 {
                        let abs = (off + q * 4 + j) as u64;
                        let b = abs % 34;
                        let byte = if b == 0 { 0x00 } else if b == 1 { 0x2c } else { r[j] };
                        // SAFETY: `src` is an exclusively owned mapped host slice of CHUNK bytes.
                        unsafe { *src.ptr.add(off - (off / CHUNK) * CHUNK + q * 4 + j) = byte };
                    }
                }
                copy(g, &[Region {
                    src: src.buf,
                    src_off: src.off as u64,
                    dst: buf.buf,
                    dst_off: (buf.off + off) as u64,
                    bytes: n as u64,
                }])?;
            }
        }
        for (label, slice) in [("state", self.gdn_state), ("conv", self.gdn_conv)] {
            for off in (0..slice.bytes).step_by(CHUNK) {
                let n = CHUNK.min(slice.bytes - off);
                let mut f = Vec::with_capacity(n / 4);
                for i in 0..n / 4 {
                    let u = noise((off + i * 4) as u64 ^ 0x51ed270b);
                    let x = (u as f32 / u32::MAX as f32 - 0.5) * 0.2;
                    f.push(x);
                }
                src.write(0, &f);
                copy(g, &[Region {
                    src: src.buf,
                    src_off: src.off as u64,
                    dst: slice.buf,
                    dst_off: (slice.off + off) as u64,
                    bytes: (f.len() * 4) as u64,
                }])?;
            }
            eprintln!("random-fill {label}: {} bytes", slice.bytes);
        }
        host.free_all(g);
        Ok(())
    }

}

/// Execution index → physical GGUF block → kind, derived from tensor names (budget.md's 14/42 split).
fn exec_maps(w: &Weights) -> Result<(Vec<u32>, Vec<u32>)> {
    let mut attn = vec![];
    let mut gdn = vec![];
    for exec in 0..EXECUTIONS {
        let p = Weights::physical_block(exec);
        let prefix = format!("blk.{p}.");
        let names: Vec<&String> = w.table.keys().filter(|n| n.starts_with(&prefix)).collect();
        let full = names.iter().any(|n| n.as_str().ends_with(".attn_q.weight"));
        let recurrent = names.iter().any(|n| n.as_str().contains(".ssm_conv1d.weight"));
        ensure!(full ^ recurrent, "exec {exec} (physical blk.{p}): full={full}, GDN={recurrent}");
        if full {
            attn.push(exec as u32);
        } else {
            gdn.push(exec as u32);
        }
    }
    Ok((attn, gdn))
}

fn noise(mut x: u64) -> u32 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    (x ^ (x >> 31)) as u32
}

pub(crate) struct Region {
    pub(crate) src: vk::Buffer,
    pub(crate) src_off: u64,
    pub(crate) dst: vk::Buffer,
    pub(crate) dst_off: u64,
    pub(crate) bytes: u64,
}

fn roundtrip(g: &Gpu, src: &Slice, dst: &Slice, target: Slice, off: usize, pattern: &[u8], label: &str) -> Result<()> {
    src.write(0, pattern);
    let bytes = pattern.len() as u64;
    copy(g, &[Region { src: src.buf, src_off: src.off as u64, dst: target.buf, dst_off: target.off as u64, bytes }])?;
    copy(g, &[Region { src: target.buf, src_off: target.off as u64, dst: dst.buf, dst_off: dst.off as u64, bytes }])?;
    ensure!(dst.read::<u8>(0, pattern.len()) == pattern, "{label}: pattern mismatch at byte {off}");
    println!("OK {label}: {}-byte pattern at byte {off} round-tripped", pattern.len());
    Ok(())
}

/// One transfer submission of buffer→buffer copies, waited on before the host staging bytes are reused.
pub(crate) fn copy(g: &Gpu, regions: &[Region]) -> Result<()> {
    let d = &g.device;
    let cb = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(g.tpool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?
    }[0];
    unsafe {
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        for r in regions {
            let region = vk::BufferCopy::default().src_offset(r.src_off).dst_offset(r.dst_off).size(r.bytes);
            d.cmd_copy_buffer(cb, r.src, r.dst, &[region]);
        }
        d.end_command_buffer(cb)?;
    }
    let f = g.fence()?;
    gpu::submit(g, g.tq, cb, f)?;
    gpu::wait(g, f, 0)?;
    unsafe {
        d.destroy_fence(f, None);
        d.free_command_buffers(g.tpool, &[cb]);
    }
    Ok(())
}

/// CLI `pool-check`: load weights, allocate the pools for one slot and verify zeroing plus pattern readback.
pub fn pool_check(device: &str, path: &Path, ctx: u32, chunk: u32) -> Result<()> {
    let t0 = Instant::now();
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let w = Weights::load(&g, path)?;
    w.print_accounting(&g)?;
    let pools = Pools::alloc(&g, &w, ctx, chunk)?;
    let actual = pools.allocated_bytes();
    ensure!(actual == pools.total_bytes, "allocated {actual} bytes, accounted {} bytes", pools.total_bytes);
    eprintln!("Allocated {actual} bytes in device arenas, matching the accounting above");
    pools.check_patterns(&g)?;
    eprintln!("pool-check wall time: {:.3} s", t0.elapsed().as_secs_f64());
    Ok(())
}
