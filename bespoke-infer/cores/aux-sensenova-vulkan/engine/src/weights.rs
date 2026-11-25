//! GGUF weight loader for the pinned SenseNova-Loop-9B v3 model: every decode tensor lives in card A's VRAM in
//! its original GGUF bytes; `token_embd.weight` stays in host RAM (one Q8_0 row per token) and `blk.56.*` (MTP) is
//! skipped. Arenas are device-local and non-host-visible; uploads go through a 256 MiB host staging buffer on the
//! transfer queue. Sizes come from our own accounting with a 512 MiB reserve: gfx803 silently evicts overcommitted
//! VRAM into system RAM.

use crate::gpu::{self, Arena, Gpu, Instance, Place};
use anyhow::{anyhow, bail, ensure, Context, Result};
use ash::vk;
use bespoke_sdk_weights::gguf::{GgmlType, Gguf};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

/// 3.5 GiB: below `maxMemoryAllocationSize` (4 GiB) on gfx803.
const ARENA_LIMIT: usize = 0xE000_0000;
const STAGE_BYTES: usize = 256 << 20;
const VRAM_RESERVE: usize = 512 << 20;
const ALIGN: usize = 256;

/// One tensor's location in a device-local arena. `offset` is from the start of that arena's single chunk.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub arena: usize,
    pub offset: usize,
    /// Device address of the GGUF bytes, usable in shader push constants.
    pub addr: u64,
    pub bytes: usize,
    pub ty: GgmlType,
    pub dims: Vec<usize>,
    /// The arena chunk's buffer, used as the destination/source of buffer copies.
    buf: vk::Buffer,
}

pub struct Weights {
    pub gguf: Gguf,
    pub arenas: Vec<Arena>,
    pub table: BTreeMap<String, Tensor>,
    /// Sum of the original GGUF tensor byte sizes (no padding).
    pub weight_bytes: usize,
    /// Sum of 256-byte-aligned sizes actually allocated in the arenas.
    pub padded_bytes: usize,
}

impl Weights {
    /// Map the GGUF, pack every decode tensor into device-local arenas and upload the original bytes.
    pub fn load(g: &Gpu, path: &Path) -> Result<Weights> {
        let t0 = Instant::now();
        let gguf = Gguf::open_path(path)?;
        let embd = gguf.info("token_embd.weight").context("token_embd.weight")?;
        ensure!(embd.ty == GgmlType::Q8_0, "token embeddings are {:?}, expected Q8_0", embd.ty);

        // TODO(P11): blk.56.* is the MTP head; unused until MTP speculation lands. Skipped entirely.
        let mut names: Vec<String> = gguf
            .tensors
            .keys()
            .filter(|n| n.as_str() != "token_embd.weight" && !n.starts_with("blk.56."))
            .cloned()
            .collect();
        names.sort();

        // Greedily pack whole tensors into arenas of at most ARENA_LIMIT bytes. All sizes are 256-aligned, so a
        // chunk is exactly filled and no tail is wasted (arena chunk tails were a 1.3 GiB trap on aux1).
        let mut groups: Vec<(usize, Vec<String>)> = vec![];
        let mut cur: Vec<String> = vec![];
        let mut cur_bytes = 0usize;
        let mut weight_bytes = 0usize;
        let mut padded_bytes = 0usize;
        for name in &names {
            let raw = gguf.info(name)?.nbytes;
            let padded = raw.next_multiple_of(ALIGN);
            ensure!(padded <= ARENA_LIMIT, "{name}: {padded} bytes exceeds the arena limit");
            if !cur.is_empty() && cur_bytes + padded > ARENA_LIMIT {
                groups.push((cur_bytes, std::mem::take(&mut cur)));
                cur_bytes = 0;
            }
            cur_bytes += padded;
            weight_bytes += raw;
            padded_bytes += padded;
            cur.push(name.clone());
        }
        if !cur.is_empty() {
            groups.push((cur_bytes, cur));
        }
        let heap = g.vram_total() as usize;
        ensure!(
            padded_bytes + VRAM_RESERVE <= heap,
            "{}: weights {} bytes + {} reserve do not fit the {} byte device heap",
            g.name,
            padded_bytes,
            VRAM_RESERVE,
            heap
        );

        let mut arenas = Vec::with_capacity(groups.len());
        let mut table = BTreeMap::new();
        for (ai, (chunk_bytes, group)) in groups.iter().enumerate() {
            let mut arena = Arena::new(Place::DeviceOnly, 0);
            arena.new_chunk(g, *chunk_bytes)?;
            for name in group {
                let info = gguf.info(name)?;
                let s = arena.alloc(g, info.nbytes.next_multiple_of(ALIGN))?;
                ensure!(
                    table
                        .insert(
                            name.clone(),
                            Tensor {
                                arena: ai,
                                offset: s.off,
                                addr: s.addr,
                                bytes: info.nbytes,
                                ty: info.ty,
                                dims: info.dims.clone(),
                                buf: s.buf,
                            },
                        )
                        .is_none(),
                    "duplicate weight {name}"
                );
            }
            arenas.push(arena);
        }
        upload(g, &gguf, &names, &table)?;
        eprintln!(
            "Weights::load: {} tensors, {} bytes raw + {} bytes alignment padding, {} arena(s), {:.3} s",
            names.len(),
            weight_bytes,
            padded_bytes - weight_bytes,
            arenas.len(),
            t0.elapsed().as_secs_f64()
        );
        Ok(Weights { gguf, arenas, table, weight_bytes, padded_bytes })
    }

    /// Lookup by full GGUF name; panic with the name when the model does not contain it.
    pub fn get(&self, name: &str) -> &Tensor {
        self.table.get(name).unwrap_or_else(|| panic!("missing weight {name}"))
    }

    /// Raw Q8_0 bytes of one embedding row, straight from the mmap in host RAM.
    pub fn embd_row(&self, token: usize) -> Result<&[u8]> {
        let info = self.gguf.info("token_embd.weight")?;
        ensure!(token < info.dims[1], "token {token} out of range ({} rows)", info.dims[1]);
        let rb = info.row_bytes();
        let all = self.gguf.bytes("token_embd.weight")?;
        Ok(&all[token * rb..(token + 1) * rb])
    }

    /// Execution index 0..56 → physical GGUF block. Blocks 28-51 revisit 4-27; the rest are stored as named.
    pub fn physical_block(exec: usize) -> usize {
        assert!(exec < 56, "execution index {exec} outside 0..56");
        if (28..52).contains(&exec) {
            exec - 24
        } else {
            exec
        }
    }

    /// Copy a weight back into host memory, byte for byte as it resides in VRAM.
    pub fn readback(&self, g: &Gpu, name: &str) -> Result<Vec<u8>> {
        let t = self.get(name);
        let mut rb = Arena::new(Place::Host, 0);
        let dst = rb.alloc(g, t.bytes)?;
        copy(
            g,
            t.buf,
            &[Dst {
                buf: dst.buf,
                src_off: t.offset as u64,
                dst_off: 0,
                bytes: t.bytes as u64,
            }],
        )?;
        let out = dst.read(0, t.bytes);
        rb.free_all(g);
        Ok(out)
    }

    /// Exact VRAM accounting; the reserve is included in the free figure printed here.
    pub fn print_accounting(&self, g: &Gpu) -> Result<()> {
        let ours: usize = self.arenas.iter().map(|a| a.allocated).sum();
        let heap = g.vram_total() as usize;
        eprintln!("VRAM accounting ({}):", g.name);
        for (i, a) in self.arenas.iter().enumerate() {
            eprintln!("  arena {i}: {} bytes ({} MiB)", a.allocated, a.allocated >> 20);
        }
        eprintln!(
            "  weights: {} tensors, {} bytes + {} bytes 256-byte alignment padding = {} bytes",
            self.table.len(),
            self.weight_bytes,
            self.padded_bytes - self.weight_bytes,
            self.padded_bytes
        );
        eprintln!("  device heap: {heap} bytes; our arenas: {ours} bytes; reserve: {VRAM_RESERVE} bytes");
        if let Some((used, budget)) = g.vram_budget() {
            eprintln!("  VK_EXT_memory_budget: heap usage {used} bytes, driver budget {budget} bytes");
        } else if let Some((used, total)) = g.vram_sysfs() {
            eprintln!("  no VK_EXT_memory_budget; amdgpu sysfs usage {used} bytes of {total} bytes");
        } else {
            eprintln!("  no VK_EXT_memory_budget or sysfs; using heap size minus our own total");
        }
        eprintln!(
            "  free VRAM after load (heap − ours): {} bytes ({} MiB)",
            heap.saturating_sub(ours),
            heap.saturating_sub(ours) >> 20
        );
        Ok(())
    }
}

struct Dst {
    buf: vk::Buffer,
    src_off: u64,
    dst_off: u64,
    bytes: u64,
}

/// One transfer submission of buffer→buffer copies, then wait for completion before the staging bytes are reused.
fn copy(g: &Gpu, src: vk::Buffer, dsts: &[Dst]) -> Result<()> {
    ensure!(!dsts.is_empty(), "empty buffer copy");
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
        for c in dsts {
            let r = vk::BufferCopy::default().src_offset(c.src_off).dst_offset(c.dst_off).size(c.bytes);
            d.cmd_copy_buffer(cb, src, c.buf, &[r]);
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

/// Packed staging upload. Each batch fills at most STAGE_BYTES from the mmap and issues one copy submission.
fn upload(g: &Gpu, gguf: &Gguf, names: &[String], table: &BTreeMap<String, Tensor>) -> Result<()> {
    let mut staging = Arena::new(Place::Host, 0);
    staging.new_chunk(g, STAGE_BYTES)?;
    let stage = staging.alloc(g, STAGE_BYTES)?;
    let mut pending: Vec<(&String, usize)> = names.iter().map(|n| (n, 0usize)).collect();
    let mut next = 0usize;
    let mut batches = 0usize;
    while next < pending.len() {
        let mut used = 0usize;
        let mut copies = vec![];
        while used < STAGE_BYTES && next < pending.len() {
            let (name, done) = &mut pending[next];
            let data = gguf.bytes(name)?;
            let n = (data.len() - *done).min(STAGE_BYTES - used);
            // SAFETY: both ranges are owned by the mmap and the staging buffer; they do not overlap.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().add(*done), stage.ptr.add(used), n) };
            let t = table.get(name.as_str()).unwrap_or_else(|| panic!("missing weight {name}"));
            copies.push(Dst {
                buf: t.buf,
                src_off: used as u64,
                dst_off: (t.offset + *done) as u64,
                bytes: n as u64,
            });
            *done += n;
            // vkCmdCopyBuffer requires 4-byte-aligned offsets.
            used = (used + n).next_multiple_of(4);
            if *done == data.len() {
                next += 1;
            }
        }
        copy(g, stage.buf, &copies)?;
        batches += 1;
    }
    staging.free_all(g);
    let total: usize = table.values().map(|t| t.bytes).sum();
    eprintln!("  uploaded {total} bytes in {batches} staging submission(s)");
    Ok(())
}
/// Deterministic sample selection (LCG seed 1): one tensor of every quant type, then small/medium/large shapes.
fn pick_samples(w: &Weights, n: usize) -> Result<Vec<String>> {
    ensure!(n >= 6, "--samples must be at least 6 to cover IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0 and F32");
    let mut rng = 1u64;
    let mut next = || -> usize {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 32) as usize
    };
    let mut by_ty: HashMap<GgmlType, Vec<String>> = HashMap::new();
    for name in w.table.keys() {
        by_ty.entry(w.get(name).ty).or_default().push(name.clone());
    }
    let mut picked: Vec<String> = vec![];
    for ty in [GgmlType::IQ4_XS, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::F32] {
        let v = by_ty.get(&ty).filter(|v| !v.is_empty()).ok_or_else(|| anyhow!("no {ty:?} tensor in the model"))?;
        picked.push(v[next() % v.len()].clone());
    }
    let chosen: HashSet<String> = picked.iter().cloned().collect();
    let mut buckets: [Vec<String>; 3] = Default::default();
    for name in w.table.keys() {
        if chosen.contains(name) {
            continue;
        }
        let bytes = w.get(name).bytes;
        let bucket = if bytes < 1 << 20 {
            0
        } else if bytes < 32 << 20 {
            1
        } else {
            2
        };
        buckets[bucket].push(name.clone());
    }
    for bucket in &mut buckets {
        bucket.sort();
        while picked.len() < n && !bucket.is_empty() {
            let i = next() % bucket.len();
            picked.push(bucket.swap_remove(i));
        }
    }
    let mut rest: Vec<String> = buckets.into_iter().flatten().collect();
    rest.sort();
    while picked.len() < n && !rest.is_empty() {
        let i = next() % rest.len();
        picked.push(rest.swap_remove(i));
    }
    Ok(picked)
}

/// Load, print accounting, then verify N deterministic tensors byte for byte against the mmap.
pub fn load_check(device: &str, path: &Path, samples: usize) -> Result<()> {
    let t0 = Instant::now();
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let w = Weights::load(&g, path)?;
    w.print_accounting(&g)?;
    eprintln!("load wall time: {:.3} s (device open + mmap + upload)", t0.elapsed().as_secs_f64());
    let mut bad = false;
    for name in pick_samples(&w, samples)? {
        let expected = w.gguf.bytes(&name)?;
        match w.readback(&g, &name) {
            Ok(got) if got == expected => println!("OK {name} {:?} {}", w.get(&name).ty, expected.len()),
            Ok(got) => {
                println!("MISMATCH {name} {:?}: expected {} bytes, read {} bytes", w.get(&name).ty, expected.len(), got.len());
                bad = true;
            }
            Err(e) => {
                println!("MISMATCH {name}: {e}");
                bad = true;
            }
        }
    }
    if bad {
        bail!("load-check: at least one tensor did not match the GGUF bytes");
    }
    Ok(())
}
