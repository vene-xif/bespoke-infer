//! Checkpoint access: a directory of safetensors shards (optionally with `model.safetensors.index.json`),
//! memory-mapped, with typed views of plain and EXL3 tensors.

use anyhow::{anyhow, bail, ensure, Context, Result};
use bespoke_exl3::{Codebook, Linear};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub mod flashnext;
pub mod ngram_pack;
pub mod ngram_pages;
pub mod ngram_reader;

pub struct Checkpoint {
    pub root: PathBuf,
    shards: Vec<(PathBuf, Mmap)>,
    /// tensor name -> (shard index, dtype, shape, absolute byte range in the shard file)
    index: HashMap<String, (usize, Dtype, Vec<usize>, usize, usize)>,
}

impl Checkpoint {
    /// Open every `*.safetensors` file in `root` (or the files named by the index).
    pub fn open(root: &Path) -> Result<Checkpoint> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(root)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        ensure!(!files.is_empty(), "no safetensors in {}", root.display());
        let mut shards = vec![];
        let mut index = HashMap::new();
        for (i, path) in files.iter().enumerate() {
            let file = File::open(path).with_context(|| format!("{}", path.display()))?;
            // SAFETY: checkpoint files are read-only while mapped.
            let map = unsafe { Mmap::map(&file)? };
            // Ask the kernel to start reading this shard into the page cache now, in file order, instead of letting
            // every tensor access take its own serial page fault. Fault-driven loading of a 19 GB checkpoint measured
            // 49 MB/s against 2.9 GB/s for a sequential read on the same device: the cost is per-fault latency, not
            // bandwidth. This turns a multi-minute stall, with the GPU idle, into a background read.
            let _ = map.advise(memmap2::Advice::WillNeed);
            // One sequential pass to populate the page cache. Fault-driven loading of this 19 GB checkpoint measured
            // 49-62 MB/s, because each 4 KiB fault serialises on its own I/O; the same file reads at 2.9 GB/s
            // sequentially. Paying ~7 s for a linear read turns a multi-minute stall - with the GPU idle - into
            // cache hits. BESPOKE_NO_WARM=1 skips it for a metadata-only open.
            if std::env::var("BESPOKE_NO_WARM").is_err() {
                use std::io::Read;
                let mut f = File::open(path).with_context(|| format!("{}", path.display()))?;
                let mut buf = vec![0u8; 8 << 20];
                while f.read(&mut buf).with_context(|| format!("warming {}", path.display()))? > 0 {}
            }
            let (header_len, meta) = SafeTensors::read_metadata(&map).with_context(|| format!("{}", path.display()))?;
            let base = 8 + header_len;
            for (name, info) in meta.tensors() {
                let (a, b) = info.data_offsets;
                index.insert(name.clone(), (i, info.dtype, info.shape.clone(), base + a, base + b));
            }
            shards.push((path.clone(), map));
        }
        Ok(Checkpoint { root: root.to_owned(), shards, index })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }

    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let (i, dtype, shape, a, b) = self.index.get(name).ok_or_else(|| anyhow!("tensor {name} not found"))?;
        Ok(TensorView::new(*dtype, shape.clone(), &self.shards[*i].1[*a..*b])?)
    }

    pub fn f16s(&self, name: &str) -> Result<(Cow<'_, [f16]>, Vec<usize>)> {
        let t = self.tensor(name)?;
        ensure!(t.dtype() == Dtype::F16, "{name}: {:?}, want F16", t.dtype());
        Ok((cast(t.data()), t.shape().to_vec()))
    }

    /// Any float tensor (F16 / BF16 / F32) converted to f32.
    pub fn f32s(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let t = self.tensor(name)?;
        let shape = t.shape().to_vec();
        let v = match t.dtype() {
            Dtype::F16 => cast::<f16>(t.data()).iter().map(|x| x.to_f32()).collect(),
            Dtype::BF16 => cast::<bf16>(t.data()).iter().map(|x| x.to_f32()).collect(),
            Dtype::F32 => cast::<f32>(t.data()).into_owned(),
            d => bail!("{name}: {d:?} is not a float type"),
        };
        Ok((v, shape))
    }

    /// One row of a 2-D float tensor (F16 / BF16), as f32. Decodes only that row's bytes (no table copy).
    pub fn row_f32(&self, name: &str, row: usize) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let shape = t.shape();
        ensure!(shape.len() == 2 && row < shape[0], "{name}: row {row} of {shape:?}");
        let n = shape[1];
        let bytes = &t.data()[row * n * 2..(row + 1) * n * 2];
        Ok(match t.dtype() {
            Dtype::F16 => bytes.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            Dtype::BF16 => bytes.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            d => bail!("{name}: {d:?}"),
        })
    }

    pub fn u16s(&self, name: &str) -> Result<(Cow<'_, [u16]>, Vec<usize>)> {
        let t = self.tensor(name)?;
        ensure!(matches!(t.dtype(), Dtype::I16 | Dtype::U16), "{name}: {:?}, want 16-bit int", t.dtype());
        Ok((cast(t.data()), t.shape().to_vec()))
    }

    /// The EXL3 linear stored under `prefix` (`prefix.trellis`, `.suh`, `.svh`, and `.mcg` / `.mul1` / neither).
    pub fn exl3(&self, prefix: &str) -> Result<Linear<'_>> {
        let (trellis, shape) = self.u16s(&format!("{prefix}.trellis"))?;
        ensure!(shape.len() == 3, "{prefix}.trellis rank {}", shape.len());
        let (suh, _) = self.f16s(&format!("{prefix}.suh"))?;
        let (svh, _) = self.f16s(&format!("{prefix}.svh"))?;
        let cb = match (self.contains(&format!("{prefix}.mcg")), self.contains(&format!("{prefix}.mul1"))) {
            (true, false) => Codebook::Mcg,
            (false, true) => Codebook::Mul1,
            (false, false) => Codebook::Plain,
            _ => bail!("{prefix}: both mcg and mul1 markers"),
        };
        Linear::new(trellis, [shape[0], shape[1], shape[2]], suh, svh, cb)
    }
}

/// View tensor bytes as `T` (u16 / f16 / bf16 / f32: any bit pattern is valid). Borrowed when the data is aligned;
/// copied when it isn't (safetensors headers of odd length leave every tensor misaligned in the mmap).
fn cast<T: Copy>(bytes: &[u8]) -> Cow<'_, [T]> {
    let size = std::mem::size_of::<T>();
    assert!(bytes.len() % size == 0, "tensor length not a multiple of {size}");
    let n = bytes.len() / size;
    if bytes.as_ptr() as usize % std::mem::align_of::<T>() == 0 {
        // SAFETY: length and alignment checked; the element types used accept any bit pattern.
        Cow::Borrowed(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, n) })
    } else {
        let mut v = Vec::<T>::with_capacity(n);
        // SAFETY: copying n * size bytes into a buffer of capacity n of a plain-data type.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr() as *mut u8, bytes.len());
            v.set_len(n);
        }
        Cow::Owned(v)
    }
}
