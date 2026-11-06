//! Checkpoint access: a directory of safetensors shards (optionally with `model.safetensors.index.json`),
//! memory-mapped, with typed views of plain and EXL3 tensors.

use anyhow::{anyhow, bail, ensure, Context, Result};
use bespoke_exl3::{Codebook, Linear};
use half::f16;
use memmap2::Mmap;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub struct Checkpoint {
    pub root: PathBuf,
    shards: Vec<(PathBuf, Mmap)>,
    /// tensor name -> shard index
    index: HashMap<String, usize>,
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
            let (_, meta) = SafeTensors::read_metadata(&map).with_context(|| format!("{}", path.display()))?;
            for name in meta.tensors().keys() {
                index.insert(name.clone(), i);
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
        let &i = self.index.get(name).ok_or_else(|| anyhow!("tensor {name} not found"))?;
        let st = SafeTensors::deserialize(&self.shards[i].1)?;
        // Re-borrow the view against the mmap's lifetime.
        let v = st.tensor(name)?;
        let (dtype, shape, data) = (v.dtype(), v.shape().to_vec(), v.data());
        // SAFETY: `data` points into self.shards[i].1, which lives as long as self.
        let data: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr(), data.len()) };
        Ok(TensorView::new(dtype, shape, data)?)
    }

    pub fn f16s(&self, name: &str) -> Result<(&[f16], Vec<usize>)> {
        let t = self.tensor(name)?;
        ensure!(t.dtype() == Dtype::F16, "{name}: {:?}, want F16", t.dtype());
        Ok((cast(t.data()), t.shape().to_vec()))
    }

    pub fn u16s(&self, name: &str) -> Result<(&[u16], Vec<usize>)> {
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

fn cast<T>(bytes: &[u8]) -> &[T] {
    let size = std::mem::size_of::<T>();
    assert!(bytes.len() % size == 0 && bytes.as_ptr() as usize % std::mem::align_of::<T>() == 0, "misaligned tensor data");
    // SAFETY: length and alignment checked; u16 / f16 accept any bit pattern.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, bytes.len() / size) }
}
