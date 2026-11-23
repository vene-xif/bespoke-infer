//! GGUF reading (WORKPLAN G.1): header, metadata, tensor infos across split files, memory-mapped tensor bytes and
//! per-expert slices of stacked expert tensors. Format: GGUF v3 (little endian); ggml is the format reference.
//! Dequantization lives with the cores (their kernels) and in `gguf_dequant` (CPU reference).

use anyhow::{anyhow, bail, ensure, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// ggml tensor types used by the quants we load (ids from the GGUF spec; ggml names kept for grep-ability).
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q8_0,
    Q2_0,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ4_NL,
    IQ4_XS,
    /// NVIDIA FP4: 64-value blocks, four UE4M3 sub-block scales then 32 bytes of E2M1 nibbles.
    NVFP4,
    I32,
    /// A type this reader doesn't know (its tensors can't be read; the rest of the file still opens).
    Other(u32),
}

impl GgmlType {
    pub fn from_id(id: u32) -> Result<GgmlType> {
        use GgmlType::*;
        Ok(match id {
            0 => F32,
            1 => F16,
            8 => Q8_0,
            42 => Q2_0,
            11 => Q3_K,
            12 => Q4_K,
            13 => Q5_K,
            14 => Q6_K,
            16 => IQ2_XXS,
            17 => IQ2_XS,
            18 => IQ3_XXS,
            20 => IQ4_NL,
            21 => IQ3_S,
            22 => IQ2_S,
            23 => IQ4_XS,
            26 => I32,
            30 => BF16,
            40 => NVFP4,
            _ => Other(id),
        })
    }

    /// (elements per block, bytes per block).
    pub fn block(self) -> (usize, usize) {
        use GgmlType::*;
        match self {
            F32 | I32 => (1, 4),
            F16 | BF16 => (1, 2),
            Q8_0 => (32, 34),
            Q2_0 => (64, 18),
            Q3_K => (256, 110),
            Q4_K => (256, 144),
            Q5_K => (256, 176),
            Q6_K => (256, 210),
            IQ2_XXS => (256, 66),
            IQ2_XS => (256, 74),
            IQ2_S => (256, 82),
            IQ3_XXS => (256, 98),
            IQ3_S => (256, 110),
            IQ4_NL => (32, 18),
            IQ4_XS => (256, 136),
            NVFP4 => (64, 36),
            Other(_) => (1, 0),
        }
    }

    /// Bytes of `n` elements (n a multiple of the block size).
    pub fn bytes(self, n: usize) -> usize {
        let (be, bb) = self.block();
        n / be * bb
    }
}

/// A metadata value (arrays keep only their length and, for small scalar arrays, the values).
#[derive(Clone, Debug, PartialEq)]
pub enum Meta {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Meta>),
}

impl Meta {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Meta::U64(v) => Some(v),
            Meta::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Meta::F64(v) => Some(v),
            Meta::U64(v) => Some(v as f64),
            Meta::I64(v) => Some(v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Meta::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dims[0] is the contiguous (input) dimension, dims[1] the rows, dims[2] the expert index.
    pub dims: Vec<usize>,
    pub ty: GgmlType,
    pub shard: usize,
    /// Absolute byte offset in its shard.
    pub offset: usize,
    pub nbytes: usize,
}

impl TensorInfo {
    pub fn elements(&self) -> usize {
        self.dims.iter().product()
    }
    /// Bytes of one row (dims[0] elements).
    pub fn row_bytes(&self) -> usize {
        self.ty.bytes(self.dims[0])
    }
}

pub struct Gguf {
    pub paths: Vec<PathBuf>,
    maps: Vec<Mmap>,
    pub meta: HashMap<String, Meta>,
    pub tensors: HashMap<String, TensorInfo>,
}

struct Rd<'a> {
    b: &'a [u8],
    o: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.o + n <= self.b.len(), "GGUF header truncated at {}", self.o);
        let s = &self.b[self.o..self.o + n];
        self.o += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, t: u32) -> Result<Meta> {
        Ok(match t {
            0 => Meta::U64(self.take(1)?[0] as u64),
            1 => Meta::I64(self.take(1)?[0] as i8 as i64),
            2 => Meta::U64(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Meta::I64(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Meta::U64(self.u32()? as u64),
            5 => Meta::I64(self.u32()? as i32 as i64),
            6 => Meta::F64(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64),
            7 => Meta::Bool(self.take(1)?[0] != 0),
            8 => Meta::Str(self.str()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Meta::Arr(v)
            }
            10 => Meta::U64(self.u64()?),
            11 => Meta::I64(self.u64()? as i64),
            12 => Meta::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            _ => bail!("GGUF metadata type {t}"),
        })
    }
}

impl Gguf {
    /// Open GGUF files: one path, a directory (every `*.gguf` in it, sorted), or explicit split paths.
    pub fn open(paths: &[PathBuf]) -> Result<Gguf> {
        let mut files = vec![];
        for p in paths {
            if p.is_dir() {
                let mut v: Vec<PathBuf> = std::fs::read_dir(p)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|x| x.extension().is_some_and(|e| e == "gguf"))
                    .collect();
                v.sort();
                files.extend(v);
            } else {
                files.push(p.clone());
            }
        }
        ensure!(!files.is_empty(), "no GGUF files in {paths:?}");
        let mut g = Gguf { paths: files.clone(), maps: vec![], meta: HashMap::new(), tensors: HashMap::new() };
        for (si, path) in files.iter().enumerate() {
            let f = File::open(path).with_context(|| format!("{}", path.display()))?;
            // SAFETY: model files are read-only inputs, not modified while mapped.
            let m = unsafe { Mmap::map(&f)? };
            let (meta, infos) = parse(&m, si).with_context(|| format!("{}", path.display()))?;
            for (k, v) in meta {
                g.meta.entry(k).or_insert(v);
            }
            for t in infos {
                ensure!(t.offset + t.nbytes <= m.len(), "{}: tensor {} past the end of the file", path.display(), t.name);
                if g.tensors.insert(t.name.clone(), t).is_some() {
                    bail!("tensor defined twice across splits");
                }
            }
            g.maps.push(m);
        }
        Ok(g)
    }

    pub fn open_path(p: &Path) -> Result<Gguf> {
        Gguf::open(&[p.to_path_buf()])
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).ok_or_else(|| anyhow!("GGUF tensor {name} not found"))
    }

    /// The raw (quantized) bytes of a tensor.
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.info(name)?;
        ensure!(!matches!(t.ty, GgmlType::Other(_)), "{name}: unsupported ggml type {:?}", t.ty);
        Ok(&self.maps[t.shard][t.offset..t.offset + t.nbytes])
    }

    /// Expert `e` of a stacked expert tensor ([in, out, n_experts]): its `out` rows, contiguous.
    pub fn expert_bytes(&self, name: &str, e: usize) -> Result<&[u8]> {
        let t = self.info(name)?;
        ensure!(!matches!(t.ty, GgmlType::Other(_)), "{name}: unsupported ggml type {:?}", t.ty);
        ensure!(t.dims.len() == 3 && e < t.dims[2], "{name}: not a stacked expert tensor or expert {e} out of range");
        let per = t.row_bytes() * t.dims[1];
        let o = t.offset + e * per;
        Ok(&self.maps[t.shard][o..o + per])
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta.get(key).and_then(Meta::as_u64)
    }
    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.meta.get(key).and_then(Meta::as_f64)
    }
    pub fn arch(&self) -> Option<&str> {
        self.meta.get("general.architecture").and_then(Meta::as_str)
    }
}

fn parse(b: &[u8], shard: usize) -> Result<(Vec<(String, Meta)>, Vec<TensorInfo>)> {
    let mut r = Rd { b, o: 0 };
    ensure!(r.take(4)? == b"GGUF", "not a GGUF file");
    let ver = r.u32()?;
    ensure!(ver == 3, "GGUF version {ver} (want 3)");
    let nt = r.u64()? as usize;
    let nkv = r.u64()? as usize;
    let mut meta = Vec::with_capacity(nkv);
    for _ in 0..nkv {
        let k = r.str()?;
        let t = r.u32()?;
        meta.push((k, r.value(t)?));
    }
    let align = meta.iter().find(|(k, _)| k == "general.alignment").and_then(|(_, v)| v.as_u64()).unwrap_or(32) as usize;
    let mut raw = Vec::with_capacity(nt);
    for _ in 0..nt {
        let name = r.str()?;
        let nd = r.u32()? as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(r.u64()? as usize);
        }
        let ty = GgmlType::from_id(r.u32()?).with_context(|| format!("tensor {name}"))?;
        let off = r.u64()? as usize;
        raw.push((name, dims, ty, off));
    }
    let data = r.o.div_ceil(align) * align;
    let infos = raw
        .into_iter()
        .map(|(name, dims, ty, off)| {
            let n: usize = dims.iter().product();
            let (be, _) = ty.block();
            ensure!(dims[0] % be == 0, "tensor {name}: row of {} not a multiple of {be}", dims[0]);
            Ok(TensorInfo { name, nbytes: ty.bytes(n), dims, ty, shard, offset: data + off })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((meta, infos))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &mut Vec<u8>, x: &str) {
        v.extend((x.len() as u64).to_le_bytes());
        v.extend(x.as_bytes());
    }

    /// A two-tensor GGUF: a Q8_0 [64, 3] matrix and a stacked IQ4_NL [32, 2, 4] expert tensor.
    fn synthetic() -> Vec<u8> {
        let mut v = b"GGUF".to_vec();
        v.extend(3u32.to_le_bytes());
        v.extend(2u64.to_le_bytes());
        v.extend(2u64.to_le_bytes());
        s(&mut v, "general.architecture");
        v.extend(8u32.to_le_bytes());
        s(&mut v, "qwen4exp");
        s(&mut v, "qwen4exp.block_count");
        v.extend(4u32.to_le_bytes());
        v.extend(48u32.to_le_bytes());
        let q8 = GgmlType::Q8_0.bytes(64 * 3);
        s(&mut v, "a.weight");
        v.extend(2u32.to_le_bytes());
        v.extend(64u64.to_le_bytes());
        v.extend(3u64.to_le_bytes());
        v.extend(8u32.to_le_bytes());
        v.extend(0u64.to_le_bytes());
        s(&mut v, "blk.0.ffn_down_exps.weight");
        v.extend(3u32.to_le_bytes());
        v.extend(32u64.to_le_bytes());
        v.extend(2u64.to_le_bytes());
        v.extend(4u64.to_le_bytes());
        v.extend(20u32.to_le_bytes());
        let off2 = q8.div_ceil(32) * 32;
        v.extend((off2 as u64).to_le_bytes());
        while v.len() % 32 != 0 {
            v.push(0);
        }
        let base = v.len();
        v.resize(base + q8, 0xAA);
        v.resize(base + off2, 0);
        for e in 0..4u8 {
            v.extend(std::iter::repeat_n(e, 2 * 18));
        }
        v
    }

    #[test]
    fn parses_header_tensors_and_expert_slices() {
        let dir = std::env::temp_dir().join(format!("bespoke-gguf-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.gguf");
        std::fs::write(&p, synthetic()).unwrap();
        let g = Gguf::open_path(&p).unwrap();
        assert_eq!(g.arch(), Some("qwen4exp"));
        assert_eq!(g.meta_u64("qwen4exp.block_count"), Some(48));
        let a = g.info("a.weight").unwrap();
        assert_eq!((a.ty, a.dims.clone(), a.nbytes), (GgmlType::Q8_0, vec![64, 3], 34 * 2 * 3));
        assert!(g.bytes("a.weight").unwrap().iter().all(|&x| x == 0xAA));
        for e in 0..4 {
            let b = g.expert_bytes("blk.0.ffn_down_exps.weight", e).unwrap();
            assert_eq!(b.len(), 2 * 18);
            assert!(b.iter().all(|&x| x == e as u8));
        }
        assert!(g.expert_bytes("blk.0.ffn_down_exps.weight", 4).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
