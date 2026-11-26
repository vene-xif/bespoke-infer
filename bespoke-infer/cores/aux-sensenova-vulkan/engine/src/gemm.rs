//! Prefill GEMM: `Y[tokens][rows] = W[rows][cols] · X[tokens][cols]` with W in its original GGUF bytes.
//!
//! Port of `aux-inkling2-vulkan/engine/shaders/gemm2.comp` (dense path) to our buffers/push constants;
//! IQ4_XS uses our mmv6 decode (including the LDS-staged 16-value codebook). See `shaders/gemm2.comp`
//! for the activation layout and the `acc += a * b` inner loop. One tile config for all five formats;
//! P9 owns tuning.

use crate::gpu::{self, Arena, Gpu, Pipe, Place, Push, Rec, Slice};
use crate::matvec::{self, TensorRef};
use anyhow::Result;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

/// TM = RM * TX; TN = RN * (256 / TX). Matches the shader's specialization constants.
const ROWS_PER_WG: usize = 8 * 16;
const TOKENS_PER_WG: usize = 8 * (256 / 16);

pub struct Gemm<'a> {
    g: &'a Gpu,
    pipes: RefCell<HashMap<(u32, usize), Arc<Pipe>>>,
    /// Device codebook; the arena keeps its backing allocation alive.
    tabs: Slice,
    _tabs_arena: Arena,
}

impl<'a> Gemm<'a> {
    pub fn new(g: &'a Gpu) -> Result<Gemm<'a>> {
        let words = crate::tables::words();
        let mut tabs_arena = Arena::new(Place::Device, 0);
        let tabs = tabs_arena.alloc(g, words.len() * 4)?;
        tabs.write(0, &words);
        Ok(Gemm { g, pipes: RefCell::new(HashMap::new()), tabs, _tabs_arena: tabs_arena })
    }

    fn pipe(&self, w: &TensorRef) -> Result<Arc<Pipe>> {
        let key = (matvec::fmt(w.ty), w.cols);
        if let Some(p) = self.pipes.borrow().get(&key) {
            return Ok(p.clone());
        }
        check_tensor(w);
        let p = self.g.pipe("gemm2", &gpu::gemm_spec(key.0))?;
        self.pipes.borrow_mut().insert(key, p.clone());
        Ok(p)
    }

    /// Append one GEMM dispatch. `x` and `y` are device addresses of contiguous f32 buffers laid out
    /// `[T][cols]` and `[T][rows]` respectively; `t` is the number of tokens (1..chunk, tails handled).
    pub fn record(&self, rec: &mut Rec, w: &TensorRef, x: u64, y: u64, t: usize) -> Result<()> {
        check_tensor(w);
        assert!(t > 0, "gemm: T must be positive");
        let p = self.pipe(w)?;
        let push = Push::new()
            .p(w.addr)
            .p(x)
            .p(y)
            .p(self.tabs.addr)
            .u(w.row_bytes as u32)
            .u(w.cols as u32)
            .u(w.rows as u32)
            .u(t as u32)
            .u(w.cols as u32) // ldx
            .u(w.rows as u32); // ldy
        rec.dispatch(
            self.g,
            &p,
            &push,
            (w.rows.div_ceil(ROWS_PER_WG) as u32, t.div_ceil(TOKENS_PER_WG) as u32, 1),
        );
        Ok(())
    }
}

fn check_tensor(w: &TensorRef) {
    assert!(w.cols % 256 == 0, "gemm needs K a multiple of 256, got {}", w.cols);
    let (values, bytes) = match w.ty {
        bespoke_sdk_weights::gguf::GgmlType::Q8_0 => (32, 34),
        bespoke_sdk_weights::gguf::GgmlType::Q4_K => (256, 144),
        bespoke_sdk_weights::gguf::GgmlType::Q5_K => (256, 176),
        bespoke_sdk_weights::gguf::GgmlType::Q6_K => (256, 210),
        bespoke_sdk_weights::gguf::GgmlType::IQ4_XS => (256, 136),
        _ => panic!("gemm: unsupported tensor type {:?}", w.ty),
    };
    assert_eq!(
        w.row_bytes * values,
        w.cols * bytes,
        "unexpected row byte count {} for {:?} with {} cols",
        w.row_bytes,
        w.ty,
        w.cols
    );
}
