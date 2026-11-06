//! Numerical oracle for Bespoke-Infer (DESIGN §5.1).
//!
//! Scores candidate logits against reference logits over a fixed token corpus. The definitions follow the
//! published Flash-Next reference set's `compare.py` exactly: KL(softmax(reference) || softmax(candidate)) at
//! temperature 1, over the valid vocabulary only, with f64 normalization and accumulation from raw f32 logits.
//! On top of that it reports EAR (expected acceptance rate, sum of min(p, q)) and the next-token NLL of both sides.

pub mod metrics;
pub mod refset;
pub mod stats;

pub use metrics::{score_case, CaseScore, RowScore};
pub use refset::{InputCase, Inputs, LogitSet, RefCase, Vocab};
pub use stats::Summary;
