use serde::Serialize;

/// Distribution summary of per-position values, matching numpy's default (linear) quantiles.
#[derive(Clone, Debug, Serialize)]
pub struct Summary {
    pub count: usize,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl Summary {
    pub fn of(values: &[f64]) -> Summary {
        assert!(!values.is_empty(), "summary of an empty set");
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).expect("non-finite value in summary"));
        // Summed in input order, as numpy's pairwise sum would differ only in the last bits.
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        Summary {
            count: values.len(),
            mean,
            median: quantile(&sorted, 0.5),
            p95: quantile(&sorted, 0.95),
            p99: quantile(&sorted, 0.99),
            max: *sorted.last().unwrap(),
        }
    }
}

/// numpy.quantile with the default "linear" method on already sorted data.
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_match_numpy() {
        // numpy.quantile([1,2,3,4,10], [.5,.95,.99]) == [3.0, 8.8, 9.76]
        let s = Summary::of(&[4.0, 1.0, 10.0, 3.0, 2.0]);
        assert_eq!(s.median, 3.0);
        assert!((s.p95 - 8.8).abs() < 1e-12);
        assert!((s.p99 - 9.76).abs() < 1e-12);
        assert_eq!(s.max, 10.0);
        assert!((s.mean - 4.0).abs() < 1e-12);
    }
}
