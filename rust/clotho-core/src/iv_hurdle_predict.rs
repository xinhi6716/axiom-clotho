//! Predict the mass at the first acquired sample separately from the later
//! categorical endpoint distribution. The final class is no acquired hit.
//! Geometry is a predictive covariate, not an inferred switching mechanism.
use crate::iv_hurdle_anchors::{validate_anchors, HurdleAnchor};
use crate::iv_hurdle_kernel::anchor_weights;

#[derive(Debug, Clone, PartialEq)]
pub struct HurdleForecast {
    pub pmf: Vec<f64>,
    pub outside_support: bool,
    pub tail_fallback: bool,
}

fn mixture(anchors: &[HurdleAnchor], weights: &[f64], bins: usize) -> Vec<f64> {
    let mut out = vec![0.; bins];
    let mut compensation = vec![0.; bins];
    for (anchor, &weight) in anchors.iter().zip(weights) {
        for (j, &m) in anchor.masses.iter().enumerate() {
            let y = m * weight - compensation[j];
            let t = out[j] + y;
            compensation[j] = (t - out[j]) - y;
            out[j] = t;
        }
    }
    out
}

/// `None` means pooled (constant multiplier); `Some` is a localized Gaussian.
/// If the tail kernel retains no noninitial mass, use the pooled noninitial
/// conditional rather than turning a lack of neighborhood evidence into a
/// certain initial hit. No tail probabilities are required for a certain
/// initial hit. If rounding nevertheless yields positive inactive gate mass
/// without pooled tail evidence, use a uniform conditional as a defensive
/// fallback, flagged in the result.
pub fn predict_hurdle(
    anchors: &[HurdleAnchor],
    x: f64,
    gate_bw: Option<f64>,
    tail_bw: Option<f64>,
) -> Result<HurdleForecast, String> {
    let bins = validate_anchors(anchors)?;
    let xs: Vec<_> = anchors.iter().map(|a| a.x).collect();
    let gate = mixture(anchors, &anchor_weights(&xs, x, gate_bw)?, bins);
    let gate_tail: f64 = gate[1..].iter().sum();
    let gate_total = gate[0] + gate_tail;
    if !gate_total.is_finite() || gate_total <= 0. {
        return Err("No representable evidence for the hurdle gate".into());
    }
    // The sum of inactive masses retains precision even when p0 rounds to one.
    let inactive = gate_tail / gate_total;
    let (mut pmf, mut tail_fallback) = (vec![0.; bins], false);
    pmf[0] = gate[0] / gate_total;
    let tail_weights = anchor_weights(&xs, x, tail_bw)?;
    if gate_bw == tail_bw {
        // When both heads use the same kernel, the factorization is exactly
        // the corresponding single joint kernel. Avoid a second rounding.
        for j in 1..bins {
            pmf[j] = gate[j] / gate_total;
        }
    } else if inactive > 0. {
        let mut tail = mixture(anchors, &tail_weights, bins);
        let mut tail_total: f64 = tail[1..].iter().sum();
        if tail_total == 0. {
            tail_fallback = true;
            tail = mixture(anchors, &vec![1.; anchors.len()], bins);
            tail_total = tail[1..].iter().sum();
        }
        for j in 1..bins {
            pmf[j] = inactive * if tail_total > 0. {
                tail[j] / tail_total
            } else {
                1. / (bins - 1) as f64
            };
        }
    }
    Ok(HurdleForecast {
        pmf,
        outside_support: x < xs[0] || x > xs[xs.len() - 1],
        tail_fallback,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anchors() -> Vec<HurdleAnchor> {
        vec![
            HurdleAnchor { x: 0., masses: vec![0.1, 0.3, 0.1] },
            HurdleAnchor { x: 1., masses: vec![0.4, 0., 0.1] },
        ]
    }

    #[test]
    fn pooled_and_matched_heads_equal_direct_joint() {
        let a = anchors();
        assert_eq!(predict_hurdle(&a, 0., None, None).unwrap().pmf, [0.5, 0.3, 0.2]);
        let m = predict_hurdle(&a, 0.25, Some(0.3), Some(0.3)).unwrap();
        let w = anchor_weights(&[0., 1.], 0.25, Some(0.3)).unwrap();
        let joint = mixture(&a, &w, 3);
        let sum = joint[0] + joint[1..].iter().sum::<f64>();
        assert_eq!(m.pmf, joint.iter().map(|j| j / sum).collect::<Vec<_>>());
        assert!(!m.outside_support && !m.tail_fallback);
    }

    #[test]
    fn local_gate_and_local_tail_have_separate_effects() {
        let a = anchors();
        let g = predict_hurdle(&a, -0.25, Some(1e-6), None).unwrap();
        let t = predict_hurdle(&a, -0.25, None, Some(1e-6)).unwrap();
        assert!(g.outside_support && t.outside_support);
        for (f, expected) in [(g, [0.2, 0.48, 0.32]), (t, [0.5, 0.375, 0.125])] {
            assert!(!f.tail_fallback);
            for (&p, q) in f.pmf.iter().zip(expected) {
                assert!((p - q).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn localized_missing_tail_falls_back_only_if_needed() {
        let a = vec![
            HurdleAnchor { x: 0., masses: vec![0.5, 0., 0.] },
            HurdleAnchor { x: 1., masses: vec![0., 0.25, 0.25] },
        ];
        let f = predict_hurdle(&a, 0., None, Some(1e-6)).unwrap();
        assert_eq!(f.pmf, [0.5, 0.25, 0.25]);
        assert!(f.tail_fallback);
        let g = predict_hurdle(&a, 0., Some(1e-6), None).unwrap();
        assert_eq!(g.pmf, [1., 0., 0.]);
        assert!(!g.tail_fallback);
        assert!(predict_hurdle(&a, 0., Some(1e-6), Some(f64::NAN)).is_err());
    }
}
