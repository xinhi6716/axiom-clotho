//! Density factors for fitted Hurdle anchor masses, not probabilities by themselves.
//!
//! Nearest-anchor scaling avoids all weights underflowing at remote queries.
//! A nearest anchor can have exclusively initial events, however. If every
//! farther anchor underflows, the tail conditional law has no local evidence;
//! an integrator may fall back to its global conditional tail.
use std::cmp::Ordering;

const MAX_GEOMETRY: f64 = 1e6;
const MIN_BANDWIDTH: f64 = 1e-6;
const MAX_BANDWIDTH: f64 = 1e6;
const MAX_ANCHORS: usize = 4096;

fn valid_geometry(x: f64) -> bool {
    x.is_finite() && x.abs() <= MAX_GEOMETRY
}

// Error-free difference of two bounded binary64 coordinates (a >= b).
// Returning the correction distinguishes rounded distance ties from true
// ties even when a query is much farther away than the anchor separation.
fn distance(x: f64, y: f64) -> (f64, f64) {
    let (a, b) = if x >= y { (x, y) } else { (y, x) };
    let hi = a - b;
    let b_virtual = a - hi;
    let a_virtual = hi + b_virtual;
    let lo = (a - a_virtual) + (b_virtual - b);
    (hi, lo)
}

fn distance_order(a: (f64, f64), b: (f64, f64)) -> Ordering {
    // All operands are finite; numeric comparisons intentionally equate ±0.
    a.0.partial_cmp(&b.0)
        .unwrap()
        .then_with(|| a.1.partial_cmp(&b.1).unwrap())
}

/// Evaluate nonnegative geometry multipliers, with the nearest anchor(s) at 1.
/// With no bandwidth every anchor gets 1. Multiplying by each anchor's
/// learned group mass and normalizing is the caller's responsibility.
pub fn anchor_weights(
    xs: &[f64],
    query: f64,
    bandwidth: Option<f64>,
) -> Result<Vec<f64>, String> {
    if xs.is_empty()
        || xs.len() > MAX_ANCHORS
        || !valid_geometry(query)
        || xs.iter().any(|&x| !valid_geometry(x))
        || xs.windows(2).any(|w| w[0] >= w[1])
    {
        return Err("Expected bounded finite query and strictly ordered geometry anchors".into());
    }
    let Some(h) = bandwidth else {
        return Ok(vec![1.0; xs.len()]);
    };
    if !(MIN_BANDWIDTH..=MAX_BANDWIDTH).contains(&h) {
        return Err("Geometry bandwidth outside [0.000001, 1000000]".into());
    }
    let distances: Vec<_> = xs.iter().map(|&x| distance(x, query)).collect();
    let nearest = *distances
        .iter()
        .min_by(|a, b| distance_order(**a, **b))
        .expect("nonempty anchor roster");
    let out = distances
        .into_iter()
        .map(|d| {
            if distance_order(d, nearest) == Ordering::Equal {
                1.0
            } else {
                // d² - nearest² = (d-nearest)(d+nearest). The bounded
                // coordinates and bandwidth guarantee a finite exponent.
                let delta = ((d.0 - nearest.0) + (d.1 - nearest.1)).max(0.0);
                let scaled_sum = (d.0 + nearest.0) / h;
                let penalty = (delta / h) * (0.5 * scaled_sum);
                (-penalty).exp()
            }
        })
        .collect();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equidistant_and_unnormalized() {
        let weights = anchor_weights(&[-3.0, -1.0, 1.0, 2.0], 0.0, Some(1.0)).unwrap();
        assert_eq!(weights, [(-4.0_f64).exp(), 1.0, 1.0, (-1.5_f64).exp()]);
        assert_eq!(anchor_weights(&[-1.0, 1.0], 1e6, None).unwrap(), [1.0, 1.0]);
    }

    #[test]
    fn remote_query_keeps_small_separation_and_nearest_weight() {
        let x = [-1e-13, 0.0, 1e-13];
        let w = anchor_weights(&x, 1e6, Some(1e-6)).unwrap();
        assert_eq!(w, [0.0, 0.0, 1.0]);
        let w = anchor_weights(&x, -1e6, Some(1e-6)).unwrap();
        assert_eq!(w, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn matches_direct_definition_away_from_cancellation() {
        let xs = [-5.0, -1.0, 0.0, 2.0, 8.0];
        for j in -20..=20 {
            let q = j as f64 * 0.125;
            for h in [0.25, 1.0, 2.0] {
                let dmin = xs.iter().map(|&x| (x-q).abs()).fold(f64::INFINITY, f64::min);
                for (&x, w) in xs.iter().zip(anchor_weights(&xs, q, Some(h)).unwrap()) {
                    let expected = (-((x-q).powi(2) - dmin.powi(2))/(2.0*h*h)).exp();
                    assert!((w - expected).abs() < 2e-15);
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_geometry_and_bandwidth() {
        for xs in [&[][..], &[0.0, -0.0][..], &[1.0, -1.0][..], &[f64::NAN][..], &[1e6+1.0][..]] {
            assert!(anchor_weights(xs, 0.0, None).is_err());
        }
        assert!(anchor_weights(&[0.0], f64::INFINITY, None).is_err());
        for h in [0.0, 1e-7, 1e6+1.0, f64::INFINITY, f64::NAN] {
            assert!(anchor_weights(&[0.0], 0.0, Some(h)).is_err());
        }
    }
}
