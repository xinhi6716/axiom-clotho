//! A signed-current baseline for two training geometry anchors.
//!
//! Linear in log diameter, **not** in log current: a zero or a polarity
//! reversal at a knot is admissible. This comparator makes no prediction
//! outside the two measured diameters. No floor, clamp, or fill is applied.

/// Natural log of a positive ratio with strictly ordered operands. Around
/// equality the relative increment retains information lost by log subtraction;
/// when the ratio exceeds the float range, the separate logs are well separated.
fn log_gap(hi: f64, lo: f64) -> f64 {
    let relative = (hi - lo) / lo;
    if relative.is_finite() {
        relative.ln_1p()
    } else {
        hi.ln() - lo.ln()
    }
}

/// Interpolate one pair of signed summary currents at the same acquisition
/// knot. Both anchor currents must be finite, and all three diameters must be
/// positive finite values in the same units. Supply anchors in strict order.
///
/// A valid query outside the bracket returns `Ok(None)`, not a zero current.
/// At an anchor the original current is returned bit for bit. At an interior
/// diameter the result approximates
/// `I0 + (I1-I0) * log(D/D0)/log(D1/D0)`, with no extrapolation.
pub fn predict_log_affine(
    low_d: f64,
    low_i: f64,
    high_d: f64,
    high_i: f64,
    target_d: f64,
) -> Result<Option<f64>, String> {
    if ![low_d, high_d, target_d].iter().all(|&d| d.is_finite() && d > 0.0)
        || low_d >= high_d
        || !low_i.is_finite()
        || !high_i.is_finite()
    {
        return Err("Expected finite signed currents and ordered positive finite diameter anchors with a positive finite query".into());
    }
    if target_d < low_d || target_d > high_d {
        return Ok(None);
    }
    if target_d == low_d {
        return Ok(Some(low_i));
    }
    if target_d == high_d {
        return Ok(Some(high_i));
    }
    if low_i == high_i {
        return Ok(Some(low_i));
    }

    let left = log_gap(target_d, low_d);
    let right = log_gap(high_d, target_d);
    // Work from the nearer anchor. Computing its much smaller complementary
    // weight from the local log gap avoids rounding it away as 1 - 1.
    let (mut near, mut far, ratio) = if left <= right {
        (low_i, high_i, left / right)
    } else {
        (high_i, low_i, right / left)
    };

    // Keep intermediate products/subtractions out of the subnormal region
    // when both currents are very small, then round once on rescaling.
    const UPSCALE: f64 = 18_446_744_073_709_551_616.0; // 2^64
    let scale = if near.abs().max(far.abs()) < f64::MIN_POSITIVE * UPSCALE {
        UPSCALE
    } else {
        1.0
    };
    near *= scale;
    far *= scale;
    let sum_weights = 1.0 + ratio;
    let value = if near.is_sign_negative() == far.is_sign_negative() {
        // Same sign: the signed difference cannot overflow. The displacement
        // has weight <= 1/2, so unequal currents near an endpoint remain stable.
        let far_weight = ratio / sum_weights;
        (far - near).mul_add(far_weight, near)
    } else {
        // Opposite signs: far-near could overflow. The fused numerator
        // performs subtraction across zero without first rounding ratio*far.
        far.mul_add(ratio, near) / sum_weights
    };
    let current = value / scale;
    if !current.is_finite() || current < low_i.min(high_i) || current > low_i.max(high_i) {
        return Err("Unrepresentable signed log-diameter interpolation".into());
    }
    Ok(Some(current))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(d0: f64, i0: f64, d1: f64, i1: f64, d: f64) -> f64 {
        predict_log_affine(d0, i0, d1, i1, d).unwrap().unwrap()
    }

    #[test]
    fn signed_log_affine_accepts_zeros_and_recovers_polarity_change() {
        // D=1,2,4,8,16 are equally spaced in log diameter, not diameter.
        for (d, expected) in [(1., 2.), (2., 1.), (4., 0.), (8., -1.), (16., -2.)] {
            assert!((at(1., 2., 16., -2., d) - expected).abs() < 1e-15);
        }
        assert_eq!(at(25., 0., 100., 4e-12, 50.), 2e-12);
        assert_eq!(at(25., -8., 100., -2., 50.), -5.);
    }

    #[test]
    fn returns_anchor_bits_and_never_extrapolates() {
        let d0: f64 = 1.0;
        let d1 = f64::from_bits(d0.to_bits() + 1);
        assert_eq!(at(d0, -0.0, d1, 0.0, d0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(at(d0, -0.0, d1, 0.0, d1).to_bits(), 0.0_f64.to_bits());
        assert_eq!(predict_log_affine(d0, 1., d1, -1., 0.5).unwrap(), None);
        assert_eq!(predict_log_affine(d0, 1., d1, -1., 2.).unwrap(), None);
    }

    #[test]
    fn nearby_large_diameters_do_not_collapse_in_log_space() {
        let d1 = f64::MAX;
        let d = f64::from_bits(d1.to_bits() - 1);
        let d0 = f64::from_bits(d1.to_bits() - 2);
        assert_eq!(d1.ln(), d0.ln()); // naive log subtraction would divide by zero
        assert!((at(d0, 4., d1, 8., d) - 6.).abs() <= 1e-14);
    }

    #[test]
    fn opposite_extremes_do_not_overflow_and_small_equal_weights_survive() {
        assert_eq!(at(1., -f64::MAX, 4., f64::MAX, 2.), 0.);
        let tiny = f64::from_bits(1);
        assert_eq!(at(1., -tiny, 4., 3. * tiny, 2.), tiny);
        assert_eq!(at(1., tiny, 4., 3. * tiny, 2.), 2. * tiny);
        assert_eq!(at(1., f64::MAX, 4., f64::MAX, 2.), f64::MAX);
    }

    #[test]
    fn spanning_entire_float_range_retains_near_endpoint_influence() {
        let d0 = f64::from_bits(1);
        let d1 = f64::MAX;
        let query = f64::from_bits(d1.to_bits() - 1);
        // Global target weight rounds to one: the residual is still nonzero.
        let value = at(d0, 1., d1, 0., query);
        assert!(value > 7.0e-20 && value < 8.0e-20, "{value:e}");
        let other = at(d0, -1., d1, 1., 1.);
        assert!(other > 0. && other < 0.1);
    }

    #[test]
    fn rejects_invalid_inputs_instead_of_treating_them_as_missing_support() {
        for args in [
            [0., 1., 2., 3., 1.],
            [1., 1., 1., 3., 1.],
            [2., 1., 1., 3., 3.],
            [1., f64::NAN, 2., 3., 8.],
            [1., 2., 2., f64::INFINITY, 1.],
            [1., 2., 2., 3., -0.],
            [1., 2., 2., 3., f64::INFINITY],
            [1., 2., f64::INFINITY, 3., 1.5],
        ] {
            assert!(predict_log_affine(args[0], args[1], args[2], args[3], args[4]).is_err());
        }
    }
}
