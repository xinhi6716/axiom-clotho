//! Numerically outward current enclosures for an asinh-score tube.
//! This is a binary64 transform contract, not interval arithmetic for libm
//! or a claim that the caller's radius has a simultaneous coverage guarantee.

const SIGN: u64 = 1 << 63;

// Map finite IEEE-754 values to increasing unsigned keys. Keep both zeros,
// since one can be the edge of an interval whose inverse underflows.
fn ordered(value: f64) -> u64 {
    let bits = value.to_bits();
    if bits & SIGN != 0 { !bits } else { bits ^ SIGN }
}

fn current_at(key: u64) -> f64 {
    f64::from_bits(if key & SIGN != 0 { key ^ SIGN } else { !key })
}

fn step(value: f64, up: bool) -> f64 {
    if !value.is_finite() {
        return value;
    }
    if value == 0.0 {
        return f64::from_bits(if up { 1 } else { SIGN | 1 });
    }
    let key = ordered(value);
    current_at(if up { key + 1 } else { key - 1 })
}

fn coordinate(value: f64, scale: f64) -> f64 {
    let ratio = value / scale;
    if ratio.is_finite() {
        let z = ratio.asinh();
        if z.is_finite() { return z; }
    }
    // The ratio overflowed, or Rust 1.70's asinh overflowed internally
    // while doubling a finite magnitude >= 2^1023. In both cases
    // asinh(|ratio|) agrees with log(2*|ratio|) to working precision.
    // Decompose the original nonzero operands without overflowing either.
    let (mantissa, exponent) = positive_parts(value.abs());
    let (scale_mantissa, scale_exponent) = positive_parts(scale);
    ((mantissa / scale_mantissa).ln()
        + f64::from(exponent - scale_exponent + 1) * std::f64::consts::LN_2)
        .copysign(value)
}

// Exact decomposition x = m*2^e, with a normal mantissa 1 <= m < 2.
fn positive_parts(value: f64) -> (f64, i32) {
    const FRACTION: u64 = (1 << 52) - 1;
    let bits = value.to_bits();
    let exponent = (bits >> 52) as i32;
    if exponent == 0 {
        let (m, e) = positive_parts(value * ((1_u64 << 54) as f64));
        return (m, e - 54);
    }
    (f64::from_bits((1023_u64 << 52) | (bits & FRACTION)), exponent - 1023)
}

fn validate(current: f64, scale: f64) -> Result<(), String> {
    if !current.is_finite() || !scale.is_finite() || scale <= 0.0 {
        return Err("current must be finite and asinh scale finite and positive".into());
    }
    Ok(())
}

/// Nonconformity score for an observed current at one required knot.
///
/// Take the maximum of matched knot scores for each independent calibration
/// group before estimating a group-simultaneous radius.
pub fn score_current(predicted: f64, observed: f64, scale: f64) -> Result<f64, String> {
    validate(predicted, scale)?;
    validate(observed, scale)?;
    let score = (coordinate(observed, scale) - coordinate(predicted, scale)).abs();
    if score.is_finite() {
        Ok(score)
    } else {
        Err("unrepresentable asinh score".into())
    }
}

// Search only current's finite numeric domain. In contrast to evaluating
// scale*sinh(target), this works even when sinh(target) itself overflows.
fn inverse_outward(target: f64, scale: f64, upper: bool) -> Result<f64, String> {
    let outward = |current| {
        let z = coordinate(current, scale);
        if upper { z >= target } else { z <= target }
    };
    let limit = if upper { f64::MAX } else { -f64::MAX };
    if !target.is_finite() || !outward(limit) {
        return Err("asinh tube endpoint has no verified finite outward current".into());
    }

    let (mut lo, mut hi) = (ordered(-f64::MAX), ordered(f64::MAX));
    while lo < hi {
        let half = (hi - lo) / 2;
        let mid = lo + half + u64::from(!upper && (hi - lo) % 2 != 0);
        match (upper, outward(current_at(mid))) {
            (true, true) => hi = mid,
            (true, false) => lo = mid + 1,
            (false, true) => lo = mid,
            (false, false) => hi = mid - 1,
        }
    }
    let endpoint = current_at(lo);
    if outward(endpoint) {
        Ok(endpoint)
    } else {
        Err("asinh tube endpoint failed outward verification".into())
    }
}

/// Apply an already calibrated nonnegative radius to one finite center.
///
/// A slightly widened score range accounts for binary64's rounded scoring
/// subtraction and endpoint arithmetic. We verify both returned endpoints in
/// that same coordinate. A missing/unrepresentable endpoint is an error, not a
/// smaller interval; the caller decides the required group-level abstention.
pub fn enclose_current(center: f64, scale: f64, radius: f64) -> Result<[f64; 2], String> {
    validate(center, scale)?;
    if !radius.is_finite() || radius < 0.0 {
        return Err("asinh radius must be finite and nonnegative".into());
    }
    let z = coordinate(center, scale);
    // Every exact real subtraction rounding to <= radius is strictly smaller
    // than the next binary64 radius. Expand resulting arithmetic one more ULP
    // in the outward direction.
    let delta = step(radius, true);
    let low = step(z - delta, false);
    let high = step(z + delta, true);
    Ok([
        inverse_outward(low, scale, false)?.min(center),
        inverse_outward(high, scale, true)?.max(center),
    ])
}

/// Signed residual in the same binary64 asinh coordinate used by the
/// simultaneous tube. Positive means the observed current is larger.
pub fn signed_residual(predicted: f64, observed: f64, scale: f64) -> Result<f64, String> {
    validate(predicted, scale)?;
    validate(observed, scale)?;
    let residual = coordinate(observed, scale) - coordinate(predicted, scale);
    if residual.is_finite() {
        Ok(residual)
    } else {
        Err("unrepresentable signed asinh residual".into())
    }
}

fn validate_spread(spread: [f64; 2]) -> Result<(), String> {
    if spread.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err("directional spreads must be finite and positive".into());
    }
    Ok(())
}

/// Divide the residual magnitude by the fitted negative/positive spread.
/// Spreads must be selected without using calibration or target outcomes.
pub fn score_modulated(
    predicted: f64,
    observed: f64,
    scale: f64,
    spread: [f64; 2],
) -> Result<f64, String> {
    validate_spread(spread)?;
    let residual = signed_residual(predicted, observed, scale)?;
    let score = residual.abs() / spread[usize::from(residual >= 0.0)];
    if score.is_finite() {
        Ok(score)
    } else {
        Err("unrepresentable normalized asinh score".into())
    }
}

/// Apply an asymmetric score cutoff in the fitted negative and positive
/// directions. Upward padding covers division, multiplication and the rounded
/// residual subtraction; the inversion uses checked binary64 coordinates.
pub fn enclose_modulated(
    center: f64,
    scale: f64,
    radius: f64,
    spread: [f64; 2],
) -> Result<[f64; 2], String> {
    validate_spread(spread)?;
    if spread == [1.0, 1.0] {
        return enclose_current(center, scale, radius);
    }
    validate(center, scale)?;
    if !radius.is_finite() || radius < 0.0 {
        return Err("asinh radius must be finite and nonnegative".into());
    }
    let z = coordinate(center, scale);
    let above_radius = step(radius, true);
    // Any quotient that rounded to <= radius is strictly below
    // above_radius. Multiplication and subtraction may themselves round
    // down, so widen each product twice (for the product and score residual).
    let pad = |s| step(step(above_radius * s, true), true);
    Ok([
        inverse_outward(step(z - pad(spread[0]), false), scale, false)?.min(center),
        inverse_outward(step(z + pad(spread[1]), true), scale, true)?.max(center),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_score_and_invalid_input() {
        assert_eq!(score_current(0., -0., 1.), Ok(0.));
        assert_eq!(score_current(-2., -2., 0.5), Ok(0.));
        assert!(score_current(0., f64::INFINITY, 1.).is_err());
        assert!(score_current(0., 0., 0.).is_err());
        assert!(enclose_current(0., 1., -1.).is_err());
        assert!(enclose_current(0., 1., f64::NAN).is_err());
        assert!(enclose_current(f64::NAN, 1., 0.).is_err());
        assert!(enclose_current(1., f64::INFINITY, 0.).is_err());
    }

    #[test]
    fn signed_enclosure_and_known_ordinary_value() {
        let [lo, hi] = enclose_current(-1., 1., 2.).unwrap();
        assert!(lo < -1.0 && hi > 0.0);
        assert!(lo <= (-1_f64.asinh() - 2.).sinh());
        assert!(hi >= (-1_f64.asinh() + 2.).sinh());
        let [positive_lo, positive_hi] = enclose_current(1., 1., 2.).unwrap();
        assert_eq!([lo, hi], [-positive_hi, -positive_lo]);
    }

    #[test]
    fn zero_radius_preserves_a_plateau() {
        let tiny = f64::from_bits(1);
        assert_eq!(score_current(0., tiny, f64::MAX).unwrap(), 0.);
        let [lo, hi] = enclose_current(0., f64::MAX, 0.).unwrap();
        assert!(lo <= -tiny && hi >= tiny);
        // Even a positive scale near the min normal does not force a tiny
        // but finite scored ordinate into a fabricated point interval.
        let [lo, hi] = enclose_current(0., f64::MIN_POSITIVE, 0.).unwrap();
        assert!(lo < 0.0 && hi > 0.0);
    }

    #[test]
    fn overflowing_division_does_not_overflow_score_or_inverse() {
        let scale = f64::from_bits(1);
        let score = score_current(0., 1., scale).unwrap();
        assert!((745. - score).abs() <= 1.);
        let [lo, hi] = enclose_current(0., scale, score).unwrap();
        assert!(lo <= -1. && hi >= 1. && hi < 1.0001);
        let extreme = score_current(0., f64::MAX, scale).unwrap();
        assert!((1455. - extreme).abs() < 1.);
        let near_overflow = f64::from_bits((973_u64 << 52) + 32);
        let expected = 1025. * std::f64::consts::LN_2;
        assert!((score_current(0., near_overflow, scale).unwrap() - expected).abs() < 3e-13);
        assert!(enclose_current(f64::MAX, scale, 1.).is_err());
        assert!(enclose_current(0., 1., f64::MAX).is_err());
    }

    #[test]
    fn finite_asinh_ratio_at_the_doubling_limit_stays_ordered() {
        let boundary = f64::from_bits(2046_u64 << 52); // 2^1023
        let mut previous = 0.0;
        for x in [step(boundary, false), boundary, step(boundary, true), f64::MAX] {
            let z = signed_residual(0.0, x, 1.0).unwrap();
            assert!(z >= previous && (z - (x.ln() + std::f64::consts::LN_2)).abs() < 3e-13);
            assert_eq!(signed_residual(0.0, -x, 1.0).unwrap(), -z);
            previous = z;
        }
        assert_eq!(score_current(2.0, 2.0, f64::MIN_POSITIVE), Ok(0.0));
    }

    #[test]
    fn all_enrolled_scores_in_range_have_their_observation_inside() {
        let points = [-1e100, -2., -1e-100, -f64::from_bits(1), 0.,
                       f64::from_bits(1), 1e-100, 2., 1e100];
        let scales = [f64::from_bits(1), f64::MIN_POSITIVE, 1e-110,
                      1., 1e110, f64::MAX];
        for p in points {
            for y in points {
                for s in scales {
                    let q = score_current(p, y, s).unwrap();
                    if let Ok([lo, hi]) = enclose_current(p, s, q) {
                        assert!(lo <= y && y <= hi, "p={p}, y={y}, s={s}: {lo} <= {y} <= {hi}");
                        assert!(lo <= p && p <= hi);
                    }
                }
            }
        }
    }

    #[test]
    fn modulated_asymmetric_and_unit_spread_parity() {
        let unit = [1., 1.];
        for p in [-20., -0., 0., 20.] {
            for y in [-2., -0., 0., 2.] {
                assert_eq!(score_modulated(p, y, 0.1, unit), score_current(p, y, 0.1));
            }
            for r in [0., 1e-100, 2., f64::INFINITY] {
                assert_eq!(enclose_modulated(p, 0.1, r, unit), enclose_current(p, 0.1, r));
            }
        }
        assert_eq!(signed_residual(0., -1_f64.sinh(), 1.), Ok(-1.));
        let [lo, hi] = enclose_modulated(0., 1., 1., [0.125, 2.]).unwrap();
        assert!(lo <= -0.125_f64.sinh() && lo > -0.126_f64.sinh());
        assert!(hi >= 2_f64.sinh() && hi < 2.001_f64.sinh());
        for bad in [[0., 1.], [1., -1.], [f64::NAN, 1.], [1., f64::INFINITY]] {
            assert!(score_modulated(0., 0., 1., bad).is_err());
            assert!(enclose_modulated(0., 1., 1., bad).is_err());
        }
    }

    #[test]
    fn modulated_scores_bound_signed_observations_or_fail_closed() {
        let tiny = f64::from_bits(1);
        let points = [-f64::MAX, -1e100, -2., -tiny, 0., tiny, 2., 1e100, f64::MAX];
        for p in points {
            for y in points {
                for s in [tiny, 1., 1e120, f64::MAX] {
                    for w in [[tiny, 2.], [2., tiny], [1e-150, 1e150], [0.125, 4.]] {
                        if let Ok(q) = score_modulated(p, y, s, w) {
                            if let Ok([lo, hi]) = enclose_modulated(p, s, q, w) {
                                assert!(lo <= y && y <= hi && lo <= p && p <= hi,
                                        "{p} {y} {s} {w:?} -> [{lo}, {hi}]");
                            }
                        }
                    }
                }
            }
        }
        assert!(enclose_modulated(0., 1., 2., [1., f64::MAX]).is_err());
        assert!(score_modulated(0., 2., tiny, [1., tiny]).is_err());
    }

}
