//! Train-only, two-anchor signed geometry interpolation and extrapolation.
//! The fitted midpoint is unchanged when a raw exponent is clipped or when a
//! caller supplies a prespecified smoothed exponent. No device rows are stored.

/// Two nominal dimensions closer in log diameter than this do not supply a
/// useful secant. An unresolved secant is distinct from a malformed input.
pub const MIN_GEOMETRY_LOG_DIAMETER_SPAN: f64 = 1e-12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryResidual {
    pub log_mid_diameter: f64,
    pub log_mid_magnitude: f64,
    pub negative: bool,
    pub raw_exponent: f64,
    pub exponent: f64,
    pub clipped: bool,
}

/// Natural log of hi/lo for strictly positive ordered values. Retain relative
/// resolution near equality and avoid overflow for widely separated anchors.
fn log_increase(hi: f64, lo: f64) -> f64 {
    let excess = (hi - lo) / lo;
    if excess.is_finite() {
        excess.ln_1p()
    } else {
        hi.ln() - lo.ln()
    }
}

fn log_change(target: f64, source: f64) -> f64 {
    if target >= source {
        log_increase(target, source)
    } else {
        -log_increase(source, target)
    }
}

fn positive_finite(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn admissible_exponent(x: f64) -> bool {
    (0.0..=2.0).contains(&x)
}

/// Derive one knot's coefficients from two already aggregated training
/// anchors, supplied in strictly ascending diameter order. A sign change,
/// amplitude no greater than the floor, or unresolved diameter separation
/// yields no fitted knot and leaves any fallback to the caller.
pub fn fit_two_anchor_residual(
    low_diameter: f64,
    low_current: f64,
    high_diameter: f64,
    high_current: f64,
    magnitude_floor: f64,
) -> Result<Option<GeometryResidual>, String> {
    if !positive_finite(low_diameter)
        || !positive_finite(high_diameter)
        || high_diameter <= low_diameter
        || !low_current.is_finite()
        || !high_current.is_finite()
        || !positive_finite(magnitude_floor)
    {
        return Err("Invalid signed two-anchor geometry inputs".into());
    }

    let dx = log_increase(high_diameter, low_diameter);
    let low_abs = low_current.abs();
    let high_abs = high_current.abs();
    let negative = low_current.is_sign_negative();
    if dx <= MIN_GEOMETRY_LOG_DIAMETER_SPAN
        || low_abs <= magnitude_floor
        || high_abs <= magnitude_floor
        || negative != high_current.is_sign_negative()
    {
        return Ok(None);
    }

    let raw_exponent = log_change(high_abs, low_abs) / dx;
    let exponent = raw_exponent.clamp(0.0, 2.0);
    Ok(Some(GeometryResidual {
        log_mid_diameter: 0.5 * (low_diameter.ln() + high_diameter.ln()),
        log_mid_magnitude: 0.5 * (low_abs.ln() + high_abs.ln()),
        negative,
        raw_exponent,
        exponent,
        clipped: raw_exponent != exponent,
    }))
}

/// Predict one signed current from fitted midpoint coefficients and a raw,
/// smoothed, or shrunk exponent with the same admissible range. Nonzero
/// subnormal magnitudes remain valid. Overflow and flush-to-zero underflow
/// fail explicitly rather than changing the predicted sign or returning zero.
pub fn predict_geometry_residual(
    fit: &GeometryResidual,
    query_diameter: f64,
    exponent: f64,
) -> Result<f64, String> {
    let log_min = f64::from_bits(1).ln();
    let log_max = f64::MAX.ln();
    if !(log_min..=log_max).contains(&fit.log_mid_diameter)
        || !(log_min..=log_max).contains(&fit.log_mid_magnitude)
        || !fit.raw_exponent.is_finite()
        || fit.exponent != fit.raw_exponent.clamp(0.0, 2.0)
        || fit.clipped != (fit.exponent != fit.raw_exponent)
        || !positive_finite(query_diameter)
        || !admissible_exponent(exponent)
    {
        return Err("Invalid two-anchor geometry coefficient or query".into());
    }

    let delta = query_diameter.ln() - fit.log_mid_diameter;
    let log_amplitude = exponent.mul_add(delta, fit.log_mid_magnitude);
    let amplitude = log_amplitude.exp();
    if !positive_finite(amplitude) {
        return Err("Two-anchor geometry prediction overflows or underflows to zero".into());
    }
    Ok(if fit.negative { -amplitude } else { amplitude })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit(d0: f64, i0: f64, d1: f64, i1: f64) -> GeometryResidual {
        fit_two_anchor_residual(d0, i0, d1, i1, 1e-7)
            .unwrap()
            .unwrap()
    }

    fn approx(a: f64, b: f64) {
        assert!((a / b - 1.0).abs() < 1e-12, "{a} versus {b}");
    }

    #[test]
    fn reconstructs_two_same_sign_anchors_without_clipping() {
        let m = fit(25.0, -2e-3, 100.0, -16e-3);
        approx(m.raw_exponent, 1.5);
        assert!(!m.clipped && m.negative);
        approx(predict_geometry_residual(&m, 25.0, m.exponent).unwrap(), -2e-3);
        approx(predict_geometry_residual(&m, 100.0, m.exponent).unwrap(), -16e-3);
        approx(predict_geometry_residual(&m, 200.0, m.exponent).unwrap(), -16e-3 * 2.0_f64.powf(1.5));
    }

    #[test]
    fn midpoint_stays_fixed_under_clipping_smoothing_and_shrinkage() {
        for (a, b, p) in [(1e-3, 64e-3, 2.0), (16e-3, 1e-3, 0.0)] {
            let m = fit(25.0, a, 100.0, b);
            assert_eq!(m.exponent, p);
            assert!(m.clipped);
            for e in [0.0, 0.75, 1.0, 2.0, m.exponent] {
                approx(predict_geometry_residual(&m, 50.0, e).unwrap(), (a*b).sqrt());
            }
        }
    }

    #[test]
    fn rejects_malformed_before_considering_fallback() {
        for (d0, i0, d1, i1, floor) in [
            (0.0, 0.0, 2.0, 0.0, 1e-7),
            (1.0, -0.0, 1.0, 0.0, 1e-7),
            (2.0, -1.0, 1.0, 1.0, 1e-7),
            (1.0, f64::NAN, 2.0, -1.0, 1e-7),
            (1.0, 0.0, f64::INFINITY, 1.0, 1e-7),
            (1.0, 0.0, 2.0, 1.0, f64::NAN),
            (1.0, 0.0, 2.0, 1.0, 0.0),
        ] {
            assert!(fit_two_anchor_residual(d0, i0, d1, i1, floor).is_err());
        }
    }

    #[test]
    fn leaves_mixed_sign_floor_zero_and_unresolved_span_unsupported() {
        for (d1, i0, i1) in [
            (2.0, 1.0, -2.0),
            (2.0, -0.0, -2.0),
            (2.0, 1e-7, 2.0),
            (2.0, 1.0, -1.0),
            (f64::from_bits(1.0_f64.to_bits() + 1), 1.0, 2.0),
            (1.0 + MIN_GEOMETRY_LOG_DIAMETER_SPAN/2.0, 1.0, 2.0),
        ] {
            assert!(fit_two_anchor_residual(1.0, i0, d1, i1, 1e-7).unwrap().is_none());
        }
    }

    #[test]
    fn extreme_log_ratios_remain_finite_even_when_raw_division_overflows() {
        let tiny = f64::from_bits(1);
        let m = fit_two_anchor_residual(tiny, -2.0*tiny, f64::MAX, -f64::MAX, tiny)
            .unwrap().unwrap();
        assert!(m.raw_exponent.is_finite() && m.exponent > 0.99 && m.exponent <= 1.0);
        let result = predict_geometry_residual(&m, tiny, m.exponent).unwrap();
        assert_eq!(result.to_bits(), (-2.0*tiny).to_bits());
        approx(predict_geometry_residual(&m, f64::MAX, m.exponent).unwrap(), -f64::MAX);
    }

    #[test]
    fn prediction_does_not_treat_numerical_failures_as_zero_or_fallback() {
        let hi = fit(1.0, 1e100, 2.0, 4e100);
        let lo = fit(1.0, -1e-4, 2.0, -4e-4);
        assert!(predict_geometry_residual(&hi, f64::MAX, 2.0).is_err());
        assert!(predict_geometry_residual(&lo, f64::from_bits(1), 2.0).is_err());
        assert!(predict_geometry_residual(&lo, f64::NAN, 1.0).is_err());
        assert!(predict_geometry_residual(&lo, 1.0, f64::INFINITY).is_err());
        assert!(predict_geometry_residual(&lo, 1.0, 2.1).is_err());
        assert!(predict_geometry_residual(&GeometryResidual { clipped: !hi.clipped, ..hi }, 1.0, 1.0).is_err());
    }
}
