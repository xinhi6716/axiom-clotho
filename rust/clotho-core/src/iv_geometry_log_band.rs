//! Conditional two-anchor band for *signed current* as a function of log diameter.
//!
//! For x = ln(D / D_ref), suppose |I''(x)| <= M throughout the convex hull of
//! both anchors and the query. M is supplied in amperes per squared natural-log
//! unit, not estimated from the two anchors. Each anchor's unknown current
//! lies within its own absolute error budget; either error may take either sign.
//! The exact real-arithmetic radius about the nominal secant is
//! |w0| e0 + |w1| e1 + M |ln(D/D0) ln(D/D1)| / 2.
//! It is sharp under these assumptions (linear anchor perturbations and a
//! signed quadratic attain the extremes). There is no distribution, coverage
//! level, physical mechanism or inferred curvature here. In particular,
//! extrapolation requires the very same cap all the way to the query.
//!
//! The implementation is a numerical reference, not a certified interval
//! implementation of the logarithm. It evaluates signed currents directly
//! (zero and sign reversal are valid), preserves exact anchor queries and
//! rejects nonfinite or visibly underflowed nonzero width terms.

/// Positive diameter in any consistent unit, signed current in amperes, and
/// a nonnegative independently supplied absolute current-error budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryBandAnchor {
    pub diameter: f64,
    pub current_a: f64,
    pub absolute_error_a: f64,
}

fn checked(x: f64) -> Result<f64, String> {
    x.is_finite()
        .then_some(x)
        .ok_or_else(|| "Geometry band exceeds representable finite range".to_owned())
}

// In this function both arguments are finite and strictly positive. Near an
// anchor, subtract diameters *before* taking a log; ln(x)-ln(y) would collapse
// distinct nearby large (or small) diameters. Never require hi/lo to be finite.
fn log_ratio(x: f64, y: f64) -> f64 {
    if x == y {
        return 0.0;
    }
    let (hi, lo, sign) = if x > y { (x, y, 1.0) } else { (y, x, -1.0) };
    let delta = hi - lo;
    let value = if delta <= lo {
        (delta / lo).ln_1p()
    } else {
        let ratio = hi / lo;
        if ratio.is_finite() { ratio.ln() } else { hi.ln() - lo.ln() }
    };
    sign * value
}

// One representable step away when a finite rounded sum fell on the wrong
// side of its exact sum. Implemented without f64::next_up (MSRV 1.70).
fn step(x: f64, up: bool) -> Result<f64, String> {
    if x == 0.0 {
        let s = f64::from_bits(1);
        return Ok(if up { s } else { -s });
    }
    let bits = x.to_bits();
    let next = if (x > 0.0) == up { bits + 1 } else { bits - 1 };
    checked(f64::from_bits(next))
}

fn directed_add(x: f64, y: f64, up: bool) -> Result<f64, String> {
    let (a, b) = if x.abs() >= y.abs() { (x, y) } else { (y, x) };
    let s = checked(a + b)?;
    let tail = b - (s - a); // FastTwoSum, finite ordered operands.
    if (up && tail > 0.0) || (!up && tail < 0.0) { step(s, up) } else { Ok(s) }
}

fn endpoints(center: f64, radius: f64) -> Result<(f64, f64), String> {
    Ok((directed_add(center, -radius, false)?, directed_add(center, radius, true)?))
}

fn width_product(a: f64, b: f64) -> Result<f64, String> {
    let p = checked(a * b)?;
    if a > 0.0 && b > 0.0 && p == 0.0 {
        return Err("Positive geometry-band width term underflows f64".into());
    }
    Ok(p)
}

/// Return the two endpoints of the closed numerical band. Anchors must be
/// strictly ordered by diameter. A query at either anchor returns its own
/// interval; the other anchor contributes no uncertainty. Reject inputs that
/// would require infinite endpoints instead of clipping them.
pub fn geometry_log_curvature_band(
    low: GeometryBandAnchor,
    high: GeometryBandAnchor,
    query_diameter: f64,
    max_curvature_a: f64,
) -> Result<(f64, f64), String> {
    for a in [low, high] {
        if !(a.diameter > 0.0 && a.diameter.is_finite() && a.current_a.is_finite()
            && a.absolute_error_a >= 0.0 && a.absolute_error_a.is_finite())
        {
            return Err("Invalid geometry-band anchor or absolute current error".into());
        }
    }
    if low.diameter >= high.diameter || !(query_diameter > 0.0 && query_diameter.is_finite())
        || !(max_curvature_a >= 0.0 && max_curvature_a.is_finite())
    {
        return Err("Expected ordered geometry anchors, positive query and finite nonnegative curvature".into());
    }
    if query_diameter == low.diameter { return endpoints(low.current_a, low.absolute_error_a); }
    if query_diameter == high.diameter { return endpoints(high.current_a, high.absolute_error_a); }

    let span = log_ratio(high.diameter, low.diameter);
    let l0 = log_ratio(query_diameter, low.diameter);
    let l1 = log_ratio(query_diameter, high.diameter);
    // Compute both weights independently; 1 - w1 would erase small weights
    // at queries near the upper anchor.
    let w0 = checked(-l1 / span)?;
    let w1 = checked(l0 / span)?;
    let (near, far, weight) = if w1.abs() <= w0.abs() {
        (low.current_a, high.current_a, w1)
    } else {
        (high.current_a, low.current_a, w0)
    };
    let diff = far - near;
    let center = checked(if diff.is_finite() {
        weight.mul_add(diff, near)
    } else {
        // Both anchors are large in this branch. Halving before subtraction
        // allows the finite midpoint of opposite-sign near-maximum currents.
        (2.0 * weight).mul_add(0.5 * far - 0.5 * near, near)
    })?;
    let e0 = width_product(w0.abs(), low.absolute_error_a)?;
    let e1 = width_product(w1.abs(), high.absolute_error_a)?;
    let shape = width_product(max_curvature_a, 0.5 * l0.abs() * l1.abs())?;
    let radius = directed_add(directed_add(e0, e1, true)?, shape, true)?;
    endpoints(center, radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(diameter: f64, current_a: f64, absolute_error_a: f64) -> GeometryBandAnchor {
        GeometryBandAnchor { diameter, current_a, absolute_error_a }
    }

    #[test]
    fn exact_endpoints_are_the_anchors_own_closed_intervals() {
        let (l, h) = (a(1.0, -2.0, 0.25), a(4.0, 6.0, 1.0));
        assert_eq!(geometry_log_curvature_band(l, h, 1.0, 100.0).unwrap(), (-2.25, -1.75));
        assert_eq!(geometry_log_curvature_band(l, h, 4.0, 100.0).unwrap(), (5.0, 7.0));
        // An unused anchor's interval need not fit within finite f64 endpoints.
        assert_eq!(geometry_log_curvature_band(l, a(4.0, f64::MAX, 1.0), 1.0, 0.0)
            .unwrap(), (-2.25, -1.75));
        let sub = f64::from_bits(1);
        let (lo, hi) = geometry_log_curvature_band(a(1.0, 1.0, sub), h, 1.0, 0.0).unwrap();
        assert_eq!(lo.to_bits(), 1.0f64.to_bits() - 1);
        assert_eq!(hi.to_bits(), 1.0f64.to_bits() + 1);
    }

    #[test]
    fn synthetic_signed_secant_can_hit_zero_without_a_log_current() {
        assert_eq!(geometry_log_curvature_band(a(1.0, 2.0, 0.0), a(4.0, -2.0, 0.0),
            2.0, 0.0).unwrap(), (0.0, 0.0));
        assert_eq!(geometry_log_curvature_band(a(1.0, f64::MAX, 0.0), a(4.0, -f64::MAX, 0.0),
            2.0, 0.0).unwrap(), (0.0, 0.0));
    }

    #[test]
    fn external_curvature_in_natural_log_units_has_eightfold_extrapolation_cost() {
        let (l, h, m) = (a(1.0, 0.0, 0.0), a(2.0, 0.0, 0.0), 2.0);
        let mid = geometry_log_curvature_band(l, h, 2.0f64.sqrt(), m).unwrap();
        let out = geometry_log_curvature_band(l, h, 4.0, m).unwrap();
        assert!((mid.1 - m * std::f64::consts::LN_2.powi(2) / 8.0).abs() < 1e-14);
        assert!((out.1 / mid.1 - 8.0).abs() < 1e-12);
        assert_eq!(out.0, -out.1);
    }

    #[test]
    fn bounded_quadratics_and_independent_anchor_errors_attain_both_extremes() {
        let m = 1.0 / std::f64::consts::LN_2.powi(2);
        let mut cases = 0;
        let mut at_edge = 0;
        for u in [-1.0, -0.5, 0.25, 0.5, 0.75, 1.5, 2.0] {
            for t0 in [-3.0, 0.25] { for t1 in [-1.0, 4.0] {
                for c in [-1.0, -0.5, 0.0, 0.5, 1.0] {
                    for e0 in [-0.01, 0.0, 0.01] { for e1 in [-0.03, 0.0, 0.03] {
                        let y = (1.0-u)*t0 + u*t1 + 0.5*c*u*(u-1.0);
                        let (lo, hi) = geometry_log_curvature_band(a(1.0, t0+e0, 0.01),
                            a(2.0, t1+e1, 0.03), 2.0f64.powf(u), m).unwrap();
                        assert!(lo-1e-12 <= y && y <= hi+1e-12);
                        if (y-lo).abs() < 1e-12 || (hi-y).abs() < 1e-12 { at_edge += 1; }
                        cases += 1;
                    }}
                }
            }}
        }
        assert_eq!((cases, at_edge), (1260, 56));
    }

    #[test]
    fn diameter_neighbours_and_overflowing_diameter_ratios_remain_distinct() {
        let base = ((1023_u64 + 900) << 52) + 10;
        let d = |i| f64::from_bits(base + i);
        let (lo, hi) = geometry_log_curvature_band(a(d(0), 1.0, 0.0), a(d(4), 3.0, 0.0),
            d(2), 0.0).unwrap();
        assert!((lo-2.0).abs() < 1e-14 && hi == lo);
        assert_eq!(geometry_log_curvature_band(a(f64::from_bits(1), 2.0, 0.0),
            a(f64::MAX, 2.0, 0.0), 1.0, 0.0).unwrap(), (2.0, 2.0));
    }

    #[test]
    fn invalid_inputs_and_unrepresentable_bounds_do_not_become_predictions() {
        let (l, h) = (a(1.0, 0.0, 0.0), a(2.0, 0.0, 0.0));
        for x in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(geometry_log_curvature_band(l, h, 1.0, x).is_err());
            assert!(geometry_log_curvature_band(l, a(2.0, 1.0, x), 1.0, 0.0).is_err());
            assert!(geometry_log_curvature_band(l, h, x, 0.0).is_err());
        }
        assert!(geometry_log_curvature_band(l, h, 0.0, 0.0).is_err());
        assert!(geometry_log_curvature_band(l, l, 1.0, 0.0).is_err());
        assert!(geometry_log_curvature_band(h, l, 1.0, 0.0).is_err());
        assert!(geometry_log_curvature_band(a(1.0, f64::NAN, 0.0), h, 1.0, 0.0).is_err());
        assert!(geometry_log_curvature_band(a(1.0, f64::MAX, 1.0), h, 1.0, 0.0).is_err());
        assert!(geometry_log_curvature_band(a(1.0, f64::MAX, 0.0), a(2.0, -f64::MAX, 0.0),
            4.0, 0.0).is_err());
        assert!(geometry_log_curvature_band(l, h, 2.0f64.sqrt(), f64::from_bits(1)).is_err());
    }
}
