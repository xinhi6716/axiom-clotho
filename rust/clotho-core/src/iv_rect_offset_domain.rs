//! Applicability of an equal edge displacement on all four sides of a rectangle.
//!
//! An algebraically positive shifted area need not describe a physical rectangle:
//! both shifted sides can be negative. A and P are independent closed boxes;
//! the same displacement d changes both nominal side lengths by 2d.
//! This is a condition on a declared rectangle, not evidence that one was made.
use crate::iv_effective_geometry::outward_difference;
use crate::iv_shared_scale_ratio::ScaleRatio;
use std::cmp::Ordering::{self, Equal, Greater, Less};

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum RectangleOffsetDomain {
    /// Every A/P pair in the box is a positive nominal rectangle and both
    /// as-built sides are strictly positive for every allowed displacement.
    Certified,
    /// Mixed nominal feasibility, mixed side validity, or insufficient precision.
    Unresolved,
    /// No allowed triple admits a positive nominal rectangle with two
    /// strictly positive as-built sides.
    Invalid,
}

// Compare a*b with c*d without evaluating either (possibly out-of-range)
// product. All operands must be finite and strictly positive.
fn products(a: f64, b: f64, c: f64, d: f64) -> Option<Ordering> {
    Some(ScaleRatio::new(a, c).ok()?.cmp(&ScaleRatio::new(d, b).ok()?))
}

// For erosion e=-d>0 and P>8e, compare A with e*(P-4e).
// The multiplication by 4 is exact and finite under this caller precondition.
// A/e is never materialized. If the true gap is between two adjacent floats,
// endpoint equality puts the ratio strictly on that side of the true gap.
fn threshold(a: f64, p: f64, e: f64) -> Option<Ordering> {
    let [lo, hi] = outward_difference([p; 2], [4.0 * e; 2]).ok()?;
    let y = ScaleRatio::new(a, e).ok()?;
    let left = ScaleRatio::new(lo, 1.0).ok()?;
    if lo == hi {
        return Some(y.cmp(&left));
    }
    let right = ScaleRatio::new(hi, 1.0).ok()?;
    if y <= left {
        Some(Less)
    } else if y >= right {
        Some(Greater)
    } else {
        None
    }
}

fn classify(a: [f64; 2], p: [f64; 2], d: [f64; 2]) -> Option<RectangleOffsetDomain> {
    use RectangleOffsetDomain::*;
    if a[1] <= 0.0 || p[1] <= 0.0 {
        return Some(Invalid);
    }
    // A nominal rectangle exists iff A,P>0 and 16A<=P^2.
    if a[0] > 0.0 && products(p[1], p[1], 16.0, a[0])? == Less {
        return Some(Invalid);
    }
    // Even the least erosion must leave the shorter side > 2e. The sum of
    // sides then demands P>8e, the product demands A>4e^2, and (when
    // P>8e) the short-side test demands A>e*(P-4e), increasing in P.
    if d[1] < 0.0 {
        let e = -d[1];
        if products(p[1], 1.0, e, 8.0)? != Greater
            || products(e, e, a[1], 0.25)? != Less
        {
            return Some(Invalid);
        }
        if p[0] > 0.0
            && products(p[0], 1.0, e, 8.0)? == Greater
            && matches!(threshold(a[1], p[0], e), Some(Less | Equal))
        {
            return Some(Invalid);
        }
    }
    // Intentionally do not certify boxes containing even one impossible
    // nominal pair. This can return Unresolved for a safe feasible subset.
    if a[0] <= 0.0 || p[0] <= 0.0 || products(p[0], p[0], 16.0, a[1])? == Less {
        return Some(Unresolved);
    }
    if d[0] >= 0.0 {
        return Some(Certified);
    }
    // The nominal short side increases in A and decreases in P on the
    // feasible domain; its minimum here occurs at (A_lo,P_hi). For
    // S=P/2, both roots of t^2-S*t+A are >x=2e iff S>2x and A>x*(S-x).
    let e = -d[0];
    if products(p[1], 1.0, e, 8.0)? == Greater && threshold(a[0], p[1], e) == Some(Greater) {
        Some(Certified)
    } else {
        Some(Unresolved)
    }
}

/// Determine whether the rectangle law applies over the supplied geometry
/// and displacement boxes. Only malformed (nonfinite or reversed) input is
/// an error. Zero-width boxes are allowed. Either side touching zero fails
/// the strict physical test; unresolved arithmetic is never a certificate.
pub fn rectangle_offset_domain(
    area_um2: [f64; 2],
    perimeter_um: [f64; 2],
    delta_um: [f64; 2],
) -> Result<RectangleOffsetDomain, String> {
    for (label, [lo, hi]) in [
        ("area", area_um2),
        ("perimeter", perimeter_um),
        ("displacement", delta_um),
    ] {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(format!("{label} must be a finite ordered interval"));
        }
    }
    Ok(classify(area_um2, perimeter_um, delta_um).unwrap_or(RectangleOffsetDomain::Unresolved))
}

#[cfg(test)]
mod tests {
    use super::{rectangle_offset_domain, RectangleOffsetDomain, RectangleOffsetDomain::*};

    fn check(a: [f64; 2], p: [f64; 2], d: [f64; 2]) -> RectangleOffsetDomain {
        rectangle_offset_domain(a, p, d).unwrap()
    }

    #[test]
    fn positive_signed_area_does_not_admit_two_negative_sides() {
        // 2 by 4; erosion by 3 gives signed sides -4 and -2, product +8.
        assert_eq!(check([8.; 2], [12.; 2], [-3.; 2]), Invalid);
        assert_eq!(check([8.; 2], [12.; 2], [-1.5; 2]), Invalid);
        assert_eq!(check([8.; 2], [12.; 2], [-1.; 2]), Invalid);
        assert_eq!(check([8.; 2], [12.; 2], [-1., 1.]), Unresolved);
    }

    #[test]
    fn rectangle_discriminant_and_zero_sides_are_closed_boundary_tests() {
        assert_eq!(check([16.; 2], [16.; 2], [0.; 2]), Certified);
        assert_eq!(check([16.; 2], [16.; 2], [-2.; 2]), Invalid);
        assert_eq!(check([16.; 2], [16.; 2], [-2., -1.]), Unresolved);
        assert_eq!(check([17., 20.], [10., 16.], [10.; 2]), Invalid);
        assert_eq!(check([16., 17.], [16.; 2], [10.; 2]), Unresolved);
        assert_eq!(check([0., 1.], [4.; 2], [1.; 2]), Unresolved);
        assert_eq!(check([-2., -0.], [4.; 2], [1.; 2]), Invalid);
        assert_eq!(check([1.; 2], [-1., 0.], [1.; 2]), Invalid);
    }

    #[test]
    fn tests_whole_box_including_worst_and_best_corners() {
        assert_eq!(check([21., 24.], [20., 24.], [-1., 1.]), Certified);
        assert_eq!(check([20., 24.], [20., 24.], [-1., 1.]), Unresolved);
        assert_eq!(check([8., 16.], [20., 24.], [-3., -1.]), Invalid);
        // P ranges across the P=8e boundary. A<=4e^2 is still decisive.
        assert_eq!(check([1., 4.], [6., 12.], [-2., -1.]), Invalid);
    }

    #[test]
    fn one_ulp_around_exact_erosion_threshold_is_not_an_epsilon() {
        // P=24, e=1 -> the threshold A is exactly 20; 16A<=P^2 throughout.
        let bits = 20.0_f64.to_bits();
        assert_eq!(check([f64::from_bits(bits - 1); 2], [24.; 2], [-1.; 2]), Invalid);
        assert_eq!(check([20.; 2], [24.; 2], [-1.; 2]), Invalid);
        assert_eq!(check([f64::from_bits(bits + 1); 2], [24.; 2], [-1.; 2]), Certified);
    }

    #[test]
    fn out_of_range_products_do_not_collapse_or_bless_tiny_areas() {
        let tiny = f64::from_bits(1);
        assert_eq!(check([tiny; 2], [tiny; 2], [0.; 2]), Invalid);
        assert_eq!(check([f64::MAX; 2], [f64::MAX; 2], [0.; 2]), Certified);
        assert_eq!(check([tiny; 2], [f64::MAX; 2], [-tiny; 2]), Invalid);
        assert_eq!(check([1.; 2], [4.; 2], [-f64::MAX; 2]), Invalid);
    }

    #[test]
    fn rejects_malformed_bounds_in_each_argument() {
        for bad in [[2., 1.], [0., f64::INFINITY], [f64::NAN, 0.]] {
            assert!(rectangle_offset_domain(bad, [4.; 2], [0.; 2]).is_err());
            assert!(rectangle_offset_domain([1.; 2], bad, [0.; 2]).is_err());
            assert!(rectangle_offset_domain([1.; 2], [4.; 2], bad).is_err());
        }
    }
}
