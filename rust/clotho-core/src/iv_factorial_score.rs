//! Compare a held signed current interval with a separately predicted interval.
//!
//! Each input describes a closed interval on real currents in amperes using a
//! finite binary64 center and nonnegative absolute radius. Endpoints need not
//! be representable in binary64. This is a deterministic compatibility check
//! at one declared knot; overlap does not establish a physical mechanism.

use crate::saved_mae_lattice::PairedAbsoluteErrorSum;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IntervalRelation {
    /// Every observed current is strictly below every predicted current.
    ObservedBelow,
    /// The closed sets share at least one current, possibly a single endpoint.
    OverlapOrTouch,
    /// Every observed current is strictly above every predicted current.
    ObservedAbove,
}

/// Decide whether the exact distance between the two represented centers is
/// greater than the exact sum of the represented radii. Never form rounded
/// endpoints or subtract an overflowing binary64 pair. Swapping the arguments
/// reverses the two strict directions but cannot change compatibility.
pub fn compare_factorial_intervals(
    pred_center_a: f64,
    pred_radius_a: f64,
    obs_center_a: f64,
    obs_radius_a: f64,
) -> Result<IntervalRelation, String> {
    if !pred_center_a.is_finite() || !obs_center_a.is_finite()
        || !pred_radius_a.is_finite() || pred_radius_a < 0.0
        || !obs_radius_a.is_finite() || obs_radius_a < 0.0
    {
        return Err("Factorial interval comparison requires finite signed centers and finite nonnegative radii".into());
    }

    // Reuse the exact binary64 lattice: |truth-baseline| - |truth-candidate|
    // with truth=candidate=pred_center gives the exact center separation.
    let mut gap = PairedAbsoluteErrorSum::default();
    gap.add(pred_center_a, pred_center_a, obs_center_a);
    gap.subtract_margin(pred_radius_a);
    gap.subtract_margin(obs_radius_a);
    Ok(if gap.direction() != Ordering::Greater {
        IntervalRelation::OverlapOrTouch
    } else if obs_center_a < pred_center_a {
        IntervalRelation::ObservedBelow
    } else {
        IntervalRelation::ObservedAbove
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use IntervalRelation::*;

    #[test]
    fn separated_contained_endpoint_and_sign_are_distinguished() {
        for (p, r, o, s, want) in [
            (-2., 0.25, -3., 0.5, ObservedBelow),
            (-2., 0.25, -2.75, 0.5, OverlapOrTouch),
            (-2., 0.5, -2., 0.125, OverlapOrTouch),
            (-1., 1., 2., 2., OverlapOrTouch),
            (1., 0., 2., 0., ObservedAbove),
            (-0., -0., 0., 0., OverlapOrTouch),
        ] {
            assert_eq!(compare_factorial_intervals(p,r,o,s).unwrap(),want);
            let reverse = match want { ObservedBelow => ObservedAbove, ObservedAbove => ObservedBelow, x => x };
            assert_eq!(compare_factorial_intervals(o,s,p,r).unwrap(),reverse);
        }
    }

    #[test]
    fn a_minimal_gap_is_not_hidden_by_rounding_both_endpoints() {
        let tiny = f64::from_bits(1);
        // Naive abs(center difference) - sum(radii) loses the tiny separation.
        assert_eq!(1. - (-tiny), 1.);
        assert_eq!(compare_factorial_intervals(-tiny,0.,1.,1.).unwrap(),ObservedAbove);
        assert_eq!(compare_factorial_intervals(-tiny,tiny,1.,1.).unwrap(),OverlapOrTouch);
        let hi = f64::from_bits(1.0f64.to_bits()+1);
        let half = 2.0f64.powi(-53);
        let just_below_half = f64::from_bits(half.to_bits()-1);
        assert_eq!(1. + half, 1.);
        assert_eq!(compare_factorial_intervals(1.,half,hi,half).unwrap(),OverlapOrTouch);
        assert_eq!(compare_factorial_intervals(1.,half,hi,just_below_half).unwrap(),ObservedAbove);
    }

    #[test]
    fn overflowing_separations_and_radius_sums_do_not_hide_a_gap() {
        let m = f64::MAX;
        let prev = f64::from_bits(m.to_bits()-1);
        assert!((m-(-m)).is_infinite() && (m+prev).is_infinite());
        assert_eq!(compare_factorial_intervals(-m,m,m,m).unwrap(),OverlapOrTouch);
        assert_eq!(compare_factorial_intervals(-m,m,m,prev).unwrap(),ObservedAbove);
        assert_eq!(compare_factorial_intervals(m,prev,-m,m).unwrap(),ObservedBelow);
        assert_eq!(compare_factorial_intervals(m,m,m,0.).unwrap(),OverlapOrTouch);
    }

    #[test]
    fn matches_small_signed_integer_interval_oracle() {
        for p in -8_i32..=8 {
            for o in -8_i32..=8 {
                for r in 0_i32..=4 {
                    for s in 0_i32..=4 {
                        let expected = if o+s < p-r { ObservedBelow }
                            else if o-s > p+r { ObservedAbove } else { OverlapOrTouch };
                        assert_eq!(compare_factorial_intervals(p as f64,r as f64,o as f64,s as f64)
                            .unwrap(),expected);
                    }
                }
            }
        }
    }

    #[test]
    fn incomplete_or_malformed_numeric_contract_fails() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for i in 0..4 {
                let mut values=[0.;4];
                values[i]=bad;
                assert!(compare_factorial_intervals(values[0],values[1],values[2],values[3]).is_err());
            }
        }
        assert!(compare_factorial_intervals(1.,-f64::from_bits(1),0.,0.).is_err());
        assert!(compare_factorial_intervals(1.,0.,0.,-1.).is_err());
    }
}
