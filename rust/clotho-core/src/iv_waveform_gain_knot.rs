//! Exact constraints on a positive gain from one signed waveform sample.
//! Current endpoints are supplied limits, not estimates of measurement uncertainty.

use crate::iv_shared_scale_ratio::ScaleRatio;

/// Admissible gains at an individual acquisition knot. All variants assume gain > 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnotGainConstraint {
    /// Every positive gain is compatible.
    Any,
    /// No positive gain is compatible.
    Empty,
    /// A finite closed upper limit and, if present, a finite closed lower limit.
    Closed {
        lower: Option<ScaleRatio>,
        upper: ScaleRatio,
    },
}

/// Solve `lower_a <= gain * anchor_a <= upper_a` over all strictly positive
/// real gains. Inputs denote the exact values encoded by finite binary64
/// numbers, and the gain endpoints are stored as exact quotient operands.
pub fn knot_gain_constraint(
    anchor_a: f64,
    lower_a: f64,
    upper_a: f64,
) -> Result<KnotGainConstraint, String> {
    if !anchor_a.is_finite() || !lower_a.is_finite() || !upper_a.is_finite() {
        return Err("Waveform anchor and current band limits must be finite".into());
    }
    if lower_a > upper_a {
        return Err("Waveform lower current limit exceeds upper current limit".into());
    }
    if anchor_a == 0.0 {
        return Ok(if lower_a <= 0.0 && 0.0 <= upper_a {
            KnotGainConstraint::Any
        } else {
            KnotGainConstraint::Empty
        });
    }
    let (low, high) = if anchor_a < 0.0 {
        (-upper_a, -lower_a)
    } else {
        (lower_a, upper_a)
    };
    if high <= 0.0 {
        return Ok(KnotGainConstraint::Empty);
    }
    let magnitude = anchor_a.abs();
    Ok(KnotGainConstraint::Closed {
        lower: if low > 0.0 {
            Some(ScaleRatio::new(low, magnitude)?)
        } else {
            None
        },
        upper: ScaleRatio::new(high, magnitude)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(low: Option<(f64, f64)>, high: (f64, f64)) -> KnotGainConstraint {
        KnotGainConstraint::Closed {
            lower: low.map(|(n, d)| ScaleRatio::new(n, d).unwrap()),
            upper: ScaleRatio::new(high.0, high.1).unwrap(),
        }
    }

    #[test]
    fn reflect_negative_anchor_reversing_band_endpoint_roles() {
        let expected = bounds(Some((3.0, 2.0)), (7.0, 2.0));
        assert_eq!(knot_gain_constraint(2.0, 3.0, 7.0).unwrap(), expected);
        assert_eq!(knot_gain_constraint(-2.0, -7.0, -3.0).unwrap(), expected);
    }

    #[test]
    fn classify_both_signed_zeros_and_do_not_invent_zero_gain() {
        for zero in [0.0, -0.0] {
            assert_eq!(knot_gain_constraint(zero, -1.0, zero).unwrap(), KnotGainConstraint::Any);
            assert_eq!(knot_gain_constraint(zero, zero, 1.0).unwrap(), KnotGainConstraint::Any);
            assert_eq!(knot_gain_constraint(zero, -1.0, -0.5).unwrap(), KnotGainConstraint::Empty);
            assert_eq!(knot_gain_constraint(zero, 0.5, 1.0).unwrap(), KnotGainConstraint::Empty);
            assert_eq!(knot_gain_constraint(1.0, -1.0, zero).unwrap(), KnotGainConstraint::Empty);
            assert_eq!(knot_gain_constraint(-1.0, zero, 1.0).unwrap(), KnotGainConstraint::Empty);
        }
    }

    #[test]
    fn mixed_band_has_no_extra_lower_limit_and_positive_singletons_survive() {
        assert_eq!(knot_gain_constraint(2.0, -1.0, 3.0).unwrap(), bounds(None, (3.0, 2.0)));
        assert_eq!(knot_gain_constraint(-2.0, -3.0, 0.0).unwrap(), bounds(None, (3.0, 2.0)));
        assert_eq!(knot_gain_constraint(-0.125, -3.0, -3.0).unwrap(), bounds(Some((24.0, 1.0)), (24.0, 1.0)));
    }

    #[test]
    fn preserve_subnormal_and_overflowing_quotient_operands() {
        let tiny = f64::from_bits(1);
        let min = knot_gain_constraint(-f64::MAX, -tiny, -tiny).unwrap();
        assert_eq!(min, bounds(Some((tiny, f64::MAX)), (tiny, f64::MAX)));
        let max = knot_gain_constraint(-tiny, -f64::MAX, -f64::MAX).unwrap();
        assert_eq!(max, bounds(Some((f64::MAX, tiny)), (f64::MAX, tiny)));
        let KnotGainConstraint::Closed { upper, .. } = min else { panic!("expected exact bound") };
        assert_eq!(upper.numerator().to_bits(), tiny.to_bits());
        assert_eq!(upper.denominator().to_bits(), f64::MAX.to_bits());
    }

    #[test]
    fn bounds_that_round_to_same_gain_remain_distinct() {
        let a = (1_u64 << 52) as f64;
        assert_eq!((a + 1.0) / a, (a + 2.0) / (a + 1.0));
        let first = knot_gain_constraint(a, a + 1.0, a + 1.0).unwrap();
        let second = knot_gain_constraint(a + 1.0, a + 2.0, a + 2.0).unwrap();
        let KnotGainConstraint::Closed { upper: hi, .. } = first else { panic!("expected exact bound") };
        let KnotGainConstraint::Closed { upper: lo, .. } = second else { panic!("expected exact bound") };
        assert!(hi > lo);
    }

    #[test]
    fn reject_nonfinite_and_reversed_inputs_even_with_zero_anchor() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(knot_gain_constraint(bad, -1.0, 1.0).is_err());
            assert!(knot_gain_constraint(0.0, bad, 1.0).is_err());
            assert!(knot_gain_constraint(0.0, -1.0, bad).is_err());
        }
        assert!(knot_gain_constraint(0.0, 1.0, -1.0).is_err());
    }
}
