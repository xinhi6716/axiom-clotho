//! Held-mask prediction for a passive three-leaf resistor tree.
//!
//! The same three unchanged, strictly positive ohmic leaves are selected singly
//! and in pairs at one common, background-corrected terminal port. All exclusive
//! leaf paths have strictly positive finite resistance. Common path segments
//! are lossless conductors or finite nonnegative resistors. Unselected leaves
//! are open circuits. This is not a model for reprogramming, sneak paths, or
//! redistribution through an external bridge. Inputs are exact binary64
//! conductance *points* (siemens), not midpoints of uncertainty intervals.
//!
//! The reconstructed resistance for a pair is the resistance of its common
//! path before its two leaves diverge. Of the three pairwise common paths,
//! the minimum occurs at least twice: all three share the trunk; at most one
//! pair may share an additional segment. Hence two unequal measured roots
//! identify the nested pair *within this family*. Equal roots, even positive
//! ones, do not identify a star. This module predicts without the other pair
//! or the triple. Validation with those observations is a separate operation.
use crate::iv_shared_lead_heterogeneous::PairFit;
use std::cmp::Ordering;

/// Pair slots correspond to AB, AC and BC. Singleton slots are A=0, B=1, C=2.
pub const TREE_PAIR_ARMS: [[usize; 2]; 3] = [[0, 1], [0, 2], [1, 2]];

/// Exact conditional support. Each exact endpoint is *itself* enclosed by its
/// two directed binary64 roundings ([MAX, None] for a finite value above MAX).
/// Attainment refers to the algebraic endpoints, not to the rounded display.
/// Thus a mathematically point-valued forecast may contain no binary64 point.
#[derive(Clone, Debug, PartialEq)]
pub struct TreeSupport {
    pub lower_s: [Option<f64>; 2],
    pub upper_s: [Option<f64>; 2],
    pub lower_attained: bool,
    pub upper_attained: bool,
}

impl TreeSupport {
    pub(crate) fn point(bounds: [Option<f64>; 2]) -> Self {
        Self {
            lower_s: bounds,
            upper_s: bounds,
            lower_attained: true,
            upper_attained: true,
        }
    }

    fn open_below(lower: f64, upper: [Option<f64>; 2]) -> Self {
        Self {
            lower_s: [Some(lower); 2],
            upper_s: upper,
            lower_attained: false,
            upper_attained: true,
        }
    }

    /// Exact for a finite binary64 observation and a support from this module.
    /// Does not declare a rounded neighbour equal to an algebraic endpoint.
    pub fn contains(&self, observed_s: f64) -> bool {
        if !observed_s.is_finite() {
            return false;
        }
        let compare = |end: [Option<f64>; 2]| {
            let lo = end[0]?;
            match observed_s.partial_cmp(&lo)? {
                Ordering::Equal if end[1] != Some(lo) => Some(Ordering::Less),
                other => Some(other),
            }
        };
        let above_lower = match compare(self.lower_s) {
            Some(Ordering::Greater) => true,
            Some(Ordering::Equal) => self.lower_attained,
            _ => false,
        };
        let below_upper = match compare(self.upper_s) {
            Some(Ordering::Less) => true,
            Some(Ordering::Equal) => self.upper_attained,
            _ => false,
        };
        above_lower && below_upper
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SharedLeadTreeForecast {
    /// Enclosure of the trunk resistance R0, before any branch-specific split.
    pub common_resistance_ohm: [Option<f64>; 2],
    /// Some when two different measured roots force a nested measured pair.
    /// None means an unresolved star versus a nested *unmeasured* pair.
    pub forced_nested_pair_slot: Option<usize>,
    pub omitted_pair_slot: usize,
    pub triple_s: TreeSupport,
    pub omitted_pair_s: TreeSupport,
}

/// Condition on all three named singletons and exactly two distinct pair slots.
/// Use `None` only for the unobserved pair. Negative signed conductance is not
/// converted to magnitude, and unqualified point values give an error rather
/// than a fit with tolerances, clipping, or a silently deleted pair.
pub fn forecast_shared_lead_tree(
    singles_s: [f64; 3],
    pair_s: [Option<f64>; 3],
) -> Result<SharedLeadTreeForecast, String> {
    if singles_s.iter().any(|s| !s.is_finite() || *s <= 0.) {
        return Err("tree singletons must be finite positive corrected conductance points".into());
    }
    let mut fits = Vec::with_capacity(2);
    let mut missing = None;
    for (slot, &value) in pair_s.iter().enumerate() {
        match value {
            Some(p) => {
                let [i, j] = TREE_PAIR_ARMS[slot];
                let fit = PairFit::new(singles_s[i], singles_s[j], p)
                    .map_err(|e| format!("tree pair slot {slot}: {e}"))?;
                fits.push((slot, p, fit));
            }
            None => missing = Some(slot),
        }
    }
    if fits.len() != 2 {
        return Err("tree forecast requires exactly two of AB, AC, BC; hold out the third".into());
    }
    let omitted = missing.expect("two present out of three");
    let [m, n] = TREE_PAIR_ARMS[omitted];
    let order = fits[0].2.cmp_root(&fits[1].2);
    // If tied, either observed root is the trunk. No display rounding or
    // tolerance is involved in this decision.
    let (trunk, other) = if order == Ordering::Greater {
        (&fits[1], &fits[0])
    } else {
        (&fits[0], &fits[1])
    };
    let [i, j] = TREE_PAIR_ARMS[other.0];
    let last = 3 - i - j;
    let r0 = &trunk.2;
    // H_R(x,y) combines two total observed terminal conductances with only
    // their common trunk removed and reinserted. When a measured pair is
    // nested, its *measured combined value*, not the sum of its two
    // singletons, is the branch seen from the top-level split.
    let triple = r0.merged(other.1, singles_s[last])?;
    let omitted_pair = r0.merged(singles_s[m], singles_s[n])?;
    let (triple_s, omitted_pair_s, forced_nested_pair_slot) = if order == Ordering::Equal {
        // Let t be the hidden pair's common resistance. Every t from R0
        // up to (but excluding) min(1/g_m,1/g_n) is physical: give the pair
        // an extra path t-R0 and the leaves exclusive resistors 1/g_i-t.
        // H_t(g_m,g_n) is strictly decreasing and continuous across that
        // domain, from its star value to max(g_m,g_n) in the limit. Merging
        // this with the remaining singleton at R0 preserves order, so the
        // lower limit for ABC is the larger of the two *observed* pairs.
        // The full intervals are attainable marginally; they are not two
        // independently adjustable predictions.
        (
            TreeSupport::open_below(trunk.1.max(other.1), triple),
            TreeSupport::open_below(singles_s[m].max(singles_s[n]), omitted_pair),
            None,
        )
    } else {
        (
            TreeSupport::point(triple),
            TreeSupport::point(omitted_pair),
            Some(other.0),
        )
    };
    Ok(SharedLeadTreeForecast {
        common_resistance_ohm: r0.resistance(),
        forced_nested_pair_slot,
        omitted_pair_slot: omitted,
        triple_s,
        omitted_pair_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unequal_measured_roots_force_measured_pair_not_a_star() {
        let f = forecast_shared_lead_tree([1., 2., 1.], [Some(2.5), Some(2.), None]).unwrap();
        assert_eq!(f.forced_nested_pair_slot, Some(0));
        assert_eq!(f.omitted_pair_slot, 2);
        assert_eq!(f.common_resistance_ohm, [Some(0.); 2]);
        assert_eq!(f.triple_s, TreeSupport::point([Some(3.5); 2]));
        assert!(f.omitted_pair_s.contains(3.));
        assert!(!f.triple_s.contains(4.)); // additive/star is not the tree
    }

    #[test]
    fn two_equal_roots_leave_open_support_not_a_star_point() {
        let f = forecast_shared_lead_tree([1., 2., 1.], [None, Some(2.), Some(3.)]).unwrap();
        assert_eq!(f.forced_nested_pair_slot, None);
        assert_eq!(f.triple_s, TreeSupport::open_below(3., [Some(4.); 2]));
        assert_eq!(f.omitted_pair_s, TreeSupport::open_below(2., [Some(3.); 2]));
        assert!(!f.triple_s.contains(3.));
        assert!(f.triple_s.contains(f64::from_bits(3f64.to_bits() + 1)));
        assert!(f.triple_s.contains(4.));
    }

    #[test]
    fn positive_common_root_can_be_ambiguous_or_identifying() {
        let tie = forecast_shared_lead_tree([1.; 3], [Some(1.5), None, Some(1.5)]).unwrap();
        assert_eq!(tie.forced_nested_pair_slot, None);
        assert_eq!(tie.triple_s.lower_s, [Some(1.5); 2]);
        // R0=1/3. True upper=9/5, strictly between two binary64 values.
        assert!(!tie.triple_s.contains(1.8));
        assert!(tie.triple_s.contains(f64::from_bits(1.8f64.to_bits() - 1)));
        let nested = forecast_shared_lead_tree([1.; 3], [Some(1.25), Some(1.5), None]).unwrap();
        assert_eq!(nested.forced_nested_pair_slot, Some(0));
        assert_eq!(nested.triple_s.lower_s, nested.triple_s.upper_s);
        // Exact 51/31 is not representable; neither bracket endpoint is it.
        for bound in nested.triple_s.lower_s.into_iter().flatten() {
            assert!(!nested.triple_s.contains(bound));
        }
        assert!(nested.omitted_pair_s.contains(1.5));
    }

    #[test]
    fn missing_excess_and_nonpositive_readings_are_not_fitted() {
        for pairs in [
            [None, Some(2.), None],
            [Some(2.); 3],
            [Some(1.), Some(2.), None],
            [Some(2.25), Some(2.), None],
            [Some(f64::INFINITY), Some(2.), None],
        ] {
            assert!(forecast_shared_lead_tree([1.; 3], pairs).is_err());
        }
        assert!(forecast_shared_lead_tree([0., 1., 1.], [None, Some(1.), Some(2.)]).is_err());
        assert!(forecast_shared_lead_tree([1., -1., 1.], [None, Some(2.), Some(2.)]).is_err());
    }

    #[test]
    fn membership_does_not_clip_subnormal_or_overflow_support() {
        let u = f64::from_bits(1);
        let f = forecast_shared_lead_tree([u; 3], [Some(2.*u), None, Some(2.*u)]).unwrap();
        assert!(!f.triple_s.contains(2.*u));
        assert!(f.triple_s.contains(3.*u));
        let x = f64::from_bits((2045u64 << 52) | (1u64 << 51)); // 1.5 * 2^1022
        let f = forecast_shared_lead_tree([x; 3], [Some(2.*x), Some(2.*x), None]).unwrap();
        assert_eq!(f.triple_s.upper_s, [Some(f64::MAX), None]);
        assert!(f.triple_s.contains(f64::MAX));
        assert!(!f.triple_s.contains(f64::INFINITY) && !f.triple_s.contains(f64::NAN));
    }
}
