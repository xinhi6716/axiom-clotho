//! A consistency test and held-triple prediction from all three named pair
//! masks of one unchanged, passive three-leaf tree. This is a point-input
//! counterpart to a two-pair forecast, not a tolerance-based topology fit.
//!
//! In a resistance tree, R_ij is the resistance of the common root-to-path
//! segment of leaves i and j. The minimum of the three pairwise R_ij occurs
//! at least twice: either all three paths branch at the same depth, or a
//! single pair shares one additional segment. Conversely, for qualified
//! positive single and pair conductances, this condition is sufficient here.
//! Choose the repeated minimum as the root resistance and the largest pair
//! resistance as its deeper split. The nested segment is their difference;
//! each leaf's private resistance is its reciprocal single conductance minus
//! its split depth. The strict pair gates make those private lengths positive.
//! This construction realizes the observed pairs. It does not identify a
//! particular physical wiring diagram or any microscopic mechanism.

use crate::iv_shared_lead_heterogeneous::PairFit;
use crate::iv_shared_lead_tree::TREE_PAIR_ARMS;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThreeLeafAuditStatus {
    /// All three exact path roots are equal (zero-length refinements allowed).
    StarCompatible,
    /// Exactly two equal minima; the third pair has a deeper shared path.
    NestedCompatible,
    /// Each measured pair qualifies alone, but one root is uniquely smallest.
    IncompatibleRoots,
    /// Finite positive branch reconstruction would cross a pole.
    IncompatiblePole,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThreeLeafTreeAudit {
    pub status: ThreeLeafAuditStatus,
    /// AB, AC, BC. The two endpoints enclose *one* exact algebraic value.
    /// A missing upper endpoint denotes binary64 overflow, not uncertainty.
    pub pair_resistance_ohm: [[Option<f64>; 2]; 3],
    /// AB, AC, BC. Exact comparisons, not overlapping rounded intervals.
    pub minimum_pairs: [bool; 3],
    /// Index into AB, AC, BC, only for a unique deeper split.
    pub nested_pair: Option<usize>,
    /// Present only if all three pairs are jointly compatible.
    pub common_resistance_ohm: Option<[Option<f64>; 2]>,
    /// Held ABC conductance, with directed rounding. No ABC value is fitted.
    pub triple_s: Option<[Option<f64>; 2]>,
}

/// Read singles [A,B,C] and pairs [AB,AC,BC] in siemens, all finite points.
/// Every input must refer to the same corrected port and unchanged linear
/// operating state. Every pair must strictly exceed both singles and not
/// exceed their exact sum. A malformed or individually nonpassive reading
/// returns Err; a set of valid pairs without a common tree returns a report
/// with no prediction. A failed point test does not rule out an uncertain
/// measurement box: even independently rounding a perfect star may break an
/// exact root tie. No least-squares repair, epsilon, or held ABC is used.
pub fn audit_three_leaf_tree(
    singles_s: [f64; 3],
    pairs_s: [f64; 3],
) -> Result<ThreeLeafTreeAudit, String> {
    let fit = |k: usize| {
        let [i, j] = TREE_PAIR_ARMS[k];
        PairFit::new(singles_s[i], singles_s[j], pairs_s[k])
            .map_err(|e| format!("invalid tree pair {}: {e}", ["AB", "AC", "BC"][k]))
    };
    let fits = [fit(0)?, fit(1)?, fit(2)?];
    let mut low = 0;
    for i in 1..3 {
        if fits[i].cmp_root(&fits[low]) == Ordering::Less {
            low = i;
        }
    }
    let minimum_pairs = std::array::from_fn(|i| fits[i].cmp_root(&fits[low]) == Ordering::Equal);
    let count = minimum_pairs.iter().filter(|&&is_min| is_min).count();
    let mut result = ThreeLeafTreeAudit {
        status: ThreeLeafAuditStatus::IncompatibleRoots,
        pair_resistance_ohm: std::array::from_fn(|i| fits[i].resistance()),
        minimum_pairs,
        nested_pair: None,
        common_resistance_ohm: None,
        triple_s: None,
    };
    if count < 2 {
        return Ok(result);
    }

    let nested = minimum_pairs.iter().position(|&is_min| !is_min);
    // In the all-tied case use AB deterministically; any measured pair gives
    // the same exact star conductance. In a nested tree only the actual
    // deeper pair may be collapsed before merging it with the third leaf.
    let combined = nested.unwrap_or(0);
    let [i, j] = TREE_PAIR_ARMS[combined];
    let remaining_single = singles_s[3 - i - j];
    let measured_pair = pairs_s[combined];
    if !fits[low].allows(measured_pair) || !fits[low].allows(remaining_single) {
        result.status = ThreeLeafAuditStatus::IncompatiblePole;
        return Ok(result);
    }
    result.triple_s = Some(fits[low].merged(measured_pair, remaining_single)?);
    result.common_resistance_ohm = Some(result.pair_resistance_ohm[low]);
    result.nested_pair = nested;
    result.status = if nested.is_some() {
        ThreeLeafAuditStatus::NestedCompatible
    } else {
        ThreeLeafAuditStatus::StarCompatible
    };
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ThreeLeafAuditStatus::*;

    // Certify the directed enclosure of n/d in [1,2), with no rounded
    // reference root or use of production arithmetic.
    fn check_rational(band: [Option<f64>; 2], n: u64, d: u64) {
        let [lo, hi] = band.map(Option::unwrap);
        assert!((1.0..2.0).contains(&lo) && (1.0..2.0).contains(&hi));
        assert!(hi.to_bits() - lo.to_bits() <= 1);
        let scaled = |x: f64| u128::from((x.to_bits() & ((1 << 52) - 1)) + (1 << 52));
        let (n, d) = (u128::from(n) << 52, u128::from(d));
        assert!(scaled(lo) * d <= n);
        assert!(n <= scaled(hi) * d);
    }

    #[test]
    fn all_three_equal_qualifies_and_addition_is_the_zero_path_limit() {
        let z = audit_three_leaf_tree([0.125, 0.25, 0.5], [0.375, 0.625, 0.75]).unwrap();
        assert_eq!(z.status, StarCompatible);
        assert_eq!(z.minimum_pairs, [true; 3]);
        assert_eq!(z.nested_pair, None);
        assert_eq!(z.pair_resistance_ohm, [[Some(0.); 2]; 3]);
        assert_eq!(z.triple_s, Some([Some(0.875); 2]));

        let g = audit_three_leaf_tree([1.; 3], [1.5; 3]).unwrap();
        assert_eq!(g.status, StarCompatible);
        assert_eq!(g.common_resistance_ohm, Some(g.pair_resistance_ohm[0]));
        check_rational(g.triple_s.unwrap(), 9, 5);
    }

    #[test]
    fn all_nested_pair_positions_collapse_the_higher_not_lower_pair() {
        // Every leaf has 1 S. The common path is 1/3 ohm; the nested pair
        // shares 3/5 ohm in total. For all three choices an unrestricted
        // common-star extrapolation (9/5 S) is wrong.
        for deeper in 0..3 {
            let mut pairs = [1.5; 3];
            pairs[deeper] = 1.25;
            let x = audit_three_leaf_tree([1.; 3], pairs).unwrap();
            assert_eq!(x.status, NestedCompatible);
            assert_eq!(x.nested_pair, Some(deeper));
            assert_eq!(x.minimum_pairs, std::array::from_fn(|i| i != deeper));
            check_rational(x.triple_s.unwrap(), 51, 31);
        }
    }

    #[test]
    fn exact_point_ties_need_not_have_identical_inputs() {
        // H_AB has a nonzero fitted radical, R_AC=R_BC=0.
        let x = audit_three_leaf_tree([1., 1.5, 0.25], [2., 1.25, 1.75]).unwrap();
        assert_eq!(x.status, NestedCompatible);
        assert_eq!(x.nested_pair, Some(0));
        assert_eq!(x.common_resistance_ohm, Some([Some(0.); 2]));
        assert_eq!(x.triple_s, Some([Some(2.25); 2]));
    }

    #[test]
    fn high_path_does_not_apply_to_the_unnested_third_leaf() {
        // At R_AB=3/5 ohm the third leaf's conductance 10 S would cross
        // the deembedding pole. It never traverses that segment: R_0=0.
        let x = audit_three_leaf_tree([1., 1., 10.], [1.25, 11., 11.]).unwrap();
        assert_eq!(x.status, NestedCompatible);
        assert_eq!(x.triple_s, Some([Some(11.25); 2]));
    }

    #[test]
    fn two_equal_maxima_or_three_distinct_roots_cannot_form_a_tree() {
        for (pairs, minimum) in [
            ([1.75, 1.5, 1.5], [true, false, false]),
            ([1.25, 1.5, 1.75], [false, false, true]),
        ] {
            let x = audit_three_leaf_tree([1.; 3], pairs).unwrap();
            assert_eq!(x.status, IncompatibleRoots);
            assert_eq!(x.minimum_pairs, minimum);
            assert_eq!(x.nested_pair, None);
            assert_eq!(x.triple_s, None);
            assert_eq!(x.common_resistance_ohm, None);
        }
    }

    #[test]
    fn independent_binary_rounding_is_not_an_exact_tree_witness() {
        // These ratios are exactly the three pair outputs of a 1/2-ohm
        // star for the given dyadic singles. Their separately rounded f64
        // values are different measurements under the point-only contract.
        let x = audit_three_leaf_tree(
            [0.5, 0.75, 0.25],
            [28. / 29., 20. / 31., 52. / 61.],
        ).unwrap();
        assert_eq!(x.status, IncompatibleRoots);
        assert_eq!(x.minimum_pairs, [true, false, false]);
        assert_eq!(x.triple_s, None);
    }

    #[test]
    fn invalid_individual_pairs_do_not_get_a_topology_or_future_triple() {
        for (s, p) in [
            ([1., 1., 0.], [1.5; 3]),
            ([1., f64::NAN, 1.], [1.5; 3]),
            ([1.; 3], [1.5, 1., 1.5]),
            ([1.; 3], [2.5, 1.5, 1.5]),
            ([1.; 3], [1.5, f64::INFINITY, 1.5]),
        ] {
            assert!(audit_three_leaf_tree(s, p).is_err());
        }
    }

    #[test]
    fn target_overflow_is_not_a_missing_prediction() {
        let x = audit_three_leaf_tree([f64::MAX * 0.5; 3], [f64::MAX; 3]).unwrap();
        assert_eq!(x.status, StarCompatible);
        assert_eq!(x.triple_s, Some([Some(f64::MAX), None]));
    }
}
