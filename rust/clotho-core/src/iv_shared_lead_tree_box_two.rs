//! Sharp two-pair forecasts with bounded pair readings and fixed singletons.
//!
//! The three positive singleton conductances are **exact**. Two independently
//! bounded pair readings may vary anywhere in their supplied closed boxes.
//! Branch identities, background correction, common terminal bias, unchanged
//! ohmic states, open inactive leaves and the passive three-leaf tree family
//! are required just as for the point solver. No probability distribution,
//! tolerance, singleton uncertainty or hard-bound calibration is inferred.
use crate::iv_shared_lead_heterogeneous::{PairFit, PairFitBox};
use crate::iv_shared_lead_tree::{TreeSupport, TREE_PAIR_ARMS};
use std::cmp::Ordering;

type Directed = [Option<f64>; 2];

#[derive(Clone, Debug, PartialEq)]
pub struct TwoPairBoxForecast {
    pub omitted_pair_slot: usize,
    /// Unique deeper, measured pair if forced over the *entire* box.
    pub forced_nested_pair_slot: Option<usize>,
    /// An actual exact equality can occur somewhere inside the pair boxes.
    pub tie_possible: bool,
    /// Each encloses one exact endpoint of the attained common-path R range.
    pub common_lower_ohm: Directed,
    pub common_upper_ohm: Directed,
    /// Sharp marginal ranges. Their Cartesian product is not a joint forecast:
    /// a missing-pair value and a triple must use the same physical tree.
    pub triple_s: TreeSupport,
    pub omitted_pair_s: TreeSupport,
}

struct Reading {
    slot: usize,
    inverse: PairFitBox,
}

struct Corner<'a> {
    trunk: &'a PairFit,
    group_s: f64,
    last_s: f64,
}

// At low measured p, the pair's shared resistance is at its HIGH end.
// Either choice of group at an exact tie produces the same star value.
fn corner<'a>(singles: &[f64; 3], a: &'a Reading, b: &'a Reading, high_p: bool) -> Corner<'a> {
    let (ra, rb) = if high_p {
        (&a.inverse.lo, &b.inverse.lo)
    } else {
        (&a.inverse.hi, &b.inverse.hi)
    };
    let (trunk, nested) = if ra.cmp_root(rb) == Ordering::Greater { (rb, a) } else { (ra, b) };
    let [i, j] = TREE_PAIR_ARMS[nested.slot];
    Corner {
        trunk,
        group_s: nested.inverse.pair_s[usize::from(high_p)],
        last_s: singles[3 - i - j],
    }
}

/// Supply pair slots [AB, AC, BC], exactly one absent. Each observed pair
/// interval must satisfy max(s_i,s_j) < p_lo <= p_hi <= s_i+s_j including
/// an exact upper-additivity check. A partially qualified interval is an
/// error, not silently clipped to fit the assumed circuit.
///
/// Write M_r(x,y) for the conductance obtained by merging terminal x,y with
/// common resistance r. It increases in x,y and decreases in r. On either
/// side of the two-root tie, the ordinary point forecast merges the larger
/// root's measured pair with the remaining singleton at the smaller root.
/// Increasing a pair reading either increases this merged operand, or reduces
/// the common r; the two formulas meet at the star on the tie. Thus their
/// continuous representative has attained extremes at low/low and high/high.
///
/// A tie additionally allows a deeper *hidden* pair. Its triple lower limit
/// (not attained) is the greater of the two measured pairs at this tie. This
/// limit decreases as the common tied resistance increases, so its infimum
/// uses the largest feasible tied resistance. Each extra interval reaches its
/// representative star value; the union is connected. Compare that infimum
/// to the ordinary low/low forecast exactly; equality remains attained.
pub fn forecast_two_pair_boxes(
    singles_s: [f64; 3],
    pairs_s: [Option<[f64; 2]>; 3],
) -> Result<TwoPairBoxForecast, String> {
    let mut measured = Vec::with_capacity(2);
    for (slot, p) in pairs_s.into_iter().enumerate() {
        if let Some(p) = p {
            let [i, j] = TREE_PAIR_ARMS[slot];
            let inverse = PairFitBox::new(singles_s[i], singles_s[j], p)
                .map_err(|e| format!("invalid tree pair box {}: {e}", ["AB", "AC", "BC"][slot]))?;
            measured.push(Reading { slot, inverse });
        }
    }
    let [a, b] = &measured[..] else {
        return Err("forecasting requires exactly two pair boxes and one omitted pair".into());
    };
    let omitted = 3 - a.slot - b.slot;
    let [m, n] = TREE_PAIR_ARMS[omitted];

    let forced = if a.inverse.hi.cmp_root(&b.inverse.lo) == Ordering::Less {
        Some(b.slot)
    } else if b.inverse.hi.cmp_root(&a.inverse.lo) == Ordering::Less {
        Some(a.slot)
    } else {
        None
    };
    let tie = forced.is_none(); // an actual intersection of the two inverse intervals
    let low = corner(&singles_s, a, b, false);
    let high = corner(&singles_s, a, b, true);
    let regular_min = low.trunk.merged(low.group_s, low.last_s)?;

    let (triple_lower, triple_closed) = if tie {
        // At the largest feasible tied R (the lesser high root at low/low),
        // both observed pairs share one singleton. The larger of them is
        // exactly M_R(shared, max(exclusive_a, exclusive_b)).
        let shared = singles_s[3 - m - n];
        let larger = singles_s[m].max(singles_s[n]);
        match low.trunk.cmp_merged(low.group_s, low.last_s, shared, larger)? {
            Ordering::Greater => (low.trunk.merged(shared, larger)?, false),
            _ => (regular_min, true),
        }
    } else {
        (regular_min, true)
    };
    let pair_lower = if tie {
        [Some(singles_s[m].max(singles_s[n])); 2]
    } else {
        low.trunk.merged(singles_s[m], singles_s[n])?
    };
    Ok(TwoPairBoxForecast {
        omitted_pair_slot: omitted,
        forced_nested_pair_slot: forced,
        tie_possible: tie,
        common_lower_ohm: high.trunk.resistance(),
        common_upper_ohm: low.trunk.resistance(),
        triple_s: TreeSupport {
            lower_s: triple_lower,
            upper_s: high.trunk.merged(high.group_s, high.last_s)?,
            lower_attained: triple_closed,
            upper_attained: true,
        },
        omitted_pair_s: TreeSupport {
            lower_s: pair_lower,
            upper_s: high.trunk.merged(singles_s[m], singles_s[n])?,
            lower_attained: !tie,
            upper_attained: true,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_shared_lead_tree::forecast_shared_lead_tree;

    fn at(x: f64) -> Option<[f64; 2]> { Some([x; 2]) }
    fn exact(s: &TreeSupport, lo: f64, hi: f64, lower_attained: bool) {
        assert_eq!(s.lower_s, [Some(lo); 2]);
        assert_eq!(s.upper_s, [Some(hi); 2]);
        assert_eq!(s.lower_attained, lower_attained);
        assert!(s.upper_attained);
    }

    #[test]
    fn a_tie_extends_the_lower_edge_but_does_not_always_open_it() {
        let f = forecast_two_pair_boxes(
            [1., 2., 1.], [Some([2.5, 3.]), at(2.), None]
        ).unwrap();
        assert!(f.tie_possible);
        assert_eq!(f.forced_nested_pair_slot, None);
        exact(&f.triple_s, 3., 4., false);
        exact(&f.omitted_pair_s, 2., 3., false);
        // At q=AC=.375 and r=0, the regular min is p_lo+.125;
        // the open tie limit is 1.25. Below OR equal is really attained.
        for (p, lower, closed) in [
            (1.03125, 1.15625, true), (1.125, 1.25, true), (1.1875, 1.25, false),
        ] {
            let g = forecast_two_pair_boxes(
                [0.25, 1., 0.125], [Some([p, 1.25]), at(0.375), None]
            ).unwrap();
            assert!(g.tie_possible);
            exact(&g.triple_s, lower, 1.375, closed);
            exact(&g.omitted_pair_s, 1., 1.125, false);
        }
    }

    #[test]
    fn distinct_exact_lower_edges_can_have_identical_rounding_brackets() {
        // At r=1/30 the 10 S AC pair fixes the two candidates for the lower
        // triple to M_r(p_lo,2) and M_r(9,8)=305/23. They cross when
        // p_lo=666/53. The adjacent p_lo values straddle that rational, yet
        // BOTH candidates have exactly the same *directed binary64 display*.
        let lo = 12.566037735849056f64;
        let hi = f64::from_bits(lo.to_bits()+1);
        let run = |p| forecast_two_pair_boxes([9., 8., 2.], [Some([p, 14.]), at(10.), None]).unwrap();
        let f = run(lo);
        let g = run(hi);
        assert!(f.tie_possible && g.tie_possible);
        assert!(f.triple_s.lower_attained && !g.triple_s.lower_attained);
        assert_eq!(f.triple_s.lower_s, g.triple_s.lower_s);
        assert_ne!(f.triple_s.lower_s[0], f.triple_s.lower_s[1]);
    }

    #[test]
    fn disjoint_roots_force_measured_pair_and_closed_regular_extrema() {
        let s = [0.25, 1., 0.125];
        let f = forecast_two_pair_boxes(s, [Some([1.03125,1.1875]), at(0.375), None]).unwrap();
        assert!(!f.tie_possible);
        assert_eq!(f.forced_nested_pair_slot, Some(0));
        assert_eq!(f.omitted_pair_slot, 2);
        exact(&f.triple_s, 1.15625, 1.3125, true);
        exact(&f.omitted_pair_s, 1.125, 1.125, true);
        assert_eq!(f.common_lower_ohm, [Some(0.); 2]);
        assert_eq!(f.common_upper_ohm, [Some(0.); 2]);
    }

    #[test]
    fn zero_width_boxes_reduce_to_the_exact_point_contract() {
        for pairs in [
            [Some(1.5), Some(1.25), None],
            [Some(1.5), None, Some(1.5)],
            [None, Some(2.), Some(1.75)],
        ] {
            let point = forecast_shared_lead_tree([1.; 3], pairs).unwrap();
            let envelope = forecast_two_pair_boxes([1.; 3], pairs.map(|x| x.map(|v|[v;2]))).unwrap();
            assert_eq!(envelope.forced_nested_pair_slot, point.forced_nested_pair_slot);
            assert_eq!(envelope.omitted_pair_slot, point.omitted_pair_slot);
            assert_eq!(envelope.triple_s, point.triple_s);
            assert_eq!(envelope.omitted_pair_s, point.omitted_pair_s);
            assert_eq!(envelope.common_lower_ohm, point.common_resistance_ohm);
            assert_eq!(envelope.common_upper_ohm, point.common_resistance_ohm);
        }
    }

    #[test]
    fn malformed_or_partially_qualified_boxes_are_not_fitted() {
        for ps in [
            [None, None, at(1.5)], [at(1.5); 3],
            [Some([1.,1.5]), at(1.5), None], [Some([1.5,2.25]), at(1.5), None],
            [Some([1.8,1.5]), at(1.5), None], [Some([1.5,f64::NAN]), at(1.5), None],
        ] {
            assert!(forecast_two_pair_boxes([1.;3],ps).is_err());
        }
        assert!(forecast_two_pair_boxes([1.,0.,1.], [at(1.5),at(1.5),None]).is_err());
    }
}
