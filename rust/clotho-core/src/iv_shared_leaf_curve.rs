//! Held-curve scoring against a union of cell-specific outer boxes.
//!
//! Keep one training-surviving cell across the entire registered roster. Scoring
//! is separate from prediction: the observation cannot train, prune, or alter
//! any forecast. Intersections only establish *non-exclusion*. Even within one
//! cell the individual brackets can come from incompatible parameter values.

/// The main distinction is between `forall knot, exists cell` (pointwise)
/// and `exists cell, forall observed knot` (common-cell non-exclusion).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SharedCurveStatus {
    NoObservedKnots,
    NoSurvivingLeaves,
    PointwiseContradiction,
    CrossLeafOnly,
    CommonLeafNotExcluded,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SharedCurveScore {
    pub status: SharedCurveStatus,
    pub observed_knots: usize,
    /// Roster order: None = no observation; Some(false) = no cell intersects.
    pub pointwise_intersects: Vec<Option<bool>>,
    /// (cell ID, earliest observed knot with disjoint closed intervals). A
    /// missing index means no contradiction was tested/found, not a fit.
    pub first_disjoint: Vec<(usize, Option<usize>)>,
    /// Non-vacuous common candidates, in ascending cell ID order.
    pub common_cells: Vec<usize>,
    /// Subset with finite lower AND upper predictions at every observed knot.
    /// Neither this list nor common_cells certifies physical attainability.
    pub fully_bounded_common_cells: Vec<usize>,
}

const MAX_KNOTS: usize = 4096;
const MAX_CELLS: usize = 65_536;
const MAX_CELL_KNOTS: usize = 8_000_000;

fn valid_bound([lo, hi]: [Option<f64>; 2]) -> bool {
    lo.map_or(true, f64::is_finite)
        && hi.map_or(true, f64::is_finite)
        && !matches!((lo, hi), (Some(a), Some(b)) if a > b)
}

/// Score frozen, aligned cell forecasts against measured current intervals.
/// Each registered knot is its own coordinate (including equal voltages on a
/// return branch); the caller must align by the original query roster, never
/// by sorting measured currents. `None` in a forecast side is an unbounded
/// wing; `None` in the observation roster means that knot is unobserved.
/// Observation intervals include their supplied measurement error and must be
/// closed and finite. Strict separation is the only contradiction. No
/// arithmetic, interpolation, zero filling, or endpoint tolerance is applied.
///
/// With no observations all candidate lists are empty, not vacuously valid.
/// With no leaves and at least one observation the result is NoSurvivingLeaves.
/// Partial observations can exclude a model, but cannot validate the missing
/// parts of a waveform. An unbounded forecast is never a fabricated zero.
pub fn score_shared_leaf_curve(
    leaves: &[(usize, Vec<[Option<f64>; 2]>)],
    observed_a: &[Option<[f64; 2]>],
) -> Result<SharedCurveScore, String> {
    if !(1..=MAX_KNOTS).contains(&observed_a.len())
        || leaves.len() > MAX_CELLS
        || observed_a.len().saturating_mul(leaves.len()) > MAX_CELL_KNOTS
    {
        return Err("Invalid shared-cell curve roster or scoring budget".into());
    }
    if observed_a.iter().flatten().any(|&[lo, hi]| {
        !lo.is_finite() || !hi.is_finite() || lo > hi
    }) {
        return Err("Observed current interval must be closed and finite".into());
    }
    let mut ordered: Vec<_> = leaves.iter().collect();
    ordered.sort_unstable_by_key(|(id, _)| *id);
    if ordered.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err("Duplicate shared-curve leaf ID".into());
    }

    let observed_knots = observed_a.iter().flatten().count();
    let mut pointwise: Vec<_> = observed_a.iter().map(|o| o.map(|_| false)).collect();
    let mut first_disjoint = Vec::with_capacity(ordered.len());
    let mut common_cells = Vec::new();
    let mut fully_bounded_common_cells = Vec::new();

    for (id, row) in ordered {
        if row.len() != observed_a.len() {
            return Err("Shared-curve leaf does not cover the registered knot roster".into());
        }
        let mut first = None;
        let mut all_bounded = true;
        for (k, (&[lo, hi], obs)) in row.iter().zip(observed_a).enumerate() {
            // Validate even missing or post-contradiction knots: a malformed
            // late value must not silently become either unbounded or accepted.
            if !valid_bound([lo, hi]) {
                return Err("Invalid forecast current interval".into());
            }
            if let Some([a, b]) = *obs {
                let disjoint = lo.is_some_and(|l| l > b) || hi.is_some_and(|h| h < a);
                if disjoint {
                    first.get_or_insert(k);
                } else {
                    pointwise[k] = Some(true);
                }
                all_bounded &= lo.is_some() && hi.is_some();
            }
        }
        first_disjoint.push((*id, first));
        if first.is_none() && observed_knots != 0 {
            common_cells.push(*id);
            if all_bounded {
                fully_bounded_common_cells.push(*id);
            }
        }
    }

    let status = if observed_knots == 0 {
        SharedCurveStatus::NoObservedKnots
    } else if leaves.is_empty() {
        SharedCurveStatus::NoSurvivingLeaves
    } else if pointwise.contains(&Some(false)) {
        SharedCurveStatus::PointwiseContradiction
    } else if common_cells.is_empty() {
        SharedCurveStatus::CrossLeafOnly
    } else {
        SharedCurveStatus::CommonLeafNotExcluded
    };
    Ok(SharedCurveScore {
        status,
        observed_knots,
        pointwise_intersects: pointwise,
        first_disjoint,
        common_cells,
        fully_bounded_common_cells,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use SharedCurveStatus::*;

    fn band(a: f64, b: f64) -> [Option<f64>; 2] {
        [Some(a), Some(b)]
    }

    #[test]
    fn swapped_sign_curves_pass_only_pointwise() {
        // No single one of the two device laws gives (+2,-2) on this
        // two-knot roster. The coordinatewise union accepts both components.
        let leaves = vec![
            (41, vec![band(2., 2.), band(1., 1.)]),
            (9, vec![band(-1., -1.), band(-2., -2.)]),
        ];
        let obs = [Some([2., 2.]), Some([-2., -2.])];
        let r = score_shared_leaf_curve(&leaves, &obs).unwrap();
        assert_eq!(r.status, CrossLeafOnly);
        assert_eq!(r.pointwise_intersects, [Some(true), Some(true)]);
        assert_eq!(r.first_disjoint, [(9, Some(0)), (41, Some(1))]);
        assert!(r.common_cells.is_empty() && r.fully_bounded_common_cells.is_empty());
        let mut reversed = leaves;
        reversed.reverse();
        assert_eq!(r, score_shared_leaf_curve(&reversed, &obs).unwrap());
        let planted = score_shared_leaf_curve(&reversed, &[Some([2., 2.]), Some([1., 1.])]).unwrap();
        assert_eq!(planted.status, CommonLeafNotExcluded);
        assert_eq!(planted.common_cells, [41]);
        assert_eq!(planted.fully_bounded_common_cells, [41]);
    }

    #[test]
    fn missing_data_unbounded_wings_and_finite_boxes_are_distinct() {
        let leaves = [
            (8, vec![band(1., 2.), [None, None], band(0., 0.)]),
            (6, vec![[None, None], band(-1., -1.), [None, Some(0.)]]),
            (4, vec![[Some(2.), None], [None, None], [None, None]]),
        ];
        let obs = [Some([2., 3.]), None, Some([-1., 0.])];
        let r = score_shared_leaf_curve(&leaves, &obs).unwrap();
        assert_eq!(r.status, CommonLeafNotExcluded);
        assert_eq!(r.observed_knots, 2);
        assert_eq!(r.pointwise_intersects, [Some(true), None, Some(true)]);
        assert_eq!(r.first_disjoint, [(4, None), (6, None), (8, None)]);
        assert_eq!(r.common_cells, [4, 6, 8]);
        assert_eq!(r.fully_bounded_common_cells, [8]);
        let r = score_shared_leaf_curve(&leaves, &[None; 3]).unwrap();
        assert_eq!(r.status, NoObservedKnots);
        assert_eq!(r.observed_knots, 0);
        assert_eq!(r.pointwise_intersects, [None; 3]);
        assert!(r.common_cells.is_empty() && r.fully_bounded_common_cells.is_empty());
        let r = score_shared_leaf_curve(&[], &obs).unwrap();
        assert_eq!(r.status, NoSurvivingLeaves);
        assert_eq!(r.pointwise_intersects, [Some(false), None, Some(false)]);
        assert_eq!(score_shared_leaf_curve(&[], &[None]).unwrap().status, NoObservedKnots);
    }

    #[test]
    fn exact_closed_boundary_one_bit_separation_and_multiple_contradictions() {
        let near = f64::from_bits(1);
        let large_next = f64::from_bits(f64::MAX.to_bits() - 1);
        let row = vec![band(-near, -0.0), band(large_next, large_next), [None, Some(-near)]];
        let obs = [Some([0.0, near]), Some([f64::MAX, f64::MAX]), Some([-0.0, near])];
        let r = score_shared_leaf_curve(&[(usize::MAX, row)], &obs).unwrap();
        assert_eq!(r.status, PointwiseContradiction);
        assert_eq!(r.pointwise_intersects, [Some(true), Some(false), Some(false)]);
        assert_eq!(r.first_disjoint, [(usize::MAX, Some(1))]);
        assert_eq!(score_shared_leaf_curve(&[(1, vec![[Some(-0.), None]])], &[Some([-1., 0.])]).unwrap().status, CommonLeafNotExcluded);
    }

    #[test]
    fn malformed_never_hidden_by_a_missing_knot_or_earlier_failure() {
        let row = vec![band(1., 2.), band(3., 4.), band(5., 6.)];
        let obs = [Some([7., 8.]), None, Some([7., 8.])];
        assert!(score_shared_leaf_curve(&[(1, row.clone()), (1, row.clone())], &obs).is_err());
        assert!(score_shared_leaf_curve(&[(1, row[..2].to_vec())], &obs).is_err());
        assert!(score_shared_leaf_curve(&[(1, vec![])], &[]).is_err());
        assert!(score_shared_leaf_curve(&[], &vec![None; MAX_KNOTS + 1]).is_err());
        for k in 0..3 {
            for bad in [band(3., 2.), [None, Some(f64::INFINITY)], [Some(f64::NEG_INFINITY), None],
                        [Some(f64::NAN), None], [None, Some(f64::NAN)]] {
                let mut damaged = row.clone();
                damaged[k] = bad;
                assert!(score_shared_leaf_curve(&[(4, damaged)], &obs).is_err());
            }
            for bad in [[3., 2.], [f64::NEG_INFINITY, 0.], [0., f64::INFINITY], [0., f64::NAN]] {
                let mut damaged = obs;
                damaged[k] = Some(bad);
                assert!(score_shared_leaf_curve(&[], &damaged).is_err());
            }
        }
    }

    #[test]
    fn cartesian_integer_oracle_two_cells_two_knots() {
        // Independent finite-world oracle: all endpoints are integral, and
        // [-3,3] contains all observed intervals. Intersections can thus be
        // witnessed by actually enumerating currents, including singletons.
        let pred = [
            [None, None], [None, Some(-1.)], [Some(1.), None],
            band(-2., -2.), band(-1., 1.), band(2., 2.),
        ];
        let obs = [None, Some([-2., -2.]), Some([0., 0.]), Some([1., 2.])];
        let possible = |p: [Option<f64>; 2], y: f64| {
            p[0].map_or(true, |l| y >= l) && p[1].map_or(true, |h| y <= h)
        };
        let observed = |o: Option<[f64; 2]>, y: f64| o.map_or(true, |[l, h]| (l..=h).contains(&y));
        for a in pred { for b in pred { for c in pred { for d in pred {
            let rows = [(17, vec![a, b]), (3, vec![c, d])];
            for x in obs { for y in obs {
                let observations = [x, y];
                let result = score_shared_leaf_curve(&rows, &observations).unwrap();
                let mut any_common = Vec::new();
                let mut any_marginal = [false; 2];
                for (id, row) in rows.iter().rev() {
                    let mut seen = false;
                    for v in -3..=3 { for w in -3..=3 {
                        let (v, w) = (f64::from(v), f64::from(w));
                        if possible(row[0], v) && possible(row[1], w) {
                            let ok = [observed(x, v), observed(y, w)];
                            any_marginal[0] |= ok[0];
                            any_marginal[1] |= ok[1];
                            seen |= ok[0] && ok[1];
                        }
                    }}
                    if seen && (x.is_some() || y.is_some()) { any_common.push(*id); }
                }
                assert_eq!(result.common_cells, any_common);
                assert_eq!(result.pointwise_intersects, [x.map(|_| any_marginal[0]), y.map(|_| any_marginal[1])]);
                let expected = if x.is_none() && y.is_none() { NoObservedKnots }
                    else if !any_marginal[0] || !any_marginal[1] { PointwiseContradiction }
                    else if any_common.is_empty() { CrossLeafOnly }
                    else { CommonLeafNotExcluded };
                assert_eq!(result.status, expected);
            }}
        }}}}
    }
}
