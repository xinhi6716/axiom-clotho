//! Transfer an independently measured calibration coupon to a different target
//! using a *frozen common* outer partition. The caller must bind every column
//! to its original coupon/target identity, units, branch, and acquisition knot.
//! No target value appears in the calibration input; no cell is refitted.
//!
//! Intersecting each coupon box is a necessary condition, not evidence that one
//! set of physical parameters attains every coupon and target current. The
//! target unions are coordinate projections; retain the cell IDs for joint use.
use crate::{
    iv_inverse_offset_forward::CurrentBound,
    iv_shared_leaf_curve::score_shared_leaf_curve,
};

#[derive(Clone, Debug, PartialEq)]
pub struct CouponLeaf {
    pub cell: usize,
    pub coupon_a: Vec<CurrentBound>,
    pub target_a: Vec<CurrentBound>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CouponConditionStatus {
    /// The training cover had no surviving leaves before seeing the coupon.
    NoTrainingLeaves,
    /// No measured coupon knot. Leave the target projection unchanged.
    Unobserved,
    /// Every training leaf contradicts at least one supplied coupon interval.
    AllContradicted,
    /// An observed coupon knot on at least one retained leaf has a missing wing.
    RetainedUnbounded,
    /// Every observed coupon knot on every retained leaf has two finite wings.
    /// This does NOT state that the target is bounded, or the law identified.
    RetainedFinite,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CouponCoordinate {
    /// Sorted disjoint closed components. None on a lower/upper side means
    /// unbounded on that side; an empty vector means no retained alternatives.
    pub union_a: Vec<CurrentBound>,
    /// Solely a summary: it can fill excluded gaps between components.
    pub hull_a: Option<CurrentBound>,
    /// Sorted contributors for each union component. A contributor intersects
    /// that component but need not cover it. Keep the issued per-leaf boxes.
    pub component_cells: Vec<Vec<usize>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CouponCondition {
    pub status: CouponConditionStatus,
    pub observed_knots: usize,
    pub surviving_cells: Vec<usize>,
    /// Non-vacuous subset with two finite coupon sides at each observed knot.
    pub fully_bounded_cells: Vec<usize>,
    /// (excluded stable cell ID, earliest disjoint coupon knot).
    pub first_disjoint: Vec<(usize, usize)>,
    /// None = no observation; false = every original cell missed this knot.
    pub pointwise_coupon_intersects: Vec<Option<bool>>,
    pub target: Vec<CouponCoordinate>,
}

const MAX_COORDS: usize = 4096;
const MAX_CELLS: usize = 65_536;
// Includes both frozen rosters. Bound temporary coupon copies as well as the
// target provenance in the worst case of all alternatives remaining disjoint.
const MAX_ENTRIES: usize = 1_000_000;

fn valid([lo, hi]: CurrentBound) -> bool {
    lo.map_or(true, f64::is_finite)
        && hi.map_or(true, f64::is_finite)
        && !matches!((lo, hi), (Some(l), Some(h)) if l > h)
}

fn project(mut labeled: Vec<(usize, CurrentBound)>) -> CouponCoordinate {
    labeled.sort_unstable_by(|(a, x), (b, y)| {
        // All present endpoints are already known finite.
        let lower = match (x[0], y[0]) {
            (None, None) => std::cmp::Ordering::Equal,
            (None, Some(_)) => std::cmp::Ordering::Less,
            (Some(_), None) => std::cmp::Ordering::Greater,
            (Some(l), Some(r)) => l.total_cmp(&r),
        };
        lower.then_with(|| a.cmp(b))
    });
    let mut union_a: Vec<CurrentBound> = Vec::new();
    let mut component_cells: Vec<Vec<usize>> = Vec::new();
    for (cell, next) in labeled {
        if let Some(last) = union_a.last_mut() {
            if !matches!((last[1], next[0]), (Some(h), Some(l)) if h < l) {
                last[1] = match (last[1], next[1]) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
                component_cells.last_mut().unwrap().push(cell);
                continue;
            }
        }
        union_a.push(next);
        component_cells.push(vec![cell]);
    }
    for component in &mut component_cells {
        component.sort_unstable();
    }
    let hull_a = union_a.first().zip(union_a.last()).map(|(lo, hi)| [lo[0], hi[1]]);
    CouponCoordinate { union_a, hull_a, component_cells }
}

/// Condition once on finite closed measurement intervals (already containing
/// measurement error), or missing observations. All alternatives must have the
/// full preregistered coupon and target lengths. IDs are intentionally not row
/// positions. All output cell lists are ordered by their original numeric ID.
///
/// A missing coupon wing is not grounds for exclusion, but its opposite finite
/// wing still can contradict a measurement. Missing observations impose no
/// constraint. A partial observation can exclude alternatives, never fill the
/// unobserved knots. With no observations the original target is returned
/// explicitly as *unconditioned*. Rejected cells do not contribute even an
/// unbounded side to that conditional projection. All cells are validated,
/// including those later contradicted by the coupon.
pub fn condition_offset_coupon(
    leaves: &[CouponLeaf],
    observed_a: &[Option<[f64; 2]>],
    target_knots: usize,
) -> Result<CouponCondition, String> {
    if !(1..=MAX_COORDS).contains(&target_knots)
        || !(1..=MAX_COORDS).contains(&observed_a.len())
        || leaves.len() > MAX_CELLS
        || leaves.len().saturating_mul(target_knots + observed_a.len()) > MAX_ENTRIES
    {
        return Err("Invalid coupon/target roster or work budget".into());
    }
    for leaf in leaves {
        if leaf.target_a.len() != target_knots || leaf.target_a.iter().any(|&x| !valid(x)) {
            return Err("Invalid frozen target current interval or target roster".into());
        }
        if leaf.coupon_a.len() != observed_a.len() {
            return Err("Coupon forecast does not cover the observed roster".into());
        }
    }
    // Use the same exact common-cell comparisons as held-curve scoring,
    // but never confuse an unobserved coupon with a positive calibration.
    let coupon: Vec<_> = leaves.iter().map(|l| (l.cell, l.coupon_a.clone())).collect();
    let scored = score_shared_leaf_curve(&coupon, observed_a)?;
    drop(coupon);
    let first_disjoint = scored.first_disjoint.iter()
        .filter_map(|(id, k)| k.map(|k| (*id, k))).collect();
    let observed_knots = scored.observed_knots;
    let fully_bounded_cells = scored.fully_bounded_common_cells;
    let surviving_cells = if observed_knots == 0 {
        scored.first_disjoint.iter().map(|(id, _)| *id).collect()
    } else {
        scored.common_cells
    };
    use CouponConditionStatus::*;
    let status = if leaves.is_empty() {
        NoTrainingLeaves
    } else if observed_knots == 0 {
        Unobserved
    } else if surviving_cells.is_empty() {
        AllContradicted
    } else if fully_bounded_cells.len() < surviving_cells.len() {
        RetainedUnbounded
    } else {
        RetainedFinite
    };
    let retained: Vec<_> = leaves.iter()
        .filter(|l| surviving_cells.binary_search(&l.cell).is_ok()).collect();
    let target = (0..target_knots).map(|k| {
        project(retained.iter().map(|l| (l.cell, l.target_a[k])).collect())
    }).collect();
    Ok(CouponCondition {
        status, observed_knots, surviving_cells, fully_bounded_cells,
        first_disjoint, pointwise_coupon_intersects: scored.pointwise_intersects, target,
    })
}

#[cfg(test)]
mod tests {
    use super::{CouponConditionStatus::*, *};

    fn b(lo: f64, hi: f64) -> CurrentBound { [Some(lo), Some(hi)] }
    fn leaf(cell: usize, coupon_a: &[CurrentBound], target_a: &[CurrentBound]) -> CouponLeaf {
        CouponLeaf { cell, coupon_a: coupon_a.to_vec(), target_a: target_a.to_vec() }
    }

    #[test]
    fn joint_coupon_excludes_cross_knot_splices_without_target_labels() {
        let leaves = [
            leaf(77, &[b(-2., -1.), b(3., 4.)], &[b(0., 1.), [None, None]]),
            leaf(19, &[b(2., 3.), b(-4., -3.)], &[b(8., 9.), b(-2., -2.)]),
        ];
        let r = condition_offset_coupon(&leaves, &[Some([2.,2.]), Some([4.,4.])], 2).unwrap();
        assert_eq!(r.pointwise_coupon_intersects, [Some(true), Some(true)]);
        assert_eq!(r.first_disjoint, [(19, 1), (77, 0)]);
        assert_eq!(r.status, AllContradicted);
        assert!(r.target.iter().all(|c| c.hull_a.is_none() && c.union_a.is_empty() && c.component_cells.is_empty()));
        let p = condition_offset_coupon(&leaves, &[Some([2.,2.]), None], 2).unwrap();
        assert_eq!(p.status, RetainedFinite);
        assert_eq!(p.observed_knots, 1);
        assert_eq!(p.surviving_cells, [19]);
        assert_eq!(p.target[0].union_a, [b(8.,9.)]);
        assert_eq!(p.target[1].hull_a, Some(b(-2.,-2.)));
        assert_eq!(p.first_disjoint, [(77, 0)]);
        assert_eq!(p.pointwise_coupon_intersects, [Some(true), None]);
    }

    #[test]
    fn missing_wings_and_touching_are_not_fabricated_exclusions() {
        let sub = f64::from_bits(1);
        let leaves = [
            leaf(41, &[[None,Some(-0.)]], &[[None,Some(-sub)]]),
            leaf(62, &[[None,None]], &[[Some(sub),None]]),
            leaf(12, &[b(0.,0.)], &[b(-sub,-sub)]),
            leaf(9, &[[Some(sub),None]], &[[None,None]]),
        ];
        let r = condition_offset_coupon(&leaves, &[Some([0.,0.])], 1).unwrap();
        assert_eq!(r.status, RetainedUnbounded);
        assert_eq!(r.surviving_cells, [12,41,62]);
        assert_eq!(r.fully_bounded_cells, [12]);
        assert_eq!(r.first_disjoint, [(9,0)]);
        assert_eq!(r.target[0].union_a, [[None,Some(-sub)], [Some(sub),None]]);
        assert_eq!(r.target[0].component_cells, [vec![12,41],vec![62]]);
        assert_eq!(r.target[0].hull_a, Some([None,None])); // cannot fill the gap around zero
        let p = condition_offset_coupon(&leaves, &[None], 1).unwrap();
        assert_eq!(p.status, Unobserved);
        assert_eq!(p.surviving_cells, [9,12,41,62]);
        assert!(p.fully_bounded_cells.is_empty());
        assert_eq!(p.target[0].union_a, [[None,None]]);
        assert_eq!(p.target[0].component_cells, [vec![9,12,41,62]]);
    }

    #[test]
    fn empty_training_cover_and_missing_coupon_and_incompatible_coupon_are_distinct() {
        let empty = condition_offset_coupon(&[], &[None], 2).unwrap();
        assert_eq!(empty.status, NoTrainingLeaves);
        assert_eq!(empty.target.len(),2);
        assert!(empty.target.iter().all(|k| k.union_a.is_empty()));
        let x = [leaf(0, &[b(5.,7.)], &[b(-1.,1.)])];
        assert_eq!(condition_offset_coupon(&x,&[None],1).unwrap().status, Unobserved);
        let r = condition_offset_coupon(&x,&[Some([8.,9.])],1).unwrap();
        assert_eq!((r.status, r.pointwise_coupon_intersects), (AllContradicted, vec![Some(false)]));
    }

    #[test]
    fn malformed_rejected_even_on_an_unobserved_knot_or_excluded_leaf() {
        let good = leaf(1,&[b(1.,2.),b(2.,3.)],&[b(100.,101.)]);
        for bad in [
            leaf(2,&[b(3.,4.),b(0.,-1.)],&[b(0.,0.)]),
            leaf(2,&[b(3.,4.),b(0.,0.)],&[[None,Some(f64::NAN)]]),
            leaf(2,&[b(3.,4.)],&[b(0.,0.)]),
            leaf(2,&[b(3.,4.),b(0.,0.)],&[]),
            good.clone(),
        ] {
            assert!(condition_offset_coupon(&[good.clone(),bad], &[Some([1.,1.]),None], 1).is_err());
        }
        assert!(condition_offset_coupon(&[], &[Some([1.,-1.])], 1).is_err());
        assert!(condition_offset_coupon(&[], &[None],0).is_err());
        assert!(condition_offset_coupon(&[], &[],1).is_err());
        assert!(condition_offset_coupon(&[], &[None],usize::MAX).is_err());
        let too_many = vec![good;25_000];
        assert!(condition_offset_coupon(&too_many, &[None;41],1).is_err());
    }

    #[test]
    fn projection_on_closed_disconnected_sets_equals_concrete_cartesian_witnesses() {
        let bounds = [[None,None], [None,Some(-1.)], b(-1.,-1.), b(0.,1.), [Some(1.),None]];
        let obs = [None, Some([-1.,0.]), Some([0.,0.]), Some([1.,1.])];
        let points = [-2.,-1.,0.,1.,2.];
        let contains = |a:CurrentBound, x:f64| a[0].map_or(true,|lo| lo<=x) && a[1].map_or(true,|hi| x<=hi);
        for (ai,&a) in bounds.iter().enumerate() { for (bi,&b_) in bounds.iter().enumerate() {
        for (ci,&c) in bounds.iter().enumerate() { for (di,&d) in bounds.iter().enumerate() {
            let leaves = [
                leaf(8, &[a,b_], &[bounds[(ai+ci)%5], bounds[(ai+di)%5]]),
                leaf(2, &[c,d], &[bounds[(bi+di)%5], bounds[(bi+ci)%5]]),
            ];
            for &x in &obs { for &y in &obs {
                let labels = [x,y];
                let r = condition_offset_coupon(&leaves,&labels,2).unwrap();
                let mut viable = Vec::new();
                for l in leaves.iter().rev() {
                    let accept = points.iter().any(|&p| points.iter().any(|&q| {
                        [p,q].iter().enumerate().all(|(k,&v)| contains(l.coupon_a[k],v) &&
                            labels[k].map_or(true,|[lo,hi]| lo<=v && v<=hi))
                    }));
                    if accept { viable.push(l); }
                }
                assert_eq!(r.surviving_cells, viable.iter().map(|l|l.cell).collect::<Vec<_>>());
                for (k,u) in r.target.iter().enumerate() {
                    for t in points {
                        assert_eq!(u.union_a.iter().any(|&v|contains(v,t)), viable.iter().any(|l|contains(l.target_a[k],t)));
                    }
                    let mut ids:Vec<_>=u.component_cells.iter().flatten().copied().collect();
                    ids.sort_unstable();
                    assert_eq!(ids,r.surviving_cells);
                }
                let rev = [leaves[1].clone(),leaves[0].clone()];
                assert_eq!(r,condition_offset_coupon(&rev,&labels,2).unwrap());
            }}
        }}}}
    }
}
