//! Choose a *single* extra scalar calibration measurement before observing it.
//! Bounds for each candidate coupon and the scalar target are aligned to the
//! same frozen parameter cells. This ranks outer-box ambiguity, not expected
//! error, probabilities, or realized performance on a held device.
use crate::{
    iv_factorial_score::{compare_factorial_intervals, IntervalRelation},
    iv_inverse_offset_forward::CurrentBound,
    saved_mae_lattice::PairedAbsoluteErrorSum,
};
use std::{
    cmp::{Ordering, Reverse},
    collections::BTreeSet,
};

#[derive(Clone, Debug)]
pub struct CouponDesignPoint {
    pub id: String,
    /// The one prospective measurement may err by +/- this absolute amount.
    pub error_a: f64,
    /// One closed interval per cell, in the caller's declared cell order.
    pub coupon_a: Vec<CurrentBound>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CouponDesignStatus {
    Finite,
    Unbounded,
    NoCells,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CouponDesignScore {
    pub id: String,
    pub status: CouponDesignStatus,
    /// Unordered pairs including each cell with itself. A descriptive count,
    /// not a selection criterion: ambiguity of the *target* matters.
    pub compatible_pairs: usize,
    /// Two finite endpoint operands [lo,hi] whose EXACT difference is the
    /// worst remaining diameter. That difference need not fit in binary64.
    /// This span measures diameter; it does not fill gaps in any target set.
    pub worst_target_a: Option<[f64; 2]>,
    /// Cell IDs supplying the lower and upper endpoints. When unbounded, a
    /// repeated ID witnesses an unbounded target in one cell alone.
    pub worst_cells: Option<[usize; 2]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CouponDesignReport {
    pub ranked: Vec<CouponDesignScore>,
    /// All tied finite minimizers, sorted by ID. Empty for unbounded/empty
    /// rosters; ties do not imply that any coupon is informative.
    pub best_ids: Vec<String>,
}

fn valid([lo, hi]: CurrentBound) -> bool {
    lo.map_or(true, f64::is_finite) && hi.map_or(true, f64::is_finite)
        && !matches!((lo, hi), (Some(x), Some(y)) if x > y)
}

// Monotone, total key for finite binary64. Treat the two zero encodings
// identically, including in the endpoint sweep and witness tie breaks.
fn key(x: f64) -> u64 {
    let bits = if x == 0.0 { 0 } else { x.to_bits() };
    if bits >> 63 == 0 {
        bits ^ (1 << 63)
    } else {
        !bits
    }
}

// Compare (a_hi-a_lo) with (b_hi-b_lo) using exact lattice magnitudes.
// Rounding either width can conceal a true ordering or overflow.
fn cmp_width(a: [f64; 2], b: [f64; 2]) -> Ordering {
    let mut sum = PairedAbsoluteErrorSum::default();
    sum.add(a[0], a[0], a[1]);
    sum.add(b[0], b[1], b[0]);
    sum.direction()
}

// Expanding both closed coupon intervals by e can leave an exact gap only
// when both neighboring wings exist and the original gap is strictly >2e.
fn expired(end: Option<f64>, start: Option<f64>, e: f64) -> Result<bool, String> {
    match (end, start) {
        (Some(hi), Some(lo)) if hi < lo => Ok(
            compare_factorial_intervals(hi, e, lo, e)? == IntervalRelation::ObservedAbove,
        ),
        _ => Ok(false),
    }
}

fn score(
    ids: &[usize],
    target: &[CurrentBound],
    design: &CouponDesignPoint,
    unbounded: Option<usize>,
) -> Result<CouponDesignScore, String> {
    let n = ids.len();
    let c = &design.coupon_a;
    let mut starts: Vec<_> = (0..n).collect();
    let mut ends = starts.clone();
    // Adding +/- the same finite e to all boundaries preserves their order.
    // Missing lower is -infinity; missing upper is +infinity.
    starts.sort_unstable_by_key(|&i| (c[i][0].map(key), ids[i]));
    ends.sort_unstable_by_key(|&i| (c[i][1].is_none(), c[i][1].map(key), ids[i]));
    let (mut active, mut cursor, mut pairs) = (0usize, 0usize, 0usize);
    let (mut lows, mut highs) = (BTreeSet::new(), BTreeSet::new());
    let (mut span, mut owners) = (None, None);
    let keys = |i: usize| {
        // Only called on an entirely bounded target roster.
        (
            (key(target[i][0].unwrap()), ids[i], i),
            (Reverse(key(target[i][1].unwrap())), ids[i], i),
        )
    };
    for i in starts {
        while cursor < n && expired(c[ends[cursor]][1], c[i][0], design.error_a)? {
            let old = ends[cursor];
            cursor += 1;
            active -= 1;
            if unbounded.is_none() {
                let (lo, hi) = keys(old);
                lows.remove(&lo);
                highs.remove(&hi);
            }
        }
        // All active expanded coupon intervals and i share a point, not just
        // adjacent neighbors in an overlap chain. At a -infinite starting
        // wing, all of them contain sufficiently small finite observations.
        active += 1;
        pairs += active;
        if unbounded.is_some() {
            continue;
        }
        let (lo, hi) = keys(i);
        lows.insert(lo);
        highs.insert(hi);
        let (_, l_id, l_ix) = *lows.iter().next().unwrap();
        let (_, h_id, h_ix) = *highs.iter().next().unwrap();
        let x = [target[l_ix][0].unwrap(), target[h_ix][1].unwrap()];
        let w = [l_id, h_id];
        if span.map_or(true, |prior| match cmp_width(x, prior) {
            Ordering::Greater => true,
            Ordering::Equal => Some(w) < owners,
            Ordering::Less => false,
        }) {
            span = Some(x);
            owners = Some(w);
        }
    }
    Ok(CouponDesignScore {
        id: design.id.clone(),
        status: if n == 0 {
            CouponDesignStatus::NoCells
        } else if unbounded.is_some() {
            CouponDesignStatus::Unbounded
        } else {
            CouponDesignStatus::Finite
        },
        compatible_pairs: pairs,
        worst_target_a: span,
        worst_cells: unbounded.map(|id| [id, id]).or(owners),
    })
}

/// Minimize the worst target diameter remaining after an as-yet-unseen real
/// scalar coupon reading with bounded additive error. For a cell pair, one
/// reading can admit both iff its expanded closed coupon bands intersect.
/// Each pair's two extreme target values determine its worst possible target
/// separation; taking the maximum over compatible pairs (including self)
/// gives exactly the worst posterior hull diameter in the independent-box
/// relaxation. Correlations inside a cell or other physical constraints may
/// make that upper bound loose. There is no target or coupon label argument.
///
/// We sweep the expanded intervals by their original boundary order without
/// ever rounding an expanded endpoint. O(K n log n) time and O(n) auxiliary
/// space for K candidates and n cells; we never materialize the pairs.
/// Deterministic ties: candidate ID, and then the lexicographically smallest
/// endpoint-owner IDs for equally wide bands. Completely missing coupon
/// evidence is unbounded, not grounds to drop a cell or a possible reading.
pub fn rank_coupon_designs(
    cells: &[usize],
    target_a: &[CurrentBound],
    candidates: &[CouponDesignPoint],
) -> Result<CouponDesignReport, String> {
    if !(1..=256).contains(&candidates.len()) || cells.len() > 65_536
        || cells.len().saturating_mul(candidates.len()) > 2_000_000
        || cells.len() != target_a.len()
    {
        return Err("Invalid coupon design roster size or work budget".into());
    }
    let mut ids = BTreeSet::new();
    if cells.iter().any(|id| !ids.insert(*id)) || target_a.iter().any(|&b| !valid(b)) {
        return Err("Duplicate target cell ID or invalid target interval".into());
    }
    let unbounded = cells.iter().zip(target_a)
        .filter(|(_, b)| b.iter().any(Option::is_none)).map(|(id, _)| *id).min();
    let mut designs = BTreeSet::new();
    for c in candidates {
        if c.id.trim().is_empty() || c.id.len() > 128 || !designs.insert(&c.id)
            || !c.error_a.is_finite() || c.error_a < 0.0
            || c.coupon_a.len() != cells.len() || c.coupon_a.iter().any(|&b| !valid(b))
        {
            return Err("Invalid coupon design ID, error, or aligned interval roster".into());
        }
    }
    let mut ranked: Vec<_> = candidates.iter()
        .map(|c| score(cells, target_a, c, unbounded))
        .collect::<Result<_, _>>()?;
    ranked.sort_by(|a, b| {
        match (a.worst_target_a, b.worst_target_a) {
            (Some(x), Some(y)) => cmp_width(x, y),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        }.then_with(|| a.id.cmp(&b.id))
    });
    let best_ids = ranked[0].worst_target_a.map_or_else(Vec::new, |best| {
        ranked.iter().take_while(|s| s.worst_target_a.is_some_and(|v| cmp_width(v, best).is_eq()))
            .map(|s| s.id.clone()).collect()
    });
    Ok(CouponDesignReport { ranked, best_ids })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(l: f64, h: f64) -> CurrentBound { [Some(l), Some(h)] }
    fn p(x: f64) -> CurrentBound { b(x, x) }
    fn plan(id: &str, e: f64, v: &[CurrentBound]) -> CouponDesignPoint {
        CouponDesignPoint { id: id.into(), error_a: e, coupon_a: v.to_vec() }
    }

    #[test]
    fn rank_the_target_not_the_number_of_indistinguishable_pairs() {
        let t = [p(0.), p(1.), p(2.), p(100.)];
        let a = plan("near-cluster", 0., &[p(0.), p(0.), p(0.), p(1.)]);
        let b = plan("far-cluster", 0., &[p(0.), p(1.), p(2.), p(2.)]);
        let r = rank_coupon_designs(&[8, 3, 7, 9], &t, &[b, a]).unwrap();
        assert_eq!(r.best_ids, ["near-cluster"]);
        assert_eq!(r.ranked[0].compatible_pairs, 7);
        assert_eq!(r.ranked[1].compatible_pairs, 5);
        assert_eq!(r.ranked[0].worst_target_a, Some([0., 2.]));
        assert_eq!(r.ranked[1].worst_target_a, Some([2., 100.]));
        assert_eq!(r.ranked[0].worst_cells, Some([8, 7]));
    }

    #[test]
    fn overlapping_chain_is_not_a_single_conditional_hull_and_self_counts() {
        let r = rank_coupon_designs(
            &[91,11,51], &[b(-1.,0.), p(10.), b(19.,20.)],
            &[plan("chain", 0., &[b(0.,1.),b(1.,2.),b(2.,3.)])],
        ).unwrap();
        let a = &r.ranked[0];
        assert_eq!(a.compatible_pairs, 5);
        assert_eq!(a.worst_target_a, Some([-1.,10.]));
        assert_eq!(a.worst_cells, Some([91,11]));
        let only = rank_coupon_designs(&[2], &[b(-20.,30.)], &[plan("any", 0., &[p(0.)])]).unwrap();
        assert_eq!(only.ranked[0].worst_target_a, Some([-20.,30.]));
        assert_eq!(only.ranked[0].worst_cells, Some([2,2]));
        assert_eq!(only.ranked[0].compatible_pairs, 1);
    }

    #[test]
    fn exact_touch_subnormal_gaps_and_unrepresentable_widths() {
        let tiny = f64::from_bits(1);
        let one = [p(1.), p(0.)];
        let touch = plan("same", 0.5, &one);
        let separate = plan("away", 0.5, &[p(1.), p(-tiny)]);
        let less_than_half = f64::from_bits(0.5f64.to_bits()-1);
        let sub = plan("below", less_than_half, &one);
        let r = rank_coupon_designs(&[0,1], &[p(0.),p(100.)], &[touch,separate,sub]).unwrap();
        assert_eq!(r.best_ids, ["away","below"]);
        assert_eq!(r.ranked.iter().map(|x|x.compatible_pairs).collect::<Vec<_>>(), [2,2,3]);
        let max = f64::MAX;
        let r = rank_coupon_designs(&[7,6], &[p(-max),p(max)], &[
            plan("touch",max,&[p(-max),p(max)]),
            plan("gap",f64::from_bits(max.to_bits()-1),&[p(-max),p(max)]),
        ]).unwrap();
        assert_eq!(r.best_ids, ["gap"]);
        assert_eq!(r.ranked[1].worst_target_a, Some([-max,max]));
        assert_eq!(r.ranked[1].status, CouponDesignStatus::Finite);
        // Rounded values of both finite worst diameters are 1 but the real
        // first diameter is 1+tiny. Target intervals that look tied must not tie.
        let r = rank_coupon_designs(&[2,4,8], &[p(-tiny),p(0.),p(1.)], &[
            plan("a-rounds-to-one",0., &[p(0.),p(1.),p(0.)]),
            plan("z-exact-one",0., &[p(1.),p(0.),p(0.)]),
        ]).unwrap();
        assert_eq!(r.best_ids, ["z-exact-one"]);
        assert_eq!(r.ranked[1].worst_cells, Some([2,8]));
    }

    #[test]
    fn missing_coupon_wings_keep_every_possible_overlap_and_do_not_force_a_hold() {
        let cells = [7, 2, 9, 4];
        let t = [p(-3.),p(1.),p(5.),p(6.)];
        let a = plan("open",0., &[[None,Some(-1.)],[Some(0.),None],p(0.),[None,None]]);
        let r = rank_coupon_designs(&cells,&t,&[a.clone()]).unwrap();
        let x = &r.ranked[0];
        assert_eq!(x.compatible_pairs,8); // four diagonals; 0↔1 misses, 0↔2 misses.
        assert_eq!(x.worst_target_a, Some([-3.,6.]));
        let mut t2=t;
        t2[1]=[Some(2.),None];
        let hold=rank_coupon_designs(&cells,&t2,&[a]).unwrap();
        assert_eq!(hold.ranked[0].status, CouponDesignStatus::Unbounded);
        assert_eq!(hold.ranked[0].worst_cells, Some([2,2]));
        assert!(hold.best_ids.is_empty());
        let empty=rank_coupon_designs(&[],&[],&[plan("a",0.,&[])]).unwrap();
        assert_eq!(empty.ranked[0].status, CouponDesignStatus::NoCells);
        assert!(empty.best_ids.is_empty());
    }

    #[test]
    fn validate_all_rows_before_scoring_including_unbounded_targets() {
        let t=[p(0.)];
        assert!(rank_coupon_designs(&[1],&t,&[]).is_err());
        assert!(rank_coupon_designs(&[1,1],&[p(0.);2],&[plan("a",0.,&[p(2.);2])]).is_err());
        for c in [plan(" ",0.,&t),plan("a",-1.,&t),plan("a",f64::NAN,&t),
                  plan("a",0.,&[]),plan("a",0.,&[b(2.,1.)]),plan("a",0.,&[p(f64::INFINITY)])] {
            assert!(rank_coupon_designs(&[1],&[[None,None]],&[c]).is_err());
        }
        assert!(rank_coupon_designs(&[1],&[p(f64::NAN)],&[plan("a",0.,&t)]).is_err());
        assert!(rank_coupon_designs(&[1],&t,&[plan("a",0.,&t),plan("a",0.,&t)]).is_err());
    }

    #[test]
    fn exhaustive_grid_against_explicit_observation_conditioning() {
        let interval=[p(-1.),p(0.),p(2.),b(-1.,1.),b(0.,2.),[None,Some(0.)],[Some(1.),None],[None,None]];
        let t=[b(-3.,-1.),b(-1.,1.),b(2.,4.)];
        let ids=[9,21,1];
        for x in &interval { for y in &interval { for z in &interval { for twice_e in 0..=3 {
            let coupon=[*x,*y,*z];
            let e=f64::from(twice_e) * 0.5;
            let r=rank_coupon_designs(&ids,&t,&[plan("grid",e,&coupon)]).unwrap();
            let s=&r.ranked[0];
            let mut pairs=BTreeSet::new();
            let mut all=Vec::new();
            // Integer and half-integer endpoints suffice on this exact lattice;
            // extreme centers also cover the two unbounded tails.
            for yy in -12..=12 {
                let m=f64::from(yy)/2.;
                let cell:Vec<_>=coupon.iter().enumerate().filter_map(|(i,&[l,h])|
                    (l.map_or(true,|k|m>=k-e) && h.map_or(true,|k|m<=k+e)).then_some(i)).collect();
                for &i in &cell { for &j in &cell {
                    pairs.insert((i.min(j),i.max(j)));
                    let lo=t[i][0].unwrap(); let hi=t[j][1].unwrap();
                    if hi>=lo {all.push(((hi-lo) as i32,Reverse([ids[i],ids[j]]),[lo,hi]));}
                }}
            }
            let (_,Reverse(owners),span)=all.into_iter().max_by_key(|e|(e.0,e.1)).unwrap();
            assert_eq!((s.compatible_pairs,s.worst_target_a,s.worst_cells),
                       (pairs.len(),Some(span),Some(owners)));
        }}}}
    }

    #[test]
    fn reversed_roster_reordered_plans_and_signed_zero_keep_stable_ties() {
        let t=[p(-0.),p(0.),p(3.),p(3.)];
        let c=[b(-0.,0.);4];
        let a=plan("b",1.,&c);
        let z=plan("a",1.,&c);
        let r=rank_coupon_designs(&[8,1,9,7],&t,&[a.clone(),z.clone()]).unwrap();
        let mut t2=t;t2.reverse();
        let s=rank_coupon_designs(&[7,9,1,8],&t2,&[z,a]).unwrap();
        assert_eq!(r,s);
        assert_eq!(r.best_ids,["a","b"]);
        assert_eq!(r.ranked[0].worst_cells, Some([1,7]));
        assert_eq!(r.ranked[1].compatible_pairs,10);
    }
}
