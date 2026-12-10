//! Sharp paired proper-interval-score or absolute-error advantage on one common
//! truth. Unknown truths range over all of R; equal tail slopes cancel.
use crate::{
    iv_affine_gain_target::{band, q, valid_id, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy)]
pub enum Metric {
    Absolute,
    Central(Fraction),
}
#[derive(Clone)]
pub struct Pair {
    pub group: String,
    pub candidate: Band,
    pub baseline: Band,
    /// A qualified, closed interval for the same target for both arms.
    /// None means no information and does not count as a measured outcome.
    pub truth: Option<Band>,
}
pub struct RowBounds {
    pub advantage_cf: [Exact; 2],
    pub truth_witness_cf: [Exact; 2],
    pub decision: &'static str,
}
pub struct Bounds {
    pub rows: Vec<RowBounds>,
    pub groups: usize,
    pub full_roster_advantage_cf: [Exact; 2],
    pub full_roster_decision: &'static str,
}
fn zero() -> Rat {
    Rat::from_i64(0)
}
fn decision(lo: &Rat, hi: &Rat) -> &'static str {
    let z = zero();
    if lo > &z {
        "candidate_strict"
    } else if hi < &z {
        "baseline_strict"
    } else if lo == hi {
        "tie_only"
    } else if lo == &z {
        "candidate_or_tie"
    } else if hi == &z {
        "baseline_or_tie"
    } else {
        "both_signs"
    }
}
fn loss(i: &[Rat; 2], y: &Rat, penalty: &Rat) -> Rat {
    let distance = if y < &i[0] {
        i[0].sub(y)
    } else if y > &i[1] {
        y.sub(&i[1])
    } else {
        zero()
    };
    i[1].sub(&i[0]).add(&penalty.mul(&distance))
}
/// Baseline loss minus candidate loss; positive favors candidate. Average
/// each frozen group's rows first, then weight groups equally. Sharp on a
/// product of declared truth sets only, never an iid/population statement.
pub fn compare(metric: Metric, pairs: &[Pair]) -> Result<Bounds, &'static str> {
    if pairs.is_empty() || pairs.len() > 64 {
        return Err("require 1..64 registered rows");
    }
    let penalty = match metric {
        Metric::Absolute => Rat::from_i64(1),
        Metric::Central(alpha) => {
            let a = q(alpha)?;
            if a <= zero() || a >= Rat::from_i64(1) {
                return Err("require 0 < alpha < 1");
            }
            Rat::from_i64(2).div(&a)
        }
    };
    let mut groups: BTreeMap<&str, (Rat, Rat, i64)> = BTreeMap::new();
    let mut rows = Vec::new();
    for p in pairs {
        if !valid_id(&p.group) {
            return Err("invalid group");
        }
        let c = band(p.candidate)?;
        let b = band(p.baseline)?;
        if matches!(metric, Metric::Absolute) && (c[0] != c[1] || b[0] != b[1]) {
            return Err("absolute error requires point predictions in both arms");
        }
        let mut knots: BTreeSet<Rat> = c.iter().chain(&b).cloned().collect();
        if let Some(t) = p.truth {
            let [lo, hi] = band(t)?;
            knots.retain(|v| v >= &lo && v <= &hi);
            knots.insert(lo);
            knots.insert(hi);
        }
        let mut values = knots
            .into_iter()
            .map(|y| (loss(&b, &y, &penalty).sub(&loss(&c, &y, &penalty)), y));
        let first = values.next().ok_or("no knots")?;
        let (mut lo, mut hi) = (first.clone(), first);
        for v in values {
            if v.0 < lo.0 {
                lo = v.clone();
            }
            if v.0 > hi.0 {
                hi = v;
            }
        }
        rows.push(RowBounds {
            advantage_cf: [cf(&lo.0), cf(&hi.0)],
            truth_witness_cf: [cf(&lo.1), cf(&hi.1)],
            decision: decision(&lo.0, &hi.0),
        });
        let g = groups
            .entry(&p.group)
            .or_insert_with(|| (zero(), zero(), 0));
        g.0 = g.0.add(&lo.0);
        g.1 = g.1.add(&hi.0);
        g.2 += 1;
    }
    let (mut l, mut h) = (zero(), zero());
    for (a, b, k) in groups.values() {
        let denom = Rat::from_i64(*k);
        l = l.add(&a.div(&denom));
        h = h.add(&b.div(&denom));
    }
    let n = Rat::from_i64(groups.len() as i64);
    l = l.div(&n);
    h = h.div(&n);
    Ok(Bounds {
        rows,
        groups: groups.len(),
        full_roster_advantage_cf: [cf(&l), cf(&h)],
        full_roster_decision: decision(&l, &h),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn i(l: i64, h: i64) -> Band {
        [[l, 1], [h, 1]]
    }
    fn f(n: i64, d: i64) -> Exact {
        cf(&q([n, d]).unwrap())
    }
    #[test]
    fn inner_kinks_and_unknown_tails_and_macro_weight() {
        let a = Pair {
            group: "g1".into(),
            candidate: i(0, 1),
            baseline: i(-1, 3),
            truth: Some(i(0, 1)),
        };
        let mut b = a.clone();
        b.truth = Some(i(-1, 3));
        let c = Pair {
            group: "g2".into(),
            candidate: i(1, 2),
            baseline: i(0, 3),
            truth: None,
        };
        let z = compare(Metric::Central([1, 2]), &[a, b, c]).unwrap();
        assert_eq!(z.rows[0].advantage_cf, [f(3, 1), f(3, 1)]);
        assert_eq!(z.rows[1].advantage_cf, [f(-5, 1), f(3, 1)]);
        assert_eq!(z.rows[2].advantage_cf, [f(-2, 1), f(2, 1)]);
        assert_eq!(z.full_roster_advantage_cf, [f(-3, 2), f(5, 2)]);
        assert_eq!(z.full_roster_decision, "both_signs");
    }
    #[test]
    fn integer_grid_independent_both_metrics_finite_and_absent_truth() {
        fn integer_loss(z: [i64; 2], y: i64, factor: i64) -> i64 {
            z[1] - z[0] + factor * (z[0] - y).max(y - z[1]).max(0)
        }
        let all = [[-3, -3], [-3, 0], [-1, 2], [0, 0], [0, 1], [1, 2], [3, 3]];
        let targets = [
            None,
            Some([-5, 5]),
            Some([-3, -2]),
            Some([2, 2]),
            Some([3, 6]),
            Some([-2, 1]),
        ];
        let mut cases = 0;
        for c in all {
            for b in all {
                for truth in targets {
                    for (factor, metric) in [
                        (4, Metric::Central([1, 2])),
                        (3, Metric::Central([2, 3])),
                        (1, Metric::Absolute),
                    ] {
                        if factor == 1 && (c[0] != c[1] || b[0] != b[1]) {
                            continue;
                        }
                        let observation = truth.map(|v| i(v[0], v[1]));
                        let row = Pair {
                            group: "A".into(),
                            baseline: i(b[0], b[1]),
                            candidate: i(c[0], c[1]),
                            truth: observation,
                        };
                        let z = compare(metric, &[row]).unwrap();
                        let [l, h] = truth.unwrap_or([-7, 7]);
                        let vs: Vec<i64> = (l..=h)
                            .map(|y| integer_loss(b, y, factor) - integer_loss(c, y, factor))
                            .collect();
                        assert_eq!(
                            z.full_roster_advantage_cf,
                            [
                                f(*vs.iter().min().unwrap(), 1),
                                f(*vs.iter().max().unwrap(), 1)
                            ]
                        );
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 642);
    }
    #[test]
    fn sign_boundaries_and_validation_use_exact_common_truth() {
        let mut row = Pair {
            group: "A".into(),
            candidate: i(1, 1),
            baseline: i(-1, -1),
            truth: Some(i(0, 3)),
        };
        assert_eq!(
            compare(Metric::Absolute, &[row.clone()])
                .unwrap()
                .full_roster_decision,
            "candidate_or_tie"
        );
        row.truth = Some(i(0, 0));
        assert_eq!(
            compare(Metric::Absolute, &[row.clone()])
                .unwrap()
                .full_roster_decision,
            "tie_only"
        );
        row.truth = Some(i(-1, 0));
        assert_eq!(
            compare(Metric::Absolute, &[row.clone()])
                .unwrap()
                .full_roster_decision,
            "baseline_or_tie"
        );
        row.truth = None;
        row.candidate = i(1, 2);
        assert!(compare(Metric::Absolute, &[row.clone()]).is_err());
        assert!(compare(Metric::Central([2, 2]), &[row.clone()]).is_err());
        row.truth = Some(i(1, 0));
        assert!(compare(Metric::Central([1, 2]), &[row]).is_err());
    }
}
