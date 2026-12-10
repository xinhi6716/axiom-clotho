//! Compare two intervals on each physical row. The same unknown signed offset
//! accounts for all held anchors, including across groups; offsets do not reset.
use crate::{
    iv_affine_gain_target::{band, q, valid_id, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::{BTreeMap, BTreeSet};

pub struct Row {
    pub group: String,
    pub baseline: Band,
    pub candidate: Band,
    pub anchor: Fraction,
    pub loading: Fraction,
}
pub struct Witness {
    pub offset_cf: Exact,
    pub truths_cf: Vec<Exact>,
    pub advantage_cf: Exact,
}
pub struct Score {
    pub groups: usize,
    /// Number of distinct offsets actually examined, including range endpoints.
    pub kink_count: usize,
    pub coupled_advantage_cf: [Exact; 2],
    pub independent_advantage_cf: [Exact; 2],
    pub decision: &'static str,
    pub witnesses: [Witness; 2],
}

struct ArmPair {
    baseline: [Rat; 2],
    candidate: [Rat; 2],
    a: Rat,
    w: Rat,
    divisor: Rat,
}
impl ArmPair {
    fn truth(&self, b: &Rat) -> Rat {
        self.a.add(&self.w.mul(b))
    }
    fn advantage(&self, y: &Rat, penalty: &Rat) -> Rat {
        interval_advantage(&self.baseline, &self.candidate, y, penalty)
    }
}

pub(crate) fn interval_advantage(
    baseline: &[Rat; 2],
    candidate: &[Rat; 2],
    y: &Rat,
    penalty: &Rat,
) -> Rat {
    let loss = |v: &[Rat; 2]| {
        let dist = if y < &v[0] {
            v[0].sub(y)
        } else if y > &v[1] {
            y.sub(&v[1])
        } else {
            Rat::from_i64(0)
        };
        v[1].sub(&v[0]).add(&penalty.mul(&dist))
    };
    loss(baseline).sub(&loss(candidate))
}

pub(crate) fn rank(lo: &Rat, hi: &Rat) -> &'static str {
    let z = Rat::from_i64(0);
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

/// The score difference is continuous piecewise affine in b, with possible
/// kinks only where one row's affine truth meets a predicted interval endpoint.
/// Thus two included hard offset limits and the attained kinks are sufficient.
/// Equal-group weighting is fixed before maximization; never average the
/// independently extremized rows and call that a single common witness.
pub fn compare(offset: Band, alpha: Fraction, rows: &[Row]) -> Result<Score, &'static str> {
    let [lo, hi] = band(offset)?;
    let alpha = q(alpha)?;
    let z = Rat::from_i64(0);
    if rows.is_empty() || rows.len() > 64 || alpha <= z || alpha >= Rat::from_i64(1) {
        return Err("require 1..64 rows and 0 < alpha < 1");
    }
    let penalty = Rat::from_i64(2).div(&alpha);
    let mut sizes = BTreeMap::new();
    for r in rows {
        if !valid_id(&r.group) {
            return Err("invalid group");
        }
        *sizes.entry(&r.group).or_insert(0i64) += 1;
    }
    let ng = sizes.len() as i64;
    let mut points = BTreeSet::from([lo.clone(), hi.clone()]);
    let mut calibrated = Vec::with_capacity(rows.len());
    let (mut relaxed_low, mut relaxed_high) = (z.clone(), z.clone());
    for row in rows {
        let r = ArmPair {
            baseline: band(row.baseline)?,
            candidate: band(row.candidate)?,
            a: q(row.anchor)?,
            w: q(row.loading)?,
            divisor: Rat::from_i64(sizes[&row.group] * ng),
        };
        let mut local = BTreeSet::from([lo.clone(), hi.clone()]);
        if r.w != z {
            for e in r.baseline.iter().chain(r.candidate.iter()) {
                let b = e.sub(&r.a).div(&r.w);
                if lo <= b && b <= hi {
                    local.insert(b);
                }
            }
        }
        let mut local_values = local.iter().map(|b| r.advantage(&r.truth(b), &penalty));
        let first = local_values.next().expect("closed interval");
        let (mut min, mut max) = (first.clone(), first);
        for value in local_values {
            min = min.min(value.clone());
            max = max.max(value);
        }
        relaxed_low = relaxed_low.add(&min.div(&r.divisor));
        relaxed_high = relaxed_high.add(&max.div(&r.divisor));
        points.extend(local);
        calibrated.push(r);
    }
    let at = |offset: &Rat| {
        calibrated.iter().fold(Rat::from_i64(0), |total, r| {
            total.add(&r.advantage(&r.truth(offset), &penalty).div(&r.divisor))
        })
    };
    let mut iter = points.iter();
    let first = iter.next().expect("offset endpoints");
    let mut low = (at(first), first);
    let mut high = low.clone();
    for off in iter {
        let val = at(off);
        if val < low.0 {
            low = (val.clone(), off);
        }
        if val > high.0 {
            high = (val, off);
        }
    }
    let witness = |(value, off): &(Rat, &Rat)| Witness {
        offset_cf: cf(off),
        truths_cf: calibrated.iter().map(|r| cf(&r.truth(off))).collect(),
        advantage_cf: cf(value),
    };
    debug_assert!(relaxed_low <= low.0 && high.0 <= relaxed_high);
    Ok(Score {
        groups: ng as usize,
        kink_count: points.len(),
        coupled_advantage_cf: [cf(&low.0), cf(&high.0)],
        independent_advantage_cf: [cf(&relaxed_low), cf(&relaxed_high)],
        decision: rank(&low.0, &high.0),
        witnesses: [witness(&low), witness(&high)],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn b(l: i64, h: i64) -> Band {
        [[l, 1], [h, 1]]
    }
    fn f(n: i64, d: i64) -> Exact {
        cf(&q([n, d]).unwrap())
    }
    fn r(g: &str, base: [i64; 2], cand: [i64; 2], a: i64, w: i64) -> Row {
        Row {
            group: g.to_string(),
            baseline: b(base[0], base[1]),
            candidate: b(cand[0], cand[1]),
            anchor: [a, 1],
            loading: [w, 1],
        }
    }
    #[test]
    fn signed_loadings_equal_groups_and_interior_extremizer() {
        let rows = [
            r("u", [-4, -2], [-2, 4], 1, -1),
            r("u", [1, 2], [-2, -1], 0, -2),
            r("v", [1, 3], [0, 4], 0, 2),
        ];
        let z = compare(b(-2, 2), [1, 2], &rows).unwrap();
        assert_eq!(z.groups, 2);
        assert_eq!(z.kink_count, 8);
        assert_eq!(z.decision, "candidate_strict");
        assert_eq!(z.coupled_advantage_cf, [f(1, 1), f(4, 1)]);
        assert_eq!(z.independent_advantage_cf, [f(-4, 1), f(8, 1)]);
        assert_eq!(z.witnesses[0].offset_cf, f(-1, 1));
        assert_eq!(z.witnesses[0].truths_cf, vec![f(2, 1), f(2, 1), f(-2, 1)]);
    }
    #[test]
    fn half_grid_without_root_solving_independent_exact_oracle() {
        // Only signed +/-1 and +/-2 integer loadings here. Every possible
        // score kink then lies on this independently chosen half-integer grid.
        let mut seed = 840_404_u64;
        let mut pick = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) % n) as i64
        };
        for _ in 0..192 {
            let mut rows = vec![];
            let mut fixed = vec![];
            for i in 0..3 {
                let mut u = [pick(9) - 4, pick(9) - 4];
                u.sort();
                let mut v = [pick(9) - 4, pick(9) - 4];
                v.sort();
                let a = pick(5) - 2;
                let w = pick(5) - 2;
                rows.push(r(if i < 2 { "a" } else { "b" }, u, v, a, w));
                fixed.push((u, v, a, w));
            }
            let at = |idx: usize, s: i64| {
                let (u, v, a, w) = fixed[idx];
                let twice_y = 2 * a + w * s;
                let twice_loss = |p: [i64; 2]| {
                    2 * (p[1] - p[0]) + 4 * (2 * p[0] - twice_y).max(twice_y - 2 * p[1]).max(0)
                };
                twice_loss(u) - twice_loss(v)
            };
            // s=2*b; eight times the mean of the two group means.
            let sums: Vec<_> = (-4..=4)
                .map(|s| at(0, s) + at(1, s) + 2 * at(2, s))
                .collect();
            let relaxed = |high: bool| {
                (0..3)
                    .map(|i| {
                        let xs: Vec<_> = (-4..=4).map(|s| at(i, s)).collect();
                        (if high {
                            *xs.iter().max().unwrap()
                        } else {
                            *xs.iter().min().unwrap()
                        }) * (if i == 2 { 2 } else { 1 })
                    })
                    .sum::<i64>()
            };
            let z = compare(b(-2, 2), [1, 2], &rows).unwrap();
            assert_eq!(
                z.coupled_advantage_cf,
                [
                    f(*sums.iter().min().unwrap(), 8),
                    f(*sums.iter().max().unwrap(), 8)
                ]
            );
            assert_eq!(
                z.independent_advantage_cf,
                [f(relaxed(false), 8), f(relaxed(true), 8)]
            );
        }
    }
    #[test]
    fn zero_loading_singletons_and_malformed_active_inputs() {
        let rows = [r("g", [-2, -1], [1, 2], 0, 0)];
        let z = compare(b(-2, 2), [1, 2], &rows).unwrap();
        assert_eq!(z.coupled_advantage_cf, [f(0, 1), f(0, 1)]);
        assert_eq!(z.kink_count, 2);
        assert_eq!(z.witnesses[0].offset_cf, f(-2, 1));
        assert_eq!(compare(b(0, 0), [1, 4], &rows).unwrap().kink_count, 1);
        assert!(compare(b(0, 1), [1, 1], &rows).is_err());
        assert!(compare(b(1, 0), [1, 2], &rows).is_err());
    }
}
