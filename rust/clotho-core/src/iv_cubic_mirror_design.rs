//! Exact finite-target experiment design for a signed four-level fixture.
//! Bounded fourth derivative is in the normalized coordinate, not clock time.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeSet;

fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}
pub(crate) fn absolute(v: &Rat) -> Rat {
    v.clone().max(n(0).sub(v))
}

pub(crate) struct Contract {
    pub(crate) targets: Vec<Rat>,
    pub(crate) errors: [Rat; 4],
    pub(crate) fourth: Rat,
}
impl Contract {
    pub(crate) fn new(
        targets: &[Fraction],
        errors: [Fraction; 4],
        fourth: Fraction,
    ) -> Result<Self, &'static str> {
        if !(1..=64).contains(&targets.len()) {
            return Err("require 1..64 finite grid targets");
        }
        let targets = targets
            .iter()
            .copied()
            .map(f)
            .collect::<Result<Vec<_>, _>>()?;
        if targets.iter().any(|x| absolute(x) > n(1))
            || targets.iter().collect::<BTreeSet<_>>().len() != targets.len()
        {
            return Err("require unique normalized targets in [-1,1]");
        }
        let errors = [f(errors[0])?, f(errors[1])?, f(errors[2])?, f(errors[3])?];
        let fourth = f(fourth)?;
        if errors.iter().any(|e| *e < n(0)) || fourth < n(0) {
            return Err("hard absolute bounds must be nonnegative");
        }
        Ok(Self {
            targets,
            errors,
            fourth,
        })
    }
}

pub(crate) struct Nodes {
    pub(crate) knots: [Rat; 4],
    denom: [Rat; 4],
}
impl Nodes {
    pub(crate) fn new(r: &Rat) -> Result<Self, &'static str> {
        if *r <= n(0) || *r >= n(1) {
            return Err("require 0 < mirror radius < 1");
        }
        let knots = [n(-1), n(1), n(0).sub(r), r.clone()];
        let denom = std::array::from_fn(|i| {
            (0..4)
                .filter(|&j| j != i)
                .fold(n(1), |v, j| v.mul(&knots[i].sub(&knots[j])))
        });
        Ok(Self { knots, denom })
    }
    pub(crate) fn at(&self, x: &Rat, c: &Contract) -> At {
        let deltas: [Rat; 4] = std::array::from_fn(|i| x.sub(&self.knots[i]));
        let weights: [Rat; 4] = std::array::from_fn(|i| {
            (0..4)
                .filter(|&j| j != i)
                .fold(n(1), |v, j| v.mul(&deltas[j]))
                .div(&self.denom[i])
        });
        let product = deltas.iter().fold(n(1), |v, d| v.mul(d));
        let noise = weights
            .iter()
            .zip(c.errors.iter())
            .fold(n(0), |v, (l, e)| v.add(&absolute(l).mul(e)));
        let allowance = absolute(&product).mul(&c.fourth).div(&n(24));
        At {
            weights,
            product,
            radius: noise.add(&allowance),
            noise,
            allowance,
        }
    }
}
pub(crate) struct At {
    pub(crate) weights: [Rat; 4],
    pub(crate) product: Rat,
    pub(crate) noise: Rat,
    pub(crate) allowance: Rat,
    pub(crate) radius: Rat,
}

pub struct Candidate {
    pub radius_cf: Exact,
    pub max_error_cf: Exact,
    pub target_error_cf: Vec<Exact>,
    pub target_read_error_cf: Vec<Exact>,
    pub target_fourth_order_error_cf: Vec<Exact>,
    pub worst_target_indices: Vec<usize>,
}
pub struct Plan {
    pub candidates: Vec<Candidate>,
    pub optimal_radii_cf: Vec<Exact>,
    pub minimax_error_cf: Exact,
}
pub fn design(
    radii: &[Fraction],
    targets: &[Fraction],
    errors: [Fraction; 4],
    fourth: Fraction,
) -> Result<Plan, &'static str> {
    if !(1..=32).contains(&radii.len()) {
        return Err("require 1..32 candidate radii");
    }
    let c = Contract::new(targets, errors, fourth)?;
    let mut tally = Vec::with_capacity(radii.len());
    let mut best: Option<Rat> = None;
    let mut used = BTreeSet::new();
    for r in radii {
        let r = f(*r)?;
        if !used.insert(r.clone()) {
            return Err("duplicate mirror radius");
        }
        let nodes = Nodes::new(&r)?;
        let rows = c
            .targets
            .iter()
            .map(|x| nodes.at(x, &c))
            .collect::<Vec<_>>();
        let peak = rows.iter().map(|at| &at.radius).max().unwrap().clone();
        best = Some(best.map_or_else(|| peak.clone(), |v| v.min(peak.clone())));
        let out = Candidate {
            radius_cf: cf(&r),
            max_error_cf: cf(&peak),
            target_error_cf: rows.iter().map(|a| cf(&a.radius)).collect(),
            target_read_error_cf: rows.iter().map(|a| cf(&a.noise)).collect(),
            target_fourth_order_error_cf: rows.iter().map(|a| cf(&a.allowance)).collect(),
            worst_target_indices: rows
                .iter()
                .enumerate()
                .filter_map(|(i, a)| (a.radius == peak).then_some(i))
                .collect(),
        };
        tally.push((peak, out));
    }
    let best = best.unwrap();
    let optimal = tally
        .iter()
        .filter(|(v, _)| *v == best)
        .map(|(_, r)| r.radius_cf.clone())
        .collect();
    Ok(Plan {
        candidates: tally.into_iter().map(|(_, r)| r).collect(),
        optimal_radii_cf: optimal,
        minimax_error_cf: cf(&best),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_grid_and_cubic_coefficient_have_different_minima() {
        let ans = design(
            &[[1, 3], [1, 2]],
            &[[0, 1], [-3, 4], [3, 4]],
            [[1, 100]; 4],
            [0, 1],
        )
        .unwrap();
        assert_eq!(ans.optimal_radii_cf, vec![cf(&f([1, 3]).unwrap())]);
        assert_eq!(ans.minimax_error_cf, cf(&f([827, 51200]).unwrap()));
        let bounded = design(
            &[[1, 3], [1, 2]],
            &[[0, 1], [-3, 4], [3, 4]],
            [[1, 100]; 4],
            [24, 1],
        )
        .unwrap();
        assert_eq!(bounded.minimax_error_cf, cf(&f([98443, 460800]).unwrap()));
    }
    #[test]
    fn knots_are_exact_and_asymmetric_errors_keep_node_order() {
        let d = design(
            &[[1, 2]],
            &[[1, 2], [-1, 2], [1, 1], [-1, 1]],
            [[1, 1], [2, 1], [3, 1], [4, 1]],
            [900, 1],
        )
        .unwrap();
        assert_eq!(
            d.candidates[0].target_error_cf,
            [4, 3, 2, 1].iter().map(|v| cf(&n(*v))).collect::<Vec<_>>()
        );
        assert_eq!(d.candidates[0].worst_target_indices, vec![0]);
        assert!(design(&[[1, 2], [2, 4]], &[[0, 1]], [[0, 1]; 4], [0, 1]).is_err());
        assert!(design(&[[1, 1]], &[[0, 1]], [[0, 1]; 4], [0, 1]).is_err());
        assert!(design(&[[1, 2]], &[[0, 1], [0, 5]], [[0, 1]; 4], [0, 1]).is_err());
    }
}
