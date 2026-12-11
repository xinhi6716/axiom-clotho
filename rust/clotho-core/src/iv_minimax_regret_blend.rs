//! Select a frozen curve blend before reveal under one shared affine truth envelope.
#[path = "iv_drop_guarded_regret_blend.rs"]
pub mod operating_drop;

use crate::{
    iv_affine_gain_target::{band, q, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
#[derive(Clone, Copy)]
pub struct Knot {
    pub baseline: Fraction,
    pub candidate: Fraction,
    pub anchor: Fraction,
    pub gain_loading: Fraction,
    pub zero_loading: Fraction,
}
#[derive(Debug)]
pub struct ResultSet {
    pub weight_cf: Exact,
    pub regret_cf: Exact,
    pub fixed_regrets_cf: [Exact; 2],
    pub arm_advantage_cf: [Exact; 2],
    pub regret_witness_cf: [Exact; 2],
    pub regret_witness_arm: &'static str,
    pub curve_cf: Vec<Exact>,
}
fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}

pub fn predict(gain: Band, zero: Band, knots: &[Knot]) -> Result<ResultSet, &'static str> {
    minimize(gain, zero, knots, &[n(0), n(1)]).map(|(_, r)| r)
}

// The stationary points and arm-equality kink are unchanged by a closed
// weight constraint. Its own endpoints must be candidates even if interior.
fn minimize(
    gain: Band,
    zero: Band,
    knots: &[Knot],
    bounds: &[Rat; 2],
) -> Result<(Rat, ResultSet), &'static str> {
    let g = band(gain)?;
    let z = band(zero)?;
    if g[0] <= n(0) || !(2..=128).contains(&knots.len()) {
        return Err("require 2..128 knots and strictly positive gain");
    }
    let mut delta2 = n(0);
    let mut d = [n(0), n(0), n(0)];
    let mut curves = Vec::with_capacity(knots.len());
    for k in knots {
        let b = q(k.baseline)?;
        let c = q(k.candidate)?;
        let s = c.sub(&b);
        delta2 = delta2.add(&s.mul(&s));
        d[0] = d[0].add(&s.mul(&n(2).mul(&q(k.anchor)?).sub(&b).sub(&c)));
        d[1] = d[1].add(&n(2).mul(&s).mul(&q(k.gain_loading)?));
        d[2] = d[2].add(&n(2).mul(&s).mul(&q(k.zero_loading)?));
        curves.push([b, s]);
    }
    let count = n(knots.len() as i64);
    let d = d.map(|x| x.div(&count));
    let delta2 = delta2.div(&count);
    let corner = |upper: bool| {
        [
            g[usize::from((d[1] > n(0)) == upper)].clone(),
            z[usize::from((d[2] > n(0)) == upper)].clone(),
        ]
    };
    let eval = |p: &[Rat; 2]| d[0].add(&d[1].mul(&p[0])).add(&d[2].mul(&p[1]));
    let low = corner(false);
    let high = corner(true);
    let l = eval(&low);
    let u = eval(&high);
    let objective = |w: &Rat| {
        let c = n(1).sub(w);
        let a = n(0).sub(&w.mul(&l));
        let b = c.mul(&u);
        let baseline_witness = a >= b;
        (a.max(b).sub(&delta2.mul(&w.mul(&c))), baseline_witness)
    };
    let mut weights = vec![bounds[0].clone(), bounds[1].clone()];
    if delta2 > n(0) {
        let twice = n(2).mul(&delta2);
        weights.push(delta2.add(&l).div(&twice));
        weights.push(delta2.add(&u).div(&twice));
    }
    if u > l {
        weights.push(u.div(&u.sub(&l)));
    }
    let (e, w, wit) = weights
        .into_iter()
        .filter(|w| bounds[0] <= *w && *w <= bounds[1])
        .map(|w| {
            let (e, b) = objective(&w);
            (e, w, b)
        })
        .min()
        .expect("endpoints are always present");
    let p = if wit { low } else { high };
    let result = ResultSet {
        weight_cf: cf(&w),
        regret_cf: cf(&e),
        fixed_regrets_cf: [cf(&objective(&n(0)).0), cf(&objective(&n(1)).0)],
        arm_advantage_cf: [cf(&l), cf(&u)],
        regret_witness_cf: p.map(|x| cf(&x)),
        regret_witness_arm: if wit { "baseline" } else { "candidate" },
        curve_cf: curves.iter().map(|[b, s]| cf(&b.add(&w.mul(s)))).collect(),
    };
    Ok((w, result))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uncertain_two_arm_blend_quarters_worst_squared_regret() {
        let rows = [Knot {
            baseline: [0, 1],
            candidate: [2, 1],
            anchor: [1, 1],
            gain_loading: [0, 1],
            zero_loading: [1, 1],
        }; 2];
        let s = predict([[1, 1]; 2], [[-1, 1], [1, 1]], &rows).unwrap();
        assert_eq!(s.weight_cf, cf(&n(1).div(&n(2))));
        assert_eq!(s.regret_cf, cf(&n(1)));
        assert_eq!(s.fixed_regrets_cf, [cf(&n(4)), cf(&n(4))]);
    }
    #[test]
    fn a_realizable_intermediate_target_beats_both_frozen_arms() {
        let rows = [Knot {
            baseline: [0, 1],
            candidate: [4, 1],
            anchor: [1, 1],
            gain_loading: [0, 1],
            zero_loading: [0, 1],
        }; 2];
        let s = predict([[1, 1]; 2], [[0, 1]; 2], &rows).unwrap();
        assert_eq!(s.weight_cf, cf(&n(1).div(&n(4))));
        assert_eq!(s.regret_cf, cf(&n(-1)));
        assert_eq!(s.curve_cf, [cf(&n(1)), cf(&n(1))]);
    }
}
