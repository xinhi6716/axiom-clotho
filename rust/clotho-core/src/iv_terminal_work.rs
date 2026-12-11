//! Signed terminal work on a complete chronological V/I grid.
//! V and I are separately linear on each qualified segment; product is quadratic.
use crate::{
    iv_affine_gain_target::{q, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::hull,
};
use std::collections::BTreeSet;
type Point = [Rat; 2];
#[derive(Clone, Copy)]
pub struct Knot {
    pub bias_uv: i64,
    pub tick: i64,
    pub origin: Fraction,
    pub gain_loading: Fraction,
    pub zero_loading: Fraction,
    pub residual_radius: Fraction,
}
pub struct Witness {
    pub gain_zero_cf: [Exact; 2],
    pub currents_cf: Vec<Exact>,
    pub work_j_cf: Exact,
}
pub struct Work {
    pub work_j_cf: [Exact; 2],
    pub independent_knots_work_j_cf: [Exact; 2],
    pub coefficients_j_per_signal_cf: Vec<Exact>,
    pub witnesses: [Witness; 2],
}
fn n(v: i64) -> Rat {
    Rat::from_i64(v)
}
fn abs(v: &Rat) -> Rat {
    if v < &n(0) {
        n(0).sub(v)
    } else {
        v.clone()
    }
}

pub fn predict(
    support: &[[Fraction; 2]],
    rows: &[Knot],
    tick_ns: Fraction,
    microamps: bool,
) -> Result<Work, &'static str> {
    if !(1..=16).contains(&support.len()) || !(2..=128).contains(&rows.len()) {
        return Err("require 1..16 vertices and 2..128 strictly chronological knots");
    }
    let points = support
        .iter()
        .map(|p| Ok([q(p[0])?, q(p[1])?]))
        .collect::<Result<BTreeSet<_>, &str>>()?;
    if points.len() != support.len() || points.iter().any(|v| v[0] <= n(0)) {
        return Err("distinct pairs and positive gain required");
    }
    let poly = hull(points.into_iter().collect());
    let r = rows
        .iter()
        .map(|k| {
            Ok([
                q(k.origin)?,
                q(k.gain_loading)?,
                q(k.zero_loading)?,
                q(k.residual_radius)?,
            ])
        })
        .collect::<Result<Vec<_>, &str>>()?;
    if r.iter().any(|k| k[3] < n(0)) {
        return Err("hard residual radii must be nonnegative");
    }
    let grid: Vec<_> = rows.iter().map(|k| (k.bias_uv, k.tick)).collect();
    integrate(&poly, &r, &grid, tick_ns, microamps)
}

/// Shared exact support-function calculation. Points are a validated, nonempty
/// convex hull; the fourth row component is the attained Cartesian error radius.
pub(crate) fn integrate(
    poly: &[Point],
    r: &[[Rat; 4]],
    grid: &[(i64, i64)],
    tick_ns: Fraction,
    microamps: bool,
) -> Result<Work, &'static str> {
    if grid.len() != r.len() || grid.len() < 2 || grid.windows(2).any(|w| w[0].1 >= w[1].1) {
        return Err("complete matching grid with strictly increasing acquisition ticks required");
    }
    let s = q(tick_ns)?;
    if s <= n(0) {
        return Err("tick duration must be positive");
    }
    let six = n(6);
    let seconds = s.div(&n(1_000_000_000));
    let unit = seconds
        .div(&n(1_000_000))
        .div(&n(if microamps { 1_000_000 } else { 1 }));
    let mut coeff = vec![n(0); grid.len()];
    for (i, p) in grid.windows(2).enumerate() {
        let len = n(p[1].1).sub(&n(p[0].1));
        let a = n(p[0].0);
        let b = n(p[1].0);
        let h = unit.mul(&len).div(&six);
        coeff[i] = coeff[i].add(&h.mul(&n(2).mul(&a).add(&b)));
        coeff[i + 1] = coeff[i + 1].add(&h.mul(&a.add(&n(2).mul(&b))));
    }
    let center = |k: &[Rat; 4], p: &Point| k[0].add(&k[1].mul(&p[0])).add(&k[2].mul(&p[1]));
    let radius = r
        .iter()
        .zip(&coeff)
        .fold(n(0), |a, (k, w)| a.add(&abs(w).mul(&k[3])));
    let joint = |p: &Point| {
        r.iter()
            .zip(&coeff)
            .fold(n(0), |a, (k, w)| a.add(&center(k, p).mul(w)))
    };
    let mut candidates = poly.iter().map(|p| (joint(p), p));
    let first = candidates.next().expect("nonempty hull");
    let (lo, hi) = candidates.fold((first.clone(), first), |(lo, hi), x| {
        (
            if x.0 < lo.0 { x.clone() } else { lo },
            if x.0 > hi.0 { x } else { hi },
        )
    });
    let left = lo.0.sub(&radius);
    let right = hi.0.add(&radius);
    let mut individual = [n(0), n(0)];
    for (k, w) in r.iter().zip(&coeff) {
        let first = center(k, &poly[0]).mul(w);
        let (a, b) = poly[1..]
            .iter()
            .map(|p| center(k, p).mul(w))
            .fold((first.clone(), first), |(a, b), v| {
                (a.min(v.clone()), b.max(v))
            });
        let e = abs(w).mul(&k[3]);
        individual[0] = individual[0].add(&a.sub(&e));
        individual[1] = individual[1].add(&b.add(&e));
    }
    let witness = |p: &Point, j: &Rat, upper: bool| {
        let currents = r
            .iter()
            .zip(&coeff)
            .map(|(k, w)| {
                let c = center(k, p);
                if w == &n(0) {
                    c
                } else if (w > &n(0)) == upper {
                    c.add(&k[3])
                } else {
                    c.sub(&k[3])
                }
            })
            .collect::<Vec<_>>();
        debug_assert_eq!(
            &currents
                .iter()
                .zip(&coeff)
                .fold(n(0), |a, (i, w)| a.add(&i.mul(w))),
            j
        );
        Witness {
            gain_zero_cf: std::array::from_fn(|i| cf(&p[i])),
            currents_cf: currents.iter().map(cf).collect(),
            work_j_cf: cf(j),
        }
    };
    Ok(Work {
        work_j_cf: [cf(&left), cf(&right)],
        independent_knots_work_j_cf: individual.map(|x| cf(&x)),
        coefficients_j_per_signal_cf: coeff.iter().map(cf).collect(),
        witnesses: [witness(lo.1, &left, false), witness(hi.1, &right, true)],
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn k(bias_uv: i64, tick: i64, c: i64, u: i64) -> Knot {
        Knot {
            bias_uv,
            tick,
            origin: [c, 1],
            gain_loading: [u, 1],
            zero_loading: [0, 1],
            residual_radius: [0, 1],
        }
    }
    #[test]
    fn lifted_family_uses_scaled_cartesian_radius_and_one_shared_gain() {
        use crate::iv_curve_plane::{Family, Knot as Fk};
        let f = |scale| Fk {
            base: [0, 1],
            gain_loading: [1, 1],
            zero_loading: [0, 1],
            scale: [scale, 1],
        };
        let x = Family::new(&[[[1, 1], [0, 1]], [[2, 1], [0, 1]]], &[f(1), f(3)], [2, 1]).unwrap();
        let t = [(-1_000_000, 0), (1_000_000, 1)];
        let w = x.terminal_work(&t, [1_000_000_000, 1], false).unwrap();
        let e = |v, d| cf(&n(v).div(&n(d)));
        assert_eq!(w.work_j_cf, [e(-4, 3), e(4, 3)]);
        assert_eq!(w.independent_knots_work_j_cf, [e(-3, 2), e(3, 2)]);
        assert_eq!(w.witnesses[0].currents_cf, vec![e(3, 1), e(-5, 1)]);
        assert_eq!(
            x.terminal_work(&t, [1_000_000_000, 1], true)
                .unwrap()
                .work_j_cf,
            [e(-1, 750_000), e(1, 750_000)]
        );
        assert!(x.terminal_work(&t[..1], [1, 1], false).is_err());
    }
    #[test]
    fn linearly_ramped_voltage_times_linearly_ramped_current_is_quadratic() {
        let p = [[[1, 1], [0, 1]]];
        let a = predict(
            &p,
            &[k(0, 0, 0, 0), k(1_000_000, 1, 1, 0)],
            [1_000_000_000, 1],
            false,
        )
        .unwrap();
        let j = cf(&n(1).div(&n(3)));
        assert_eq!(a.work_j_cf, [j.clone(), j]);
    }
    #[test]
    fn common_gain_cancels_but_independent_knots_admit_false_signed_work() {
        let p = [[[1, 1], [0, 1]], [[2, 1], [0, 1]]];
        let a = predict(
            &p,
            &[k(-1_000_000, 0, 0, 1), k(1_000_000, 1, 0, 1)],
            [1_000_000_000, 1],
            false,
        )
        .unwrap();
        assert_eq!(a.work_j_cf, [cf(&n(0)), cf(&n(0))]);
        assert_eq!(
            a.independent_knots_work_j_cf,
            [cf(&n(-1).div(&n(6))), cf(&n(1).div(&n(6)))]
        );
    }
}
