//! Farthest physically coupled curve determines a robust feasible center.
//! Two affine nuisance factors induce a positive semidefinite Gram metric.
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
    pub origin: Fraction,
    pub gain_loading: Fraction,
    pub zero_loading: Fraction,
}
pub struct ResultSet {
    pub center_cf: [Exact; 2],
    pub support_cf: Vec<[Exact; 2]>,
    pub nominal_mse_cf: Exact,
    pub center_mse_cf: Exact,
    pub center_curve_cf: Vec<Exact>,
    pub nominal_curve_cf: Vec<Exact>,
    pub worst_parameter_cf: [Exact; 2],
    pub worst_curve_cf: Vec<Exact>,
}
fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn enc(p: &Point) -> [Exact; 2] {
    std::array::from_fn(|i| cf(&p[i]))
}
fn diff(a: &Point, b: &Point) -> Point {
    std::array::from_fn(|i| a[i].sub(&b[i]))
}
fn cross(a: &Point, b: &Point) -> Rat {
    a[0].mul(&b[1]).sub(&a[1].mul(&b[0]))
}
fn contains(h: &[Point], p: &Point) -> bool {
    if h.len() == 1 {
        return &h[0] == p;
    }
    if h.len() == 2 {
        return cross(&diff(&h[1], &h[0]), &diff(p, &h[0])) == n(0)
            && (0..2).all(|i| {
                let (l, r) = if h[0][i] < h[1][i] {
                    (&h[0][i], &h[1][i])
                } else {
                    (&h[1][i], &h[0][i])
                };
                l <= &p[i] && &p[i] <= r
            });
    }
    let mut iter = h
        .iter()
        .zip(h.iter().cycle().skip(1))
        .map(|(a, b)| cross(&diff(b, a), &diff(p, a)));
    let edges: Vec<_> = iter.by_ref().take(h.len()).collect();
    edges.iter().all(|v| v >= &n(0)) || edges.iter().all(|v| v <= &n(0))
}

pub fn predict(
    support: &[[Fraction; 2]],
    nominal: [Fraction; 2],
    knots: &[Knot],
) -> Result<ResultSet, &'static str> {
    if !(1..=16).contains(&support.len()) || !(2..=128).contains(&knots.len()) {
        return Err("require 1..16 support vertices and 2..128 knots");
    }
    let points = support
        .iter()
        .map(|p| Ok([q(p[0])?, q(p[1])?]))
        .collect::<Result<BTreeSet<_>, &str>>()?;
    if points.len() != support.len() || points.iter().any(|v| v[0] <= n(0)) {
        return Err("support points must be distinct and gain positive");
    }
    let poly = hull(points.into_iter().collect());
    let nom = [q(nominal[0])?, q(nominal[1])?];
    if !contains(&poly, &nom) {
        return Err("nominal point must be in joint support");
    }
    let rows = knots
        .iter()
        .map(|k| Ok([q(k.origin)?, q(k.gain_loading)?, q(k.zero_loading)?]))
        .collect::<Result<Vec<_>, &str>>()?;
    let mut gram = [n(0), n(0), n(0)];
    for r in &rows {
        gram[0] = gram[0].add(&r[1].mul(&r[1]));
        gram[1] = gram[1].add(&r[1].mul(&r[2]));
        gram[2] = gram[2].add(&r[2].mul(&r[2]));
    }
    let m = n(rows.len() as i64);
    let g = gram.map(|v| v.div(&m));
    let dot = |a: &Point, b: &Point| {
        a[0].mul(&b[0])
            .mul(&g[0])
            .add(&a[0].mul(&b[1]).add(&a[1].mul(&b[0])).mul(&g[1]))
            .add(&a[1].mul(&b[1]).mul(&g[2]))
    };
    let loss = |p: &Point| {
        poly.iter()
            .enumerate()
            .map(|(i, b)| {
                let v = diff(b, p);
                (dot(&v, &v), i)
            })
            .max_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)))
            .expect("nonempty hull")
    };
    let (ln, wn) = loss(&nom);
    let mut best = (ln.clone(), nom.clone(), wn);
    let mut visit = |p: Point| {
        let (v, i) = loss(&p);
        if v < best.0 {
            best = (v, p, i);
        }
    };
    for (i, a) in poly.iter().enumerate() {
        visit(a.clone());
        for (j, b) in poly.iter().enumerate().skip(i + 1) {
            visit(std::array::from_fn(|h| a[h].add(&b[h]).div(&n(2))));
            let u = diff(b, a);
            let uu = dot(&u, &u);
            for c in &poly[j + 1..] {
                let v = diff(c, a);
                let vv = dot(&v, &v);
                let uv = dot(&u, &v);
                let det = uu.mul(&vv).sub(&uv.mul(&uv));
                if det <= n(0) {
                    continue;
                }
                let denom = n(2).mul(&det);
                let s = vv.mul(&uu.sub(&uv)).div(&denom);
                let t = uu.mul(&vv.sub(&uv)).div(&denom);
                if s >= n(0) && t >= n(0) && s.add(&t) <= n(1) {
                    visit(std::array::from_fn(|h| {
                        a[h].add(&u[h].mul(&s)).add(&v[h].mul(&t))
                    }));
                }
            }
        }
    }
    let (lc, p, wi) = best;
    let curve = |p: &Point| {
        rows.iter()
            .map(|r| cf(&r[0].add(&r[1].mul(&p[0])).add(&r[2].mul(&p[1]))))
            .collect()
    };
    Ok(ResultSet {
        center_cf: enc(&p),
        support_cf: poly.iter().map(enc).collect(),
        nominal_mse_cf: cf(&ln),
        center_mse_cf: cf(&lc),
        center_curve_cf: curve(&p),
        nominal_curve_cf: curve(&nom),
        worst_parameter_cf: enc(&poly[wi]),
        worst_curve_cf: curve(&poly[wi]),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn k(g: i64, z: i64) -> Knot {
        Knot {
            origin: [0, 1],
            gain_loading: [g, 1],
            zero_loading: [z, 1],
        }
    }
    #[test]
    fn acute_triangle_requires_three_active_witnesses() {
        let p = [[[1, 1], [0, 1]], [[5, 1], [0, 1]], [[3, 1], [3, 1]]];
        let r = predict(&p, p[0], &[k(1, 0), k(0, 1)]).unwrap();
        assert_eq!(r.center_cf, [cf(&n(3)), cf(&n(5).div(&n(6)))]);
        assert_eq!(r.center_mse_cf, cf(&n(169).div(&n(72))));
        assert_eq!(r.nominal_mse_cf, cf(&n(8)));
    }
    #[test]
    fn degenerate_rank_keeps_common_feasible_center_and_rejects_outside_nominal() {
        let p = [[[1, 1], [-1, 1]], [[3, 1], [1, 1]], [[2, 1], [0, 1]]];
        let r = predict(&p, p[0], &[k(1, 0), k(-1, 0)]).unwrap();
        assert_eq!(r.center_cf, [cf(&n(2)), cf(&n(0))]);
        assert_eq!(r.center_mse_cf, cf(&n(1)));
        assert!(predict(&p, [[2, 1], [1, 1]], &[k(0, 0); 2]).is_err());
        let z = predict(&p, p[0], &[k(0, 0); 2]).unwrap();
        assert_eq!(z.center_cf, enc(&[n(1), n(-1)]));
    }
}
