//! Joint projection of a signed I/V/time trajectory to electrical work and charge.
use crate::{
    iv_affine_gain_target::{q, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::hull,
    iv_terminal_work::Knot,
};
use std::collections::BTreeMap;
type Point = [Rat; 2];
fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn enc(p: Point) -> [Exact; 2] {
    p.map(|x| cf(&x))
}
#[derive(Clone)]
struct State {
    gain: Point,
    residual: Vec<Rat>,
}
pub struct Vertex {
    pub work_charge_cf: [Exact; 2],
    pub gain_zero_cf: [Exact; 2],
    pub currents_cf: Vec<Exact>,
}
pub fn envelope(
    support: &[[Fraction; 2]],
    rows: &[Knot],
    tick_ns: Fraction,
    microamps: bool,
) -> Result<Vec<Vertex>, &'static str> {
    if !(1..=16).contains(&support.len())
        || !(2..=64).contains(&rows.len())
        || rows.windows(2).any(|p| p[0].tick >= p[1].tick)
    {
        return Err("require 1..16 support vertices and 2..64 ordered chronological knots");
    }
    let sec = q(tick_ns)?.div(&n(1_000_000_000));
    if sec <= n(0) {
        return Err("time per tick must be positive");
    }
    let amp = n(if microamps { 1_000_000 } else { 1 });
    let d = sec.div(&amp);
    let mut weights = vec![[n(0), n(0)]; rows.len()];
    for (i, p) in rows.windows(2).enumerate() {
        let dt = n(p[1].tick).sub(&n(p[0].tick)).mul(&d);
        let a = n(p[0].bias_uv);
        let b = n(p[1].bias_uv);
        let vw = dt.div(&n(6_000_000));
        let q = dt.div(&n(2));
        weights[i][0] = weights[i][0].add(&vw.mul(&n(2).mul(&a).add(&b)));
        weights[i + 1][0] = weights[i + 1][0].add(&vw.mul(&a.add(&n(2).mul(&b))));
        weights[i][1] = weights[i][1].add(&q);
        weights[i + 1][1] = weights[i + 1][1].add(&q);
    }
    let rates = rows
        .iter()
        .map(|r| {
            Ok([
                q(r.origin)?,
                q(r.gain_loading)?,
                q(r.zero_loading)?,
                q(r.residual_radius)?,
            ])
        })
        .collect::<Result<Vec<_>, &str>>()?;
    if rates.iter().any(|r| r[3] < n(0)) {
        return Err("negative joint residual bound");
    }
    let center = |p: &Point, r: &[Rat; 4]| r[0].add(&p[0].mul(&r[1])).add(&p[1].mul(&r[2]));
    let mut seen = std::collections::BTreeSet::new();
    let mut cloud = BTreeMap::new();
    for fq in support {
        let p = [q(fq[0])?, q(fq[1])?];
        if p[0] <= n(0) || !seen.insert(p.clone()) {
            return Err("gain must be positive and support pairs distinct");
        }
        let onto = std::array::from_fn(|h| {
            weights
                .iter()
                .zip(&rates)
                .fold(n(0), |f, (w, r)| f.add(&w[h].mul(&center(&p, r))))
        });
        cloud.entry(onto).or_insert(State {
            gain: p,
            residual: Vec::new(),
        });
    }
    let shrink = |mut nodes: BTreeMap<Point, State>| {
        let hull = hull(nodes.keys().cloned().collect());
        hull.into_iter()
            .map(|p| {
                let s = nodes.remove(&p).expect("vertex from supplied cloud");
                (p, s)
            })
            .collect::<BTreeMap<_, _>>()
    };
    cloud = shrink(cloud);
    for (w, r) in weights.iter().zip(&rates) {
        let mut next = BTreeMap::new();
        for (p, s) in cloud {
            for e in [n(0).sub(&r[3]), r[3].clone()] {
                let x = std::array::from_fn(|h| p[h].add(&w[h].mul(&e)));
                next.entry(x).or_insert_with(|| {
                    let mut state = s.clone();
                    state.residual.push(e);
                    state
                });
            }
        }
        cloud = shrink(next);
    }
    // Preserve canonical hull cyclic order rather than BTreeMap lexicographic key order.
    let order = hull(cloud.keys().cloned().collect());
    Ok(order
        .into_iter()
        .map(|p| {
            let s = cloud.remove(&p).expect("supported vertex");
            let curr = rates
                .iter()
                .zip(s.residual)
                .map(|(r, e)| cf(&center(&s.gain, r).add(&e)))
                .collect();
            Vertex {
                work_charge_cf: enc(p),
                gain_zero_cf: enc(s.gain),
                currents_cf: curr,
            }
        })
        .collect())
}
