//! Predict the *next* equal-spaced, exact point of a fixed half-pole fixture
//! and a common bounded-C² path. Only four prefix reports are accepted.
//! See docs/IV_FIFTH_C2_FORECAST.md for the dual and endpoint topology.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::cmp::Ordering::{Equal, Greater, Less};

pub type Fraction = [i64; 2];
type Res<T> = Result<T, &'static str>;
fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn f(x: i64, y: i64) -> Rat {
    n(x).div(&n(y))
}
fn rat(q: Fraction) -> Res<Rat> {
    if q[1] <= 0 {
        Err("expected a positive fraction denominator")
    } else {
        Ok(f(q[0], q[1]))
    }
}
fn neg(x: &Rat) -> Rat {
    n(0).sub(x)
}
fn abs(x: &Rat) -> Rat {
    if x.sign() == Less {
        neg(x)
    } else {
        x.clone()
    }
}
fn half(x: &Rat) -> Rat {
    x.div(&n(2))
}
fn signed(x: &Rat, sign: std::cmp::Ordering) -> Rat {
    if sign == Less {
        neg(x)
    } else {
        x.clone()
    }
}

#[derive(Clone, Debug)]
pub struct Timing {
    pub registered_s: Fraction,
    pub acquired_s: [Fraction; 4],
    pub received_s: [Fraction; 4],
    pub issue_s: Fraction,
    pub target_s: Fraction,
}
fn time_check(d: &Timing) -> Res<Result<Rat, &'static str>> {
    let t = d
        .acquired_s
        .iter()
        .copied()
        .map(rat)
        .collect::<Res<Vec<_>>>()?;
    let reg = rat(d.registered_s)?;
    let issue = rat(d.issue_s)?;
    let target = rat(d.target_s)?;
    if reg >= t[0] {
        return Ok(Err("hold_design_not_registered_before_trace"));
    }
    if issue >= target {
        return Ok(Err("hold_target_not_strictly_future"));
    }
    let h = t[1].sub(&t[0]);
    if h.sign() != Greater || t[2].sub(&t[1]) != h || t[3].sub(&t[2]) != h || target.sub(&t[3]) != h
    {
        return Ok(Err("hold_nonpositive_or_unequal_point_spacing"));
    }
    for (t, receipt) in t.iter().zip(d.received_s) {
        let observed = rat(receipt)?;
        if *t >= observed || observed >= issue {
            return Ok(Err("hold_prefix_receipt_not_strictly_ordered"));
        }
    }
    Ok(Ok(h))
}
/// Check provenance metadata before opening a possibly late numerical payload.
pub fn timing_hold(d: &Timing) -> Res<Option<&'static str>> {
    Ok(time_check(d)?.err())
}

#[derive(Debug, Clone)]
struct Node {
    v: Rat, // compact multiplier; lambda=v/(1-|v|)
    x_lo: Rat,
    x_hi: Rat,
    y_lo: Rat,
    y_hi: Rat,                 // matched (x,y) on the upper moment frontier
    plane: Option<(Rat, Rat)>, // lambda and support integral; none at v=+/-1
}
fn node(v: Rat) -> Node {
    if v == n(-1) || v == n(1) {
        // At each vertical support face maximize the second moment on K0=0
        // (the final unit segment). These are limits, *not* feasible C² prefix points.
        let (x, y) = if v.sign() == Less {
            (f(-7, 6), f(4, 9))
        } else {
            (f(7, 6), f(5, 9))
        };
        return Node {
            v,
            x_lo: x.clone(),
            x_hi: x,
            y_lo: y.clone(),
            y_hi: y,
            plane: None,
        };
    }
    let l = v.div(&n(1).sub(&abs(&v)));
    let k0 = [n(0), f(-1, 2), n(1), n(0), n(0)];
    let k1 = [n(0), n(0), f(-1, 2), n(1), n(0)];
    let z: [Rat; 5] = std::array::from_fn(|i| k1[i].add(&l.mul(&k0[i])));
    let (mut a, mut x, mut face) = (n(0), n(0), n(0));
    for i in 0..4 {
        let (s, t) = (z[i].sign(), z[i + 1].sign());
        let kmean = half(&k0[i].add(&k0[i + 1]));
        let (m0, m1) = (abs(&z[i]), abs(&z[i + 1]));
        if s == Equal && t == Equal {
            // This occurs only on segment 0 for lambda=0 (K0 of one sign).
            face = face.add(&abs(&kmean));
        } else if s == Equal || t == Equal || s == t {
            a = a.add(&half(&m0.add(&m1)));
            x = x.add(&signed(&kmean, if s == Equal { t } else { s }));
        } else {
            let frac = m0.div(&m0.add(&m1));
            let kl = k0[i]
                .mul(&frac)
                .add(&half(&k0[i + 1].sub(&k0[i]).mul(&frac).mul(&frac)));
            x = x.add(&signed(&n(2).mul(&kl).sub(&kmean), s));
            a = a.add(&half(&m0.mul(&frac).add(&m1.mul(&n(1).sub(&frac)))));
        }
    }
    let x_lo = x.sub(&face);
    let x_hi = x.add(&face);
    Node {
        v,
        x_lo: x_lo.clone(),
        x_hi: x_hi.clone(),
        y_lo: a.sub(&l.mul(&x_lo)),
        y_hi: a.sub(&l.mul(&x_hi)),
        plane: Some((l, a)),
    }
}
struct Side {
    ordinates: [Rat; 2],
    dual: [Rat; 2],
}
fn probe(v: Rat, p: &Rat, l: &mut Node, r: &mut Node) -> Option<Side> {
    let z = node(v);
    if *p < z.x_lo {
        *r = z;
        None
    } else if *p > z.x_hi {
        *l = z;
        None
    } else {
        let (k, a) = z
            .plane
            .as_ref()
            .expect("only finite multipliers are probed");
        let y = a.sub(&k.mul(p));
        Some(Side {
            ordinates: [y.clone(), y],
            dual: [z.v.clone(), z.v],
        })
    }
}
// Two working rational enclosures of the exact sharp support ordinate:
// a chord of two matched moment pairs below, and supporting lines above.
// A rational bracket for the unique compact dual root also describes a
// non-rational endpoint exactly through the integral equation in the docs.
fn upper(p: &Rat) -> Side {
    let mut l = node(n(-1));
    let mut r = node(n(1));
    // Known regime boundary, plateau, and useful reproducible rational witnesses.
    for (a, b) in [(0, 1), (-1, 2), (1, 3), (2, 5), (1, 2)] {
        let v = f(a, b);
        if v > l.v && v < r.v {
            if let Some(x) = probe(v, p, &mut l, &mut r) {
                return x;
            }
        }
    }
    for _ in 0..16 {
        let v = half(&l.v.add(&r.v));
        if let Some(x) = probe(v, p, &mut l, &mut r) {
            return x;
        }
    }
    let weight = p.sub(&l.x_hi).div(&r.x_lo.sub(&l.x_hi));
    let low = l.y_hi.add(&weight.mul(&r.y_lo.sub(&l.y_hi)));
    let high = [l.plane.as_ref(), r.plane.as_ref()]
        .into_iter()
        .flatten()
        .fold(f(7, 6), |h, (k, a)| std::cmp::min(h, a.sub(&k.mul(p))));
    debug_assert!(low <= high);
    Side {
        ordinates: [low, high],
        dual: [l.v, r.v],
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Forecast {
    pub lower_endpoint_cf: [Exact; 2],
    pub upper_endpoint_cf: [Exact; 2],
    /// Compact multipliers for U(-p) and U(p), respectively; none at zero curvature.
    pub lower_dual_compact_cf: Option<[Exact; 2]>,
    pub upper_dual_compact_cf: Option<[Exact; 2]>,
    pub normalized_prefix_cf: Option<Exact>,
    pub independent_cf: [Exact; 2],
    pub endpoints_attained: bool,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Hold(&'static str),
    Issued(Forecast),
}

/// Model qualifications are independent of the numerical prefix.
pub fn model_hold(rate: Fraction, cap: Fraction) -> Res<Option<&'static str>> {
    let r = rat(rate)?;
    let m = rat(cap)?;
    if r <= n(0) || r >= n(1) || m < n(0) {
        return Err("expected 0 < rate < 1 and nonnegative curvature");
    }
    Ok((r != f(1, 2)).then_some("hold_requires_registered_half_pole"))
}
pub fn forecast(
    d: &Timing,
    pole_ratio: Fraction,
    curvature_cap: Fraction,
    prefix: [Fraction; 4],
) -> Res<Outcome> {
    let h = match time_check(d)? {
        Ok(x) => x,
        Err(s) => return Ok(Outcome::Hold(s)),
    };
    if let Some(reason) = model_hold(pole_ratio, curvature_cap)? {
        return Ok(Outcome::Hold(reason));
    }
    let m = rat(curvature_cap)?;
    let [a, b, c, d] = prefix;
    let a = rat(a)?;
    let b = rat(b)?;
    let c = rat(c)?;
    let d = rat(d)?;
    let residual = d.sub(&f(5, 2).mul(&c)).add(&n(2).mul(&b)).sub(&half(&a));
    let center = f(5, 2).mul(&d).sub(&n(2).mul(&c)).add(&half(&b));
    let scale = m.mul(&h).mul(&h);
    if scale == n(0) {
        if residual != n(0) {
            return Ok(Outcome::Hold("prefix_excludes_declared_fixture"));
        }
        let y = [cf(&center), cf(&center)];
        return Ok(Outcome::Issued(Forecast {
            lower_endpoint_cf: y.clone(),
            upper_endpoint_cf: y.clone(),
            lower_dual_compact_cf: None,
            upper_dual_compact_cf: None,
            normalized_prefix_cf: None,
            independent_cf: y,
            endpoints_attained: true,
        }));
    }
    let p = residual.div(&scale);
    if abs(&p) >= f(7, 6) {
        return Ok(Outcome::Hold("prefix_excludes_declared_fixture"));
    }
    let upper_side = upper(&p);
    let lower_side = upper(&neg(&p));
    let rad = scale.mul(&f(7, 6));
    Ok(Outcome::Issued(Forecast {
        lower_endpoint_cf: [
            cf(&center.sub(&scale.mul(&lower_side.ordinates[1]))),
            cf(&center.sub(&scale.mul(&lower_side.ordinates[0]))),
        ],
        upper_endpoint_cf: upper_side
            .ordinates
            .map(|q| cf(&center.add(&scale.mul(&q)))),
        lower_dual_compact_cf: Some(lower_side.dual.map(|v| cf(&v))),
        upper_dual_compact_cf: Some(upper_side.dual.map(|v| cf(&v))),
        normalized_prefix_cf: Some(cf(&p)),
        independent_cf: [cf(&center.sub(&rad)), cf(&center.add(&rad))],
        endpoints_attained: false,
    }))
}

#[cfg(test)]
mod oracle {
    use super::*;
    // Integrate the extremizing acceleration as signed truncated quadratics at
    // the independent algebraic crossings, then apply Phi to actual points.
    // This does not reuse the solver's per-segment area/subgradient arithmetic.
    #[test]
    fn upper_support_contains_the_bang_moment_and_isolates_its_dual() {
        for lambda in [
            f(-7, 3),
            f(-3, 4),
            f(-1, 5),
            f(1, 7),
            f(1, 2),
            f(2, 3),
            f(7, 5),
        ] {
            let mut switches = Vec::new();
            if lambda < n(0) || lambda > f(1, 2) {
                switches.push(n(1).add(&lambda.div(&n(3).mul(&lambda).sub(&n(1)))));
            }
            if lambda < f(1, 2) {
                switches.push(
                    n(2).add(
                        &n(1)
                            .sub(&n(2).mul(&lambda))
                            .div(&n(3).sub(&n(2).mul(&lambda))),
                    ),
                );
            }
            if lambda == f(1, 2) {
                switches.push(n(2));
            }
            let reads: [Rat; 5] = std::array::from_fn(|j| {
                let j = n(j as i64);
                let mut sign = if lambda < n(0) { n(1) } else { n(-1) };
                let mut v = half(&sign.mul(&j).mul(&j));
                for t in &switches {
                    if j > *t {
                        let dx = j.sub(t);
                        v = v.sub(&sign.mul(&dx).mul(&dx));
                        sign = neg(&sign);
                    }
                }
                v
            });
            let phi = |i: usize| {
                reads[i + 3]
                    .sub(&f(5, 2).mul(&reads[i + 2]))
                    .add(&n(2).mul(&reads[i + 1]))
                    .sub(&half(&reads[i]))
            };
            let (p, q) = (phi(0), phi(1));
            let a = upper(&p);
            assert!(a.ordinates[0] <= q && q <= a.ordinates[1]);
            let v = lambda.div(&n(1).add(&abs(&lambda)));
            assert!(a.dual[0] <= v && v <= a.dual[1]);
        }
    }
    #[test]
    fn flat_face_not_mistaken_for_no_solution() {
        for p in [f(-5, 9), f(-1, 18), f(-1, 4)] {
            let s = upper(&p);
            assert_eq!(s.ordinates, [f(7, 6), f(7, 6)]);
            assert_eq!(s.dual, [n(0), n(0)]);
        }
    }
}

/// Signed report-error boxes for the same fixed half-pole fixture.
pub mod errors;
