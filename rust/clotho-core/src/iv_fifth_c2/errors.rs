//! Four-prefix, prospective next-*report* prediction with shared signed errors.
//! The two residuals use the same error for each common acquired report; the
//! independently declared fifth bound is known at issue, never the fifth label.
use super::{
    abs, cf, f, half, model_hold, n, neg, node, rat, time_check, Exact, Fraction, Node, Rat, Res,
    Side, Timing,
};
use std::cmp::{
    min,
    Ordering::{Equal, Greater, Less},
};

/// Closed, possibly asymmetric ranges for e_i = reported_i - latent_i.
pub type ErrorBox = [[Fraction; 2]; 5];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Forecast {
    /// Each pair encloses exactly one raw-report endpoint; inward edges are
    /// not exclusion thresholds. A collapsed exact pair is not necessarily attainable.
    pub lower_endpoint_cf: [Exact; 2],
    pub upper_endpoint_cf: [Exact; 2],
    pub lower_dual_compact_cf: Option<[Exact; 2]>,
    pub upper_dual_compact_cf: Option<[Exact; 2]>,
    /// Fair control: keep the same path; replace only the joint report-error
    /// projection by the product of its two exact scalar projections.
    pub relaxed_lower_endpoint_cf: [Exact; 2],
    pub relaxed_upper_endpoint_cf: [Exact; 2],
    pub relaxed_lower_dual_compact_cf: Option<[Exact; 2]>,
    pub relaxed_upper_dual_compact_cf: Option<[Exact; 2]>,
    pub endpoints_attained: bool,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Hold(&'static str),
    Issued(Forecast),
}

#[derive(Clone)]
struct Segment {
    x: Rat,
    y: Rat,
    lo: Rat,
    hi: Rat,
}
impl Segment {
    fn reflected(&self) -> Self {
        Self {
            x: self.x.clone(),
            y: self.y.clone(),
            lo: neg(&self.hi),
            hi: neg(&self.lo),
        }
    }
    fn range(&self, a: &Rat) -> [Rat; 2] {
        let (p, q) = (a.mul(&self.lo), a.mul(&self.hi));
        if p <= q {
            [p, q]
        } else {
            [q, p]
        }
    }
    // Low/high-coordinate choices of the actual shared report-error value.
    fn end_for_x(&self, high: bool) -> &Rat {
        if (self.x.sign() == Greater) == high {
            &self.hi
        } else {
            &self.lo
        }
    }
    fn end_for_y(&self, high: bool) -> &Rat {
        if (self.y.sign() == Greater) == high {
            &self.hi
        } else {
            &self.lo
        }
    }
}

fn support(v: Rat, scale: &Rat, segments: &[Segment]) -> Node {
    let z = node(v.clone()); // one common C² path, never two independent curvatures
    let mut x_lo = z.x_lo.mul(scale);
    let mut x_hi = z.x_hi.mul(scale);
    if let Some((l, a)) = z.plane {
        let mut a = a.mul(scale);
        for g in segments {
            let c = l.mul(&g.x).add(&g.y);
            let (e_lo, e_hi) = match c.sign() {
                Greater => (&g.hi, &g.hi),
                Less => (&g.lo, &g.lo),
                Equal => (g.end_for_x(false), g.end_for_x(true)),
            };
            x_lo = x_lo.add(&g.x.mul(e_lo));
            x_hi = x_hi.add(&g.x.mul(e_hi));
            a = a.add(&c.mul(e_lo)); // c=0 on a tied face
        }
        Node {
            v,
            y_lo: a.sub(&l.mul(&x_lo)),
            y_hi: a.sub(&l.mul(&x_hi)),
            plane: Some((l, a)),
            x_lo,
            x_hi,
        }
    } else {
        let mut y = z.y_hi.mul(scale);
        for g in segments {
            // At a vertical support use the largest y on the exposed face;
            // this matters for fifth-error and rectangularized y-only segments.
            let e = if g.x.sign() == Equal {
                g.end_for_y(true)
            } else {
                g.end_for_x(v.sign() == Greater)
            };
            x_lo = x_lo.add(&g.x.mul(e));
            y = y.add(&g.y.mul(e));
        }
        Node {
            v,
            x_hi: x_lo.clone(),
            x_lo,
            y_lo: y.clone(),
            y_hi: y,
            plane: None,
        }
    }
}

fn upper(p: &Rat, scale: &Rat, segments: &[Segment]) -> Side {
    let mut l = support(n(-1), scale, segments);
    let mut r = support(n(1), scale, segments);
    let mut points = vec![n(0), f(-1, 2), f(1, 3), f(2, 5), f(1, 2)];
    for g in segments {
        if g.x.sign() != Equal && g.lo < g.hi {
            let k = neg(&g.y).div(&g.x);
            points.push(k.div(&n(1).add(&abs(&k))));
        }
    }
    // Known error support switches are tested exactly before compact bisection.
    for round in 0..points.len() + 16 {
        let v = if round < points.len() {
            points[round].clone()
        } else {
            half(&l.v.add(&r.v))
        };
        if v <= l.v || v >= r.v {
            continue;
        }
        let z = support(v, scale, segments);
        if *p < z.x_lo {
            r = z
        } else if *p > z.x_hi {
            l = z
        } else {
            let (k, a) = z.plane.expect("finite multiplier");
            let y = a.sub(&k.mul(p));
            return Side {
                ordinates: [y.clone(), y],
                dual: [z.v.clone(), z.v],
            };
        }
    }
    let fraction = p.sub(&l.x_hi).div(&r.x_lo.sub(&l.x_hi));
    let low = l.y_hi.add(&fraction.mul(&r.y_lo.sub(&l.y_hi)));
    let (_, global) = support(n(0), scale, segments)
        .plane
        .expect("finite multiplier");
    let high = [l.plane.as_ref(), r.plane.as_ref()]
        .into_iter()
        .flatten()
        .fold(global, |best, (k, a)| min(best, a.sub(&k.mul(p))));
    debug_assert!(low <= high);
    Side {
        ordinates: [low, high],
        dual: [l.v, r.v],
    }
}

fn projection(g: &[Segment], x: bool) -> [Rat; 2] {
    g.iter().fold([n(0), n(0)], |[a, b], s| {
        let [lo, hi] = s.range(if x { &s.x } else { &s.y });
        [a.add(&lo), b.add(&hi)]
    })
}

// Exact linear program at M=0, including domain endpoints and singletons.
// Start at the minimum possible x. Allocate the missing x to each segment
// in descending dy/dx; this is an attained construction, not a prefix hull.
fn linear_upper(p: &Rat, g: &[Segment]) -> Rat {
    let (mut x, mut y) = (n(0), n(0));
    let mut moves = Vec::new();
    for s in g {
        if s.x.sign() == Equal {
            y = y.add(&s.y.mul(s.end_for_y(true)));
        } else {
            let lo = s.end_for_x(false);
            let hi = s.end_for_x(true);
            x = x.add(&s.x.mul(lo));
            y = y.add(&s.y.mul(lo));
            moves.push((s.y.div(&s.x), s.x.mul(&hi.sub(lo))));
        }
    }
    moves.sort_by(|a, b| b.0.cmp(&a.0));
    let mut left = p.sub(&x);
    for (slope, span) in moves {
        let used = min(left.clone(), span);
        y = y.add(&slope.mul(&used));
        left = left.sub(&used);
    }
    debug_assert_eq!(left, n(0));
    y
}

struct Sides {
    lower: [Exact; 2],
    upper: [Exact; 2],
    lower_dual: Option<[Exact; 2]>,
    upper_dual: Option<[Exact; 2]>,
}
fn solve(p: &Rat, center: &Rat, scale: &Rat, g: &[Segment]) -> Sides {
    let reflected = g.iter().map(Segment::reflected).collect::<Vec<_>>();
    if scale.sign() == Equal {
        let l = cf(&center.sub(&linear_upper(&neg(p), &reflected)));
        let u = cf(&center.add(&linear_upper(p, g)));
        return Sides {
            lower: [l.clone(), l],
            upper: [u.clone(), u],
            lower_dual: None,
            upper_dual: None,
        };
    }
    let l = upper(&neg(p), scale, &reflected);
    let u = upper(p, scale, g);
    Sides {
        lower: [
            cf(&center.sub(&l.ordinates[1])),
            cf(&center.sub(&l.ordinates[0])),
        ],
        upper: u.ordinates.map(|a| cf(&center.add(&a))),
        lower_dual: Some(l.dual.map(|a| cf(&a))),
        upper_dual: Some(u.dual.map(|a| cf(&a))),
    }
}

pub fn forecast(
    d: &Timing,
    pole_ratio: Fraction,
    curvature_cap: Fraction,
    prefix: [Fraction; 4],
    errors: ErrorBox,
) -> Res<Outcome> {
    let h = match time_check(d)? {
        Ok(h) => h,
        Err(s) => return Ok(Outcome::Hold(s)),
    };
    if let Some(s) = model_hold(pole_ratio, curvature_cap)? {
        return Ok(Outcome::Hold(s));
    }
    let scale = rat(curvature_cap)?.mul(&h).mul(&h);
    let x = [f(-1, 2), n(2), f(-5, 2), n(1), n(0)];
    let y = [n(0), f(-1, 2), n(2), f(-5, 2), n(1)];
    let mut g = Vec::with_capacity(5);
    for (([lo, hi], x), y) in errors.into_iter().zip(x).zip(y) {
        let (lo, hi) = (rat(lo)?, rat(hi)?);
        if lo > hi {
            return Err("reversed signed report-error bounds");
        }
        g.push(Segment { x, y, lo, hi });
    }
    let (mut p, mut c) = (n(0), n(0));
    for (a, s) in prefix.into_iter().zip(&g) {
        let a = rat(a)?;
        p = p.add(&a.mul(&s.x));
        c = c.sub(&a.mul(&s.y));
    }
    let [a, b] = projection(&g, true);
    let [u, v] = projection(&g, false);
    let rad = scale.mul(&f(7, 6));
    let (lo, hi) = (a.sub(&rad), b.add(&rad));
    let flat = scale.sign() == Equal;
    if p < lo || p > hi || (!flat && (p == lo || p == hi)) {
        return Ok(Outcome::Hold("prefix_excludes_declared_fixture"));
    }
    let fair = [
        Segment {
            x: n(1),
            y: n(0),
            lo: a,
            hi: b,
        },
        Segment {
            x: n(0),
            y: n(1),
            lo: u,
            hi: v,
        },
    ];
    let s = solve(&p, &c, &scale, &g);
    let alt = solve(&p, &c, &scale, &fair);
    Ok(Outcome::Issued(Forecast {
        lower_endpoint_cf: s.lower,
        upper_endpoint_cf: s.upper,
        lower_dual_compact_cf: s.lower_dual,
        upper_dual_compact_cf: s.upper_dual,
        relaxed_lower_endpoint_cf: alt.lower,
        relaxed_upper_endpoint_cf: alt.upper,
        relaxed_lower_dual_compact_cf: alt.lower_dual,
        relaxed_upper_dual_compact_cf: alt.upper_dual,
        endpoints_attained: flat,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn timing() -> Timing {
        Timing {
            registered_s: [-1, 1],
            acquired_s: [[0, 1], [1, 1], [2, 1], [3, 1]],
            received_s: [[1, 10], [11, 10], [21, 10], [31, 10]],
            issue_s: [7, 2],
            target_s: [4, 1],
        }
    }
    const ZERO: [[i64; 2]; 2] = [[0, 1], [0, 1]];
    fn run(last: Fraction, m: Fraction, e: ErrorBox) -> Outcome {
        forecast(&timing(), [1, 2], m, [[0, 1], [0, 1], [0, 1], last], e).unwrap()
    }
    fn expected(v: &[Exact; 2], q: Rat) {
        assert_eq!(*v, [cf(&q), cf(&q)])
    }

    #[test]
    fn same_fourth_error_rules_out_the_cartesian_witness() {
        let mut e = [ZERO; 5];
        e[3] = [[0, 1], [2, 1]];
        let Outcome::Issued(a)=run([1,1],[1,1],e) else {panic!("prefix should be possible")};
        expected(&a.upper_endpoint_cf, f(29, 9));
        expected(&a.relaxed_upper_endpoint_cf, f(11, 3));
        expected(&a.upper_dual_compact_cf.unwrap(), f(2, 5));
        assert!(!a.endpoints_attained);
        // Reflection of all signed data mirrors the opposite endpoint, including comparator.
        e[3] = [[-2, 1], [0, 1]];
        let Outcome::Issued(b)=run([-1,1],[1,1],e) else {panic!()};
        expected(&b.lower_endpoint_cf, f(-29, 9));
        expected(&b.relaxed_lower_endpoint_cf, f(-11, 3));
    }
    #[test]
    fn exact_face_with_all_five_nuisances_has_smooth_fixed_prefix_approximants() {
        let e = [
            [[-1, 3], [4, 5]],
            [[1, 7], [1, 1]],
            [[-1, 3], [1, 8]],
            [[1, 3], [5, 3]],
            [[-2, 9], [3, 7]],
        ];
        let y = [[-1, 3], [1, 26], [-15, 8], [-529, 150]];
        let Outcome::Issued(a)=forecast(&timing(),[1,2],[1,1],y,e).unwrap() else {panic!()};
        let ulim = f(-758, 175);
        expected(&a.upper_endpoint_cf, ulim.clone());
        expected(&a.upper_dual_compact_cf.unwrap(), f(1, 5));
        assert!(!a.endpoints_attained);
        // An independently constructed sequence of genuine continuous accelerations
        // has the same four REPORTS at every delta and limits to the claimed face.
        // The derivative is -1, a ramp on [11/5-delta,11/5+delta], then +1.
        let errors = [f(-1, 3), f(7, 13), f(1, 8), f(1, 3), f(3, 7)];
        for d in [8, 16, 32, 64] {
            let delta = f(1, d);
            let r = delta.mul(&delta).div(&n(3));
            let e1 = errors[1].sub(&half(&r));
            assert!(rat(e[1][0]).unwrap() < e1 && e1 < rat(e[1][1]).unwrap());
            for j in 0..5 {
                let t = n(j as i64);
                let a = t.sub(&f(11, 5));
                let cube_plus = |b: Rat| {
                    if b.sign() == Greater {
                        b.mul(&b).mul(&b)
                    } else {
                        n(0)
                    }
                };
                let z = neg(&half(&t.mul(&t))).add(
                    &cube_plus(a.add(&delta))
                        .sub(&cube_plus(a.sub(&delta)))
                        .div(&n(6).mul(&delta)),
                );
                let gauge = n(4)
                    .mul(&r)
                    .sub(&f(3, 2).mul(&r).mul(&t))
                    .sub(&n(4).mul(&r).div(&n(1 << j)));
                let report = z.add(&gauge).add(if j == 1 { &e1 } else { &errors[j] });
                if j < 4 {
                    assert_eq!(report, rat(y[j]).unwrap())
                } else {
                    assert_eq!(report, ulim.sub(&f(5, 4).mul(&r)));
                    assert!(report < ulim)
                }
            }
        }
    }
    #[test]
    fn shifted_domain_is_open_only_for_positive_curvature_and_fifth_error_does_not_repair_prefix() {
        let mut e = [ZERO; 5];
        e[3] = [[0, 1], [2, 1]];
        e[4] = [[-99, 1], [99, 1]];
        for z in [[-7, 6], [19, 6], [191, 60]] {
            assert_eq!(
                run(z, [1, 1], e),
                Outcome::Hold("prefix_excludes_declared_fixture")
            );
        }
        for z in [[-69, 60], [189, 60]] {
            assert!(matches!(run(z, [1, 1], e), Outcome::Issued(_)));
        }
        for z in [[0, 1], [1, 2], [2, 1]] {
            let Outcome::Issued(a)=run(z,[0,1],e) else{panic!()};
            assert!(a.endpoints_attained);
            expected(&a.lower_endpoint_cf, n(-99));
            expected(&a.upper_endpoint_cf, n(99));
            assert_eq!(a.lower_dual_compact_cf, None);
        }
        assert_eq!(
            run([201, 100], [0, 1], e),
            Outcome::Hold("prefix_excludes_declared_fixture")
        );
    }
    #[test]
    fn zero_curvature_solver_matches_independent_one_free_report_vertex_enumerator() {
        let es = [
            [[-1, 1], [1, 1]],
            [[1, 2], [3, 2]],
            [[-1, 1], [0, 1]],
            [[-1, 2], [1, 2]],
            [[1, 3], [2, 3]],
        ];
        let w = [f(-1, 2), n(2), f(-5, 2), n(1)];
        let u = [n(0), f(1, 2), n(-2), f(5, 2)];
        // Each vertex of a one-equality box section has at most one non-bound
        // prefix coordinate. Enumerate these independently of slope sorting.
        for k in -8..=34 {
            let p = f(k, 4);
            let c = f(5, 2).mul(&p);
            let mut extrema: Option<(Rat, Rat)> = None;
            for free in 0..4 {
                for mask in 0..8 {
                    let mut i = 0;
                    let mut x = n(0);
                    let mut q = c.clone();
                    for j in 0..4 {
                        if free == j {
                            continue;
                        }
                        let e = rat(es[j][(mask >> i) & 1]).unwrap();
                        i += 1;
                        x = x.add(&w[j].mul(&e));
                        q = q.sub(&u[j].mul(&e));
                    }
                    let t = p.sub(&x).div(&w[free]);
                    if t < rat(es[free][0]).unwrap() || t > rat(es[free][1]).unwrap() {
                        continue;
                    }
                    let y = q.sub(&u[free].mul(&t));
                    let low = y.add(&f(1, 3));
                    let high = y.add(&f(2, 3));
                    extrema = Some(match extrema {
                        Some((a, b)) => (min(a, low), std::cmp::max(b, high)),
                        None => (low, high),
                    });
                }
            }
            match (run([k, 4], [0, 1], es), extrema) {
                (Outcome::Hold("prefix_excludes_declared_fixture"), None) => (),
                (Outcome::Issued(a), Some((lo, hi))) => {
                    assert!(a.endpoints_attained);
                    expected(&a.lower_endpoint_cf, lo);
                    expected(&a.upper_endpoint_cf, hi);
                    expected(&a.relaxed_lower_endpoint_cf, c.sub(&n(4)).add(&f(1, 3)));
                    expected(&a.relaxed_upper_endpoint_cf, c.add(&n(1)).add(&f(2, 3)));
                }
                _ => panic!("incorrect feasibility for numerator {k}"),
            }
        }
    }
    #[test]
    fn no_error_is_old_route_and_deterministic_signed_errors_translate_without_inflation() {
        let reported = [[0, 1], [0, 1], [0, 1], [1, 1]];
        let Outcome::Issued(a)=forecast(&timing(),[1,2],[1,1],reported,[ZERO;5]).unwrap() else {panic!()};
        let super::super::Outcome::Issued(old)=super::super::forecast(&timing(),[1,2],[1,1],reported).unwrap() else {panic!()};
        assert_eq!(a.lower_endpoint_cf, old.lower_endpoint_cf);
        assert_eq!(a.upper_endpoint_cf, old.upper_endpoint_cf);
        assert_eq!(a.relaxed_lower_endpoint_cf, a.lower_endpoint_cf);
        assert_eq!(a.relaxed_upper_endpoint_cf, a.upper_endpoint_cf);
        let vals = [[1, 1], [-1, 1], [2, 3], [5, 4], [-7, 9]];
        let e = vals.map(|v| [v, v]);
        let Outcome::Issued(b)=forecast(&timing(),[1,2],[1,1],[[1,1],[-1,1],[2,3],[9,4]],e).unwrap() else{panic!()};
        expected(&b.upper_endpoint_cf, f(22, 9));
        assert_eq!(b.upper_dual_compact_cf, a.upper_dual_compact_cf);
    }
    #[test]
    fn reversed_or_undefined_bounds_are_errors_and_unqualified_model_does_not_parse_them() {
        let mut e = [ZERO; 5];
        e[4] = [[5, 2], [2, 1]];
        assert!(forecast(&timing(), [1, 2], [1, 1], [[0, 1]; 4], e).is_err());
        e[4] = [[0, 1], [1, 0]];
        assert!(forecast(&timing(), [1, 2], [1, 1], [[0, 1]; 4], e).is_err());
        assert_eq!(
            forecast(&timing(), [2, 3], [1, 1], [[0, 1]; 4], e).unwrap(),
            Outcome::Hold("hold_requires_registered_half_pole")
        );
    }
}
