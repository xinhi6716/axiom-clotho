//! An endpoint-only affine forecast and an independent interior falsification.
//! All numbers and all support/witness computations are exact; errors are
//! jointly Cartesian hard boxes and the reference levels are attained points.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::clip_closed,
};

type P = [Rat; 2];
fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}
fn rect(x: &P, y: &P) -> Vec<P> {
    let mut p: Vec<P> = [(0, 0), (1, 0), (1, 1), (0, 1)]
        .iter()
        .map(|&(i, j)| [x[i].clone(), y[j].clone()])
        .collect();
    p.dedup();
    if p.len() > 1 && p.first() == p.last() {
        p.pop();
    }
    p
}
fn lin(left: &Rat, d: &Rat, t: &Rat) -> Rat {
    left.add(&d.mul(t))
}
fn enc(a: &P) -> [Exact; 2] {
    [cf(&a[0]), cf(&a[1])]
}

#[derive(Debug)]
pub struct Witness {
    /// Raw underlying response at the left reference, not the response at x=0.
    pub a_cf: Exact,
    /// Right minus left, not gain per physical-unit.
    pub d_cf: Exact,
    /// Bow in raw units, evaluated at the normalized midpoint.
    pub bow_cf: Exact,
    /// Signed report-minus-true errors in left, right, interior order.
    pub errors_cf: [Exact; 3],
}
pub struct Prepared {
    poly: Vec<P>, // [left, right] endpoint ordinates without readout error
    t: Rat,
    shape: Rat,
    readings: P,
    endpoint_bands: [P; 2],
    center_error: P,
}
#[derive(Debug)]
pub struct Issue {
    pub t_cf: Exact,
    pub shape_cf: Exact,
    pub raw_cf: [Exact; 2],
    pub witnesses: [Witness; 2],
}
#[derive(Debug)]
pub struct Score {
    /// +1: above forecast, -1: below, 0: in closed forecast.
    pub direction: i8,
    /// Center report minus every feasible affine prediction (including read error).
    pub gap_cf: [Exact; 2],
    /// All quadratic bows consistent with the three observations, before imposing
    /// monotonicity. A bow of zero is the affine model.
    pub unrestricted_bow_cf: [Exact; 2],
    pub monotone: Option<([Exact; 2], [Witness; 2])>,
}

/// In L,R,C order, require two signed endpoint levels and one strictly interior
/// level. The secant gain bound is positive also under the bowed alternative.
/// No slope extrapolation, gain/zero estimate, or calibrated center from itself.
pub fn prepare(
    levels: [Fraction; 3],
    gain_band: Band,
    errors: [Band; 3],
    reports: [Fraction; 2],
) -> Result<Option<Prepared>, &'static str> {
    let (l, r, c) = (f(levels[0])?, f(levels[1])?, f(levels[2])?);
    let g = band(gain_band)?;
    if !(l < n(0) && r > n(0) && l < c && c < r && g[0] > n(0)) {
        return Err(
            "require signed distinct endpoints, strict interior target and positive secant gain",
        );
    }
    let (el, er, center_error) = (band(errors[0])?, band(errors[1])?, band(errors[2])?);
    let readings = [f(reports[0])?, f(reports[1])?];
    let endpoint_bands = [
        [readings[0].sub(&el[1]), readings[0].sub(&el[0])],
        [readings[1].sub(&er[1]), readings[1].sub(&er[0])],
    ];
    let width = r.sub(&l);
    let t = c.sub(&l).div(&width);
    let shape = n(4).mul(&t).mul(&n(1).sub(&t));
    let p = rect(&endpoint_bands[0], &endpoint_bands[1]);
    // d=right-left has prior physical width times positive secant gain.
    let p = clip_closed(&p, &n(-1), &n(1), &g[1].mul(&width));
    let poly = clip_closed(&p, &n(1), &n(-1), &n(0).sub(&g[0].mul(&width)));
    Ok((!poly.is_empty()).then_some(Prepared {
        poly,
        t,
        shape,
        readings,
        endpoint_bands,
        center_error,
    }))
}
pub fn same_fraction(a: Fraction, b: Fraction) -> Result<bool, &'static str> {
    Ok(f(a)? == f(b)?)
}

impl Prepared {
    fn chord(&self, p: &P) -> Rat {
        lin(&p[0], &p[1].sub(&p[0]), &self.t)
    }
    fn witness(&self, a: &Rat, d: &Rat, eta: &Rat, ec: &Rat) -> Witness {
        Witness {
            a_cf: cf(a),
            d_cf: cf(d),
            bow_cf: cf(eta),
            errors_cf: [
                cf(&self.readings[0].sub(a)),
                cf(&self.readings[1].sub(&a.add(d))),
                cf(ec),
            ],
        }
    }
    fn endpoints(&self) -> [(&P, Rat); 2] {
        std::array::from_fn(|i| {
            let opt = self.poly.iter().map(|p| (p, self.chord(p)));
            let (p, h) = if i == 0 {
                opt.min_by(|u, v| u.1.cmp(&v.1))
            } else {
                opt.max_by(|u, v| u.1.cmp(&v.1))
            }
            .unwrap();
            (p, h.add(&self.center_error[i]))
        })
    }
    pub fn issue(&self) -> Issue {
        let pair = self.endpoints();
        Issue {
            t_cf: cf(&self.t),
            shape_cf: cf(&self.shape),
            raw_cf: std::array::from_fn(|i| cf(&pair[i].1)),
            witnesses: std::array::from_fn(|i| {
                let p = pair[i].0;
                self.witness(&p[0], &p[1].sub(&p[0]), &n(0), &self.center_error[i])
            }),
        }
    }
    pub fn score(&self, observed: Fraction) -> Result<Score, &'static str> {
        let obs = f(observed)?;
        let raw = self.endpoints();
        let gaps = [obs.sub(&raw[1].1), obs.sub(&raw[0].1)];
        let bows = [gaps[0].div(&self.shape), gaps[1].div(&self.shape)];
        let direction = if gaps[0] > n(0) {
            1
        } else if gaps[1] < n(0) {
            -1
        } else {
            0
        };
        let ds = self.poly.iter().map(|p| p[1].sub(&p[0]));
        let dr = [ds.clone().min().unwrap(), ds.max().unwrap()];
        let mut poly = rect(&dr, &bows); // [d,eta]; a is eliminated below.
                                         // d+4eta(1-2t) is nonnegative throughout [0,1] iff 4|eta|<=d.
        for b in [n(4), n(-4)] {
            poly = clip_closed(&poly, &n(-1), &b, &n(0));
        }
        let x = [n(0), n(1), self.t.clone()];
        let k = [n(0), n(0), self.shape.clone()];
        let m = [
            self.endpoint_bands[0].clone(),
            self.endpoint_bands[1].clone(),
            [
                obs.sub(&self.center_error[1]),
                obs.sub(&self.center_error[0]),
            ],
        ];
        // All three intervals for the one intercept a have common intersection
        // iff every lower bound <= every upper bound, including singular faces.
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    poly = clip_closed(
                        &poly,
                        &x[j].sub(&x[i]),
                        &k[j].sub(&k[i]),
                        &m[j][1].sub(&m[i][0]),
                    );
                }
            }
        }
        let monotone = if poly.is_empty() {
            None
        } else {
            let vertices = [
                poly.iter().min_by(|p, q| p[1].cmp(&q[1])).unwrap(),
                poly.iter().max_by(|p, q| p[1].cmp(&q[1])).unwrap(),
            ];
            let witnesses = std::array::from_fn(|s| {
                let [d, e] = vertices[s];
                let a = (0..3)
                    .map(|i| m[i][0].sub(&d.mul(&x[i])).sub(&e.mul(&k[i])))
                    .max()
                    .unwrap();
                let ec = obs.sub(&lin(&a, d, &self.t)).sub(&e.mul(&self.shape));
                self.witness(&a, d, e, &ec)
            });
            Some(([cf(&vertices[0][1]), cf(&vertices[1][1])], witnesses))
        };
        Ok(Score {
            direction,
            gap_cf: enc(&gaps),
            unrestricted_bow_cf: enc(&bows),
            monotone,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn b(l: i64, h: i64) -> Band {
        [[l, 1], [h, 1]]
    }
    fn v(i: i64) -> Fraction {
        [i, 1]
    }
    fn exact(p: i64, q: i64) -> Exact {
        cf(&f([p, q]).unwrap())
    }
    fn ideal() -> Prepared {
        prepare([v(-1), v(1), v(0)], b(1, 1), [b(0, 0); 3], [v(-1), v(1)])
            .unwrap()
            .unwrap()
    }
    #[test]
    fn endpoint_twins_and_monotone_boundary() {
        let p = ideal();
        assert_eq!(p.issue().raw_cf, [exact(0, 1), exact(0, 1)]);
        for (n, d, has) in [
            (0, 1, true),
            (1, 4, true),
            (-1, 2, true),
            (1, 2, true),
            (5001, 10000, false),
        ] {
            let s = p.score([n, d]).unwrap();
            assert_eq!(s.direction, n.signum() as i8);
            assert_eq!(s.unrestricted_bow_cf, [exact(n, d), exact(n, d)]);
            assert_eq!(s.monotone.is_some(), has);
            if let Some((e, w)) = s.monotone {
                assert_eq!(e, [exact(n, d), exact(n, d)]);
                assert_eq!(w[1].d_cf, exact(2, 1));
            }
        }
    }
    #[test]
    fn unequal_coordinates_and_signed_asymmetric_errors() {
        // x=[-2,2], c=-1 gives t=1/4, shape=3/4. True endpoints fixed 0,4.
        let p = prepare(
            [v(-2), v(2), v(-1)],
            b(1, 2),
            [b(1, 1), b(-1, -1), b(-1, 2)],
            [v(1), v(3)],
        )
        .unwrap()
        .unwrap();
        assert_eq!(p.issue().raw_cf, [exact(0, 1), exact(3, 1)]);
        let s = p.score([7, 2]).unwrap();
        assert_eq!(s.gap_cf, [exact(1, 2), exact(7, 2)]);
        assert_eq!(s.unrestricted_bow_cf, [exact(2, 3), exact(14, 3)]);
        let (e, w) = s.monotone.unwrap();
        assert_eq!(e, [exact(2, 3), exact(1, 1)]);
        assert_eq!(w[1].errors_cf, [exact(1, 1), exact(-1, 1), exact(7, 4)]);
    }
    #[test]
    fn affine_feasible_requires_joint_gain_and_anchor_errors() {
        // Fixed span 2 forces a coupling: true right=a+2. Both raw
        // uncertainties are [-1,1], yet joint allowed center is only zero.
        let p = prepare(
            [v(-1), v(1), v(0)],
            b(1, 1),
            [b(-1, 1), b(-1, 1), b(0, 0)],
            [v(0), v(0)],
        )
        .unwrap()
        .unwrap();
        assert_eq!(p.issue().raw_cf, [exact(0, 1), exact(0, 1)]);
        let s = p.score(v(0)).unwrap();
        assert_eq!(s.monotone.unwrap().0, [exact(0, 1), exact(0, 1)]);
    }
    #[test]
    fn impossible_anchors_or_invalid_level_are_distinct() {
        assert!(
            prepare([v(-1), v(1), v(0)], b(1, 2), [b(0, 0); 3], [v(2), v(-2)])
                .unwrap()
                .is_none()
        );
        for c in [-2, -1, 1, 2] {
            assert!(prepare([v(-1), v(1), v(c)], b(1, 2), [b(0, 0); 3], [v(-1), v(1)]).is_err());
        }
        assert!(prepare([v(-1), v(1), v(0)], b(0, 2), [b(0, 0); 3], [v(-1), v(1)]).is_err());
    }
}
