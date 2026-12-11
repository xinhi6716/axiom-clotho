//! Inverse transfer of signed raw monitor forecasts through an attained reference
//! calibration. The latent amplitude of each independent physical standard lies
//! in its qualified hard range; all standards and all forecast knots share one
//! positive gain and one zero. No held target reading is an input.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::clip_closed,
};
use std::cmp::Ordering;

type P = [Rat; 2];
pub const MAX_STANDARDS: usize = 32;
pub const MAX_KNOTS: usize = 256;
#[derive(Clone, Copy)]
pub struct Standard {
    pub amplitude: Band,
    pub reported: Fraction,
    pub error: Band,
}
#[derive(Clone, Copy)]
pub struct Knot {
    pub raw_forecast: Band,
    pub error: Band,
}
struct Ref {
    a: P,
    r: Rat,
    // True raw signal before reading error, i.e., g*a+b.
    m: P,
}
type Read = (P, P);
#[derive(Debug)]
pub struct UnpriorGain {
    pub lower_cf: Exact,
    pub lower_closed: bool,
    /// None = no finite upper bound. All finite upper endpoints are closed.
    pub upper_cf: Option<Exact>,
}
#[derive(Debug)]
pub struct Vertex {
    pub gain_cf: Exact,
    pub zero_cf: Exact,
    /// [standard amplitude, error] in input order.
    pub standards: Vec<[Exact; 2]>,
}
#[derive(Debug)]
pub struct OneLoad {
    pub gain_cf: Exact,
    pub zero_cf: Exact,
    pub amplitude_cf: Exact,
    pub errors_cf: Vec<Exact>,
}
#[derive(Debug)]
pub struct Endpoint {
    pub vertex: usize,
    pub raw_cf: Exact,
    pub error_cf: Exact,
}
#[derive(Debug)]
pub struct Inverse {
    pub corrected_cf: [Exact; 2],
    pub nominal_unqualified_cf: [Exact; 2],
    pub endpoints: [Endpoint; 2],
}
#[derive(Debug)]
pub struct SumEndpoint {
    pub vertex: usize,
    /// [raw forecast, raw error] in knot order.
    pub raw_error_cf: Vec<[Exact; 2]>,
}
#[derive(Debug)]
pub struct Functional {
    pub corrected_cf: [Exact; 2],
    pub separate_knots_cf: [Exact; 2],
    pub endpoints: [SumEndpoint; 2],
}
#[derive(Debug)]
pub struct Issued {
    pub vertices: Vec<Vertex>,
    pub gain_cf: [Exact; 2],
    pub zero_cf: [Exact; 2],
    pub polygon_dimension: usize,
    pub nominal_supported: bool,
    pub rank_one_witness: Option<OneLoad>,
    pub knots: Vec<Inverse>,
    pub functional: Option<Functional>,
}
#[derive(Debug)]
pub enum Outcome {
    OutsideRawDomain,
    Incompatible {
        standards_only_gain: Option<UnpriorGain>,
    },
    Issued {
        standards_only_gain: UnpriorGain,
        fit: Box<Issued>,
    },
}
fn n(v: i64) -> Rat {
    Rat::from_i64(v)
}
fn enc(p: &P) -> [Exact; 2] {
    [cf(&p[0]), cf(&p[1])]
}
fn inside(x: &Rat, p: &P) -> bool {
    p[0] <= *x && *x <= p[1]
}
fn neg(v: &Rat) -> Rat {
    n(0).sub(v)
}
fn rectangle(g: &P, b: &P) -> Vec<P> {
    let mut v = vec![
        [g[0].clone(), b[0].clone()],
        [g[1].clone(), b[0].clone()],
        [g[1].clone(), b[1].clone()],
        [g[0].clone(), b[1].clone()],
    ];
    v.dedup();
    if v.len() > 1 && v[0] == *v.last().unwrap() {
        v.pop();
    }
    v
}
// g>0: (g*A+b) intersects M exactly iff g*A.lo+b<=M.hi and
// g*A.hi+b>=M.lo. This eliminates one independent unknown standard amplitude.
fn cut(poly: &[P], a: &P, m: &P) -> Vec<P> {
    let p = clip_closed(poly, &a[0], &n(1), &m[1]);
    clip_closed(&p, &neg(&a[1]), &n(-1), &neg(&m[0]))
}
// Eliminate the common zero without any gain/zero hardware prior. This control
// distinguishes forced distinct loads from actual bounded gain or identification.
fn unprior(rs: &[Ref]) -> Option<UnpriorGain> {
    let mut lo = n(0);
    let mut hi: Option<Rat> = None;
    for i in rs {
        for j in rs {
            // Lower zero from i <= upper zero from j.
            let c = j.a[0].sub(&i.a[1]);
            let d = j.m[1].sub(&i.m[0]);
            match c.sign() {
                Ordering::Equal if d < n(0) => return None,
                Ordering::Equal => {}
                Ordering::Less => lo = lo.max(d.div(&c)),
                Ordering::Greater => {
                    let b = d.div(&c);
                    hi = Some(hi.map_or_else(|| b.clone(), |h| h.min(b.clone())));
                }
            }
        }
    }
    if hi.as_ref().is_some_and(|h| *h < lo || *h <= n(0)) {
        return None;
    }
    Some(UnpriorGain {
        lower_cf: cf(&lo),
        lower_closed: lo > n(0),
        upper_cf: hi.as_ref().map(cf),
    })
}
fn amplitude(a: &P, m: &P, g: &Rat, b: &Rat) -> Rat {
    a[0].clone().max(m[0].sub(b).div(g))
}
fn vertex(p: &P, rs: &[Ref]) -> Vertex {
    let [g, b] = p;
    Vertex {
        gain_cf: cf(g),
        zero_cf: cf(b),
        standards: rs
            .iter()
            .map(|i| {
                let x = amplitude(&i.a, &i.m, g, b);
                let e = i.r.sub(b).sub(&g.mul(&x));
                [cf(&x), cf(&e)]
            })
            .collect(),
    }
}
// If and only if a *single attained latent input* and corrected raw value can
// satisfy all rows under a common feasible transfer. Overlap of nominal input
// ranges alone is not sufficient and excluding this witness need not bound gain.
fn one_load(poly: &[P], rs: &[Ref]) -> Option<OneLoad> {
    let a = [
        rs.iter().map(|i| &i.a[0]).max()?.clone(),
        rs.iter().map(|i| &i.a[1]).min()?.clone(),
    ];
    let m = [
        rs.iter().map(|i| &i.m[0]).max()?.clone(),
        rs.iter().map(|i| &i.m[1]).min()?.clone(),
    ];
    if a[0] > a[1] || m[0] > m[1] {
        return None;
    }
    let p = cut(poly, &a, &m);
    let [g, b] = p.first()?;
    let x = amplitude(&a, &m, g, b);
    let actual = g.mul(&x).add(b);
    Some(OneLoad {
        gain_cf: cf(g),
        zero_cf: cf(b),
        amplitude_cf: cf(&x),
        errors_cf: rs.iter().map(|i| cf(&i.r.sub(&actual))).collect(),
    })
}
fn extreme(poly: &[P], raw_minus_error: &Rat, mass: &Rat, side: usize) -> (usize, Rat) {
    // (K - W*b)/g, g>0: continuous linear-fractional on a compact convex
    // polytope. On every segment it is the gain-weighted mean of endpoint values.
    let mut best = (
        0,
        raw_minus_error.sub(&mass.mul(&poly[0][1])).div(&poly[0][0]),
    );
    for (j, [g, b]) in poly.iter().enumerate().skip(1) {
        let y = raw_minus_error.sub(&mass.mul(b)).div(g);
        if (side == 0 && y < best.1) || (side == 1 && y > best.1) {
            best = (j, y);
        }
    }
    best
}
fn limits(
    poly: &[P],
    reads: &[Read],
    weights: Option<&[Rat]>,
) -> (Vec<Inverse>, Option<Functional>) {
    let mut marginal = Vec::new();
    let knots = reads
        .iter()
        .map(|(r, e)| {
            let raw = [r[0].sub(&e[1]), r[1].sub(&e[0])];
            let v = [
                extreme(poly, &raw[0], &n(1), 0),
                extreme(poly, &raw[1], &n(1), 1),
            ];
            let b = [v[0].1.clone(), v[1].1.clone()];
            let result = Inverse {
                corrected_cf: enc(&b),
                nominal_unqualified_cf: enc(&raw),
                endpoints: std::array::from_fn(|j| Endpoint {
                    vertex: v[j].0,
                    raw_cf: cf(&r[j]),
                    error_cf: cf(&e[1 - j]),
                }),
            };
            marginal.push(b);
            result
        })
        .collect();
    let functional = weights.map(|ws| {
        let mass = ws.iter().fold(n(0), |x, w| x.add(w));
        let mut proj = Vec::new();
        let mut loose = Vec::new();
        let mut witnesses = Vec::new();
        for j in 0..2 {
            let (mut k, mut l) = (n(0), n(0));
            let mut se = Vec::new();
            for ((w, (r, e)), m) in ws.iter().zip(reads).zip(&marginal) {
                let s = if w.sign() == Ordering::Less { 1 - j } else { j };
                k = k.add(&w.mul(&r[s].sub(&e[1 - s])));
                l = l.add(&w.mul(&m[s]));
                se.push([cf(&r[s]), cf(&e[1 - s])]);
            }
            let (v, y) = extreme(poly, &k, &mass, j);
            proj.push(cf(&y));
            loose.push(cf(&l));
            witnesses.push(SumEndpoint {
                vertex: v,
                raw_error_cf: se,
            });
        }
        Functional {
            corrected_cf: proj.try_into().unwrap(),
            separate_knots_cf: loose.try_into().unwrap(),
            endpoints: witnesses.try_into().unwrap(),
        }
    });
    (knots, functional)
}
/// Conditional, exact set-membership result; a caller must enforce the wire's
/// independent reference, common plane, domain, validity and as-of contracts.
pub fn qualify(
    gain: Band,
    zero: Band,
    domain: Band,
    rows: &[Standard],
    knots: &[Knot],
    weights: Option<&[Fraction]>,
) -> Result<Outcome, &'static str> {
    if !(1..=MAX_STANDARDS).contains(&rows.len()) || !(1..=MAX_KNOTS).contains(&knots.len()) {
        return Err("require 1..32 independent standards and 1..256 registered knots");
    }
    let (g, b, d) = (band(gain)?, band(zero)?, band(domain)?);
    if g[0] <= n(0) {
        return Err("gain prior must be positive throughout");
    }
    let mut rs = Vec::new();
    let mut out = false;
    for s in rows {
        let (a, r, e) = (band(s.amplitude)?, f(s.reported)?, band(s.error)?);
        out |= !inside(&r, &d);
        let m = [r.sub(&e[1]), r.sub(&e[0])];
        rs.push(Ref { a, r, m });
    }
    let mut reads = Vec::new();
    for k in knots {
        let (r, e) = (band(k.raw_forecast)?, band(k.error)?);
        out |= r[0] < d[0] || r[1] > d[1];
        reads.push((r, e));
    }
    let ws = weights
        .map(|ws| {
            if ws.len() != knots.len() {
                return Err("one preregistered functional weight per knot required");
            }
            ws.iter().copied().map(f).collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    if out {
        return Ok(Outcome::OutsideRawDomain);
    }
    let control = unprior(&rs);
    let mut poly = rectangle(&g, &b);
    for s in &rs {
        poly = cut(&poly, &s.a, &s.m);
    }
    if poly.is_empty() {
        return Ok(Outcome::Incompatible {
            standards_only_gain: control,
        });
    }
    let rank_one_witness = one_load(&poly, &rs);
    let nominal_supported = inside(&n(1), &g)
        && inside(&n(0), &b)
        && rs.iter().all(|s| s.a[0] <= s.m[1] && s.a[1] >= s.m[0]);
    let (knots, functional) = limits(&poly, &reads, ws.as_deref());
    let proj = |k: usize| {
        let x = poly.iter().map(|p| &p[k]);
        [cf(x.clone().min().unwrap()), cf(x.max().unwrap())]
    };
    let fit = Issued {
        vertices: poly.iter().map(|p| vertex(p, &rs)).collect(),
        gain_cf: proj(0),
        zero_cf: proj(1),
        polygon_dimension: poly.len().saturating_sub(1).min(2),
        nominal_supported,
        rank_one_witness,
        knots,
        functional,
    };
    Ok(Outcome::Issued {
        standards_only_gain: control.expect("a qualified witness is also an unprior witness"),
        fit: Box::new(fit),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn b(l: i64, h: i64) -> Band {
        [[l, 1], [h, 1]]
    }
    fn r(a: Band, v: i64, e: Band) -> Standard {
        Standard {
            amplitude: a,
            reported: [v, 1],
            error: e,
        }
    }
    fn k(l: i64, h: i64, elo: i64, ehi: i64) -> Knot {
        Knot {
            raw_forecast: b(l, h),
            error: b(elo, ehi),
        }
    }
    fn w(v: i64) -> Exact {
        cf(&n(v))
    }
    fn q(p: i64, d: i64) -> Exact {
        cf(&n(p).div(&n(d)))
    }
    fn fit(
        rs: &[Standard],
        ks: &[Knot],
        weights: Option<&[Fraction]>,
    ) -> (Box<Issued>, UnpriorGain) {
        match qualify(
            [[1, 2], [4, 1]],
            b(-100, 100),
            b(-100, 100),
            rs,
            ks,
            weights,
        )
        .unwrap()
        {
            Outcome::Issued {
                fit,
                standards_only_gain,
            } => (fit, standards_only_gain),
            _ => panic!("missing feasible transfer"),
        }
    }
    #[test]
    fn repeated_equal_inputs_do_not_bound_gain_but_can_pin_inverse_or_sum() {
        let row = r(b(1, 1), 1, b(0, 0));
        let (p, u) = fit(
            &[row, row],
            &[k(0, 0, 0, 0), k(2, 2, 0, 0), k(1, 1, 0, 0)],
            Some(&[[1, 1], [1, 1], [0, 1]]),
        );
        assert_eq!(u.lower_cf, w(0));
        assert!(!u.lower_closed);
        assert_eq!(u.upper_cf, None);
        assert_eq!(p.polygon_dimension, 1);
        assert!(p.nominal_supported);
        let v = p.rank_one_witness.unwrap();
        assert_eq!(v.amplitude_cf, w(1));
        assert_eq!(v.errors_cf, vec![w(0), w(0)]);
        assert_eq!(p.knots[0].corrected_cf, [w(-1), q(3, 4)]);
        assert_eq!(p.knots[1].corrected_cf, [q(5, 4), w(3)]);
        assert_eq!(p.knots[2].corrected_cf, [w(1), w(1)]);
        let s = p.functional.unwrap();
        assert_eq!(s.corrected_cf, [w(2), w(2)]);
        assert_eq!(s.separate_knots_cf, [q(1, 4), q(15, 4)]);
    }
    #[test]
    fn overlapping_stimuli_can_require_rank_two_without_bounding_gain_above() {
        let (p, u) = fit(
            &[r(b(0, 2), 0, b(0, 0)), r(b(0, 2), 2, b(0, 0))],
            &[k(-1, 1, 0, 0)],
            None,
        );
        assert!(p.rank_one_witness.is_none());
        assert_eq!(u.lower_cf, w(1));
        assert!(u.lower_closed);
        assert_eq!(u.upper_cf, None);
        assert_eq!(p.gain_cf, [w(1), w(4)]);
        assert_eq!(p.polygon_dimension, 2);
    }
    #[test]
    fn signed_separated_uncertain_standards_sharply_bound_gain_without_prior() {
        let (p, u) = fit(
            &[r(b(-2, -1), 0, b(0, 0)), r(b(1, 3), 6, b(0, 0))],
            &[k(0, 0, 0, 0), k(6, 6, 0, 0)],
            Some(&[[-1, 1], [1, 1]]),
        );
        assert!(p.rank_one_witness.is_none());
        assert!(!p.nominal_supported);
        assert_eq!(u.lower_cf, q(6, 5));
        assert_eq!(u.upper_cf, Some(w(3)));
        assert!(u.lower_closed);
        assert_eq!(p.knots[0].corrected_cf, [w(-2), w(-1)]);
        assert_eq!(p.knots[1].corrected_cf, [w(1), w(3)]);
        assert_eq!(p.functional.unwrap().corrected_cf, [w(2), w(5)]);
    }
    #[test]
    fn signed_zero_and_asymmetric_read_error_have_attained_inverses() {
        let (p, u) = fit(
            &[r(b(-2, -2), -3, b(0, 0)), r(b(2, 2), 1, b(0, 0))],
            &[k(-2, -2, -1, 2)],
            None,
        );
        assert_eq!(p.polygon_dimension, 0);
        assert!(p.rank_one_witness.is_none());
        assert!(!p.nominal_supported);
        assert_eq!(u.lower_cf, w(1));
        assert_eq!(u.upper_cf, Some(w(1)));
        assert_eq!(p.gain_cf, [w(1), w(1)]);
        assert_eq!(p.zero_cf, [w(-1), w(-1)]);
        assert_eq!(p.vertices[0].standards, vec![[w(-2), w(0)], [w(2), w(0)]]);
        assert_eq!(p.knots[0].corrected_cf, [w(-3), w(0)]);
        assert_eq!(p.knots[0].nominal_unqualified_cf, [w(-4), w(-1)]);
        assert_eq!(p.knots[0].endpoints[0].error_cf, w(2));
        assert_eq!(p.knots[0].endpoints[1].error_cf, w(-1));
    }
    #[test]
    fn overlapping_truth_and_corrected_raw_margins_need_same_prior_transfer() {
        let rs = [
            r(b(0, 3), 4, [[0, 1], [3, 2]]),
            r(b(1, 2), 2, [[-1, 2], [1, 1]]),
        ];
        let Outcome::Issued{fit,..}=qualify(b(1,1),b(0,0),b(-9,9),&rs,&[k(0,0,0,0)],None).unwrap()
           else{panic!("each reference is attainable")};
        // A overlap [1,2], raw overlap {5/2}; separately nonempty, jointly impossible under b=0,g=1.
        assert!(fit.rank_one_witness.is_none());
        assert!(fit.nominal_supported);
    }
    #[test]
    fn incompatible_standards_separate_from_incompatible_qualified_prior() {
        let a = r(b(0, 0), 0, b(0, 0));
        let k = [k(0, 0, 0, 0)];
        for (z, alone) in [
            (r(b(0, 0), 1, b(0, 0)), true),
            (r(b(1, 1), 5, b(0, 0)), false),
            (r(b(1, 1), 0, b(0, 0)), true),
        ] {
            let Outcome::Incompatible{standards_only_gain}=qualify(b(1,2),b(0,0),b(-9,9),&[a,z],&k,None).unwrap() else{panic!("false transfer")};
            assert_eq!(standards_only_gain.is_none(), alone);
        }
    }
    #[test]
    fn disallow_extrapolation_malformed_qualified_numbers_and_nonpositive_gain() {
        let a = r(b(0, 0), 0, b(0, 0));
        let k = [k(0, 3, 0, 0)];
        assert!(matches!(
            qualify(b(1, 2), b(0, 0), b(-1, 2), &[a], &k, None),
            Ok(Outcome::OutsideRawDomain)
        ));
        assert!(matches!(
            qualify(
                b(1, 2),
                b(0, 0),
                b(1, 4),
                &[a],
                &[self::k(2, 2, 0, 0)],
                None
            ),
            Ok(Outcome::OutsideRawDomain)
        ));
        assert!(qualify(b(0, 2), b(0, 1), b(0, 4), &[a], &k, None).is_err());
        assert!(qualify(b(1, 2), b(0, 1), b(0, 4), &[a], &k, Some(&[])).is_err());
        assert!(qualify(b(1, 2), b(0, 1), b(0, 4), &[a], &k, Some(&[[1, 0]])).is_err());
    }
}
