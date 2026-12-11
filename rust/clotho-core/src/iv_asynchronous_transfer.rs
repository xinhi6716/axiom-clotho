//! Physical H2-minus-H1 contrast under one unknown positive gain and a
//! nonparametric, slope-bounded additive zero measured by asynchronous standards.
//! All endpoint decisions and replay paths use exact rationals.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::clip_closed,
};
use std::cmp::Ordering;
type P = [Rat; 2];
pub const MAX_STANDARDS: usize = 16;
#[derive(Clone, Copy)]
pub struct Standard {
    pub tick: i64,
    pub amplitude: Band,
    pub reported: Fraction,
    pub error: Band,
}
struct Anchor {
    tick: i64,
    a: P,
    m: P, // raw minus additive reporting error
    r: Rat,
}
pub struct Endpoint {
    pub gain_cf: Exact,
    /// Zero at every standard in input order, then at the two read epochs.
    pub zeros_cf: Vec<Exact>,
    /// Reconstructed physical standard level and reporting error, in source order.
    pub standards_cf: Vec<[Exact; 2]>,
    /// In time order: [raw reported current, signed reporting error, physical value].
    pub reads_cf: [[Exact; 3]; 2],
}
pub struct Forecast {
    pub gain_cf: [Exact; 2],
    pub contrast_cf: [Exact; 2],
    pub shared_standards_no_direct_edge_cf: [Exact; 2],
    pub same_gain_unlinked_cf: [Exact; 2],
    pub endpoints: [Endpoint; 2],
}
fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn neg(x: &Rat) -> Rat {
    n(0).sub(x)
}
/// Largest possible z(t)-z(s) with the signed derivative in rates.
fn reach(t: i64, s: i64, rates: &P) -> Rat {
    n(t).sub(&n(s)).mul(&rates[usize::from(t >= s)])
}
fn rectify(x: &P, y: &P) -> Vec<P> {
    let mut p = vec![
        [x[0].clone(), y[0].clone()],
        [x[1].clone(), y[0].clone()],
        [x[1].clone(), y[1].clone()],
        [x[0].clone(), y[1].clone()],
    ];
    p.dedup();
    if p.len() > 1 && p.first() == p.last() {
        p.pop();
    }
    p
}
// Feasible scaled zero at one epoch, including restrictions from every standard.
fn at(rs: &[Anchor], t: i64, rate: &P, h: &Rat) -> P {
    let lower = rs
        .iter()
        .map(|r| h.mul(&r.m[0].sub(&reach(r.tick, t, rate))).sub(&r.a[1]))
        .max()
        .unwrap();
    let upper = rs
        .iter()
        .map(|r| h.mul(&r.m[1].add(&reach(t, r.tick, rate))).sub(&r.a[0]))
        .min()
        .unwrap();
    [lower, upper]
}
// q >= h*l_c+l_b and q <= h*u_c+u_b for the specified source lower/upper pair.
fn planes(i: &Anchor, j: &Anchor, t: [i64; 2], s: &P) -> [P; 2] {
    let [a, b] = t;
    [
        [
            i.m[0]
                .sub(&j.m[1])
                .sub(&reach(i.tick, b, s))
                .sub(&reach(a, j.tick, s)),
            j.a[0].sub(&i.a[1]),
        ],
        [
            j.m[1]
                .sub(&i.m[0])
                .add(&reach(b, j.tick, s))
                .add(&reach(i.tick, a, s)),
            i.a[1].sub(&j.a[0]),
        ],
    ]
}
fn extreme(poly: &[P], d: &Rat, k: usize) -> (Rat, P) {
    poly.iter()
        .map(|p| (p[0].mul(d).sub(&p[1]), p.clone()))
        .reduce(|a, b| {
            if k == 0 && a.0 > b.0 || k == 1 && a.0 < b.0 {
                b
            } else {
                a
            }
        })
        .unwrap()
}
/// `None` means the standards, signed rate and gain prior are jointly inconsistent.
/// The first report is attained; the second input is an independently issued raw
/// forecast, not a held report. External validity/ownership/issue time is a CLI gate.
pub fn forecast(
    gain: Band,
    drift: Band,
    sources: &[Standard],
    t: [i64; 2],
    first: Fraction,
    next: Band,
    errors: [Band; 2],
) -> Result<Option<Forecast>, &'static str> {
    if !(1..=MAX_STANDARDS).contains(&sources.len()) || t[1] <= t[0] {
        return Err("expected 1..16 standards and ordered read epochs");
    }
    let g = band(gain)?;
    let s = band(drift)?;
    if g[0] <= n(0) {
        return Err("strictly positive gain required");
    }
    let first = f(first)?;
    let next = band(next)?;
    let es = [band(errors[0])?, band(errors[1])?];
    let ds: P = std::array::from_fn(|k| next[k].sub(&first).sub(&es[1][1 - k]).add(&es[0][k]));
    let mut rs = Vec::with_capacity(sources.len());
    for r in sources {
        let a = band(r.amplitude)?;
        let e = band(r.error)?;
        let v = f(r.reported)?;
        rs.push(Anchor {
            tick: r.tick,
            a,
            m: [v.sub(&e[1]), v.sub(&e[0])],
            r: v,
        });
    }
    // h=1/g. All translated lower cones must meet all upper source bands.
    let mut hs = [n(1).div(&g[1]), n(1).div(&g[0])];
    for i in &rs {
        for j in &rs {
            let c = i.m[0].sub(&j.m[1]).sub(&reach(i.tick, j.tick, &s));
            let b = i.a[1].sub(&j.a[0]);
            match c.cmp(&n(0)) {
                Ordering::Less => hs[0] = hs[0].clone().max(b.div(&c)),
                Ordering::Greater => hs[1] = hs[1].clone().min(b.div(&c)),
                Ordering::Equal if b < n(0) => return Ok(None),
                _ => (),
            }
            if hs[0] > hs[1] {
                return Ok(None);
            }
        }
    }
    // Start with an enclosing rectangle from the very first standard; both
    // line extrema over the h interval are attained at an endpoint.
    let seed = planes(&rs[0], &rs[0], t, &s);
    let range: P = std::array::from_fn(|k| {
        let mut vals = hs.iter().map(|h| seed[k][0].mul(h).add(&seed[k][1]));
        let (a, b) = (vals.next().unwrap(), vals.next().unwrap());
        if k == 0 {
            a.min(b)
        } else {
            a.max(b)
        }
    });
    let mut poly = rectify(&hs, &range);
    for i in &rs {
        for j in &rs {
            let [lo, hi] = planes(i, j, t, &s);
            poly = clip_closed(&poly, &lo[0], &n(-1), &neg(&lo[1]));
            poly = clip_closed(&poly, &neg(&hi[0]), &n(1), &hi[1]);
        }
    }
    if poly.is_empty() {
        return Err("internal: empty marginal projection");
    }
    let separate = std::array::from_fn(|k| cf(&extreme(&poly, &ds[k], k).0));
    // Keep the actual standard values shared while dropping the direct edge.
    // The shortest bridge between read epochs via any standard uses one hop
    // to that standard and one back: adding another cannot shorten it by
    // the directed triangle inequality. Other nodes already have direct edges.
    for k in 0..2 {
        let via = rs
            .iter()
            .map(|r| reach(t[k], r.tick, &s).add(&reach(r.tick, t[1 - k], &s)))
            .min()
            .unwrap();
        poly = clip_closed(&poly, &neg(&via), &n(if k == 0 { -1 } else { 1 }), &n(0));
    }
    if poly.is_empty() {
        return Err("internal: empty source-linked projection");
    }
    let shared_standards = std::array::from_fn(|k| cf(&extreme(&poly, &ds[k], k).0));
    // Reinstate direct target-to-target bounded drift.
    poly = clip_closed(&poly, &neg(&reach(t[1], t[0], &s)), &n(1), &n(0));
    poly = clip_closed(&poly, &neg(&reach(t[0], t[1], &s)), &n(-1), &n(0));
    if poly.is_empty() {
        return Err("internal: empty joint projection");
    }
    let extremes: [(Rat, P); 2] = std::array::from_fn(|k| extreme(&poly, &ds[k], k));
    let contrast = std::array::from_fn(|k| cf(&extremes[k].0));
    let mut ends = Vec::new();
    for (k, (v, [h, q])) in extremes.into_iter().enumerate() {
        let g = n(1).div(&h);
        let a = at(&rs, t[0], &s, &h);
        let b = at(&rs, t[1], &s, &h);
        let w0 = a[0].clone().max(b[0].sub(&q));
        let w1 = w0.add(&q);
        if w0 > a[1] || w1 > b[1] {
            return Err("internal: invalid scaled zero endpoints");
        }
        let mut zs = Vec::new();
        let mut stds = Vec::new();
        for r in &rs {
            let w = at(&rs, r.tick, &s, &h)[0]
                .clone()
                .max(w0.sub(&h.mul(&reach(t[0], r.tick, &s))))
                .max(w1.sub(&h.mul(&reach(t[1], r.tick, &s))));
            let z = g.mul(&w);
            let x = r.a[0].clone().max(h.mul(&r.m[0]).sub(&w));
            let ex = r.r.sub(&g.mul(&x)).sub(&z);
            let m = r.r.sub(&ex);
            if x > r.a[1] || m < r.m[0] || m > r.m[1] {
                return Err("internal: invalid standard witness");
            }
            zs.push(cf(&z));
            stds.push([cf(&x), cf(&ex)]);
        }
        zs.extend([cf(&g.mul(&w0)), cf(&g.mul(&w1))]);
        let x0 = h.mul(&first.sub(&es[0][k])).sub(&w0);
        let x1 = h.mul(&next[k].sub(&es[1][1 - k])).sub(&w1);
        if x1.sub(&x0) != v {
            return Err("internal: endpoint replay mismatch");
        }
        ends.push(Endpoint {
            gain_cf: cf(&g),
            zeros_cf: zs,
            standards_cf: stds,
            reads_cf: [
                [cf(&first), cf(&es[0][k]), cf(&x0)],
                [cf(&next[k]), cf(&es[1][1 - k]), cf(&x1)],
            ],
        });
    }
    Ok(Some(Forecast {
        gain_cf: [cf(&n(1).div(&hs[1])), cf(&n(1).div(&hs[0]))],
        contrast_cf: contrast,
        same_gain_unlinked_cf: separate,
        shared_standards_no_direct_edge_cf: shared_standards,
        endpoints: ends.try_into().ok().unwrap(),
    }))
}
