//! Attainable signed even/odd residuals at two opposite normalized levels.
//! One pair of true endpoint ordinates and one secant must explain both reads.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::{clip_closed, hull},
};
use std::collections::BTreeMap;

type P = [Rat; 2];
type Domain = [Rat; 4];
pub type XY = [Exact; 2];
pub type Source = [Exact; 4];
fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}
fn enc(p: &P) -> XY {
    [cf(&p[0]), cf(&p[1])]
}
fn corners(a: &P, b: &P) -> Vec<P> {
    let mut pts = Vec::new();
    for x in a {
        for y in b {
            pts.push([x.clone(), y.clone()]);
        }
    }
    pts
}
fn ordinate(report: &Rat, err: &P) -> P {
    [report.sub(&err[1]), report.sub(&err[0])]
}
fn zeros_in(b: &P) -> bool {
    b[0] <= n(0) && n(0) <= b[1]
}
fn bounds(poly: &[P], ix: usize) -> P {
    let it = poly.iter().map(|p| &p[ix]);
    [it.clone().min().unwrap().clone(), it.max().unwrap().clone()]
}
fn origin_in(poly: &[P]) -> bool {
    let mut p = poly.to_vec();
    for (a, b) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        p = clip_closed(&p, &n(a), &n(b), &n(0));
    }
    !p.is_empty()
}
pub struct Issued {
    pub s_cf: Exact,
    /// Full (minus report, plus report) joint affine forecast.
    pub raw_pair_polygon_cf: Vec<XY>,
    /// For each vertex, [true left, true right, signed minus error, signed plus error].
    pub vertex_witnesses_cf: Vec<Source>,
}
pub struct Scored {
    /// Vertices of all simultaneously feasible (E,O); not their Cartesian product.
    pub coefficient_polygon_cf: Vec<XY>,
    /// For each vertex, true ordinates [left, right, minus, plus].
    pub vertex_witnesses_cf: Vec<Source>,
    pub even_bounds_cf: XY,
    pub odd_bounds_cf: XY,
    pub affine_compatible: bool,
    pub quadratic_compatible: bool,
    pub odd_only_compatible: bool,
    /// Diagnostic only: each observed report fits some, not necessarily one, secant.
    pub separate_affine_compatible: bool,
}
pub struct Prepared {
    anchors: Vec<P>,
    s: Rat,
    k: Rat,
    interior_errors: [P; 2],
}

/// L,R must straddle physical zero. The two actual future levels must lie
/// strictly inside and be mirrors about (L+R)/2, not necessarily about zero.
/// Error means raw report minus true response; all four bands are Cartesian.
pub fn prepare(
    levels: [Fraction; 4],
    gain: Band,
    errors: [Band; 4],
    reports: [Fraction; 2],
) -> Result<Option<Prepared>, &'static str> {
    let (l, r, m, p) = (f(levels[0])?, f(levels[1])?, f(levels[2])?, f(levels[3])?);
    let g = band(gain)?;
    if !(l < n(0) && n(0) < r && l < m && m < p && p < r && l.add(&r) == m.add(&p) && n(0) < g[0]) {
        return Err("require signed anchors, exactly mirrored distinct strict interiors and positive secant gain");
    }
    let (u, v) = (
        ordinate(&f(reports[0])?, &band(errors[0])?),
        ordinate(&f(reports[1])?, &band(errors[1])?),
    );
    let interior_errors = [band(errors[2])?, band(errors[3])?];
    let w = r.sub(&l);
    let s = p.sub(&m).div(&w);
    let k = n(1).sub(&s.mul(&s));
    let anchor_box = hull(corners(&u, &v));
    let a = clip_closed(&anchor_box, &n(-1), &n(1), &g[1].mul(&w));
    let anchors = clip_closed(&a, &n(1), &n(-1), &n(0).sub(&g[0].mul(&w)));
    Ok((!anchors.is_empty()).then_some(Prepared {
        anchors,
        s,
        k,
        interior_errors,
    }))
}
impl Prepared {
    fn chords(&self, a: &P) -> P {
        let sum = a[0].add(&a[1]);
        let delta = self.s.mul(&a[1].sub(&a[0]));
        [sum.sub(&delta).div(&n(2)), sum.add(&delta).div(&n(2))]
    }
    // Affine image of anchor polygon × two independent closed intervals.
    // Every output vertex has an input vertex witness; convex interpolation
    // of these witnesses reconstructs any interior point with common endpoints.
    fn project(&self, z: &[P; 2], map: impl Fn(&P, &P) -> P) -> (Vec<P>, Vec<Source>) {
        let z = corners(&z[0], &z[1]);
        let mut witness = BTreeMap::<P, Domain>::new();
        for a in &self.anchors {
            for t in &z {
                witness
                    .entry(map(a, t))
                    .or_insert_with(|| [a[0].clone(), a[1].clone(), t[0].clone(), t[1].clone()]);
            }
        }
        let poly = hull(witness.keys().cloned().collect());
        let ws = poly
            .iter()
            .map(|p| std::array::from_fn(|i| cf(&witness[p][i])))
            .collect();
        (poly, ws)
    }
    fn affine(&self) -> (Vec<P>, Vec<Source>) {
        self.project(&self.interior_errors, |a, t| {
            let c = self.chords(a);
            [c[0].add(&t[0]), c[1].add(&t[1])]
        })
    }
    pub fn issue(&self) -> Issued {
        let (p, ws) = self.affine();
        Issued {
            s_cf: cf(&self.s),
            raw_pair_polygon_cf: p.iter().map(enc).collect(),
            vertex_witnesses_cf: ws,
        }
    }
    pub fn score(&self, reports: [Fraction; 2]) -> Result<Scored, &'static str> {
        let reads = [f(reports[0])?, f(reports[1])?];
        let ys = std::array::from_fn(|i| ordinate(&reads[i], &self.interior_errors[i]));
        let (p, ws) = self.project(&ys, |a, t| {
            let c = self.chords(a);
            let lo = t[0].sub(&c[0]);
            let hi = t[1].sub(&c[1]);
            let two_k = n(2).mul(&self.k);
            [
                hi.add(&lo).div(&two_k),
                hi.sub(&lo).div(&two_k.mul(&self.s)),
            ]
        });
        let (e, o) = (bounds(&p, 0), bounds(&p, 1));
        let (raw, _) = self.affine();
        let separate = (0..2).all(|i| {
            let b = bounds(&raw, i);
            b[0] <= reads[i] && reads[i] <= b[1]
        });
        Ok(Scored {
            coefficient_polygon_cf: p.iter().map(enc).collect(),
            vertex_witnesses_cf: ws,
            even_bounds_cf: enc(&e),
            odd_bounds_cf: enc(&o),
            affine_compatible: origin_in(&p),
            quadratic_compatible: zeros_in(&o),
            odd_only_compatible: zeros_in(&e),
            separate_affine_compatible: separate,
        })
    }
}
