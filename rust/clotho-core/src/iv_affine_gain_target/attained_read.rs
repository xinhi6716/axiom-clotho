//! Recondition an issued future summary on an actual signed probe report.
//! The CLI independently binds registration and receipt before invoking this algebra.
use super::{band, cf, enc, fit, q, valid_id, zero, Band, Exact, Fraction, Rat, Row, RowWitness};
use std::collections::BTreeSet;

type Point = [Rat; 2]; // common gain, offset

pub struct Knot {
    pub id: String,
    pub voltage: Fraction,
    pub reference: Band,
    pub latent: Band,
    pub weight: Fraction,
}
pub struct Probe {
    pub id: String,
    pub voltage: Fraction,
    pub reference: Band,
    pub latent: Band,
    /// Signed hard report-minus-true error, not an absolute width.
    pub error: Band,
}
pub struct Completion {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub summary_cf: Exact,
    pub knots: Vec<RowWitness>,
    pub calibration_rows: Vec<RowWitness>,
    pub probe: RowWitness,
    pub error_cf: Exact,
}
pub struct ResultBand {
    pub prior_support_cf: [Exact; 2],
    pub target_support_cf: [Exact; 2],
    pub width_reduction_cf: Exact,
    pub witnesses: [Completion; 2],
}
pub enum Outcome {
    PriorIncompatible,
    ReadIncompatible { prior_support_cf: [Exact; 2] },
    Conditioned(Box<ResultBand>),
}

fn value(p: &Point, r: &Rat, l: &Rat) -> Rat {
    l.add(&p[0].mul(r)).add(&p[1])
}

/// Sutherland–Hodgman clipping on the closed side f >= 0; segments, singleton
/// vertices, duplicate endpoints and supporting/tangent lines are intentional.
fn cut(poly: &[Point], f: impl Fn(&Point) -> Rat) -> Vec<Point> {
    let mut out = Vec::new();
    for i in 0..poly.len() {
        let a = &poly[i];
        let b = &poly[(i + 1) % poly.len()];
        let fa = f(a);
        let fb = f(b);
        if fa >= zero() {
            out.push(a.clone())
        }
        if (fa < zero() && fb > zero()) || (fb < zero() && fa > zero()) {
            let f = fa.div(&fa.sub(&fb));
            out.push(std::array::from_fn(|k| a[k].add(&f.mul(&b[k].sub(&a[k])))));
        }
    }
    out
}
struct Term<'a> {
    id: &'a str,
    r: Point,
    l: Point,
    w: Rat,
}
fn corner(k: &Term<'_>, high: bool) -> usize {
    usize::from(high != (k.w < zero()))
}
fn endpoint<'a>(poly: &'a [Point], target: &[Term<'_>], high: bool) -> (Rat, &'a Point) {
    let score = |p: &Point| {
        target.iter().fold(zero(), |s, k| {
            let i = corner(k, high);
            s.add(&k.w.mul(&value(p, &k.r[i], &k.l[i])))
        })
    };
    let mut best = (score(&poly[0]), &poly[0]);
    for p in &poly[1..] {
        let z = score(p);
        if (high && z > best.0) || (!high && z < best.0) {
            best = (z, p);
        }
    }
    best
}

/// Assumes independent closed local boxes *conditional* on one transfer and
/// on the caller's registration/matching gates. No held target values enter.
pub fn condition(
    gain: Band,
    offset: Band,
    rows: &[Row],
    probe: &Probe,
    target: &[Knot],
    report: Fraction,
) -> Result<Outcome, &'static str> {
    if rows.len() > 16 || !(1..=16).contains(&target.len()) {
        return Err("at most 16 prior rows and 1..=16 future knots");
    }
    if !valid_id(&probe.id) {
        return Err("invalid probe id");
    }
    let mut ids = BTreeSet::from([probe.id.as_str()]);
    let mut volts = BTreeSet::from([q(probe.voltage)?]);
    let mut prev = None;
    let mut t = Vec::new();
    for k in target {
        let v = q(k.voltage)?;
        if !valid_id(&k.id)
            || !ids.insert(&k.id)
            || !volts.insert(v.clone())
            || prev.as_ref().map_or(false, |x| x >= &v)
        {
            return Err("distinct valid identities and one increasing target branch required");
        }
        prev = Some(v);
        t.push(Term {
            id: &k.id,
            r: band(k.reference)?,
            l: band(k.latent)?,
            w: q(k.weight)?,
        });
    }
    let (pr, pl, pe, y) = (
        band(probe.reference)?,
        band(probe.latent)?,
        band(probe.error)?,
        q(report)?,
    );
    let c = match fit(band(gain)?, band(offset)?, rows, ids, volts)? {
        Some(c) => c,
        None => return Ok(Outcome::PriorIncompatible),
    };
    // The affine calibration helper stores the two exact arcs separately, both
    // in increasing-gain order. Following the upper one backwards closes P.
    let poly: Vec<_> = c
        .lower
        .iter()
        .chain(c.upper.iter().rev())
        .map(|(g, b)| [g.clone(), b.clone()])
        .collect();
    let prior = [endpoint(&poly, &t, false).0, endpoint(&poly, &t, true).0];
    // Existence of L,R,e with y=L+gR+b+e for this gain+offset is equivalent
    // to these two joint inequalities because g is strictly positive.
    let slice = cut(&poly, |p| y.sub(&value(p, &pr[0], &pl[0])).sub(&pe[0]));
    let slice = cut(&slice, |p| value(p, &pr[1], &pl[1]).add(&pe[1]).sub(&y));
    if slice.is_empty() {
        return Ok(Outcome::ReadIncompatible {
            prior_support_cf: enc(&prior),
        });
    }
    let lo = endpoint(&slice, &t, false);
    let hi = endpoint(&slice, &t, true);
    let mk = |(s, p): &(Rat, &Point), high: bool| {
        let knots = t
            .iter()
            .map(|k| {
                let i = corner(k, high);
                RowWitness {
                    id: k.id.to_owned(),
                    reference_cf: cf(&k.r[i]),
                    latent_cf: cf(&k.l[i]),
                    device_cf: cf(&value(p, &k.r[i], &k.l[i])),
                }
            })
            .collect();
        let truth = value(p, &pr[0], &pl[0]).max(y.sub(&pe[1]));
        let r = pr[0].clone().max(truth.sub(&p[1]).sub(&pl[1]).div(&p[0]));
        let l = truth.sub(&p[1]).sub(&p[0].mul(&r));
        let e = y.sub(&truth);
        debug_assert!(
            pl[0] <= l && l <= pl[1] && pr[0] <= r && r <= pr[1] && pe[0] <= e && e <= pe[1]
        );
        Completion {
            gain_cf: cf(&p[0]),
            offset_cf: cf(&p[1]),
            summary_cf: cf(s),
            knots,
            calibration_rows: c.rows_at(&p[0], &p[1]),
            probe: RowWitness {
                id: probe.id.clone(),
                reference_cf: cf(&r),
                latent_cf: cf(&l),
                device_cf: cf(&truth),
            },
            error_cf: cf(&e),
        }
    };
    debug_assert!(lo.0 >= prior[0] && hi.0 <= prior[1]);
    Ok(Outcome::Conditioned(Box::new(ResultBand {
        prior_support_cf: enc(&prior),
        target_support_cf: enc(&[lo.0.clone(), hi.0.clone()]),
        width_reduction_cf: cf(&prior[1].sub(&prior[0]).sub(&hi.0.sub(&lo.0))),
        witnesses: [mk(&lo, false), mk(&hi, true)],
    })))
}
