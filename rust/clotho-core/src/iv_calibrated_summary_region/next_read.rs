//! Sharp worst-case selection of one equal-cost scalar observation. All data
//! other than earlier qualified calibration rows are prospective design inputs.
use super::{band, cf, clip, hull, id_ok, n, neg, rat, Band, Clock, Exact, Fraction, Rat, P};
use std::collections::BTreeSet;

pub struct Earlier {
    pub id: String,
    pub voltage: Fraction,
    pub acquired_tick: i64,
    pub received_tick: i64,
    pub device: Band,
    pub reference: Band,
    pub latent: Band,
}
pub struct Target {
    pub id: String,
    pub voltage: Fraction,
    pub weight: Fraction,
    pub reference: Band,
    pub latent: Band,
}
pub struct Candidate {
    pub id: String,
    pub voltage: Fraction,
    pub acquire_tick: i64,
    pub available_tick: i64,
    pub cost: u32,
    pub attainable: bool,
    pub reference: Band,
    pub latent: Band,
    pub error: Band,
}
pub struct World {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub summary_cf: Exact,
    pub knots_cf: Vec<Exact>,
    pub observation: Option<Observation>,
}
pub struct Observation {
    pub true_cf: Exact,
    pub error_cf: Exact,
    pub reference_cf: Exact,
    pub latent_cf: Exact,
}
pub struct Witness {
    pub width_cf: Exact,
    pub same_report_cf: Option<Exact>,
    pub low_world: World,
    pub high_world: World,
}
pub struct Evaluated {
    pub id: String,
    pub status: &'static str,
    pub worst_case: Option<Witness>,
}
pub struct Plan {
    pub no_read: Witness,
    pub candidates: Vec<Evaluated>,
    pub best_ids: Vec<String>,
    pub latest_ids: Vec<String>,
    pub recommend_no_read: bool,
    pub eligible_count: usize,
}
pub enum Outcome {
    TimingHold,
    Incompatible,
    Scored(Plan),
}

type Knot = (P, P, Rat); // reference, latent, signed weight
#[derive(Clone)]
struct Probe {
    r: P,
    l: P,
    e: P,
}
struct Pair {
    lo: P,
    hi: P,
    width: Rat,
}
fn z(p: &P, r: &P, l: &P, k: usize) -> Rat {
    l[k].add(&p[0].mul(&r[k])).add(&p[1])
}
fn knot_values(t: &[Knot], p: &P, high: bool) -> (Rat, Vec<Rat>) {
    let vals: Vec<_> = t
        .iter()
        .map(|(r, l, w)| z(p, r, l, usize::from(high != (*w < n(0)))))
        .collect();
    (
        t.iter()
            .zip(&vals)
            .fold(n(0), |s, ((_, _, w), d)| s.add(&w.mul(d))),
        vals,
    )
}
fn extremes(t: &[Knot], poly: &[P]) -> Pair {
    // For positive gain each sign-fixed target support is affine in (g,b).
    let mut low = (knot_values(t, &poly[0], false).0, &poly[0]);
    let mut high = (knot_values(t, &poly[0], true).0, &poly[0]);
    for p in &poly[1..] {
        let l = knot_values(t, p, false).0;
        let h = knot_values(t, p, true).0;
        if l < low.0 {
            low = (l, p);
        }
        if h > high.0 {
            high = (h, p);
        }
    }
    Pair {
        lo: low.1.clone(),
        hi: high.1.clone(),
        width: high.0.sub(&low.0),
    }
}
fn witness(t: &[Knot], pair: &Pair, obs: Option<(&Rat, &Probe)>) -> Witness {
    let mk = |p: &P, high: bool| {
        let (s, d) = knot_values(t, p, high);
        let observation = obs.map(|(y, q)| {
            // Construct the actual nuisance decomposition, not just membership of y.
            let truth = z(p, &q.r, &q.l, 0).max(y.sub(&q.e[1]));
            let er = y.sub(&truth);
            let r = q.r[0].clone().max(truth.sub(&p[1]).sub(&q.l[1]).div(&p[0]));
            let l = truth.sub(&p[1]).sub(&p[0].mul(&r));
            Observation {
                true_cf: cf(&truth),
                error_cf: cf(&er),
                reference_cf: cf(&r),
                latent_cf: cf(&l),
            }
        });
        World {
            gain_cf: cf(&p[0]),
            offset_cf: cf(&p[1]),
            summary_cf: cf(&s),
            knots_cf: d.iter().map(cf).collect(),
            observation,
        }
    };
    Witness {
        width_cf: cf(&pair.width),
        same_report_cf: obs.map(|(y, _)| cf(y)),
        low_world: mk(&pair.lo, false),
        high_world: mk(&pair.hi, true),
    }
}
fn worst(poly: &[P], t: &[Knot], q: &Probe) -> (Pair, Rat) {
    let mut breakpoints = BTreeSet::new();
    for p in poly {
        for k in 0..2 {
            breakpoints.insert(z(p, &q.r, &q.l, k).add(&q.e[k]));
        }
    }
    let mut best: Option<(Pair, Rat)> = None;
    for y in breakpoints {
        // y >= rlo*g+b+llo+elo and y <= rhi*g+b+lhi+ehi.
        let p = clip(poly, &[neg(&q.r[0]), n(-1), y.sub(&q.l[0]).sub(&q.e[0])]);
        let p = clip(&p, &[q.r[1].clone(), n(1), q.l[1].add(&q.e[1]).sub(&y)]);
        debug_assert!(!p.is_empty());
        let pair = extremes(t, &p);
        if best.as_ref().map_or(true, |(s, _)| pair.width > s.width) {
            best = Some((pair, y));
        }
    }
    best.expect("nonempty bounded calibration has a vertex and report")
}
fn identity(
    id: &str,
    v: Fraction,
    ids: &mut BTreeSet<String>,
    vs: &mut BTreeSet<Rat>,
) -> Result<Rat, &'static str> {
    let x = rat(v)?;
    if !id_ok(id) || !ids.insert(id.to_string()) || !vs.insert(x.clone()) {
        return Err("require distinct valid IDs and voltages");
    }
    Ok(x)
}
pub fn plan(
    clock: Clock,
    gain: Band,
    offset: Band,
    rows: &[Earlier],
    target: &[Target],
    candidates: &[Candidate],
) -> Result<Outcome, &'static str> {
    if rows.len() > 16 || !(1..=16).contains(&target.len()) || !(1..=16).contains(&candidates.len())
    {
        return Err("require 0..=16 earlier rows, 1..=16 target knots and 1..=16 alternatives");
    }
    let g = band(gain)?;
    let b = band(offset)?;
    if g[0] <= n(0) {
        return Err("strictly positive gain prior required");
    }
    let mut ids = BTreeSet::new();
    let mut vs = BTreeSet::new();
    let mut constraints = Vec::new();
    for row in rows {
        identity(&row.id, row.voltage, &mut ids, &mut vs)?;
        let (d, r, l) = (band(row.device)?, band(row.reference)?, band(row.latent)?);
        constraints.push([r[1].clone(), n(1), l[1].sub(&d[0])]);
        constraints.push([neg(&r[0]), n(-1), d[1].sub(&l[0])]);
    }
    let mut t = Vec::new();
    let mut previous = None;
    for row in target {
        let v = identity(&row.id, row.voltage, &mut ids, &mut vs)?;
        if previous.as_ref().is_some_and(|x| *x >= v) {
            return Err("target must be one strictly increasing registered branch");
        }
        previous = Some(v);
        t.push((band(row.reference)?, band(row.latent)?, rat(row.weight)?));
    }
    let mut probes = Vec::new();
    for row in candidates {
        identity(&row.id, row.voltage, &mut ids, &mut vs)?;
        if row.cost == 0 || row.cost != candidates[0].cost {
            return Err("only mutually exclusive equal positive cost alternatives supported");
        }
        probes.push(Probe {
            r: band(row.reference)?,
            l: band(row.latent)?,
            e: band(row.error)?,
        });
    }
    let reg = clock.registered_tick;
    let issue = clock.issue_tick;
    let end = clock.target_tick;
    if !(reg < issue && issue < end)
        || rows.iter().any(|x| {
            !(reg < x.acquired_tick && x.acquired_tick < x.received_tick && x.received_tick < issue)
        })
    {
        return Ok(Outcome::TimingHold);
    }
    let mut poly = hull(vec![
        [g[0].clone(), b[0].clone()],
        [g[1].clone(), b[0].clone()],
        [g[0].clone(), b[1].clone()],
        [g[1].clone(), b[1].clone()],
    ]);
    for line in constraints {
        poly = clip(&poly, &line);
        if poly.is_empty() {
            return Ok(Outcome::Incompatible);
        }
    }
    let base = extremes(&t, &poly);
    let mut out = Vec::new();
    let mut scores = Vec::new();
    for (a, q) in candidates.iter().zip(probes) {
        let (status, certificate) = if !a.attainable {
            ("hold_unattainable", None)
        } else if !(issue < a.acquire_tick
            && a.acquire_tick < a.available_tick
            && a.available_tick < end)
        {
            ("hold_timing", None)
        } else {
            let (best, y) = worst(&poly, &t, &q);
            debug_assert!(best.width <= base.width);
            let certificate = witness(&t, &best, Some((&y, &q)));
            scores.push((a, best.width));
            ("eligible", Some(certificate))
        };
        out.push(Evaluated {
            id: a.id.clone(),
            status,
            worst_case: certificate,
        });
    }
    let best = scores.iter().map(|(_, w)| w).min();
    let last = scores.iter().map(|(a, _)| a.available_tick).max();
    Ok(Outcome::Scored(Plan {
        no_read: witness(&t, &base, None),
        candidates: out,
        best_ids: scores
            .iter()
            .filter(|(_, w)| Some(w) == best)
            .map(|(a, _)| a.id.clone())
            .collect(),
        latest_ids: scores
            .iter()
            .filter(|(a, _)| Some(a.available_tick) == last)
            .map(|(a, _)| a.id.clone())
            .collect(),
        recommend_no_read: best.map_or(true, |w| *w >= base.width),
        eligible_count: scores.len(),
    }))
}
