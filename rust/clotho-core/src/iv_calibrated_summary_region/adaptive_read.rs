//! Register a policy for a second read conditional on the first attained report.
//! Hard bounded independent first error and exact (known signed bias) second reads.
//! Project vertices of the indistinguishable-pair polytope, not a sampled grid.
use super::next_read::Earlier;
use super::pair_read::{Cert, Probe, Target, World};
use super::{band, cf, clip, dot, hull, id_ok, n, neg, rat, Band, Clock, Exact, Line, Rat, P};
use std::collections::{BTreeMap, BTreeSet};

pub struct State {
    pub first_cf: Exact,
    pub width_cf: Exact,
    pub best_ids: Vec<String>,
}
pub struct Cell {
    pub first_lo_cf: Exact,
    pub first_hi_cf: Exact,
    pub best_ids: Vec<String>,
}
pub struct Fixed {
    pub id: String,
    pub width_cf: Exact,
    pub envelope_cf: Vec<[Exact; 2]>,
}
struct Support {
    poly: Vec<P>,
    first: Read,
    reads: Vec<Read>,
    envelopes: Vec<Vec<P>>,
    knots: Vec<Knot>,
}
pub struct Plan {
    support: Support,
    pub knots: Vec<State>,
    pub open_cells: Vec<Cell>,
    pub fixed: Vec<Fixed>,
    pub adaptive_width_cf: Exact,
    pub best_fixed_width_cf: Exact,
    pub best_fixed_ids: Vec<String>,
    pub worst_first_cf: Exact,
    pub worst_witnesses: Vec<(String, Cert)>,
    pub excluded: Vec<(String, &'static str)>,
}
pub enum Outcome {
    Hold(&'static str),
    Scored(Plan),
}
type V3 = [Rat; 3];
type H = [Rat; 4]; // a*g+b*offset+c*u+d >= 0
type Knot = (Rat, Rat, Rat); // reference, latent, signed weight
struct Read {
    id: String,
    r: Rat,
    latent: Rat,
    error: P,
}
fn rv(p: &Probe) -> Result<Read, &'static str> {
    Ok(Read {
        id: p.id.clone(),
        r: rat(p.reference)?,
        latent: rat(p.latent)?,
        error: band(p.error)?,
    })
}
fn signal(p: &P, r: &Rat, latent: &Rat) -> Rat {
    p[0].mul(r).add(&p[1]).add(latent)
}
fn cross3(a: &V3, b: &V3) -> V3 {
    [
        a[1].mul(&b[2]).sub(&a[2].mul(&b[1])),
        a[2].mul(&b[0]).sub(&a[0].mul(&b[2])),
        a[0].mul(&b[1]).sub(&a[1].mul(&b[0])),
    ]
}
fn dot3(a: &V3, b: &V3) -> Rat {
    a[0].mul(&b[0]).add(&a[1].mul(&b[1])).add(&a[2].mul(&b[2]))
}
fn row(h: &H) -> V3 {
    [h[0].clone(), h[1].clone(), h[2].clone()]
}
/// Exact intersection of three independent supporting planes.
fn vertex(a: &H, b: &H, c: &H) -> Option<V3> {
    let (a0, b0, c0) = (row(a), row(b), row(c));
    let x = cross3(&b0, &c0);
    let d = dot3(&a0, &x);
    if d == n(0) {
        return None;
    }
    let (y, z) = (cross3(&c0, &a0), cross3(&a0, &b0));
    Some(std::array::from_fn(|i| {
        neg(&x[i].mul(&a[3]).add(&y[i].mul(&b[3])).add(&z[i].mul(&c[3]))).div(&d)
    }))
}
/// List the top graph (not the lower hull), including support endpoints when
/// they have positive width. Degenerate point and line supports are allowed.
fn top(points: Vec<P>) -> Vec<P> {
    let mut max_by_x: BTreeMap<Rat, Rat> = BTreeMap::new();
    for v in points {
        max_by_x
            .entry(v[0].clone())
            .and_modify(|z| *z = z.clone().max(v[1].clone()))
            .or_insert(v[1].clone());
    }
    let mut h: Vec<P> = Vec::new();
    for (x, y) in max_by_x {
        let v = [x, y];
        while h.len() > 1 && super::cross(&h[h.len() - 2], &h[h.len() - 1], &v) >= n(0) {
            h.pop();
        }
        h.push(v);
    }
    h
}
fn minz(q: &Rat) -> Rat {
    q.clone().min(n(0))
}
fn maxz(q: &Rat) -> Rat {
    q.clone().max(n(0))
}
fn envelope(lines: &[Line], first: &Read, s: &Read, ts: &P) -> Vec<P> {
    // All indistinguishable pairs on the second read can be ordered as
    // (p,p+u*(1,-r2)), u>=0. Each original line must hold at both worlds.
    let v = [n(1), neg(&s.r)];
    let delta = first.r.sub(&s.r);
    let mut hs: Vec<H> = lines
        .iter()
        .map(|l| {
            let e = l[0].mul(&v[0]).add(&l[1].mul(&v[1]));
            [l[0].clone(), l[1].clone(), minz(&e), l[2].clone()]
        })
        .collect();
    hs.push([n(0), n(0), n(1), n(0)]);
    let abs_delta = maxz(&delta).sub(&minz(&delta));
    let limit = first.error[1].sub(&first.error[0]);
    if abs_delta != n(0) {
        hs.push([n(0), n(0), neg(&abs_delta), limit]);
    }
    let c = dot(ts, &v);
    let slope = maxz(&c).sub(&minz(&c));
    let mut src = BTreeSet::new();
    for i in 0..hs.len() {
        for j in 0..i {
            for k in 0..j {
                if let Some(p) = vertex(&hs[i], &hs[j], &hs[k]) {
                    if !src.contains(&p) && hs.iter().all(|l| dot3(&row(l), &p).add(&l[3]) >= n(0))
                    {
                        src.insert(p);
                    }
                }
            }
        }
    }
    let mut proj = Vec::new();
    for [g, b, u] in src {
        let y = signal(&[g, b], &first.r, &first.latent);
        let w = slope.mul(&u);
        proj.push([y.add(&first.error[0]).add(&maxz(&delta).mul(&u)), w.clone()]);
        proj.push([y.add(&first.error[1]).add(&minz(&delta).mul(&u)), w]);
    }
    top(proj)
}
// Interpolate on a closed upper graph. Every candidate shares the common first
// report support because u=0 permits every admissible single world.
fn width(h: &[P], x: &Rat) -> Rat {
    match h.binary_search_by(|p| p[0].cmp(x)) {
        Ok(i) => h[i][1].clone(),
        Err(i) => {
            let (a, b) = (&h[i - 1], &h[i]);
            a[1].add(&x.sub(&a[0]).mul(&b[1].sub(&a[1])).div(&b[0].sub(&a[0])))
        }
    }
}
fn winners(x: &Rat, env: &[Vec<P>], reads: &[Read]) -> (Rat, Vec<String>) {
    let ws: Vec<_> = env.iter().map(|h| width(h, x)).collect();
    let w = ws.iter().min().expect("nonempty admitted menu");
    (
        w.clone(),
        reads
            .iter()
            .zip(&ws)
            .filter(|(_, a)| *a == w)
            .map(|(r, _)| r.id.clone())
            .collect(),
    )
}
/// Reconstruct a pair at the certified width and first report by clipping the
/// original gain/offset polygon; the two worlds share BOTH report values.
fn witness(
    p: &[P],
    lines: &[Line],
    first: &Read,
    s: &Read,
    ts: &P,
    knots: &[Knot],
    x: &Rat,
    w: &Rat,
) -> Result<Cert, &'static str> {
    let d = ts[0].sub(&ts[1].mul(&s.r));
    let u = if d == n(0) {
        n(0)
    } else {
        w.div(&maxz(&d).sub(&minz(&d)))
    };
    let v = [u.clone(), neg(&s.r.mul(&u))];
    let mut pp = p.to_vec();
    for l in lines {
        pp = clip(
            &pp,
            &[
                l[0].clone(),
                l[1].clone(),
                l[2].add(&l[0].mul(&v[0])).add(&l[1].mul(&v[1])),
            ],
        );
    }
    let shift = first.r.sub(&s.r).mul(&u);
    // x-e_hi <= first(p), first(p+v) <= x-e_lo (and the other two inequalities).
    pp = clip(
        &pp,
        &[
            first.r.clone(),
            n(1),
            first.latent.add(&minz(&shift)).add(&first.error[1]).sub(x),
        ],
    );
    pp = clip(
        &pp,
        &[
            neg(&first.r),
            n(-1),
            x.sub(&first.error[0]).sub(&first.latent).sub(&maxz(&shift)),
        ],
    );
    let a = pp.first().ok_or("internal unattained adaptive width")?;
    let b = [a[0].add(&v[0]), a[1].add(&v[1])];
    let y2 = signal(a, &s.r, &s.latent).add(&s.error[0]);
    let world = |z: &P| {
        let k: Vec<_> = knots.iter().map(|(r, l, _)| signal(z, r, l)).collect();
        let summary = knots
            .iter()
            .zip(&k)
            .fold(n(0), |v, ((_, _, w), a)| v.add(&w.mul(a)));
        World {
            gain_cf: cf(&z[0]),
            offset_cf: cf(&z[1]),
            summary_cf: cf(&summary),
            knots_cf: k.iter().map(cf).collect(),
            errors_cf: vec![
                cf(&x.sub(&signal(z, &first.r, &first.latent))),
                cf(&s.error[0]),
            ],
        }
    };
    let (lo, hi) = if d < n(0) { (&b, a) } else { (a, &b) };
    Ok(Cert {
        width_cf: cf(w),
        same_report_cf: vec![cf(x), cf(&y2)],
        low_world: world(lo),
        high_world: world(hi),
    })
}
pub fn plan(
    clock: Clock,
    gain: Band,
    offset: Band,
    earlier: &[Earlier],
    target: &[Target],
    first: &Probe,
    second: &[Probe],
) -> Result<Outcome, &'static str> {
    if earlier.len() > 6 || !(1..=12).contains(&target.len()) || !(1..=8).contains(&second.len()) {
        return Err(
            "requires 0..6 earlier rows, 1..12 signed target knots, 1..8 registered second reads",
        );
    }
    let (g, b) = (band(gain)?, band(offset)?);
    if g[0] <= n(0) {
        return Err("positive gain required");
    }
    let mut ids = BTreeSet::new();
    let mut name = |k: &str| {
        if id_ok(k) && ids.insert(k.to_owned()) {
            Ok(())
        } else {
            Err("duplicate or malformed identifier")
        }
    };
    let mut earlier_volts = BTreeSet::new();
    let mut lines = vec![
        [n(1), n(0), neg(&g[0])],
        [n(-1), n(0), g[1].clone()],
        [n(0), n(1), neg(&b[0])],
        [n(0), n(-1), b[1].clone()],
    ];
    for row in earlier {
        name(&row.id)?;
        if !earlier_volts.insert(rat(row.voltage)?) {
            return Err("duplicate earlier voltage");
        }
        let (d, r, l) = (band(row.device)?, band(row.reference)?, band(row.latent)?);
        lines.push([r[1].clone(), n(1), l[1].sub(&d[0])]);
        lines.push([neg(&r[0]), n(-1), d[1].sub(&l[0])]);
    }
    let (mut knots, mut prev, mut ts) = (Vec::new(), None, [n(0), n(0)]);
    for k in target {
        name(&k.id)?;
        let v = rat(k.voltage)?;
        if !earlier_volts.insert(v.clone()) || prev.as_ref().is_some_and(|x| x >= &v) {
            return Err("unique ordered target voltages required");
        }
        prev = Some(v);
        let (r, l, w) = (rat(k.reference)?, rat(k.latent)?, rat(k.weight)?);
        ts[0] = ts[0].add(&r.mul(&w));
        ts[1] = ts[1].add(&w);
        knots.push((r, l, w));
    }
    for q in std::iter::once(first).chain(second.iter()) {
        name(&q.id)?;
        if earlier_volts.contains(&rat(q.voltage)?) {
            return Err("probe aliases prior or target");
        }
        if q.cost == 0 {
            return Err("positive cost required");
        }
    }
    let f = rv(first)?;
    let mut candidates = Vec::new();
    for s in second {
        if s.cost != second[0].cost {
            return Err("registered second actions must have equal cost");
        }
        let r = rv(s)?;
        if r.error[0] != r.error[1] {
            return Err("second error must be a known signed point, not an interval");
        }
        candidates.push(r);
    }
    let (reg, issue, tgt) = (clock.registered_tick, clock.issue_tick, clock.target_tick);
    if !(reg < issue
        && issue < first.acquire_tick
        && first.acquire_tick < first.available_tick
        && first.available_tick < tgt)
        || earlier.iter().any(|r| {
            !(reg < r.acquired_tick && r.acquired_tick < r.received_tick && r.received_tick < issue)
        })
    {
        return Ok(Outcome::Hold("hold_timing"));
    }
    if !first.attainable {
        return Ok(Outcome::Hold("hold_first_unattainable"));
    }
    let mut p = hull(vec![
        [g[0].clone(), b[0].clone()],
        [g[0].clone(), b[1].clone()],
        [g[1].clone(), b[1].clone()],
        [g[1].clone(), b[0].clone()],
    ]);
    for l in &lines[4..] {
        p = clip(&p, l);
        if p.is_empty() {
            return Ok(Outcome::Hold("calibration_incompatible"));
        }
    }
    let (mut reads, mut excluded) = (Vec::new(), Vec::new());
    for (s, r) in second.iter().zip(candidates) {
        if !s.attainable {
            excluded.push((r.id, "hold_unattainable"));
        } else if !(first.available_tick < s.acquire_tick
            && s.acquire_tick < s.available_tick
            && s.available_tick < tgt)
        {
            excluded.push((r.id, "hold_timing"));
        } else {
            reads.push(r);
        }
    }
    if reads.is_empty() {
        return Ok(Outcome::Hold("hold_no_eligible"));
    }
    let env: Vec<_> = reads.iter().map(|r| envelope(&lines, &f, r, &ts)).collect();
    if env.iter().any(Vec::is_empty) {
        return Err("internal empty conditional envelope");
    }
    let mut xs: BTreeSet<_> = env.iter().flatten().map(|p| p[0].clone()).collect();
    // All curves are affine between old knots. A change in the optimum can
    // ALSO occur at an interior crossing of two affine pieces.
    let old: Vec<_> = xs.iter().cloned().collect();
    for ab in old.windows(2) {
        let (a, b) = (&ab[0], &ab[1]);
        let w: Vec<_> = env.iter().map(|h| (width(h, a), width(h, b))).collect();
        for i in 0..w.len() {
            for j in 0..i {
                let da = w[i].0.sub(&w[j].0);
                let db = w[i].1.sub(&w[j].1);
                if (da < n(0) && db > n(0)) || (da > n(0) && db < n(0)) {
                    xs.insert(a.add(&b.sub(a).mul(&da).div(&da.sub(&db))));
                }
            }
        }
    }
    let xs: Vec<_> = xs.into_iter().collect();
    let states: Vec<_> = xs.iter().map(|x| winners(x, &env, &reads)).collect();
    let mut ix = 0;
    for i in 1..states.len() {
        if states[i].0 > states[ix].0 {
            ix = i;
        }
    }
    let w = &states[ix].0;
    let y = &xs[ix];
    let fw: Vec<_> = env
        .iter()
        .map(|h| {
            h.iter()
                .map(|x| x[1].clone())
                .max()
                .expect("nonempty upper graph")
        })
        .collect();
    let best = fw.iter().min().expect("nonempty eligible menu");
    if w > best {
        return Err("internal adaptive/fixed order failure");
    }
    let worst_witnesses = reads
        .iter()
        .zip(&env)
        .map(|(s, h)| {
            Ok((
                s.id.clone(),
                witness(&p, &lines, &f, s, &ts, &knots, y, &width(h, y))?,
            ))
        })
        .collect::<Result<Vec<_>, &'static str>>()?;
    Ok(Outcome::Scored(Plan {
        adaptive_width_cf: cf(w),
        best_fixed_width_cf: cf(best),
        worst_first_cf: cf(y),
        best_fixed_ids: reads
            .iter()
            .zip(&fw)
            .filter(|(_, v)| *v == best)
            .map(|(r, _)| r.id.clone())
            .collect(),
        knots: xs
            .iter()
            .zip(&states)
            .map(|(x, (w, ids))| State {
                first_cf: cf(x),
                width_cf: cf(w),
                best_ids: ids.clone(),
            })
            .collect(),
        open_cells: xs
            .windows(2)
            .map(|a| Cell {
                first_lo_cf: cf(&a[0]),
                first_hi_cf: cf(&a[1]),
                best_ids: winners(&a[0].add(&a[1]).div(&n(2)), &env, &reads).1,
            })
            .collect(),
        fixed: reads
            .iter()
            .zip(&fw)
            .zip(&env)
            .map(|((r, w), h)| Fixed {
                id: r.id.clone(),
                width_cf: cf(w),
                envelope_cf: h.iter().map(|x| [cf(&x[0]), cf(&x[1])]).collect(),
            })
            .collect(),
        worst_witnesses,
        excluded,
        support: Support {
            poly: p,
            first: f,
            reads,
            envelopes: env,
            knots,
        },
    }))
}

/// Evaluation on an actual observation is separate from prospective minimax
/// planning. The caller must gate identity, route and two-stage chronology.
impl Plan {
    /// Ties are retained for audit; the preregistered roster order determines
    /// the single action. No clipping to the closest plausible report.
    pub fn choose(
        &self,
        first: super::Fraction,
    ) -> Result<Option<(String, Vec<String>, Exact)>, &'static str> {
        let x = rat(first)?;
        let h = &self.support.envelopes[0];
        if x < h[0][0] || x > h[h.len() - 1][0] {
            return Ok(None);
        }
        let (w, ids) = winners(&x, &self.support.envelopes, &self.support.reads);
        Ok(Some((ids[0].clone(), ids, cf(&w))))
    }
    /// Actual target range after the selected observation. Neither observation
    /// is a target. No range is returned if no single calibration fits both.
    pub fn condition(
        &self,
        first: super::Fraction,
        id: &str,
        second: super::Fraction,
    ) -> Result<Option<(World, World)>, &'static str> {
        let Some((chosen,_,_))=self.choose(first)? else{return Ok(None)};
        if chosen != id {
            return Err("second identity is not the frozen policy choice");
        }
        let (x, y) = (rat(first)?, rat(second)?);
        let f = &self.support.first;
        let s = self
            .support
            .reads
            .iter()
            .find(|q| q.id == id)
            .ok_or("unknown second identity")?;
        let mut poly = self.support.poly.clone();
        for (r, z) in [(f, &x), (s, &y)] {
            poly = clip(
                &poly,
                &[r.r.clone(), n(1), r.latent.add(&r.error[1]).sub(z)],
            );
            poly = clip(
                &poly,
                &[neg(&r.r), n(-1), z.sub(&r.error[0]).sub(&r.latent)],
            );
        }
        if poly.is_empty() {
            return Ok(None);
        }
        let make = |p: &P| {
            let k: Vec<_> = self
                .support
                .knots
                .iter()
                .map(|(r, l, _)| signal(p, r, l))
                .collect();
            let summary = self
                .support
                .knots
                .iter()
                .zip(&k)
                .fold(n(0), |v, ((_, _, w), a)| v.add(&w.mul(a)));
            (
                summary.clone(),
                World {
                    gain_cf: cf(&p[0]),
                    offset_cf: cf(&p[1]),
                    summary_cf: cf(&summary),
                    knots_cf: k.iter().map(cf).collect(),
                    errors_cf: vec![
                        cf(&x.sub(&signal(p, &f.r, &f.latent))),
                        cf(&y.sub(&signal(p, &s.r, &s.latent))),
                    ],
                },
            )
        };
        let mut ends: Vec<_> = poly.iter().map(make).collect();
        ends.sort_by(|a, b| a.0.cmp(&b.0));
        let hi = ends.pop().expect("nonempty polygon").1;
        let lo = ends
            .into_iter()
            .next()
            .map(|v| v.1)
            .unwrap_or_else(|| make(&poly[0]).1);
        Ok(Some((lo, hi)))
    }
}
