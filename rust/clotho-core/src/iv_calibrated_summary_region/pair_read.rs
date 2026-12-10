//! Exact prospective two-read design for point-transfer I–V targets with
//! independent, signed bounded report errors at each registered probe.
pub mod mixed;
use super::next_read::Earlier;
use super::{
    band, cf, clip, diff, dot, hull, id_ok, n, neg, rat, Band, Clock, Exact, Fraction, Line, Rat, P,
};
use std::collections::{BTreeMap, BTreeSet};

pub struct Target {
    pub id: String,
    pub voltage: Fraction,
    pub weight: Fraction,
    pub reference: Fraction,
    pub latent: Fraction,
}
pub struct Probe {
    pub id: String,
    pub voltage: Fraction,
    pub acquire_tick: i64,
    pub available_tick: i64,
    pub cost: u32,
    pub attainable: bool,
    pub reference: Fraction,
    pub latent: Fraction,
    pub error: Band,
}
pub struct Schedule {
    pub id: String,
    pub first: String,
    pub second: String,
    pub attainable: bool,
}
pub struct World {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub summary_cf: Exact,
    pub knots_cf: Vec<Exact>,
    pub errors_cf: Vec<Exact>,
}
pub struct Cert {
    pub width_cf: Exact,
    pub same_report_cf: Vec<Exact>,
    pub low_world: World,
    pub high_world: World,
}
pub struct PairResult {
    pub id: String,
    pub status: &'static str,
    pub worst_case: Option<Cert>,
    pub single_widths_cf: Option<[Exact; 2]>,
}
pub struct Plan {
    pub no_read: Cert,
    pub pairs: Vec<PairResult>,
    pub best_ids: Vec<String>,
    pub latest_ids: Vec<String>,
    pub eligible_count: usize,
    pub recommend_no_read: bool,
}
pub enum Outcome {
    TimingHold,
    Incompatible,
    Scored(Plan),
}

type Knot = (Rat, Rat, Rat); // known reference, latent, weight
struct Read {
    r: Rat,
    l: Rat,
    e: P,
}
struct Model {
    p: Vec<P>,        // feasible common calibration
    lines: Vec<Line>, // H-representation needed to reconstruct two original worlds
    diffs: Vec<P>,    // Minkowski difference P-P
    knots: Vec<Knot>,
    ts: P, // target direction; constant cancels from the width
}
fn restrict(d: &[P], e: &Read) -> Vec<P> {
    let w = e.e[1].sub(&e.e[0]);
    let m = clip(d, &[e.r.clone(), n(1), w.clone()]);
    clip(&m, &[neg(&e.r), n(-1), w])
}
fn best<'a>(d: &'a [P], ts: &P) -> (Rat, &'a P) {
    let mut v = (&d[0], dot(&d[0], ts));
    for cur in &d[1..] {
        let q = dot(cur, ts);
        if q > v.1 {
            v = (cur, q);
        }
    }
    (v.1, v.0)
}
fn reading(p: &P, r: &Rat, l: &Rat) -> Rat {
    l.add(&p[0].mul(r)).add(&p[1])
}
fn world_pair(m: &Model, d: &P) -> (P, P) {
    // p_lo belongs to P and p_lo+d belongs to P. Clip by all translated
    // original half-planes, including equalities for degenerate P. This avoids
    // assuming clipped difference vertices are differences of original vertices.
    let mut pre = m.p.clone();
    for k in &m.lines {
        let c = k[2].add(&k[0].mul(&d[0])).add(&k[1].mul(&d[1]));
        pre = clip(&pre, &[k[0].clone(), k[1].clone(), c]);
    }
    let p = pre.into_iter().next().expect("difference must lift"); // nonempty by membership in P-P
    let q = [p[0].add(&d[0]), p[1].add(&d[1])];
    (p, q)
}
fn world_at(m: &Model, z: &P, errors_cf: Vec<Exact>) -> World {
    let k: Vec<_> = m.knots.iter().map(|(r, l, _)| reading(z, r, l)).collect();
    let s = m
        .knots
        .iter()
        .zip(&k)
        .fold(n(0), |v, ((_, _, wt), k)| v.add(&wt.mul(k)));
    World {
        gain_cf: cf(&z[0]),
        offset_cf: cf(&z[1]),
        summary_cf: cf(&s),
        knots_cf: k.iter().map(cf).collect(),
        errors_cf,
    }
}
fn certificate(m: &Model, ds: &[P], probes: &[&Read]) -> (Rat, Cert) {
    let (w, d) = best(ds, &m.ts);
    let (p, q) = world_pair(m, d);
    let reports: Vec<Rat> = probes
        .iter()
        .map(|x| {
            let y = reading(&p, &x.r, &x.l)
                .max(reading(&q, &x.r, &x.l))
                .add(&x.e[0]);
            debug_assert!(
                y <= reading(&p, &x.r, &x.l).add(&x.e[1])
                    && y <= reading(&q, &x.r, &x.l).add(&x.e[1])
            );
            y
        })
        .collect();
    let world = |z: &P| {
        world_at(
            m,
            z,
            probes
                .iter()
                .zip(&reports)
                .map(|(r, y)| cf(&y.sub(&reading(z, &r.r, &r.l))))
                .collect(),
        )
    };
    (
        w.clone(),
        Cert {
            width_cf: cf(&w),
            same_report_cf: reports.iter().map(cf).collect(),
            low_world: world(&p),
            high_world: world(&q),
        },
    )
}
fn prepare(
    clock: Clock,
    gain: Band,
    offset: Band,
    earlier: &[Earlier],
    targets: &[Target],
    probes: &[Probe],
    pairs: &[Schedule],
) -> Result<Prepared, &'static str> {
    if earlier.len() > 12
        || !(1..=16).contains(&targets.len())
        || !(2..=16).contains(&probes.len())
        || !(1..=32).contains(&pairs.len())
    {
        return Err(
            "requires 0..12 prior rows, 1..16 target knots, 2..16 probes, 1..32 prespecified pairs",
        );
    }
    let (g, b) = (band(gain)?, band(offset)?);
    if g[0] <= n(0) {
        return Err("positive gain prior required");
    }
    let (mut ids, mut used_voltage) = (BTreeSet::new(), BTreeSet::new());
    let mut name = |id: &str| {
        if id_ok(id) && ids.insert(id.to_owned()) {
            Ok(())
        } else {
            Err("invalid or duplicate identifier")
        }
    };
    let mut lines = vec![
        [n(1), n(0), neg(&g[0])],
        [n(-1), n(0), g[1].clone()],
        [n(0), n(1), neg(&b[0])],
        [n(0), n(-1), b[1].clone()],
    ];
    for r in earlier {
        name(&r.id)?;
        if !used_voltage.insert(rat(r.voltage)?) {
            return Err("duplicate prior or target voltage");
        }
        let (d, q, l) = (band(r.device)?, band(r.reference)?, band(r.latent)?);
        lines.push([q[1].clone(), n(1), l[1].sub(&d[0])]);
        lines.push([neg(&q[0]), n(-1), d[1].sub(&l[0])]);
    }
    let mut prev = None;
    let mut target_vec = Vec::with_capacity(targets.len());
    let mut ts = [n(0), n(0)];
    for k in targets {
        name(&k.id)?;
        let v = rat(k.voltage)?;
        if !used_voltage.insert(v.clone()) || prev.as_ref().is_some_and(|x| x >= &v) {
            return Err("unique increasing target voltages required");
        }
        prev = Some(v);
        let (r, l, w) = (rat(k.reference)?, rat(k.latent)?, rat(k.weight)?);
        ts[0] = ts[0].add(&w.mul(&r));
        ts[1] = ts[1].add(&w);
        target_vec.push((r, l, w));
    }
    let mut index = BTreeMap::new();
    let mut reads = Vec::with_capacity(probes.len());
    for (i, p) in probes.iter().enumerate() {
        name(&p.id)?;
        let v = rat(p.voltage)?;
        if used_voltage.contains(&v) {
            return Err("probe aliases a prior or target voltage");
        }
        if p.cost == 0 {
            return Err("registered positive probe cost required");
        }
        index.insert(p.id.as_str(), i);
        reads.push(Read {
            r: rat(p.reference)?,
            l: rat(p.latent)?,
            e: band(p.error)?,
        });
    }
    let mut members = Vec::new();
    let mut pair_ids = BTreeSet::new();
    let mut price = None;
    for s in pairs {
        name(&s.id)?;
        let i = *index
            .get(s.first.as_str())
            .ok_or("unregistered first probe")?;
        let j = *index
            .get(s.second.as_str())
            .ok_or("unregistered second probe")?;
        if i == j || !pair_ids.insert((i, j)) {
            return Err("two distinct probe events and unique pairs required");
        }
        let cost = u64::from(probes[i].cost) + u64::from(probes[j].cost);
        if price.is_some_and(|v| v != cost) {
            return Err("pair alternatives must have equal total cost");
        }
        price = Some(cost);
        members.push((i, j));
    }
    let (reg, issue, future) = (clock.registered_tick, clock.issue_tick, clock.target_tick);
    if !(reg < issue && issue < future)
        || earlier.iter().any(|r| {
            !(reg < r.acquired_tick && r.acquired_tick < r.received_tick && r.received_tick < issue)
        })
    {
        return Ok(Prepared::TimingHold);
    }
    let mut p = hull(vec![
        [g[0].clone(), b[0].clone()],
        [g[0].clone(), b[1].clone()],
        [g[1].clone(), b[0].clone()],
        [g[1].clone(), b[1].clone()],
    ]);
    for line in lines.iter().skip(4) {
        p = clip(&p, line);
        if p.is_empty() {
            return Ok(Prepared::Incompatible);
        }
    }
    let d = hull(
        p.iter()
            .flat_map(|x| p.iter().map(move |y| diff(x, y)))
            .collect(),
    );
    let m = Model {
        p,
        lines,
        diffs: d,
        knots: target_vec,
        ts,
    };
    Ok(Prepared::Ready(m, reads, members))
}
enum Prepared {
    TimingHold,
    Incompatible,
    Ready(Model, Vec<Read>, Vec<(usize, usize)>),
}
fn pair_status(clock: Clock, a: &Probe, b: &Probe, s: &Schedule) -> &'static str {
    if !s.attainable || !a.attainable || !b.attainable {
        "hold_unattainable"
    } else if !(clock.issue_tick < a.acquire_tick
        && a.acquire_tick < a.available_tick
        && a.available_tick < b.acquire_tick
        && b.acquire_tick < b.available_tick
        && b.available_tick < clock.target_tick)
    {
        "hold_timing"
    } else {
        "eligible"
    }
}
pub fn plan(
    clock: Clock,
    gain: Band,
    offset: Band,
    earlier: &[Earlier],
    targets: &[Target],
    probes: &[Probe],
    pairs: &[Schedule],
) -> Result<Outcome, &'static str> {
    let (m, reads, members) = match prepare(clock, gain, offset, earlier, targets, probes, pairs)? {
        Prepared::TimingHold => return Ok(Outcome::TimingHold),
        Prepared::Incompatible => return Ok(Outcome::Incompatible),
        Prepared::Ready(m, reads, members) => (m, reads, members),
    };
    let (w0, no_read) = certificate(&m, &m.diffs, &[]);
    let single: Vec<_> = reads.iter().map(|x| restrict(&m.diffs, x)).collect();
    let singles: Vec<_> = single.iter().map(|d| best(d, &m.ts).0).collect();
    let mut out = Vec::new();
    let mut scores = Vec::new();
    for (s, (i, j)) in pairs.iter().zip(members) {
        let (a, b) = (&probes[i], &probes[j]);
        let gate = pair_status(clock, a, b, s);
        let (status, cert, baselines) = if gate != "eligible" {
            (gate, None, None)
        } else {
            let d = restrict(&single[i], &reads[j]);
            let (w, c) = certificate(&m, &d, &[&reads[i], &reads[j]]);
            debug_assert!(w <= singles[i] && w <= singles[j] && w <= w0);
            scores.push((s.id.clone(), b.available_tick, w));
            (
                "eligible",
                Some(c),
                Some([cf(&singles[i]), cf(&singles[j])]),
            )
        };
        out.push(PairResult {
            id: s.id.clone(),
            status,
            worst_case: cert,
            single_widths_cf: baselines,
        });
    }
    let best_w = scores.iter().map(|v| &v.2).min();
    let latest = scores.iter().map(|v| v.1).max();
    Ok(Outcome::Scored(Plan {
        no_read,
        pairs: out,
        eligible_count: scores.len(),
        best_ids: scores
            .iter()
            .filter(|v| Some(&v.2) == best_w)
            .map(|v| v.0.clone())
            .collect(),
        latest_ids: scores
            .iter()
            .filter(|v| Some(v.1) == latest)
            .map(|v| v.0.clone())
            .collect(),
        recommend_no_read: best_w.map_or(true, |w| w >= &w0),
    }))
}
