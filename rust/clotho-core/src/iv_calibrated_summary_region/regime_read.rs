//! Equal-cost scalar reveal design when one qualified fixture regime is present
//! but its identity will not be available to the decoder.
use super::{band, cf, hull, id_ok, n, rat, Band, Exact, Fraction, Rat, P};
use std::collections::{BTreeMap, BTreeSet};

pub struct Mode {
    pub id: String,
    /// The convex hull of these independently supplied (gain,offset) points.
    pub vertices: Vec<[Fraction; 2]>,
}
pub struct ReadLaw {
    pub mode: String,
    pub bias: Fraction,
    pub error: Band,
}
pub struct Candidate {
    pub id: String,
    pub voltage: Fraction,
    pub reference: Fraction,
    pub latent: Fraction,
    pub cost: u32,
    pub attainable: bool,
    pub acquire_tick: i64,
    pub available_tick: i64,
    pub laws: Vec<ReadLaw>,
}
pub struct Target {
    pub id: String,
    pub voltage: Fraction,
    pub reference: Fraction,
    pub latent: Fraction,
}
pub struct World {
    pub mode: String,
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub error_cf: Exact,
    pub clean_target_cf: Exact,
}
pub struct Certificate {
    pub width_cf: Exact,
    pub report_cf: Exact,
    pub low: World,
    pub high: World,
}
pub struct Score {
    pub id: String,
    pub status: &'static str,
    pub unidentified: Option<Certificate>,
    pub same_mode_only: Option<Certificate>,
}
pub struct Plan {
    pub scores: Vec<Score>,
    pub no_read_cf: [Exact; 2],
    pub best_ids: Vec<String>,
    pub same_mode_only_best_ids: Vec<String>,
    pub no_read_ties_best: bool,
}
pub enum Outcome {
    HoldTiming,
    Done(Plan),
}

#[derive(Clone)]
struct Atom {
    xy: P,       // (report, clean target)
    w: [Rat; 3], // (gain,offset,local error)
}
struct Shape {
    name: String,
    vertices: Vec<Atom>,
}
impl Atom {
    fn between(&self, b: &Self, y: &Rat) -> Self {
        let t = y.sub(&self.xy[0]).div(&b.xy[0].sub(&self.xy[0]));
        let lerp = |a: &Rat, b: &Rat| a.add(&t.mul(&b.sub(a)));
        Self {
            xy: [y.clone(), lerp(&self.xy[1], &b.xy[1])],
            w: std::array::from_fn(|j| lerp(&self.w[j], &b.w[j])),
        }
    }
    fn world(&self, name: &str) -> World {
        World {
            mode: name.to_owned(),
            gain_cf: cf(&self.w[0]),
            offset_cf: cf(&self.w[1]),
            error_cf: cf(&self.w[2]),
            clean_target_cf: cf(&self.xy[1]),
        }
    }
}
fn projected(name: &str, prior: &[P], read: &P, target: &P, bias: &Rat, error: &P) -> Shape {
    let mut atoms = BTreeMap::new();
    for p in prior {
        let target_value = p[0].mul(&target[0]).add(&p[1]).add(&target[1]);
        let raw = p[0].mul(&read[0]).add(&p[1]).add(&read[1]).add(bias);
        for e in error {
            atoms
                .entry([raw.add(e), target_value.clone()])
                .or_insert_with(|| [p[0].clone(), p[1].clone(), e.clone()]);
        }
    }
    let outline = hull(atoms.keys().cloned().collect());
    let vertices = outline
        .into_iter()
        .map(|xy| Atom {
            w: atoms.remove(&xy).expect("hull vertex has preimage"),
            xy,
        })
        .collect();
    Shape {
        name: name.to_owned(),
        vertices,
    }
}
// Intersect one convex image, not the hull of multiple modes. Keep both
// endpoints of vertical edges; handle zero/one-dimensional sets as well.
fn slice(shape: &Shape, y: &Rat) -> Option<(Atom, Atom)> {
    let v = &shape.vertices;
    let mut cut = Vec::new();
    for (i, a) in v.iter().enumerate() {
        let b = &v[(i + 1) % v.len()];
        if &a.xy[0] == y {
            cut.push(a.clone());
        } else if (&a.xy[0] < y && y < &b.xy[0]) || (&b.xy[0] < y && y < &a.xy[0]) {
            cut.push(a.between(b, y));
        }
    }
    let lo = cut.iter().min_by(|a, b| a.xy[1].cmp(&b.xy[1]))?;
    let hi = cut.iter().max_by(|a, b| a.xy[1].cmp(&b.xy[1]))?;
    Some((lo.clone(), hi.clone()))
}
type Best = Option<(Rat, Certificate)>;
fn update(best: &mut Best, y: &Rat, lo: (&str, &Atom), hi: (&str, &Atom)) {
    let width = hi.1.xy[1].sub(&lo.1.xy[1]);
    if best.as_ref().map_or(true, |(w, _)| width > *w) {
        *best = Some((
            width.clone(),
            Certificate {
                width_cf: cf(&width),
                report_cf: cf(y),
                low: lo.1.world(lo.0),
                high: hi.1.world(hi.0),
            },
        ));
    }
}
fn worst(shapes: &[Shape]) -> ((Rat, Certificate), (Rat, Certificate)) {
    // For every pair of modes on their common report support, upper_m(y)
    // minus lower_n(y) is affine between consecutive projected vertex
    // abscissas of the two modes. Support endpoints are among these abscissas.
    let ys: BTreeSet<_> = shapes
        .iter()
        .flat_map(|s| s.vertices.iter().map(|a| &a.xy[0]))
        .collect();
    let mut full = None;
    let mut within = None;
    for y in ys {
        let spans: Vec<_> = shapes
            .iter()
            .filter_map(|s| slice(s, y).map(|(l, h)| (s.name.as_str(), l, h)))
            .collect();
        let lo = spans
            .iter()
            .min_by(|a, b| a.1.xy[1].cmp(&b.1.xy[1]))
            .expect("report in at least one image");
        let hi = spans
            .iter()
            .max_by(|a, b| a.2.xy[1].cmp(&b.2.xy[1]))
            .unwrap();
        update(&mut full, y, (lo.0, &lo.1), (hi.0, &hi.2));
        for (id, l, h) in &spans {
            update(&mut within, y, (id, l), (id, h));
        }
    }
    (
        full.expect("nonempty modes"),
        within.expect("nonempty modes"),
    )
}
fn winners(scores: &[(String, Rat, Rat)], known: bool) -> Vec<String> {
    let min = scores.iter().map(|s| if known { &s.2 } else { &s.1 }).min();
    let mut ids: Vec<_> = scores
        .iter()
        .filter(|s| Some(if known { &s.2 } else { &s.1 }) == min)
        .map(|s| s.0.clone())
        .collect();
    ids.sort();
    ids
}
pub fn plan(
    clock: [i64; 3],
    modes: &[Mode],
    target: &Target,
    menu: &[Candidate],
) -> Result<Outcome, &'static str> {
    if !(1..=8).contains(&modes.len()) || !(1..=16).contains(&menu.len()) {
        return Err("require 1..=8 regimes and 1..=16 candidate reads");
    }
    let [registered, issue, future] = clock;
    if !(registered < issue && issue < future) {
        return Ok(Outcome::HoldTiming);
    }
    let mut polys = BTreeMap::new();
    for mode in modes {
        if !id_ok(&mode.id) || !(1..=16).contains(&mode.vertices.len()) {
            return Err("invalid mode or calibration vertex count");
        }
        let mut points = BTreeSet::new();
        for &[g, b] in &mode.vertices {
            let p = [rat(g)?, rat(b)?];
            if p[0] <= n(0) || !points.insert(p) {
                return Err("positive gains and distinct calibration points required");
            }
        }
        if polys
            .insert(mode.id.as_str(), hull(points.into_iter().collect()))
            .is_some()
        {
            return Err("duplicate regime");
        }
    }
    if !id_ok(&target.id) {
        return Err("invalid target ID");
    }
    let mut ids = BTreeSet::from([target.id.as_str()]);
    let mut volts = BTreeSet::from([rat(target.voltage)?]);
    let t = [rat(target.reference)?, rat(target.latent)?];
    let mut targets = polys
        .values()
        .flatten()
        .map(|p| p[0].mul(&t[0]).add(&p[1]).add(&t[1]));
    let first = targets.next().expect("nonempty catalogue");
    let (lo, hi) = targets.fold((first.clone(), first), |(l, h), v| {
        (l.min(v.clone()), h.max(v))
    });
    let mut outputs = Vec::new();
    let mut scores = Vec::new();
    for a in menu {
        if !id_ok(&a.id) || !ids.insert(a.id.as_str()) || !volts.insert(rat(a.voltage)?) {
            return Err("distinct valid target and candidate roles required");
        }
        if a.cost == 0 || a.cost != menu[0].cost {
            return Err("only preregistered equal positive costs supported");
        }
        let r = [rat(a.reference)?, rat(a.latent)?];
        let mut laws = BTreeMap::new();
        for law in &a.laws {
            if !polys.contains_key(law.mode.as_str())
                || laws
                    .insert(law.mode.as_str(), (rat(law.bias)?, band(law.error)?))
                    .is_some()
            {
                return Err("extra or duplicate mode in candidate law");
            }
        }
        if laws.len() != polys.len() {
            return Err("missing mode in candidate law");
        }
        let mut result = Score {
            id: a.id.clone(),
            status: "eligible",
            unidentified: None,
            same_mode_only: None,
        };
        if !a.attainable {
            result.status = "hold_unattainable";
        } else if !(issue < a.acquire_tick
            && a.acquire_tick < a.available_tick
            && a.available_tick < future)
        {
            result.status = "hold_timing";
        } else {
            let shapes: Vec<_> = polys
                .iter()
                .map(|(&id, p)| {
                    let (bias, err) = &laws[id];
                    projected(id, p, &r, &t, bias, err)
                })
                .collect();
            let ((w, all), (s, same)) = worst(&shapes);
            debug_assert!(s <= w && w <= hi.sub(&lo));
            scores.push((a.id.clone(), w, s));
            result.unidentified = Some(all);
            result.same_mode_only = Some(same);
        }
        outputs.push(result);
    }
    let no_read_ties_best = !scores.is_empty() && scores.iter().all(|(_, w, _)| *w == hi.sub(&lo));
    Ok(Outcome::Done(Plan {
        scores: outputs,
        no_read_cf: [cf(&lo), cf(&hi)],
        best_ids: winners(&scores, false),
        same_mode_only_best_ids: winners(&scores, true),
        no_read_ties_best,
    }))
}
