//! Exact two-functional I–V image under one common affine fixture calibration.
pub mod adaptive_read;
pub mod next_read;
pub mod regime_read;
pub mod pair_read;
pub mod score;
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
};
pub type Fraction = [i64; 2];
pub type Band = [Fraction; 2];
type P = [Rat; 2];
type Line = [Rat; 3];

pub struct Cal {
    pub id: String,
    pub voltage: Fraction,
    pub received_tick: i64,
    pub device: Band,
    pub reference: Band,
    pub latent: Band,
}
pub struct Knot {
    pub id: String,
    pub voltage: Fraction,
    pub reference: Band,
    pub latent: Band,
    pub weights: [Fraction; 2],
}
#[derive(Clone, Copy)]
pub struct Clock {
    pub registered_tick: i64,
    pub issue_tick: i64,
    pub target_tick: i64,
}
pub struct Vertex {
    pub coords_cf: [Exact; 2],
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub knot_values_cf: Vec<Exact>,
}
pub struct Region {
    pub vertices: Vec<Vertex>,
    pub axis_bounds_cf: [[Exact; 2]; 2],
    pub dimension: u8,
}
pub enum Outcome {
    TimingHold,
    Incompatible,
    Region(Region),
}
fn n(v: i64) -> Rat {
    Rat::from_i64(v)
}
fn rat([a, b]: Fraction) -> Result<Rat, &'static str> {
    if b <= 0 {
        Err("positive fraction denominator required")
    } else {
        Ok(n(a).div(&n(b)))
    }
}
fn band([a, b]: Band) -> Result<P, &'static str> {
    let p = [rat(a)?, rat(b)?];
    if p[0] > p[1] {
        Err("reversed closed hard band")
    } else {
        Ok(p)
    }
}
fn neg(x: &Rat) -> Rat {
    n(0).sub(x)
}
fn dot(p: &P, q: &P) -> Rat {
    p[0].mul(&q[0]).add(&p[1].mul(&q[1]))
}
fn diff(a: &P, b: &P) -> P {
    [a[0].sub(&b[0]), a[1].sub(&b[1])]
}
fn cross(a: &P, b: &P, c: &P) -> Rat {
    let u = diff(b, a);
    let v = diff(c, a);
    u[0].mul(&v[1]).sub(&u[1].mul(&v[0]))
}
fn hull(mut p: Vec<P>) -> Vec<P> {
    p.sort();
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    fn half<'a>(it: impl Iterator<Item = &'a P>) -> Vec<P> {
        let mut h: Vec<P> = Vec::new();
        for x in it {
            while h.len() > 1 && cross(&h[h.len() - 2], &h[h.len() - 1], x) <= n(0) {
                h.pop();
            }
            h.push(x.clone());
        }
        h
    }
    let mut lo = half(p.iter());
    let mut hi = half(p.iter().rev());
    lo.pop();
    hi.pop();
    lo.extend(hi);
    lo
}
fn clip(p: &[P], l: &Line) -> Vec<P> {
    let f = |q: &P| l[0].mul(&q[0]).add(&l[1].mul(&q[1])).add(&l[2]);
    let mut out = Vec::new();
    if p.is_empty() {
        return out;
    }
    for i in 0..p.len() {
        let a = &p[i];
        let b = &p[(i + 1) % p.len()];
        let fa = f(a);
        let fb = f(b);
        if fa >= n(0) {
            out.push(a.clone());
        }
        if (fa < n(0) && fb > n(0)) || (fa > n(0) && fb < n(0)) {
            let t = fa.div(&fa.sub(&fb));
            out.push(std::array::from_fn(|k| a[k].add(&t.mul(&b[k].sub(&a[k])))));
        }
    }
    hull(out)
}
fn id_ok(k: &str) -> bool {
    !k.is_empty()
        && k.len() <= 64
        && k.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}
type Witness = (P, Vec<Rat>);
pub fn summarize(
    clock: Clock,
    gain: Band,
    offset: Band,
    cal: &[Cal],
    knots: &[Knot],
) -> Result<Outcome, &'static str> {
    if cal.len() > 16 || !(2..=16).contains(&knots.len()) {
        return Err("use at most 16 calibration rows and 2..=16 target knots");
    }
    if clock.registered_tick >= clock.issue_tick
        || clock.issue_tick >= clock.target_tick
        || cal.iter().any(|x| {
            x.received_tick <= clock.registered_tick || x.received_tick >= clock.issue_tick
        })
    {
        return Ok(Outcome::TimingHold);
    }
    Ok(match qualified_support(gain, offset, cal, knots)? {
        Some(x) => Outcome::Region(x.forecast),
        None => Outcome::Incompatible,
    })
}
/// Closed planar image, retaining exact coordinates for later scoring without
/// parsing the display encoding. No clock qualification is inferred here.
pub struct Support {
    pub forecast: Region,
    points: Vec<P>,
    weights: Vec<[Fraction; 2]>,
}
/// Algebra only. Callers must establish eligibility and chronology externally;
/// `summarize` retains the stand-alone command's original clock checks.
pub fn qualified_support(
    gain: Band,
    offset: Band,
    cal: &[Cal],
    knots: &[Knot],
) -> Result<Option<Support>, &'static str> {
    if cal.len() > 16 || !(2..=16).contains(&knots.len()) {
        return Err("use at most 16 calibration rows and 2..=16 target knots");
    }
    let g = band(gain)?;
    let b = band(offset)?;
    if g[0] <= n(0) {
        return Err("require strictly positive gain prior");
    }
    let mut ids = BTreeSet::new();
    let mut volts = BTreeSet::new();
    let mut lines = Vec::with_capacity(2 * cal.len());
    for row in cal {
        if !id_ok(&row.id) || !ids.insert(row.id.as_str()) || !volts.insert(rat(row.voltage)?) {
            return Err("calibration and held knots must have distinct identities and voltages");
        }
        let d = band(row.device)?;
        let r = band(row.reference)?;
        let l = band(row.latent)?;
        // Dlo <= Lhi+gRhi+b, and Llo+gRlo+b <= Dhi.
        lines.push([r[1].clone(), n(1), l[1].sub(&d[0])]);
        lines.push([neg(&r[0]), n(-1), d[1].sub(&l[0])]);
    }
    let mut box_rows = Vec::with_capacity(knots.len());
    let mut last_voltage = None;
    for row in knots {
        let v = rat(row.voltage)?;
        if !id_ok(&row.id)
            || !ids.insert(row.id.as_str())
            || !volts.insert(v.clone())
            || last_voltage.as_ref().is_some_and(|w| v <= *w)
        {
            return Err("distinct prior/held voltages and increasing held knot order required");
        }
        last_voltage = Some(v);
        box_rows.push((
            band(row.reference)?,
            band(row.latent)?,
            [rat(row.weights[0])?, rat(row.weights[1])?],
        ));
    }
    let mut poly = hull(vec![
        [g[0].clone(), b[0].clone()],
        [g[1].clone(), b[0].clone()],
        [g[1].clone(), b[1].clone()],
        [g[0].clone(), b[1].clone()],
    ]);
    for line in &lines {
        poly = clip(&poly, line);
        if poly.is_empty() {
            return Ok(None);
        }
    }
    // Every nonzero generator provides two boundary normals. One infinitesimal
    // CCW rotation at each boundary enumerates all distinct open normal sectors.
    // The zero-generator case is a point and still needs one witness.
    let mut signs = BTreeSet::new();
    for (_, _, w) in &box_rows {
        if w[0] == n(0) && w[1] == n(0) {
            continue;
        }
        for orientation in [-1, 1] {
            let o = n(orientation);
            let u = [neg(&w[1]).mul(&o), w[0].mul(&o)];
            let v = [neg(&u[1]), u[0].clone()];
            signs.insert(
                box_rows
                    .iter()
                    .map(|(_, _, c)| match dot(&u, c).sign() {
                        Ordering::Greater => true,
                        Ordering::Less => false,
                        Ordering::Equal => dot(&v, c).sign() == Ordering::Greater,
                    })
                    .collect::<Vec<_>>(),
            );
        }
    }
    if signs.is_empty() {
        signs.insert(vec![false; knots.len()]);
    }
    let mut nodes: BTreeMap<P, Witness> = BTreeMap::new();
    for p in &poly {
        for s in &signs {
            let mut coords = [n(0), n(0)];
            let mut raw = Vec::with_capacity(knots.len());
            for ((r, l, w), high) in box_rows.iter().zip(s) {
                let k = usize::from(*high);
                let d = l[k].add(&p[0].mul(&r[k])).add(&p[1]);
                for j in 0..2 {
                    coords[j] = coords[j].add(&w[j].mul(&d));
                }
                raw.push(d);
            }
            nodes.entry(coords).or_insert_with(|| (p.clone(), raw));
        }
    }
    let points = hull(nodes.keys().cloned().collect());
    let axis_bounds_cf = std::array::from_fn(|j| {
        [
            cf(points.iter().map(|p| &p[j]).min().unwrap()),
            cf(points.iter().map(|p| &p[j]).max().unwrap()),
        ]
    });
    let dimension = match points.len() {
        1 => 0,
        2 => 1,
        _ => 2,
    };
    let vertices = points
        .iter()
        .map(|c| {
            let (p, raw) = nodes.remove(c).unwrap();
            Vertex {
                coords_cf: std::array::from_fn(|j| cf(&c[j])),
                gain_cf: cf(&p[0]),
                offset_cf: cf(&p[1]),
                knot_values_cf: raw.iter().map(cf).collect(),
            }
        })
        .collect();
    Ok(Some(Support {
        forecast: Region {
            vertices,
            axis_bounds_cf,
            dimension,
        },
        points,
        weights: knots.iter().map(|k| k.weights).collect(),
    }))
}
