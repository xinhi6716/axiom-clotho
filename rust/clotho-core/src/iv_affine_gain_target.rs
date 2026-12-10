//! Prospective held D = L + gR + b with a fixed positive gain and signed offset.
//! Closed hard-box projections use exact rationals; measured rows are not labels for the target.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::{cmp::Ordering, collections::BTreeSet};

pub type Fraction = [i64; 2];
pub type Band = [Fraction; 2];
type I = [Rat; 2];
#[derive(Clone)]
pub struct Row {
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
    pub available_tick: i64,
    pub reference: Band,
    pub latent: Band,
}
pub struct Clock {
    pub calibration_ready_tick: i64,
    pub issue_tick: i64,
    pub target_tick: i64,
}
#[derive(Debug)]
pub struct RowWitness {
    pub id: String,
    pub device_cf: Exact,
    pub reference_cf: Exact,
    pub latent_cf: Exact,
}
#[derive(Debug)]
pub struct Witness {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub device_cf: Exact,
    pub reference_cf: Exact,
    pub latent_cf: Exact,
    pub rows: Vec<RowWitness>,
}
#[derive(Debug)]
pub struct Prediction {
    pub gain_cf: [Exact; 2],
    pub offset_cf: [Exact; 2],
    pub target_cf: [Exact; 2],
    pub independent_target_cf: [Exact; 2],
    pub witnesses: [Witness; 2],
}
#[derive(Debug)]
pub enum Outcome {
    Hold(&'static str),
    Incompatible,
    Predicted(Box<Prediction>),
}
pub(crate) fn q([n, d]: Fraction) -> Result<Rat, &'static str> {
    if d <= 0 {
        return Err("denominators must be strictly positive");
    }
    Ok(Rat::from_i64(n).div(&Rat::from_i64(d)))
}
pub(crate) fn band([a, b]: Band) -> Result<I, &'static str> {
    let p = [q(a)?, q(b)?];
    if p[0] > p[1] {
        return Err("unordered closed hard band");
    }
    Ok(p)
}
pub(crate) fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_'))
}
fn zero() -> Rat {
    Rat::from_i64(0)
}
#[derive(Clone)]
pub(crate) struct Line {
    pub(crate) c: Rat,
    pub(crate) m: Rat,
}
impl Line {
    pub(crate) fn at(&self, g: &Rat) -> Rat {
        self.c.add(&self.m.mul(g))
    }
    fn intersection(&self, v: &Self) -> Option<Rat> {
        let m = self.m.sub(&v.m);
        if m.sign() == Ordering::Equal {
            None
        } else {
            Some(v.c.sub(&self.c).div(&m))
        }
    }
}
struct Prior<'a> {
    id: &'a str,
    d: I,
    r: I,
    l: I,
}
pub(crate) fn enc(x: &I) -> [Exact; 2] {
    [cf(&x[0]), cf(&x[1])]
}
// Every lower line must be below every upper line at the very same gain.
pub(crate) fn gain_support(mut gain: I, lower: &[Line], upper: &[Line]) -> Option<I> {
    for lo in lower {
        for hi in upper {
            let a = lo.m.sub(&hi.m);
            let b = hi.c.sub(&lo.c);
            match a.sign() {
                Ordering::Equal => {
                    if b.sign() == Ordering::Less {
                        return None;
                    }
                }
                Ordering::Less => {
                    let x = b.div(&a);
                    if x > gain[0] {
                        gain[0] = x;
                    }
                }
                Ordering::Greater => {
                    let x = b.div(&a);
                    if x < gain[1] {
                        gain[1] = x;
                    }
                }
            }
            if gain[0] > gain[1] {
                return None;
            }
        }
    }
    Some(gain)
}
// Enumerate true vertices once for all future coordinates. Crossings under an
// inactive line are not kinks. Endpoints are always retained (even for a point).
fn envelope_vertices(gain: &I, lines: &[Line], lower: bool) -> Vec<(Rat, Rat)> {
    let mut xs: BTreeSet<_> = gain.iter().cloned().collect();
    for (i, a) in lines.iter().enumerate() {
        for b in &lines[..i] {
            if let Some(x) = a.intersection(b) {
                if x > gain[0] && x < gain[1] {
                    let y = a.at(&x);
                    if lines.iter().all(|line| {
                        if lower {
                            line.at(&x) <= y
                        } else {
                            line.at(&x) >= y
                        }
                    }) {
                        xs.insert(x);
                    }
                }
            }
        }
    }
    xs.into_iter()
        .map(|x| {
            let ys = lines.iter().map(|l| l.at(&x));
            let y = if lower { ys.max() } else { ys.min() }.expect("calibrated offset envelope");
            (x, y)
        })
        .collect()
}
pub(crate) struct Calibration<'a> {
    gain: I,
    lower: Vec<(Rat, Rat)>,
    upper: Vec<(Rat, Rat)>,
    rows: Vec<Prior<'a>>,
}
impl Calibration<'_> {
    pub(crate) fn vertices(&self) -> impl Iterator<Item = &(Rat, Rat)> {
        self.lower.iter().chain(self.upper.iter())
    }
    pub(crate) fn gain_band(&self) -> I {
        self.gain.clone()
    }
    /// Evaluate the exact piecewise-linear offset envelope at a feasible gain.
    pub(crate) fn offset_at(&self, g: &Rat, lower: bool) -> Rat {
        let arc = if lower { &self.lower } else { &self.upper };
        match arc.binary_search_by(|(x, _)| x.cmp(g)) {
            Ok(i) => arc[i].1.clone(),
            Err(i) => {
                let (g0, b0) = &arc[i - 1];
                let (g1, b1) = &arc[i];
                b0.add(&b1.sub(b0).mul(&g.sub(g0)).div(&g1.sub(g0)))
            }
        }
    }

    // Ties are broken at the smallest gain, matching the scalar contract.
    pub(crate) fn extreme(&self, r: &Rat, l: &Rat, minimize: bool) -> (Rat, Rat, Rat) {
        let arc = if minimize { &self.lower } else { &self.upper };
        let mut best: Option<(Rat, Rat, Rat)> = None;
        for (g, b) in arc {
            let d = l.add(&g.mul(r)).add(b);
            if best
                .as_ref()
                .map_or(true, |v| if minimize { d < v.0 } else { d > v.0 })
            {
                best = Some((d, g.clone(), b.clone()));
            }
        }
        best.expect("closed nonempty feasible calibration")
    }
    pub(crate) fn common_pair(&self) -> (Rat, Rat) {
        // The midpoint of the segment joining two feasible polygon points is
        // feasible, including in line-segment and singleton polygons.
        let a = self.lower.first().expect("closed lower arc");
        let b = self.upper.last().expect("closed upper arc");
        let two = Rat::from_i64(2);
        (a.0.add(&b.0).div(&two), a.1.add(&b.1).div(&two))
    }
    pub(crate) fn rows_at(&self, g: &Rat, b: &Rat) -> Vec<RowWitness> {
        self.rows
            .iter()
            .map(|p| {
                // Select a feasible L, then a feasible R conditional on this exact
                // shared g,b. Closed boxes and strictly positive g ensure existence.
                let latent = p.l[0].clone().max(p.d[0].sub(b).sub(&g.mul(&p.r[1])));
                let reference = p.r[0].clone().max(p.d[0].sub(b).sub(&latent).div(g));
                let device = latent.add(&g.mul(&reference)).add(b);
                debug_assert!(
                    latent <= p.l[1] && reference <= p.r[1] && device >= p.d[0] && device <= p.d[1]
                );
                RowWitness {
                    id: p.id.to_string(),
                    device_cf: cf(&device),
                    reference_cf: cf(&reference),
                    latent_cf: cf(&latent),
                }
            })
            .collect()
    }
    fn witness(&self, endpoint: (Rat, Rat, Rat), r: &Rat, l: &Rat) -> Witness {
        let (d, g, b) = endpoint;
        Witness {
            gain_cf: cf(&g),
            offset_cf: cf(&b),
            device_cf: cf(&d),
            reference_cf: cf(r),
            latent_cf: cf(l),
            rows: self.rows_at(&g, &b),
        }
    }
}
/// Intersect all *prior* rows with the independent calibration once. The caller
/// supplies the exact identifiers/voltages reserved for prospective targets.
pub(crate) fn fit<'a>(
    gain: I,
    offset: I,
    rows: &'a [Row],
    mut ids: BTreeSet<&'a str>,
    mut volts: BTreeSet<Rat>,
) -> Result<Option<Calibration<'a>>, &'static str> {
    if gain[0].sign() != Ordering::Greater {
        return Err("gain prior must be strictly positive");
    }
    let mut lower = vec![Line {
        c: offset[0].clone(),
        m: zero(),
    }];
    let mut upper = vec![Line {
        c: offset[1].clone(),
        m: zero(),
    }];
    let mut prior = Vec::new();
    for row in rows {
        if !valid_id(&row.id) || !ids.insert(row.id.as_str()) {
            return Err("duplicate or invalid row/target id");
        }
        if !volts.insert(q(row.voltage)?) {
            return Err("prior and target voltages must be distinct");
        }
        let p = Prior {
            id: &row.id,
            d: band(row.device)?,
            r: band(row.reference)?,
            l: band(row.latent)?,
        };
        lower.push(Line {
            c: p.d[0].sub(&p.l[1]),
            m: zero().sub(&p.r[1]),
        });
        upper.push(Line {
            c: p.d[1].sub(&p.l[0]),
            m: zero().sub(&p.r[0]),
        });
        prior.push(p);
    }
    Ok(gain_support(gain, &lower, &upper).map(|gain| Calibration {
        lower: envelope_vertices(&gain, &lower, true),
        upper: envelope_vertices(&gain, &upper, false),
        gain,
        rows: prior,
    }))
}
/// Ticks share a prequalified monotonic clock. A timing failure returns no values;
/// malformed active boxes and accidental duplicate/aliased voltages are errors.
pub fn predict(
    gain: Band,
    offset: Band,
    clock: &Clock,
    rows: &[Row],
    target: &Target,
) -> Result<Outcome, &'static str> {
    if rows.len() < 3 {
        return Ok(Outcome::Hold("insufficient_prior_rows"));
    }
    if rows.len() > 24 {
        return Err("at most 24 prior rows");
    }
    if clock.issue_tick >= clock.target_tick
        || target.available_tick >= clock.issue_tick
        || rows.iter().any(|r| {
            r.acquired_tick <= clock.calibration_ready_tick
                || r.acquired_tick > r.received_tick
                || r.received_tick >= clock.issue_tick
        })
    {
        return Ok(Outcome::Hold("ineligible_timing"));
    }
    let gain = band(gain)?;
    let offset = band(offset)?;
    if gain[0].sign() != Ordering::Greater {
        return Err("gain prior must be strictly positive");
    }
    if !valid_id(&target.id) {
        return Err("invalid target id");
    }
    let tr = band(target.reference)?;
    let tl = band(target.latent)?;
    let mut volts = BTreeSet::new();
    volts.insert(q(target.voltage)?);
    let mut ids = BTreeSet::new();
    ids.insert(target.id.as_str());
    let fit = match fit(gain, offset, rows, ids, volts)? {
        None => return Ok(Outcome::Incompatible),
        Some(x) => x,
    };
    let gain = &fit.gain;
    let lo = fit.extreme(&tr[0], &tl[0], true);
    let hi = fit.extreme(&tr[1], &tl[1], false);
    let blo = fit
        .lower
        .iter()
        .map(|(_, b)| b)
        .min()
        .expect("lower arc")
        .clone();
    let bhi = fit
        .upper
        .iter()
        .map(|(_, b)| b)
        .max()
        .expect("upper arc")
        .clone();
    let target_cf = enc(&[lo.0.clone(), hi.0.clone()]);
    let independent = [
        tl[0]
            .add(&blo)
            .add(&gain[0].mul(&tr[0]).min(gain[1].mul(&tr[0]))),
        tl[1]
            .add(&bhi)
            .add(&gain[0].mul(&tr[1]).max(gain[1].mul(&tr[1]))),
    ];
    Ok(Outcome::Predicted(Box::new(Prediction {
        gain_cf: enc(gain),
        offset_cf: enc(&[blo, bhi]),
        target_cf,
        independent_target_cf: enc(&independent),
        witnesses: [
            fit.witness(lo, &tr[0], &tl[0]),
            fit.witness(hi, &tr[1], &tl[1]),
        ],
    })))
}

/// A distinct post-issue whole-curve compatibility score under the same transfer law.
pub mod curve_score;
pub mod attained_read;
