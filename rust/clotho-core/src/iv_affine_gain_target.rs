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
fn q([n, d]: Fraction) -> Result<Rat, &'static str> {
    if d <= 0 {
        return Err("denominators must be strictly positive");
    }
    Ok(Rat::from_i64(n).div(&Rat::from_i64(d)))
}
fn band([a, b]: Band) -> Result<I, &'static str> {
    let p = [q(a)?, q(b)?];
    if p[0] > p[1] {
        return Err("unordered closed hard band");
    }
    Ok(p)
}
fn valid_id(id: &str) -> bool {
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
struct Line {
    c: Rat,
    m: Rat,
}
impl Line {
    fn at(&self, g: &Rat) -> Rat {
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
fn enc(x: &I) -> [Exact; 2] {
    [cf(&x[0]), cf(&x[1])]
}
// Every lower line must be below every upper line at the very same gain.
fn gain_support(mut gain: I, lower: &[Line], upper: &[Line]) -> Option<I> {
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
// Along an envelope both the target objective and offset are piecewise linear. Only
// gain-range endpoints and crossings between lines on this side can improve either.
fn extreme(gain: &I, lines: &[Line], r: &Rat, l: &Rat, minimize: bool) -> ((Rat, Rat, Rat), Rat) {
    let mut candidates: BTreeSet<Rat> = gain.iter().cloned().collect();
    for (i, a) in lines.iter().enumerate() {
        for b in &lines[..i] {
            if let Some(x) = a.intersection(b) {
                if x >= gain[0] && x <= gain[1] {
                    candidates.insert(x);
                }
            }
        }
    }
    let mut best: Option<(Rat, Rat, Rat)> = None;
    let mut best_b: Option<Rat> = None;
    for g in candidates {
        let at = lines.iter().map(|x| x.at(&g));
        let b =
            if minimize { at.max() } else { at.min() }.expect("calibration supplies an envelope");
        let d = l.add(&g.mul(r)).add(&b);
        if best
            .as_ref()
            .map_or(true, |v| if minimize { d < v.0 } else { d > v.0 })
        {
            best = Some((d, g, b.clone()));
        }
        if best_b
            .as_ref()
            .map_or(true, |v| if minimize { &b < v } else { &b > v })
        {
            best_b = Some(b);
        }
    }
    (
        best.expect("closed gain prior"),
        best_b.expect("closed gain prior"),
    )
}
fn witness(endpoint: (Rat, Rat, Rat), r: &Rat, l: &Rat, rows: &[Prior<'_>]) -> Witness {
    let (d, g, b) = endpoint;
    let rows = rows
        .iter()
        .map(|p| {
            // Because g>0, choose the first feasible L, then the first feasible R. At
            // every feasible polygon point these two closed intersections are nonempty.
            let latent = p.l[0].clone().max(p.d[0].sub(&b).sub(&g.mul(&p.r[1])));
            let reference = p.r[0].clone().max(p.d[0].sub(&b).sub(&latent).div(&g));
            let device = latent.add(&g.mul(&reference)).add(&b);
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
        .collect();
    Witness {
        gain_cf: cf(&g),
        offset_cf: cf(&b),
        device_cf: cf(&d),
        reference_cf: cf(r),
        latent_cf: cf(l),
        rows,
    }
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
    let gain = match gain_support(gain, &lower, &upper) {
        None => return Ok(Outcome::Incompatible),
        Some(x) => x,
    };
    let (lo, blo) = extreme(&gain, &lower, &tr[0], &tl[0], true);
    let (hi, bhi) = extreme(&gain, &upper, &tr[1], &tl[1], false);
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
        gain_cf: enc(&gain),
        offset_cf: enc(&[blo, bhi]),
        target_cf,
        independent_target_cf: enc(&independent),
        witnesses: [
            witness(lo, &tr[0], &tl[0], &prior),
            witness(hi, &tr[1], &tl[1], &prior),
        ],
    })))
}
