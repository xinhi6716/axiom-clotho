//! First attained crossing on a registered grid; neither interpolation nor a switch model.
pub use crate::iv_affine_gain_target::{Band, Fraction, Row};
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::{cmp::Ordering, collections::BTreeSet};

pub struct Clock {
    pub calibration_ready_tick: i64,
    pub grid_ready_tick: i64,
    pub issue_tick: i64,
}
pub struct Knot {
    pub id: String,
    pub voltage: Fraction,
    pub reference: Band,
    pub latent: Band,
    pub available_tick: i64,
    pub target_tick: i64,
}
#[derive(Debug)]
pub struct Witness {
    pub first_index: Option<usize>,
    pub gain_cf: Exact,
    pub offset_cf: Exact,
}
#[derive(Debug)]
pub struct Prediction {
    pub first_indices: Vec<usize>,
    pub never_possible: bool,
    pub independent_first_indices: Vec<usize>,
    pub independent_never_possible: bool,
    pub witnesses: Vec<Witness>,
}
#[derive(Debug)]
pub enum Outcome {
    Hold(&'static str),
    Incompatible,
    Predicted(Prediction),
}
fn q([n, d]: Fraction) -> Result<Rat, &'static str> {
    if d <= 0 {
        return Err("denominators must be strictly positive");
    }
    Ok(Rat::from_i64(n).div(&Rat::from_i64(d)))
}
fn box2([x, y]: Band) -> Result<[Rat; 2], &'static str> {
    let b = [q(x)?, q(y)?];
    if b[0] > b[1] {
        return Err("unordered closed hard box");
    }
    Ok(b)
}
fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_'))
}
// b is bounded by c + m*g. Strictness matters even in a zero-area calibration polygon.
#[derive(Clone)]
struct Edge {
    c: Rat,
    m: Rat,
    strict: bool,
}
impl Edge {
    fn constant(c: Rat) -> Self {
        Self {
            c,
            m: Rat::from_i64(0),
            strict: false,
        }
    }
    fn bound(d: &Rat, l: &Rat, r: &Rat, strict: bool) -> Self {
        Self {
            c: d.sub(l),
            m: Rat::from_i64(0).sub(r),
            strict,
        }
    }
    fn at(&self, g: &Rat) -> Rat {
        self.c.add(&self.m.mul(g))
    }
}
#[derive(Clone)]
struct Gain {
    lo: Rat,
    hi: Rat,
    lo_closed: bool,
    hi_closed: bool,
}
impl Gain {
    // Intersect the gain interval with low.c + low.m*g <= high.c + high.m*g
    // (strict if either edge is strict). No epsilon and no dense-grid assumption.
    fn clip(&mut self, low: &Edge, high: &Edge) -> bool {
        let a = low.m.sub(&high.m);
        let b = high.c.sub(&low.c);
        let closed = !low.strict && !high.strict;
        match a.sign() {
            Ordering::Equal => {
                return b.sign() == Ordering::Greater || (closed && b.sign() == Ordering::Equal);
            }
            Ordering::Less => {
                let x = b.div(&a);
                match x.cmp(&self.lo) {
                    Ordering::Greater => {
                        self.lo = x;
                        self.lo_closed = closed;
                    }
                    Ordering::Equal => self.lo_closed &= closed,
                    Ordering::Less => (),
                }
            }
            Ordering::Greater => {
                let x = b.div(&a);
                match x.cmp(&self.hi) {
                    Ordering::Less => {
                        self.hi = x;
                        self.hi_closed = closed;
                    }
                    Ordering::Equal => self.hi_closed &= closed,
                    Ordering::Greater => (),
                }
            }
        }
        self.lo < self.hi || (self.lo == self.hi && self.lo_closed && self.hi_closed)
    }
}
#[derive(Clone)]
struct Region {
    gain: Gain,
    lower: Vec<Edge>,
    upper: Vec<Edge>,
}
impl Region {
    fn add_lower_gain(&self, low: &Edge) -> Option<Gain> {
        let mut r = self.gain.clone();
        self.upper.iter().all(|hi| r.clip(low, hi)).then_some(r)
    }
    fn add_upper_gain(&self, high: &Edge) -> Option<Gain> {
        let mut r = self.gain.clone();
        self.lower.iter().all(|lo| r.clip(lo, high)).then_some(r)
    }
    fn add_lower(&mut self, low: Edge) -> bool {
        if let Some(g) = self.add_lower_gain(&low) {
            self.gain = g;
            self.lower.push(low);
            true
        } else {
            false
        }
    }
    fn add_upper(&mut self, high: Edge) -> bool {
        if let Some(g) = self.add_upper_gain(&high) {
            self.gain = g;
            self.upper.push(high);
            true
        } else {
            false
        }
    }
    fn witness(&self, s: &Gain, extra_low: Option<&Edge>, first_index: Option<usize>) -> Witness {
        // Midpoints lie inside open intervals. A surviving singleton has both
        // endpoints closed, also when the g/b polygon reduces to a point.
        let two = Rat::from_i64(2);
        let g = s.lo.add(&s.hi).div(&two);
        let lo = self
            .lower
            .iter()
            .chain(extra_low)
            .map(|x| x.at(&g))
            .max()
            .unwrap();
        let hi = self.upper.iter().map(|x| x.at(&g)).min().unwrap();
        let b = lo.add(&hi).div(&two);
        Witness {
            first_index,
            gain_cf: cf(&g),
            offset_cf: cf(&b),
        }
    }
}
/// Qualified callers provide prior hard calibration, common transfer, Cartesian
/// latent/reference boxes and a frozen clock-aligned acquisition order. Empty
/// rows mean the *independently calibrated* prior rectangle itself is the region.
pub fn predict(
    gain: Band,
    offset: Band,
    threshold: Fraction,
    clock: &Clock,
    rows: &[Row],
    knots: &[Knot],
) -> Result<Outcome, &'static str> {
    if rows.len() > 24 || knots.len() > 48 {
        return Err("at most 24 earlier rows and 48 registered knots");
    }
    if knots.is_empty() {
        return Ok(Outcome::Hold("empty_registered_grid"));
    }
    let issue = clock.issue_tick;
    if clock.calibration_ready_tick >= issue
        || clock.grid_ready_tick >= issue
        || rows.iter().any(|r| {
            r.acquired_tick <= clock.calibration_ready_tick
                || r.acquired_tick > r.received_tick
                || r.received_tick >= issue
        })
        || knots
            .iter()
            .any(|k| k.available_tick >= issue || k.target_tick <= issue)
        || knots
            .windows(2)
            .any(|k| k[0].target_tick >= k[1].target_tick)
    {
        return Ok(Outcome::Hold("ineligible_timing"));
    }
    let [lo, hi] = box2(gain)?;
    if lo.sign() != Ordering::Greater {
        return Err("only positive independently qualified gain is supported");
    }
    let [blo, bhi] = box2(offset)?;
    let threshold = q(threshold)?;
    let mut base = Region {
        gain: Gain {
            lo,
            hi,
            lo_closed: true,
            hi_closed: true,
        },
        lower: vec![Edge::constant(blo)],
        upper: vec![Edge::constant(bhi)],
    };
    let mut ids = BTreeSet::new();
    let mut valid_record = |id: &str, v: Fraction| -> Result<(), &'static str> {
        if !valid_id(id) || !ids.insert(id.to_owned()) {
            return Err("invalid or reused calibration/knot identity");
        }
        q(v)?;
        Ok(())
    };
    // Parse every active box before declaring a prior incompatible.
    let mut calibration = vec![];
    for r in rows {
        valid_record(&r.id, r.voltage)?;
        let d = box2(r.device)?;
        let l = box2(r.latent)?;
        let t = box2(r.reference)?;
        calibration.push((
            Edge::bound(&d[0], &l[1], &t[1], false),
            Edge::bound(&d[1], &l[0], &t[0], false),
        ));
    }
    let mut cuts = vec![];
    for k in knots {
        valid_record(&k.id, k.voltage)?;
        let l = box2(k.latent)?;
        let r = box2(k.reference)?;
        // The hit edge is closed; the miss edge is strictly open.
        cuts.push((
            Edge::bound(&threshold, &l[1], &r[1], false),
            Edge::bound(&threshold, &l[0], &r[0], true),
        ));
    }
    for (low, high) in calibration {
        if !base.add_lower(low) || !base.add_upper(high) {
            return Ok(Outcome::Incompatible);
        }
    }

    let mut prefix = base.clone();
    let mut z = Prediction {
        first_indices: vec![],
        never_possible: true,
        independent_first_indices: vec![],
        independent_never_possible: true,
        witnesses: vec![],
    };
    for (j, (hit, miss)) in cuts.into_iter().enumerate() {
        if z.independent_never_possible {
            if base.add_lower_gain(&hit).is_some() {
                z.independent_first_indices.push(j);
            }
            z.independent_never_possible = base.add_upper_gain(&miss).is_some();
        }
        if z.never_possible {
            if let Some(g) = prefix.add_lower_gain(&hit) {
                z.first_indices.push(j);
                z.witnesses.push(prefix.witness(&g, Some(&hit), Some(j)));
            }
            z.never_possible = prefix.add_upper(miss);
        }
    }
    if z.never_possible {
        z.witnesses.push(prefix.witness(&prefix.gain, None, None));
    }
    Ok(Outcome::Predicted(z))
}
