//! Intersect the frozen affine family with a complete held observation, never
//! refitting the family or treating individual point fits as a curve fit.
use super::{band, cf, enc, gain_support, q, zero, Band, Exact, Fraction, Line, I};
use std::{cmp::Ordering, collections::BTreeSet};

pub type HardRow = (Band, Band, Band); // D, R, L in the declared current unit
pub struct Joint {
    pub gain_support_cf: [Exact; 2],
    pub gain_cf: Exact,
    pub offset_cf: Exact,
}
pub struct Score {
    pub pointwise: Vec<bool>,
    pub common: Option<Joint>,
}

pub fn check_box(x: Band) -> Result<(), &'static str> {
    band(x).map(|_| ())
}
/// Normalization prevents aliases such as 2/2 and 1/1 counting as independent
/// calibration voltages. Future keys may repeat a voltage on a return branch.
pub fn distinct_voltages(xs: &[Fraction]) -> Result<usize, &'static str> {
    let mut v = BTreeSet::new();
    for &x in xs {
        v.insert(q(x)?);
    }
    Ok(v.len())
}
pub fn same_voltage(a: Fraction, b: Fraction) -> Result<bool, &'static str> {
    Ok(q(a)? == q(b)?)
}

#[derive(Clone)]
struct Envelope {
    gain: I,
    lo: Vec<Line>,
    hi: Vec<Line>,
}
impl Envelope {
    fn new(g: Band, b: Band) -> Result<Self, &'static str> {
        let gain = band(g)?;
        if gain[0].sign() != Ordering::Greater {
            return Err("global lower gain must be positive");
        }
        let [lo, hi] = band(b)?;
        Ok(Self {
            gain,
            lo: vec![Line { c: lo, m: zero() }],
            hi: vec![Line { c: hi, m: zero() }],
        })
    }
    fn extend(&mut self, row: &HardRow) -> Result<(), &'static str> {
        let ([d0, d1], [r0, r1], [l0, l1]) = (band(row.0)?, band(row.1)?, band(row.2)?);
        self.lo.push(Line {
            c: d0.sub(&l1),
            m: zero().sub(&r1),
        });
        self.hi.push(Line {
            c: d1.sub(&l0),
            m: zero().sub(&r0),
        });
        Ok(())
    }
    fn support(&self) -> Option<I> {
        gain_support(self.gain.clone(), &self.lo, &self.hi)
    }
    fn add_one(&self, row: &HardRow) -> Result<bool, &'static str> {
        let mut e = self.clone();
        e.extend(row)?;
        Ok(e.support().is_some())
    }
}
pub fn prior_qualified(g: Band, b: Band, prior: &[HardRow]) -> Result<bool, &'static str> {
    if !(3..=24).contains(&prior.len()) {
        return Err("expected 3..24 prior rows");
    }
    let mut e = Envelope::new(g, b)?;
    for r in prior {
        e.extend(r)?;
    }
    Ok(e.support().is_some())
}
/// None: the frozen calibration itself has no witness, hence the held result
/// cannot be counted as a predictive miss. Err: malformed *active* boxes.
pub fn score(
    g: Band,
    b: Band,
    past: &[HardRow],
    held: &[HardRow],
) -> Result<Option<Score>, &'static str> {
    if !(3..=24).contains(&past.len()) || !(2..=32).contains(&held.len()) {
        return Err("expected 3..24 prior and 2..32 held rows");
    }
    let mut e = Envelope::new(g, b)?;
    for r in past {
        e.extend(r)?;
    }
    if e.support().is_none() {
        return Ok(None);
    }
    let mut pointwise = Vec::with_capacity(held.len());
    for row in held {
        pointwise.push(e.add_one(row)?);
    }
    for row in held {
        e.extend(row)?;
    }
    let common = e.support().map(|span| {
        let gain = span[0].clone();
        // The entire envelope intersects at its exact lowest feasible gain.
        let offset =
            e.lo.iter()
                .map(|l| l.at(&gain))
                .max()
                .expect("fixed offset prior");
        debug_assert!(e.hi.iter().all(|u| offset <= u.at(&gain)));
        Joint {
            gain_support_cf: enc(&span),
            gain_cf: cf(&gain),
            offset_cf: cf(&offset),
        }
    });
    Ok(Some(Score { pointwise, common }))
}
