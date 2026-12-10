//! Prospective compatibility of a single preregistered nondecreasing signed I(V) branch.
//! Exact at the specified voltage knots only. The shared gain and offset must also
//! explain all calibration rows; a neighbor-by-neighbor test is only a relaxation.
use crate::{
    iv_affine_gain_target::{
        band, enc, gain_support, q, valid_id, Band, Clock, Line, Row, RowWitness, Target,
    },
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::{cmp::Ordering, collections::BTreeSet, slice};

type I = [Rat; 2];
type ExactBand = [Exact; 2];

#[derive(Debug)]
pub struct LineCf {
    pub intercept_cf: Exact,
    pub slope_cf: Exact,
}
#[derive(Debug)]
pub struct Witness {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub knots: Vec<RowWitness>,
    pub rows: Vec<RowWitness>,
}
#[derive(Debug)]
pub struct Feasible {
    pub gain_cf: ExactBand,
    /// Upper/lower envelopes bound the same b at each surviving g, not a product of marginals.
    pub offset_lower_lines: Vec<LineCf>,
    pub offset_upper_lines: Vec<LineCf>,
    pub witnesses: [Witness; 2],
}
#[derive(Debug)]
pub enum Outcome {
    Hold(&'static str),
    IncompatibleCalibration,
    Evaluated {
        calibrated_gain_cf: ExactBand,
        adjacent_gain_cf: Option<ExactBand>,
        feasible: Option<Box<Feasible>>,
    },
}

struct Bounds<'a> {
    id: &'a str,
    r: I,
    l: I,
}
impl Bounds<'_> {
    fn values_without_offset(&self) -> [Line; 2] {
        [0, 1].map(|i| Line {
            c: self.l[i].clone(),
            m: self.r[i].clone(),
        })
    }
    fn values(&self, g: &Rat, b: &Rat) -> I {
        self.values_without_offset().map(|line| line.at(g).add(b))
    }
    // For fixed D in L+gR+b, choose a feasible L, then solve for R exactly.
    fn realize(&self, g: &Rat, b: &Rat, d: &Rat) -> RowWitness {
        let t = d.sub(b);
        let l = self.l[0].clone().max(t.sub(&g.mul(&self.r[1])));
        let r = t.sub(&l).div(g);
        debug_assert!(self.l[0] <= l && l <= self.l[1] && self.r[0] <= r && r <= self.r[1]);
        RowWitness {
            id: self.id.to_owned(),
            device_cf: cf(d),
            latent_cf: cf(&l),
            reference_cf: cf(&r),
        }
    }
}

fn shape_range(mut g: I, lines: &[[Line; 2]], adjacent: bool) -> Option<I> {
    for j in 1..lines.len() {
        let start = if adjacent { j - 1 } else { 0 };
        for a in &lines[start..j] {
            g = gain_support(g, slice::from_ref(&a[0]), slice::from_ref(&lines[j][1]))?;
        }
    }
    Some(g)
}

fn witness(g: &Rat, b: Rat, prior: &[(Bounds<'_>, I)], knots: &[Bounds<'_>]) -> Witness {
    let mut prefix: Option<Rat> = None;
    let mut realized = Vec::with_capacity(knots.len());
    for k in knots {
        let [lo, hi] = k.values(g, &b);
        let d = match prefix {
            None => lo,
            Some(old) => lo.max(old),
        };
        debug_assert!(d <= hi);
        realized.push(k.realize(g, &b, &d));
        prefix = Some(d);
    }
    let rows = prior
        .iter()
        .map(|(k, measured)| {
            let [lo, hi] = k.values(g, &b);
            let d = lo.max(measured[0].clone());
            debug_assert!(d <= hi && d <= measured[1]);
            k.realize(g, &b, &d)
        })
        .collect();
    Witness {
        gain_cf: cf(g),
        offset_cf: cf(&b),
        knots: realized,
        rows,
    }
}

/// A row constrains b to [Dlo - Lhi - g Rhi, Dhi - Llo - g Rlo].
/// For the future branch, b cancels from every order relation. For closed boxes
/// the prefix maximum of lower bounds realizes a nondecreasing sequence iff
/// each earlier lower bound is no greater than each later upper bound.
pub fn check(
    gain: Band,
    offset: Band,
    clock: &Clock,
    rows: &[Row],
    knots: &[Target],
) -> Result<Outcome, &'static str> {
    if rows.len() < 3 || knots.len() < 3 {
        return Ok(Outcome::Hold("insufficient_roster"));
    }
    if rows.len() > 24 || knots.len() > 32 {
        return Err("at most 24 prior rows and 32 future knots");
    }
    if clock.issue_tick >= clock.target_tick
        || knots.iter().any(|k| k.available_tick >= clock.issue_tick)
        || rows.iter().any(|r| {
            r.acquired_tick <= clock.calibration_ready_tick
                || r.acquired_tick > r.received_tick
                || r.received_tick >= clock.issue_tick
        })
    {
        return Ok(Outcome::Hold("ineligible_timing"));
    }
    let g = band(gain)?;
    if g[0].sign() != Ordering::Greater {
        return Err("gain must be strictly positive");
    }
    let off = band(offset)?;
    let zero = Rat::from_i64(0);
    let mut lower = vec![Line {
        c: off[0].clone(),
        m: zero.clone(),
    }];
    let mut upper = vec![Line {
        c: off[1].clone(),
        m: zero.clone(),
    }];
    let mut ids = BTreeSet::new();
    let mut volts = BTreeSet::new();
    let mut register = |id: &str, voltage| -> Result<Rat, &'static str> {
        if !valid_id(id) || !ids.insert(id.to_owned()) {
            return Err("invalid or duplicate prior/knot ID");
        }
        let v = q(voltage)?;
        if !volts.insert(v.clone()) {
            return Err("duplicate exact prior/knot voltage");
        }
        Ok(v)
    };
    let mut priors = Vec::with_capacity(rows.len());
    for row in rows {
        register(&row.id, row.voltage)?;
        let k = Bounds {
            id: &row.id,
            r: band(row.reference)?,
            l: band(row.latent)?,
        };
        let d = band(row.device)?;
        lower.push(Line {
            c: d[0].sub(&k.l[1]),
            m: zero.sub(&k.r[1]),
        });
        upper.push(Line {
            c: d[1].sub(&k.l[0]),
            m: zero.sub(&k.r[0]),
        });
        priors.push((k, d));
    }
    let mut targets = Vec::with_capacity(knots.len());
    let mut lines = Vec::with_capacity(knots.len());
    let mut previous: Option<Rat> = None;
    for knot in knots {
        let v = register(&knot.id, knot.voltage)?;
        if matches!(previous.as_ref(), Some(prev) if prev >= &v) {
            return Err("ordered knots must have strictly increasing signed voltage");
        }
        previous = Some(v);
        let k = Bounds {
            id: &knot.id,
            r: band(knot.reference)?,
            l: band(knot.latent)?,
        };
        lines.push(k.values_without_offset());
        targets.push(k);
    }
    let calibrated = match gain_support(g, &lower, &upper) {
        None => return Ok(Outcome::IncompatibleCalibration),
        Some(x) => x,
    };
    let local = shape_range(calibrated.clone(), &lines, true);
    let exact = local.clone().and_then(|g| shape_range(g, &lines, false));
    let feasible = exact.map(|g| {
        let b_low = lower
            .iter()
            .map(|l| l.at(&g[0]))
            .max()
            .expect("prior includes a constant");
        let b_high = upper
            .iter()
            .map(|l| l.at(&g[1]))
            .min()
            .expect("prior includes a constant");
        let encode_lines = |v: &[Line]| {
            v.iter()
                .map(|x| LineCf {
                    intercept_cf: cf(&x.c),
                    slope_cf: cf(&x.m),
                })
                .collect()
        };
        Box::new(Feasible {
            gain_cf: enc(&g),
            offset_lower_lines: encode_lines(&lower),
            offset_upper_lines: encode_lines(&upper),
            witnesses: [
                witness(&g[0], b_low, &priors, &targets),
                witness(&g[1], b_high, &priors, &targets),
            ],
        })
    });
    Ok(Outcome::Evaluated {
        calibrated_gain_cf: enc(&calibrated),
        adjacent_gain_cf: local.as_ref().map(enc),
        feasible,
    })
}
