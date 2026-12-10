//! Sharp projection onto a single registered target under a full secant budget.
use super::{prepare, Feasible, State, Witness};
use crate::{
    iv_affine_gain_target::{band, enc, Band, Clock, Line, Row, Target},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
};
use std::collections::BTreeSet;

pub enum Outcome {
    Hold,
    IncompatibleCalibration,
    IncompatibleSlope,
    Predicted {
        target_cf: [Exact; 2],
        unconstrained_target_cf: [Exact; 2],
        witnesses: Box<[Witness; 2]>,
    },
}
fn endpoint(s: &Feasible<'_>, k: usize, lower: bool) -> [Rat; 3] {
    let mut lines = Vec::with_capacity(s.lines.len());
    for (i, bands) in s.lines.iter().enumerate() {
        let delta = s.voltages[k].sub(&s.voltages[i]);
        // If j>k, subtract the largest rightward increase for a target lower bound,
        // and the smallest rightward increase for a target upper bound.
        let j = if i <= k {
            usize::from(!lower)
        } else {
            usize::from(lower)
        };
        let mut x = bands[usize::from(!lower)].clone();
        x.c = x.c.add(&s.slope[j].mul(&delta));
        lines.push(x);
    }
    let [lo, hi] = &s.gain;
    let mut points: BTreeSet<Rat> = s.gain.iter().cloned().collect();
    points.extend(
        s.calibration
            .vertices()
            .map(|(g, _)| g)
            .filter(|g| *g >= lo && *g <= hi)
            .cloned(),
    );
    for (i, a) in lines.iter().enumerate() {
        for b in &lines[..i] {
            let m = a.m.sub(&b.m);
            if m != Rat::from_i64(0) {
                let x = b.c.sub(&a.c).div(&m);
                if x >= *lo && x <= *hi {
                    points.insert(x);
                }
            }
        }
    }
    let worlds = points.into_iter().map(|g| {
        let b = s.calibration.offset_at(&g, lower);
        let z = lines.iter().map(|x: &Line| x.at(&g));
        let y = if lower { z.max() } else { z.min() }.expect("registered knot");
        [y.add(&b), g, b]
    });
    if lower { worlds.min() } else { worlds.max() }.expect("closed feasible gain")
}
pub fn predict(
    gain: Band,
    offset: Band,
    slope: Band,
    clock: &Clock,
    rows: &[Row],
    knots: &[Target],
    target_id: &str,
) -> Result<Outcome, &'static str> {
    let k = knots
        .iter()
        .position(|x| x.id == target_id)
        .ok_or("target ID must be one registered knot")?;
    let s = match prepare(gain, offset, slope, clock, rows, knots)? {
        State::Hold => return Ok(Outcome::Hold),
        State::IncompatibleCalibration => return Ok(Outcome::IncompatibleCalibration),
        State::IncompatibleSlope => return Ok(Outcome::IncompatibleSlope),
        State::Feasible(s) => s,
    };
    let [a, g, b] = endpoint(&s, k, true);
    let [z, u, v] = endpoint(&s, k, false);
    let r = band(knots[k].reference)?;
    let l = band(knots[k].latent)?;
    let unconstrained_target_cf = enc(&[
        s.calibration.extreme(&r[0], &l[0], true).0,
        s.calibration.extreme(&r[1], &l[1], false).0,
    ]);
    let w = s.witness(&g, &b, Some((k, &a)));
    let x = s.witness(&u, &v, Some((k, &z)));
    Ok(Outcome::Predicted {
        target_cf: enc(&[a, z]),
        unconstrained_target_cf,
        witnesses: Box::new([w, x]),
    })
}
