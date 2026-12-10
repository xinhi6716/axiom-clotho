//! One common calibration and a closed signed secant-slope budget at attained knots.
use crate::{
    iv_affine_gain_target::{
        band, enc, fit, gain_support, q, valid_id, Band, Clock, Line, Row, RowWitness, Target,
    },
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::{collections::BTreeSet, slice};

pub struct Witness {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub device_cf: Vec<Exact>,
    pub calibration_rows: Vec<RowWitness>,
}
pub enum Outcome {
    Hold,
    IncompatibleCalibration,
    IncompatibleSlope,
    Feasible {
        gain_cf: [Exact; 2],
        witnesses: Box<[Witness; 2]>,
    },
}

/// Each earlier conditional interval can reach the later one iff the lower
/// and upper bounds shifted by the signed budget intersect. Checking *all*
/// pairs is equivalent to forward interval propagation, for each fixed gain.
pub fn predict(
    gain: Band,
    offset: Band,
    slope: Band,
    clock: &Clock,
    rows: &[Row],
    knots: &[Target],
) -> Result<Outcome, &'static str> {
    if rows.len() > 24 || !(2..=24).contains(&knots.len()) {
        return Err("requires 2–24 knots and at most 24 calibration rows");
    }
    let slope = band(slope)?;
    if !(clock.calibration_ready_tick < clock.issue_tick && clock.issue_tick < clock.target_tick)
        || rows.iter().any(|r| {
            r.acquired_tick <= clock.calibration_ready_tick
                || r.acquired_tick > r.received_tick
                || r.received_tick >= clock.issue_tick
        })
        || knots.iter().any(|k| k.available_tick >= clock.issue_tick)
    {
        return Ok(Outcome::Hold);
    }
    let mut ids = BTreeSet::new();
    let mut voltages = Vec::new();
    let mut lines = Vec::new();
    for k in knots {
        if !valid_id(&k.id) || !ids.insert(k.id.as_str()) {
            return Err("invalid or duplicate knot ID");
        }
        let voltage = q(k.voltage)?;
        if voltages.last().map_or(false, |last| last >= &voltage) {
            return Err("strictly increasing attained knot voltages required");
        }
        voltages.push(voltage);
        let l = band(k.latent)?;
        let r = band(k.reference)?;
        lines.push([0, 1].map(|i| Line {
            c: l[i].clone(),
            m: r[i].clone(),
        }));
    }
    let gain = band(gain)?;
    let offset = band(offset)?;
    let calibration = match fit(gain, offset, rows, ids, voltages.iter().cloned().collect())? {
        Some(x) => x,
        None => return Ok(Outcome::IncompatibleCalibration),
    };
    let mut g = calibration.gain_band();
    for j in 1..knots.len() {
        for i in 0..j {
            let h = voltages[j].sub(&voltages[i]);
            let mut reach_lo = lines[i][0].clone();
            reach_lo.c = reach_lo.c.add(&slope[0].mul(&h));
            let mut reach_hi = lines[i][1].clone();
            reach_hi.c = reach_hi.c.add(&slope[1].mul(&h));
            g = match gain_support(g, slice::from_ref(&reach_lo), slice::from_ref(&lines[j][1]))
                .and_then(|s| {
                    gain_support(s, slice::from_ref(&lines[j][0]), slice::from_ref(&reach_hi))
                }) {
                Some(g) => g,
                None => return Ok(Outcome::IncompatibleSlope),
            };
        }
    }
    let witness = |g: &Rat| {
        let b = calibration.lower_offset_at(g);
        let mut bands: Vec<[Rat; 2]> = Vec::with_capacity(knots.len());
        for (i, line) in lines.iter().enumerate() {
            let mut here = [line[0].at(g).add(&b), line[1].at(g).add(&b)];
            if i > 0 {
                let h = voltages[i].sub(&voltages[i - 1]);
                here[0] = here[0].clone().max(bands[i - 1][0].add(&slope[0].mul(&h)));
                here[1] = here[1].clone().min(bands[i - 1][1].add(&slope[1].mul(&h)));
            }
            debug_assert!(here[0] <= here[1]);
            bands.push(here);
        }
        let mut xs: Vec<Rat> = vec![bands.last().expect("nonempty knot roster")[0].clone()];
        for i in (0..bands.len() - 1).rev() {
            let h = voltages[i + 1].sub(&voltages[i]);
            let x = xs.last().expect("later witness");
            let y = bands[i][0].clone().max(x.sub(&slope[1].mul(&h)));
            debug_assert!(y <= bands[i][1] && y <= x.sub(&slope[0].mul(&h)));
            xs.push(y);
        }
        xs.reverse();
        Witness {
            gain_cf: cf(g),
            offset_cf: cf(&b),
            device_cf: xs.iter().map(cf).collect(),
            calibration_rows: calibration.rows_at(g, &b),
        }
    };
    Ok(Outcome::Feasible {
        gain_cf: enc(&g),
        witnesses: Box::new([witness(&g[0]), witness(&g[1])]),
    })
}
