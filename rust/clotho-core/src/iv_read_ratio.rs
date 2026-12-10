//! Sharp ratio of two prospective signed currents under the same calibration.
use crate::{
    iv_affine_gain_target::{band, enc, fit, q, valid_id, Band, Clock, Row, RowWitness, Target},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::{cmp::Ordering, collections::BTreeSet};

pub struct Witness {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub numerator_cf: Exact,
    pub denominator_cf: Exact,
    pub numerator_reference_cf: Exact,
    pub numerator_latent_cf: Exact,
    pub denominator_reference_cf: Exact,
    pub denominator_latent_cf: Exact,
    pub calibration_rows: Vec<RowWitness>,
}
pub struct Prediction {
    pub ratio_cf: [Exact; 2],
    pub independent_ratio_cf: [Exact; 2],
    pub witnesses: [Witness; 2],
}
pub enum Outcome {
    Hold(&'static str),
    IncompatibleCalibration,
    Predicted(Box<Prediction>),
}
type Pair = (Rat, Rat);
/// Closure is retained only if the denominator is strictly positive uniformly.
/// Numerator and denominator intervals may vary independently *given* (g,b).
pub fn predict(
    gain: Band,
    offset: Band,
    clock: &Clock,
    prior: &[Row],
    numerator: &Target,
    denominator: &Target,
) -> Result<Outcome, &'static str> {
    if prior.len() > 24 {
        return Err("at most 24 prior calibration rows");
    }
    if clock.calibration_ready_tick >= clock.issue_tick
        || clock.issue_tick >= clock.target_tick
        || numerator.available_tick >= clock.issue_tick
        || denominator.available_tick >= clock.issue_tick
        || prior.iter().any(|r| {
            r.acquired_tick <= clock.calibration_ready_tick
                || r.received_tick < r.acquired_tick
                || r.received_tick >= clock.issue_tick
        })
    {
        return Ok(Outcome::Hold("ineligible_timing"));
    }
    let ids = BTreeSet::from([numerator.id.as_str(), denominator.id.as_str()]);
    let voltages = BTreeSet::from([q(numerator.voltage)?, q(denominator.voltage)?]);
    if ids.len() != 2 || voltages.len() != 2 || !ids.iter().all(|id| valid_id(id)) {
        return Err("distinct and valid numerator and denominator knots required");
    }
    let [nr, dr] = [band(numerator.reference)?, band(denominator.reference)?];
    let [nl, dl] = [band(numerator.latent)?, band(denominator.latent)?];
    let calibration = match fit(band(gain)?, band(offset)?, prior, ids, voltages)? {
        Some(p) => p,
        None => return Ok(Outcome::IncompatibleCalibration),
    };
    let dn = calibration.extreme(&dr[0], &dl[0], true).0;
    if dn.sign() != Ordering::Greater {
        return Ok(Outcome::Hold("denominator_not_strictly_positive"));
    }
    let dx = calibration.extreme(&dr[1], &dl[1], false).0;
    let nn = calibration.extreme(&nr[0], &nl[0], true).0;
    let nx = calibration.extreme(&nr[1], &nl[1], false).0;
    let cross = [nn.div(&dn), nn.div(&dx), nx.div(&dn), nx.div(&dx)];
    let independent = [
        cross.iter().min().unwrap().clone(),
        cross.iter().max().unwrap().clone(),
    ];

    // At a fixed g,b a signed ratio is extreme at one of four corners of
    // (numerator,denominator). Each corner's linear-fractional function at
    // a convex mixture of g,b vertices is the positive-denominator-weighted
    // mixture of its vertex ratios. Thus vertices suffice without a pole.
    let mut low: Option<(Rat, &Pair, usize, usize)> = None;
    let mut high: Option<(Rat, &Pair, usize, usize)> = None;
    for p in calibration.vertices() {
        let (g, b) = p;
        for i in 0..2 {
            let n = nl[i].add(&g.mul(&nr[i])).add(b);
            for j in 0..2 {
                let d = dl[j].add(&g.mul(&dr[j])).add(b);
                let z = n.div(&d);
                if low.as_ref().map_or(true, |v| z < v.0) {
                    low = Some((z.clone(), p, i, j));
                }
                if high.as_ref().map_or(true, |v| z > v.0) {
                    high = Some((z, p, i, j));
                }
            }
        }
    }
    let lo = low.expect("closed nonempty calibration");
    let hi = high.expect("closed nonempty calibration");
    let witness = |(_, (g, b), i, j): &(Rat, &Pair, usize, usize)| Witness {
        gain_cf: cf(g),
        offset_cf: cf(b),
        numerator_cf: cf(&nl[*i].add(&g.mul(&nr[*i])).add(b)),
        denominator_cf: cf(&dl[*j].add(&g.mul(&dr[*j])).add(b)),
        numerator_reference_cf: cf(&nr[*i]),
        numerator_latent_cf: cf(&nl[*i]),
        denominator_reference_cf: cf(&dr[*j]),
        denominator_latent_cf: cf(&dl[*j]),
        calibration_rows: calibration.rows_at(g, b),
    };
    Ok(Outcome::Predicted(Box::new(Prediction {
        ratio_cf: enc(&[lo.0.clone(), hi.0.clone()]),
        independent_ratio_cf: enc(&independent),
        witnesses: [witness(&lo), witness(&hi)],
    })))
}
