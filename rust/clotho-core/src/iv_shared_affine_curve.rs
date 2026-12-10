//! Prospective device-current projections at an ordered, finite list of registered
//! I–V knots. One feasible affine calibration is shared by *all* the knots.
//! Distinct knot endpoints are not asserted to be jointly realizable.
use crate::{
    iv_affine_gain_target::{band, fit, q, valid_id, Band, Fraction, Row, RowWitness},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeSet;

#[derive(Clone)]
pub struct Knot {
    pub id: String,
    pub branch: String,
    pub voltage: Fraction,
    pub available_tick: i64,
    pub target_tick: i64,
    pub reference: Band,
    pub latent: Band,
}
#[derive(Debug)]
pub struct Endpoint {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub reference_cf: Exact,
    pub latent_cf: Exact,
}
#[derive(Debug)]
pub struct Projection {
    pub range_cf: [Exact; 2],
    pub endpoint_witnesses: [Endpoint; 2],
}
#[derive(Debug)]
pub struct CommonWitness {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub rows: Vec<RowWitness>,
    pub knots: Vec<RowWitness>,
}
#[derive(Debug)]
pub struct Prediction {
    pub knots: Vec<Projection>,
    pub common_witness: CommonWitness,
}
#[derive(Debug)]
pub enum Outcome {
    Hold(&'static str),
    Incompatible,
    Predicted(Box<Prediction>),
}

/// Each registered future L/R box is independently attainable conditional on the
/// shared calibration. All clocks refer to the same qualified time base. No
/// measured future device current, interpolation or extrapolation is accepted.
pub fn predict(
    gain: Band,
    offset: Band,
    calibration_ready_tick: i64,
    issue_tick: i64,
    rows: &[Row],
    knots: &[Knot],
) -> Result<Outcome, &'static str> {
    if rows.len() < 3 {
        return Ok(Outcome::Hold("insufficient_prior_rows"));
    }
    if rows.len() > 24 || !(2..=2048).contains(&knots.len()) {
        return Err("require 3 to 24 prior rows and 2 to 2048 frozen knots");
    }
    if rows.iter().any(|x| {
        x.acquired_tick <= calibration_ready_tick
            || x.acquired_tick > x.received_tick
            || x.received_tick >= issue_tick
    }) || knots
        .iter()
        .any(|k| k.available_tick >= issue_tick || k.target_tick <= issue_tick)
        || knots
            .windows(2)
            .any(|p| p[0].target_tick >= p[1].target_tick)
    {
        return Ok(Outcome::Hold("ineligible_timing"));
    }
    let gain = band(gain)?;
    let offset = band(offset)?;
    let mut ids = BTreeSet::new();
    let mut volts = BTreeSet::new();
    let mut branch_volts = BTreeSet::new();
    let mut bounds = Vec::with_capacity(knots.len());
    for k in knots {
        if !valid_id(&k.id) || !valid_id(&k.branch) || !ids.insert(k.id.as_str()) {
            return Err("invalid branch or duplicate/invalid knot id");
        }
        let v = q(k.voltage)?;
        if !branch_volts.insert((k.branch.as_str(), v.clone())) {
            return Err("duplicate exact voltage within a branch");
        }
        volts.insert(v);
        bounds.push((band(k.reference)?, band(k.latent)?));
    }
    let cal = match fit(gain, offset, rows, ids, volts)? {
        Some(v) => v,
        None => return Ok(Outcome::Incompatible),
    };
    let (g, b) = cal.common_pair();
    let two = Rat::from_i64(2);
    let mut projections = Vec::with_capacity(knots.len());
    let mut common_knots = Vec::with_capacity(knots.len());
    for (k, (r, l)) in knots.iter().zip(bounds) {
        let (lo, glo, blo) = cal.extreme(&r[0], &l[0], true);
        let (hi, ghi, bhi) = cal.extreme(&r[1], &l[1], false);
        let endpoint = |g: &Rat, b: &Rat, r: &Rat, l: &Rat| Endpoint {
            gain_cf: cf(g),
            offset_cf: cf(b),
            reference_cf: cf(r),
            latent_cf: cf(l),
        };
        projections.push(Projection {
            range_cf: [cf(&lo), cf(&hi)],
            endpoint_witnesses: [
                endpoint(&glo, &blo, &r[0], &l[0]),
                endpoint(&ghi, &bhi, &r[1], &l[1]),
            ],
        });
        let rmid = r[0].add(&r[1]).div(&two);
        let lmid = l[0].add(&l[1]).div(&two);
        let d = lmid.add(&g.mul(&rmid)).add(&b);
        common_knots.push(RowWitness {
            id: k.id.clone(),
            device_cf: cf(&d),
            reference_cf: cf(&rmid),
            latent_cf: cf(&lmid),
        });
    }
    Ok(Outcome::Predicted(Box::new(Prediction {
        knots: projections,
        common_witness: CommonWitness {
            gain_cf: cf(&g),
            offset_cf: cf(&b),
            rows: cal.rows_at(&g, &b),
            knots: common_knots,
        },
    })))
}
