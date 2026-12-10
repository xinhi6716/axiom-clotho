use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::{
    iv_affine_gain_target::{Band, Clock, Fraction, Row, RowWitness, Target},
    iv_monotone_branch::{check, LineCf, Outcome, Witness},
};
use serde::{de::IgnoredAny, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<B, Tick, Rows, Knots> {
    schema: String,
    same_transfer_qualified: bool,
    joint_hard_boxes_qualified: bool,
    independent_calibration_qualified: bool,
    target_bounds_prespecified: bool,
    matched_voltages_qualified: bool,
    single_branch_nondecreasing_prespecified: bool,
    calibrated_gain: Option<B>,
    calibrated_offset: Option<B>,
    calibration_ready_tick: Option<Tick>,
    issue_tick: Option<Tick>,
    target_tick: Option<Tick>,
    rows: Option<Rows>,
    knots: Option<Knots>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Past {
    id: String,
    voltage: Fraction,
    acquired_tick: i64,
    received_tick: i64,
    device: Band,
    reference: Band,
    latent: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Future {
    id: String,
    voltage: Fraction,
    available_tick: i64,
    reference: Band,
    latent: Band,
}
fn series(rows: &[RowWitness]) -> Vec<Value> {
    rows.iter().map(|r| json!({"id":r.id,"device_cf":r.device_cf,"latent_cf":r.latent_cf,"reference_cf":r.reference_cf})).collect()
}
fn cert(w: &Witness) -> Value {
    json!({"gain_cf":w.gain_cf,"offset_cf":w.offset_cf,"knots":series(&w.knots),"rows":series(&w.rows)})
}
fn lines(v: &[LineCf]) -> Vec<Value> {
    v.iter()
        .map(|l| json!({"intercept_cf":l.intercept_cf,"slope_cf":l.slope_cf}))
        .collect()
}
fn evaluate(bytes: &[u8]) -> Result<Value> {
    let gate: Packet<IgnoredAny, IgnoredAny, IgnoredAny, IgnoredAny> =
        serde_json::from_slice(bytes)?;
    if gate.schema != "clotho.iv-monotone-branch-query.v1" {
        return Err("unsupported monotone branch schema".into());
    }
    let result = |status: &str, reason: Option<&str>| {
        json!({
            "schema":"clotho.iv-monotone-branch-result.v1", "status":status,"reason":reason,
            "calibrated_gain_cf":null,"adjacent_gain_cf":null,"gain_cf":null,
            "offset_lower_lines":null,"offset_upper_lines":null,"witnesses":null
        })
    };
    if !(gate.same_transfer_qualified
        && gate.joint_hard_boxes_qualified
        && gate.independent_calibration_qualified
        && gate.target_bounds_prespecified
        && gate.matched_voltages_qualified
        && gate.single_branch_nondecreasing_prespecified)
    {
        return Ok(result("hold", Some("unqualified_branch")));
    }
    if gate.calibrated_gain.is_none()
        || gate.calibrated_offset.is_none()
        || gate.calibration_ready_tick.is_none()
        || gate.issue_tick.is_none()
        || gate.target_tick.is_none()
        || gate.rows.is_none()
        || gate.knots.is_none()
    {
        return Ok(result("hold", Some("missing_qualified_packet")));
    }
    let p: Packet<Band, i64, Vec<Past>, Vec<Future>> = serde_json::from_slice(bytes)?;
    let clock = Clock {
        calibration_ready_tick: p.calibration_ready_tick.ok_or("missing calibration tick")?,
        issue_tick: p.issue_tick.ok_or("missing issue tick")?,
        target_tick: p.target_tick.ok_or("missing future tick")?,
    };
    let rows = p
        .rows
        .ok_or("missing rows")?
        .into_iter()
        .map(|r| Row {
            id: r.id,
            voltage: r.voltage,
            acquired_tick: r.acquired_tick,
            received_tick: r.received_tick,
            device: r.device,
            reference: r.reference,
            latent: r.latent,
        })
        .collect::<Vec<_>>();
    let knots = p
        .knots
        .ok_or("missing knots")?
        .into_iter()
        .map(|k| Target {
            id: k.id,
            voltage: k.voltage,
            available_tick: k.available_tick,
            reference: k.reference,
            latent: k.latent,
        })
        .collect::<Vec<_>>();
    match check(
        p.calibrated_gain.ok_or("missing gain")?,
        p.calibrated_offset.ok_or("missing offset")?,
        &clock,
        &rows,
        &knots,
    )? {
        Outcome::Hold(r) => Ok(result("hold", Some(r))),
        Outcome::IncompatibleCalibration => Ok(result(
            "incompatible_calibration",
            Some("no_common_prior_witness"),
        )),
        Outcome::Evaluated {
            calibrated_gain_cf,
            adjacent_gain_cf,
            feasible,
        } => {
            let mut out = if feasible.is_some() {
                result("feasible", None)
            } else {
                result(
                    "incompatible_shape",
                    Some("no_globally_nondecreasing_selection"),
                )
            };
            out["calibrated_gain_cf"] = json!(calibrated_gain_cf);
            out["adjacent_gain_cf"] = json!(adjacent_gain_cf);
            if let Some(s) = feasible {
                out["gain_cf"] = json!(s.gain_cf);
                out["offset_lower_lines"] = json!(lines(&s.offset_lower_lines));
                out["offset_upper_lines"] = json!(lines(&s.offset_upper_lines));
                out["witnesses"] = json!([cert(&s.witnesses[0]), cert(&s.witnesses[1])]);
            }
            Ok(out)
        }
    }
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown monotone branch option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let out = evaluate(&bytes)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
