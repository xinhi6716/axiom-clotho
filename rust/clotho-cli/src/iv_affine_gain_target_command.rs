use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_affine_gain_target::{
    predict, Band, Clock, Fraction, Outcome, Row, Target, Witness,
};
use serde::{de::IgnoredAny, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<B, Times, R, T> {
    schema: String,
    same_transfer_qualified: bool,
    joint_hard_boxes_qualified: bool,
    independent_calibration_qualified: bool,
    target_bounds_prespecified: bool,
    matched_voltages_qualified: bool,
    calibrated_gain: Option<B>,
    calibrated_offset: Option<B>,
    calibration_ready_tick: Option<Times>,
    issue_tick: Option<Times>,
    target_tick: Option<Times>,
    rows: Option<R>,
    target: Option<T>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputRow {
    id: String,
    voltage: Fraction,
    device: Band,
    reference: Band,
    latent: Band,
    acquired_tick: i64,
    received_tick: i64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputTarget {
    id: String,
    voltage: Fraction,
    reference: Band,
    latent: Band,
    available_tick: i64,
}
fn certificate(w: &Witness) -> Value {
    let rows=w.rows.iter().map(|x|json!({"id":x.id,"device_cf":x.device_cf,"reference_cf":x.reference_cf,"latent_cf":x.latent_cf})).collect::<Vec<_>>();
    json!({"gain_cf":w.gain_cf,"offset_cf":w.offset_cf,"device_cf":w.device_cf,"reference_cf":w.reference_cf,"latent_cf":w.latent_cf,"rows":rows})
}
fn evaluate(bytes: &[u8]) -> Result<Value> {
    let gate: Packet<IgnoredAny, IgnoredAny, IgnoredAny, IgnoredAny> =
        serde_json::from_slice(bytes)?;
    if gate.schema != "clotho.iv-affine-gain-target-query.v1" {
        return Err("unsupported affine gain target schema".into());
    }
    let schema = "clotho.iv-affine-gain-target-result.v1";
    let empty = |status: &str, reason: Option<&str>| {
        json!({"schema":schema,"status":status,"reason":reason,
        "gain_cf":null,"offset_cf":null,"target_cf":null,"independent_target_cf":null,"witnesses":null})
    };
    if !(gate.same_transfer_qualified
        && gate.joint_hard_boxes_qualified
        && gate.independent_calibration_qualified
        && gate.target_bounds_prespecified
        && gate.matched_voltages_qualified)
    {
        return Ok(empty("hold", Some("unqualified_comparison")));
    }
    if gate.calibrated_gain.is_none()
        || gate.calibrated_offset.is_none()
        || gate.rows.is_none()
        || gate.target.is_none()
        || gate.calibration_ready_tick.is_none()
        || gate.issue_tick.is_none()
        || gate.target_tick.is_none()
    {
        return Ok(empty("hold", Some("missing_qualified_packet")));
    }
    let p: Packet<Band, i64, Vec<InputRow>, InputTarget> = serde_json::from_slice(bytes)?;
    let rows = p
        .rows
        .ok_or("missing rows")?
        .into_iter()
        .map(|x| Row {
            id: x.id,
            voltage: x.voltage,
            device: x.device,
            reference: x.reference,
            latent: x.latent,
            acquired_tick: x.acquired_tick,
            received_tick: x.received_tick,
        })
        .collect::<Vec<_>>();
    let t = p.target.ok_or("missing target")?;
    let target = Target {
        id: t.id,
        voltage: t.voltage,
        reference: t.reference,
        latent: t.latent,
        available_tick: t.available_tick,
    };
    let clock = Clock {
        calibration_ready_tick: p.calibration_ready_tick.ok_or("missing calibration time")?,
        issue_tick: p.issue_tick.ok_or("missing issue time")?,
        target_tick: p.target_tick.ok_or("missing target time")?,
    };
    match predict(
        p.calibrated_gain.ok_or("missing gain")?,
        p.calibrated_offset.ok_or("missing offset")?,
        &clock,
        &rows,
        &target,
    )? {
        Outcome::Hold(reason) => Ok(empty("hold", Some(reason))),
        Outcome::Incompatible => Ok(empty("incompatible", Some("no_shared_calibration"))),
        Outcome::Predicted(z) => {
            // Strict gates above establish order; widening before subtraction also works
            // across the full i64 clock range. These are declared ticks, not SI seconds.
            let elapsed =
                |later: i64, earlier: i64| (i128::from(later) - i128::from(earlier)) as u64;
            let timings:Vec<_>=rows.iter().map(|r|json!({"id":r.id,"acquired_tick":r.acquired_tick,
                "received_tick":r.received_tick,"age_ticks_at_issue":elapsed(clock.issue_tick,r.acquired_tick),
                "receipt_age_ticks_at_issue":elapsed(clock.issue_tick,r.received_tick)})).collect();
            Ok(
                json!({"schema":schema,"status":"predicted","reason":null,"target_id":target.id,"issue_tick":clock.issue_tick,"target_tick":clock.target_tick,
                "target_lookahead_ticks":elapsed(clock.target_tick,clock.issue_tick),"prior_timing":timings,
                "gain_cf":z.gain_cf,"offset_cf":z.offset_cf,"target_cf":z.target_cf,"independent_target_cf":z.independent_target_cf,
                "witnesses":[certificate(&z.witnesses[0]),certificate(&z.witnesses[1])]}),
            )
        }
    }
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown affine gain target option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let result = evaluate(&bytes)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
