use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction, Row, RowWitness},
    iv_shared_affine_curve::{predict, Endpoint, Knot, Outcome},
};
use serde::{de::IgnoredAny, Deserialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<B, T, R, K> {
    schema: String,
    same_transfer_qualified: bool,
    joint_hard_boxes_qualified: bool,
    independent_calibration_qualified: bool,
    target_bounds_prespecified: bool,
    matched_voltages_qualified: bool,
    calibrated_gain: Option<B>,
    calibrated_offset: Option<B>,
    calibration_ready_tick: Option<T>,
    issue_tick: Option<T>,
    rows: Option<R>,
    knots: Option<K>,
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
struct InputKnot {
    id: String,
    branch: String,
    voltage: Fraction,
    reference: Band,
    latent: Band,
    available_tick: i64,
    target_tick: i64,
}
fn completion(w: &RowWitness) -> Value {
    json!({"id":w.id,"device_cf":w.device_cf,"reference_cf":w.reference_cf,"latent_cf":w.latent_cf})
}
fn endpoint(w: &Endpoint) -> Value {
    json!({"gain_cf":w.gain_cf,"offset_cf":w.offset_cf,"reference_cf":w.reference_cf,"latent_cf":w.latent_cf})
}
fn evaluate(bytes: &[u8]) -> Result<Value> {
    let gate: Packet<IgnoredAny, IgnoredAny, IgnoredAny, IgnoredAny> =
        serde_json::from_slice(bytes)?;
    if gate.schema != "clotho.iv-shared-affine-curve-query.v1" {
        return Err("unsupported shared affine curve schema".into());
    }
    let schema = "clotho.iv-shared-affine-curve-result.v1";
    let empty = |status: &str, reason: &str| json!({"schema":schema,"status":status,"reason":reason,"knots":null,"common_witness":null});
    if !(gate.same_transfer_qualified
        && gate.joint_hard_boxes_qualified
        && gate.independent_calibration_qualified
        && gate.target_bounds_prespecified
        && gate.matched_voltages_qualified)
    {
        return Ok(empty("hold", "unqualified_comparison"));
    }
    if gate.calibrated_gain.is_none()
        || gate.calibrated_offset.is_none()
        || gate.rows.is_none()
        || gate.knots.is_none()
        || gate.calibration_ready_tick.is_none()
        || gate.issue_tick.is_none()
    {
        return Ok(empty("hold", "missing_qualified_packet"));
    }
    let p: Packet<Band, i64, Vec<InputRow>, Vec<InputKnot>> = serde_json::from_slice(bytes)?;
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
    let knots = p
        .knots
        .ok_or("missing knots")?
        .into_iter()
        .map(|x| Knot {
            id: x.id,
            branch: x.branch,
            voltage: x.voltage,
            reference: x.reference,
            latent: x.latent,
            available_tick: x.available_tick,
            target_tick: x.target_tick,
        })
        .collect::<Vec<_>>();
    let issue = p.issue_tick.ok_or("missing issue time")?;
    match predict(
        p.calibrated_gain.ok_or("missing gain")?,
        p.calibrated_offset.ok_or("missing offset")?,
        p.calibration_ready_tick.ok_or("missing calibration time")?,
        issue,
        &rows,
        &knots,
    )? {
        Outcome::Hold(reason) => Ok(empty("hold", reason)),
        Outcome::Incompatible => Ok(empty("incompatible", "no_shared_calibration")),
        Outcome::Predicted(z) => {
            let k = knots.iter().zip(z.knots.iter()).map(|(k,v)| {
                let lookahead = (i128::from(k.target_tick)-i128::from(issue)) as u64;
                json!({"id":k.id,"branch":k.branch,"voltage":k.voltage,
                    "target_tick":k.target_tick,"available_tick":k.available_tick,
                    "lookahead_ticks":lookahead,"range_cf":v.range_cf,
                    "endpoint_witnesses":[endpoint(&v.endpoint_witnesses[0]),endpoint(&v.endpoint_witnesses[1])]})
            }).collect::<Vec<_>>();
            let w = z.common_witness;
            Ok(
                json!({"schema":schema,"status":"predicted","reason":null,"issue_tick":issue,
                "query_sha256":format!("{:x}",Sha256::digest(bytes)),
                "range_semantics":"coordinate_projections_not_cartesian_joint_support",
                "knots":k,"common_witness":{"gain_cf":w.gain_cf,"offset_cf":w.offset_cf,
                    "rows":w.rows.iter().map(completion).collect::<Vec<_>>(),
                    "knots":w.knots.iter().map(completion).collect::<Vec<_>>()}}),
            )
        }
    }
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown shared affine curve option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let result = evaluate(&bytes)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
