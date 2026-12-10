use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_affine_first_crossing::{predict, Band, Clock, Fraction, Knot, Outcome, Row};
use serde::{de::IgnoredAny, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<B, F, N, R, K> {
    schema: String,
    same_transfer_qualified: bool,
    joint_hard_boxes_qualified: bool,
    independent_calibration_qualified: bool,
    registered_ordered_grid_qualified: bool,
    matched_voltages_qualified: bool,
    calibrated_gain: Option<B>,
    calibrated_offset: Option<B>,
    threshold: Option<F>,
    calibration_ready_tick: Option<N>,
    grid_ready_tick: Option<N>,
    issue_tick: Option<N>,
    rows: Option<R>,
    knots: Option<K>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputRow {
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
struct InputKnot {
    id: String,
    voltage: Fraction,
    available_tick: i64,
    target_tick: i64,
    reference: Band,
    latent: Band,
}
fn evaluate(bytes: &[u8]) -> Result<Value> {
    let gate: Packet<IgnoredAny, IgnoredAny, IgnoredAny, IgnoredAny, IgnoredAny> =
        serde_json::from_slice(bytes)?;
    if gate.schema != "clotho.iv-affine-first-crossing-query.v1" {
        return Err("unsupported affine first crossing schema".into());
    }
    let schema = "clotho.iv-affine-first-crossing-result.v1";
    let empty = |status, reason| {
        json!({"schema":schema,"status":status,"reason":reason,
        "first_indices":null,"never_possible":null,"independent_first_indices":null,
        "independent_never_possible":null,"witnesses":null})
    };
    if !(gate.same_transfer_qualified
        && gate.joint_hard_boxes_qualified
        && gate.independent_calibration_qualified
        && gate.registered_ordered_grid_qualified
        && gate.matched_voltages_qualified)
    {
        return Ok(empty("hold", "unqualified_comparison"));
    }
    if gate.calibrated_gain.is_none()
        || gate.calibrated_offset.is_none()
        || gate.threshold.is_none()
        || gate.rows.is_none()
        || gate.knots.is_none()
        || gate.calibration_ready_tick.is_none()
        || gate.grid_ready_tick.is_none()
        || gate.issue_tick.is_none()
    {
        return Ok(empty("hold", "missing_qualified_packet"));
    }
    let p: Packet<Band, Fraction, i64, Vec<InputRow>, Vec<InputKnot>> =
        serde_json::from_slice(bytes)?;
    let clock = Clock {
        calibration_ready_tick: p.calibration_ready_tick.ok_or("missing prior clock")?,
        grid_ready_tick: p.grid_ready_tick.ok_or("missing grid clock")?,
        issue_tick: p.issue_tick.ok_or("missing issue clock")?,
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
        .map(|k| Knot {
            id: k.id,
            voltage: k.voltage,
            reference: k.reference,
            latent: k.latent,
            available_tick: k.available_tick,
            target_tick: k.target_tick,
        })
        .collect::<Vec<_>>();
    let threshold = p.threshold.ok_or("missing threshold")?;
    match predict(
        p.calibrated_gain.ok_or("missing gain")?,
        p.calibrated_offset.ok_or("missing offset")?,
        threshold,
        &clock,
        &rows,
        &knots,
    )? {
        Outcome::Hold(reason) => Ok(empty("hold", reason)),
        Outcome::Incompatible => Ok(empty("incompatible", "no_shared_calibration")),
        Outcome::Predicted(z) => {
            let witnesses = z
                .witnesses
                .iter()
                .map(|w| {
                    json!({"first_index":w.first_index,
                "gain_cf":w.gain_cf,"offset_cf":w.offset_cf})
                })
                .collect::<Vec<_>>();
            let order = knots
                .iter()
                .map(|k| json!({"id":k.id,"voltage":k.voltage,"target_tick":k.target_tick}))
                .collect::<Vec<_>>();
            Ok(
                json!({"schema":schema,"status":"predicted","reason":null,"issue_tick":clock.issue_tick,
                "threshold":threshold,"knot_order":order,"first_indices":z.first_indices,"never_possible":z.never_possible,
                "independent_first_indices":z.independent_first_indices,
                "independent_never_possible":z.independent_never_possible,"witnesses":witnesses}),
            )
        }
    }
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown affine first crossing option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let z = evaluate(&bytes)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&z)?,
    )
}
