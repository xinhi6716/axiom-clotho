//! Two jointly achievable prespecified I–V summaries; no held label access.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_calibrated_summary_region::{
    summarize, Band, Cal, Clock, Fraction, Knot, Outcome,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalWire {
    id: String,
    voltage: Fraction,
    received_tick: i64,
    device: Band,
    reference: Band,
    latent: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KnotWire {
    id: String,
    voltage: Fraction,
    reference: Band,
    latent: Band,
    weights: [Fraction; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClockWire {
    registered_tick: i64,
    issue_tick: i64,
    target_tick: i64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    independent_calibration_qualified: bool,
    joint_hard_boxes_qualified: bool,
    same_route_and_time_qualified: bool,
    registered_weights_qualified: bool,
    clock: Option<Value>,
    gain: Option<Value>,
    offset: Option<Value>,
    calibration: Option<Value>,
    knots: Option<Value>,
}
fn run_plan(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-calibrated-summary-region-query.v1" || !valid_id(&q.case_id) {
        return Err("invalid calibrated summary region query".into());
    }
    let mut out = json!({"schema":"clotho.iv-calibrated-summary-region-result.v1","case_id":q.case_id,"status":null,"certificate":null});
    if !(q.independent_calibration_qualified
        && q.joint_hard_boxes_qualified
        && q.same_route_and_time_qualified
        && q.registered_weights_qualified)
    {
        out["status"] = json!("hold_unqualified");
        return Ok(out);
    }
    let (Some(c),Some(g),Some(b),Some(rows),Some(knots))=(q.clock,q.gain,q.offset,q.calibration,q.knots) else {
        out["status"]=json!("hold_missing_inputs");return Ok(out);
    };
    let c: ClockWire = serde_json::from_value(c)?;
    let rows: Vec<CalWire> = serde_json::from_value(rows)?;
    let knots: Vec<KnotWire> = serde_json::from_value(knots)?;
    let rows: Vec<_> = rows
        .into_iter()
        .map(|x| Cal {
            id: x.id,
            voltage: x.voltage,
            received_tick: x.received_tick,
            device: x.device,
            reference: x.reference,
            latent: x.latent,
        })
        .collect();
    let knots: Vec<_> = knots
        .into_iter()
        .map(|x| Knot {
            id: x.id,
            voltage: x.voltage,
            reference: x.reference,
            latent: x.latent,
            weights: x.weights,
        })
        .collect();
    match summarize(
        Clock {
            registered_tick: c.registered_tick,
            issue_tick: c.issue_tick,
            target_tick: c.target_tick,
        },
        serde_json::from_value(g)?,
        serde_json::from_value(b)?,
        &rows,
        &knots,
    )? {
        Outcome::TimingHold => out["status"] = json!("hold_timing"),
        Outcome::Incompatible => out["status"] = json!("calibration_incompatible"),
        Outcome::Region(r) => {
            out["status"] = json!("predicted");
            out["certificate"] = json!({"dimension":r.dimension,"axis_bounds_cf":r.axis_bounds_cf,
                "vertices":r.vertices.into_iter().map(|v|json!({"coords_cf":v.coords_cf,"gain_cf":v.gain_cf,
                    "offset_cf":v.offset_cf,"knot_values_cf":v.knot_values_cf})).collect::<Vec<_>>()});
        }
    }
    Ok(out)
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unexpected summary region option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&run_plan(q)?)?,
    )
}
