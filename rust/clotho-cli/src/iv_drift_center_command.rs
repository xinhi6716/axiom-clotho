//! Three received anchor events, one strictly future target; never ingest its report.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_common_decay_contrast::{Band, Fraction},
    iv_drift_center::{forecast, Witness},
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    path_id: String,
    signal_unit: String,
    design_tick: i64,
    valid_ticks: [i64; 2],
    issue_tick: i64,
    anchor_ids: [String; 3],
    anchor_paths: [String; 3],
    anchor_levels: [Fraction; 3],
    anchor_event_ticks: [i64; 3],
    anchor_received_ticks: [Option<i64>; 3],
    anchor_reports: [Option<Value>; 3],
    anchor_errors: [Band; 3],
    target_path: String,
    target_level: Fraction,
    target_tick: i64,
    target_error: Band,
    zero_acceleration_bound: Option<Fraction>,
    same_transfer_qualified: Option<bool>,
    achieved_points_qualified: Option<bool>,
    independent_error_boxes_qualified: Option<bool>,
}
fn witness(w: Witness) -> Value {
    json!({"at_anchor0_cf":w.at_anchor0,"gain_cf":w.gain,"initial_velocity_cf":w.initial_velocity,
           "anchor_errors_cf":w.anchor_errors,"target_error_cf":w.target_error,
           "accelerations_cf":w.accelerations})
}
fn issue(q: Query, source: &[u8]) -> Result<Value> {
    if q.schema != "clotho.iv-drift-center-query.v1"
        || !valid_id(&q.case_id)
        || !valid_id(&q.path_id)
        || !valid_id(&q.target_path)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || q.anchor_ids
            .iter()
            .chain(&q.anchor_paths)
            .any(|s| !valid_id(s))
        || q.anchor_ids.iter().collect::<BTreeSet<_>>().len() != 3
    {
        return Err("require exact schema, signal unit A or V, named path and three distinct anchor event IDs".into());
    }
    let mut out = json!({"schema":"clotho.iv-drift-center-issued.v1","query_sha256":format!("{:x}",Sha256::digest(source)),
      "case_id":q.case_id,"path_id":q.path_id,"signal_unit":q.signal_unit,"anchor_ids":q.anchor_ids,
      "anchor_event_ticks":q.anchor_event_ticks,"issue_tick":q.issue_tick,"target_tick":q.target_tick,"target_level":q.target_level,
      "status":null,"weights_cf":null,"kernel_l1_cf":null,"acceleration_radius_cf":null,"latent_cf":null,"raw_cf":null,"endpoint_witnesses":null});
    let [lo, hi] = q.valid_ticks;
    let blocked = if q.target_path != q.path_id
        || q.anchor_paths.iter().any(|s| s != &q.path_id)
        || q.same_transfer_qualified != Some(true)
    {
        Some("hold_path_or_transfer")
    } else if q.achieved_points_qualified != Some(true)
        || q.independent_error_boxes_qualified != Some(true)
    {
        Some("hold_unqualified_anchors_or_error_box")
    } else if q.anchor_event_ticks.windows(2).any(|p| p[0] >= p[1])
        || q.anchor_event_ticks
            .iter()
            .any(|&t| t <= q.design_tick || t < lo || t > hi || t > q.issue_tick)
        || q.issue_tick >= q.target_tick
        || q.target_tick < lo
        || q.target_tick > hi
    {
        Some("hold_clock_or_validity")
    } else if q
        .anchor_event_ticks
        .iter()
        .zip(q.anchor_received_ticks)
        .any(|(event, got)| !matches!(got,Some(t) if t>=*event && t<=q.issue_tick))
    {
        Some("hold_anchor_receipt")
    } else if q.anchor_reports.iter().any(Option::is_none) {
        Some("hold_missing_report")
    } else if q.zero_acceleration_bound.is_none() {
        Some("hold_missing_drift_bound")
    } else {
        None
    };
    if let Some(status) = blocked {
        out["status"] = json!(status);
        return Ok(out);
    }
    let val = |i: usize| serde_json::from_value(q.anchor_reports[i].as_ref().unwrap().clone());
    let [a, b, c] = q.anchor_levels;
    let [e0, e1, e2] = q.anchor_errors;
    let [s, t, u] = q.anchor_event_ticks;
    let p = forecast(
        [a, b, c, q.target_level],
        [s, t, u, q.target_tick],
        [val(0)?, val(1)?, val(2)?],
        [e0, e1, e2, q.target_error],
        q.zero_acceleration_bound.unwrap(),
    )?;
    if let Some(p) = p {
        out["status"] = json!("issued");
        out["weights_cf"] = json!(p.weights);
        out["kernel_l1_cf"] = json!(p.kernel_l1);
        out["acceleration_radius_cf"] = json!(p.acceleration_radius);
        out["latent_cf"] = json!(p.latent);
        out["raw_cf"] = json!(p.raw);
        out["endpoint_witnesses"] = json!(p.witnesses.map(witness));
    } else {
        out["status"] = json!("hold_singular_design");
    }
    Ok(out)
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unexpected drift-center option; only --input and --out are accepted".into());
    }
    let src = read_frozen(Path::new(required(o, "--input")?))?;
    let out = issue(serde_json::from_slice(&src)?, &src)?;
    create_file(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
