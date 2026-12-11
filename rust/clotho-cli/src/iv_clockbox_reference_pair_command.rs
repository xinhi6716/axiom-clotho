//! No outcomes in the input: probe_response is an optional hypothetical
//! joint operating point, never used to construct or narrow a mode.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_center_standard::same_fraction,
    iv_clockbox_reference_pair::{forecast, ordered_ticks, Witness},
    iv_common_decay_contrast::{Band, Fraction},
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
struct Read {
    reference_id: String,
    path_id: String,
    clock_id: Option<String>,
    signal_unit: String,
    attained_ticks: Option<Band>,
    received_tick: Option<i64>,
    independent_attainment: bool,
    achieved: Option<Fraction>,
    report: Option<Fraction>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    x: Fraction,
    attained_ticks: Option<Band>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    path_id: String,
    clock_id: Option<String>,
    signal_unit: String,
    reference_ids: [String; 4],
    basis_ready_tick: Option<i64>,
    plan_tick: i64,
    issue_tick: i64,
    valid_ticks: [i64; 2],
    #[serde(default)]
    same_path_qualified: bool,
    #[serde(default)]
    joint_cartesian_clock_noise_slope_qualified: bool,
    #[serde(default)]
    common_clock_origin_qualified: bool,
    #[serde(default)]
    spatial_fourth_derivative_qualified: bool,
    #[serde(default)]
    additive_affine_drift_through_target_qualified: bool,
    #[serde(default)]
    independent_slope_bound_qualified: bool,
    slope_per_tick: Option<Band>,
    radius: Fraction,
    errors: [Fraction; 4],
    fourth_derivative_abs: Fraction,
    reads: [Read; 4],
    targets: [Target; 2],
    probe_response: Option<[Fraction; 2]>,
}
fn wire(w: Witness) -> Value {
    json!({"slope_per_tick_cf":w.slope_per_tick_cf,"attained_ticks_cf":w.attained_ticks_cf,"read_errors_cf":w.read_errors_cf})
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unexpected clockbox-pair option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&raw)?;
    if q.schema != "clotho.iv-clockbox-reference-pair.v1"
        || !valid_id(&q.path_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || q.clock_id.as_ref().map_or(false, |s| !valid_id(s))
        || !(q.radius[0] > 0 && q.radius[0] < q.radius[1])
        || q.reference_ids.iter().any(|s| !valid_id(s))
        || q.reference_ids.iter().collect::<BTreeSet<_>>().len() != 4
        || q.reads
            .iter()
            .zip(&q.reference_ids)
            .any(|(r, id)| r.reference_id != *id)
    {
        return Err("invalid clockbox pair schema, radius, IDs, nodes, or signal unit".into());
    }
    if q.fourth_derivative_abs[1] <= 0 || q.fourth_derivative_abs[0] < 0 {
        return Err("invalid fourth derivative bound".into());
    }
    let status = if !matches!(q.basis_ready_tick, Some(t) if t <= q.plan_tick) {
        "hold_basis_not_ready_by_plan"
    } else if !q.same_path_qualified
        || !q.spatial_fourth_derivative_qualified
        || q.reads.iter().any(|r| {
            r.path_id != q.path_id || r.signal_unit != q.signal_unit || !r.independent_attainment
        })
    {
        "hold_unqualified_path_or_standards"
    } else if q.fourth_derivative_abs[0] != 0 {
        "hold_joint_requires_cubic_spatial_response"
    } else if !q.additive_affine_drift_through_target_qualified
        || (q.slope_per_tick.is_some() && !q.independent_slope_bound_qualified)
    {
        "hold_unqualified_drift_or_slope"
    } else if !q.common_clock_origin_qualified
        || !q.joint_cartesian_clock_noise_slope_qualified
        || q.clock_id.is_none()
        || q.reads.iter().any(|r| {
            r.clock_id != q.clock_id || r.attained_ticks.is_none() || r.received_tick.is_none()
        })
        || q.targets.iter().any(|t| t.attained_ticks.is_none())
    {
        "hold_unqualified_clock_box"
    } else if q
        .reads
        .iter()
        .any(|r| r.achieved.is_none() || r.report.is_none())
    {
        "hold_missing_achieved_or_reported_standard"
    } else {
        "check"
    };
    let mut out = json!({"schema":"clotho.iv-clockbox-reference-pair-predicted.v1","query_sha256":format!("{:x}",Sha256::digest(&raw)),
        "path_id":q.path_id,"clock_id":q.clock_id,"signal_unit":q.signal_unit,"reference_ids":q.reference_ids,"basis_ready_tick":q.basis_ready_tick,"issue_tick":q.issue_tick,"status":status,"result":null});
    if status == "check" {
        let b = std::array::from_fn(|i| {
            if i < 4 {
                q.reads[i].attained_ticks.unwrap()
            } else {
                q.targets[i - 4].attained_ticks.unwrap()
            }
        });
        let mut matches = true;
        for (r, x) in q
            .reads
            .iter()
            .zip([[-1, 1], [1, 1], [-q.radius[0], q.radius[1]], q.radius])
        {
            matches &= same_fraction(r.achieved.unwrap(), x)?
        }
        if !matches {
            out["status"] = json!("hold_unmatched_achieved_level")
        } else if !ordered_ticks(
            b,
            std::array::from_fn(|i| q.reads[i].received_tick.unwrap()),
            q.plan_tick,
            q.issue_tick,
            q.valid_ticks,
        )? {
            out["status"] = json!("hold_unqualified_clock_or_chronology")
        } else {
            let p = forecast(
                q.radius,
                std::array::from_fn(|i| q.reads[i].report.unwrap()),
                q.errors,
                std::array::from_fn(|i| q.targets[i].x),
                b,
                q.slope_per_tick,
                q.probe_response,
            )?;
            out["status"] = json!(if p.modes.is_some() {
                "predicted"
            } else if p.contrast_cf.is_some() {
                "contrast_only_unbounded_absolute_response"
            } else {
                "hold_unbounded_uncancelled_drift"
            });
            out["result"] = json!({"modes":p.modes.map(|a|a.into_iter().map(|m|json!({"slope_interval_cf":m.slope_interval_cf,
                "vertices":m.vertices.into_iter().map(|v|json!({"response_cf":v.response_cf,"witness":wire(v.witness)})).collect::<Vec<_>>() })).collect::<Vec<_>>()),
                "contrast_cf":p.contrast_cf,"contrast_witnesses":p.contrast_witnesses.map(|a|a.map(wire)),
                "probe":p.probe.map(|w|json!({"attainable":w.is_some(),"witness":w.map(wire)}))});
        }
    }
    create_file(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
