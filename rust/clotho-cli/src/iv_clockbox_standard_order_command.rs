use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_clockbox_standard_order::{self as core, Order, Target},
    iv_common_decay_contrast::{Band, Fraction},
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Objective {
    x: Fraction,
    importance: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    id: String,
    path_id: String,
    clock_id: Option<String>,
    radius: Fraction,
    node_order: [usize; 4],
    supported_tick: Option<i64>,
    independently_attainable: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    path_id: String,
    clock_id: Option<String>,
    signal_unit: String,
    decision_tick: i64,
    slot_ticks: [i64; 4],
    predict_tick: i64,
    valid_ticks: [i64; 2],
    independent_standards_and_same_path_qualified: bool,
    cartesian_error_bound_qualified: bool,
    spatial_fourth_bound_qualified: bool,
    additive_affine_time_through_predict_qualified: bool,
    common_clock_phase_qualified: bool,
    independent_clock_offsets_qualified: bool,
    clock_offsets_independent_of_response_nuisances_qualified: bool,
    clock_offsets: [Band; 5],
    clock_contract_ready_tick: Option<i64>,
    slope_interval_qualified: bool,
    slope_per_tick: Option<Band>,
    errors: [Fraction; 4],
    fourth_derivative_abs: Fraction,
    targets: Vec<Objective>,
    candidates: Vec<Candidate>,
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unknown spacetime design option".into());
    }
    let b = read_frozen(Path::new(required(opts, "--input")?))?;
    let q: Query = serde_json::from_slice(&b)?;
    let valid_clock = |c: &Option<String>| c.as_ref().map_or(true, |s| valid_id(s));
    if q.schema != "clotho.iv-clockbox-reference-order.v1"
        || !valid_id(&q.path_id)
        || !valid_clock(&q.clock_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || q.candidates
            .iter()
            .any(|s| !valid_id(&s.id) || !valid_id(&s.path_id) || !valid_clock(&s.clock_id))
        || q.candidates
            .iter()
            .map(|s| &s.id)
            .collect::<BTreeSet<_>>()
            .len()
            != q.candidates.len()
    {
        return Err(
            "require valid spacetime design schema, labels, unique designs and A or V".into(),
        );
    }
    let [low, high] = q.valid_ticks;
    let clock_valid = core::supported_window(
        q.slot_ticks,
        q.predict_tick,
        q.clock_offsets,
        q.decision_tick,
        high,
    )?;
    let gate = if !q.independent_standards_and_same_path_qualified
        || !q.cartesian_error_bound_qualified
        || !q.spatial_fourth_bound_qualified
        || !q.additive_affine_time_through_predict_qualified
        || (q.slope_per_tick.is_some() && !q.slope_interval_qualified)
    {
        Some("hold_unqualified_spatial_temporal_or_error_model")
    } else if !q.common_clock_phase_qualified
        || !q.independent_clock_offsets_qualified
        || !q.clock_offsets_independent_of_response_nuisances_qualified
    {
        Some("hold_unqualified_physical_clock_support")
    } else if q.clock_id.is_none()
        || q.candidates.iter().any(|s| {
            !s.independently_attainable
                || s.path_id != q.path_id
                || s.clock_id != q.clock_id
                || s.clock_id.is_none()
        })
    {
        Some("hold_unqualified_path_clock_or_schedule")
    } else if !clock_valid
        || !matches!(q.clock_contract_ready_tick,Some(t) if low<=t && t<q.decision_tick)
        || !(low <= q.decision_tick
            && q.decision_tick < q.slot_ticks[0]
            && q.slot_ticks.windows(2).all(|w| w[0] < w[1])
            && q.slot_ticks[3] < q.predict_tick
            && q.predict_tick <= high)
        || q.candidates
            .iter()
            .any(|s| !matches!(s.supported_tick,Some(t) if low<=t && t<q.decision_tick))
    {
        Some("hold_late_or_unknown_schedule_certificate")
    } else {
        None
    };
    let mut out = json!({"schema":"clotho.iv-clockbox-reference-order-plan.v1","status":gate.unwrap_or("planned"),
       "design_sha256":format!("{:x}",Sha256::digest(&b)),"path_id":q.path_id,"clock_id":q.clock_id,"signal_unit":q.signal_unit,
       "node_order_key":["-1","+1","-r","+r"],"optimal_ids":null,"minimax_loss_cf":null,"candidates":null});
    if gate.is_none() {
        let orders = q
            .candidates
            .iter()
            .map(|c| Order {
                radius: c.radius,
                node_order: c.node_order,
            })
            .collect::<Vec<_>>();
        let targets = q
            .targets
            .iter()
            .map(|t| Target {
                x: t.x,
                importance: t.importance,
            })
            .collect::<Vec<_>>();
        let p = core::plan(
            &orders,
            &targets,
            q.errors,
            q.fourth_derivative_abs,
            q.slot_ticks,
            q.predict_tick,
            q.clock_offsets,
            q.slope_per_tick,
        )?;
        if p.loss.is_none() {
            out["status"] = json!("hold_unbounded_drift_for_every_order");
        } else {
            out["optimal_ids"] = json!(p
                .winners
                .iter()
                .map(|&i| &q.candidates[i].id)
                .collect::<Vec<_>>());
            out["minimax_loss_cf"] = json!(p.loss);
        }
        out["candidates"]=json!(p.candidates.iter().zip(q.candidates.iter()).map(|(c,s)|json!({
            "id":s.id,"radius":s.radius,"node_order":s.node_order,"max_loss_cf":c.worst,"worst_target_indices":c.worst_target_indices,
            "targets":c.rows.iter().map(|r|json!({"drift_sensitivity_range_ticks_cf":r.sensitivity,"read_radius_cf":r.noise,
            "fourth_spatial_radius_cf":r.spatial_allowance,"drift_shift_cf":r.drift_shift,"center_correction_cf":r.correction,
            "radius_cf":r.minimax_radius,"weighted_radius_cf":r.weighted_radius})).collect::<Vec<_>>()
        })).collect::<Vec<_>>());
    }
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
