use super::{iv_shared_lead_tree_score::read_frozen, required, ridge_inference::publish, Result};
use clotho_core::{
    iv_accel_reference_order::{plan, MAX_TIMINGS},
    iv_common_decay_contrast::Fraction,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    route: String,
    clock: String,
    design_tick: i64,
    qualification_ready_tick: i64,
    valid_through_tick: i64,
    matched_path_and_acceleration_qualified: bool,
    independent_symmetric_errors_qualified: bool,
    finite_joint_timing_support_qualified: bool,
    levels: [Fraction; 3],
    reachable_ticks: Vec<[i64; 4]>,
    anchor_error_radii: [Fraction; 3],
    target_error_radius: Fraction,
    acceleration_bound: Option<Fraction>,
}
fn ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|s| !matches!(s.as_str(), "--input" | "--out")) {
        return Err("unknown acceleration reference design option".into());
    }
    let bytes = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&bytes)?;
    if q.schema != "clotho.iv-accel-reference-order-query.v1"
        || !ident(&q.route)
        || !ident(&q.clock)
    {
        return Err("invalid acceleration order query, route or clock".into());
    }
    if q.reachable_ticks.is_empty() || q.reachable_ticks.len() > MAX_TIMINGS {
        return Err("require 1..64 joint timing tuples".into());
    }
    let mut v = json!({"schema":"clotho.iv-accel-reference-order-plan.v1","query_sha256":format!("{:x}",Sha256::digest(&bytes)),
        "route":q.route,"clock":q.clock,"design_tick":q.design_tick,"status":null,
        "recommended_order":null,"minimizers":null,"constant_curvature_only_minimizers":null,"orders":null});
    if !q.matched_path_and_acceleration_qualified
        || !q.independent_symmetric_errors_qualified
        || !q.finite_joint_timing_support_qualified
    {
        v["status"] = json!("hold_unqualified_design");
    } else if q.qualification_ready_tick > q.design_tick
        || q.reachable_ticks
            .iter()
            .any(|t| q.design_tick >= t[0] || t[3] > q.valid_through_tick)
    {
        v["status"] = json!("hold_clock_or_validity");
    } else if let Some(k) = q.acceleration_bound {
        let p = plan(
            q.levels,
            &q.reachable_ticks,
            q.anchor_error_radii,
            q.target_error_radius,
            k,
        )?;
        v["status"] = json!("planned");
        v["recommended_order"] = json!(p.minimizers[0]);
        v["minimizers"] = json!(p.minimizers);
        v["constant_curvature_only_minimizers"] = json!(p.constant_curvature_only_minimizers);
        v["orders"] = json!(p.orders.iter().map(|r| json!({
            "order": r.code, "worst_radius_cf": r.worst_radius_cf,
            "worst_check_radius_cf": r.worst_check_radius_cf, "tied_worst_tuples":r.tied_worst_tuples,
            "worst": {"ticks": r.worst.ticks, "weights_cf":r.worst.weights_cf, "noise_radius_cf": r.worst.noise_radius_cf,
                "kernel_l1_cf": r.worst.kernel_l1_cf,"signed_kernel_integral_cf":r.worst.signed_kernel_integral_cf,
                "drift_radius_cf":r.worst.drift_radius_cf, "upper_anchor_errors_cf":r.worst.upper_anchor_errors_cf,
                "upper_accelerations_cf":r.worst.upper_accelerations_cf},
            "constant_curvature_only_worst_radius_cf":r.constant_curvature_only_worst_radius_cf,
            "constant_curvature_only_worst_ticks":r.constant_curvature_only_worst_ticks
        })).collect::<Vec<_>>());
    } else {
        v["status"] = json!("hold_missing_acceleration_bound");
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
