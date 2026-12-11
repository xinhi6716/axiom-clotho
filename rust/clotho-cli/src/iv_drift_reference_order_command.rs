use super::{iv_shared_lead_tree_score::read_frozen, required, ridge_inference::publish, Result};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_drift_reference_order::plan,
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
    matched_path_and_affine_time_qualified: bool,
    independent_symmetric_errors_qualified: bool,
    levels: [Fraction; 3],
    event_windows: [Band; 4],
    anchor_error_radii: [Fraction; 3],
    target_error_radius: Fraction,
}
fn canonical(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|x| x.is_ascii_alphanumeric() || b".-_".contains(&x))
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unknown reference order option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&raw)?;
    if q.schema != "clotho.iv-drift-reference-order-query.v1"
        || !canonical(&q.route)
        || !canonical(&q.clock)
    {
        return Err("invalid drift-reference-order query or route/clock".into());
    }
    let mut v = json!({"schema":"clotho.iv-drift-reference-order-plan.v1","query_sha256":format!("{:x}",Sha256::digest(&raw)),
        "route":q.route,"clock":q.clock,"design_tick":q.design_tick,"status":null,"recommended_order":null,"orders":null});
    let after =
        |a: [i64; 2], t: i64| a[1] > 0 && i128::from(a[0]) > i128::from(t) * i128::from(a[1]);
    let at_most =
        |a: [i64; 2], t: i64| a[1] > 0 && i128::from(a[0]) <= i128::from(t) * i128::from(a[1]);
    if !q.matched_path_and_affine_time_qualified || !q.independent_symmetric_errors_qualified {
        v["status"] = json!("hold_unqualified_design");
    } else if q.qualification_ready_tick > q.design_tick
        || !after(q.event_windows[0][0], q.design_tick)
        || !at_most(q.event_windows[3][1], q.valid_through_tick)
    {
        v["status"] = json!("hold_clock_or_validity");
    } else {
        let p = plan(
            q.levels,
            q.event_windows,
            q.anchor_error_radii,
            q.target_error_radius,
        )?;
        v["status"] = json!("planned");
        v["recommended_order"] = json!(p.recommended_order);
        v["orders"] = json!(p
            .orders
            .iter()
            .map(
                |r| json!({"order":r.code,"worst_radius_cf":r.worst_radius_cf,
            "worst_check_radius_cf":r.check_radius_cf,"nominal_radius_cf":r.nominal_radius_cf,
            "worst_ticks_cf":r.worst_ticks_cf,"worst_weights_cf":r.worst_weights_cf})
            )
            .collect::<Vec<_>>());
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
