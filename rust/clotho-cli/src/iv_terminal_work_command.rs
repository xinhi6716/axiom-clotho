#[path="iv_work_charge_command.rs"]
pub(super) mod work_charge;
use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_shared_lead_tree_score::read_frozen,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_affine_gain_target::Fraction,
    iv_terminal_work::{predict, Knot as ModelKnot},
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    tick: i64,
    origin: Fraction,
    gain_loading: Fraction,
    zero_loading: Fraction,
    residual_radius: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    owner: String,
    route: String,
    clock: String,
    signal_unit: String,
    frozen_tick: i64,
    support_ready_tick: i64,
    issue_tick: i64,
    same_path_and_residual_box_qualified: bool,
    linear_segments_and_achieved_schedule_qualified: bool,
    grid: Vec<Knot>,
    rows: Vec<Row>,
    support: Vec<[Fraction; 2]>,
    tick_ns: Fraction,
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("invalid terminal work option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&raw)?;
    let id = |s: &str| {
        !s.is_empty()
            && s.len() <= 64
            && s.bytes()
                .all(|x| x.is_ascii_alphanumeric() || b"._-".contains(&x))
    };
    if q.schema != "clotho.iv-terminal-work-query.v1"
        || !id(&q.owner)
        || !id(&q.route)
        || !id(&q.clock)
        || !matches!(q.signal_unit.as_str(), "A" | "uA")
        || q.grid.len() != q.rows.len()
        || !(4..=128).contains(&q.rows.len())
    {
        return Err("invalid terminal work query or signed grid".into());
    }
    check_signed_grid(&q.grid)?;
    let mut v = json!({"schema":"clotho.iv-terminal-work-issued.v1","query_sha256":format!("{:x}",Sha256::digest(&raw)),
      "owner":q.owner,"route":q.route,"clock":q.clock,"signal_unit":q.signal_unit,"issue_tick":q.issue_tick,
      "grid":q.grid,"ticks":q.rows.iter().map(|r|r.tick).collect::<Vec<_>>(),"status":null,"result":null});
    if !q.same_path_and_residual_box_qualified || !q.linear_segments_and_achieved_schedule_qualified
    {
        v["status"] = json!("hold_unqualified_family_or_schedule");
    } else if !(q.frozen_tick <= q.support_ready_tick
        && q.support_ready_tick < q.issue_tick
        && q.rows.iter().all(|r| q.issue_tick < r.tick))
    {
        v["status"] = json!("hold_ineligible_chronology");
    } else {
        // Serialize the registered signed grid for the result, but do not
        // reconstruct acquisition order from a sorted voltage coordinate.
        let rows = q
            .rows
            .into_iter()
            .zip(q.grid)
            .map(|(r, k)| ModelKnot {
                bias_uv: k.bias_uv,
                tick: r.tick,
                origin: r.origin,
                gain_loading: r.gain_loading,
                zero_loading: r.zero_loading,
                residual_radius: r.residual_radius,
            })
            .collect::<Vec<_>>();
        let r = predict(&q.support, &rows, q.tick_ns, q.signal_unit == "uA")?;
        v["status"] = json!("issued");
        v["result"] = json!({"work_j_cf":r.work_j_cf,"independent_knots_work_j_cf":r.independent_knots_work_j_cf,
            "coefficients_j_per_signal_cf":r.coefficients_j_per_signal_cf,
            "witnesses":r.witnesses.iter().map(|w|json!({"gain_zero_cf":w.gain_zero_cf,"currents_cf":w.currents_cf,"work_j_cf":w.work_j_cf})).collect::<Vec<_>>()});
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
