use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_shared_lead_tree_score::read_frozen,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_minimax_regret_blend::{predict, Knot as Row},
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputRow {
    baseline: Fraction,
    candidate: Fraction,
    anchor: Fraction,
    gain_loading: Fraction,
    zero_loading: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    route: String,
    owner: String,
    signal_unit: String,
    frozen_tick: i64,
    inputs_ready_tick: i64,
    independent_truth_ready_tick: i64,
    issue_tick: i64,
    future_sweep_tick: i64,
    independent_truth_support_qualified: bool,
    same_route_and_inputs_qualified: bool,
    gain: Band,
    zero: Band,
    grid: Vec<Knot>,
    rows: Vec<InputRow>,
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unexpected minimax regret blend option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&raw)?;
    let id = |s: &str| {
        !s.is_empty()
            && s.len() <= 64
            && s.bytes()
                .all(|x| x.is_ascii_alphanumeric() || b"._-".contains(&x))
    };
    if q.schema != "clotho.iv-minimax-regret-blend-query.v1"
        || !id(&q.owner)
        || !id(&q.route)
        || !matches!(q.signal_unit.as_str(), "A" | "uA")
        || q.grid.len() != q.rows.len()
        || !(4..=128).contains(&q.rows.len())
    {
        return Err("invalid minimax regret blend identity, grid or unit".into());
    }
    check_signed_grid(&q.grid)?;
    let mut v = json!({"schema":"clotho.iv-minimax-regret-blend-issued.v1","query_sha256":format!("{:x}",Sha256::digest(&raw)),
        "owner":q.owner,"route":q.route,"issue_tick":q.issue_tick,"grid":q.grid,"signal_unit":q.signal_unit,
        "status":null,"candidate_weight_cf":null,"worst_regret_cf":null,"fixed_arm_worst_regrets_cf":null,
        "arm_advantage_cf":null,"witness_gain_zero_cf":null,"witness_oracle_arm":null,"curve_cf":null});
    if !q.independent_truth_support_qualified || !q.same_route_and_inputs_qualified {
        v["status"] = json!("hold_unqualified_support");
    } else if !(q.frozen_tick <= q.inputs_ready_tick
        && q.frozen_tick <= q.independent_truth_ready_tick
        && q.inputs_ready_tick < q.issue_tick
        && q.independent_truth_ready_tick < q.issue_tick
        && q.issue_tick < q.future_sweep_tick)
    {
        v["status"] = json!("hold_ineligible_chronology");
    } else {
        let rows: Vec<_> = q
            .rows
            .into_iter()
            .map(|r| Row {
                baseline: r.baseline,
                candidate: r.candidate,
                anchor: r.anchor,
                gain_loading: r.gain_loading,
                zero_loading: r.zero_loading,
            })
            .collect();
        let r = predict(q.gain, q.zero, &rows)?;
        v["status"] = json!("issued");
        v["candidate_weight_cf"] = json!(r.weight_cf);
        v["worst_regret_cf"] = json!(r.regret_cf);
        v["fixed_arm_worst_regrets_cf"] = json!(r.fixed_regrets_cf);
        v["arm_advantage_cf"] = json!(r.arm_advantage_cf);
        v["witness_gain_zero_cf"] = json!(r.regret_witness_cf);
        v["witness_oracle_arm"] = json!(r.regret_witness_arm);
        v["curve_cf"] = json!(r.curve_cf);
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
