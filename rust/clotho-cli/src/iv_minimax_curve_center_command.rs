use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_shared_lead_tree_score::read_frozen,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_affine_gain_target::Fraction,
    iv_minimax_curve_center::{predict, Knot as ModelKnot},
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    origin: Fraction,
    gain_loading: Fraction,
    zero_loading: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    owner: String,
    route: String,
    signal_unit: String,
    frozen_tick: i64,
    qualified_ready_tick: i64,
    curve_ready_tick: i64,
    issue_tick: i64,
    sweep_tick: i64,
    independent_complete_family_qualified: bool,
    same_path_qualified: bool,
    grid: Vec<Knot>,
    rows: Vec<Row>,
    support: Vec<[Fraction; 2]>,
    nominal: [Fraction; 2],
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("invalid minimax curve center option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&raw)?;
    let id = |s: &str| {
        !s.is_empty()
            && s.len() <= 64
            && s.bytes()
                .all(|x| x.is_ascii_alphanumeric() || b"._-".contains(&x))
    };
    if q.schema != "clotho.iv-minimax-curve-center-query.v1"
        || !id(&q.owner)
        || !id(&q.route)
        || !matches!(q.signal_unit.as_str(), "A" | "uA")
        || q.grid.len() != q.rows.len()
        || !(4..=128).contains(&q.rows.len())
    {
        return Err("invalid center query, owner, unit or complete grid".into());
    }
    check_signed_grid(&q.grid)?;
    let mut v = json!({"schema":"clotho.iv-minimax-curve-center-issued.v1","query_sha256":format!("{:x}",Sha256::digest(&raw)),
        "owner":q.owner,"route":q.route,"issue_tick":q.issue_tick,"grid":q.grid,"signal_unit":q.signal_unit,
        "status":null,"result":null});
    if !q.independent_complete_family_qualified || !q.same_path_qualified {
        v["status"] = json!("hold_unqualified_family");
    } else if !(q.frozen_tick <= q.qualified_ready_tick
        && q.frozen_tick <= q.curve_ready_tick
        && q.qualified_ready_tick < q.issue_tick
        && q.curve_ready_tick < q.issue_tick
        && q.issue_tick < q.sweep_tick)
    {
        v["status"] = json!("hold_ineligible_chronology");
    } else {
        let rows: Vec<_> = q
            .rows
            .into_iter()
            .map(|r| ModelKnot {
                origin: r.origin,
                gain_loading: r.gain_loading,
                zero_loading: r.zero_loading,
            })
            .collect();
        let r = predict(&q.support, q.nominal, &rows)?;
        v["status"] = json!("issued");
        v["result"] = json!({"center_cf":r.center_cf,"support_cf":r.support_cf,
            "nominal_mse_cf":r.nominal_mse_cf,"center_mse_cf":r.center_mse_cf,
            "center_curve_cf":r.center_curve_cf,"nominal_curve_cf":r.nominal_curve_cf,
            "worst_parameter_cf":r.worst_parameter_cf,"worst_curve_cf":r.worst_curve_cf});
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
