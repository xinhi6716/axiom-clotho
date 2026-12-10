//! Label-free exact comparison, confined to attested buffered access.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_adaptive_buffered_fusion::plan_adaptive_buffered,
    iv_finite_reference_fusion::FiniteReferenceRow,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};
const QUERY: &str = "clotho.iv-adaptive-buffered-fusion-query.v1";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    id: String,
    coefficients: Vec<f64>,
    raw_offset_v: f64,
    error_v: [f64; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    caps_v: Vec<f64>,
    end_change_v: f64,
    target: Vec<f64>,
    target_offset_v: f64,
    rows: [Row; 3],
    threshold_v: f64,
    buffered_available_no_peek: bool,
    independent_cartesian_errors: bool,
}
fn design(q: Query) -> Result<Value> {
    let mut ids = BTreeSet::new();
    if q.schema != QUERY
        || q.rows
            .iter()
            .any(|r| !valid_id(&r.id) || !ids.insert(&r.id))
    {
        return Err(
            "Expected exact buffered design schema with three distinct registered rows".into(),
        );
    }
    let rs = std::array::from_fn(|i| FiniteReferenceRow {
        coefficients: q.rows[i].coefficients.clone(),
        raw_offset: q.rows[i].raw_offset_v,
        error: q.rows[i].error_v,
    });
    let p = plan_adaptive_buffered(
        &q.caps_v,
        q.end_change_v,
        &q.target,
        q.target_offset_v,
        &rs,
        q.threshold_v,
        q.buffered_available_no_peek,
        q.independent_cartesian_errors,
    )?;
    let pairs = p
        .fixed_best_pairs
        .iter()
        .map(|p| [&q.rows[p[0]].id, &q.rows[p[1]].id])
        .collect::<Vec<_>>();
    let branches=p.branches.iter().map(|b|json!({"side":b.side,"selected_id":q.rows[b.selected_operator].id,
        "worst_width_cf":b.worst_width_cf,"increments_cf":b.paths_cf,"scout_reports_cf":b.scout_reports_cf,
        "common_report_cf":b.common_report_cf})).collect::<Vec<_>>();
    Ok(
        json!({"schema":"clotho.iv-adaptive-buffered-fusion-designed.v1","status":p.status,
        "prior_width_cf":p.prior_width_cf,"adaptive_width_cf":p.adaptive_width_cf,
        "fixed_best_width_cf":p.fixed_best_width_cf,"fixed_best_pairs":pairs,"strict_gain_over_fixed":p.strict_gain_over_fixed,
        "branches":branches,
        "scope":"At most two accesses to the same qualified buffered candidate bank: threshold bit then selected full read. Equality may yield either bit. Fixed comparator may read the full analog value of each in any fixed pair. Witness numbers are hypothetical, not acquired. No changed physical acquisition is implied."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unsupported buffered fusion option".into());
    }
    let b = read_frozen(Path::new(required(opts, "--input")?))?;
    let v = design(serde_json::from_slice(&b)?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&v)?,
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    fn q() -> Value {
        json!({"schema":QUERY,"caps_v":[1.,1.,1.,1.],"end_change_v":3.,"target":[0.,-1.,0.,-1.],
        "target_offset_v":2.,"threshold_v":0.5,"buffered_available_no_peek":true,"independent_cartesian_errors":true,
        "rows":[{"id":"A","coefficients":[0.,0.,-1.,-1.],"raw_offset_v":2.,"error_v":[0.,0.]},
        {"id":"B","coefficients":[0.,-1.,-1.,-1.],"raw_offset_v":3.,"error_v":[0.,0.]},
        {"id":"C","coefficients":[0.,0.,0.,-1.],"raw_offset_v":1.,"error_v":[0.,0.]}]})
    }
    #[test]
    fn two_equal_cost_paths_are_not_a_retroactive_probe() {
        let mut q = q();
        let p = design(serde_json::from_value(q.clone()).unwrap()).unwrap();
        assert_eq!(p["adaptive_width_cf"], json!([false, ["0", "10"]]));
        assert_eq!(p["fixed_best_width_cf"], json!([false, ["1"]]));
        assert_eq!(p["branches"][0]["selected_id"], "B");
        assert_eq!(p["branches"][1]["selected_id"], "C");
        q["buffered_available_no_peek"] = false.into();
        let h = design(serde_json::from_value(q).unwrap()).unwrap();
        assert!(h["adaptive_width_cf"].is_null());
    }
    #[test]
    fn cannot_describe_a_query_using_even_unused_actual_observation() {
        let mut q = q();
        q["rows"][2]["report_v"] = json!(1.);
        assert!(serde_json::from_value::<Query>(q).is_err());
    }
}
