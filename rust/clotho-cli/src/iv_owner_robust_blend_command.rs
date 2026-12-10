//! Native paired forecast combiner. Inference carries two unlabeled arm outputs.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_owner_robust_blend::{fit, predict},
    iv_short_clock_moments::Exact,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Owner {
    owner_id: String,
    rows: Vec<[f64; 3]>,
}
#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Contract {
    arm_ids: [String; 2],
    issue_contract_id: String,
}
impl Contract {
    fn valid(&self) -> bool {
        valid_id(&self.issue_contract_id)
            && self.arm_ids.iter().all(|v| valid_id(v))
            && self.arm_ids[0] != self.arm_ids[1]
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Train {
    schema: String,
    contract: Contract,
    frozen_complete_training_owners_only: bool,
    owner_disjoint_nested_arm_predictions: bool,
    owners: Vec<Owner>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema: String,
    contract: Contract,
    weight_cf: Exact,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    schema: String,
    artifact: Artifact,
    optimal_weight_interval_cf: [Exact; 2],
    worst_train_owner_mae_cf: Exact,
    fixed_a_b_worst_train_owner_mae_cf: [Exact; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryRow {
    row_id: String,
    arms: [f64; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    contract: Contract,
    rows: Vec<QueryRow>,
}
fn read<T: DeserializeOwned>(p: &str) -> Result<T> {
    Ok(serde_json::from_slice(&read_frozen(Path::new(p))?)?)
}
fn learn(q: Train) -> Result<Value> {
    let mut seen = HashSet::new();
    if q.schema != "clotho.iv-owner-robust-blend-training.v1"
        || !q.contract.valid()
        || !q.frozen_complete_training_owners_only
        || !q.owner_disjoint_nested_arm_predictions
        || !q
            .owners
            .iter()
            .all(|o| valid_id(&o.owner_id) && seen.insert(&o.owner_id))
    {
        return Err("expected declared complete training owners, owner-disjoint paired arm predictions, and unique owner IDs".into());
    }
    let g: Vec<_> = q.owners.into_iter().map(|o| o.rows).collect();
    let f = fit(&g)?;
    Ok(json!({"schema":"clotho.iv-owner-robust-blend-fit.v1",
        "artifact":Artifact{schema:"clotho.iv-owner-robust-blend-artifact.v1".into(),contract:q.contract,weight_cf:f.weight},
        "optimal_weight_interval_cf":f.full_optimal,"worst_train_owner_mae_cf":f.worst_train_mae,
        "fixed_a_b_worst_train_owner_mae_cf":f.endpoints_worst_train_mae}))
}
fn infer(m: Model, q: Query) -> Result<Value> {
    let mut seen = HashSet::new();
    let a = m.artifact;
    if m.schema != "clotho.iv-owner-robust-blend-fit.v1"
        || a.schema != "clotho.iv-owner-robust-blend-artifact.v1"
        || q.schema != "clotho.iv-owner-robust-blend-query.v1"
        || !a.contract.valid()
        || a.contract != q.contract
        || q.rows.is_empty()
        || q.rows.len() > 192
        || !q
            .rows
            .iter()
            .all(|r| valid_id(&r.row_id) && seen.insert(&r.row_id))
    {
        return Err("invalid fit or label-free query contract or row IDs".into());
    }
    // The exact optimization diagnostics are not inputs to inference.
    drop((
        m.optimal_weight_interval_cf,
        m.worst_train_owner_mae_cf,
        m.fixed_a_b_worst_train_owner_mae_cf,
    ));
    let rows = q
        .rows
        .into_iter()
        .map(|r| {
            let (value, bracket) = predict(&a.weight_cf, r.arms)?;
            Ok(json!({"row_id":r.row_id,"prediction_cf":value,"binary64_outward":bracket}))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(
        json!({"schema":"clotho.iv-owner-robust-blend-predictions.v1","contract":a.contract,"rows":rows}),
    )
}
pub(super) fn run(cmd: &str, o: &HashMap<String, String>) -> Result<()> {
    let apply = cmd == "predict-iv-owner-robust-blend";
    if o.keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out") && !(apply && k == "--artifact"))
    {
        return Err("unexpected blend option".into());
    }
    let p = required(o, "--input")?;
    let v = if apply {
        infer(read(required(o, "--artifact")?)?, read(p)?)?
    } else {
        learn(read(p)?)?
    };
    create_file(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
