//! Label-free prospective study design for the existing complete-lot gate.
use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_held_lot_power::{plan, Design, Probability};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    max_offered_lots: usize,
    success_given_complete: Probability,
    per_lot_completion: Probability,
    target_power: Probability,
}

fn row(d: Design) -> Value {
    json!({
        "offered_lots": d.offered_lots,
        "required_joint_successes": d.required_joint_successes,
        "null_tail": d.null_tail,
        "conditional_power": d.conditional_power,
        "unconditional_power": d.unconditional_power,
    })
}

fn evaluate(bytes: &[u8]) -> Result<Value> {
    let q: Query = serde_json::from_slice(bytes)?;
    if q.schema != "clotho.iv-held-lot-power-query.v1" {
        return Err("unsupported held-lot power query schema".into());
    }
    let p = plan(
        q.max_offered_lots,
        q.success_given_complete,
        q.per_lot_completion,
        q.target_power,
    )?;
    Ok(json!({
        "schema": "clotho.iv-held-lot-power-plan.v1",
        "alpha": [1, 20],
        "null_max_joint_success_probability": [1, 2],
        "max_offered_lots": q.max_offered_lots,
        "success_given_complete": q.success_given_complete,
        "per_lot_completion": q.per_lot_completion,
        "target_power": q.target_power,
        "minimum_qualifying_lots": p.minimum_qualifying_lots,
        "best_design": row(p.best_design),
        "budget_design": row(p.budget_design),
        "scope": "Fixed independent identically distributed lot scenarios, no optional stopping or omitted lots. Conditional power assumes every offered lot is complete; unconditional power includes complete-roster probability. No device observations, estimated probabilities, or certification of physical independence.",
    }))
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown held-lot power option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let result = evaluate(&bytes)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
