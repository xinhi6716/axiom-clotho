//! Fit the arms from raw qualified training pairs inside every whole-owner fold.
use super::{
    arm_values, issue_rows, required, roster, training_pair, Fit, HashMap, Models, Path, Query,
    Result, Spec, State, Value,
};
use crate::{iv_shared_lead_tree_score::read_frozen, ridge_inference::publish};
use clotho_core::{
    iv_paired_reference_oof_blend::{fit as train, FrozenWeight, OwnerRow, MAX_OWNERS, MIN_OWNERS},
    iv_short_clock_moments::Exact,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::json;

const QUERY_CAP: usize = 192;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Oof {
    optimal_direct_weight_interval_cf: [Exact; 2],
    worst_owner_mae_cf: Exact,
    direct_hybrid_worst_owner_mae_cf: [Exact; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema: String,
    spec: Spec,
    alpha: f64,
    training_owner_count: usize,
    held_owners: Vec<String>,
    direct: State,
    residual: State,
    direct_weight_cf: Exact,
    oof: Oof,
}

fn fit(f: Fit) -> Result<Artifact> {
    if f.schema != "clotho.iv-paired-reference-oof-blend-fit.v1"
        || !(MIN_OWNERS..=MAX_OWNERS).contains(&f.rows.len())
        || f.held_owners.len() > QUERY_CAP
    {
        return Err("invalid whole-owner OOF training schema or count".into());
    }
    let plan = f.spec.plan()?;
    let held = roster(&f.held_owners)?;
    let rows = f
        .rows
        .iter()
        .map(|r| {
            let owner = r.visible.owner.as_str();
            if held.contains(owner) {
                return Err("held owner appears in training".into());
            }
            let (x, y) = training_pair(r, &f.spec)?;
            Ok(OwnerRow { owner, x, y })
        })
        .collect::<Result<Vec<_>>>()?;
    let (model, stats) = train(plan, &rows, f.alpha)?;
    let [direct, residual] = model.summaries();
    Ok(Artifact {
        schema: "clotho.iv-paired-reference-oof-blend-model.v1".into(),
        spec: f.spec,
        alpha: f.alpha,
        training_owner_count: rows.len(),
        held_owners: held.into_iter().map(str::to_owned).collect(),
        direct: State::from_core(direct),
        residual: State::from_core(residual),
        direct_weight_cf: stats.weight,
        oof: Oof {
            optimal_direct_weight_interval_cf: stats.full_optimal,
            worst_owner_mae_cf: stats.worst_train_mae,
            direct_hybrid_worst_owner_mae_cf: stats.endpoints_worst_train_mae,
        },
    })
}

fn predict(m: Artifact, q: Query) -> Result<Value> {
    if m.schema != "clotho.iv-paired-reference-oof-blend-model.v1"
        || !(MIN_OWNERS..=MAX_OWNERS).contains(&m.training_owner_count)
        || !m.alpha.is_finite()
        || m.alpha <= 0.0
        || m.held_owners.len() > QUERY_CAP
        || q.schema != "clotho.iv-paired-reference-oof-blend-query.v1"
        || q.rows.is_empty()
        || q.rows.len() > QUERY_CAP
        || m.spec != q.spec
    {
        return Err("invalid OOF artifact, registered query or count".into());
    }
    let held = roster(&m.held_owners)?;
    let weight = FrozenWeight::restore(
        &m.direct_weight_cf,
        &m.oof.optimal_direct_weight_interval_cf,
        &m.oof.worst_owner_mae_cf,
        &m.oof.direct_hybrid_worst_owner_mae_cf,
    )?;
    let model = Models::restore(
        m.spec.plan()?,
        [m.direct.into_core(), m.residual.into_core()],
    )?;
    let (issued, rows) = issue_rows(&m.spec, &held, q.rows, &model, |p| {
        let mut arms = arm_values(p);
        let (v, b) = weight.predict(p.direct, p.hybrid)?;
        arms["oof_blend_cf"] = json!(v);
        arms["oof_blend_binary64_outward"] = json!(b);
        Ok(arms)
    })?;
    Ok(
        json!({"schema":"clotho.iv-paired-reference-oof-blend-prediction.v1","spec":q.spec,
        "registered_held_owners":held.len(),"submitted_owners":rows.len(),"issued":issued,"rows":rows}),
    )
}
fn read<T: DeserializeOwned>(path: &str) -> Result<T> {
    Ok(serde_json::from_slice(&read_frozen(Path::new(path))?)?)
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let is_fit = cmd == "fit-iv-paired-reference-oof-blend";
    if opts
        .keys()
        .any(|k| k != "--input" && k != "--out" && (is_fit || k != "--artifact"))
    {
        return Err("unexpected OOF option".into());
    }
    let input = required(opts, "--input")?;
    let data = if is_fit {
        serde_json::to_vec(&fit(read(input)?)?)?
    } else {
        serde_json::to_vec(&predict(
            read(required(opts, "--artifact")?)?,
            read(input)?,
        )?)?
    };
    publish(Path::new(required(opts, "--out")?), &data)
}
