use super::{
    iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id, required,
    ridge_inference::publish, Result,
};
use clotho_core::{
    iv_clock_threshold::{plan, Outcome, Vertex},
    iv_common_decay_contrast::Fraction,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Atom {
    lag: Fraction,
    response: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mode {
    id: String,
    vertices: Vec<Atom>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    path_id: String,
    clock_id: String,
    past_reference_id: String,
    signal_unit: String,
    declared_tick: i64,
    issue_tick: i64,
    probe_tick: i64,
    target_tick: i64,
    #[serde(default)]
    joint_attained_cells_and_meter_ambiguity_qualified: bool,
    ambiguity: Fraction,
    cuts: Vec<Fraction>,
    cells: Vec<Mode>,
}
fn outcome(o: &Outcome) -> Value {
    json!({"response_bounds_cf":o.bounds,"mode_bounds_cf":o.modes})
}
fn process(bytes: &[u8]) -> Result<Value> {
    let q: Query = serde_json::from_slice(bytes)?;
    if q.schema != "clotho.iv-clock-threshold.v1"
        || ![&q.path_id, &q.clock_id, &q.past_reference_id]
            .iter()
            .all(|x| valid_id(x))
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || q.cells.iter().any(|c| !valid_id(&c.id))
        || q.cells.iter().map(|c| &c.id).collect::<BTreeSet<_>>().len() != q.cells.len()
    {
        return Err("invalid clock-threshold schema, identities or units".into());
    }
    let mut out = json!({"schema":"clotho.iv-clock-threshold-result.v1",
        "query_sha256":format!("{:x}",Sha256::digest(bytes)),
        "path_id":q.path_id,"clock_id":q.clock_id,"past_reference_id":q.past_reference_id,
        "signal_unit":q.signal_unit,"issue_tick":q.issue_tick,"probe_tick":q.probe_tick,
        "target_tick":q.target_tick,"result":null,
        "scope":"Select one preregistered binary lag read on the past reference. Supplied same-path, full joint convex cells only; neither clock authentication nor measured device gain."});
    if !(q.declared_tick < q.issue_tick
        && q.issue_tick < q.probe_tick
        && q.probe_tick < q.target_tick)
        || !q.joint_attained_cells_and_meter_ambiguity_qualified
    {
        out["status"] = json!("hold_unqualified_or_not_prospective");
        return Ok(out);
    }
    let cells = q
        .cells
        .iter()
        .map(|m| {
            m.vertices
                .iter()
                .map(|v| Vertex {
                    lag: v.lag,
                    response: v.response,
                })
                .collect()
        })
        .collect::<Vec<_>>();
    let p = plan(&cells, &q.cuts, q.ambiguity)?;
    out["status"] = json!(if p.best.is_some() {
        "predicted_strict_worst_case_improvement"
    } else {
        "no_strict_worst_case_improvement"
    });
    out["result"] = json!({"mode_order":q.cells.iter().map(|m|&m.id).collect::<Vec<_>>(),
        "ambiguity":q.ambiguity,"baseline":outcome(&p.baseline),"baseline_diameter_cf":p.baseline_diameter,
        "selected_cut_index":p.best,"selected_cut":p.best.map(|i|q.cuts[i]),
        "cuts":p.cuts.iter().zip(&q.cuts).map(|(c,a)|json!({"cut":a,"low_possible":outcome(&c.possible[0]),
            "high_possible":outcome(&c.possible[1]),"worst_posterior_diameter_cf":c.worst_diameter})).collect::<Vec<_>>()});
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unknown clock-threshold option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    publish(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&process(&bytes)?)?,
    )
}
