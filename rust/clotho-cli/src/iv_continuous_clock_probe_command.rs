use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_common_decay_contrast::Fraction,
    iv_continuous_clock_probe::{plan, Atom, Certificate, Probe},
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
struct Vertex {
    reference_ticks: Vec<Fraction>,
    curve_a: Vec<Fraction>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cell {
    id: String,
    vertices: Vec<Vertex>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    id: String,
    from_reference_id: String,
    to_reference_id: String,
    error_ticks: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    path_id: String,
    clock_id: String,
    signal_unit: String,
    declared_tick: i64,
    issue_tick: i64,
    capture_tick: i64,
    target_tick: i64,
    #[serde(default)]
    joint_attained_cells_qualified: bool,
    #[serde(default)]
    equal_cost_blind_clock_read_qualified: bool,
    reference_ids: Vec<String>,
    grid: Vec<Knot>,
    probes: Vec<Candidate>,
    cells: Vec<Cell>,
}
fn unique<'a>(ids: impl Iterator<Item = &'a str>) -> bool {
    let mut names = BTreeSet::new();
    ids.into_iter().all(|s| valid_id(s) && names.insert(s))
}
fn describe(c: &Certificate, cells: &[Cell]) -> Value {
    json!({"diameter_a_cf":c.diameter_a_cf,"critical_knot":c.critical_knot,
        "common_report_ticks_cf":c.common_report_ticks_cf,"worlds":c.worlds.iter().map(|w|
          json!({"cell_id":cells[w.cell].id,"vertex_indices":w.vertices,"second_weight_cf":w.second_weight_cf,
          "reference_ticks_cf":w.reference_ticks_cf,"curve_a_cf":w.curve_a_cf,"true_lag_ticks_cf":w.true_lag_ticks_cf})
        ).collect::<Vec<_>>()})
}
pub(super) fn replay(raw: &[u8]) -> Result<Value> {
    let q: Query = serde_json::from_slice(raw)?;
    if q.schema != "clotho.iv-continuous-clock-probe.v1"
        || q.signal_unit != "A"
        || !valid_id(&q.path_id)
        || !valid_id(&q.clock_id)
        || !unique(q.reference_ids.iter().map(String::as_str))
        || !unique(q.probes.iter().map(|g| g.id.as_str()))
        || !unique(q.cells.iter().map(|c| c.id.as_str()))
    {
        return Err("invalid continuous clock schema, identities, or current unit".into());
    }
    check_signed_grid(&q.grid)?;
    let mut out = json!({"schema":"clotho.iv-continuous-clock-design.v1",
      "query_sha256":format!("{:x}",Sha256::digest(raw)), "path_id":q.path_id,"clock_id":q.clock_id,
      "issue_tick":q.issue_tick,"capture_tick":q.capture_tick,"target_tick":q.target_tick,"grid":q.grid,
      "reference_ids":q.reference_ids,"signal_unit":"A","result":null,
      "scope":"Worst posterior signed-curve diameter for one prospectively registered continuous clock report. Conditional on the supplied full joint convex cells and attainable signed timing errors; no device measurements or average-risk guarantee."});
    if !(q.declared_tick < q.issue_tick
        && q.issue_tick < q.capture_tick
        && q.capture_tick < q.target_tick)
        || !q.joint_attained_cells_qualified
        || !q.equal_cost_blind_clock_read_qualified
    {
        out["status"] = json!("hold_unqualified_or_not_prospective");
        return Ok(out);
    }
    let index = |s: &str| {
        q.reference_ids
            .iter()
            .position(|x| x == s)
            .ok_or("unregistered past reference")
    };
    let probes = q
        .probes
        .iter()
        .map(|p| {
            Ok(Probe {
                from: index(&p.from_reference_id)?,
                to: index(&p.to_reference_id)?,
                error_ticks: p.error_ticks,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let cells = q
        .cells
        .iter()
        .map(|c| {
            c.vertices
                .iter()
                .map(|v| Atom {
                    reference_ticks: v.reference_ticks.clone(),
                    curve_a: v.curve_a.clone(),
                })
                .collect()
        })
        .collect::<Vec<_>>();
    let d = plan(
        &cells,
        &probes,
        q.reference_ids.len(),
        q.grid.len(),
        q.declared_tick,
        q.capture_tick,
    )?;
    out["status"] = json!(if d.selected.is_some() {
        "predicted_strict_worst_case_improvement"
    } else {
        "no_strict_worst_case_improvement"
    });
    out["result"] = json!({"baseline":describe(&d.no_read,&q.cells),
      "selected_probe_index":d.selected,"selected_probe_id":d.selected.map(|i|&q.probes[i].id),
      "probes":d.probes.iter().zip(&q.probes).map(|(cert,probe)|{
         let mut s=describe(cert,&q.cells);s["id"]=json!(probe.id);s["error_ticks"]=json!(probe.error_ticks);s
      }).collect::<Vec<_>>()});
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unknown continuous clock design option".into());
    }
    let raw = read_frozen(Path::new(required(opts, "--input")?))?;
    let out = serde_json::to_vec(&replay(&raw)?)?;
    if out.len() > 1024 * 1024 {
        return Err("canonical design exceeds 1 MiB scoreable issue budget".into());
    }
    publish(Path::new(required(opts, "--out")?), &out)
}
