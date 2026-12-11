//! A canonical selected probe, pre-capture plan seal, one actual past clock read.
use super::{
    iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id, required,
    ridge_inference::publish, Result,
};
use crate::iv_complete_grid_ridge_command::Knot;
use clotho_core::{
    iv_clock_fiber_curve::{slice, Fiber, Source},
    iv_common_decay_contrast::Fraction,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
// Only read fields used below; the canonical planner performs strict full schema validation.
#[derive(Deserialize)]
struct Vertex {
    reference_ticks: Vec<Fraction>,
    curve_a: Vec<Fraction>,
}
#[derive(Deserialize)]
struct Cell {
    id: String,
    vertices: Vec<Vertex>,
}
#[derive(Deserialize)]
struct Probe {
    id: String,
    from_reference_id: String,
    to_reference_id: String,
    error_ticks: Fraction,
}
#[derive(Deserialize)]
struct Plan {
    path_id: String,
    clock_id: String,
    issue_tick: i64,
    capture_tick: i64,
    target_tick: i64,
    reference_ids: Vec<String>,
    grid: Vec<Knot>,
    probes: Vec<Probe>,
    cells: Vec<Cell>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    schema: String,
    design_sha256: String,
    owner_id: String,
    sweep_id: String,
    path_id: String,
    clock_id: String,
    probe_id: String,
    capture_tick: i64,
    reported_lag_ticks: Option<Fraction>,
    captures: usize,
    unconditional_capture_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String,
    plan_sha256: String,
    design_sha256: String,
    readout_sha256: String,
    owner_id: String,
    sweep_id: String,
    design_recorded_tick: Option<i64>,
    readout_recorded_tick: Option<i64>,
    independent_design_and_readout_registration_qualified: bool,
}
fn sha(x: &[u8]) -> String {
    format!("{:x}", Sha256::digest(x))
}
fn load(o: &HashMap<String, String>, k: &str) -> Result<Vec<u8>> {
    read_frozen(Path::new(required(o, k)?))
}
fn conditioned(o: &HashMap<String, String>) -> Result<(Value, Option<Fiber>)> {
    let (pb, db, rb, tb) = (
        load(o, "--plan")?,
        load(o, "--design")?,
        load(o, "--input")?,
        load(o, "--receipt")?,
    );
    let design = super::iv_continuous_clock_probe_command::replay(&pb)?;
    if serde_json::to_vec(&design)? != db {
        return Err("clock design is not canonical for the supplied plan".into());
    }
    let (pp, dp, rp) = (sha(&pb), sha(&db), sha(&rb));
    let q: Plan = serde_json::from_slice(&pb)?;
    let r: Read = serde_json::from_slice(&rb)?;
    let t: Receipt = serde_json::from_slice(&tb)?;
    if r.schema != "clotho.iv-clock-fiber-read.v1"
        || t.schema != "clotho.iv-clock-fiber-receipt.v1"
        || r.design_sha256 != dp
        || t.plan_sha256 != pp
        || t.design_sha256 != dp
        || t.readout_sha256 != rp
        || !valid_id(&r.owner_id)
        || !valid_id(&r.sweep_id)
    {
        return Err("invalid clock read, prospective receipt, scope, or byte digests".into());
    }
    let mut out = json!({"schema":"clotho.iv-clock-fiber-curve-issued.v1","plan_sha256":pp,"design_sha256":dp,"readout_sha256":rp,"receipt_sha256":sha(&tb),
        "owner_id":r.owner_id,"sweep_id":r.sweep_id,"path_id":q.path_id,"clock_id":q.clock_id,"as_of_tick":t.readout_recorded_tick,"target_tick":q.target_tick,"grid":q.grid,
        "signal_unit":"A","status":null,"result":null});
    let Some(selected)=design["result"]["selected_probe_index"].as_u64().and_then(|i|q.probes.get(i as usize)) else{
        out["status"]=json!("hold_no_selected_probe");return Ok((out,None));
    };
    if !t.independent_design_and_readout_registration_qualified
        || !matches!(t.design_recorded_tick,Some(n) if q.issue_tick<=n && n<q.capture_tick)
        || !matches!(t.readout_recorded_tick,Some(n) if q.capture_tick<=n && n<q.target_tick)
    {
        out["status"] = json!("hold_nonprospective_clock_receipt");
        return Ok((out, None));
    }
    if selected.id != r.probe_id
        || design["result"]["selected_probe_id"] != selected.id
        || q.path_id != r.path_id
        || q.clock_id != r.clock_id
        || t.owner_id != r.owner_id
        || t.sweep_id != r.sweep_id
        || r.capture_tick != q.capture_tick
    {
        out["status"] = json!("hold_unmatched_clock_capture");
        return Ok((out, None));
    }
    let Some(read)=r.reported_lag_ticks.filter(|_|r.captures==1 && r.unconditional_capture_qualified) else{
        out["status"]=json!("hold_missing_or_selected_clock_read");return Ok((out,None));
    };
    let idx = |s: &str| {
        q.reference_ids
            .iter()
            .position(|v| v == s)
            .ok_or("reference missing from canonical design")
    };
    let (a, b) = (
        idx(&selected.from_reference_id)?,
        idx(&selected.to_reference_id)?,
    );
    let cells = q
        .cells
        .iter()
        .map(|c| {
            c.vertices
                .iter()
                .map(|v| {
                    Ok(Source {
                        from_tick: *v.reference_ticks.get(a).ok_or("missing source time")?,
                        to_tick: *v.reference_ticks.get(b).ok_or("missing source time")?,
                        curve_a: v.curve_a.clone(),
                    })
                })
                .collect::<std::result::Result<Vec<_>, &'static str>>()
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let z = slice(&cells, q.grid.len(), read, selected.error_ticks)?;
    out["status"] = json!(if z.nonempty() {
        "issued"
    } else {
        "hold_report_outside_all_clock_modes"
    });
    out["result"] = json!({"selected_probe_id":selected.id,"true_lag_band_cf":z.lag_band,"modes":z.modes.iter().zip(&q.cells).map(|(m,c)|
      json!({"id":c.id,"generators":m.generators.iter().map(|g|json!({"source_indices":g.source_indices,"second_weight_cf":g.second_weight_cf,"lag_ticks_cf":g.lag_ticks_cf,"curve_a_cf":g.curve_cf()})).collect::<Vec<_>>(),
        "knot_extrema":m.extrema.as_ref().map(|v|v.iter().map(|e|json!({"lower_generator":e.ids[0],"upper_generator":e.ids[1],"bounds_a_cf":e.bounds_a_cf})).collect::<Vec<_>>())})).collect::<Vec<_>>()});
    Ok((out, Some(z)))
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--plan" | "--design" | "--input" | "--receipt" | "--out"
        )
    }) {
        return Err("unknown clock-fiber forecast option".into());
    }
    let v = serde_json::to_vec(&conditioned(o)?.0)?;
    if v.len() > 1024 * 1024 {
        return Err("exact witnessed forecast exceeds 1 MiB; no partial output".into());
    }
    publish(Path::new(required(o, "--out")?), &v)
}

#[path = "iv_clock_fiber_score_command.rs"]
pub(super) mod scoring;
