//! One prospectively registered, unconditional timing-only capture on past references.
//! The fixed schedule never accepts a signal, report, receipt, or achieved value.
use super::{process_with, Query, Read};
use crate::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::{
    iv_common_decay_contrast::Fraction, iv_phase_mode_reference::past_timing::Probe,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PlannedRead {
    reference_id: String,
    path_id: String,
    clock_id: Option<String>,
    signal_unit: String,
    event_tick: i64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    forecast: Query<PlannedRead>,
    from_reference_id: Option<String>,
    to_reference_id: String,
    timestamp_error_ticks: Fraction,
    single_capture_without_selection_qualified: bool,
    hard_timing_error_independent_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasuredRead {
    reference_id: String,
    received_tick: Option<i64>,
    independent_attainment: bool,
    achieved: Option<Fraction>,
    report: Option<Fraction>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Readout {
    schema: String,
    plan_sha256: String,
    path_id: String,
    clock_id: Option<String>,
    from_reference_id: Option<String>,
    to_reference_id: String,
    reported_delta_ticks: Option<Fraction>,
    captures: u32,
    unconditional_capture_qualified: bool,
    independent_timing_readout_qualified: bool,
    reads: [MeasuredRead; 4],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String,
    plan_sha256: String,
    readout_sha256: String,
    plan_recorded_tick: Option<i64>,
    readout_recorded_tick: Option<i64>,
    independent_register_qualified: bool,
}
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn forecast(plan: &[u8], readout: &[u8], receipt: &[u8]) -> Result<Value> {
    let p: Plan = serde_json::from_slice(plan)?;
    let r: Readout = serde_json::from_slice(readout)?;
    let t: Receipt = serde_json::from_slice(receipt)?;
    let (hp, hr, ht) = (hash(plan), hash(readout), hash(receipt));
    if p.schema != "clotho.iv-past-timing-plan.v1"
        || r.schema != "clotho.iv-past-timing-readout.v1"
        || t.schema != "clotho.iv-past-timing-receipt.v1"
        || p.forecast.schema != "clotho.iv-phase-mode-reference.v1"
        || r.plan_sha256 != hp
        || t.plan_sha256 != hp
        || t.readout_sha256 != hr
    {
        return Err("past timing schema or exact plan/readout digests mismatched".into());
    }
    let q = &p.forecast;
    let mut out = json!({"schema":"clotho.iv-past-timing-predicted.v1",
        "plan_sha256":hp,"readout_sha256":hr,"receipt_sha256":ht,"path_id":q.path_id,"clock_id":q.clock_id,
        "signal_unit":q.signal_unit,"reference_ids":q.reference_ids,"issue_tick":q.issue_tick,
        "target":q.target,"from_reference_id":p.from_reference_id,"to_reference_id":p.to_reference_id,
        "status":null,"conditioning":null,"result":null});
    let idx = |name: &String| {
        q.reference_ids
            .iter()
            .position(|id| id == name)
            .ok_or("time probe ID is not a registered past reference")
    };
    let head = idx(&p.to_reference_id)?;
    let tail = p.from_reference_id.as_ref().map(idx).transpose()?;
    if tail == Some(head)
        || p.timestamp_error_ticks[0] < 0
        || p.timestamp_error_ticks[1] <= 0
        || matches!(r.reported_delta_ticks,Some([_,d]) if d<=0)
    {
        return Err("invalid past timing operand, hard radius or rational readout".into());
    }
    if !t.independent_register_qualified
        || !matches!(t.plan_recorded_tick,Some(x) if x<=q.plan_tick)
        || !matches!(t.readout_recorded_tick,Some(x) if q.plan_tick<x && x<q.issue_tick &&
            r.reads.iter().all(|z| matches!(z.received_tick,Some(y) if y<=x)))
    {
        out["status"] = json!("hold_unregistered_or_late_past_timing");
        return Ok(out);
    }
    if r.path_id != q.path_id
        || r.clock_id.is_none()
        || r.clock_id != q.clock_id
        || p.to_reference_id != r.to_reference_id
        || p.from_reference_id != r.from_reference_id
        || q.reads
            .iter()
            .zip(&r.reads)
            .any(|(a, b)| a.reference_id != b.reference_id)
    {
        out["status"] = json!("hold_past_timing_scope_or_reference_mismatch");
        return Ok(out);
    }
    if !p.single_capture_without_selection_qualified
        || !p.hard_timing_error_independent_qualified
        || r.captures != 1
        || !r.unconditional_capture_qualified
        || !r.independent_timing_readout_qualified
        || r.reported_delta_ticks.is_none()
    {
        out["status"] = json!("hold_missing_or_selected_past_timing");
        return Ok(out);
    }
    let probe = Probe::new(
        head,
        tail,
        std::array::from_fn(|i| q.reads[i].event_tick),
        q.plan_tick,
        r.reported_delta_ticks.unwrap(),
        p.timestamp_error_ticks,
    )?;
    // Assemble the original typed forecast only after matching the fixed plan
    // and independently recorded packet. Observation fields cannot override
    // scheduled locations, times, mode support, clock, or target.
    let mut full = serde_json::to_value(q)?;
    for (slot, m) in full["reads"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .zip(&r.reads)
    {
        slot["received_tick"] = json!(m.received_tick);
        slot["independent_attainment"] = json!(m.independent_attainment);
        slot["achieved"] = json!(m.achieved);
        slot["report"] = json!(m.report);
    }
    let base = process_with(
        serde_json::from_value::<Query<Read>>(full)?,
        hp,
        Some(&probe),
    )?;
    for k in ["status", "conditioning", "result"] {
        out[k] = base[k].clone();
    }
    Ok(out)
}
pub(crate) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--plan" | "--input" | "--receipt" | "--out"))
    {
        return Err("unknown past-timing forecast option".into());
    }
    let load = |k| read_frozen(Path::new(required(opts, k)?));
    let v = forecast(&load("--plan")?, &load("--input")?, &load("--receipt")?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&v)?,
    )
}
