//! Prospective physical contrast from a bounded raw forecast and attained standards.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_asynchronous_transfer::{self as core, Standard};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    id: String,
    route_id: Option<String>,
    event_tick: i64,
    received_tick: Option<i64>,
    amplitude: Option<Value>,
    reported: Option<Value>,
    error: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct First {
    history_id: String,
    route_id: Option<String>,
    device_id: Option<String>,
    event_tick: i64,
    received_tick: Option<i64>,
    reported: Option<Value>,
    error: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Next {
    history_id: String,
    route_id: Option<String>,
    device_id: Option<String>,
    target_tick: i64,
    available_tick: Option<i64>,
    raw_forecast: Option<Value>,
    error: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    device_id: String,
    route_id: String,
    monitor_id: String,
    plane_id: String,
    protocol_id: String,
    signal_unit: String,
    qualified: Option<bool>,
    frozen_tick: i64,
    valid_from_tick: i64,
    valid_through_tick: i64,
    issue_tick: i64,
    gain_prior: Option<Value>,
    drift_rate: Option<Value>,
    standards: Vec<Reference>,
    first: First,
    next: Next,
}
fn parse<T: DeserializeOwned>(x: &Option<Value>) -> Result<T> {
    Ok(serde_json::from_value(
        x.as_ref().ok_or("missing eligible field")?.clone(),
    )?)
}
fn issue(q: Query, bytes: &[u8]) -> Result<Value> {
    if q.schema != "clotho.iv-asynchronous-transfer-query.v1"
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || [
            &q.case_id,
            &q.monitor_id,
            &q.device_id,
            &q.plane_id,
            &q.protocol_id,
            &q.route_id,
            &q.first.history_id,
            &q.next.history_id,
        ]
        .iter()
        .any(|x| !valid_id(x))
        || q.standards.len() > core::MAX_STANDARDS
    {
        return Err("invalid asynchronous transfer schema, unit, roster or identifier".into());
    }
    let mut ids = BTreeSet::new();
    if q.standards
        .iter()
        .any(|r| !valid_id(&r.id) || !ids.insert(&r.id))
    {
        return Err("invalid or duplicated standard ID".into());
    }
    let out = json!({"schema":"clotho.iv-asynchronous-transfer-issued.v1","case_id":q.case_id,"device_id":q.device_id,
        "route_id":q.route_id,"monitor_id":q.monitor_id,"plane_id":q.plane_id,"protocol_id":q.protocol_id,
        "history_ids":[q.first.history_id,q.next.history_id],"signal_unit":q.signal_unit,"issue_tick":q.issue_tick,
        "query_sha256":format!("{:x}",Sha256::digest(bytes)),"status":null,"standard_ids":q.standards.iter().map(|r|&r.id).collect::<Vec<_>>(),
        "path_ticks":null,"gain_cf":null,"contrast_cf":null,"same_gain_unlinked_cf":null,"shared_standards_no_direct_edge_cf":null,"endpoints":null});
    let mut out = out;
    let usable = |t: i64| q.frozen_tick < t && q.valid_from_tick <= t && t <= q.valid_through_tick;
    let receipt = |e: i64, r: Option<i64>| matches!(r,Some(v) if e<=v && v<q.issue_tick);
    let same_route = |id: &Option<String>| id.as_deref() == Some(q.route_id.as_str());
    let hold = if q.qualified != Some(true)
        || !same_route(&q.first.route_id)
        || !same_route(&q.next.route_id)
        || q.standards.iter().any(|s| !same_route(&s.route_id))
        || [&q.first.device_id, &q.next.device_id]
            .iter()
            .any(|id| id.as_deref() != Some(q.device_id.as_str()))
        || q.first.history_id == q.next.history_id
    {
        Some("hold_unqualified_path_or_histories")
    } else if q.standards.is_empty() {
        Some("hold_no_attained_standard")
    } else if !usable(q.first.event_tick)
        || !usable(q.next.target_tick)
        || q.standards.iter().any(|s| !usable(s.event_tick))
        || !receipt(q.first.event_tick, q.first.received_tick)
        || q.standards
            .iter()
            .any(|s| !receipt(s.event_tick, s.received_tick))
        || q.next.target_tick <= q.issue_tick
        || !matches!(q.next.available_tick,Some(v) if q.frozen_tick<=v && v<q.issue_tick)
    {
        Some("hold_chronology_or_validity")
    } else if q.gain_prior.is_none()
        || q.drift_rate.is_none()
        || q.first.reported.is_none()
        || q.first.error.is_none()
        || q.next.raw_forecast.is_none()
        || q.next.error.is_none()
        || q.standards
            .iter()
            .any(|s| s.amplitude.is_none() || s.reported.is_none() || s.error.is_none())
    {
        Some("hold_missing_qualified_input")
    } else {
        None
    };
    if let Some(status) = hold {
        out["status"] = json!(status);
        return Ok(out);
    }
    let mut rs = Vec::new();
    for r in &q.standards {
        rs.push(Standard {
            tick: r.event_tick,
            amplitude: parse(&r.amplitude)?,
            reported: parse(&r.reported)?,
            error: parse(&r.error)?,
        });
    }
    let epochs = [q.first.event_tick, q.next.target_tick];
    let Some(p)=core::forecast(parse(&q.gain_prior)?,parse(&q.drift_rate)?,&rs,epochs,parse(&q.first.reported)?,parse(&q.next.raw_forecast)?,[parse(&q.first.error)?,parse(&q.next.error)?])? else {
        out["status"]=json!("incompatible_standards_gain_or_rate");return Ok(out);
    };
    out["status"] = json!("issued");
    out["gain_cf"] = json!(p.gain_cf);
    out["contrast_cf"] = json!(p.contrast_cf);
    out["same_gain_unlinked_cf"] = json!(p.same_gain_unlinked_cf);
    out["shared_standards_no_direct_edge_cf"] = json!(p.shared_standards_no_direct_edge_cf);
    out["path_ticks"] = json!(rs.iter().map(|r| r.tick).chain(epochs).collect::<Vec<_>>());
    out["endpoints"]=json!(p.endpoints.map(|w|json!({"gain_cf":w.gain_cf,"zeros_cf":w.zeros_cf,"standards_cf":w.standards_cf,"reads_cf":w.reads_cf})));
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unexpected asynchronous transfer option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let p = issue(serde_json::from_slice(&bytes)?, &bytes)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&p)?,
    )
}
