//! Conditional, pre-target forecast only; this is not an external time stamp or a held scorer.
use super::{
    create_file, iv_square_transfer_command::valid_id,
    iv_three_point_curvature_command::read_query_bytes, required, Result,
};
use clotho_core::iv_boxed_affine_fifth::{predict, Witness};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};
const QUERY: &str = "clotho.iv-boxed-affine-fifth-query.v1";
const ISSUED: &str = "clotho.iv-boxed-affine-fifth-issued.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    slot_id: String,
    device_id: String,
    operator: String,
    unit: String,
    same_clock_qualified: bool,
    independent_bounds_qualified: bool,
    registered_tick: i64,
    sample_ticks: [i64; 4],
    received_ticks: [i64; 4],
    issue_tick: i64,
    target_tick: i64,
    readings: Option<Value>,
    signed_errors: Option<Value>,
    rate_band: Option<Value>,
}
fn witness(w: &Witness) -> Value {
    json!({"rate_cf":w.rate_cf, "past_cf":w.past_cf,
    "true_cf":w.true_cf, "error_cf":w.error_cf, "reported_cf":w.reported_cf})
}
fn evaluate(q: &Query) -> Result<(&'static str, Value)> {
    if q.schema != QUERY
        || !valid_id(&q.slot_id)
        || !valid_id(&q.device_id)
        || !valid_id(&q.operator)
        || !matches!(q.unit.as_str(), "A" | "V")
    {
        return Err("Invalid boxed affine schema, unit, operator or trial identity".into());
    }
    let hold = |s| Ok((s, Value::Null));
    if q.operator != "instantaneous" {
        return hold("hold_nonpoint_operator");
    }
    if !q.same_clock_qualified {
        return hold("hold_clock");
    }
    if !q.independent_bounds_qualified {
        return hold("hold_bounds");
    }
    let t = q.sample_ticks;
    let ticks = [t[0], t[1], t[2], t[3], q.target_tick];
    let step = i128::from(t[1]) - i128::from(t[0]);
    if step <= 0
        || ticks
            .windows(2)
            .any(|p| i128::from(p[1]) - i128::from(p[0]) != step)
    {
        return hold("hold_grid");
    }
    if q.registered_tick >= t[0]
        || q.issue_tick >= q.target_tick
        || t.iter()
            .zip(q.received_ticks)
            .any(|(&a, b)| a > b || b >= q.issue_tick)
    {
        return hold("hold_chronology");
    }
    let (Some(y),Some(r),Some(e)) = (&q.readings,&q.rate_band,&q.signed_errors)
        else {return hold("hold_missing_model_inputs");};
    let Some(s) = predict(serde_json::from_value(y.clone())?, serde_json::from_value(r.clone())?,
                          serde_json::from_value(e.clone())?)?
        else {return hold("prefix_incompatible");};
    Ok((
        "issued",
        json!({"true_band_cf":s.true_band_cf, "reported_band_cf":s.reported_band_cf,
        "rate_band_cf":s.rate_band_cf, "past_bands_cf":s.past_bands_cf,
        "independent_reported_band_cf":s.independent_reported_band_cf,
        "witnesses":[witness(&s.witnesses[0]),witness(&s.witnesses[1])],
        "endpoints_attained":true}),
    ))
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|x| !matches!(x.as_str(), "--query" | "--input" | "--out"))
        || (opts.contains_key("--query") && opts.contains_key("--input"))
    {
        return Err("Unexpected or ambiguous boxed affine fifth option".into());
    }
    let key = if opts.contains_key("--input") {
        "--input"
    } else {
        "--query"
    };
    let mut q: Query = serde_json::from_slice(&read_query_bytes(Path::new(required(opts, key)?))?)?;
    let (status, result) = evaluate(&q)?;
    if status.starts_with("hold_") {
        q.readings = None;
        q.signed_errors = None;
        q.rate_band = None;
    }
    let out = json!({"schema":ISSUED,"status":status,"query":q,"result":result});
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
