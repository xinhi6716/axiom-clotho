//! Offline receipt replay. An external custodian must attest actual order;
//! a digest authenticates byte identity, not acquisition time or provenance.
use super::{create_file, eval, json, read_frozen, required, Fraction, Mode, Query, Result, Value};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
type Opts = HashMap<String, String>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct First {
    schema: String,
    case_id: String,
    plan_sha256: String,
    qualified: bool,
    id: String,
    voltage: Fraction,
    acquired_tick: i64,
    received_tick: i64,
    command_tick: i64,
    reported: Option<Fraction>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Second {
    schema: String,
    case_id: String,
    plan_sha256: String,
    choice_sha256: String,
    qualified: bool,
    id: String,
    voltage: Fraction,
    command_tick: i64,
    acquired_tick: i64,
    received_tick: i64,
    forecast_tick: i64,
    reported: Option<Fraction>,
}
pub(super) fn digest(x: &[u8]) -> String {
    format!("{:x}", Sha256::digest(x))
}
fn load(opts: &Opts, k: &str) -> Result<Vec<u8>> {
    read_frozen(Path::new(required(opts, k)?))
}
fn write(opts: &Opts, v: &Value) -> Result<()> {
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(v)?)
}
fn eq(a: Fraction, b: Fraction) -> Result<bool> {
    if a[1] <= 0 || b[1] <= 0 {
        return Err("positive voltage denominator required".into());
    }
    Ok(i128::from(a[0]) * i128::from(b[1]) == i128::from(a[1]) * i128::from(b[0]))
}
fn choice(raw: &[u8], observed: &[u8]) -> Result<Value> {
    let q: Query = serde_json::from_slice(raw)?;
    let r: First = serde_json::from_slice(observed)?;
    let h = digest(raw);
    if q.schema != "clotho.iv-adaptive-second-read-query.v1"
        || !super::valid_id(&q.case_id)
        || r.schema != "clotho.iv-adaptive-first-receipt.v1"
        || q.case_id != r.case_id
        || r.plan_sha256 != h
    {
        return Err("first receipt and frozen plan identity/digest mismatch".into());
    }
    let mut z = json!({"schema":"clotho.iv-adaptive-second-choice.v1","case_id":q.case_id,"plan_sha256":h,
        "first_sha256":digest(observed),"status":"hold_first_unqualified","selected_id":null,"best_ids":null,"minimax_width_cf":null,"command_tick":r.command_tick});
    if !r.qualified {
        return Ok(z);
    }
    let (Some(first),Some(x),Some(menu))=(q.first.as_ref(),r.reported,q.second.as_ref()) else{z["status"]=json!("hold_missing_first_or_roster");return Ok(z)};
    if first.id != r.id || !eq(first.voltage, r.voltage)? {
        return Err("wrong actual first-read event".into());
    }
    if r.acquired_tick != first.acquire_tick
        || r.received_tick != first.available_tick
        || !(r.received_tick < r.command_tick)
    {
        z["status"] = json!("hold_first_timing");
        return Ok(z);
    }
    let deadlines: Vec<_> = menu
        .iter()
        .map(|s| (s.id.clone(), s.acquire_tick))
        .collect();
    let v = eval(q, Mode::Choose(x))?;
    z["status"] = v["status"].clone();
    if v["status"] == "chosen" {
        let chosen = v["selected_id"].as_str().ok_or("internal missing choice")?;
        let deadline = deadlines
            .iter()
            .find(|(id, _)| id == chosen)
            .ok_or("internal unknown choice")?
            .1;
        if r.command_tick >= deadline {
            z["status"] = json!("hold_dispatch_timing");
            return Ok(z);
        }
        for k in ["selected_id", "best_ids", "minimax_width_cf"] {
            z[k] = v[k].clone();
        }
    }
    Ok(z)
}
pub(in super::super) fn choose(opts: &Opts) -> Result<()> {
    if opts
        .keys()
        .any(|k| !["--input", "--first", "--out"].contains(&k.as_str()))
    {
        return Err("unexpected adaptive choice option".into());
    }
    let z = choice(&load(opts, "--input")?, &load(opts, "--first")?)?;
    write(opts, &z)
}
pub(in super::super) fn apply(opts: &Opts) -> Result<()> {
    if opts
        .keys()
        .any(|k| !["--input", "--first", "--choice", "--second", "--out"].contains(&k.as_str()))
    {
        return Err("unexpected adaptive apply option".into());
    }
    let (raw, first_raw, choice_raw, second_raw) = (
        load(opts, "--input")?,
        load(opts, "--first")?,
        load(opts, "--choice")?,
        load(opts, "--second")?,
    );
    let ch = choice(&raw, &first_raw)?;
    if serde_json::to_vec(&ch)? != choice_raw {
        return Err("choice differs from exact first-only replay".into());
    }
    let o: Second = serde_json::from_slice(&second_raw)?;
    let h = digest(&choice_raw);
    if o.schema != "clotho.iv-adaptive-second-receipt.v1"
        || ch["case_id"] != o.case_id
        || ch["plan_sha256"] != o.plan_sha256
        || h != o.choice_sha256
    {
        return Err("second receipt and frozen plan/choice identity or digest mismatch".into());
    }
    let mut z = json!({"schema":"clotho.iv-adaptive-attained-target.v1","case_id":o.case_id,"plan_sha256":o.plan_sha256,
        "choice_sha256":h,"second_sha256":digest(&second_raw),"status":"hold_no_qualified_choice","target_band_cf":null});
    if ch["status"] != "chosen" {
        return write(opts, &z);
    }
    if !o.qualified {
        z["status"] = json!("hold_second_unqualified");
        return write(opts, &z);
    }
    let Some(y)=o.reported else{z["status"]=json!("hold_missing_second");return write(opts,&z);};
    if ch["selected_id"] != o.id {
        return Err("actual second was not the preregistered policy selection".into());
    }
    let q: Query = serde_json::from_slice(&raw)?;
    let s = q
        .second
        .as_ref()
        .and_then(|v| v.iter().find(|s| s.id == o.id))
        .ok_or("second probe absent")?;
    let t = q
        .clock
        .as_ref()
        .ok_or("missing registered clock")?
        .target_tick;
    if !eq(o.voltage, s.voltage)? {
        return Err("selected action voltage mismatch".into());
    }
    if ch["command_tick"] != o.command_tick
        || o.command_tick >= o.acquired_tick
        || o.acquired_tick != s.acquire_tick
        || o.received_tick != s.available_tick
        || !(o.received_tick < o.forecast_tick && o.forecast_tick < t)
    {
        z["status"] = json!("hold_second_timing");
        return write(opts, &z);
    }
    let x: First = serde_json::from_slice(&first_raw)?;
    let v = eval(
        q,
        Mode::Apply(x.reported.ok_or("missing first value")?, &o.id, y),
    )?;
    z["status"] = v["status"].clone();
    if v["status"] == "conditioned" {
        for k in ["target_band_cf", "low_world", "high_world"] {
            z[k] = v[k].clone();
        }
    }
    write(opts, &z)
}
