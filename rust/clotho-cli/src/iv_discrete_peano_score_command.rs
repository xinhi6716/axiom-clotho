//! No held reading is accepted by the issuer. This separate entry point
//! replays its original as-of query, then scores the one registered quantity.
use super::{
    create_file,
    iv_curvature_aperture_command::WireWindow,
    iv_discrete_peano_command::{replay, sha, BOUND, LEGACY},
    iv_shared_lead_tree_score::read_frozen,
    required, Result,
};
use clotho_core::iv_discrete_peano_score::{
    score_delayed_peano, DelayedClock, DelayedScore, HardBand,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const OBS: &str = "clotho.iv-discrete-peano-observed.v1";
const SCORE: &str = "clotho.iv-discrete-peano-scored.v1";

#[derive(Deserialize)]
struct Schema {
    schema: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Delayed {
    schema: String,
    case_id: String,
    signal_unit: String,
    prediction_sha256: String,
    query_sha256: String,
    target_window: Option<WireWindow>,
    same_trace_qualified: bool,
    clock_qualified: bool,
    hard_band_qualified: bool,
    #[serde(default)]
    ordered_ties: bool,
    received_at_s: Option<f64>,
    score_at_s: f64,
    // Parsed as numbers only after the registration and chronology pass.
    observed_band: Option<Value>,
    observed_band_cf: Option<Value>,
}

fn score(query: &[u8], prediction: &[u8], held: &[u8]) -> Result<Value> {
    let o: Delayed = serde_json::from_slice(held)?;
    let q_sha = sha(query);
    let p_sha = sha(prediction);
    if o.schema != OBS || o.query_sha256 != q_sha || o.prediction_sha256 != p_sha {
        return Err("wrong delayed schema or raw file SHA-256".into());
    }
    let s: Schema = serde_json::from_slice(prediction)?;
    let bind = match s.schema.as_str() {
        BOUND => true,
        LEGACY => false,
        _ => return Err("unknown issued discrete Peano forecast schema".into()),
    };
    let r = replay(query, bind)?;
    if serde_json::to_vec(&r.document)? != prediction {
        return Err("forecast does not exactly replay from original query bytes".into());
    }
    if r.document["case_id"].as_str() != Some(o.case_id.as_str())
        || r.document["signal_unit"].as_str() != Some(o.signal_unit.as_str())
    {
        return Err("held case or signal unit differs from the frozen issue".into());
    }
    let mut result = json!({
        "schema": SCORE, "case_id": o.case_id, "signal_unit": o.signal_unit,
        "query_sha256": q_sha, "prediction_sha256": p_sha, "observation_sha256": null,
        "status": "hold", "reason": null, "source_issue_status": r.forecast.status,
        "relation": null, "observed_band_cf": null, "support_cf": null,
        "endpoints_included": null,
        "scope": "One delayed hard band for the same normalized finite operator on the same qualified trace. Below/above excludes joint compatibility; overlap alone does not establish an observed hit. Hard bands, trace identity and clock ordering are externally qualified. A digest binds bytes, not measurement origin or time. No clipping, refitting, prospective coverage or device-performance claim."
    });
    if !bind {
        result["reason"] = json!("legacy_issue_without_query_commitment");
        return Ok(result);
    }
    if r.forecast.status != "issued" {
        result["reason"] = json!("source_was_not_issued");
        return Ok(result);
    }
    let (target, registered_ties) = r.registration.ok_or("missing issued target registration")?;
    let issue_at = r.document["issue_at_s"]
        .as_f64()
        .ok_or("missing issue time")?;
    let clock = DelayedClock {
        same_trace_qualified: o.same_trace_qualified,
        clock_qualified: o.clock_qualified,
        hard_band_qualified: o.hard_band_qualified,
        received_at_s: o.received_at_s,
        score_at_s: o.score_at_s,
        ordered_ties: registered_ties && o.ordered_ties,
    };
    let actual = o.target_window.map(WireWindow::into_core);
    let verdict = score_delayed_peano(
        &r.forecast,
        issue_at,
        &target,
        actual.as_ref(),
        &clock,
        || {
            Ok(match (o.observed_band, o.observed_band_cf) {
                (None, None) => None,
                (Some(v), None) => Some(HardBand::Binary64(
                    serde_json::from_value(v).map_err(|e| e.to_string())?,
                )),
                (None, Some(v)) => Some(HardBand::Exact(
                    serde_json::from_value(v).map_err(|e| e.to_string())?,
                )),
                (Some(_), Some(_)) => return Err("supply one hard-band encoding, not two".into()),
            })
        },
    )?;
    let x = match verdict {
        DelayedScore::Scored(x) => x,
        DelayedScore::Hold(why) => {
            result["reason"] = json!(why);
            return Ok(result);
        }
    };
    result["status"] = json!("scored");
    result["relation"] = json!(x.relation);
    result["observed_band_cf"] = json!(x.observed_band_cf);
    result["support_cf"] = json!(r.forecast.support_cf);
    result["endpoints_included"] = json!(r.forecast.endpoints_included);
    result["observation_sha256"] = json!(sha(held));
    Ok(result)
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--query" | "--input" | "--prediction" | "--out"))
    {
        return Err("unexpected discrete Peano scoring option".into());
    }
    let read = |opt| read_frozen(Path::new(required(opts, opt)?));
    let (q, p, o) = (read("--query")?, read("--prediction")?, read("--input")?);
    let bytes = serde_json::to_vec(&score(&q, &p, &o)?)?;
    create_file(Path::new(required(opts, "--out")?), &bytes)
}
