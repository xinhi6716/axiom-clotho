use super::{
    iv_complete_grid_ridge_command::replay_for_mode,
    iv_owner_mode_calibration_command::{digest, file, replay, safe_json, sha},
    iv_square_transfer_command::valid_id,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{iv_owner_mode_band as core, iv_short_clock_moments::Exact};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mode {
    owner: String,
    mode: Option<String>,
    mode_ready_tick: Option<i64>,
    assigned_before_outcome_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Roster {
    schema: String,
    query_sha256: String,
    calibration_sha256: String,
    policy_id: String,
    same_registered_policy_qualified: bool,
    rows: Vec<Mode>,
}

fn get<'a>(v: &'a Value, id: &str) -> Result<&'a Value> {
    v["rows"]
        .as_array()
        .and_then(|a| a.iter().find(|r| r["owner"].as_str() == Some(id)))
        .ok_or("model replay missing named owner".into())
}
pub(super) fn predict_release(o: &HashMap<String, String>) -> Result<Value> {
    let cfile = file(o, "--calibration")?;
    let (cal, issued) = replay(&cfile)?;
    let sealed = file(o, "--cal-issued")?;
    let m = file(o, "--artifact")?;
    let q = file(o, "--input")?;
    let mq = file(o, "--modes")?;
    let cq = file(o, "--cal-query")?;
    safe_json(&mq)?;
    let modes: Roster = serde_json::from_slice(&mq)?;
    if modes.schema != "clotho.iv-ridge-owner-mode-roster.v1"
        || !sha(&modes.query_sha256)
        || modes.query_sha256 != digest(&q)
        || modes.calibration_sha256 != digest(&cfile)
        || cal.model_sha256 != digest(&m)
        || modes.policy_id != cal.policy_id
        || serde_json::to_vec(&issued)? != sealed
        || !(1..=2048).contains(&modes.rows.len())
        || modes
            .rows
            .iter()
            .any(|x| !valid_id(&x.owner) || x.mode.as_ref().map_or(false, |v| !valid_id(v)))
    {
        return Err("mode roster, fitted model, query, or canonical calibration mismatch".into());
    }
    let (cpoint, crows, n) = replay_for_mode(&m, &cq)?;
    let (point, rows, _) = replay_for_mode(&m, &q)?;
    let spec = |p: &Value| {
        p["spec"]["protocol_id"].as_str() == Some(&cal.protocol_id)
            && p["spec"]["fixture_id"].as_str() == Some(&cal.fixture_id)
            && p["spec"]["signal_unit"] == "A"
            && p["spec"]["grid"] == json!(cal.grid)
    };
    let mut seen = cal
        .training_owners
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if n != cal.training_owners.len()
        || !spec(&cpoint)
        || !spec(&point)
        || crows.len() != cal.rows.len()
        || rows.len() != modes.rows.len()
    {
        return Err(
            "prediction scope or whole-owner roster differs from locked calibration".into(),
        );
    }
    for r in &cal.rows {
        let &(registered, issue, sweep) = crows
            .get(&r.owner)
            .ok_or("calibration source query owner missing")?;
        let p = get(&cpoint, &r.owner)?;
        let rendered: Option<Vec<f64>> = serde_json::from_value(p["curve_a"].clone())?;
        if !seen.insert(&r.owner)
            || cal.registered_tick > registered
            || cal.fit_frozen_tick >= issue
            || issue != r.issued_tick
            || r.mode_ready_tick >= issue
            || sweep != r.sweep_start_tick
            || sweep >= r.revealed_tick
            || rendered.as_deref() != Some(r.predicted_a.as_slice())
        {
            return Err("calibration prediction not reproduced by this row-free artifact before its outcome".into());
        }
    }
    let mut results = Vec::new();
    for m in &modes.rows {
        let &(_, issue, sweep) = rows
            .get(&m.owner)
            .ok_or("unregistered prediction-mode row")?;
        if !seen.insert(&m.owner) {
            return Err("duplicate, train, or calibration owner in future prediction".into());
        }
        let p = get(&point, &m.owner)?;
        let pred: Option<Vec<f64>> = serde_json::from_value(p["curve_a"].clone())?;
        let registered_mode = m
            .mode
            .as_ref()
            .and_then(|s| cal.modes.iter().find(|x| *x == s));
        let ready = matches!(m.mode_ready_tick,Some(t) if cal.registered_tick<=t && t<issue);
        let gate = if issued["status"] != "calibrated" || !modes.same_registered_policy_qualified {
            "hold_calibration_or_policy"
        } else if cal.ready_tick >= issue || !(issue < sweep) || pred.is_none() {
            "hold_prediction_chronology_or_features"
        } else if !m.assigned_before_outcome_qualified || !ready || m.mode.is_none() {
            "hold_unqualified_issue_time_mode"
        } else {
            "checked"
        };
        let mut out = json!({"owner":m.owner,"mode":m.mode,"issue_tick":issue,"sweep_start_tick":sweep,
            "status":gate,"curve_a":null,"conditional":null,"pooled":null});
        if gate == "checked" {
            let conditional = registered_mode.and_then(|s| issued["modes"].get(s));
            let pooled = &issued["pooled"];
            let center = pred.as_deref().ok_or("checked center missing")?;
            let make = |r: Option<&Value>| -> Result<Value> {
                if let Some(r) = r {
                    let radius: Option<Exact> = serde_json::from_value(r["radius_cf"].clone())?;
                    let band = radius
                        .as_ref()
                        .map(|v| core::bands(center, &cal.scales_a, v))
                        .transpose()?;
                    Ok(
                        json!({"status":r["status"],"calibration_owners":r["calibration_owners"],"order_rank":r["order_rank"],"radius_cf":radius,"bands_a_cf":band}),
                    )
                } else {
                    Ok(
                        json!({"status":"hold_unseen_mode_label","calibration_owners":0,"order_rank":null,"radius_cf":null,"bands_a_cf":null}),
                    )
                }
            };
            out["curve_a"] = json!(center);
            out["conditional"] = make(conditional)?;
            out["pooled"] = make(Some(pooled))?;
            out["status"] = json!("issued_or_explicit_rank_hold");
        }
        results.push(out);
    }
    Ok(
        json!({"schema":"clotho.iv-ridge-owner-mode-band-issued.v1","model_sha256":digest(&m),"calibration_sha256":digest(&cfile),
       "calibration_result_sha256":digest(&sealed),"calibration_query_sha256":digest(&cq),"query_sha256":digest(&q),
       "mode_roster_sha256":digest(&mq),"protocol_id":cal.protocol_id,"fixture_id":cal.fixture_id,"policy_id":cal.policy_id,
       "grid":cal.grid,"scales_a":cal.scales_a,"required_repeats_per_owner":cal.required_repeats_per_owner,"registered_tick":cal.registered_tick,
       "signal_unit":"A","conditional_estimand":"same_registered_policy_owner_exchangeability_within_known_mode",
       "pooled_estimand":"marginal_pooled_comparator_not_a_mode_specific_fallback","rows":results}),
    )
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--artifact"
                | "--input"
                | "--modes"
                | "--calibration"
                | "--cal-issued"
                | "--cal-query"
                | "--out"
        )
    }) {
        return Err("unsupported mode prediction option".into());
    }
    publish(
        Path::new(required(o, "--out")?),
        &serde_json::to_vec(&predict_release(o)?)?,
    )
}
