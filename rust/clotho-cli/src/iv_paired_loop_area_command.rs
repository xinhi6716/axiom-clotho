//! Strict, prospective wire contract. Do not decode contrast payloads before
//! the independent qualification and receipt clocks pass.
use super::{
    iv_square_transfer_command::valid_id, iv_three_point_curvature_command::read_bounded_bytes,
    required, ridge_inference::publish, Result,
};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_paired_loop_area::{clocks, predict, Knot, Outcome, Prefix, Registration},
};
use serde::{de::IgnoredAny, Deserialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<Q, B> {
    schema: String,
    case_id: String,
    owner_id: String,
    history_ids: [String; 2],
    qualified: Option<bool>,
    current_unit: Option<String>,
    registration_tick: Option<i64>,
    issue_tick: Option<i64>,
    amplitude: Option<B>,
    drift_per_tick: Option<B>,
    #[serde(default)]
    future_shift_ticks: [i64; 2],
    knots: Vec<Grid<Q, B>>,
    prefix: Vec<Read<Q>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grid<Q, B> {
    voltage: Option<Q>,
    template: Option<Q>,
    first_tick: Option<i64>,
    second_tick: Option<i64>,
    error: Option<B>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read<Q> {
    received_tick: Option<i64>,
    reported_difference: Option<Q>,
}
fn known(id: &str) -> bool {
    valid_id(id)
        && !matches!(
            id.to_ascii_lowercase().as_str(),
            "?" | "na" | "n/a" | "unknown" | "unverified" | "none" | "missing"
        )
}
fn issue(bytes: &[u8]) -> Result<Value> {
    let g: Packet<IgnoredAny, IgnoredAny> = serde_json::from_slice(bytes)?;
    if g.schema != "clotho.iv-paired-loop-area-query.v1" || !valid_id(&g.case_id) {
        return Err("wrong schema or case identifier".into());
    }
    let unit = g.current_unit.as_deref().unwrap_or("A");
    if !matches!(unit, "A" | "mA" | "uA" | "nA" | "pA") {
        return Err("expected current_unit A, mA, uA, nA, or pA".into());
    }
    let mut out = json!({"schema":"clotho.iv-paired-loop-area-forecast.v1","case_id":g.case_id,
        "owner_id":g.owner_id,"history_ids":g.history_ids,"query_sha256":format!("{:x}",Sha256::digest(bytes)),
        "status":"hold","current_unit":unit,"area_unit":format!("{unit} V"),"time_unit":"registered_tick"});
    let hold = |mut x: Value, why: &str| {
        x["reason"] = json!(why);
        Ok(x)
    };
    if g.qualified != Some(true) {
        return hold(out, "unqualified_common_fixture_clock_grid_or_model");
    }
    if !known(&g.owner_id)
        || g.history_ids.iter().any(|id| !known(id))
        || g.history_ids[0] == g.history_ids[1]
    {
        return hold(out, "distinct_histories_and_known_owner_required");
    }
    let (registration_tick, issue_tick) = match (g.registration_tick, g.issue_tick) {
        (Some(a), Some(b)) => (a, b),
        _ => return hold(out, "missing_registration_or_issue_clock"),
    };
    let times: Option<Vec<_>> = g
        .knots
        .iter()
        .map(|x| Some((x.first_tick?, x.second_tick?)))
        .collect();
    let receipts: Option<Vec<_>> = g.prefix.iter().map(|x| x.received_tick).collect();
    let (times, receipts) = match (times, receipts) {
        (Some(a), Some(b)) => (a, b),
        _ => return hold(out, "missing_acquisition_or_receipt_clock"),
    };
    let dummy = [[0, 1]; 2];
    let mut r = Registration {
        amplitude: dummy,
        drift_per_tick: dummy,
        registration_tick,
        issue_tick,
        future_shift_ticks: g.future_shift_ticks,
    };
    if let Some(why) = clocks(&times, &receipts, &r)? {
        return hold(out, why);
    }
    if g.knots
        .iter()
        .any(|x| x.voltage.is_none() || x.template.is_none() || x.error.is_none())
        || g.prefix.iter().any(|x| x.reported_difference.is_none())
        || g.amplitude.is_none()
        || g.drift_per_tick.is_none()
    {
        return hold(out, "missing_preregistered_model_or_received_report");
    }
    let p: Packet<Fraction, Band> = serde_json::from_slice(bytes)?;
    r.amplitude = p.amplitude.unwrap();
    r.drift_per_tick = p.drift_per_tick.unwrap();
    let ks: Vec<_> = p
        .knots
        .into_iter()
        .map(|x| Knot {
            voltage: x.voltage.unwrap(),
            template: x.template.unwrap(),
            error: x.error.unwrap(),
            first_tick: x.first_tick.unwrap(),
            second_tick: x.second_tick.unwrap(),
        })
        .collect();
    let ps: Vec<_> = p
        .prefix
        .into_iter()
        .map(|x| Prefix {
            received_tick: x.received_tick.unwrap(),
            reported_difference: x.reported_difference.unwrap(),
        })
        .collect();
    match predict(&r, &ks, &ps)? {
        Outcome::Hold(why) => return hold(out, why),
        Outcome::IncompatiblePrefix => out["status"] = json!("incompatible_prefix"),
        Outcome::Predicted(f) => {
            out["status"] = json!("predicted");
            out["weights_cf"] = json!(f.weights_cf);
            out["knot_reports_cf"] = json!(f.knot_reports_cf);
            out["report_area_cf"] = json!(f.report_area_cf);
            out["clean_area_cf"] = json!(f.clean_area_cf);
            out["independent_clock_area_cf"] = json!(f.independent_clock_area_cf);
            out["independent_knots_area_cf"] = json!(f.independent_knots_area_cf);
            out["endpoint_witnesses"]=json!(f.endpoint_witnesses.iter().map(|w|json!({
                "amplitude_cf":w.amplitude_cf,"drift_per_tick_cf":w.drift_per_tick_cf,
                "future_shift_tick":w.future_shift_tick,"errors_cf":w.errors_cf,"curve_cf":w.curve_cf,
                "area_cf":w.area_cf})).collect::<Vec<_>>());
        }
    }
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("expected --input and --out only".into());
    }
    let out = Path::new(required(opts, "--out")?);
    let bytes = read_bounded_bytes(Path::new(required(opts, "--input")?))?;
    publish(out, &serde_json::to_vec_pretty(&issue(&bytes)?)?)?;
    Ok(())
}
