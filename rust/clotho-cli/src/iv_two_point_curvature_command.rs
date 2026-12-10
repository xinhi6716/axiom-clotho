//! Issue a true future point forecast from two actual readings and a separately
//! qualified hard curvature bound. The interface takes no target label and
//! never echoes a late reading or an unqualified bound, even as a digest.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_two_point_curvature::{forecast_two_point_curvature, TwoPointClock};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    signal_unit: String,
    issue_at_s: f64,
    target_at_s: f64,
    // Leave payloads uninterpreted until the admissibility of all required
    // inputs has been established using their availability metadata alone.
    curvature_cap: Option<Value>,
    bounds_available_at_s: Option<f64>,
    independent_bounds_qualified: bool,
    qualified_clock: bool,
    ordered_ties: bool,
    points: [Point; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    event_at_s: f64,
    available_at_s: Option<f64>,
    reading: Option<Value>,
    error: Option<Value>,
}
fn parse<T: DeserializeOwned>(value: Option<Value>) -> Result<Option<T>> {
    Ok(value.map(serde_json::from_value).transpose()?)
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-two-point-curvature-query.v1"
        || !valid_id(&q.case_id)
        || (q.signal_unit != "A" && q.signal_unit != "V")
    {
        return Err("Expected two-point curvature schema, valid case ID and A or V".into());
    }
    let [p0, p1] = q.points;
    let clk = TwoPointClock {
        event_at_s: [p0.event_at_s, p1.event_at_s],
        available_at_s: [p0.available_at_s, p1.available_at_s],
        issue_at_s: q.issue_at_s,
        target_at_s: q.target_at_s,
        bounds_available_at_s: q.bounds_available_at_s,
        independent_bounds_qualified: q.independent_bounds_qualified,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
    };
    let p = if clk.hold_reason()?.is_none() {
        forecast_two_point_curvature(
            &clk,
            parse(q.curvature_cap)?,
            [parse(p0.reading)?, parse(p1.reading)?],
            [parse(p0.error)?, parse(p1.error)?],
        )?
    } else {
        forecast_two_point_curvature(&clk, None, [None; 2], [None; 2])?
    };
    Ok(
        json!({"schema":"clotho.iv-two-point-curvature-issued.v1","case_id":q.case_id,"signal_unit":q.signal_unit,
        "issue_at_s":q.issue_at_s,"target_at_s":q.target_at_s,
        "witness_origin_at_s":p.support_cf.as_ref().map(|_|clk.event_at_s[1]),"status":p.status,
        "support_cf":p.support_cf,"width_cf":p.width_cf,"report_extrapolation_cf":p.report_extrapolation_cf,
        "curvature_halfwidth_cf":p.curvature_halfwidth_cf,"witnesses_cf":p.witnesses_cf,
        "scope":"Latent point, in the named unit. Conditional on two attained undisturbed point readings of one registered C2 trace, a common clock, independent prequalified hard curvature cap (unit/s^2), and Cartesian signed errors (reading minus true). Not a device measurement or a calibrated probabilistic interval. Lower/upper witnesses give [earlier true,latest true,slope at latest event,constant curvature]. Exact fields are [negative,[binary continued-fraction terms]]."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unexpected two-point curvature option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    let result = serde_json::to_vec(&issue(q)?)?;
    create_file(Path::new(required(opts, "--out")?), &result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q() -> Value {
        json!({"schema":"clotho.iv-two-point-curvature-query.v1","case_id":"read1","signal_unit":"A",
            "issue_at_s":0.0,"target_at_s":0.25,"curvature_cap":1.0,"bounds_available_at_s":-2.,
            "independent_bounds_qualified":true,"qualified_clock":true,"ordered_ties":true,
            "points":[{"event_at_s":-0.5,"available_at_s":-0.5,"reading":1.,"error":[-0.0625,0.0625]},
            {"event_at_s":0.,"available_at_s":0.,"reading":1.,"error":[-0.0625,0.0625]}]})
    }
    fn go(v: Value) -> Result<Value> {
        issue(serde_json::from_value(v)?)
    }
    #[test]
    fn forecast_is_strictly_as_of_and_no_future_outcome_accepted() {
        let mut v = q();
        assert_eq!(go(v.clone()).unwrap()["status"], "issued");
        for field in ["target_reading", "process_result", "right_endpoint"] {
            let mut bad = v.clone();
            bad[field] = json!(1234);
            assert!(go(bad).is_err());
        }
        v["points"][1]["available_at_s"] = json!(0.1);
        let first = go(v.clone()).unwrap();
        assert_eq!(first["status"], "point_not_available_at_issue");
        v["points"][1]["reading"] = json!({"do_not_parse":12345});
        v["points"][1]["error"] = json!("unavailable");
        v["curvature_cap"] = json!(["unqualified numeric payload"]);
        assert_eq!(first, go(v).unwrap());
        assert!(first["witnesses_cf"].is_null());
        assert!(first["witness_origin_at_s"].is_null());
    }
    #[test]
    fn same_metadata_does_not_substitute_for_readings_or_independent_bound() {
        let mut v = q();
        v["points"][1]["reading"] = Value::Null;
        assert_eq!(go(v.clone()).unwrap()["status"], "missing_point_reading");
        v["qualified_clock"] = json!(false);
        assert_eq!(go(v).unwrap()["status"], "unqualified_clock");
        let mut v = q();
        v["curvature_cap"] = Value::Null;
        assert_eq!(go(v).unwrap()["status"], "missing_hard_bounds");
    }
}
