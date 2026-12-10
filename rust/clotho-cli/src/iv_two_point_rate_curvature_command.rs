//! Extrapolate a registered exact point with two coupled differential bounds.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_two_point_curvature::TwoPointClock,
    iv_two_point_rate_curvature::forecast_two_point_rate_curvature,
};
use serde::Deserialize;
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
    rate_cap: Option<Value>,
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
}
fn number(value: Option<Value>) -> Result<Option<f64>> {
    Ok(value.map(serde_json::from_value).transpose()?)
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-two-point-rate-curvature-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("Expected joint rate-curvature schema, valid case ID and A or V".into());
    }
    let [p0, p1] = q.points;
    let clock = TwoPointClock {
        event_at_s: [p0.event_at_s, p1.event_at_s],
        available_at_s: [p0.available_at_s, p1.available_at_s],
        issue_at_s: q.issue_at_s,
        target_at_s: q.target_at_s,
        bounds_available_at_s: q.bounds_available_at_s,
        independent_bounds_qualified: q.independent_bounds_qualified,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
    };
    let out = if clock.hold_reason()?.is_none() {
        forecast_two_point_rate_curvature(
            &clock,
            number(q.rate_cap)?,
            number(q.curvature_cap)?,
            [number(p0.reading)?, number(p1.reading)?],
        )?
    } else {
        forecast_two_point_rate_curvature(&clock, None, None, [None; 2])?
    };
    Ok(json!({
        "schema": "clotho.iv-two-point-rate-curvature-issued.v1",
        "case_id": q.case_id,
        "signal_unit": q.signal_unit,
        "issue_at_s": q.issue_at_s,
        "target_at_s": q.target_at_s,
        "status": out.status,
        "support_cf": out.support_cf,
        "endpoints_attained": out.endpoints_attained,
        "width_cf": out.width_cf,
        "limiting_recent_velocity_cf": out.limiting_recent_velocity_cf,
        "rate_only_hull_cf": out.rate_only_hull_cf,
        "curvature_only_hull_cf": out.curvature_only_hull_cf,
        "separate_intersection_hull_cf": out.separate_intersection_hull_cf,
        "separate_intersection_width_cf": out.separate_intersection_width_cf,
        "strict_hull_gain": out.strict_hull_gain,
        "scope": "One undisturbed C2 trace from the earlier event to the target. Requires two actually received exact latent point values and independent prequalified hard bounds on absolute first and second time derivatives in the named unit/s and unit/s^2. False endpoint flags are strict. Separate hulls are closed comparators. Exact fields use [negative,[binary continued-fraction terms]]. No empirical prediction accuracy or calibrated coverage is implied."
    }))
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unexpected two-point joint rate-curvature option".into());
    }
    let query = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    let encoded = serde_json::to_vec(&issue(query)?)?;
    create_file(Path::new(required(opts, "--out")?), &encoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value {
        json!({"schema":"clotho.iv-two-point-rate-curvature-query.v1","case_id":"r1","signal_unit":"A",
            "issue_at_s":0.,"target_at_s":1.,"rate_cap":1.,"curvature_cap":1.,
            "bounds_available_at_s":-2.,"independent_bounds_qualified":true,"qualified_clock":true,
            "ordered_ties":true,
            "points":[{"event_at_s":-1.,"available_at_s":-0.5,"reading":0.},
                {"event_at_s":0.,"available_at_s":0.,"reading":0.}]})
    }
    fn go(value: Value) -> Result<Value> {
        issue(serde_json::from_value(value)?)
    }
    #[test]
    fn timing_and_qualification_do_not_parse_or_echo_unavailable_payloads() {
        assert_eq!(
            go(fixture()).unwrap()["endpoints_attained"],
            json!([false, false])
        );
        for (field, value, status) in [
            ("qualified_clock", json!(false), "unqualified_clock"),
            (
                "independent_bounds_qualified",
                json!(false),
                "unqualified_bounds",
            ),
            ("ordered_ties", json!(false), "point_not_available_at_issue"),
            (
                "bounds_available_at_s",
                Value::Null,
                "bounds_not_available_at_issue",
            ),
            ("target_at_s", json!(0.), "not_strictly_before_target"),
        ] {
            let mut query = fixture();
            query[field] = value;
            let reference = go(query.clone()).unwrap();
            assert_eq!(reference["status"], status);
            query["points"][1]["reading"] = json!({"private_payload":123456});
            query["rate_cap"] = json!(["not admissible"]);
            query["curvature_cap"] = json!("opaque");
            assert_eq!(go(query).unwrap(), reference);
            assert!(reference["support_cf"].is_null());
            assert!(reference["limiting_recent_velocity_cf"].is_null());
            assert!(reference["separate_intersection_hull_cf"].is_null());
        }
        let mut query = fixture();
        query["points"][1]["available_at_s"] = json!(0.25);
        assert_eq!(go(query).unwrap()["status"], "point_not_available_at_issue");
    }
    #[test]
    fn rejects_noise_fields_or_future_values_without_substituting_exactness() {
        let mut query = fixture();
        query["target_reading"] = json!(0.);
        assert!(go(query).is_err());
        let mut query = fixture();
        query["points"][0]["error"] = json!([0., 0.]);
        assert!(go(query).is_err());
        let mut query = fixture();
        query["points"][0]["reading"] = Value::Null;
        assert_eq!(go(query).unwrap()["status"], "missing_point_reading");
        let mut query = fixture();
        query["curvature_cap"] = Value::Null;
        assert_eq!(go(query.clone()).unwrap()["status"], "missing_hard_bounds");
        query["curvature_cap"] = json!(-1.);
        assert!(go(query).is_err());
    }
}
