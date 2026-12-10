//! Issue from two noisy reports without inspecting late payloads or taking a label.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_two_point_curvature::TwoPointClock, iv_two_point_rate_box::forecast_two_point_rate_box,
};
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
    error: Option<Value>,
}
fn parse<T: DeserializeOwned>(value: Option<Value>) -> Result<Option<T>> {
    Ok(value.map(serde_json::from_value).transpose()?)
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-two-point-rate-box-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("Expected two-point rate-box schema, valid case ID and A or V".into());
    }
    let [a, b] = q.points;
    let clock = TwoPointClock {
        event_at_s: [a.event_at_s, b.event_at_s],
        available_at_s: [a.available_at_s, b.available_at_s],
        issue_at_s: q.issue_at_s,
        target_at_s: q.target_at_s,
        bounds_available_at_s: q.bounds_available_at_s,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
        independent_bounds_qualified: q.independent_bounds_qualified,
    };
    let p = if clock.hold_reason()?.is_none() {
        forecast_two_point_rate_box(
            &clock,
            parse(q.rate_cap)?,
            parse(q.curvature_cap)?,
            [parse(a.reading)?, parse(b.reading)?],
            [parse(a.error)?, parse(b.error)?],
        )?
    } else {
        forecast_two_point_rate_box(&clock, None, None, [None; 2], [None; 2])?
    };
    Ok(json!({
        "schema":"clotho.iv-two-point-rate-box-issued.v1", "case_id":q.case_id,"signal_unit":q.signal_unit,
        "issue_at_s":q.issue_at_s,"target_at_s":q.target_at_s,"status":p.status,
        "support_cf":p.support_cf,"endpoints_attained":p.endpoints_attained,"width_cf":p.width_cf,
        "optimizing_prefixes_cf":p.optimizing_prefixes_cf,
        "rate_only_hull_cf":p.rate_only_hull_cf,"curvature_only_hull_cf":p.curvature_only_hull_cf,
        "separate_intersection_hull_cf":p.separate_intersection_hull_cf,
        "separate_intersection_width_cf":p.separate_intersection_width_cf,"strict_hull_gain":p.strict_hull_gain,
        "common_prefix_intersection_hull_cf":p.common_prefix_intersection_hull_cf,
        "common_prefix_intersection_width_cf":p.common_prefix_intersection_width_cf,
        "strict_common_prefix_gain":p.strict_common_prefix_gain,"strict_common_prefix_set_gain":p.strict_common_prefix_set_gain,
        "scope":"Latent future point of one undisturbed C2 trace; point reports with prequalified joint Cartesian signed errors (report minus truth) and independent hard first/second derivative caps. Optimizing prefixes are limits, not observed points. False attainment excludes an endpoint. Controls are closed. Exact [negative,[binary continued-fraction terms]]. Not an instrument coverage or accuracy claim."
    }))
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|key| key != "--input" && key != "--out") {
        return Err("Unexpected two-point rate-box option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    let bytes = serde_json::to_vec(&issue(q)?)?;
    create_file(Path::new(required(opts, "--out")?), &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn query() -> Value {
        json!({"schema":"clotho.iv-two-point-rate-box-query.v1","case_id":"boxed1","signal_unit":"A",
            "issue_at_s":0,"target_at_s":1,"rate_cap":1,"curvature_cap":1,
            "bounds_available_at_s":-2,"independent_bounds_qualified":true,"qualified_clock":true,"ordered_ties":true,
            "points":[{"event_at_s":-1,"available_at_s":-0.5,"reading":0,"error":[-0.125,0.125]},
            {"event_at_s":0,"available_at_s":0,"reading":0,"error":[-0.125,0.125]}]})
    }
    fn go(q: Value) -> Result<Value> {
        issue(serde_json::from_value(q)?)
    }
    #[test]
    fn late_payload_mutation_does_not_parse_or_echo_boxes_readings_or_caps() {
        let issued = go(query()).unwrap();
        assert_eq!(issued["endpoints_attained"], json!([false, false]));
        assert_eq!(issued["strict_common_prefix_gain"], json!(true));
        for why in [
            "late_point",
            "late_bounds",
            "unqualified",
            "unqualified_clock",
            "target",
            "ties",
        ] {
            let mut v = query();
            match why {
                "late_point" => v["points"][1]["available_at_s"] = json!(0.5),
                "late_bounds" => v["bounds_available_at_s"] = Value::Null,
                "unqualified" => v["independent_bounds_qualified"] = json!(false),
                "unqualified_clock" => v["qualified_clock"] = json!(false),
                "target" => v["target_at_s"] = json!(0),
                "ties" => v["ordered_ties"] = json!(false),
                _ => unreachable!(),
            }
            let clean = go(v.clone()).unwrap();
            for p in v["points"].as_array_mut().unwrap() {
                p["reading"] = json!({"future_secret":-273.8});
                p["error"] = json!("not an interval");
            }
            v["rate_cap"] = json!({"hidden":4});
            v["curvature_cap"] = json!([99]);
            let opaque = go(v).unwrap();
            assert_eq!(opaque, clean);
            for f in [
                "support_cf",
                "endpoints_attained",
                "width_cf",
                "optimizing_prefixes_cf",
                "rate_only_hull_cf",
                "curvature_only_hull_cf",
                "separate_intersection_hull_cf",
                "common_prefix_intersection_hull_cf",
                "strict_common_prefix_set_gain",
            ] {
                assert!(opaque[f].is_null());
            }
        }
    }
    #[test]
    fn no_target_fields_no_default_to_exact_and_no_wrong_joint_set() {
        for name in ["target_reading", "future_label", "shared_error"] {
            let mut bad = query();
            bad[name] = json!(0.);
            assert!(go(bad).is_err());
        }
        let mut v = query();
        v["points"][0]["error"] = Value::Null;
        assert_eq!(go(v).unwrap()["status"], "missing_point_error");
        let mut v = query();
        v["points"][1]["reading"] = Value::Null;
        assert_eq!(go(v).unwrap()["status"], "missing_point_reading");
        let mut v = query();
        v["points"][0]["error"] = json!([-2, 0, 2]);
        assert!(go(v).is_err());
        let mut v = query();
        v["points"][0]["error"] = json!([2, -2]);
        assert!(go(v).is_err());
        let mut v = query();
        v["schema"] = json!("clotho.iv-two-point-rate-curvature-query.v1");
        assert!(go(v).is_err());
    }
}
