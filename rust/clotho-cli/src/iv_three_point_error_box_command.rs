//! Issue a latent point using three actual, pre-issue point reports, Cartesian
//! signed metrology errors and an independently qualified C² cap.
use super::{
    create_file,
    iv_square_transfer_command::valid_id,
    iv_three_point_curvature_command::{number, read_query_bytes},
    required, Result,
};
use clotho_core::{
    iv_three_point_curvature::ThreePointClock,
    iv_three_point_error_box::forecast_three_point_error_box,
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
    issue_at_s: Value,
    target_at_s: Value,
    curvature_cap: Option<Value>,
    bounds_available_at_s: Option<Value>,
    independent_bounds_qualified: bool,
    cartesian_errors_qualified: bool,
    qualified_clock: bool,
    ordered_ties: bool,
    points: [Point; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    event_at_s: Value,
    available_at_s: Option<Value>,
    reading: Option<Value>,
    error: Option<Value>,
}

fn optional(raw: Option<&Value>) -> Result<Option<f64>> {
    raw.map(number).transpose()
}
fn error_box(raw: Option<&Value>) -> Result<Option<[f64; 2]>> {
    match raw {
        None => Ok(None),
        Some(raw) => {
            let pair = raw
                .as_array()
                .filter(|a| a.len() == 2)
                .ok_or("A signed error must contain two finite numbers")?;
            Ok(Some([number(&pair[0])?, number(&pair[1])?]))
        }
    }
}

fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-three-point-error-box-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("Require three-point error-box schema, valid case ID, and A or V".into());
    }
    let [p0, p1, p2] = q.points;
    let clock = ThreePointClock {
        event_at_s: [
            number(&p0.event_at_s)?,
            number(&p1.event_at_s)?,
            number(&p2.event_at_s)?,
        ],
        available_at_s: [
            optional(p0.available_at_s.as_ref())?,
            optional(p1.available_at_s.as_ref())?,
            optional(p2.available_at_s.as_ref())?,
        ],
        issue_at_s: number(&q.issue_at_s)?,
        target_at_s: number(&q.target_at_s)?,
        bounds_available_at_s: optional(q.bounds_available_at_s.as_ref())?,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
        independent_bounds_qualified: q.independent_bounds_qualified,
    };
    // Availability/qualification checks consume only metadata. Malformed,
    // unavailable raw payloads are not parsed into numbers or echoed.
    let out = if clock.hold_reason()?.is_none() && q.cartesian_errors_qualified {
        forecast_three_point_error_box(
            &clock,
            true,
            optional(q.curvature_cap.as_ref())?,
            [
                optional(p0.reading.as_ref())?,
                optional(p1.reading.as_ref())?,
                optional(p2.reading.as_ref())?,
            ],
            [
                error_box(p0.error.as_ref())?,
                error_box(p1.error.as_ref())?,
                error_box(p2.error.as_ref())?,
            ],
        )?
    } else {
        forecast_three_point_error_box(
            &clock,
            q.cartesian_errors_qualified,
            None,
            [None; 3],
            [None; 3],
        )?
    };
    Ok(json!({
        "schema": "clotho.iv-three-point-error-box-issued.v1",
        "case_id": q.case_id, "signal_unit": q.signal_unit,
        "issue_at_s": clock.issue_at_s, "target_at_s": clock.target_at_s,
        "status": out.status,
        "support_cf": out.support_cf, "endpoints_attained": out.endpoints_attained,
        "width_cf": out.width_cf, "extremal_true_points_cf": out.extremal_true_points_cf,
        "all_pairs_intersection_cf": out.all_pairs_intersection_cf,
        "strict_width_gain_vs_all_pairs": out.strict_width_gain_vs_all_pairs,
        "strict_set_gain_vs_all_pairs": out.strict_set_gain_vs_all_pairs,
        "zero_in_support": out.zero_in_support,
        "scope": "Latent future point on one unchanged C2 trace, not a raw future reading. Requires three attained point reports, a common qualified clock, a prequalified hard curvature cap in signal units/s^2, and closed Cartesian signed error bounds (report minus latent). No aperture, coupled error, population coverage or hardware accuracy claim. True-points rows condition the lower and upper limits; they need not realize an open future endpoint. Pair controls use the same data and separate two-point paths. Exact numbers are signed binary continued fractions."
    }))
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unexpected three-point error-box option".into());
    }
    let q = serde_json::from_slice(&read_query_bytes(Path::new(required(opts, "--input")?))?)?;
    let out = serde_json::to_vec(&issue(q)?)?;
    create_file(Path::new(required(opts, "--out")?), &out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn base() -> Value {
        json!({"schema":"clotho.iv-three-point-error-box-query.v1","case_id":"demo","signal_unit":"A",
            "issue_at_s":0.0,"target_at_s":1.0,"curvature_cap":0.0,"bounds_available_at_s":-3.0,
            "independent_bounds_qualified":true,"cartesian_errors_qualified":true,
            "qualified_clock":true,"ordered_ties":true,
            "points":[{"event_at_s":-2.0,"available_at_s":-2.0,"reading":0.0,"error":[-1.0,1.0]},
                      {"event_at_s":-1.0,"available_at_s":-1.0,"reading":0.0,"error":[-1.0,1.0]},
                      {"event_at_s":0.0,"available_at_s":0.0,"reading":0.0,"error":[-1.0,1.0]}]})
    }
    fn go(v: Value) -> Result<Value> {
        issue(serde_json::from_slice(&serde_json::to_vec(&v)?)?)
    }
    #[test]
    fn availability_is_checked_before_numeric_interpretation_of_all_payloads() {
        for mode in 0..4 {
            let mut q = base();
            match mode {
                0 => q["points"][0]["available_at_s"] = json!(0.5),
                1 => q["cartesian_errors_qualified"] = json!(false),
                2 => q["bounds_available_at_s"] = json!(0.5),
                _ => q["ordered_ties"] = json!(false),
            }
            let original = go(q.clone()).unwrap();
            assert_ne!(original["status"], "issued");
            for key in [
                "support_cf",
                "endpoints_attained",
                "width_cf",
                "extremal_true_points_cf",
                "all_pairs_intersection_cf",
                "strict_width_gain_vs_all_pairs",
                "strict_set_gain_vs_all_pairs",
                "zero_in_support",
            ] {
                assert!(original[key].is_null());
            }
            q["curvature_cap"] = json!({"unseen":"cap"});
            for i in 0..3 {
                q["points"][i]["error"] = json!("unseen error");
                q["points"][i]["reading"] = json!({"unseen":"reading"});
            }
            assert_eq!(original, go(q).unwrap());
        }
    }
    fn go_wire(wire: &str) -> Result<Value> {
        let bytes =
            super::super::iv_three_point_curvature_command::canonical_query_bytes(wire.as_bytes())?;
        issue(serde_json::from_slice(&bytes)?)
    }

    #[test]
    fn hidden_extreme_exponents_are_opaque_but_visible_ones_reject() {
        for path in ["reading", "error", "curvature_cap"] {
            let mut v = base();
            if path == "curvature_cap" {
                v[path] = json!("REPLACE");
            } else if path == "error" {
                v["points"][1][path] = json!(["REPLACE", 1.0]);
            } else {
                v["points"][1][path] = json!("REPLACE");
            }
            for bad in ["1e-9999", "-1e9999"] {
                let visible = serde_json::to_string(&v)
                    .unwrap()
                    .replace("\"REPLACE\"", bad);
                assert!(go_wire(&visible).is_err());
                let mut late = v.clone();
                late["points"][0]["available_at_s"] = json!(0.5);
                let hidden = serde_json::to_string(&late)
                    .unwrap()
                    .replace("\"REPLACE\"", bad);
                let mut reference = base();
                reference["points"][0]["available_at_s"] = json!(0.5);
                assert_eq!(go_wire(&hidden).unwrap(), go(reference).unwrap());
            }
        }
    }
    #[test]
    fn typed_objects_cannot_masquerade_as_visible_numbers() {
        let mut q = base();
        q["points"][2]["reading"] = json!({"$serde_json::private::RawValue":"1.0"});
        assert!(go_wire(&serde_json::to_string(&q).unwrap()).is_err());
        q["points"][0]["available_at_s"] = json!(0.5);
        assert_eq!(
            go_wire(&serde_json::to_string(&q).unwrap()).unwrap()["status"],
            "point_not_available_at_issue"
        );
        q["points"][2]["reading"] = json!("REPLACE");
        let bad_wire = serde_json::to_string(&q)
            .unwrap()
            .replace("\"REPLACE\"", "01e9999");
        assert!(go_wire(&bad_wire).is_err());
    }

    #[test]
    fn strictly_frozen_schema_and_closed_sets_only() {
        let issued = go(base()).unwrap();
        assert_eq!(issued["status"], "issued");
        assert_eq!(issued["endpoints_attained"], json!([true, true]));
        assert_eq!(issued["strict_width_gain_vs_all_pairs"], false);
        assert_eq!(issued["zero_in_support"], true);
        let mut q = base();
        q["target_reading"] = json!(7);
        assert!(go(q).is_err());
        let mut q = base();
        q["points"][0]["physical_state"] = json!(2);
        assert!(go(q).is_err());
        let mut q = base();
        q["points"][2]["error"] = json!([1.0, -1.0]);
        assert!(go(q).is_err());
        let mut q = base();
        q["points"][2]["error"] = json!("late");
        assert!(go(q).is_err());
        let mut q = base();
        q["issue_at_s"] = json!(1.);
        assert_eq!(go(q).unwrap()["status"], "not_strictly_before_target");
    }
}
