//! Strict prospective transport for a shared affine error calibration.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_two_point_curvature::TwoPointClock,
    iv_two_point_rate_linked::{forecast_two_point_rate_linked, RateLinkedForecast},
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
    calibration: Option<Value>,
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
    error_affine: Option<Value>,
}
fn parse<T: DeserializeOwned>(value: Option<Value>) -> Result<Option<T>> {
    Ok(value.map(serde_json::from_value).transpose()?)
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-two-point-rate-linked-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("Expected two-point rate-linked schema, valid case ID and A or V".into());
    }
    let [a, b] = q.points;
    let clock = TwoPointClock {
        event_at_s: [a.event_at_s, b.event_at_s],
        available_at_s: [a.available_at_s, b.available_at_s],
        issue_at_s: q.issue_at_s,
        target_at_s: q.target_at_s,
        bounds_available_at_s: q.bounds_available_at_s,
        independent_bounds_qualified: q.independent_bounds_qualified,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
    };
    let p = if clock.hold_reason()?.is_none() {
        forecast_two_point_rate_linked(
            &clock,
            parse(q.rate_cap)?,
            parse(q.curvature_cap)?,
            [parse(a.reading)?, parse(b.reading)?],
            [parse(a.error_affine)?, parse(b.error_affine)?],
            parse(q.calibration)?,
        )?
    } else {
        forecast_two_point_rate_linked(&clock, None, None, [None; 2], [None; 2], None)?
    };
    let mut out = json!({
        "schema":"clotho.iv-two-point-rate-linked-issued.v1","case_id":q.case_id,"signal_unit":q.signal_unit,
        "issue_at_s":q.issue_at_s,"target_at_s":q.target_at_s,"status":"issued",
        "support_cf":null,"endpoints_attained":null,"width_cf":null,"feasible_calibration_cf":null,
        "optimizing_calibration_bands_cf":null,"calibration_witnesses_cf":null,
        "common_calibration_relaxed_hull_cf":null,"vertex_only_hull_cf":null,"vertex_undercoverage":null,
        "scope":"Latent future point of one undisturbed C2 trace. Past report-minus-truth errors use one prequalified affine calibration parameter. Independent hard rate and curvature caps; no observed target. False attainment excludes that endpoint. Values are exact signed binary continued fractions. The vertex-only hull is an intentionally restricted diagnostic, not a valid full forecast."
    });
    match p {
        RateLinkedForecast::Hold(why) => out["status"] = json!(why),
        RateLinkedForecast::Issued(p) => {
            out["support_cf"] = json!(p.support_cf);
            out["endpoints_attained"] = json!(p.endpoints_attained);
            out["width_cf"] = json!(p.width_cf);
            out["feasible_calibration_cf"] = json!(p.feasible_calibration_cf);
            out["optimizing_calibration_bands_cf"] = json!(p.optimizing_calibration_bands_cf);
            out["calibration_witnesses_cf"] = json!(p.calibration_witnesses_cf);
            out["common_calibration_relaxed_hull_cf"] = json!(p.common_calibration_relaxed_hull_cf);
            out["vertex_only_hull_cf"] = json!(p.vertex_only_hull_cf);
            out["vertex_undercoverage"] = json!(p.vertex_undercoverage);
        }
    }
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unexpected two-point rate-linked option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&issue(q)?)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn packet() -> Value {
        json!({"schema":"clotho.iv-two-point-rate-linked-query.v1","case_id":"shared",
            "signal_unit":"A","issue_at_s":0,"target_at_s":1,"rate_cap":1,"curvature_cap":1,
            "calibration":[-0.125,0.125],"bounds_available_at_s":-2,"independent_bounds_qualified":true,
            "qualified_clock":true,"ordered_ties":true,
            "points":[{"event_at_s":-1,"available_at_s":-1,"reading":0,"error_affine":[0,3]},
                      {"event_at_s":0,"available_at_s":0,"reading":0,"error_affine":[0,1]}]})
    }
    fn go(p: Value) -> Result<Value> {
        issue(serde_json::from_value(p)?)
    }
    #[test]
    fn hidden_target_or_unshared_relation_are_not_input_fields() {
        let p = go(packet()).unwrap();
        assert_eq!(p["endpoints_attained"], json!([false, false]));
        assert_eq!(p["vertex_undercoverage"], true);
        for unexpected in [
            "future_level",
            "target_reading",
            "target_error",
            "calibrations",
        ] {
            let mut q = packet();
            q[unexpected] = json!(0);
            assert!(go(q).is_err());
        }
        let mut q = packet();
        q["points"][0]["error"] = json!([-0.2, 0.2]);
        assert!(go(q).is_err());
        let mut q = packet();
        q["calibration"] = json!([0.2, -0.2]);
        assert!(go(q).is_err());
        let mut q = packet();
        q["points"][0]["error_affine"] = json!([1, 2, 3]);
        assert!(go(q).is_err());
    }
    #[test]
    fn late_and_unqualified_cases_do_not_inspect_even_malformed_payload() {
        for late in ["bound", "point", "clock"] {
            let mut q = packet();
            match late {
                "bound" => q["bounds_available_at_s"] = json!(1),
                "point" => q["points"][0]["available_at_s"] = Value::Null,
                "clock" => q["qualified_clock"] = json!(false),
                _ => unreachable!(),
            };
            let before = go(q.clone()).unwrap();
            q["calibration"] = json!("unchecked");
            q["rate_cap"] = json!({"opaque":true});
            q["curvature_cap"] = json!([-2]);
            q["points"][0]["reading"] = json!(["does not type check"]);
            q["points"][1]["error_affine"] = json!({"future":"irrelevant"});
            assert_eq!(go(q).unwrap(), before);
            assert!(before["support_cf"].is_null() && before["feasible_calibration_cf"].is_null());
        }
    }
}
