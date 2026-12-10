//! Strict transport for linked calibration plus independent bounded report residuals.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_two_point_curvature::TwoPointClock,
    iv_two_point_rate_linked::residual::{
        forecast_two_point_rate_linked_residual, LinkedResidualForecast,
    },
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
    residual: Option<Value>,
}
fn parse<T: DeserializeOwned>(value: Option<Value>) -> Result<Option<T>> {
    Ok(value.map(serde_json::from_value).transpose()?)
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-two-point-rate-linked-residual-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err(
            "Expected two-point rate-linked-residual schema, valid case ID and A or V".into(),
        );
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
        forecast_two_point_rate_linked_residual(
            &clock,
            parse(q.rate_cap)?,
            parse(q.curvature_cap)?,
            [parse(a.reading)?, parse(b.reading)?],
            [parse(a.error_affine)?, parse(b.error_affine)?],
            [parse(a.residual)?, parse(b.residual)?],
            parse(q.calibration)?,
        )?
    } else {
        forecast_two_point_rate_linked_residual(
            &clock, None, None, [None; 2], [None; 2], [None; 2], None,
        )?
    };
    let mut out = json!({
        "schema":"clotho.iv-two-point-rate-linked-residual-issued.v1","case_id":q.case_id,"signal_unit":q.signal_unit,
        "issue_at_s":q.issue_at_s,"target_at_s":q.target_at_s,"status":"issued",
        "support_cf":null,"endpoints_attained":null,"width_cf":null,"feasible_calibration_cf":null,
        "optimizing_prefixes_cf":null,"cartesian_hull_cf":null,"cartesian_endpoints_attained":null,
        "optimizing_calibration_bands_cf":null,"calibration_witnesses_cf":null,
        "common_calibration_relaxed_hull_cf":null,"vertex_only_hull_cf":null,"vertex_undercoverage":null,
        "scope":"Latent future point of one undisturbed C2 trace. Past report-minus-truth errors use one prequalified affine calibration parameter plus two independent bounded signed residuals. Independent hard rate and curvature caps; no observed target. False attainment excludes that endpoint. Values are exact signed binary continued fractions. The vertex-only hull is an intentionally restricted diagnostic, not a valid full forecast."
    });
    match p {
        LinkedResidualForecast::Hold(why) => out["status"] = json!(why),
        LinkedResidualForecast::Issued(p) => {
            out["optimizing_prefixes_cf"] = json!(p.optimizing_prefixes_cf);
            out["cartesian_hull_cf"] = json!(p.cartesian_hull_cf);
            out["cartesian_endpoints_attained"] = json!(p.cartesian_endpoints_attained);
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
        return Err("Unexpected two-point rate-linked-residual option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&issue(q)?)?,
    )
}
