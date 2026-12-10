//! Target-free, conditional next-report prediction with registered signed error bounds.
use super::{
    create_file, iv_square_transfer_command::valid_id,
    iv_three_point_curvature_command::read_query_bytes, required, Result,
};
use clotho_core::iv_fifth_c2::{
    errors::{forecast, Outcome},
    model_hold, timing_hold, Fraction, Timing,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    trace_id: String,
    clock_id: String,
    signal_unit: String,
    same_trace_qualified: bool,
    clock_qualified: bool,
    design_qualified: bool,
    signed_error_box_qualified: bool,
    registered_s: Option<Fraction>,
    acquired_s: Option<[Fraction; 4]>,
    received_s: Option<[Fraction; 4]>,
    issue_s: Option<Fraction>,
    target_s: Option<Fraction>,
    pole_ratio: Option<Fraction>,
    curvature_cap: Option<Fraction>,
    report_error_bounds: Option<Value>,
    prefix_reports: Option<Value>,
}
fn evaluate(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-fifth-c2-errors-prefix.v1"
        || !valid_id(&q.trace_id)
        || !valid_id(&q.clock_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("invalid fifth-point prefix header".into());
    }
    let make = |status: &str, certificate: Value| {
        json!({"schema":"clotho.iv-fifth-c2-errors-forecast.v1","trace_id":q.trace_id,
        "clock_id":q.clock_id,"signal_unit":q.signal_unit,"target_s":q.target_s,"status":status,"certificate":certificate})
    };
    if !(q.same_trace_qualified
        && q.clock_qualified
        && q.design_qualified
        && q.signed_error_box_qualified)
    {
        return Ok(make("hold_unqualified", Value::Null));
    }
    let (Some(registered_s),Some(acquired_s),Some(received_s),Some(issue_s),Some(target_s))=
        (q.registered_s,q.acquired_s,q.received_s,q.issue_s,q.target_s) else {return Ok(make("hold_missing_clock",Value::Null));};
    let d = Timing {
        registered_s,
        acquired_s,
        received_s,
        issue_s,
        target_s,
    };
    if let Some(why) = timing_hold(&d)? {
        return Ok(make(why, Value::Null));
    }
    let (Some(r),Some(m),Some(y),Some(e))=(q.pole_ratio,q.curvature_cap,q.prefix_reports,q.report_error_bounds) else{return Ok(make("hold_missing_inputs",Value::Null));};
    if let Some(why) = model_hold(r, m)? {
        return Ok(make(why, Value::Null));
    }
    match forecast(
        &d,
        r,
        m,
        serde_json::from_value(y)?,
        serde_json::from_value(e)?,
    )? {
        Outcome::Hold(why) => Ok(make(why, Value::Null)),
        Outcome::Issued(a) => Ok(make(
            "conditional_fifth_report_forecast",
            json!({
                "lower_endpoint_cf":a.lower_endpoint_cf,"upper_endpoint_cf":a.upper_endpoint_cf,
                "lower_dual_compact_cf":a.lower_dual_compact_cf,"upper_dual_compact_cf":a.upper_dual_compact_cf,
                "relaxed_lower_endpoint_cf":a.relaxed_lower_endpoint_cf,"relaxed_upper_endpoint_cf":a.relaxed_upper_endpoint_cf,
                "relaxed_lower_dual_compact_cf":a.relaxed_lower_dual_compact_cf,"relaxed_upper_dual_compact_cf":a.relaxed_upper_dual_compact_cf,
                "endpoints_attained":a.endpoints_attained,
            }),
        )),
    }
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected fifth-point forecast option".into());
    }
    let q = serde_json::from_slice(&read_query_bytes(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&evaluate(q)?)?,
    )
}
