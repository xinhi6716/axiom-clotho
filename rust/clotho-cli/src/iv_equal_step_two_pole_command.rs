//! Five attained points, two independently fixed fixture decay ratios.
use super::{create_file, iv_three_point_curvature_command::read_query_bytes, required, Result};
use clotho_core::iv_equal_step_two_pole::{audit, Design};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const SCHEMA: &str = "clotho.iv-equal-step-two-pole-query.v1";
const AUDITED: &str = "clotho.iv-equal-step-two-pole-audit.v1";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    same_path_qualified: bool,
    grid_and_rates_qualified: bool,
    independent_calibration_qualified: bool,
    hard_bounds_qualified: bool,
    sample_ticks: Option<Value>,
    step_s: Option<Value>,
    pole_ratios: Option<Value>,
    curvature_cap: Option<Value>,
    reports: Option<Value>,
    signed_errors: Option<Value>,
}

fn hold(status: &str) -> Value {
    json!({"schema": AUDITED, "status": status, "certificate": null})
}

fn evaluate(q: Query) -> Result<Value> {
    if q.schema != SCHEMA {
        return Err("expected v1 equal-step two-pole query".into());
    }
    if !(q.same_path_qualified
        && q.grid_and_rates_qualified
        && q.independent_calibration_qualified
        && q.hard_bounds_qualified)
    {
        return Ok(hold("hold_unqualified"));
    }
    let (Some(t), Some(h), Some(r), Some(m), Some(y), Some(e)) =
        (q.sample_ticks, q.step_s, q.pole_ratios, q.curvature_cap, q.reports, q.signed_errors)
    else {
        return Ok(hold("hold_missing_inputs"));
    };
    let c = audit(
        &Design {
            sample_ticks: serde_json::from_value(t)?,
            step_s: serde_json::from_value(h)?,
            pole_ratios: serde_json::from_value(r)?,
            curvature_cap: serde_json::from_value(m)?,
        },
        serde_json::from_value(y)?,
        serde_json::from_value(e)?,
    )?;
    let status = if c.compatible {
        "two_fixed_poles_compatible"
    } else {
        "two_fixed_poles_excluded"
    };
    Ok(json!({"schema": AUDITED, "status": status, "certificate": {
        "weights_cf":c.weights_cf, "curvature_radius_cf":c.curvature_radius_cf,
        "independent_radius_cf":c.independent_radius_cf,
        "observed_contrast_cf":c.observed_contrast_cf, "error_band_cf":c.error_band_cf,
        "support_cf":c.support_cf, "fifth_given_first_four_cf":c.fifth_given_first_four_cf,
        "endpoints_attained":c.endpoints_attained, "independent_compatible":c.independent_compatible,
    }}))
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown equal-step two-pole audit option".into());
    }
    let q = serde_json::from_slice(&read_query_bytes(Path::new(required(opts, "--input")?))?)?;
    let result = evaluate(q)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
