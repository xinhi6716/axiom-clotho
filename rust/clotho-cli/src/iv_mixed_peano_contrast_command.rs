//! Issuance only: two past reports, and the registered future operators
//! without their values. B−A follows the caller's target-slot order.
use super::{
    create_file, iv_mixed_peano_command::Window, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, Result,
};
use clotho_core::{
    iv_curvature_aperture::ApertureClock,
    iv_mixed_peano_contrast::{
        issue_mixed_contrast, mixed_contrast_hold, ContrastBand, ContrastRadical,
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
    operators_available_at_s: Option<f64>,
    bounds_available_at_s: Option<f64>,
    received_at_s: [Option<f64>; 2],
    qualified_clock: bool,
    ordered_ties: bool,
    operators_qualified: bool,
    independent_bounds_qualified: bool,
    windows: Option<Value>,
    curvature_cap: Option<Value>,
    readings: Option<Value>,
    errors: Option<Value>,
    refinement_steps: Option<u8>,
}
fn parse<T: DeserializeOwned>(v: Option<Value>) -> Result<Option<T>> {
    Ok(v.map(serde_json::from_value).transpose()?)
}
fn complete<T>(v: Option<[Option<T>; 2]>) -> Option<[T; 2]> {
    let [a, b] = v?;
    Some([a?, b?])
}
fn radical((q, t): ContrastRadical) -> Value {
    json!({"rational_cf":q,"terms_cf":t})
}
fn band(b: ContrastBand) -> Value {
    json!({"affine_bounds_cf":b.affine_bounds_cf,"radius_radical_cf":radical(b.radius_radical_cf),
        "lower_endpoint_bounds_cf":b.lower_endpoint_bounds_cf,"upper_endpoint_bounds_cf":b.upper_endpoint_bounds_cf,
        "sharp_endpoints_attained":b.sharp_endpoints_attained})
}

fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-mixed-peano-contrast-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("expected mixed Peano contrast v1 query, case ID and A or V".into());
    }
    let clock = ApertureClock {
        issue_at_s: q.issue_at_s,
        operators_available_at_s: q.operators_available_at_s,
        bounds_available_at_s: q.bounds_available_at_s,
        received_at_s: q.received_at_s,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
        operators_qualified: q.operators_qualified,
        independent_bounds_qualified: q.independent_bounds_qualified,
    };
    let ws = if clock.metadata_hold()?.is_none() {
        parse::<[Window; 4]>(q.windows)?.map(|p| p.map(Window::core))
    } else {
        None
    };
    let ok = match &ws {
        Some(w) => mixed_contrast_hold(&clock, w)?.is_none(),
        None => false,
    };
    let steps = q.refinement_steps.unwrap_or(12);
    let f = if ok {
        issue_mixed_contrast(
            &clock,
            ws.as_ref(),
            parse(q.curvature_cap)?,
            complete(parse(q.readings)?),
            complete(parse(q.errors)?),
            steps,
        )?
    } else {
        issue_mixed_contrast(&clock, ws.as_ref(), None, None, None, steps)?
    };
    Ok(
        json!({"schema":"clotho.iv-mixed-peano-contrast-issued.v1","case_id":q.case_id,"signal_unit":q.signal_unit,
        "issue_at_s":q.issue_at_s,"status":f.status,"centroids_cf":f.centroids_cf,
        "contrast_scale_cf":f.contrast_scale_cf,"signed_contrast_area_cf":f.signed_contrast_area_cf,
        "contrast":f.contrast.map(band),"independent_difference":f.independent_difference.map(band),
        "strict_width_gain":f.strict_width_gain,"shared_error_width_gain_cf":f.shared_error_width_gain_cf,
        "common_future_gap_cf":f.common_future_gap_cf,"gap_curvature_width_gain_floor_cf":f.gap_curvature_width_gain_floor_cf,
        "total_width_gain_radical_cf":f.total_width_gain_radical_cf.map(radical),
        "total_width_gain_bounds_cf":f.total_width_gain_bounds_cf,
        "scope":"B minus A from one latent C2 trace. Both bands have exact affine bounds minus/plus the exact radical radius. Attainment applies only to true endpoints. The matched comparator subtracts individually sharp supports using the same information, not separate data. No target values or labels."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected mixed Peano contrast option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    let out = serde_json::to_vec(&issue(q)?)?;
    create_file(Path::new(required(opts, "--out")?), &out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn query() -> Value {
        serde_json::from_str(include_str!(
            "../../../examples/mixed-aperture-contrast/shared-shape.json"
        ))
        .unwrap()
    }
    fn go(q: Value) -> Result<Value> {
        issue(serde_json::from_value(q)?)
    }
    #[test]
    fn same_center_and_equal_moments_are_not_treated_as_same_operator() {
        let a = go(query()).unwrap();
        assert_eq!(a["status"], "issued_exact");
        assert_eq!(a["strict_width_gain"], true);
        assert_eq!(
            a["contrast"]["sharp_endpoints_attained"],
            json!([false, false])
        );
        assert_eq!(
            a["independent_difference"]["sharp_endpoints_attained"],
            json!([true, true])
        );
        assert_eq!(
            a["contrast"]["radius_radical_cf"]["rational_cf"],
            json!([false, ["0", "101000", "10"]])
        );
    }
    #[test]
    fn no_target_payload_and_both_future_supports_are_checked_before_read_values() {
        for i in [2, 3] {
            let mut q = query();
            q["windows"][i]["parts"][0] =
                json!({"kind":"boxcar","start_s":0.25,"end_s":1.25,"weight":1});
            q["readings"] = json!("MUST_NOT_PARSE");
            let h = go(q).unwrap();
            assert_eq!(h["status"], "target_windows_not_strictly_future");
            assert!(h["contrast"].is_null());
            assert!(h["total_width_gain_radical_cf"].is_null());
            let mut q = query();
            q["windows"][i]["parts"][0]["observation"] = json!(42);
            assert!(go(q).is_err());
        }
        let mut q = query();
        q["operators_qualified"] = json!(false);
        q["windows"] = json!("MUST_NOT_PARSE");
        assert_eq!(go(q).unwrap()["status"], "unqualified_operators");
        let mut q = query();
        q["received_at_s"] = json!([-0.75, -0.125]);
        q["errors"] = json!("MUST_NOT_PARSE");
        assert_eq!(go(q).unwrap()["status"], "window_not_complete_at_receipt");
        let mut q = query();
        q["targets"] = json!([0, 0]);
        assert!(go(q).is_err());
        let mut q = query();
        q["windows"].as_array_mut().unwrap().pop();
        assert!(go(q).is_err());
        let mut q = query();
        q["readings"] = json!([0, null]);
        assert_eq!(go(q).unwrap()["status"], "missing_readings");
    }
}
