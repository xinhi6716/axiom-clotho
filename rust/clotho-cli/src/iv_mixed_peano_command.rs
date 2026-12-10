//! Two visible acquisition reports, optionally overlapping; never accepts a
//! future observed value. Qualification and full support precede payload parsing.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_curvature_aperture::ApertureClock,
    iv_mixed_peano::{issue_mixed_peano, mixed_hold, MixedPart, MixedWindow},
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
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Component {
    Point {
        at_s: f64,
        weight: f64,
    },
    Boxcar {
        start_s: f64,
        end_s: f64,
        weight: f64,
    },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Window {
    parts: Vec<Component>,
}
impl Window {
    pub(super) fn core(self) -> MixedWindow {
        MixedWindow {
            parts: self
                .parts
                .into_iter()
                .map(|p| match p {
                    Component::Point { at_s, weight } => MixedPart::Point { at_s, weight },
                    Component::Boxcar {
                        start_s,
                        end_s,
                        weight,
                    } => MixedPart::Boxcar {
                        start_s,
                        end_s,
                        weight,
                    },
                })
                .collect(),
        }
    }
}
fn parse<T: DeserializeOwned>(v: Option<Value>) -> Result<Option<T>> {
    Ok(v.map(serde_json::from_value).transpose()?)
}
fn complete<T>(v: Option<[Option<T>; 2]>) -> Option<[T; 2]> {
    let [a, b] = v?;
    Some([a?, b?])
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-mixed-peano-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("expected mixed Peano v1 query, case ID and A or V".into());
    }
    let clk = ApertureClock {
        issue_at_s: q.issue_at_s,
        operators_available_at_s: q.operators_available_at_s,
        bounds_available_at_s: q.bounds_available_at_s,
        received_at_s: q.received_at_s,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
        operators_qualified: q.operators_qualified,
        independent_bounds_qualified: q.independent_bounds_qualified,
    };
    let ws = if clk.metadata_hold()?.is_none() {
        parse::<[Window; 3]>(q.windows)?.map(|w| w.map(Window::core))
    } else {
        None
    };
    let visible = match &ws {
        Some(ws) => mixed_hold(&clk, ws)?.is_none(),
        None => false,
    };
    let steps = q.refinement_steps.unwrap_or(12);
    let f = if visible {
        issue_mixed_peano(
            &clk,
            ws.as_ref(),
            parse(q.curvature_cap)?,
            complete(parse(q.readings)?),
            complete(parse(q.errors)?),
            steps,
        )?
    } else {
        issue_mixed_peano(&clk, ws.as_ref(), None, None, None, steps)?
    };
    let rad = f
        .area_constant_cf
        .zip(f.area_terms_cf)
        .map(|(r, t)| json!({"rational_cf":r,"terms_cf":t}));
    Ok(
        json!({"schema":"clotho.iv-mixed-peano-issued.v1","case_id":q.case_id,"signal_unit":q.signal_unit,
        "issue_at_s":q.issue_at_s,"status":f.status,"centroids_cf":f.centroids_cf,
        "signed_area_cf":f.signed_area_cf,"abs_area_bounds_cf":f.abs_area_bounds_cf,
        "abs_area_radical_cf":rad,"irrational_crossings":f.irrational_crossings,"affine_bounds_cf":f.affine_bounds_cf,
        "curvature_cap_cf":f.curvature_cap_cf,"lower_endpoint_bounds_cf":f.lower_endpoint_bounds_cf,
        "upper_endpoint_bounds_cf":f.upper_endpoint_bounds_cf,"sharp_endpoints_attained":f.sharp_endpoints_attained,
        "scope":"Latent future average on one qualified C2 trace. A = rational + sum(coefficient*sqrt(radicand)) in abs_area_radical_cf is exact. Sharp endpoints are affine_bounds +/- cap*A (minus below, plus above). Endpoint-attainment flags apply to these true endpoints, not conservative rational enclosure edges. Binary continued fractions; report minus latent signed errors. No target observations."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected mixed Peano option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    let bytes = serde_json::to_vec(&issue(q)?)?;
    create_file(Path::new(required(opts, "--out")?), &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q() -> Value {
        serde_json::from_str(include_str!(
            "../../../examples/mixed-aperture-c2/two-hidden-roots.json"
        ))
        .unwrap()
    }
    fn go(q: Value) -> Result<Value> {
        issue(serde_json::from_value(q)?)
    }
    #[test]
    fn exact_radical_and_separate_rational_projection_on_file_example() {
        let mut q = q();
        let out = go(q.clone()).unwrap();
        assert_eq!(out["status"], "issued_certified_outer");
        assert_eq!(out["irrational_crossings"], 2);
        assert_eq!(
            out["abs_area_radical_cf"]["terms_cf"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(out["sharp_endpoints_attained"], json!([false, false]));
        q.as_object_mut().unwrap().remove("refinement_steps");
        assert_eq!(go(q.clone()).unwrap(), out);
        q["refinement_steps"] = json!(0);
        let coarse = go(q).unwrap();
        assert_eq!(coarse["abs_area_radical_cf"], out["abs_area_radical_cf"]);
        assert_ne!(coarse["abs_area_bounds_cf"], out["abs_area_bounds_cf"]);
    }
    #[test]
    fn clocks_qualification_missing_reads_and_target_leakage() {
        let mut a = q();
        a["operators_qualified"] = json!(false);
        a["windows"] = json!({"unknown":"do not decode"});
        a["readings"] = json!("HIDDEN");
        a["errors"] = json!("HIDDEN");
        let hold = go(a).unwrap();
        assert_eq!(hold["status"], "unqualified_operators");
        assert!(
            hold["lower_endpoint_bounds_cf"].is_null() && hold["abs_area_radical_cf"].is_null()
        );
        assert!(!hold.to_string().contains("HIDDEN"));
        let mut a = q();
        a["windows"][2]["parts"][0] = json!({"kind":"boxcar","start_s":2.5,"end_s":5,"weight":1});
        a["readings"] = json!("HIDDEN");
        assert_eq!(
            go(a).unwrap()["status"],
            "target_window_not_strictly_future"
        );
        let mut a = q();
        a["received_at_s"] = json!([0.5, 2.25]);
        a["curvature_cap"] = json!(["HIDDEN"]);
        assert_eq!(go(a).unwrap()["status"], "window_not_complete_at_receipt");
        let mut a = q();
        a["readings"] = json!([0, null]);
        assert_eq!(go(a).unwrap()["status"], "missing_readings");
        let mut a = q();
        a["target_observation"] = json!(0);
        assert!(go(a).is_err());
        let mut a = q();
        a["windows"][2]["parts"][0]["observed"] = json!(0);
        assert!(go(a).is_err());
        let mut a = q();
        a["windows"][0]["parts"][0]["kind"] = json!("custom_detector_fir");
        assert!(go(a).is_err());
        let mut a = q();
        a["refinement_steps"] = json!(33);
        assert!(go(a).is_err());
    }
}
