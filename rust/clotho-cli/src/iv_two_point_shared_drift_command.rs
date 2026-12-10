//! Actual prospective two-point forecast with a shared affine read calibration.
//! The archive contains no query echo; nothing unqualified or unavailable enters
//! a numerical output, including diagnostic witnesses or a checksum.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_two_point_curvature::TwoPointClock,
    iv_two_point_shared_drift::{forecast_two_point_shared_drift, SharedDriftBounds},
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
    bounds_available_at_s: Option<f64>,
    qualified_clock: bool,
    ordered_ties: bool,
    independent_bounds_qualified: bool,
    reference_at_s: Option<Value>,
    offset: Option<Value>,
    drift: Option<Value>,
    curvature_cap: Option<Value>,
    points: [Point; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    event_at_s: f64,
    available_at_s: Option<f64>,
    reading: Option<Value>,
    residual: Option<Value>,
}
fn parse<T: DeserializeOwned>(v: Option<Value>) -> Result<Option<T>> {
    Ok(v.map(serde_json::from_value).transpose()?)
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-two-point-shared-drift-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err(
            "Expected two-point shared-drift query, case ID, and signal unit A or V".into(),
        );
    }
    let [p0, p1] = q.points;
    let clock = TwoPointClock {
        event_at_s: [p0.event_at_s, p1.event_at_s],
        available_at_s: [p0.available_at_s, p1.available_at_s],
        issue_at_s: q.issue_at_s,
        target_at_s: q.target_at_s,
        bounds_available_at_s: q.bounds_available_at_s,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
        independent_bounds_qualified: q.independent_bounds_qualified,
    };
    // Delivery and qualification are decided from metadata alone. A future
    // value with an unexpected JSON type is not parsed on the HOLD path.
    let p = if clock.hold_reason()?.is_some() {
        forecast_two_point_shared_drift(&clock, None, [None, None])?
    } else if q.reference_at_s.is_none()
        || q.offset.is_none()
        || q.drift.is_none()
        || q.curvature_cap.is_none()
        || p0.residual.is_none()
        || p1.residual.is_none()
    {
        forecast_two_point_shared_drift(&clock, None, [None, None])?
    } else {
        let bounds = SharedDriftBounds {
            reference_at_s: parse(q.reference_at_s)?.ok_or("Missing reference coordinate")?,
            offset: parse(q.offset)?.ok_or("Missing offset bounds")?,
            drift: parse(q.drift)?.ok_or("Missing drift bounds")?,
            curvature_cap: parse(q.curvature_cap)?.ok_or("Missing curvature cap")?,
            residual: [
                parse(p0.residual)?.ok_or("Missing first residual bounds")?,
                parse(p1.residual)?.ok_or("Missing latest residual bounds")?,
            ],
        };
        forecast_two_point_shared_drift(
            &clock,
            Some(&bounds),
            [parse(p0.reading)?, parse(p1.reading)?],
        )?
    };
    Ok(
        json!({"schema":"clotho.iv-two-point-shared-drift-issued.v1","case_id":q.case_id,
        "signal_unit":q.signal_unit,"status":p.status,"issue_at_s":q.issue_at_s,"target_at_s":q.target_at_s,
        "witness_origin_at_s":p.witnesses_cf.as_ref().map(|_|clock.event_at_s[1]),
        "support_cf":p.support_cf,"width_cf":p.width_cf,"marginal_box_support_cf":p.marginal_box_support_cf,
        "marginal_box_width_cf":p.marginal_box_width_cf,"strict_gain":p.strict_gain,"witnesses_cf":p.witnesses_cf,
        "scope":"Latent future point, not a noisy future report. The independently qualified model is reading minus latent = o + d*(time-reference) + residual, with one shared offset/drift pair, Cartesian residual boxes and a whole-trace C2 curvature cap. The algebraic reference is not a measured anchor. The control uses both exact individual reading-error marginals but releases their dependence. Only shared support endpoints have original-world witnesses [o,d,r0,r1,z0,z1,slope at latest,constant curvature]. Signed exact fields use [negative,[binary CF terms]]. No estimated noise law, independent hardware certification, or new-device performance."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown shared-drift point forecast option".into());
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
    fn q() -> Value {
        json!({"schema":"clotho.iv-two-point-shared-drift-query.v1","case_id":"held",
        "signal_unit":"V","issue_at_s":0.125,"target_at_s":0.25,"qualified_clock":true,"ordered_ties":true,
        "independent_bounds_qualified":true,"bounds_available_at_s":-2,
        "reference_at_s":0.,"offset":[-0.25,0.25],"drift":[-1.,1.],"curvature_cap":1.,
        "points":[{"event_at_s":-0.5,"available_at_s":-0.5,"reading":1.,"residual":[0,0]},
                  {"event_at_s":0.,"available_at_s":0.,"reading":1.,"residual":[0,0]}]})
    }
    fn go(x: Value) -> Result<Value> {
        issue(serde_json::from_value(x)?)
    }
    #[test]
    fn unqualified_or_late_never_echoes_model_or_reading() {
        let mut x = q();
        let yes = go(x.clone()).unwrap();
        assert_eq!(yes["status"], "issued");
        assert_eq!(yes["strict_gain"], true);
        for flag in ["qualified_clock", "independent_bounds_qualified"] {
            let mut v = x.clone();
            v[flag] = json!(false);
            let before = go(v.clone()).unwrap();
            v["reference_at_s"] = json!(["unknown"]);
            v["offset"] = json!({"hidden":1});
            v["drift"] = json!(99);
            v["points"][1]["reading"] = json!({"unavailable":true});
            assert_eq!(before, go(v).unwrap());
            assert!(before["strict_gain"].is_null());
            assert!(before["witness_origin_at_s"].is_null());
        }
        x["points"][0]["available_at_s"] = json!(0.1875);
        let before = go(x.clone()).unwrap();
        x["points"][0]["residual"] = json!("unavailable");
        assert_eq!(before, go(x).unwrap());
    }
    #[test]
    fn rejects_target_labels_unknown_units_and_reversed_visible_bands() {
        let mut x = q();
        x["future_value"] = json!(3);
        assert!(go(x).is_err());
        let mut x = q();
        x["signal_unit"] = json!("mV");
        assert!(go(x).is_err());
        let mut x = q();
        x["drift"] = json!([1, -1]);
        assert!(go(x).is_err());
    }
}
