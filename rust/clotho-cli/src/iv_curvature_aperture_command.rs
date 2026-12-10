//! As-of issuance from the two physical acquisition operators. This entry
//! point takes no target label or target reading (not even in HOLD). Numeric
//! read payloads are interpreted only after the complete clock/window gate.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_curvature_aperture::{issue_aperture, AcquisitionWindow, ApertureClock};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum WireWindow {
    Point { at_s: f64 },
    Boxcar { start_s: f64, end_s: f64 },
    Discrete { samples: Vec<(f64, f64)> },
}
impl WireWindow {
    pub(super) fn into_core(self) -> AcquisitionWindow {
        match self {
            Self::Point { at_s } => AcquisitionWindow::Point(at_s),
            Self::Boxcar { start_s, end_s } => AcquisitionWindow::Boxcar { start_s, end_s },
            Self::Discrete { samples } => AcquisitionWindow::Discrete { samples },
        }
    }
}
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
}
fn parse<T: DeserializeOwned>(v: Option<Value>) -> Result<Option<T>> {
    Ok(v.map(serde_json::from_value).transpose()?)
}
fn complete<T>(xs: Option<[Option<T>; 2]>) -> Option<[T; 2]> {
    let [a, b] = xs?;
    Some([a?, b?])
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-curvature-aperture-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("expected curvature aperture query, case ID and signal unit A or V".into());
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
        parse::<[WireWindow; 3]>(q.windows)?.map(|x| x.map(WireWindow::into_core))
    } else {
        None
    };
    let authorized = match &ws {
        Some(w) => clk.window_hold(w)?.is_none(),
        None => false,
    };
    let forecast = if authorized {
        issue_aperture(
            &clk,
            ws.as_ref(),
            parse(q.curvature_cap)?,
            complete(parse::<[Option<f64>; 2]>(q.readings)?),
            complete(parse::<[Option<[f64; 2]>; 2]>(q.errors)?),
        )?
    } else {
        issue_aperture(&clk, ws.as_ref(), None, None, None)?
    };
    Ok(
        json!({"schema":"clotho.iv-curvature-aperture-issued.v1","case_id":q.case_id,"signal_unit":q.signal_unit,
        "issue_at_s":q.issue_at_s,"status":forecast.status,
        "centroids_cf":forecast.centroids_cf,"variances_cf":forecast.variances_cf,
        "curvature_halfwidth_cf":forecast.curvature_halfwidth_cf,"support_cf":forecast.support_cf,"width_cf":forecast.width_cf,
        "converted_baseline_support_cf":forecast.converted_baseline_support_cf,
        "converted_baseline_width_cf":forecast.converted_baseline_width_cf,"witnesses_cf":forecast.witnesses_cf,
        "scope":"Future latent aperture mean, conditional on declared ordered positive acquisition operators on one nonperturbed C2 trace, a qualified common clock, an independent hard curvature cap in signal units/s^2 and a hard Cartesian set of signed errors (reported minus latent past means). Exact fields use [negative,[binary continued-fraction terms]]. Each extremal quadratic is specified by [value, slope, curvature] at the second centroid. The independent conversion baseline uses the same inputs. No measured device performance, instrument-setting inference or statistical coverage is asserted."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected aperture-forecast option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    let bytes = serde_json::to_vec(&issue(q)?)?;
    create_file(Path::new(required(opts, "--out")?), &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn query() -> Value {
        json!({"schema":"clotho.iv-curvature-aperture-query.v1","case_id":"a0","signal_unit":"A",
        "issue_at_s":0.125,"operators_available_at_s":-4,"bounds_available_at_s":-4,"received_at_s":[-0.4,0.1],
        "qualified_clock":true,"ordered_ties":true,"operators_qualified":true,"independent_bounds_qualified":true,
        "windows":[{"kind":"boxcar","start_s":-1.5,"end_s":-0.5},{"kind":"point","at_s":0},{"kind":"point","at_s":0.75}],
        "curvature_cap":1,"readings":[2,2],"errors":[[0,0],[0,0]]})
    }
    fn go(x: Value) -> Result<Value> {
        issue(serde_json::from_value(x)?)
    }
    #[test]
    fn late_or_unqualified_inputs_are_neither_parsed_nor_echoed() {
        let mut q = query();
        assert_eq!(go(q.clone()).unwrap()["status"], "issued");
        q["received_at_s"][0] = json!(2.);
        let old = go(q.clone()).unwrap();
        assert_eq!(old["status"], "missing_or_late_receipt");
        for k in ["curvature_cap", "readings", "errors", "windows"] {
            q[k] = json!({"unavailable":"do not expose"});
        }
        assert_eq!(old, go(q).unwrap());
        assert!(old["centroids_cf"].is_null());
        assert!(old["witnesses_cf"].is_null());
    }
    #[test]
    fn unobserved_values_are_missing_not_zero_and_unknown_operators_fail() {
        let mut q = query();
        q["readings"][0] = Value::Null;
        assert_eq!(go(q.clone()).unwrap()["status"], "missing_readings");
        q["windows"][0] = json!({"kind":"discrete","samples":[[-1,1]]});
        assert_eq!(go(q.clone()).unwrap()["status"], "missing_readings");
        q["windows"][0] = json!({"kind":"negative_filter","samples":[[-1,1]]});
        assert!(go(q).is_err());
        let mut q = query();
        q["windows"][0]["observed_voltage"] = json!(1.5);
        assert!(go(q).is_err());
        let mut q = query();
        q["future_reading"] = json!(2);
        assert!(go(q).is_err());
    }
}
