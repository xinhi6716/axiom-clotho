//! As-of issuance from the two physical acquisition operators. This entry
//! point takes no target label or target reading (not even in HOLD). Numeric
//! read payloads are interpreted only after the complete clock/window gate.
use super::iv_curvature_aperture_command::WireWindow;
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_curvature_aperture::ApertureClock,
    iv_discrete_peano::{discrete_hold, issue_discrete_peano},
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
}
fn parse<T: DeserializeOwned>(v: Option<Value>) -> Result<Option<T>> {
    Ok(v.map(serde_json::from_value).transpose()?)
}
fn complete<T>(xs: Option<[Option<T>; 2]>) -> Option<[T; 2]> {
    let [a, b] = xs?;
    Some([a?, b?])
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-discrete-peano-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("expected finite-aperture Peano query, case ID and signal unit A or V".into());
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
        Some(w) => discrete_hold(&clk, w)?.is_none(),
        None => false,
    };
    let forecast = if authorized {
        issue_discrete_peano(
            &clk,
            ws.as_ref(),
            parse(q.curvature_cap)?,
            complete(parse::<[Option<f64>; 2]>(q.readings)?),
            complete(parse::<[Option<[f64; 2]>; 2]>(q.errors)?),
        )?
    } else {
        issue_discrete_peano(&clk, ws.as_ref(), None, None, None)?
    };
    Ok(
        json!({"schema":"clotho.iv-discrete-peano-issued.v1","case_id":q.case_id,"signal_unit":q.signal_unit,
        "issue_at_s":q.issue_at_s,"status":forecast.status,
        "centroids_cf":forecast.centroids_cf,"kernel_area_cf":forecast.kernel_area_cf,
        "support_cf":forecast.support_cf,"endpoints_included":forecast.endpoints_included,
        "scope":"Sharp conditional support of a future latent finite-atom acquisition on one qualified C2 trace. Kernel areas are [signed, absolute]. Error bands are report minus latent means. Exact coordinates use [negative,[binary continued-fraction terms]]. Endpoint bits indicate actual C2 attainment, not outward rounding or statistical coverage. No target observations are accepted."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected finite-aperture Peano option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    let bytes = serde_json::to_vec(&issue(q)?)?;
    create_file(Path::new(required(opts, "--out")?), &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn query() -> Value {
        json!({"schema":"clotho.iv-discrete-peano-query.v1","case_id":"example","signal_unit":"A",
        "issue_at_s":2.5,"operators_available_at_s":-3.,"bounds_available_at_s":-3.,"received_at_s":[0.5,1.5],
        "qualified_clock":true,"ordered_ties":true,"operators_qualified":true,"independent_bounds_qualified":true,
        "windows":[{"kind":"discrete","samples":[[-0.5,1],[0.5,1]]},
          {"kind":"discrete","samples":[[-1,1],[1.5,4]]},{"kind":"point","at_s":3}],
        "curvature_cap":1,"readings":[0,0],"errors":[[0,0],[0,0]]})
    }
    fn go(q: Value) -> Result<Value> {
        issue(serde_json::from_value(q)?)
    }
    #[test]
    fn guards_target_and_receipt_and_does_not_parse_or_echo_late_values() {
        let mut q = query();
        let out = go(q.clone()).unwrap();
        assert_eq!(out["status"], "issued");
        assert_eq!(out["endpoints_included"], json!([false, false]));
        q["received_at_s"][1] = json!(1.375);
        q["readings"] = json!({"never":"decode"});
        let a = go(q.clone()).unwrap();
        assert_eq!(a["status"], "window_not_complete_at_receipt");
        assert!(a["support_cf"].is_null());
        q["windows"][2]["observed"] = json!(123);
        assert!(go(q.clone()).is_err());
        q["unregistered_target"] = json!(123);
        assert!(go(q).is_err());
        let mut t = query();
        t["windows"][2]["at_s"] = json!(2.5);
        assert_eq!(
            go(t).unwrap()["status"],
            "target_window_not_strictly_future"
        );
    }
}
