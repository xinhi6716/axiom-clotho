//! Combine a frozen, row-free calibration artifact with strictly as-of inputs.
use super::{
    create_file,
    iv_future_prefix_command::{Query as FutureQuery, Receipt},
    iv_joint_forecast_calibration_command::model_from_bytes,
    iv_shared_lead_tree_score::read_frozen,
    required, Result,
};
use clotho_core::{
    iv_calibrated_forecast::{
        plan_calibrated_forecast, CalibratedForecastContext, CalibratedForecastPlan,
    },
    iv_future_prefix_gate::{plan_future_prefix_band, FuturePrefixPlan},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-calibrated-forecast-query.v1";
const RECEIPT: &str = "clotho.iv-calibrated-forecast-receipt.v1";
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    protocol_id: String,
    owner_id: String,
    base_rate_available_at_s: Option<f64>,
    owner_protocol_qualified: bool,
    future: FutureQuery,
}
#[derive(Deserialize)]
struct Frozen {
    query: Query,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet {
    schema: String,
    plan_sha256: String,
    receipt: Option<Receipt>,
}
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn projection(p: &FuturePrefixPlan) -> Value {
    json!({"status":p.status(),"arrival_status":p.arrival_status(),"prior_cf":p.prior_cf(),
        "prior_width_cf":p.prior_width_cf(),"on_time_width_cf":p.on_time_width_cf(),
        "guaranteed_width_cf":p.guaranteed_width_cf(),"strict_guaranteed_gain":p.strict_guaranteed_gain(),
        "strict_event_after_cf":p.strict_event_after_cf(),"prior_paths_cf":p.prior_paths_cf(),
        "prior_right_endpoints_cf":p.prior_right_endpoints_cf(),"worst_report_cf":p.worst_report_cf(),
        "worst_section_cf":p.worst_section_cf(),"worst_paths_cf":p.worst_paths_cf(),
        "worst_right_endpoints_cf":p.worst_right_endpoints_cf()})
}
impl Query {
    fn build(
        &self,
        artifact: &[u8],
    ) -> Result<(Vec<u8>, CalibratedForecastPlan, FuturePrefixPlan)> {
        if self.schema != QUERY {
            return Err("Wrong calibrated future query schema".into());
        }
        let cal = model_from_bytes(artifact)?;
        let (cfg, prefix, probe, band) = self.future.parts()?;
        let band = band.unwrap_or([cfg.endpoint_value; 2]);
        let ctx = CalibratedForecastContext {
            held_owner: self.owner_id.clone(),
            protocol_id: self.protocol_id.clone(),
            base_rate_available_at: self.base_rate_available_at_s,
            owner_protocol_qualified: self.owner_protocol_qualified,
        };
        let widened = plan_calibrated_forecast(&cal, &ctx, cfg, &prefix, probe.clone(), band)?;
        // Fixed simple comparator: same frozen prefix, acquisition and timing,
        // without the statistically inflated rate or endpoint.
        let mut nominal_cfg = cfg;
        if !cfg.qualified_clock
            || !self.base_rate_available_at_s.map_or(false, |t| {
                t.is_finite() && (t < cfg.plan_at || (t == cfg.plan_at && cfg.ordered_ties))
            })
        {
            nominal_cfg.rate = None;
        }
        let nominal = plan_future_prefix_band(nominal_cfg, &prefix, probe, band)?;
        // If neither arm has a support, keep the diagnostic but discard the
        // request; a HOLD must not preserve unavailable base/prefix values.
        let replayable = widened.geometry().is_some() || nominal.prior_cf().is_some();
        let out = json!({"schema":"clotho.iv-calibrated-forecast-plan.v1",
            "query":if replayable {Some(self)} else {None},"calibration_sha256":sha(artifact),
            "status":widened.status(),"evidence_status":widened.evidence_status(),
            "limits":widened.limits().map(|(r,b)|json!({"rate_v_per_s":r,"endpoint_band_v":b})),
            "limits_exact_cf":widened.limits_cf(),
            "calibrated":widened.geometry().map(projection),"nominal_same_inputs":projection(&nominal),
            "scope":"Independent comparable held physical owners plus a frozen scoring grid and qualified as-of metadata are premises. Same-information nominal and joint-calibrated geometry are distinct. This does not attest measurement or convert marginal statistical calibration into a hard hardware promise."});
        Ok((serde_json::to_vec(&out)?, widened, nominal))
    }
}
pub(super) fn issue(artifact: &[u8], plan: &[u8], packet: &[u8]) -> Result<Vec<u8>> {
    let f: Frozen = serde_json::from_slice(plan)?;
    let (expected, widened, nominal) = f.query.build(artifact)?;
    if expected != plan {
        return Err("Altered/noncanonical plan or wrong calibration artifact".into());
    }
    let r: Packet = serde_json::from_slice(packet)?;
    let digest = sha(plan);
    if r.schema != RECEIPT || r.plan_sha256 != digest {
        return Err("Receipt must bind the exact calibrated plan".into());
    }
    let receipt = r.receipt.map(Receipt::into_core).transpose()?;
    let b = widened.issue(receipt.clone())?;
    let a = nominal.issue(receipt)?;
    Ok(serde_json::to_vec(
        &json!({"schema":"clotho.iv-calibrated-forecast-issued.v1","plan_sha256":digest,
        "calibration_sha256":sha(artifact),"calibrated":{"status":b.status(),"support_cf":b.support_cf(),"paths_cf":b.paths_cf(),
            "right_endpoints_cf":b.right_endpoints_cf()},
        "nominal_same_inputs":{"status":a.status(),"support_cf":a.support_cf(),"paths_cf":a.paths_cf(),
            "right_endpoints_cf":a.right_endpoints_cf()},
        "scope":"Forecast supports are conditional on their declared model and qualifications. An unqualified, foreign or late receipt supplies no report to either arm."}),
    )?)
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let apply = cmd == "issue-iv-calibrated-forecast";
    if opts.keys().any(|k| {
        k != "--input" && k != "--out" && k != "--calibration" && !(apply && k == "--prediction")
    }) {
        return Err("Unsupported calibrated future option".into());
    }
    let a = read_frozen(Path::new(required(opts, "--calibration")?))?;
    let q = read_frozen(Path::new(required(opts, "--input")?))?;
    let result = if apply {
        issue(
            &a,
            &read_frozen(Path::new(required(opts, "--prediction")?))?,
            &q,
        )?
    } else {
        serde_json::from_slice::<Query>(&q)?.build(&a)?.0
    };
    create_file(Path::new(required(opts, "--out")?), &result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_joint_forecast_calibration_command::{fit_bytes, tests::query as cal_query};
    fn q() -> Value {
        json!({"schema":QUERY,"protocol_id":"declared","owner_id":"hold",
            "base_rate_available_at_s":1.,"owner_protocol_qualified":true,
            "future":{"schema":"clotho.iv-future-prefix-query.v1","plan_at_s":2.,"issue_at_s":2.875,
              "target_at_s":3.,"endpoint_at_s":4.,"endpoint_value_v":3.,
              "endpoint_prior_available_at_s":0.,"rate_v_per_s":1.,"external_endpoint_prior":true,
              "assumptions_qualified":true,"qualified_clock":true,"ordered_ties":true,"noninformative_missing":true,
              "prefix":[{"event_at_s":0.,"value_v":0.,"available_at_s":0.},
                        {"event_at_s":2.,"value_v":2.,"available_at_s":2.}],
              "probe":{"id":"probe","event_at_s":2.75,"error_v":[-0.0625,0.0625],
                       "latest_available_at_s":2.875,"may_drop":false,"same_clock":true}}})
    }
    fn packet(b: &[u8], report: f64, time: f64) -> Vec<u8> {
        serde_json::to_vec(&json!({"schema":RECEIPT,"plan_sha256":sha(b),
            "receipt":{"id":"probe","report_v":report,"event_at_s":2.75,"available_at_s":time,"same_clock":true}})).unwrap()
    }
    #[test]
    fn freeze_calibration_plan_and_keep_late_report_invisible() {
        let a = fit_bytes(&serde_json::to_vec(&cal_query()).unwrap()).unwrap();
        let (plan, _, _) = serde_json::from_value::<Query>(q())
            .unwrap()
            .build(&a)
            .unwrap();
        let v: Value = serde_json::from_slice(&plan).unwrap();
        assert_eq!(
            v["limits"],
            json!({"rate_v_per_s":1.125,"endpoint_band_v":[2.875,3.125]})
        );
        let late = issue(&a, &plan, &packet(&plan, 2.5, 2.99)).unwrap();
        assert_eq!(late, issue(&a, &plan, &packet(&plan, -9., 2.99)).unwrap());
        let cold: Value = serde_json::from_slice(&late).unwrap();
        assert_eq!(
            cold["calibrated"]["support_cf"],
            v["calibrated"]["prior_cf"]
        );
        assert_ne!(late, issue(&a, &plan, &packet(&plan, 2.5, 2.875)).unwrap());
        let mut q = cal_query();
        q["spec"]["available_at"] = json!(-1.);
        let altered_a = fit_bytes(&serde_json::to_vec(&q).unwrap()).unwrap();
        assert!(issue(&altered_a, &plan, &packet(&plan, 2.5, 2.875)).is_err());
    }
    #[test]
    fn wrong_owner_or_late_calibration_never_gains_geometry() {
        let mut a = cal_query();
        a["spec"]["available_at"] = json!(2.5);
        let b = fit_bytes(&serde_json::to_vec(&a).unwrap()).unwrap();
        let p = serde_json::from_value::<Query>(q())
            .unwrap()
            .build(&b)
            .unwrap()
            .1;
        assert_eq!(p.status(), "calibration_not_available_at_plan");
        let mut rq = q();
        rq["owner_id"] = json!("a");
        let a = fit_bytes(&serde_json::to_vec(&cal_query()).unwrap()).unwrap();
        let p = serde_json::from_value::<Query>(rq)
            .unwrap()
            .build(&a)
            .unwrap()
            .1;
        assert_eq!(p.status(), "not_registered_held_owner");
        assert!(p.geometry().is_none());
        let mut rq = q();
        rq["base_rate_available_at_s"] = json!(2.5);
        let (bytes, p, nominal) = serde_json::from_value::<Query>(rq)
            .unwrap()
            .build(&a)
            .unwrap();
        assert!(p.geometry().is_none());
        assert!(nominal.prior_cf().is_none());
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(v["query"].is_null());
        assert!(issue(&a, &bytes, &packet(&bytes, 9., 2.9)).is_err());
    }
}
