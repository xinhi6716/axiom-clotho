//! Frozen prospective point design and as-of issue, without receipt echo.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_future_prefix_gate::{
    plan_future_prefix, plan_future_prefix_band, FuturePrefixConfig, FuturePrefixPlan, FutureProbe,
    FutureProbeReceipt, PrefixPoint,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-future-prefix-query.v1";
const RECEIPT: &str = "clotho.iv-future-prefix-receipt.v1";
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    plan_at_s: f64,
    issue_at_s: f64,
    target_at_s: f64,
    endpoint_at_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    endpoint_value_v: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    endpoint_band_v: Option<[f64; 2]>,
    endpoint_prior_available_at_s: Option<f64>,
    rate_v_per_s: Option<f64>,
    external_endpoint_prior: bool,
    assumptions_qualified: bool,
    qualified_clock: bool,
    ordered_ties: bool,
    noninformative_missing: bool,
    prefix: Vec<Point>,
    probe: Probe,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    event_at_s: f64,
    value_v: f64,
    available_at_s: Option<f64>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    id: String,
    event_at_s: f64,
    error_v: [f64; 2],
    latest_available_at_s: Option<f64>,
    may_drop: bool,
    same_clock: bool,
}
#[derive(Deserialize)]
struct Frozen {
    query: Query,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReceiptPacket {
    schema: String,
    plan_sha256: String,
    receipt: Option<Receipt>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Receipt {
    id: String,
    event_at_s: f64,
    available_at_s: Option<f64>,
    same_clock: bool,
    report_v: f64,
}

impl Receipt {
    pub(super) fn into_core(self) -> Result<FutureProbeReceipt> {
        if !valid_id(&self.id) {
            return Err("Expected valid probe receipt ID".into());
        }
        Ok(FutureProbeReceipt {
            id: self.id,
            event_at: self.event_at_s,
            available_at: self.available_at_s,
            same_clock: self.same_clock,
            report: self.report_v,
        })
    }
}

impl Query {
    pub(super) fn parts(
        &self,
    ) -> Result<(
        FuturePrefixConfig,
        Vec<PrefixPoint>,
        FutureProbe,
        Option<[f64; 2]>,
    )> {
        if self.schema != QUERY || !valid_id(&self.probe.id) {
            return Err("Expected prospective prefix query and valid probe ID".into());
        }
        let endpoint_value = match (self.endpoint_value_v, self.endpoint_band_v) {
            (Some(v), None) => v,
            (None, Some([lo, _])) => lo,
            _ => return Err("Provide exactly one external scalar or hard endpoint band".into()),
        };
        let cfg = FuturePrefixConfig {
            plan_at: self.plan_at_s,
            issue_at: self.issue_at_s,
            target_at: self.target_at_s,
            endpoint_at: self.endpoint_at_s,
            endpoint_value,
            endpoint_prior_available_at: self.endpoint_prior_available_at_s,
            rate: self.rate_v_per_s,
            external_endpoint_prior: self.external_endpoint_prior,
            assumptions_qualified: self.assumptions_qualified,
            qualified_clock: self.qualified_clock,
            ordered_ties: self.ordered_ties,
            noninformative_missing: self.noninformative_missing,
        };
        let prefix = self
            .prefix
            .iter()
            .map(|p| PrefixPoint {
                event_at: p.event_at_s,
                value: p.value_v,
                available_at: p.available_at_s,
            })
            .collect::<Vec<_>>();
        let probe = FutureProbe {
            id: self.probe.id.clone(),
            event_at: self.probe.event_at_s,
            error: self.probe.error_v,
            latest_available_at: self.probe.latest_available_at_s,
            may_drop: self.probe.may_drop,
            same_clock: self.probe.same_clock,
        };
        Ok((cfg, prefix, probe, self.endpoint_band_v))
    }
    fn plan(&self) -> Result<(Vec<u8>, FuturePrefixPlan)> {
        let (cfg, prefix, probe, band) = self.parts()?;
        let p = match band {
            Some(band) => plan_future_prefix_band(cfg, &prefix, probe, band),
            None => plan_future_prefix(cfg, &prefix, probe),
        }?;
        let value = json!({"schema":"clotho.iv-future-prefix-plan.v1","query":self,"status":p.status(),
            "prior_cf":p.prior_cf(),"prior_width_cf":p.prior_width_cf(),"arrival_status":p.arrival_status(),
            "prior_paths_cf":p.prior_paths_cf(),"prior_right_endpoints_cf":p.prior_right_endpoints_cf(),"on_time_width_cf":p.on_time_width_cf(),"guaranteed_width_cf":p.guaranteed_width_cf(),
            "strict_guaranteed_gain":p.strict_guaranteed_gain(),"strict_event_after_cf":p.strict_event_after_cf(),
            "worst_report_cf":p.worst_report_cf(),"worst_section_cf":p.worst_section_cf(),"worst_paths_cf":p.worst_paths_cf(),
            "worst_right_endpoints_cf":p.worst_right_endpoints_cf(),
            "scope":"External right pin must already be known when planning. The registered probe and report issue are strictly before the target event. Witness paths give probe and target values sharing the frozen earlier prefix and right pin. A worst report is not an observation."});
        Ok((serde_json::to_vec(&value)?, p))
    }
}
fn issue(frozen: &[u8], payload: &[u8]) -> Result<Vec<u8>> {
    let f: Frozen = serde_json::from_slice(frozen)?;
    let (expected, plan) = f.query.plan()?;
    if expected != frozen {
        return Err("Noncanonical or altered frozen prospective design".into());
    }
    let sha = format!("{:x}", Sha256::digest(frozen));
    let p: ReceiptPacket = serde_json::from_slice(payload)?;
    if p.schema != RECEIPT
        || p.plan_sha256 != sha
        || p.receipt.as_ref().map_or(false, |v| !valid_id(&v.id))
    {
        return Err("Receipt packet must bind the frozen plan and carry valid identity".into());
    }
    let receipt = p.receipt.map(Receipt::into_core).transpose()?;
    let outcome = plan.issue(receipt)?;
    Ok(serde_json::to_vec(
        &json!({"schema":"clotho.iv-future-prefix-issued.v1","plan_sha256":sha,"status":outcome.status(),
        "support_cf":outcome.support_cf(),"paths_cf":outcome.paths_cf(),"right_endpoints_cf":outcome.right_endpoints_cf(),
        "scope":"As-of issuance under the frozen hard model, not a hardware timing attestation. Unusable receipts do not change the prior or reveal their report."}),
    )?)
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let issue_mode = cmd == "issue-iv-future-prefix";
    if opts
        .keys()
        .any(|k| k != "--input" && k != "--out" && !(issue_mode && k == "--prediction"))
    {
        return Err("Unsupported future prefix option".into());
    }
    let input = read_frozen(Path::new(required(opts, "--input")?))?;
    let bytes = if issue_mode {
        issue(
            &read_frozen(Path::new(required(opts, "--prediction")?))?,
            &input,
        )?
    } else {
        serde_json::from_slice::<Query>(&input)?.plan()?.0
    };
    create_file(Path::new(required(opts, "--out")?), &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    fn q() -> Value {
        json!({"schema":QUERY,"plan_at_s":2.,"issue_at_s":2.875,"target_at_s":3.,
        "endpoint_at_s":4.,"endpoint_value_v":3.,"endpoint_prior_available_at_s":0.,"rate_v_per_s":1.,
        "external_endpoint_prior":true,"assumptions_qualified":true,"qualified_clock":true,"ordered_ties":true,
        "noninformative_missing":true,"prefix":[{"event_at_s":0.,"value_v":0.,"available_at_s":0.},
        {"event_at_s":1.,"value_v":1.,"available_at_s":1.},{"event_at_s":2.,"value_v":2.,"available_at_s":2.}],
        "probe":{"id":"probe","event_at_s":2.75,"error_v":[-0.0625,0.0625],
        "latest_available_at_s":2.875,"may_drop":false,"same_clock":true}})
    }
    fn packet(b: &[u8], v: f64, when: f64) -> Vec<u8> {
        serde_json::to_vec(&json!({"schema":RECEIPT,"plan_sha256":format!("{:x}",Sha256::digest(b)),
        "receipt":{"id":"probe","event_at_s":2.75,"available_at_s":when,"same_clock":true,"report_v":v}})).unwrap()
    }
    #[test]
    fn exact_future_gate_and_timing_blindness() {
        let (b, _) = serde_json::from_value::<Query>(q())
            .unwrap()
            .plan()
            .unwrap();
        let plan: Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(plan["strict_guaranteed_gain"], true);
        assert_eq!(
            plan["guaranteed_width_cf"],
            json!([false, ["0", "1", "1", "1", "10"]])
        );
        let late1 = issue(&b, &packet(&b, 2.5, 2.99)).unwrap();
        let late2 = issue(&b, &packet(&b, -999., 2.99)).unwrap();
        assert_eq!(late1, late2);
        let outcome: Value = serde_json::from_slice(&late1).unwrap();
        assert_eq!(outcome["support_cf"], plan["prior_cf"]);
        assert_ne!(issue(&b, &packet(&b, 2.5, 2.875)).unwrap(), late1);
    }
    #[test]
    fn external_band_is_not_a_hidden_scalar_pin() {
        let mut v = q();
        v["endpoint_band_v"] = json!([2.5, 3.5]);
        assert!(serde_json::from_value::<Query>(v.clone())
            .unwrap()
            .plan()
            .is_err());
        v.as_object_mut().unwrap().remove("endpoint_value_v");
        let (b, _) = serde_json::from_value::<Query>(v).unwrap().plan().unwrap();
        let plan: Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(
            plan["prior_cf"],
            json!([[false, ["1", "10"]], [false, ["11"]]])
        );
        assert_eq!(
            plan["prior_right_endpoints_cf"][0],
            json!([false, ["10", "10"]])
        );
    }
    #[test]
    fn frozen_digest_does_not_rescue_an_edited_plan() {
        let (mut b, _) = serde_json::from_value::<Query>(q())
            .unwrap()
            .plan()
            .unwrap();
        b.push(b' ');
        assert!(issue(&b, &packet(&b, 2.5, 2.875)).is_err());
    }
}
