//! The delivery comparison uses the same designs, costs and masks for both policies.
use super::{
    create_file,
    iv_finite_fusion_command::{self, Design},
    iv_shared_lead_tree_score::read_frozen,
    required, Result,
};
use clotho_core::{
    iv_finite_reference_fusion::FusionWidth,
    iv_fused_deadline::{
        plan_independent_fused_deadline, FusedDeadlineQualification, FusedPolicy,
        FusedReceiptScenario,
    },
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

const SCHEMA: &str = "clotho.iv-fused-reference-deadline-query.v1";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Delivery {
    id: String,
    event_at_s: f64,
    receipt_window_s: [f64; 2],
    may_drop: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    id: String,
    arrived_ids: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    design: Design,
    knot_times_s: Vec<f64>,
    plan_at_s: f64,
    deadline_s: f64,
    prior_available_at_s: f64,
    qualified_common_clock: bool,
    ordered_ties: bool,
    external_prior_not_future_measurement: bool,
    exhaustive_exogenous_subset_stable: bool,
    concurrent_operators_qualified: bool,
    equal_unit_budget: usize,
    delivery: Vec<Delivery>,
    scenarios: Vec<Scenario>,
}
fn out(p: &FusedPolicy<FusionWidth>) -> Value {
    json!({"selected_ids":p.selected_ids,"tied_minimal_portfolios":p.tied_minimal_portfolios,
        "worst_width_cf":p.worst_width.as_ref().map(FusionWidth::cf),
        "actions":p.actions.iter().map(|a| json!({"id":a.id,"used_ids":a.used_ids,"worst_width_cf":a.width.cf()})).collect::<Vec<_>>()})
}
fn design(q: &Request) -> Result<Value> {
    q.design.validate()?;
    if q.schema != SCHEMA
        || q.knot_times_s.len() != q.design.caps_v.len() + 1
        || q.knot_times_s.iter().any(|x| !x.is_finite())
        || q.knot_times_s.windows(2).any(|w| w[0] >= w[1])
        || [q.plan_at_s, q.deadline_s, q.prior_available_at_s]
            .iter()
            .any(|x| !x.is_finite())
        || q.plan_at_s > q.deadline_s
        || q.delivery.len() != q.design.rows.len()
    {
        return Err("Malformed fused-deadline clock, knot grid or bank".into());
    }
    let mut guaranteed = Vec::new();
    let mut impossible = Vec::new();
    let mut delivered = BTreeSet::new();
    let known_before = |a: f64, b: f64| a < b || (q.ordered_ties && a == b);
    for d in &q.delivery {
        let row = q
            .design
            .rows
            .iter()
            .find(|r| r.id == d.id)
            .ok_or("Unregistered delivery ID in fused deadline")?;
        let [lo, hi] = d.receipt_window_s;
        if !delivered.insert(&d.id)
            || [d.event_at_s, lo, hi].iter().any(|x| !x.is_finite())
            || d.event_at_s < q.plan_at_s
            || d.event_at_s < q.knot_times_s[0]
            || d.event_at_s > *q.knot_times_s.last().unwrap()
            || d.event_at_s > lo
            || lo > hi
            || row
                .coefficients
                .iter()
                .zip(&q.knot_times_s[1..])
                .any(|(w, t)| *w != 0.0 && *t > d.event_at_s)
        {
            return Err(
                "Delivery ID, timing or prefix support contradicts registered operator".into(),
            );
        }
        if known_before(hi, q.deadline_s) && !d.may_drop {
            guaranteed.push(d.id.clone());
        }
        // If receipt=deadline is unordered, arrival is unresolved, not impossible.
        if lo > q.deadline_s {
            impossible.push(d.id.clone());
        }
    }
    // A tied receipt may be modeled by explicit as-of masks only when the common
    // clock has sufficient ordering. Do not treat 'same timestamp' as evidence.
    let unresolved = !q.ordered_ties
        && (q.plan_at_s == q.deadline_s
            || q.delivery.iter().any(|d| {
                d.event_at_s == d.receipt_window_s[0]
                    || d.event_at_s == q.plan_at_s
                    || d.receipt_window_s.contains(&q.deadline_s)
            }));
    let flags = FusedDeadlineQualification {
        prior_known_by_plan: known_before(q.prior_available_at_s, q.plan_at_s)
            && q.external_prior_not_future_measurement,
        as_of_deadline_on_common_clock: q.qualified_common_clock && !unresolved,
        exhaustive_exogenous_subset_stable: q.exhaustive_exogenous_subset_stable,
        concurrent_operators_qualified: q.concurrent_operators_qualified,
        guaranteed_ids: guaranteed,
        impossible_ids: impossible,
    };
    let d = &q.design;
    let ids = d.rows.iter().map(|r| r.id.clone()).collect::<Vec<_>>();
    let rows = d
        .rows
        .iter()
        .map(iv_finite_fusion_command::Row::core)
        .collect::<Vec<_>>();
    let scenarios = q
        .scenarios
        .iter()
        .map(|s| FusedReceiptScenario {
            id: s.id.clone(),
            arrived_ids: s.arrived_ids.clone(),
        })
        .collect::<Vec<_>>();
    let p = plan_independent_fused_deadline(
        &d.caps_v,
        d.end_change_v,
        &d.target,
        d.target_offset_v,
        &rows,
        d.assumptions_qualified,
        &ids,
        q.equal_unit_budget,
        &scenarios,
        &flags,
    )?;
    Ok(
        json!({"schema":"clotho.iv-fused-reference-deadline-designed.v1","status":p.status,
        "prior_width_cf":p.prior_width.map(|w| w.cf()),"strict_fusion_gain":p.strict_fusion_gain,
        "fused":out(&p.fused),"best_one":out(&p.best_one),
        "scope":"Offline minimax design under declared exhaustive exogenous jointly timed masks; both policies use the same budget. A mask is not actual delivery proof. Future measured endpoints and non-prefix calibration operators do not qualify."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown fused deadline option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let out = design(&serde_json::from_slice(&bytes)?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_finite_fusion_command::tests::design as finite;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    fn q() -> Value {
        json!({"schema":SCHEMA,"design":finite(),"knot_times_s":[0.,1.,3.,4.,10.],
            "plan_at_s":0.25,"deadline_s":3.5,"prior_available_at_s":0.,"qualified_common_clock":true,
            "ordered_ties":true,"external_prior_not_future_measurement":true,
            "exhaustive_exogenous_subset_stable":true,"concurrent_operators_qualified":true,"equal_unit_budget":2,
            "delivery":[{"id":"A","event_at_s":1.,"receipt_window_s":[1.,3.5],"may_drop":false},
                        {"id":"B","event_at_s":3.,"receipt_window_s":[3.,3.5],"may_drop":false}],
            "scenarios":[{"id":"all","arrived_ids":["A","B"]}]})
    }
    #[test]
    fn fair_baseline_comparison_and_late_missing_path() {
        let t = Temp::new();
        let mut v = q();
        t.write("q", &v);
        run(&t.opts(&[("--input", "q"), ("--out", "both")])).unwrap();
        let d = t.read("both");
        assert_eq!(d["fused"]["worst_width_cf"], json!([false, ["10"]]));
        assert_eq!(d["best_one"]["worst_width_cf"], json!([false, ["100"]]));
        assert_eq!(d["strict_fusion_gain"], json!(true));
        v["delivery"][0]["may_drop"] = json!(true);
        v["delivery"][1]["may_drop"] = json!(true);
        v["scenarios"] =
            json!([{"id":"none","arrived_ids":[]},{"id":"both","arrived_ids":["A","B"]}]);
        t.write("q", &v);
        run(&t.opts(&[("--input", "q"), ("--out", "missing")])).unwrap();
        let m = t.read("missing");
        assert_eq!(m["prior_width_cf"], json!([false, ["1000"]]));
        assert_eq!(m["strict_fusion_gain"], json!(false));
    }
    #[test]
    fn independently_optimized_same_budget_single_selects_a_different_candidate() {
        let mut q = q();
        q["knot_times_s"] = json!([0., 1., 2.5, 3., 4., 10.]);
        q["design"]["caps_v"] = json!([1., 1.5, 0.5, 1., 6.]);
        q["design"]["target"] = json!([1., 1., 1., 1., 0.]);
        q["design"]["rows"][0]["coefficients"] = json!([1., 0., 0., 0., 0.]);
        q["design"]["rows"][1]["coefficients"] = json!([1., 0.5, 0.5, 0., 0.]);
        q["design"]["rows"].as_array_mut().unwrap().push(
            json!({"id":"C","coefficients":[1.,1.,0.,0.,0.],"raw_offset_v":0.,"error_v":[0.,0.]}),
        );
        q["delivery"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id":"C","event_at_s":2.5,"receipt_window_s":[2.5,3.5],"may_drop":false}));
        q["scenarios"][0]["arrived_ids"] = json!(["A", "B", "C"]);
        let v = design(&serde_json::from_value(q).unwrap()).unwrap();
        assert_eq!(v["fused"]["selected_ids"], json!(["A", "B"]));
        assert_eq!(v["fused"]["worst_width_cf"], json!([false, ["10"]]));
        assert_eq!(v["best_one"]["selected_ids"], json!(["C"]));
        assert_eq!(v["best_one"]["worst_width_cf"], json!([false, ["11"]]));
    }
    #[test]
    fn reject_future_operator_claim_and_unqualified_endpoint_no_prediction() {
        let t = Temp::new();
        let mut v = q();
        v["design"]["rows"][0]["coefficients"][3] = json!(1.);
        t.write("q", &v);
        assert!(run(&t.opts(&[("--input", "q"), ("--out", "none")])).is_err());
        let mut v = q();
        v["external_prior_not_future_measurement"] = json!(false);
        t.write("q", &v);
        run(&t.opts(&[("--input", "q"), ("--out", "hold")])).unwrap();
        assert!(t.read("hold")["prior_width_cf"].is_null());
    }
}
