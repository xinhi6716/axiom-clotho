//! Prospective one-bit menu selection; no observed code or target value.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_pinned_adc_reference::{
    plan_pinned_adc_reference, ReferenceComparator, ReferenceSection,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Comparator {
    nominal: f64,
    sensitivity: f64,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    times: [f64; 4],
    pins: [f64; 2],
    rate: f64,
    error: [f64; 2],
    design_time: f64,
    issue_time: f64,
    qualified: bool,
    reference_menu_qualified: bool,
    guaranteed_timely: bool,
    calibration: [f64; 2],
    probe_sensitivity: f64,
    target_sensitivity: f64,
    menu: Vec<Comparator>,
}
fn wire(s: &ReferenceSection) -> Value {
    json!({"calibration_range_cf":s.calibration_range_cf,"reported_target_range_cf":s.reported_target_range_cf,"extrema_cf":s.extrema_cf})
}
fn report(q: &Query) -> Result<Value> {
    if q.schema != "clotho.iv-pinned-adc-reference-query.v1" || !valid_id(&q.case_id) {
        return Err(
            "Expected a one-bit physical reference-menu query and valid case identity".into(),
        );
    }
    let menu: Vec<_> = q
        .menu
        .iter()
        .map(|c| ReferenceComparator {
            nominal: c.nominal,
            sensitivity: c.sensitivity,
        })
        .collect();
    let p = plan_pinned_adc_reference(
        q.times,
        q.pins,
        q.rate,
        q.error,
        q.design_time,
        q.issue_time,
        q.qualified,
        q.reference_menu_qualified,
        q.guaranteed_timely,
        q.calibration,
        q.probe_sensitivity,
        q.target_sensitivity,
        &menu,
    )?;
    let shown = p.shared_choice.is_some().then_some(q);
    let rows: Vec<_> = p.candidates.iter().enumerate().map(|(index,c)| json!({
        "index":index, "shared_sections":[c.shared_sections[0].as_ref().map(wire), c.shared_sections[1].as_ref().map(wire)],
        "shared_worst_width_cf":c.shared_worst_width_cf,
        "relaxed_target_ranges_cf":c.relaxed_target_ranges_cf,"relaxed_worst_width_cf":c.relaxed_worst_width_cf,
    })).collect();
    Ok(json!({
        "schema":"clotho.iv-pinned-adc-reference-plan.v1", "case_id":q.case_id, "query":shown,
        "result":{"status":p.status,"cold_reported_target_cf":p.cold_reported_target_cf,
        "candidates":rows,"shared_choice":p.shared_choice,"relaxed_choice":p.relaxed_choice,
        "shared_choice_deadline_width_cf":p.shared_choice_deadline_width_cf,
        "relaxed_choice_deadline_width_cf":p.relaxed_choice_deadline_width_cf,
        "strict_conditional_gain":p.strict_conditional_gain,"strict_deadline_gain":p.strict_deadline_gain},
        "witness_coordinates":["latent_probe","latent_target","signed_probe_error","calibration","raw_probe","physical_cut","reported_future_target"],
        "scope":"One prospectively programmed comparator, with closed lower/upper code ties and one shared calibrated affine reference. Each attainable endpoint reuses the same calibration within its original world. The relaxed arm selects from the same menu using independent copies of the identical calibration bracket at the probe, comparator and target; both selected settings are evaluated under the declared shared reference. Exact ties choose the first menu index. Without a guaranteed timely bit, both deadline widths stay cold. No code reception, fitting, hardware qualification, probability or new-device accuracy is inferred."
    }))
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown physical reference menu option".into());
    }
    let q: Query = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&report(&q)?)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example() -> Value {
        json!({
            "schema":"clotho.iv-pinned-adc-reference-query.v1","case_id":"lab-ref",
            "times":[0,3,4,7],"pins":[0,0],"rate":1,"error":[0,0],"design_time":0,
            "issue_time":3.5,"qualified":true,"reference_menu_qualified":true,
            "guaranteed_timely":true,"calibration":[-1,1],"probe_sensitivity":1,
            "target_sensitivity":2,
            "menu":[{"nominal":0,"sensitivity":-1},{"nominal":-0.5,"sensitivity":0}]
        })
    }
    #[test]
    fn reports_same_budget_opposed_choice_and_has_no_outcome_fields() {
        let q = example();
        let p = report(&serde_json::from_value(q.clone()).unwrap()).unwrap();
        let r = &p["result"];
        assert_eq!(r["shared_choice"], json!(0));
        assert_eq!(r["relaxed_choice"], json!(1));
        assert_eq!(r["strict_deadline_gain"], json!(true));
        assert_eq!(
            r["candidates"][0]["shared_sections"][0]["extrema_cf"][0]
                .as_array()
                .unwrap()
                .len(),
            7
        );
        for key in ["observed_code", "future_current", "received_at"] {
            let mut b = q.clone();
            b[key] = json!(0);
            assert!(serde_json::from_value::<Query>(b).is_err());
        }
        let mut b = q;
        b["menu"][0]["actual_cut"] = json!(0);
        assert!(serde_json::from_value::<Query>(b).is_err());
    }
    #[test]
    fn unqualified_inputs_are_not_returned() {
        let mut q = example();
        q["reference_menu_qualified"] = json!(false);
        let a = report(&serde_json::from_value(q.clone()).unwrap()).unwrap();
        q["menu"][0]["nominal"] = json!(19);
        q["pins"] = json!([9, -22]);
        q["calibration"] = json!([-14, 78]);
        let b = report(&serde_json::from_value(q).unwrap()).unwrap();
        assert_eq!(a, b);
        assert!(a["query"].is_null());
        assert_eq!(a["result"]["status"], "HOLD_UNQUALIFIED");
        assert!(a["result"]["shared_choice_deadline_width_cf"].is_null());
    }
}
