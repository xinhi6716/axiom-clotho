//! Compare hardware-menu threshold designs without observing a code or a target.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_pinned_adc_menu::plan_pinned_adc_menu, iv_pinned_forecast_adc::PinnedAdcPartition,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    times: [f64; 4],
    pins: [f64; 2],
    rate: f64,
    error: [f64; 2],
    bins: usize,
    design_time: f64,
    issue_time: f64,
    qualified: bool,
    guaranteed_timely: bool,
    menu: Vec<f64>,
    menu_qualified: bool,
}
fn wire(p: &PinnedAdcPartition) -> Value {
    let sections: Vec<_> = p
        .sections
        .iter()
        .map(|s| {
            json!({"code":s.code,"probe_range_cf":s.probe_range_cf,
        "target_range_cf":s.target_range_cf,"witnesses_cf":s.witnesses_cf})
        })
        .collect();
    json!({"cut_basis":p.cut_basis,"cuts_cf":p.cuts_cf,"worst_width_cf":p.worst_width_cf,"sections":sections})
}
fn report(q: &Query) -> Result<Value> {
    if q.schema != "clotho.iv-pinned-adc-menu-query.v1" || !valid_id(&q.case_id) {
        return Err("Expected a physical finite ADC menu query and a valid case identity".into());
    }
    let p = plan_pinned_adc_menu(
        q.times,
        q.pins,
        q.rate,
        q.error,
        q.bins,
        q.design_time,
        q.issue_time,
        q.qualified,
        q.guaranteed_timely,
        &q.menu,
        q.menu_qualified,
    )?;
    let visible = (q.qualified && q.menu_qualified).then_some(q);
    Ok(
        json!({"schema":"clotho.iv-pinned-adc-menu-plan.v1","case_id":q.case_id,"query":visible,
        "result":{"status":p.status,"cold_target_cf":p.cold_target_cf,"ideal":p.ideal.as_ref().map(wire),
        "optimal":p.optimal.as_ref().map(wire),"projected":p.projected.as_ref().map(wire),
        "optimal_indices":p.optimal_indices,"projected_indices":p.projected_indices,
        "projection_cost_cf":p.projection_cost_cf,"strict_gain_over_projection":p.strict_gain_over_projection,
        "deadline_worst_width_cf":p.deadline_worst_width_cf,
        "projected_deadline_worst_width_cf":p.projected_deadline_worst_width_cf},
        "scope":"A qualified, prospective design; not an issue or hardware test. Both physical pins, rate, signed sensor errors, clock and sorted exact programming menu must be independently known before probing. Use exactly k-1 distinct menu cuts for k codes with saturated tails; cut equality permits either adjacent code. All sections and endpoint witnesses [probe,target,raw] retain one physical path. Zero-based complete index tuples break ties lexicographically. The projection minimizes total absolute ideal-cut displacement, not target width. The ideal comparator has unrestricted real cuts. Width gain is conditional on timely receipt; without guaranteed transport both deadline widths remain cold. No threshold tolerance, prevalence or new-device accuracy is inferred."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown ADC menu option".into());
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
    fn query() -> Value {
        json!({"schema":"clotho.iv-pinned-adc-menu-query.v1","case_id":"menu_example",
        "times":[0,3,4,7],"pins":[0,0],"rate":1,"error":[0,0],"bins":3,"design_time":0,
        "issue_time":3.5,"qualified":true,"guaranteed_timely":true,"menu_qualified":true,
        "menu":[-1.75,-1.5,0,0.25]})
    }
    #[test]
    fn full_threshold_codes_and_no_postacquisition_field() {
        let q = query();
        let o = report(&serde_json::from_value(q.clone()).unwrap()).unwrap();
        assert_eq!(o["result"]["optimal_indices"], json!([1, 3]));
        assert_eq!(o["result"]["projected_indices"], json!([2, 3]));
        assert_eq!(
            o["result"]["optimal"]["sections"].as_array().unwrap().len(),
            3
        );
        assert_eq!(
            o["result"]["optimal"]["sections"][2]["witnesses_cf"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        for key in ["observed_code", "future_target", "measured_right"] {
            let mut bad = q.clone();
            bad[key] = json!(1);
            assert!(serde_json::from_value::<Query>(bad).is_err());
        }
    }
    #[test]
    fn no_unqualified_menu_echo_even_if_shapes_differ() {
        let mut x = query();
        x["menu_qualified"] = json!(false);
        let a = report(&serde_json::from_value(x.clone()).unwrap()).unwrap();
        x["menu"] = json!([3, 0, 7]);
        x["pins"] = json!([99, -134]);
        x["rate"] = json!(4);
        x["guaranteed_timely"] = json!(false);
        let b = report(&serde_json::from_value(x).unwrap()).unwrap();
        assert_eq!(a, b);
        assert!(a["query"].is_null());
        assert_eq!(a["result"]["status"], "HOLD_UNQUALIFIED");
        assert!(a["result"]["deadline_worst_width_cf"].is_null());
    }
}
