//! Plan a prospective physical-unit ADC; no packet or future observation is read.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_pinned_forecast_adc::{plan_pinned_forecast_adc, PinnedAdcPartition};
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
}
fn wire(p: &PinnedAdcPartition) -> Value {
    let sections:Vec<_>=p.sections.iter().map(|s|json!({
        "code":s.code,"probe_range_cf":s.probe_range_cf,"target_range_cf":s.target_range_cf,"witnesses_cf":s.witnesses_cf
    })).collect();
    json!({"cut_basis":p.cut_basis,"cuts_cf":p.cuts_cf,"worst_width_cf":p.worst_width_cf,"sections":sections})
}
fn report(q: &Query) -> Result<Value> {
    if q.schema != "clotho.iv-pinned-forecast-adc-query.v1" || !valid_id(&q.case_id) {
        return Err("Wrong physical ADC schema or case ID".into());
    }
    let p = plan_pinned_forecast_adc(
        q.times,
        q.pins,
        q.rate,
        q.error,
        q.bins,
        q.design_time,
        q.issue_time,
        q.qualified,
        q.guaranteed_timely,
    )?;
    // An unqualified request may contain values not known by design time.
    // The HOLD must not echo them as if they belonged to the visible prefix.
    let visible_query = q.qualified.then_some(q);
    Ok(
        json!({"schema":"clotho.iv-pinned-forecast-adc-plan.v1","case_id":q.case_id,"query":visible_query,
        "result":{"status":p.status,"cold_probe_cf":p.cold_probe_cf,"cold_target_cf":p.cold_target_cf,
        "analog_worst_width_cf":p.analog_worst_width_cf,"analog_witnesses_cf":p.analog_witnesses_cf,
        "pigeonhole_interval_cf":p.pigeonhole_interval_cf,"optimal":p.optimal.as_ref().map(wire),
        "uniform":p.uniform.as_ref().map(wire),"deadline_worst_width_cf":p.deadline_worst_width_cf},
        "scope":"Both endpoint pins, a hard Lipschitz rate and independent signed error bounds must be known by design, before the nonperturbing probe. These are not estimated from the waveform. All four times are on a common clock. The target is strictly after issue; the right pin is an external prior, never a future reading. Raw ADC Y=z(probe)+e. The ascending end bins saturate and either adjacent code is possible at a cut. The uniform comparator uses the same bins and signed error midpoint on the feasible noiseless probe range. If the probe is fixed, cuts divide its raw noise support; if raw is also fixed, all distinct cuts lie outside support above it at one-signal-unit increments, so only code zero is reachable. This convention sets no hardware resolution. Witnesses [probe,target,raw] are in the physical signal unit. Missing or late receipt cannot narrow the cold range. Binary continued fractions [negative,[terms]] are exact for the binary64 inputs. No device, threshold-programmability or delivery claim."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown physical ADC option".into());
    }
    let q: Query = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    let out = report(&q)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn physical_plan_is_label_free_and_codes_in_raw_signal_units() {
        let v = json!({"schema":"clotho.iv-pinned-forecast-adc-query.v1","case_id":"bridge01","times":[2.0,2.75,3.0,4.0],
            "pins":[2.0,3.0],"rate":1.0,"error":[-0.0625,0.0625],"bins":2,"design_time":2.0,
            "issue_time":2.875,"qualified":true,"guaranteed_timely":false});
        for field in [
            "raw_probe",
            "observed_code",
            "future_label",
            "post_issue_pin",
        ] {
            let mut bad = v.clone();
            bad[field] = json!(1);
            assert!(serde_json::from_value::<Query>(bad).is_err());
        }
        let j = report(&serde_json::from_value(v.clone()).unwrap()).unwrap();
        assert_eq!(
            j["result"]["optimal"]["cuts_cf"][0],
            json!([false, ["10", "10"]])
        );
        assert_eq!(
            j["result"]["deadline_worst_width_cf"],
            json!([false, ["1"]])
        );
        // Explicitly reject an attempt to reinterpret scoring after the target as pre-issue design.
        let mut late = v;
        late["issue_time"] = json!(3.0);
        assert!(report(&serde_json::from_value(late).unwrap()).is_err());
    }
    #[test]
    fn unqualified_design_cannot_echo_replaced_pins_or_error_bounds() {
        let mut q = Query {
            schema: "clotho.iv-pinned-forecast-adc-query.v1".into(),
            case_id: "same-case".into(),
            times: [0., 1., 2., 3.],
            pins: [0., 1.],
            rate: 2.,
            error: [-1., 0.],
            bins: 3,
            design_time: 0.,
            issue_time: 1.5,
            qualified: false,
            guaranteed_timely: false,
        };
        let first = report(&q).unwrap();
        assert_eq!(first["result"]["status"], "HOLD_UNQUALIFIED");
        assert!(first["query"].is_null());
        q.pins = [123., -456.];
        q.rate = 0.;
        q.error = [20., 25.];
        q.guaranteed_timely = true;
        let second = report(&q).unwrap();
        assert_eq!(
            serde_json::to_vec(&first).unwrap(),
            serde_json::to_vec(&second).unwrap()
        );
        q.qualified = true;
        let qualified = report(&q).unwrap();
        assert_eq!(qualified["result"]["status"], "HOLD_INFEASIBLE_PINS");
        assert_eq!(qualified["query"]["pins"], json!([123., -456.]));
    }
}
