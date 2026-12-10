//! Preissue forecast-aware threshold plan; no packet, target label or waveform is read.
use super::{create_file, iv_square_transfer_command::valid_id, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_forecast_adc_threshold::{plan_forecast_adc, ForecastAdcPartition};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Query { schema:String,case_id:String,s:f64,error:[f64;2],bins:usize,qualified:bool,guaranteed_timely:bool }
fn wire(p: &ForecastAdcPartition) -> Value {
    let sections:Vec<_>=p.sections.iter().map(|s| json!({"code":s.code,"u_range_cf":s.u_range_cf,
        "target_range_cf":s.target_range_cf,"witnesses_cf":s.witnesses_cf})).collect();
    json!({"cuts_cf":p.cuts_cf,"worst_width_cf":p.worst_width_cf,"sections":sections})
}
fn issue(q: &Query) -> Result<Value> {
    if q.schema!="clotho.iv-forecast-adc-threshold-query.v1" || !valid_id(&q.case_id) {
        return Err("Wrong prospective ADC threshold schema or case ID".into());
    }
    let p=plan_forecast_adc(q.s,q.error,q.bins,q.qualified,q.guaranteed_timely)?;
    Ok(json!({"schema":"clotho.iv-forecast-adc-threshold-plan.v1","case_id":q.case_id,"query":q,
        "result":{"status":p.status,"cold_target_cf":p.cold_target_cf,"analog_worst_width_cf":p.analog_worst_width_cf,
        "analog_witnesses_cf":p.analog_witnesses_cf,"pigeonhole_interval_cf":p.pigeonhole_interval_cf,
        "optimal":p.optimal.as_ref().map(wire),"uniform":p.uniform.as_ref().map(wire),"deadline_worst_width_cf":p.deadline_worst_width_cf},
        "scope":"Normalized absolutely continuous |z'|<=1 bridge; z(t)=t on [0,2]. The pin z(4)=3 is known independently before issue, not a retrospective observation. At p=2+s<3 a nonperturbing probe yields Y=p-z(p)+e. e lies in the stated signed interval independently of the path. Sections forecast z(3) for attained codes delivered at issue before 3; missing or uncertain delivery retains the cold target range. Closed ties admit either code and end bins saturate. Uniform bins divide the noiseless deficit range after the same midpoint correction. Endpoint witnesses are [U,V,W,Y] in lower-target, upper-target order. All *_cf scalars encode [negative,[binary continued-fraction terms]]. No physical qualification, calibration, acquisition, device result, or delivery guarantee is inferred."}))
}
pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k| k!="--input" && k!="--out") {return Err("Unknown prospective ADC option".into());}
    let q:Query=serde_json::from_slice(&read_frozen(Path::new(required(opts,"--input")?))?)?;
    let plan=issue(&q)?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&plan)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn plan_not_retrospective_label_or_observed_code() {
        let v=json!({"schema":"clotho.iv-forecast-adc-threshold-query.v1","case_id":"future01","s":0.75,
            "error":[-0.0625,0.0625],"bins":2,"qualified":true,"guaranteed_timely":false});
        for k in ["target","observed_code","measured_right_pin","post_target_metadata"] {
            let mut bad=v.clone(); bad[k]=json!(0); assert!(serde_json::from_value::<Query>(bad).is_err());
        }
        let p=issue(&serde_json::from_value(v).unwrap()).unwrap();
        assert_eq!(p["result"]["optimal"]["worst_width_cf"],json!([false,["0","1","100","11"]]));
        assert_eq!(p["result"]["deadline_worst_width_cf"],json!([false,["1"]]));
        assert_eq!(p["result"]["optimal"]["sections"][0]["witnesses_cf"].as_array().unwrap().len(),2);
    }
}
