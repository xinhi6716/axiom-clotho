//! Post-forecast paired endpoint score ledger, keyed independently of forecasts.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::repeat_macro_score::{aggregate_paired, MacroMetrics, MacroWeighting, PairedRepeatScore, RepeatKey, RepeatMetric};
use clotho_core::repeat_point_score::score_point;
use serde::Deserialize;
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    bins: usize,
    uniform_mixture: f64,
    weighting: String,
    expected: Vec<Identity>,
    rows: Vec<Observed>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    group: String,
    device: String,
    ordinal: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    key: Identity,
    observed: usize,
    candidate: Vec<f64>,
    control: Vec<f64>,
}

impl Identity {
    fn key(&self) -> RepeatKey<'_> {
        RepeatKey { group: &self.group, device: &self.device, ordinal: self.ordinal }
    }
}

fn metric(p: &[f64], y: usize, bins: usize, mixture: f64) -> Result<RepeatMetric> {
    if p.len()!=bins {
        return Err("Endpoint PMF length differs from frozen roster".into());
    }
    let x = score_point(p,y,mixture)?;
    Ok(RepeatMetric { raw_rps:x.raw_rps,smoothed_nll:x.smoothed_nll,raw_zero:x.raw_zero })
}

fn data(x: &MacroMetrics) -> Value {
    json!({"raw_rps":x.raw_rps,"smoothed_nll":x.smoothed_nll,"raw_zero_rate":x.raw_zero_rate})
}

pub(super) fn run(opts: &HashMap<String,String>) -> Result<()> {
    if opts.keys().any(|k| !["--input","--out"].contains(&k.as_str())) {
        return Err("Unknown repeat score option".into());
    }
    let r: Request = read_json(Path::new(required(opts,"--input")?))?;
    if r.schema!="clotho-repeat-endpoint-paired-request-v1" || !(3..=256).contains(&r.bins) {
        return Err("Invalid repeat paired scoring schema or class count".into());
    }
    let mode = match r.weighting.as_str() {
        "equal_device" => MacroWeighting::EqualDevice,
        "equal_group" => MacroWeighting::EqualGroup,
        _ => return Err("Weighting must be equal_device or equal_group".into()),
    };
    let expected:Vec<_>=r.expected.iter().map(Identity::key).collect();
    let mut rows=Vec::with_capacity(r.rows.len());
    for x in &r.rows {
        rows.push(PairedRepeatScore {
            key:x.key.key(),
            candidate:Some(metric(&x.candidate,x.observed,r.bins,r.uniform_mixture)?),
            control:Some(metric(&x.control,x.observed,r.bins,r.uniform_mixture)?),
        });
    }
    let x=aggregate_paired(&rows,&expected,mode)?;
    let v=json!({
        "schema":"clotho-repeat-endpoint-paired-report-v1","bins":r.bins,
        "uniform_mixture":r.uniform_mixture,"weighting":r.weighting,
        "groups":x.groups,"devices":x.devices,"repeats":x.repeats,
        "candidate_raw_zero_count":x.candidate_raw_zero_count,"control_raw_zero_count":x.control_raw_zero_count,
        "candidate":data(&x.candidate),"control":data(&x.control),"delta":data(&x.delta),
    });
    create_file(Path::new(required(opts,"--out")?), &serde_json::to_vec(&v)?)
}
