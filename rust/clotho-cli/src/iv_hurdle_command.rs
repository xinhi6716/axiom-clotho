//! Train and predict the first sampled hit (including initial hit and no-hit).
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{iv_hurdle_anchors::{fit_anchors,validate_anchors,HurdleAnchor,HurdleRow},
    iv_hurdle_kernel::anchor_weights,iv_hurdle_predict::predict_hurdle,iv_shape_basis::canonical_shape_id};
use serde::{Deserialize,Serialize};
use std::{collections::{BTreeSet,HashMap},path::Path};

pub(super) const ARMS:[&str;5]=["pooled","common_kernel","gate_only","tail_only","hurdle"];
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Train {schema_version:String,endpoint_id:String,bins:usize,gate_bandwidth:f64,tail_bandwidth:f64,rows:Vec<Row>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {group_id:String,device_id:String,x:f64,counts:Vec<u32>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct State {schema_version:String,endpoint_id:String,bins:usize,gate_bandwidth:f64,tail_bandwidth:f64,anchors:Vec<Anchor>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Anchor {x:f64,masses:Vec<f64>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {schema_version:String,endpoint_id:String,rows:Vec<Q>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Q {device_id:String,x:f64}
#[derive(Serialize)]
struct Device {device_id:String,outside_support:bool,arms:Vec<Arm>}
#[derive(Serialize)]
struct Arm {name:&'static str,pmf:Vec<f64>,tail_fallback:bool}
#[derive(Serialize)]
struct Output {schema_version:&'static str,endpoint_id:String,bins:usize,rows:Vec<Device>}

fn design(endpoint:&str,gate:f64,tail:f64)->Result<()> {
    if !canonical_shape_id(endpoint) {return Err("Invalid acquisition endpoint identity".into());}
    anchor_weights(&[0.0],0.0,Some(gate))?;
    anchor_weights(&[0.0],0.0,Some(tail))?;
    Ok(())
}
fn fit(r:Train)->Result<State> {
    if r.schema_version!="clotho.iv_hurdle_training.v1" {return Err("Unknown acquired hurdle training schema".into());}
    design(&r.endpoint_id,r.gate_bandwidth,r.tail_bandwidth)?;
    let rows=r.rows.into_iter().map(|r|HurdleRow{device_id:r.device_id,group_id:r.group_id,x:r.x,counts:r.counts}).collect::<Vec<_>>();
    let anchors=fit_anchors(&rows,r.bins)?.into_iter().map(|a|Anchor{x:a.x,masses:a.masses}).collect();
    Ok(State{schema_version:"clotho.iv_hurdle_model.v1".into(),endpoint_id:r.endpoint_id,bins:r.bins,
        gate_bandwidth:r.gate_bandwidth,tail_bandwidth:r.tail_bandwidth,anchors})
}
fn predict(m:State,q:Query)->Result<Output> {
    if m.schema_version!="clotho.iv_hurdle_model.v1"||q.schema_version!="clotho.iv_hurdle_query.v1"||
        q.endpoint_id!=m.endpoint_id {return Err("Query must match the modeled acquisition aperture and threshold identity".into());}
    design(&m.endpoint_id,m.gate_bandwidth,m.tail_bandwidth)?;
    let anchors=m.anchors.into_iter().map(|a|HurdleAnchor{x:a.x,masses:a.masses}).collect::<Vec<_>>();
    let bins=validate_anchors(&anchors)?;
    if bins!=m.bins||!(1..=4096).contains(&q.rows.len())||
        q.rows.len().saturating_mul(bins).saturating_mul(anchors.len())>150_000 {
        return Err("Hurdle geometry prediction roster outside budget".into());
    }
    let h=Some(m.gate_bandwidth);let t=Some(m.tail_bandwidth);
    let configs=[(None,None),(t,t),(h,None),(None,t),(h,t)];
    let mut rows=Vec::new();let mut seen=BTreeSet::new();
    for d in q.rows {
        if !canonical_shape_id(&d.device_id)||!seen.insert(d.device_id.clone()) {return Err("Repeated or invalid acquired hurdle query identity".into());}
        let mut arms=Vec::new();let mut outside_support=false;
        for (name,(a,b)) in ARMS.into_iter().zip(configs) {
            let p=predict_hurdle(&anchors,d.x,a,b)?;
            outside_support=p.outside_support;
            arms.push(Arm{name,pmf:p.pmf,tail_fallback:p.tail_fallback});
        }
        rows.push(Device{device_id:d.device_id,outside_support,arms});
    }
    Ok(Output{schema_version:"clotho.iv_hurdle_prediction.v1",endpoint_id:m.endpoint_id,bins,rows})
}
pub(super) fn run(opts:&HashMap<String,String>,mode:&str)->Result<()> {
    let allowed=if mode=="fit-iv-hurdle" {&["--input","--out"][..]} else {&["--artifact","--query","--out"][..]};
    if opts.keys().any(|k|!allowed.contains(&k.as_str())) {return Err("Unknown acquired hurdle option".into());}
    let b=if mode=="fit-iv-hurdle" {serde_json::to_vec(&fit(read_json(Path::new(required(opts,"--input")?))?)?)?}
       else {serde_json::to_vec(&predict(read_json(Path::new(required(opts,"--artifact")?))?,
           read_json(Path::new(required(opts,"--query")?))?)?)?};
    create_file(Path::new(required(opts,"--out")?),&b)
}
