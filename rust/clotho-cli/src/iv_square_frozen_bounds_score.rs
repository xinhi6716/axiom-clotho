//! Held records are scored only at the exact issued case and measurement coordinates.
use super::{create_file,iv_shared_lead_tree_score::read_frozen,iv_square_frozen_bounds_command::{Mode,Query},
    repeat_endpoint_command::read_json,required,Result};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

#[derive(Deserialize)]
struct Replay{schema:String,query:Value}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held<T>{schema:String,case_id:String,prediction_sha256:String,qualified:bool,observation:T}
fn verify<T>(b:&[u8],h:&Held<T>,m:Mode)->Result<Query>{
    let r:Replay=serde_json::from_slice(b)?;
    if r.schema!=m.schema("issued")||h.schema!=m.schema("observed")||h.prediction_sha256!=format!("{:x}",Sha256::digest(b)){
        return Err("Frozen square held schema or prediction fingerprint differs".into());
    }
    let q=Query::decode(m,r.query)?;
    if q.case()!=h.case_id||serde_json::to_vec(&q.issue()?)?!=b{return Err("Expected the original canonical frozen square issue".into());}
    Ok(q)
}
fn result<T>(m:Mode,h:&Held<T>,content:Value)->Value{
    json!({"schema":m.schema("scored"),"case_id":h.case_id,"prediction_sha256":h.prediction_sha256,
        "score":content,"provenance":"Fingerprint binds binary data, not setup, reference stability or acquisition chronology."})
}
fn relation(x:Option<bool>)->&'static str {match x{Some(true)=>"intersects_support",Some(false)=>"outside_support",None=>"hold"}}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&k!="--prediction"){return Err("Unknown frozen square score option".into());}
    let b=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let p=Path::new(required(opts,"--input")?);
    let x=match m{Mode::Relative=>score_relative(p,&b)?,Mode::Derivative=>score_derivative(p,&b)?,Mode::Short=>score_short(p,&b)?};
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&x)?)
}

use super::iv_square_transfer_command::{band,same};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RelativeHeld{sides:[f64;5],actual_density:f64,contrast_v:[f64;2]}
fn score_relative(p:&Path,b:&[u8])->Result<Value>{
    let m=Mode::Relative;let h:Held<RelativeHeld>=read_json(p)?;
    let Query::Relative(q)=verify(b,&h,m)? else{return Err("Wrong relative-contrast issue".into())};
    let o=&h.observation;
    if !same(o.actual_density,q.config.actual_density)||!o.sides.into_iter().zip(q.config.sides).all(|(a,b)|same(a,b)){
        return Err("Relative held contrast uses a different signed density or side roster".into());
    }
    let obs=band(o.contrast_v)?;
    let x=if h.qualified{Some(q.config.model()?.score_contrast_band(obs)?)}else{None};
    Ok(result(m,&h,json!({"relation":relation(x.as_ref().and_then(|s|s.intersects)),
        "observed_contained":x.as_ref().and_then(|s|s.observed_contained),"graph_contained":x.as_ref().and_then(|s|s.graph_contained),
        "scope":"Exact signed stencil compatibility; no individual absolute voltage."})))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DerivativeHeld{held_side:f64,readings:Vec<DerivativeReading>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DerivativeReading{index:usize,port_v:f64,current_a:[f64;2]}
fn score_derivative(p:&Path,b:&[u8])->Result<Value>{
    let m=Mode::Derivative;let h:Held<DerivativeHeld>=read_json(p)?;
    let Query::Derivative(q)=verify(b,&h,m)? else{return Err("Wrong derivative forecast issue".into())};
    let o=&h.observation;
    if !same(o.held_side,q.config.held_side)||o.readings.is_empty()||o.readings.len()>q.config.query_port_v.len(){
        return Err("Held side or terminal-voltage roster differs".into());
    }
    let f=q.config.model()?;let mut old=None;let mut result_rows=Vec::new();
    for x in &o.readings{
        if old.is_some_and(|j|j>=x.index)||!q.config.query_port_v.get(x.index).is_some_and(|v|same(*v,x.port_v)){
            return Err("Use registered terminal coordinates in issued index order".into());
        }
        old=Some(x.index);
        let v=band(x.current_a)?;
        let s=if h.qualified{f.score_current_band(x.index,v)?}else{None};
        result_rows.push(json!({"index":x.index,"port_v":x.port_v,"relation":relation(s)}));
    }
    Ok(result(m,&h,json!({"readings":result_rows,"scope":"Exact score at matched terminal voltage; each result is marginal, not a common hidden trajectory proof."})))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShortHeld{frequency_hz:f64,readings:Vec<ShortReading>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShortReading{index:usize,held_side:f64,measured:[f64;2]}
fn score_short(p:&Path,b:&[u8])->Result<Value>{
    let m=Mode::Short;let h:Held<ShortHeld>=read_json(p)?;
    let Query::Short(q)=verify(b,&h,m)? else{return Err("Wrong uncertain-short forecast issue".into())};
    let o=&h.observation;
    if !same(o.frequency_hz,q.config.frequency_hz)||!(1..=2).contains(&o.readings.len()){
        return Err("One or two held values at the registered frequency are required".into());
    }
    for (i,s) in o.readings.iter().enumerate(){
        if !s.measured.iter().all(|v|v.is_finite())||!q.config.held_sides.get(s.index).is_some_and(|v|same(*v,s.held_side))
            ||(i>0&&o.readings[i-1].index>=s.index){return Err("Held short-spectrum coordinates differ or are out of order".into());}
    }
    let f=q.config.model()?;let r=&o.readings[0];
    let x=if !h.qualified{None}else if let Some(s)=o.readings.get(1){f.score_pair(r.index,r.measured,s.index,s.measured)?}
        else{f.score_held(r.index,r.measured)?};
    Ok(result(m,&h,json!({"relation":relation(x),"joint_same_short_witness":o.readings.len()==2&&x==Some(true),
        "scope":"Exact common SHORT consistency at the frozen frequency and geometry. Source-only optional fourth measurement is never held data."})))
}
