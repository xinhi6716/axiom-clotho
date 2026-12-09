//! Exact measured-port target checks on canonical frozen issues.
use super::{create_file,iv_shared_lead_tree_score::read_frozen,iv_square_transfer_command::{Mode,Query,band,same},
    repeat_endpoint_command::read_json,required,Result};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

#[derive(Deserialize)]
struct Replay{schema:String,query:Value}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held<T>{schema:String,prediction_sha256:String,case_id:String,qualified:bool,observation:T}
fn replay<T>(m:Mode,h:&Held<T>,data:&[u8])->Result<Query>{
    let r:Replay=serde_json::from_slice(data)?;
    if r.schema!=m.schema("issued")||h.schema!=m.schema("observed")||h.prediction_sha256!=format!("{:x}",Sha256::digest(data)){
        return Err("Wrong measured-port held schema or prediction fingerprint".into());
    }
    let q=Query::decode(m,r.query)?;
    if q.id()!=h.case_id||serde_json::to_vec(&q.issue()?)?!=data{return Err("Expected canonical measured-port issue in the same registered case".into());}
    Ok(q)
}
fn answer<T>(m:Mode,h:&Held<T>,score:Value)->Value{
    json!({"schema":m.schema("scored"),"case_id":h.case_id,"prediction_sha256":h.prediction_sha256,
        "score":score,"provenance":"Hash binds bytes, not physical qualification or acquisition order."})
}
fn relation(x:Option<bool>)->&'static str {
    match x{Some(true)=>"intersects_support",Some(false)=>"outside_support",None=>"hold"}
}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&k!="--prediction"){return Err("Unknown measured-port scoring option".into());}
    let bytes=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let input=Path::new(required(opts,"--input")?);
    let result=match m{Mode::Port=>score_port(input,&bytes)?,Mode::Short=>score_short(input,&bytes)?};
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&result)?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PortHeld{held_side:f64,readings:Vec<PortReading>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PortReading{index:usize,port_v:f64,current_a:[f64;2]}
fn score_port(input:&Path,bytes:&[u8])->Result<Value>{
    let m=Mode::Port;let h:Held<PortHeld>=read_json(input)?;
    let Query::Port(q)=replay(m,&h,bytes)? else {return Err("Wrong registered port issue".into())};
    let o=&h.observation;
    if !same(o.held_side,q.config.held_side)||o.readings.is_empty()||o.readings.len()>q.config.query_port_v.len(){
        return Err("Held side or selected voltage roster differs".into());
    }
    let f=q.config.model()?;let mut old=None;let mut out=Vec::new();
    for v in &o.readings {
        if old.is_some_and(|j|j>=v.index)||!q.config.query_port_v.get(v.index).is_some_and(|p|same(*p,v.port_v)){
            return Err("Select held targets in issued order using exact registered port voltage".into());
        }
        old=Some(v.index);
        let b=band(v.current_a)?;
        let x=if h.qualified{f.score_current_band(v.index,b)?}else{None};
        out.push(json!({"index":v.index,"port_v":v.port_v,"relation":relation(x)}));
    }
    Ok(answer(m,&h,json!({"readings":out,"scope":"Exact conditional signed current bands, using frozen reference fit and held voltage roster, not refitting to measured current."})))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShortHeld{frequency_hz:f64,readings:Vec<ShortReading>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShortReading{index:usize,held_side:f64,measured:[f64;2]}
fn score_short(input:&Path,bytes:&[u8])->Result<Value>{
    let m=Mode::Short;let h:Held<ShortHeld>=read_json(input)?;
    let Query::Short(q)=replay(m,&h,bytes)? else {return Err("Wrong short-spectrum issue".into())};
    let o=&h.observation;
    if !same(o.frequency_hz,q.config.frequency_hz)||!(1..=2).contains(&o.readings.len()){
        return Err("Scoring requires one or two held points at the issued frequency".into());
    }
    for (i,s) in o.readings.iter().enumerate(){
        if !s.measured.iter().all(|x|x.is_finite())||!q.config.held_sides.get(s.index).is_some_and(|v|same(*v,s.held_side))
            ||(i!=0&&o.readings[i-1].index>=s.index){
            return Err("Held side, index order, or finite measured complex point differs".into());
        }
    }
    let f=q.config.model()?;
    let r=&o.readings[0];
    let x=if !h.qualified{None}else if let Some(s)=o.readings.get(1){f.score_pair(r.index,r.measured,s.index,s.measured)?}
        else{f.score_held(r.index,r.measured)?};
    Ok(answer(m,&h,json!({"relation":relation(x),"joint_same_source_disk_witness":o.readings.len()==2&&x==Some(true),
        "scope":"Exact membership for one measured complex point; two points require one common source triple."})))
}
