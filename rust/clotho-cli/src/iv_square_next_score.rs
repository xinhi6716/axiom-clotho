//! Delayed measurements bound to the original canonical issue and exact coordinates.
use super::{create_file,iv_shared_lead_tree_score::read_frozen,iv_square_next_command::{relative,Context,Mode,Query},
    iv_square_transfer_command::{band,same},repeat_endpoint_command::read_json,required,Result};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};
#[derive(Deserialize)]
struct Replay{schema:String,query:Value}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held<T>{schema:String,case_id:String,prediction_sha256:String,qualified:bool,observation:T}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BridgeObs{sides:[f64;5],actual_density:f64,bridge_id:String,difference_v:[f64;2],contrast_v:[f64;2]}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DcPoint{port_v:f64,current_a:[f64;2]}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DcObs{held_side:f64,points:Vec<DcPoint>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShortObs{frequency_hz:f64,held_sides:Vec<f64>,bands:Vec<[f64;2]>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TransferObs{held_context:Context,held_side:f64,held_density:f64,voltage:[f64;2]}
fn verify<T>(b:&[u8],h:&Held<T>,m:Mode)->Result<Query>{
    let r:Replay=serde_json::from_slice(b)?;
    if r.schema!=m.schema("issued")||h.schema!=m.schema("observed")||h.prediction_sha256!=format!("{:x}",Sha256::digest(b)){
        return Err("Wrong square schema or issue fingerprint".into());
    }
    let q=Query::decode(m,r.query)?;
    if q.case_id()!=h.case_id||serde_json::to_vec(&q.issue()?)?!=b{return Err("Expected original canonical square issue and role".into());}
    Ok(q)
}
fn same_array(a:&[f64],b:&[f64])->bool{a.len()==b.len()&&a.iter().zip(b).all(|(x,y)|same(*x,*y))}
fn relation(x:Option<bool>)->&'static str{match x{Some(true)=>"intersects_support",Some(false)=>"outside_support",None=>"hold"}}
fn output<T>(m:Mode,h:&Held<T>,score:Value)->Result<Value>{
    Ok(json!({"schema":m.schema("scored"),"case_id":h.case_id,"prediction_sha256":h.prediction_sha256,"score":score,
        "provenance":"Exact bytes and declared coordinates are bound; this is not a proof of lab chronology or independence."}))
}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&k!="--prediction"){return Err("Unknown delayed square score option".into());}
    let b=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let p=Path::new(required(opts,"--input")?);
    let x=match m{
        Mode::Bridge=>{
            let h:Held<BridgeObs>=read_json(p)?;
            let Query::Bridge(q)=verify(&b,&h,m)? else {return Err("Wrong bridge issue".into())};
            let o=&h.observation;
            if !same_array(&o.sides,&q.config.sides)||!same(o.actual_density,q.config.actual_density){return Err("Different registered bridge density or sides".into());}
            let d=band(o.difference_v)?;let c=band(o.contrast_v)?;
            let f=q.config.model()?;
            let (status,range,hit)=if h.qualified{
                let u=f.condition_selected(&o.bridge_id,d)?;
                let hit=u.score_contrast_band(c)?.intersects;
                (Some(format!("{:?}",u.status)),u.contrast_v.map(relative),hit)
            }else{(None,None,None)};
            output(m,&h,json!({"relation":relation(hit),"condition_status":status,"conditioned_contrast_v":range}))?
        }
        Mode::Dc=>{
            let h:Held<DcObs>=read_json(p)?;
            let Query::Dc(q)=verify(&b,&h,m)? else {return Err("Wrong DC issue".into())};
            let o=&h.observation;
            if !same(o.held_side,q.config.held_side)||!same_array(&o.points.iter().map(|x|x.port_v).collect::<Vec<_>>(),&q.config.query_port_v){
                return Err("Different DC held side or terminal-voltage roster".into());
            }
            let f=q.config.model()?;
            let rows=o.points.iter().enumerate().map(|(i,x)|->Result<Value>{let b=band(x.current_a)?;
                let hit=if h.qualified{f.score_current_band(i,b)?}else{None};
                Ok(json!({"port_v":x.port_v,"relation":relation(hit)}))
            }).collect::<Result<Vec<_>>>()?;
            output(m,&h,json!({"points":rows,"scope":"Marginal fifth-port support; not a joint fifth curve."}))?
        }
        Mode::Short=>{
            let h:Held<ShortObs>=read_json(p)?;
            let Query::Short(q)=verify(&b,&h,m)? else {return Err("Wrong SHORT issue".into())};
            let o=&h.observation;
            if !same(o.frequency_hz,q.config.frequency_hz)||!same_array(&o.held_sides,&q.config.held_sides)||o.bands.len()!=o.held_sides.len(){
                return Err("Different SHORT frequency, side order or target count".into());
            }
            let bs=o.bands.iter().map(|b|band(*b)).collect::<Result<Vec<_>>>()?;
            let hit=if h.qualified{q.config.model()?.score_same_short(&bs)?}else{None};
            output(m,&h,json!({"relation":relation(hit),"scope":"All held bands require one identical SHORT."}))?
        }
        Mode::Transfer=>{
            let h:Held<TransferObs>=read_json(p)?;
            let Query::Transfer(q)=verify(&b,&h,m)? else {return Err("Wrong transfer issue".into())};
            let o=&h.observation;
            if o.held_context!=q.config.held_context||!same(o.held_side,q.config.held_side)||!same(o.held_density,q.config.held_density){
                return Err("Different transfer state, plane, side or attained density".into());
            }
            let b=band(o.voltage)?;
            let hit=if h.qualified{q.config.model()?.overlaps(b)?}else{None};
            output(m,&h,json!({"relation":relation(hit)}))?
        }
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&x)?)
}
