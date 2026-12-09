//! Verify canonical issued bytes and score independent held records, without refitting.
use super::{create_file,iv_square_geometry_command::{Mode,Query},iv_shared_lead_tree_score::read_frozen,
    repeat_endpoint_command::read_json,required,Result};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

#[derive(Deserialize)]
struct Replay {schema:String,query:Value}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held<T> {
    schema:String,case_id:String,prediction_sha256:String,qualified:bool,observation:T,
}
fn verified<T>(bytes:&[u8],h:&Held<T>,m:Mode)->Result<Query>{
    let hash=format!("{:x}",Sha256::digest(bytes));
    let r:Replay=serde_json::from_slice(bytes)?;
    if r.schema!=m.schema("issued")||h.schema!=m.schema("observed")||h.prediction_sha256!=hash {
        return Err("Wrong geometry observation schema or prediction fingerprint".into());
    }
    let q=Query::decode(m,r.query)?;
    if q.id()!=h.case_id {return Err("Held case differs from prospectively issued case".into());}
    if serde_json::to_vec(&q.issue()?)?!=bytes{return Err("Expected canonical original geometry forecast".into());}
    Ok(q)
}
fn checked_band(b:[f64;2])->Result<[f64;2]>{
    if b[0].is_finite()&&b[1].is_finite()&&b[0]<=b[1]{Ok(b)}else{Err("Expected a finite ordered hard observation band".into())}
}
fn report(m:Mode,case_id:String,hash:String,scope:&str,relation:&str)->Value {
    json!({"schema":m.schema("scored"),"case_id":case_id,"prediction_sha256":hash,
        "score":{"relation":relation,"scope":scope},
        "provenance":"SHA256 binds issued bytes, not metrology qualification or chronology."})
}
fn relation(b:Option<bool>)->&'static str {
    match b{Some(true)=>"intersects_support",Some(false)=>"outside_support",None=>"hold"}
}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&k!="--prediction"){return Err("Unknown geometry scoring option".into());}
    let bytes=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let input=Path::new(required(opts,"--input")?);
    let result=score(m,input,&bytes)?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&result)?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LeadHeld {held_side:f64,held_current_a:f64,voltage_v:Option<[f64;2]>,lead_correction_v:Option<[f64;2]>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SmoothHeld {actual_density:f64,readings:Vec<SmoothReading>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SmoothReading {index:usize,side:f64,voltage_v:[f64;2]}

fn same(x:f64,y:f64)->bool{x.to_bits()==y.to_bits()}
fn score_lead(input:&Path,bytes:&[u8])->Result<Value>{
    let m=Mode::Lead;
    let h:Held<LeadHeld>=read_json(input)?;
    let Query::Lead(q)=verified(bytes,&h,m)? else {return Err("Expected common-lead issue".into())};
    let o=&h.observation;
    if !same(q.config.held_side,o.held_side)||!same(q.config.held_current_a,o.held_current_a){
        return Err("Held side or signed current differs from the issued model".into());
    }
    let v=o.voltage_v.map(checked_band).transpose()?;
    let correction=o.lead_correction_v.map(checked_band).transpose()?;
    if v.is_none()&&correction.is_none(){return Err("A held voltage or separately observed lead correction is required".into());}
    let s=if h.qualified{q.config.model()?.score_joint(v,correction)?}else{None};
    Ok(report(m,h.case_id,h.prediction_sha256,"One common lead correction must explain both held constraints when both are provided",relation(s)))
}
fn score_smooth(input:&Path,bytes:&[u8])->Result<Value>{
    let m=Mode::Smooth;
    let h:Held<SmoothHeld>=read_json(input)?;
    let Query::Smooth(q)=verified(bytes,&h,m)? else {return Err("Expected smooth geometry issue".into())};
    let o=&h.observation;
    let f=q.config.model()?;
    if !same(q.config.actual_density,o.actual_density)||o.readings.len()!=f.held_indices.len()
        || o.readings.iter().zip(&f.held_indices).any(|(r,&i)|r.index!=i||!same(r.side,q.config.sides[i])){
        return Err("Held geometry roster, order or signed achieved density differs".into());
    }
    let b=o.readings.iter().map(|r|checked_band(r.voltage_v)).collect::<Result<Vec<_>>>()?;
    let s=if h.qualified{f.score_held_bands(&b)?}else{None};
    Ok(report(m,h.case_id,h.prediction_sha256,"One held absolute voltage or one joint contrast witness; individual held readings may remain unbounded",relation(s)))
}

use clotho_core::iv_square_contact_crowding::ContactQuantity;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ContactHeld {held_sides:[f64;2],quantity:ContactField,resistance_ohm:[f64;2]}
#[derive(Deserialize)]
#[serde(rename_all="snake_case")]
enum ContactField {R4,R5,R4MinusR5}
fn score_contact(input:&Path,bytes:&[u8])->Result<Value>{
    let m=Mode::Contact;
    let h:Held<ContactHeld>=read_json(input)?;
    let Query::Contact(q)=verified(bytes,&h,m)? else {return Err("Expected contact-crowding issue".into())};
    let o=&h.observation;
    if !o.held_sides.into_iter().zip(q.config.held_sides).all(|(a,b)|same(a,b)){
        return Err("Held measured sides differ from issued contact protocol".into());
    }
    let qty=match o.quantity{ContactField::R4=>ContactQuantity::R4,ContactField::R5=>ContactQuantity::R5,ContactField::R4MinusR5=>ContactQuantity::R4MinusR5};
    let b=checked_band(o.resistance_ohm)?;
    let x=if h.qualified{q.config.model()?.score_band(qty,b)?}else{None};
    Ok(report(m,h.case_id,h.prediction_sha256,"Single selected resistance quantity. The contrast keeps one source witness; separate marginal scores cannot certify a joint pair.",relation(x)))
}

#[derive(Deserialize)]
#[serde(tag="quantity",rename_all="snake_case",deny_unknown_fields)]
enum CurrentHeld {
    Offset{offset:f64},
    Density{held_side:f64,actual_current_a:f64,density_a_per_side_squared:[f64;2]},
    Voltage{held_side:f64,actual_current_a:f64,voltage_v:[f64;2]},
}
fn score_current(input:&Path,bytes:&[u8])->Result<Value>{
    let m=Mode::Current;
    let h:Held<CurrentHeld>=read_json(input)?;
    let Query::Current(q)=verified(bytes,&h,m)? else {return Err("Expected signed current registration issue".into())};
    let model=q.config.model()?;
    let target=|side,current| -> Result<&super::iv_square_geometry_command::Target> {
        q.config.held_target.as_ref().filter(|t|same(side,t.held_side)&&same(current,t.actual_current_a))
          .ok_or_else(||"Held side or signed current differs from the registered target".into())
    };
    let (scope,x)=match h.observation{
        CurrentHeld::Offset{offset}=>{
            if !offset.is_finite(){return Err("Nonfinite held offset".into());}
            ("An independently measured exact offset, not a displayed algebraic endpoint",if h.qualified{model.contains_offset(offset)?}else{None})
        }
        CurrentHeld::Density{held_side,actual_current_a,density_a_per_side_squared}=>{
            let t=target(held_side,actual_current_a)?;
            let b=checked_band(density_a_per_side_squared)?;
            ("Separately observed signed density at the issued actual current",if h.qualified{model.score_density(t.held_side,t.actual_current_a,b)?}else{None})
        }
        CurrentHeld::Voltage{held_side,actual_current_a,voltage_v}=>{
            let t=target(held_side,actual_current_a)?;
            let src=t.inverse().ok_or("No affine source predictor was issued for this target")?;
            let b=checked_band(voltage_v)?;
            ("Held terminal voltage at the issued actual current; no extrapolation",if h.qualified{model.score_fourth_voltage(t.held_side,t.actual_current_a,&src,t.common_path(),b)?}else{None})
        }
    };
    Ok(report(m,h.case_id,h.prediction_sha256,scope,relation(x)))
}
fn score(m:Mode,input:&Path,bytes:&[u8])->Result<Value>{
    match m{
        Mode::Lead=>score_lead(input,bytes),Mode::Smooth=>score_smooth(input,bytes),
        Mode::Current=>score_current(input,bytes),Mode::Contact=>score_contact(input,bytes),
    }
}
