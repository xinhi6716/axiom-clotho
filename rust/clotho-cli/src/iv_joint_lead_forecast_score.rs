//! Score a delayed hard current interval against the frozen forecast, never rounded display bounds.
use super::{create_file,iv_joint_lead_forecast::{Forecast,Mode,Query},iv_joint_lead_plan::Plane,
    iv_shared_lead_tree_score::read_frozen,iv_square_transfer_command::{band,same},repeat_endpoint_command::read_json,
    required,Result};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

#[derive(Deserialize)]
struct Replay { schema:String,query:Value }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held { schema:String,case_id:String,plane:Plane,prediction_sha256:String,qualified:bool,observation:Observation }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation { query_v:f64,current_a:[f64;2] }

pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&k!="--prediction"){
        return Err("Unknown delayed current forecast option".into());
    }
    let raw=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let r:Replay=serde_json::from_slice(&raw)?;
    let h:Held=read_json(Path::new(required(opts,"--input")?))?;
    if r.schema!=m.schema("issued") || h.schema!=m.schema("observed")
        || h.prediction_sha256!=format!("{:x}",Sha256::digest(&raw)) {
        return Err("Wrong current forecast schema or prediction fingerprint".into());
    }
    let q=Query::decode(m,r.query)?;
    let (case,plane,query_v)=q.identity();
    if case!=h.case_id || plane!=&h.plane || !same(query_v,h.observation.query_v){
        return Err("Wrong case, measurement identity or frozen voltage coordinate".into());
    }
    let (issued,f)=q.build()?;
    if serde_json::to_vec(&issued)?!=raw {
        return Err("Expected original current forecast bytes".into());
    }
    let b=band(h.observation.current_a)?;
    let relation=if !h.qualified { "hold".to_owned() } else {
        match f {
            Forecast::Registered(p)=>match p.score(b)? {
                Some(true)=>"intersects_support",Some(false)=>"outside_support",None=>"hold",
            }.to_owned(),
            Forecast::Terminal(p)=>p.score_current(b)?.as_str().to_owned(),
        }
    };
    let out=json!({"schema":m.schema("scored"),"case_id":h.case_id,
        "prediction_sha256":h.prediction_sha256,"score":{"relation":relation},
        "scope":"Original issue and exact voltage identity are checked; the receipt does not prove acquisition time, provenance or external qualification."});
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&out)?)
}
