//! Validate issued exact reciprocal predictions without refitting to held readings.
use super::{
    create_file,
    iv_reciprocal_exact_command::{Mode,Query},
    iv_reciprocal_extended_command::{issue as issue_five, Query as FiveQuery, FIVE_ISSUED},
    iv_shared_lead_tree_score::read_frozen, repeat_endpoint_command::read_json,
    required,Result,
};
use clotho_core::iv_reciprocal_five_port::FivePortSupport;
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

const JOINT:&str="clotho.iv-reciprocal-five-joint-observed.v1";
const CONDITION:&str="clotho.iv-reciprocal-five-pair-observed.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema:String,
    prediction_sha256:String,
    branch_ids:Vec<String>,
    voltage_v:f64,
    common_qualified_path:bool,
    triple_s:Option<[f64;2]>,
    all_on_s:Option<[f64;2]>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JointHeld {
    schema:String,
    prediction_sha256:String,
    branch_ids:[String;3],
    voltage_v:f64,
    common_qualified_path:bool,
    pair_slot:usize,
    pair_s:Option<[f64;2]>,
    triple_s:Option<[f64;2]>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairOnly {
    schema:String,
    prediction_sha256:String,
    branch_ids:[String;3],
    voltage_v:f64,
    common_qualified_path:bool,
    pair_slot:usize,
    pair_s:Option<[f64;2]>,
}
impl From<PairOnly> for JointHeld {
    fn from(x:PairOnly)->Self { Self {schema:x.schema,prediction_sha256:x.prediction_sha256,
        branch_ids:x.branch_ids,voltage_v:x.voltage_v,common_qualified_path:x.common_qualified_path,
        pair_slot:x.pair_slot,pair_s:x.pair_s,triple_s:None} }
}
#[derive(Deserialize)]
struct Replay<T> {schema:String,query:T}

fn positive(b:[f64;2])->bool { b[0].is_finite()&&b[1].is_finite()&&b[0]>0.&&b[0]<=b[1] }
fn pack(x:FivePortSupport)->Value {
    json!({"lower":x.lower,"upper":x.upper,"lower_attained":x.lower_attained,"upper_attained":x.upper_attained})
}
fn score(bytes:&[u8],h:Held,mode:Mode)->Result<Value> {
    let hash=format!("{:x}",Sha256::digest(bytes));
    let artifact:Replay<Value>=serde_json::from_slice(bytes)?;
    if artifact.schema!=mode.schema("issued") || h.schema!=mode.schema("observed")
        || hash!=h.prediction_sha256 {
        return Err("Wrong frozen command schema or prediction fingerprint".into());
    }
    let q=Query::from_value(mode,artifact.query)?;
    let (ids,v)=q.identity();
    if ids!=h.branch_ids || v.to_bits()!=h.voltage_v.to_bits()
        || (mode==Mode::Four && h.triple_s.is_some()) || (mode!=Mode::Four && h.all_on_s.is_some())
        || h.triple_s.iter().chain(h.all_on_s.iter()).any(|b|!positive(*b)) {
        return Err("Wrong held target, band, or ordered port/bias binding".into());
    }
    if serde_json::to_vec(&q.issue()?)?!=bytes {
        return Err("Expected canonical exact reciprocal issued artifact bytes".into());
    }
    let band=h.triple_s.or(h.all_on_s);
    let result=match (h.common_qualified_path,band) {
        (true,Some(b))=>q.held(b)?, _=>None,
    };
    Ok(json!({"schema":mode.schema("scored"),"prediction_sha256":hash,"relation":match result {
        Some(true)=>"intersects_support",Some(false)=>"outside_support",None=>"hold_unvalidated"},
        "observed_triple_s":h.triple_s,"observed_all_on_s":h.all_on_s,
        "scope":"Frozen exact algebraic support; printed neighbors are not interchangeable with exact support. No fitting, sensing, or independent confirmation of acquisition chronology."}))
}

fn joint(bytes:&[u8],h:JointHeld,condition:bool)->Result<Value> {
    let hash=format!("{:x}",Sha256::digest(bytes));
    let artifact:Replay<FiveQuery>=serde_json::from_slice(bytes)?;
    let q=artifact.query;
    if artifact.schema!=FIVE_ISSUED || h.schema!=if condition {CONDITION} else {JOINT}
        || h.prediction_sha256!=hash || q.branch_ids!=h.branch_ids
        || q.voltage_v.to_bits()!=h.voltage_v.to_bits() || q.omitted_pair()!=Some(h.pair_slot)
        || h.pair_s.iter().chain(h.triple_s.iter()).any(|b|!positive(*b)) {
        return Err("Wrong frozen five-mask schema, fingerprint, named omitted pair, or held bands".into());
    }
    if serde_json::to_vec(&issue_five(&q)?)?!=bytes {
        return Err("Expected canonical five-mask issued artifact bytes".into());
    }
    let mut out=json!({"schema":if condition {"clotho.iv-reciprocal-five-pair-conditioned.v1"}
        else {"clotho.iv-reciprocal-five-joint-scored.v1"},"prediction_sha256":hash,
        "relation":"hold_unvalidated","pair_slot":h.pair_slot,
        "observed_pair_s":h.pair_s,"observed_triple_s":h.triple_s,
        "pair_intersects":null,"triple_intersects":null,"joint_intersects":null,
        "conditional_triple_s":null,"conditional_mutual_ohm":null,
        "scope":"The original five masks remain frozen. Conditioning uses the extra named pair only, never the triple. Joint scoring requires a single passive completion for both held bands."});
    if let (true,Some(pair),Some(f))=(h.common_qualified_path,h.pair_s,q.five_forecast()?) {
        if condition {
            if let Some(s)=f.condition_pair_band(pair)? {
                let hit=s.conditional_triple_s.is_some();
                out["relation"]=json!(if hit {"pair_conditioned"} else {"pair_outside_support"});
                out["pair_intersects"]=json!(hit);
                out["conditional_triple_s"]=json!(s.conditional_triple_s.map(pack));
                out["conditional_mutual_ohm"]=json!(s.mutual_ohm.map(pack));
            }
        } else if let Some(t)=h.triple_s {
            if let Some(s)=f.score_held_pair_triple(pair,t)? {
                out["relation"]=json!(if s.joint_intersects {"joint_intersects_support"} else {"joint_outside_support"});
                out["pair_intersects"]=json!(s.pair_intersects);
                out["triple_intersects"]=json!(s.triple_intersects);
                out["joint_intersects"]=json!(s.joint_intersects);
                out["conditional_triple_s"]=json!(s.conditional_triple_s.map(pack));
            }
        }
    }
    Ok(out)
}

pub(super) fn run(opts:&HashMap<String,String>,mode:Option<Mode>,condition:bool)->Result<()> {
    if opts.keys().any(|x|x!="--input"&&x!="--prediction"&&x!="--out") {
        return Err("Unknown exact reciprocal scoring or conditioning option".into());
    }
    let bytes=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let path=Path::new(required(opts,"--input")?);
    let result=match (mode,condition) {
        (Some(m),false)=>score(&bytes,read_json(path)?,m)?,
        (None,false)=>joint(&bytes,read_json(path)?,false)?,
        (None,true)=>joint(&bytes,read_json::<PairOnly>(path)?.into(),true)?,
        (Some(_),true)=>return Err("Conditioning starts only from a single omitted pair".into()),
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&result)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pair_only_conditions_the_frozen_support_before_seeing_abc() {
        let q:FiveQuery=serde_json::from_value(json!({
            "schema":"clotho.iv-reciprocal-five-port-query.v1","branch_ids":["A","B","C"],
            "voltage_v":0.25,"common_qualified_path":true,"singles_s":[85,85,85],"pairs_s":[136,136,null]
        })).unwrap();
        let pred=serde_json::to_vec(&issue_five(&q).unwrap()).unwrap();
        let sha=format!("{:x}",Sha256::digest(&pred));
        let p=|schema,triple_s|JointHeld{schema,prediction_sha256:sha.clone(),
            branch_ids:q.branch_ids.clone(),voltage_v:0.25,common_qualified_path:true,
            pair_slot:2,pair_s:Some([160.,160.]),triple_s};
        let o=joint(&pred,p(CONDITION.into(),None),true).unwrap();
        assert_eq!(o["conditional_triple_s"]["lower"],json!([187.,187.]));
        let s=joint(&pred,p(JOINT.into(),Some([170.,170.])),false).unwrap();
        assert_eq!(s["pair_intersects"],true);
        assert_eq!(s["triple_intersects"],true);
        assert_eq!(s["joint_intersects"],false);
        assert!(serde_json::from_value::<PairOnly>(json!({"schema":CONDITION,
            "prediction_sha256":sha,"branch_ids":["A","B","C"],"voltage_v":0.25,
            "common_qualified_path":true,"pair_slot":2,"pair_s":[160,160],"triple_s":170
        })).is_err());
    }
}
