//! Delayed common-lead observations; exact packet binding is not lab provenance.
use super::{create_file,iv_shared_lead_tree_score::read_frozen,iv_joint_lead_plan::{status,Mode,Plane,Query},
    iv_square_transfer_command::{band,same},repeat_endpoint_command::read_json,required,Result};
use clotho_core::iv_square_joint_lead_outer::{screen_two_ports_outer,screen_two_ports_with_coupon,LeadRectangle,OuterStatus};
use clotho_core::iv_square_joint_exact_pair::{certify_square_joint_exact_pair,PairReport,PairStatus};
use clotho_core::iv_square_joint_stable_lead::certify_square_joint_stable_lead;
use clotho_core::iv_square_joint_exact_triplet::certify_square_joint_exact_triplet;
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};
#[derive(Deserialize)]
struct Replay{schema:String,query:Value}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held<T>{schema:String,case_id:String,plane:Plane,prediction_sha256:String,qualified:bool,observation:T}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DropObs{current_a:[f64;2],voltage_v:[f64;2]}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DropRoster{points:Vec<DropObs>}
#[derive(Deserialize)]
#[serde(untagged)]
enum DropPacket{Single(DropObs),Joint(DropRoster)}
impl DropPacket{
    fn reads(&self)->Result<Vec<([f64;2],[f64;2])>>{
        let rows=match self{Self::Single(o)=>std::slice::from_ref(o),Self::Joint(j)=>j.points.as_slice()};
        if !(1..=128).contains(&rows.len()){return Err("Expected 1..128 delayed fixture measurements".into());}
        rows.iter().map(|p|Ok((band(p.current_a)?,band(p.voltage_v)?))).collect()
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LeadObs{r_ohm:f64,k_v_per_a3:f64}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairObs{held_side:f64,port_v:[f64;2],current_a:[f64;2]}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TripletObs{held_side:f64,port_v:[f64;3],current_a:[f64;3]}
fn verify<T>(raw:&[u8],m:Mode,h:&Held<T>)->Result<Query>{
    let r:Replay=serde_json::from_slice(raw)?;
    if r.schema!=m.schema("issued")||h.schema!=m.schema("observed")||
        h.prediction_sha256!=format!("{:x}",Sha256::digest(raw)){return Err("Wrong lead schema or issue fingerprint".into());}
    let q=Query::decode(m,r.query)?;
    let (case,plane)=q.identity();
    if case!=h.case_id||plane!=&h.plane||serde_json::to_vec(&q.issue()?)?!=raw{
        return Err("Expected original lead issue, case and measurement identity".into());
    }
    Ok(q)
}
fn outcome<T>(m:Mode,h:&Held<T>,v:Value)->Value{
    json!({"schema":m.schema("scored"),"case_id":h.case_id,"prediction_sha256":h.prediction_sha256,"score":v,
        "scope":"The frozen packet binds identity and coordinates, not physical qualification or acquisition chronology."})
}
fn pair_bound(o:&PairObs,side:f64,v:[f64;2])->Result<()>{
    if !same(o.held_side,side)||!same(o.port_v[0],v[0])||!same(o.port_v[1],v[1])||o.current_a.iter().any(|x|!x.is_finite()){
        return Err("Wrong held side, exact voltage roster or current".into());
    }
    Ok(())
}
fn relation(b:Option<bool>)->&'static str{match b{Some(true)=>"intersects_support",Some(false)=>"outside_support",None=>"hold"}}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()>{
    if opts.keys().any(|x|x!="--input"&&x!="--out"&&x!="--prediction"){return Err("Unknown delayed lead score option".into());}
    let raw=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let p=Path::new(required(opts,"--input")?);
    let o=match m{
        Mode::Fixture=>{
            let h:Held<DropPacket>=read_json(p)?;
            let Query::Fixture(q)=verify(&raw,m,&h)? else{return Err("Wrong fixture plan".into());};
            let reads=h.observation.reads()?;
            let score=if h.qualified{q.config.model()?.score_drops_joint(&reads)?}else{None};
            outcome(m,&h,json!({"relation":relation(score),"measurements":reads.len(),
                "scope":"One common lead for all same-plane signed drops with separately bounded current and voltage; does not prove equal sharing."}))
        }
        Mode::Secants=>{
            let h:Held<LeadObs>=read_json(p)?;
            let Query::Secants(q)=verify(&raw,m,&h)? else{return Err("Wrong source secant plan".into());};
            let score=if h.qualified{q.config.model()?.contains_lead(h.observation.r_ohm,h.observation.k_v_per_a3)?}else{None};
            outcome(m,&h,json!({"relation":relation(score)}))
        }
        Mode::Pair=>score_pair(&raw,p,m)?,
        Mode::Stable=>score_stable(&raw,p,m)?,
        Mode::Triplet=>score_triplet(&raw,p,m)?,
        Mode::Outer=>{
            let h:Held<PairObs>=read_json(p)?;
            let Query::Outer(q)=verify(&raw,m,&h)? else{return Err("Wrong outer plan".into());};
            pair_bound(&h.observation,q.config.held_side,q.config.port_v)?;
            let s=std::array::from_fn(|i|q.config.sweeps[i].prepared());
            let prior=LeadRectangle{series_ohm:q.config.r_ohm,lead_cubic:q.config.k_v_per_a3};
            let qual=q.config.qualified&&h.qualified;
            let coupon=q.config.fixture.as_ref().map(|c|c.model()).transpose()?;
            let f=if let Some(c)=&coupon{
                screen_two_ports_with_coupon(&s,q.config.held_side,q.config.port_v,h.observation.current_a,prior,c,q.config.split_budget,qual)?
            }else{
                screen_two_ports_outer(&s,q.config.held_side,q.config.port_v,h.observation.current_a,prior,q.config.split_budget,qual)?
            };
            let mut candidate=None;
            if let Some(w)=&q.config.witness_candidate{
                let admitted=match &coupon{
                    Some(c)=>c.contains(w.r_ohm,w.k_v_per_a3)?==Some(true),
                    None=>true,
                };
                if qual&&admitted{
                    let v=certify_square_joint_exact_pair(&s,q.config.held_side,q.config.port_v,h.observation.current_a,w.r_ohm,w.k_v_per_a3,w.qualified_current_a,true)?;
                    if matches!(v.status,PairStatus::Compatible){
                        if matches!(f.status,OuterStatus::Excluded){return Err("Inconsistent outer rejection and exact witness".into());}
                        candidate=Some(json!({"r_ohm":w.r_ohm,"k_v_per_a3":w.k_v_per_a3,"pair":pair_report(&v)}));
                    }
                }
            }
            let verdict=if candidate.is_some(){"compatible"}else{match f.status{OuterStatus::Excluded=>"excluded",OuterStatus::Hold=>"hold"}};
            outcome(m,&h,json!({"status":verdict,"outer_status":status(f.status),"reason":f.reason,
                "exact_candidate":candidate,"survivors":f.survivors.iter().map(|x|json!({"r_ohm":x.series_ohm,"k_v_per_a3":x.lead_cubic})).collect::<Vec<_>>(),
                "marginal_pruned":f.marginal_pruned,"joint_difference_pruned":f.joint_difference_pruned,"splits":f.splits,
                "unsupported_leaves":f.unsupported_leaves,"scope":"A positive requires a predeclared exact common-lead candidate and a fixed-lead source witness. Surviving boxes alone are not positive."}))
        }
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&o)?)
}
fn score_pair(raw:&[u8],p:&Path,m:Mode)->Result<Value>{
    let h:Held<PairObs>=read_json(p)?;
    let Query::Pair(q)=verify(raw,m,&h)? else{return Err("Wrong two-point plan".into());};
    pair_bound(&h.observation,q.config.held_side,q.config.port_v)?;
    let cfg=&q.config;
    let sweeps=std::array::from_fn(|i|cfg.sweeps[i].prepared());
    let f=certify_square_joint_exact_pair(&sweeps,cfg.held_side,cfg.port_v,h.observation.current_a,cfg.r_ohm,
        cfg.k_v_per_a3,cfg.qualified_current_a,cfg.qualified&&h.qualified)?;
    Ok(outcome(m,&h,pair_report(&f)))
}
fn pair_report(f:&PairReport)->Value{
    let exact_witness=f.source_witness_a.as_ref().map(|_|std::array::from_fn::<_,3,_>(|j|
        std::array::from_fn::<_,2,_>(|i|f.source_witness_cf(j,i))));
    json!({"status":status(f.status),"reason":f.reason,"marginal_pass":f.marginal_pass,
        "local_v":f.local_v,"marginal_a":f.marginal_a,"difference_a":f.difference_a,
        "source_witness_a":f.source_witness_a,"exact_witness_signed_cf_binary":exact_witness,
        "scope":"Exact fixed lead and two exact held current points, not a longer trajectory."})
}

fn score_stable(raw:&[u8],p:&Path,m:Mode)->Result<Value>{
    let h:Held<PairObs>=read_json(p)?;
    let Query::Stable(q)=verify(raw,m,&h)? else{return Err("Wrong stable-cell lead plan".into());};
    let cfg=&q.config;
    pair_bound(&h.observation,cfg.held_side,cfg.port_v)?;
    let sweeps=std::array::from_fn(|i|cfg.sweeps[i].prepared());
    let f=certify_square_joint_stable_lead(&sweeps,cfg.held_side,cfg.port_v,h.observation.current_a,
        &cfg.fixture.model()?,cfg.qualified_current_a,cfg.qualified&&h.qualified)?;
    let exact=f.lead_witness.as_ref().map(|_|std::array::from_fn::<_,2,_>(|axis|f.lead_witness_cf(axis)));
    Ok(outcome(m,&h,json!({"status":status(f.status),"reason":f.reason,"lead_witness":f.lead_witness,
        "exact_lead_witness_signed_cf_binary":exact,"pair":f.pair.as_ref().map(pair_report),"separating_cuts":f.separating_cuts,
        "scope":"Enumerates continuous rational common lead on supported stable source cells, not changing cells or finite held-current intervals."})))
}
fn score_triplet(raw:&[u8],p:&Path,m:Mode)->Result<Value>{
    let h:Held<TripletObs>=read_json(p)?;
    let Query::Triplet(q)=verify(raw,m,&h)? else{return Err("Wrong three-point plan".into());};
    let cfg=&q.config;
    if !same(h.observation.held_side,cfg.held_side)
        || h.observation.port_v.into_iter().zip(cfg.port_v).any(|(a,b)|!same(a,b))
        || !h.observation.current_a.iter().all(|x|x.is_finite()) {
        return Err("Wrong held side, three exact voltage coordinates or currents".into());
    }
    let sweeps=std::array::from_fn(|i|cfg.sweeps[i].prepared());
    let f=certify_square_joint_exact_triplet(&sweeps,cfg.held_side,cfg.port_v,h.observation.current_a,
        cfg.r_ohm,cfg.k_v_per_a3,cfg.qualified_current_a,cfg.qualified&&h.qualified)?;
    let exact=f.source_witness_a.as_ref().map(|_|std::array::from_fn::<_,3,_>(|j|
        std::array::from_fn::<_,3,_>(|i|f.source_witness_cf(j,i))));
    let cut=f.cut.as_ref().map(|c|json!({"bins":c.bins,"required_a":c.required_a,
        "attainable_upper_a":c.attainable_upper_a,
        "required_signed_cf_binary":c.required_cf(),"attainable_upper_signed_cf_binary":c.attainable_upper_cf()}));
    Ok(outcome(m,&h,json!({"status":status(f.status),"reason":f.reason,"pair_pass":f.pair_pass,
        "registered_order":f.registered_order,"cut":cut,
        "source_witness_a":f.source_witness_a,"exact_witness_signed_cf_binary":exact,
        "scope":"One fixed lead and one feasible source trajectory for all three exact observations. Pairwise passes alone are not proof."})))
}
