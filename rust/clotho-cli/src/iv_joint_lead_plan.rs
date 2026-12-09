//! Freeze the lead calibration or held voltage pair before reading observations.
use super::{create_file,iv_square_transfer_command::valid_id,repeat_endpoint_command::read_json,required,Result};
use clotho_core::iv_square_lead_coupon::{fit_lead_coupon,LeadCoupon,LeadCouponFit,LeadCouponKind};
use clotho_core::iv_square_port_derivative::DerivativeSweep;
use clotho_core::iv_square_lead_secants::{condition_coupon_secants,project_source_secants,SecantProjection,SecantRegion,SourceSecant};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Clone,Copy)]
pub(super) enum Mode{Fixture,Secants,Pair,Outer,Stable,Triplet}
impl Mode{
    fn stem(self)->&'static str{match self{Self::Fixture=>"fixture",Self::Secants=>"secants",Self::Pair=>"pair",Self::Outer=>"outer",Self::Stable=>"stable",Self::Triplet=>"triplet"}}
    pub(super) fn identify(s:&str,prefix:&str)->Option<Self>{let t=s.strip_prefix(prefix)?.strip_prefix("iv-joint-lead-")?;[Self::Fixture,Self::Secants,Self::Pair,Self::Outer,Self::Stable,Self::Triplet].into_iter().find(|m|m.stem()==t)}
    pub(super) fn schema(self,suffix:&str)->String{format!("clotho.iv-joint-lead-{}-{suffix}.v1",self.stem())}
}
#[derive(Serialize,Deserialize,PartialEq,Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct Plane{cohort_id:String,plane_id:String,branch_id:String,state_id:String}
impl Plane{
    pub(super) fn check(&self)->Result<()> {
        if [&self.cohort_id,&self.plane_id,&self.branch_id,&self.state_id].into_iter().any(|s|!valid_id(s)){return Err("Blank or invalid lead qualification identity".into());}
        Ok(())
    }
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Wire<T>{schema:String,pub case_id:String,pub plane:Plane,pub config:T}
trait Issue{fn result(&self)->Result<Value>;}
fn issue<T:Serialize+Issue>(m:Mode,q:&Wire<T>)->Result<Value>{
    q.plane.check()?;
    if q.schema!=m.schema("query")||!valid_id(&q.case_id){return Err("Wrong lead query schema or case ID".into());}
    Ok(json!({"schema":m.schema("issued"),"case_id":q.case_id,"query":q,"result":q.config.result()?}))
}
pub(super) enum Query{Fixture(Wire<Fixture>),Secants(Wire<Secants>),Pair(Wire<Pair>),Outer(Wire<Outer>),Stable(Wire<Stable>),Triplet(Wire<Triplet>)}
impl Query{
    pub(super) fn decode(m:Mode,v:Value)->Result<Self>{Ok(match m{Mode::Fixture=>Self::Fixture(serde_json::from_value(v)?),Mode::Secants=>Self::Secants(serde_json::from_value(v)?),Mode::Pair=>Self::Pair(serde_json::from_value(v)?),Mode::Outer=>Self::Outer(serde_json::from_value(v)?),Mode::Stable=>Self::Stable(serde_json::from_value(v)?),Mode::Triplet=>Self::Triplet(serde_json::from_value(v)?)})}
    pub(super) fn identity(&self)->(&str,&Plane){match self{Self::Fixture(q)=>(&q.case_id,&q.plane),Self::Secants(q)=>(&q.case_id,&q.plane),Self::Pair(q)=>(&q.case_id,&q.plane),Self::Outer(q)=>(&q.case_id,&q.plane),Self::Stable(q)=>(&q.case_id,&q.plane),Self::Triplet(q)=>(&q.case_id,&q.plane)}}
    pub(super) fn issue(&self)->Result<Value>{match self{Self::Fixture(q)=>issue(Mode::Fixture,q),Self::Secants(q)=>issue(Mode::Secants,q),Self::Pair(q)=>issue(Mode::Pair,q),Self::Outer(q)=>issue(Mode::Outer,q),Self::Stable(q)=>issue(Mode::Stable,q),Self::Triplet(q)=>issue(Mode::Triplet,q)}}
}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()>{
    if opts.keys().any(|x|x!="--input"&&x!="--out"){return Err("Unknown lead issuance option".into());}
    let p=Path::new(required(opts,"--input")?);
    let q=match m{Mode::Fixture=>Query::Fixture(read_json(p)?),Mode::Secants=>Query::Secants(read_json(p)?),Mode::Pair=>Query::Pair(read_json(p)?),Mode::Outer=>Query::Outer(read_json(p)?),Mode::Stable=>Query::Stable(read_json(p)?),Mode::Triplet=>Query::Triplet(read_json(p)?)};
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&q.issue()?)?)
}
pub(super) fn status(x:impl std::fmt::Debug)->String{
    let mut s=String::new();
    for (i,c) in format!("{x:?}").chars().enumerate(){if i>0&&c.is_ascii_uppercase(){s.push('_');}s.push(c.to_ascii_lowercase());}
    s
}
#[derive(Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
enum Coupon{
    Parallel{id:String,copies:u32,side:f64,current_a:[f64;2],voltage_v:[f64;2],qualified:bool},
    MetalShort{id:String,current_a:[f64;2],voltage_v:[f64;2],qualified:bool},
}
impl Coupon{
    fn model(&self)->LeadCoupon{
        match self {
            Self::Parallel{id,copies,side,current_a,voltage_v,qualified}=>LeadCoupon{id:id.clone(),kind:LeadCouponKind::Parallel{copies:*copies,side:*side},current_a:*current_a,voltage_v:*voltage_v,qualified:*qualified},
            Self::MetalShort{id,current_a,voltage_v,qualified}=>LeadCoupon{id:id.clone(),kind:LeadCouponKind::MetalShort,current_a:*current_a,voltage_v:*voltage_v,qualified:*qualified}
        }
    }
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Fixture{r_ohm:[f64;2],k_v_per_a3:[f64;2],controls:Vec<Coupon>,qualified:bool}
impl Fixture{
    pub(super) fn model(&self)->Result<LeadCouponFit>{
        if self.controls.iter().map(Coupon::model).any(|x|!valid_id(&x.id)){return Err("Wrong coupon control ID".into());}
        Ok(fit_lead_coupon(self.r_ohm,self.k_v_per_a3,&self.controls.iter().map(Coupon::model).collect::<Vec<_>>(),self.qualified)?)
    }
}
impl Issue for Fixture{fn result(&self)->Result<Value>{let f=self.model()?;
    Ok(json!({"status":status(f.status),"vertices":f.vertices(),"contradiction_ids":f.contradiction_ids,
        "scope":"Nonnegative common cubic lead. Equal attained per-cell current and one independently qualified same-plane fixture law; not a physical proof of equal sharing or identical devices."}))
}}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sweep{pub side:f64,pub current_a:Vec<f64>,pub port_v:Vec<f64>,pub slope_bounds:Vec<Option<[f64;2]>>}
impl Sweep{
    pub(super) fn prepared(&self)->DerivativeSweep{DerivativeSweep{side:self.side,current_a:self.current_a.clone(),port_v:self.port_v.clone(),slope_bounds:self.slope_bounds.clone()}}
    pub(super) fn check(&self)->Result<()>{
        if !self.side.is_finite()||self.side<=0.0||self.current_a.is_empty()||self.current_a.len()>512||self.port_v.len()!=self.current_a.len()||self.slope_bounds.len()+1!=self.port_v.len()||
            self.port_v.iter().chain(&self.current_a).any(|x|!x.is_finite()) {return Err("Malformed source sweep".into());}
        for b in self.slope_bounds.iter().flatten(){check_band(*b)?;}
        Ok(())
    }
}
fn check_band(b:[f64;2])->Result<()>{
    if !b[0].is_finite()||!b[1].is_finite()||b[0]>b[1]{return Err("Finite ordered leads or measurements required".into());}Ok(())
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Secants{r_ohm:[f64;2],k_v_per_a3:[f64;2],edges:Vec<SecantEdge>,qualified:bool,fixture:Option<Fixture>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct SecantEdge{port_v:[f64;2],current_a:[f64;2],increasing_local:bool,slope_bounds:Option<[f64;2]>}
impl Secants{
    pub(super) fn model(&self)->Result<SecantRegion>{
        let e=self.edges.iter().map(|x|SourceSecant{port_v:x.port_v,current_a:x.current_a,increasing_local:x.increasing_local,slope_bounds:x.slope_bounds}).collect::<Vec<_>>();
        if let Some(c)=&self.fixture {
            if c.r_ohm!=self.r_ohm||c.k_v_per_a3!=self.k_v_per_a3{return Err("Coupon and secant priors must match exactly".into());}
            Ok(condition_coupon_secants(&c.model()?,&e,self.qualified)?)
        }else{Ok(project_source_secants(self.r_ohm,self.k_v_per_a3,&e,self.qualified)?)}
    }
}
fn projection(p:SecantProjection)->Value{
    json!({"lower":p.lower,"upper":p.upper,"lower_attained":p.lower_attained,"upper_attained":p.upper_attained})
}
impl Issue for Secants{fn result(&self)->Result<Value>{let f=self.model()?;
    Ok(json!({"status":f.status.as_str(),"used_edges":f.used_edges,"witness_edges":f.witness_edges,
        "r_projection":f.r_projection.map(projection),"k_projection":f.k_projection.map(projection),"witness":f.witness,
        "scope":"Constraints apply only to independently oriented acquired secants, not missing edges or the held trajectory."}))
}}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pair{pub sweeps:[Sweep;3],pub held_side:f64,pub port_v:[f64;2],pub r_ohm:f64,pub k_v_per_a3:f64,pub qualified_current_a:[f64;2],pub qualified:bool}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Outer{pub sweeps:[Sweep;3],pub held_side:f64,pub port_v:[f64;2],pub r_ohm:[f64;2],pub k_v_per_a3:[f64;2],pub qualified:bool,pub split_budget:usize,pub fixture:Option<Fixture>,pub witness_candidate:Option<WitnessCandidate>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WitnessCandidate{pub r_ohm:f64,pub k_v_per_a3:f64,pub qualified_current_a:[f64;2]}
fn pair_check(s:&[Sweep;3],side:f64,v:[f64;2])->Result<()>{
    for x in s{x.check()?;}
    if !side.is_finite()||side<=0.0||s.iter().any(|x|x.side==side)||s[0].side==s[1].side||s[0].side==s[2].side||s[1].side==s[2].side{return Err("Distinct positive source and held sides required".into());}
    check_band(v)?;if v[0]==v[1]{return Err("Separate ordered held voltages required".into());}Ok(())
}
impl Issue for Pair{fn result(&self)->Result<Value>{
    pair_check(&self.sweeps,self.held_side,self.port_v)?;check_band([self.r_ohm;2])?;check_band([self.k_v_per_a3;2])?;check_band(self.qualified_current_a)?;
    if self.r_ohm<0.0||self.k_v_per_a3<0.0{return Err("Negative common lead unsupported".into());}
    Ok(json!({"status":"planned","scope":"Two preissued exact voltage coordinates; witnessed joint decision requires both delayed exact currents."}))
}}
impl Issue for Outer{fn result(&self)->Result<Value>{
    pair_check(&self.sweeps,self.held_side,self.port_v)?;check_band(self.r_ohm)?;check_band(self.k_v_per_a3)?;
    if self.r_ohm[0]<0.0||self.k_v_per_a3[0]<0.0{return Err("Negative common lead unsupported".into());}
    if self.split_budget>4096{return Err("Lead split budget exceeds declared CLI bound".into());}
    if let Some(w)=&self.witness_candidate {
        check_band(w.qualified_current_a)?;
        if !w.r_ohm.is_finite()||!w.k_v_per_a3.is_finite()||w.r_ohm<self.r_ohm[0]||w.r_ohm>self.r_ohm[1]
           ||w.k_v_per_a3<self.k_v_per_a3[0]||w.k_v_per_a3>self.k_v_per_a3[1]{
            return Err("Predeclared exact candidate must lie inside the lead search box".into());
        }
    }
    let fixture=self.fixture.as_ref().map(Issue::result).transpose()?;
    Ok(json!({"status":"planned","fixture":fixture,"scope":"Unknown common cubic lead box; no positive certificate is inferred from outer bounds."}))
}}

/// The fixture calibration, source geometry and aperture are fixed before currents arrive.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stable {
    pub sweeps:[Sweep;3], pub held_side:f64, pub port_v:[f64;2],
    pub fixture:Fixture, pub qualified_current_a:[f64;2], pub qualified:bool,
}
impl Issue for Stable {
    fn result(&self)->Result<Value>{
        pair_check(&self.sweeps,self.held_side,self.port_v)?;
        check_band(self.qualified_current_a)?;
        Ok(json!({"status":"planned","fixture":self.fixture.result()?,
            "scope":"Preissued exact terminal voltages and closed calibrated lead region; no candidate lead or held current is issued. A delayed verdict is conditional on stable acquired source cells."}))
    }
}

/// Three registered points for one fixed lead, never three independently chosen paths.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Triplet {
    pub sweeps:[Sweep;3], pub held_side:f64, pub port_v:[f64;3],
    pub r_ohm:f64, pub k_v_per_a3:f64, pub qualified_current_a:[f64;2], pub qualified:bool,
}
impl Issue for Triplet {
    fn result(&self)->Result<Value>{
        pair_check(&self.sweeps,self.held_side,[self.port_v[0],self.port_v[1]])?;
        check_band([self.port_v[1],self.port_v[2]])?;
        check_band(self.qualified_current_a)?;
        if self.port_v[1]==self.port_v[2] || !self.r_ohm.is_finite() || !self.k_v_per_a3.is_finite()
            || self.r_ohm<0.0 || self.k_v_per_a3<0.0 {
            return Err("Separate held voltages and finite nonnegative fixed lead required".into());
        }
        Ok(json!({"status":"planned","scope":"Three exact preissued terminal voltages for one common source trajectory and a fixed qualified cubic lead."}))
    }
}
