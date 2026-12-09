//! Preissue a current range without any unavailable held-current label.
use super::{create_file, iv_joint_lead_plan::{status,Plane,Sweep}, iv_square_transfer_command::valid_id,
    repeat_endpoint_command::read_json, required,Result};
use clotho_core::iv_square_affine_terminal_envelope::{predict_affine_terminal_current,AffineTerminalEnvelope,TerminalPrediction};
use clotho_core::iv_square_joint_exact_triplet::{forecast_registered_third_current,RegisteredThirdForecast};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Clone,Copy)]
pub(super) enum Mode { Registered, Terminal }
impl Mode {
    pub(super) fn identify(cmd:&str,prefix:&str)->Option<Self>{
        match cmd.strip_prefix(prefix)?.strip_prefix("iv-joint-lead-")? {
            "registered"=>Some(Self::Registered), "terminal"=>Some(Self::Terminal), _=>None,
        }
    }
    pub(super) fn schema(self,suffix:&str)->String{
        let name=match self { Self::Registered=>"registered",Self::Terminal=>"terminal" };
        format!("clotho.iv-joint-lead-{name}-forecast-{suffix}.v1")
    }
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Wire<T> { schema:String, pub case_id:String, pub plane:Plane, config:T }
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Registered {
    sweeps:[Sweep;3], held_side:f64, prefix_port_v:[f64;2], prefix_current_a:[f64;2],
    query_local_v:f64, r_ohm:f64, k_v_per_a3:f64, qualified_current_a:[f64;2], qualified:bool,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Terminal {
    terminal_v:f64, local_v:[f64;2], lower_a:[f64;2], upper_a:[f64;2], r_ohm:f64, k_v_per_a3:f64,
    qualified:bool, local_window_attested:bool, strip_attainable:bool,
}
pub(super) enum Query { Registered(Wire<Registered>), Terminal(Wire<Terminal>) }
pub(super) enum Forecast { Registered(RegisteredThirdForecast), Terminal(TerminalPrediction) }
impl Query {
    pub(super) fn decode(m:Mode,v:Value)->Result<Self> {
        Ok(match m { Mode::Registered=>Self::Registered(serde_json::from_value(v)?),
            Mode::Terminal=>Self::Terminal(serde_json::from_value(v)?) })
    }
    pub(super) fn identity(&self)->(&str,&Plane,f64) {
        match self { Self::Registered(q)=>(&q.case_id,&q.plane,q.config.query_local_v),
            Self::Terminal(q)=>(&q.case_id,&q.plane,q.config.terminal_v) }
    }
    pub(super) fn build(&self)->Result<(Value,Forecast)> {
        fn validate<T>(q:&Wire<T>,m:Mode)->Result<()> {
            q.plane.check()?;
            if q.schema!=m.schema("query")||!valid_id(&q.case_id){
                return Err("Wrong current forecast schema or case ID".into());
            }
            Ok(())
        }
        match self {
            Self::Registered(q)=>{
                let m=Mode::Registered; validate(q,m)?; let c=&q.config;
                for s in &c.sweeps {s.check()?;}
                let sweeps=std::array::from_fn(|j|c.sweeps[j].prepared());
                let f=forecast_registered_third_current(&sweeps,c.held_side,c.prefix_port_v,c.prefix_current_a,
                    c.query_local_v,c.r_ohm,c.k_v_per_a3,c.qualified_current_a,c.qualified)?;
                let endpoint_cf=f.current_a.as_ref().map(|_|std::array::from_fn::<_,2,_>(|i|f.endpoint_cf(i)));
                let witness_cf=f.current_a.as_ref().map(|_|std::array::from_fn::<_,2,_>(|e|
                    std::array::from_fn::<_,3,_>(|j|std::array::from_fn::<_,3,_>(|p|f.source_witness_cf(e,j,p)))));
                let p=json!({"schema":m.schema("issued"),"case_id":q.case_id,"query":q,
                    "result":{"status":status(f.status),"reason":f.reason,"current_a":f.current_a,"registered_order":f.registered_order,
                    "exact_endpoint_signed_cf_binary":endpoint_cf,"exact_source_witness_signed_cf_binary":witness_cf,
                    "scope":"Fixed acquired common source curves conditioned on two attained reads. Query is a fixed independently registered local voltage, not an unknown-current terminal setpoint."}});
                Ok((p,Forecast::Registered(f)))
            }
            Self::Terminal(q)=>{
                let m=Mode::Terminal; validate(q,m)?; let c=&q.config;
                let f=predict_affine_terminal_current(&AffineTerminalEnvelope{local_v:c.local_v,lower_a:c.lower_a,
                    upper_a:c.upper_a,r_ohm:c.r_ohm,k_v_per_a3:c.k_v_per_a3,qualified:c.qualified,
                    local_window_attested:c.local_window_attested,strip_attainable:c.strip_attainable},c.terminal_v)?;
                let p=json!({"schema":m.schema("issued"),"case_id":q.case_id,"query":q,
                    "result":{"status":f.status.as_str(),"reason":f.reason,"lower_a":f.lower_a,"upper_a":f.upper_a,
                    "lower_origin":f.lower_origin.map(|z|z.as_str()),"upper_origin":f.upper_origin.map(|z|z.as_str()),
                    "scope":"Terminal voltage inversion of an externally qualified affine envelope. Directed numeric brackets are display, not instrument tolerance. Does not infer an affine branch or exclude alternative windows."}});
                Ok((p,Forecast::Terminal(f)))
            }
        }
    }
}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown current forecast option".into());}
    let path=Path::new(required(opts,"--input")?);
    let q=match m { Mode::Registered=>Query::Registered(read_json(path)?),Mode::Terminal=>Query::Terminal(read_json(path)?) };
    let (issued,_)=q.build()?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&issued)?)
}
