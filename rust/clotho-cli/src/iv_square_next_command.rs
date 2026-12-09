//! Typed and reproducible issuance for four separately qualified square forecasts.
use super::{create_file,repeat_endpoint_command::read_json,required,Result,iv_square_transfer_command::valid_id};
use clotho_core::iv_square_dc_independent_fourth::{forecast_square_dc_independent_fourth,FourthForecast};
use clotho_core::iv_square_density_transfer::{transfer_seven_square_density,DensityContext,DensityTransferForecast,DensityTransferRead};
use clotho_core::iv_square_port_derivative::{DerivativeStatus,DerivativeSweep};
use clotho_core::iv_square_preheld_bridge::{choose_preheld_bridge,BridgeCandidate,BridgeDesign};
use clotho_core::iv_square_relative_contrast::{RelativeBand,VoltageDifference};
use clotho_core::iv_square_short_finite::{predict_real_short_finite,RealShortCalibration,RealShortFiniteForecast,RealShortFiniteInterval};
use serde::{Serialize,Deserialize};
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};
#[derive(Clone,Copy)]
pub(super) enum Mode { Bridge,Dc,Short,Transfer }
impl Mode {
    fn stem(self)->&'static str {match self {Self::Bridge=>"preheld-bridge",Self::Dc=>"dc-independent-fourth",Self::Short=>"short-finite",Self::Transfer=>"density-transfer"}}
    pub(super) fn identify(s:&str,prefix:&str)->Option<Self>{let s=s.strip_prefix(prefix)?.strip_prefix("iv-square-")?;[Self::Bridge,Self::Dc,Self::Short,Self::Transfer].into_iter().find(|m|m.stem()==s)}
    pub(super) fn schema(self,suffix:&str)->String{format!("clotho.iv-square-{}-{suffix}.v1",self.stem())}
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Wire<T>{schema:String,pub case_id:String,pub config:T}
trait Issue {fn forecast(&self)->Result<Value>;}
fn issued<T:Serialize+Issue>(m:Mode,q:&Wire<T>)->Result<Value>{
    if q.schema!=m.schema("query")||!valid_id(&q.case_id){return Err("Wrong square query schema or case ID".into());}
    Ok(json!({"schema":m.schema("issued"),"case_id":q.case_id,"query":q,"forecast":q.config.forecast()?}))
}
pub(super) enum Query{Bridge(Wire<Bridge>),Dc(Wire<Dc>),Short(Wire<Short>),Transfer(Wire<Transfer>)}
impl Query{
    pub(super) fn decode(m:Mode,data:Value)->Result<Self>{Ok(match m{Mode::Bridge=>Self::Bridge(serde_json::from_value(data)?),Mode::Dc=>Self::Dc(serde_json::from_value(data)?),Mode::Short=>Self::Short(serde_json::from_value(data)?),Mode::Transfer=>Self::Transfer(serde_json::from_value(data)?)})}
    pub(super) fn case_id(&self)->&str {match self{Self::Bridge(q)=>&q.case_id,Self::Dc(q)=>&q.case_id,Self::Short(q)=>&q.case_id,Self::Transfer(q)=>&q.case_id}}
    pub(super) fn issue(&self)->Result<Value>{match self{Self::Bridge(q)=>issued(Mode::Bridge,q),Self::Dc(q)=>issued(Mode::Dc,q),Self::Short(q)=>issued(Mode::Short,q),Self::Transfer(q)=>issued(Mode::Transfer,q)}}
}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown square prediction option".into());}
    let input=Path::new(required(opts,"--input")?);
    let q=match m{Mode::Bridge=>Query::Bridge(read_json(input)?),Mode::Dc=>Query::Dc(read_json(input)?),Mode::Short=>Query::Short(read_json(input)?),Mode::Transfer=>Query::Transfer(read_json(input)?)};
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&q.issue()?)?)
}
fn status(s:impl std::fmt::Debug)->String{
    let mut out=String::new();
    for (i,c) in format!("{s:?}").chars().enumerate(){if i>0&&c.is_ascii_uppercase(){out.push('_');}out.push(c.to_ascii_lowercase());}
    out
}
pub(super) fn relative(b:RelativeBand)->Value{json!({"lower":b.lower,"upper":b.upper})}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Edge{from:usize,to:usize,voltage_v:[f64;2]}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate{id:String,from:usize,to:usize,max_width_v:f64,qualified:bool}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bridge{pub sides:[f64;5],pub actual_density:f64,has_reference:bool,edges:Vec<Edge>,candidates:Vec<Candidate>,qualified:bool}
impl Bridge{
    pub(super) fn model(&self)->Result<BridgeDesign>{
        if !self.actual_density.is_finite(){return Err("Registered density must be finite".into());}
        let edges=self.edges.iter().map(|x|VoltageDifference{from:x.from,to:x.to,voltage_v:x.voltage_v}).collect::<Vec<_>>();
        let candidates=self.candidates.iter().map(|x|BridgeCandidate{id:x.id.clone(),from:x.from,to:x.to,max_width_v:x.max_width_v,qualified:x.qualified}).collect::<Vec<_>>();
        Ok(choose_preheld_bridge(self.sides,self.has_reference,&edges,&candidates,self.qualified)?)
    }
}
impl Issue for Bridge{fn forecast(&self)->Result<Value>{let f=self.model()?;
    Ok(json!({"status":status(f.status),"selected_id":f.selected_id,"optimal_ids":f.optimal_ids,
        "choices":f.choices.into_iter().map(|x|json!({"id":x.id,"from":x.from,"to":x.to,"max_width_v":x.max_width_v,"status":status(x.status),
            "signed_to_weight":x.signed_to_weight,"zero_bridge_intercept_v":x.zero_bridge_contrast_v.map(relative),"worst_width_v":x.worst_width_v})).collect::<Vec<_>>(),
        "scope":"Minimax hard width with no future center; intercept aligns gauges, not an observed zero."}))
}}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Sweep{side:f64,current_a:Vec<f64>,port_v:Vec<f64>,slope_bounds:Vec<Option<[f64;2]>>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CalDc{side:f64,port_v:f64,current_a:f64}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Dc{sweeps:[Sweep;3],calibration:CalDc,pub held_side:f64,pub query_port_v:Vec<f64>,series_ohm:f64,lead_cubic:f64,qualified_current_a:[f64;2],assumptions_qualified:bool,max_bisections:usize}
impl Dc{
    pub(super) fn model(&self)->Result<FourthForecast>{
        let s=std::array::from_fn(|i|{let x=&self.sweeps[i];DerivativeSweep{side:x.side,current_a:x.current_a.clone(),port_v:x.port_v.clone(),slope_bounds:x.slope_bounds.clone()}});
        Ok(forecast_square_dc_independent_fourth(&s,self.calibration.side,self.calibration.port_v,self.calibration.current_a,self.held_side,&self.query_port_v,self.series_ohm,self.lead_cubic,self.qualified_current_a,self.assumptions_qualified,self.max_bisections)?)
    }
}
impl Issue for Dc{fn forecast(&self)->Result<Value>{let f=self.model()?;
    let label=match f.status{DerivativeStatus::Forecast=>"projected",DerivativeStatus::Hold=>"hold",DerivativeStatus::Incompatible=>"incompatible"};
    Ok(json!({"status":label,"reason":f.reason,"points":f.points.into_iter().map(|x|json!({"port_v":x.port_v,"current_a":x.current_a,"reason":x.reason})).collect::<Vec<_>>(),
        "scope":"Independent fourth on one qualified common branch; exact support per issued fifth port, not one joint fifth waveform."}))
}}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CalShort{side:f64,band:[f64;2]}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Short{source_sides:[f64;3],source_measured:[f64;3],short_prior:[f64;2],calibrations:Vec<CalShort>,pub held_sides:Vec<f64>,pub frequency_hz:f64,qualified_real_common_plane:bool}
impl Short{
    pub(super) fn model(&self)->Result<RealShortFiniteForecast>{
        if !self.frequency_hz.is_finite()||self.frequency_hz<=0.0{return Err("Positive registered frequency required".into());}
        let c=self.calibrations.iter().map(|x|RealShortCalibration{side:x.side,band:x.band}).collect::<Vec<_>>();
        Ok(predict_real_short_finite(self.source_sides,self.source_measured,self.short_prior,&c,&self.held_sides,self.qualified_real_common_plane)?)
    }
}
fn interval(x:RealShortFiniteInterval)->Value{json!({"lower":x.lower,"upper":x.upper,"lower_closed":x.lower_closed,"upper_closed":x.upper_closed})}
impl Issue for Short{fn forecast(&self)->Result<Value>{let f=self.model()?;
    Ok(json!({"status":status(f.status),"short_support":f.short_support.into_iter().map(interval).collect::<Vec<_>>(),
        "targets":f.targets.into_iter().map(|x|json!({"held_side":x.held_side,"pole_possible":x.pole_possible,"bands":x.bands.into_iter().map(interval).collect::<Vec<_>>() })).collect::<Vec<_>>(),
        "scope":"Qualified real-axis common plane only, retaining disconnected attainable supports and possible poles."}))
}}
#[derive(Clone,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Context{cohort_id:String,plane_id:String,branch_id:String,state_id:String}
impl Context{fn core(&self)->DensityContext{DensityContext{cohort_id:self.cohort_id.clone(),plane_id:self.plane_id.clone(),branch_id:self.branch_id.clone(),state_id:self.state_id.clone()}}}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct DensityRead{side:f64,attained_density:f64,voltage:[f64;2]}
impl DensityRead{fn core(&self)->DensityTransferRead{DensityTransferRead{side:self.side,attained_density:self.attained_density,voltage:self.voltage}}}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Transfer{cal_context:Context,query_context:Context,pub held_context:Context,calibration:[DensityRead;7],query:[DensityRead;4],pub held_side:f64,pub held_density:f64,offset_prior:Option<[f64;2]>,qualified:bool}
impl Transfer{
    pub(super) fn model(&self)->Result<DensityTransferForecast>{
        let c=std::array::from_fn(|i|self.calibration[i].core());let q=std::array::from_fn(|i|self.query[i].core());
        Ok(transfer_seven_square_density(&self.cal_context.core(),&self.query_context.core(),&self.held_context.core(),&c,&q,self.held_side,self.held_density,self.offset_prior,self.qualified)?)
    }
}
impl Issue for Transfer{fn forecast(&self)->Result<Value>{let f=self.model()?;
    Ok(json!({"status":f.status.as_str(),"voltage":f.voltage(),"offset":f.offset(),"beta":f.beta(),"kappa":f.kappa(),
        "scope":"Exact points and qualified same cohort, plane, branch and state. Offset is a whole side shift; the eighth side is held."}))
}}
