//! Registered geometry predictions. No held label fields are admitted.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use serde::{de::DeserializeOwned,Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Clone,Copy,PartialEq,Eq)]
pub(super) enum Mode {Current,Lead,Smooth,Contact}
impl Mode {
    fn stem(self)->&'static str {match self {
        Self::Current=>"registered-current",Self::Lead=>"peano-lead",Self::Smooth=>"smooth-five",Self::Contact=>"contact-crowding",
    }}
    pub(super) fn schema(self,suffix:&str)->String{format!("clotho.iv-square-{}-{suffix}.v1",self.stem())}
    pub(super) fn identify(cmd:&str,prefix:&str)->Option<Self>{
        let stem=cmd.strip_prefix(prefix)?.strip_prefix("iv-square-")?;
        [Self::Current,Self::Lead,Self::Smooth,Self::Contact].into_iter().find(|m|m.stem()==stem)
    }
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Wire<T> {pub schema:String,pub case_id:String,pub config:T}

pub(super) trait Forecast {
    fn forecast(&self)->Result<Value>;
}

fn issue<T:Serialize+Forecast>(q:&Wire<T>,mode:Mode)->Result<Value>{
    if q.schema!=mode.schema("query"){return Err("Wrong geometry query schema".into());}
    if q.case_id.is_empty()||q.case_id.len()>160||q.case_id.trim()!=q.case_id||q.case_id.chars().any(char::is_control){
        return Err("Invalid frozen geometry case ID".into());
    }
    Ok(json!({"schema":mode.schema("issued"),"case_id":q.case_id,"query":q,"forecast":q.config.forecast()?}))
}

pub(super) enum Query {
    Current(Wire<Current>),Lead(Wire<Lead>),Smooth(Wire<Smooth>),Contact(Wire<Contact>),
}
impl Query {
    pub(super) fn decode(m:Mode,v:Value)->Result<Self>{
        Ok(match m {Mode::Current=>Self::Current(serde_json::from_value(v)?),Mode::Lead=>Self::Lead(serde_json::from_value(v)?),
          Mode::Smooth=>Self::Smooth(serde_json::from_value(v)?),Mode::Contact=>Self::Contact(serde_json::from_value(v)?)})
    }
    pub(super) fn id(&self)->&str{match self{Self::Current(q)=>&q.case_id,Self::Lead(q)=>&q.case_id,Self::Smooth(q)=>&q.case_id,Self::Contact(q)=>&q.case_id}}
    pub(super) fn issue(&self)->Result<Value>{match self{
        Self::Current(q)=>issue(q,Mode::Current),Self::Lead(q)=>issue(q,Mode::Lead),
        Self::Smooth(q)=>issue(q,Mode::Smooth),Self::Contact(q)=>issue(q,Mode::Contact),
    }}
}
fn load<T:DeserializeOwned>(p:&Path)->Result<Wire<T>>{read_json(p)}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown geometry forecast option".into());}
    let input=Path::new(required(opts,"--input")?);
    // Direct typed decode rejects duplicate fields before they can collapse into a map.
    let q=match m{
        Mode::Current=>Query::Current(load(input)?),Mode::Lead=>Query::Lead(load(input)?),
        Mode::Smooth=>Query::Smooth(load(input)?),Mode::Contact=>Query::Contact(load(input)?),
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&q.issue()?)?)
}

use clotho_core::{
    iv_square_peano_lead::{forecast_square_peano_lead,PeanoLeadForecast,PeanoLeadStatus,PeanoSlopeAnchor},
    iv_square_five_smooth::{forecast_square_five_smooth,SmoothFiveForecast,SmoothFiveStatus,SmoothFiveMode},
};
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Slope {current_a:f64,slope_v_per_a:[f64;2]}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Lead {
    train_sides:[f64;3],pub held_side:f64,train_current_a:[f64;3],pub held_current_a:f64,train_voltage_v:[[f64;2];3],
    calibrated_current_a:[f64;2],curvature_v_per_a2:[f64;2],slope_anchor:Option<Slope>,qualified:bool,
}
impl Lead {
    pub(super) fn model(&self)->Result<PeanoLeadForecast>{
        let a=self.slope_anchor.as_ref().map(|s|PeanoSlopeAnchor{current_a:s.current_a,slope_v_per_a:s.slope_v_per_a});
        Ok(forecast_square_peano_lead(self.train_sides,self.held_side,self.train_current_a,self.held_current_a,self.train_voltage_v,
            self.calibrated_current_a,self.curvature_v_per_a2,a,self.qualified)?)
    }
}
impl Forecast for Lead {
    fn forecast(&self)->Result<Value>{
        let f=self.model()?;
        let status=match f.status{PeanoLeadStatus::Projected=>"projected",PeanoLeadStatus::Unqualified=>"hold_unqualified",
            PeanoLeadStatus::OutOfCalibration=>"hold_out_of_calibration",PeanoLeadStatus::MissingSlope=>"hold_missing_slope"};
        Ok(json!({"status":status,"held_voltage_v":f.voltage_v,"lead_correction_v":f.correction_v,"unadjusted_voltage_v":f.unadjusted_voltage_v,
            "current_moment_a":f.moment_a,"positive_kernel_a2":f.positive_kernel_a2,"negative_kernel_a2":f.negative_kernel_a2,
            "scope":"Common nonlinear lead with independent hard curvature and optional independently qualified slope. Same achieved branch and signed current registration."}))
    }
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Smooth {
    pub sides:[f64;5],pub actual_density:f64,source_voltage_v:[Option<[f64;2]>;5],
    third_derivative_oscillation:Option<f64>,matched_density_branch_qualified:bool,independent_oscillation_qualified:bool,
}
impl Smooth {
    pub(super) fn model(&self)->Result<SmoothFiveForecast>{
        Ok(forecast_square_five_smooth(self.sides,self.actual_density,self.source_voltage_v,
            self.third_derivative_oscillation,self.matched_density_branch_qualified,self.independent_oscillation_qualified)?)
    }
}
impl Forecast for Smooth {
    fn forecast(&self)->Result<Value>{
        let f=self.model()?;
        let status=match f.status{SmoothFiveStatus::Projected=>"projected",SmoothFiveStatus::UnqualifiedDensity=>"hold_density",
            SmoothFiveStatus::UnqualifiedOscillation=>"hold_oscillation"};
        let mode=match f.mode{SmoothFiveMode::Absolute=>"absolute_voltage",SmoothFiveMode::JointContrast=>"joint_contrast"};
        Ok(json!({"status":status,"mode":mode,"held_indices":f.held_indices,"held_weights":f.held_weights,
            "voltage_v":f.quantity_v.map(|b|json!({"lower":b.lower,"upper":b.upper})),"fourth_difference_budget_v":f.fourth_difference_budget_v,
            "model_radius_v":f.model_radius_v,"uniform_source_voltage_gain":f.uniform_source_voltage_gain,
            "individual_marginals_unbounded":f.individual_marginals_unbounded,
            "scope":"Five equally spaced drawn sizes at one achieved signed density and branch. Independent third-derivative oscillation bound, with unknown common cubic."}))
    }
}

use clotho_core::iv_square_contact_crowding::{forecast_square_contact_crowding,ContactCrowdingForecast,ContactStatus};
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Contact {
    train_sides:[f64;3],pub held_sides:[f64;2],front_ohm:[[f64;2];3],
    actual_geometry_qualified:bool,common_front_path_qualified:bool,max_bisections:usize,
}
impl Contact {
    pub(super) fn model(&self)->Result<ContactCrowdingForecast>{
        Ok(forecast_square_contact_crowding(self.train_sides,self.held_sides,self.front_ohm,
            self.actual_geometry_qualified,self.common_front_path_qualified,self.max_bisections)?)
    }
}
impl Forecast for Contact {
    fn forecast(&self)->Result<Value>{
        let f=self.model()?;
        let status=match f.status{ContactStatus::Forecast=>"projected",ContactStatus::Incompatible=>"incompatible",ContactStatus::Hold=>"hold"};
        Ok(json!({"status":status,"reason":f.reason,"r4_ohm":f.r4_ohm,"r5_ohm":f.r5_ohm,
            "r4_minus_r5_ohm":f.r4_minus_r5_ohm,"lumped_r4_ohm":f.lumped_r4_ohm,"lumped_r5_ohm":f.lumped_r5_ohm,
            "scope":"Finite front-only distributed ohmic contact law at independently measured sides 2d,3d,6d. R4−R5 uses common source evidence and is not an equal-density voltage contrast."}))
    }
}

use clotho_core::iv_square_current_registration::{register_square_currents,SquareRegistration,CurrentEvent,DensitySign,RegistrationBand,RegistrationStatus,AffineInverse,VoltageStatus};
#[derive(Deserialize,Serialize,Clone,Copy)]
#[serde(rename_all="snake_case")]
enum Sign {Any,Positive,Negative,Zero,Nonzero}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Event {id:String,sign:Sign,current_a:Vec<[f64;2]>,independently_matched:bool}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Affine {side:f64,current_a:[f64;2],voltage_v:[f64;2]}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Target {
    pub held_side:f64,pub actual_current_a:f64,source_affine:Option<[Affine;3]>,common_linear_path:bool,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Current {
    sides:Vec<f64>,delta:[f64;2],events:Vec<Event>,pub held_target:Option<Target>,
}
impl Current {
    pub(super) fn model(&self)->Result<SquareRegistration>{
        let events=self.events.iter().map(|e|CurrentEvent{id:e.id.clone(),sign:match e.sign{
            Sign::Any=>DensitySign::Any,Sign::Positive=>DensitySign::Positive,Sign::Negative=>DensitySign::Negative,
            Sign::Zero=>DensitySign::Zero,Sign::Nonzero=>DensitySign::Nonzero,
        },current_a:e.current_a.clone(),independently_matched:e.independently_matched}).collect::<Vec<_>>();
        Ok(register_square_currents(&self.sides,self.delta,&events)?)
    }
}
fn zb(v:Option<RegistrationBand>)->Value{
    v.map_or(Value::Null,|b|json!({"lower":b.lower,"upper":b.upper}))
}
impl Target {
    pub(super) fn inverse(&self)->Option<[AffineInverse;3]>{
        self.source_affine.as_ref().map(|x|std::array::from_fn(|i|{
            let a=&x[i];AffineInverse{side:a.side,current_a:a.current_a,voltage_v:a.voltage_v}
        }))
    }
    pub(super) fn common_path(&self)->bool{self.common_linear_path}
}
impl Forecast for Current {
    fn forecast(&self)->Result<Value>{
        let r=self.model()?;
        let status=match r.status(){RegistrationStatus::Unqualified=>"hold_unqualified",RegistrationStatus::Incompatible=>"incompatible",
            RegistrationStatus::Unchanged=>"unchanged",RegistrationStatus::Bounded=>"bounded",RegistrationStatus::Identified=>"identified"};
        let mut held=Value::Null;
        if let Some(t)=&self.held_target {
            if !t.held_side.is_finite()||t.held_side<=0.0||!t.actual_current_a.is_finite()||self.sides.contains(&t.held_side){
                return Err("The registered held target needs a distinct positive side and finite signed actual current".into());
            }
            held=json!({"held_side":t.held_side,"actual_current_a":t.actual_current_a,
                "density_a_per_side_squared":zb(r.predict_density(t.held_side,t.actual_current_a)?)});
            if let Some(src)=t.inverse() {
                let f=r.predict_fourth_voltage(t.held_side,t.actual_current_a,&src,t.common_path())?;
                let status=match f.status{VoltageStatus::Predicted=>"projected",VoltageStatus::Hold=>"hold",VoltageStatus::Incompatible=>"incompatible"};
                held["voltage_status"]=json!(status);
                held["voltage_v"]=zb(f.voltage_v);
            }
        }
        Ok(json!({"status":status,"delta":zb(r.delta()),"held":held,
            "scope":"One per-edge side offset over pretarget independent events, one actual signed density per event. Actual held current is separately registered; displayed brackets are not exact witnesses."}))
    }
}
