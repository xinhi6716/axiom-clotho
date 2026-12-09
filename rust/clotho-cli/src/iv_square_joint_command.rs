//! Label-free issues for the paired and registered-geometry models.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{
    iv_fourth_square_fixed_current::{InverseSweep,joint::{issue_fourth_square_curve,JointFixedCurrentIssue,RegisteredCurrent}},
    iv_fourth_square_cubic_registered::{forecast_fourth_square_cubic_registered,RegisteredCubicForecast,RegisteredCubicStatus},
    iv_fourth_square_paired_density::{forecast_fourth_square_paired_density,PairedDensitySource,PairedDensityForecast,PairedDensityStatus},
    iv_fourth_square_curvature_box::{forecast_fourth_square_curvature_box,CurvatureBoxForecast,CurvatureBoxStatus},
};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Clone,Copy,PartialEq,Eq)]
pub(super) enum Mode {Joint,Registered,Curvature,Paired}
impl Mode {
    fn stem(self)->&'static str {match self {
        Self::Joint=>"fixed-current-joint", Self::Registered=>"cubic-registered", Self::Curvature=>"curvature-box", Self::Paired=>"paired-density",
    }}
    pub(super) fn schema(self,suffix:&str)->String {format!("clotho.iv-fourth-square-{}-{suffix}.v1",self.stem())}
    pub(super) fn identify(cmd:&str,prefix:&str)->Option<Self> {
        let stem=cmd.strip_prefix(prefix)?.strip_prefix("iv-fourth-square-")?;
        [Self::Joint,Self::Registered,Self::Curvature,Self::Paired].into_iter().find(|m|m.stem()==stem)
    }
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Sweep {side:f64,current_a:Vec<f64>,voltage_v:Vec<f64>,interpolate:Vec<bool>}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Target {id:String,current_a:f64}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct JointQuery {
    schema:String,case_id:String,held_side:f64,common_qualified_path:bool,
    sweeps:[Sweep;3],targets:Vec<Target>,delta:[f64;2],
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CubicQuery {
    schema:String,case_id:String,held_side:f64,train_sides:[f64;3],
    achieved_current_a:[f64;3],target_current_a:f64,anchor_voltage_v:[[f64;2];3],
    current_knots_a:[f64;4],stencil_voltage_v:[[[f64;2];4];3],delta_band:[f64;2],
    qualified_current_range_a:[f64;2],independently_registered:bool,common_law_qualified:bool,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CurvatureQuery {
    schema:String,case_id:String,held_side:f64,train_sides:[f64;3],actual_density:f64,
    source_voltage_v:[Option<[f64;2]>;3],quadratic_coefficient:Option<[f64;2]>,
    matched_density_branch_qualified:bool,independent_curvature_qualified:bool,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct PairedSource {density_a_m2:[f64;2],first_component_v:[f64;2],second_component_v:[f64;2],offset_v:[f64;2],common_offset:bool}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PairedQuery {
    schema:String,case_id:String,held_side:f64,train_sides:[f64;3],query_density_a_m2:f64,
    held_current_a:Option<f64>,sources:[PairedSource;3],qualified:bool,
}
pub(super) enum Query {Joint(JointQuery),Registered(CubicQuery),Curvature(CurvatureQuery),Paired(PairedQuery)}
impl PairedQuery {
    pub(super) fn target(&self)->Option<f64>{self.held_current_a}
    pub(super) fn density(&self)->f64{self.query_density_a_m2}
    pub(super) fn forecast(&self)->Result<PairedDensityForecast>{
        let sources=std::array::from_fn(|i|{let s=&self.sources[i];PairedDensitySource{density_a_m2:s.density_a_m2,
            first_component_v:s.first_component_v,second_component_v:s.second_component_v,offset_v:s.offset_v,common_offset:s.common_offset}});
        Ok(forecast_fourth_square_paired_density(self.train_sides,self.held_side,self.query_density_a_m2,self.held_current_a,sources,self.qualified)?)
    }
}
impl JointQuery {
    pub(super) fn registered(&self)->Result<JointFixedCurrentIssue>{
        let sweeps=std::array::from_fn(|i|{let s=&self.sweeps[i];InverseSweep{side:s.side,current_a:s.current_a.clone(),voltage_v:s.voltage_v.clone(),interpolate:s.interpolate.clone()}});
        let targets=self.targets.iter().map(|t|RegisteredCurrent{id:t.id.clone(),current_a:t.current_a}).collect::<Vec<_>>();
        Ok(issue_fourth_square_curve(&sweeps,self.held_side,&targets,self.delta)?)
    }
    pub(super) fn qualified(&self)->bool {self.common_qualified_path}
}
impl CubicQuery {
    pub(super) fn target(&self)->f64 {self.target_current_a}
    pub(super) fn forecast(&self)->Result<RegisteredCubicForecast> {
        Ok(forecast_fourth_square_cubic_registered(self.train_sides,self.held_side,self.achieved_current_a,self.target_current_a,
            self.anchor_voltage_v,self.current_knots_a,self.stencil_voltage_v,self.delta_band,self.qualified_current_range_a,
            self.independently_registered,self.common_law_qualified)?)
    }
}
impl CurvatureQuery {
    pub(super) fn density(&self)->f64 {self.actual_density}
    pub(super) fn forecast(&self)->Result<CurvatureBoxForecast> {
        Ok(forecast_fourth_square_curvature_box(self.train_sides,self.held_side,self.actual_density,self.source_voltage_v,
            self.quadratic_coefficient,self.matched_density_branch_qualified,self.independent_curvature_qualified)?)
    }
}
impl Query {
    pub(super) fn decode(m:Mode,v:Value)->Result<Self>{
        Ok(match m {Mode::Joint=>Self::Joint(serde_json::from_value(v)?), Mode::Registered=>Self::Registered(serde_json::from_value(v)?),Mode::Curvature=>Self::Curvature(serde_json::from_value(v)?),Mode::Paired=>Self::Paired(serde_json::from_value(v)?)})
    }
    pub(super) fn identity(&self)->(&str,f64){
        match self {Self::Joint(q)=>(&q.case_id,q.held_side),Self::Registered(q)=>(&q.case_id,q.held_side),Self::Curvature(q)=>(&q.case_id,q.held_side),Self::Paired(q)=>(&q.case_id,q.held_side)}
    }
    pub(super) fn issue(&self)->Result<Value>{
        let (id,side)=self.identity();
        if id.is_empty()||id.len()>160||id.trim()!=id||id.chars().any(char::is_control){return Err("Invalid registered case ID".into());}
        let (m,schema,query,result)=match self {
            Self::Joint(q)=>{
                let _=q.registered()?;
                (Mode::Joint,&q.schema,serde_json::to_value(q)?,json!({"status":if q.qualified(){"registered_for_joint_test"}else{"hold_path"},"targets":q.targets,
                    "scope":"One shared per-edge offset across the ordered held signed current roster; registered curves only, no extrapolation. Source payload is frozen before held voltage is supplied."}))
            }
            Self::Registered(q)=>{
                let f=q.forecast()?;
                let status=match f.status{RegisteredCubicStatus::Forecast=>"projected",RegisteredCubicStatus::Hold=>"hold",RegisteredCubicStatus::Incompatible=>"incompatible"};
                (Mode::Registered,&q.schema,serde_json::to_value(q)?,json!({"status":status,"reason":f.reason,"delta":f.offset,"density":f.density,
                    "lead_cubic":f.lead_cubic,"intrinsic_cubic":f.intrinsic_cubic,"uncorrected_voltage_v":f.uncorrected_voltage,
                    "lead_correction_v":f.lead_correction,"held_voltage_v":f.held_voltage,
                    "scope":"Separately registered achieved anchor currents; qualified common cubic law and hard stencil/anchor bounds. Display endpoints enclose exact bounds."}))
            }
            Self::Curvature(q)=>{
                let f=q.forecast()?;
                let status=match f.status{CurvatureBoxStatus::Projected=>"projected",CurvatureBoxStatus::MissingSupport=>"hold_missing_support",
                    CurvatureBoxStatus::UnqualifiedDensity=>"hold_density",CurvatureBoxStatus::UnqualifiedCurvature=>"hold_curvature",
                    CurvatureBoxStatus::IncompatibleCurvature=>"incompatible_curvature"};
                let enclosure=|x:Option<clotho_core::iv_fourth_square_curvature_box::CurvatureBoxBand>|x.map(|b|json!({"lower":b.lower,"upper":b.upper}));
                (Mode::Curvature,&q.schema,serde_json::to_value(q)?,json!({"status":status,"held_voltage_v":enclosure(f.voltage_v),
                    "no_prior_voltage_v":enclosure(f.no_prior_voltage_v),"source_implied_quadratic":enclosure(f.source_implied_quadratic),
                    "feasible_quadratic":enclosure(f.feasible_quadratic),
                    "scope":"Same achieved signed density and branch. Optional independently qualified hard coefficient of side squared, not a fitted held label."}))
            }
            Self::Paired(q)=>{
                let f=q.forecast()?;
                let status=match f.status{PairedDensityStatus::Projected=>"projected",PairedDensityStatus::Unqualified=>"hold_unqualified",PairedDensityStatus::DensityMismatch=>"hold_density"};
                (Mode::Paired,&q.schema,serde_json::to_value(q)?,json!({"status":status,"first_v":f.first_v,"second_v":f.second_v,"gap_v":f.gap_v,
                    "independent_gap_v":f.independent_gap_v,"first_power_w":f.first_power_w,"second_power_w":f.second_power_w,"gap_power_w":f.gap_power_w,
                    "scope":"Signed same-achieved-density branch pair; shared source offsets must be qualified. Actual held current is required for instantaneous terminal power, not energy."}))
            }
        };
        if *schema!=m.schema("query"){return Err("Wrong registered square query schema".into());}
        Ok(json!({"schema":m.schema("issued"),"query":query,"case_id":id,"held_side":side,"forecast":result}))
    }
}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown square forecast option".into());}
    // Deserialize the typed input directly: a Value map would collapse duplicate
    // keys before the concrete schema can reject ambiguous acquisition identities.
    let input=Path::new(required(opts,"--input")?);
    let q=match m {
        Mode::Joint=>Query::Joint(read_json(input)?), Mode::Registered=>Query::Registered(read_json(input)?),
        Mode::Curvature=>Query::Curvature(read_json(input)?), Mode::Paired=>Query::Paired(read_json(input)?),
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&q.issue()?)?)
}
