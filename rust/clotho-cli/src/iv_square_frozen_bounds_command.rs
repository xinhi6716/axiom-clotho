//! Frozen bounds from between-knot physics, relative reads or a shared uncertain reference.
use super::{create_file,iv_square_transfer_command::valid_id,repeat_endpoint_command::read_json,required,Result};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Clone,Copy,PartialEq,Eq)]
pub(super) enum Mode{Relative,Derivative,Short}
impl Mode{
    fn stem(self)->&'static str{match self{Self::Relative=>"relative-contrast",Self::Derivative=>"port-derivative",Self::Short=>"short-uncertain"}}
    pub(super) fn schema(self,suffix:&str)->String{format!("clotho.iv-square-{}-{suffix}.v1",self.stem())}
    pub(super) fn identify(s:&str,prefix:&str)->Option<Self>{
        let s=s.strip_prefix(prefix)?.strip_prefix("iv-square-")?;
        [Self::Relative,Self::Derivative,Self::Short].into_iter().find(|m|m.stem()==s)
    }
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Wire<T>{schema:String,pub case_id:String,pub config:T}
pub(super) trait Forecast{fn forecast(&self)->Result<Value>;}
fn issue<T:Serialize+Forecast>(m:Mode,q:&Wire<T>)->Result<Value>{
    if q.schema!=m.schema("query")||!valid_id(&q.case_id){return Err("Wrong frozen square query schema or case ID".into());}
    Ok(json!({"schema":m.schema("issued"),"case_id":q.case_id,"query":q,"forecast":q.config.forecast()?}))
}
pub(super) enum Query{Relative(Wire<Relative>),Derivative(Wire<Derivative>),Short(Wire<Short>)}
impl Query{
    pub(super) fn decode(m:Mode,data:Value)->Result<Self>{Ok(match m{
        Mode::Relative=>Self::Relative(serde_json::from_value(data)?),Mode::Derivative=>Self::Derivative(serde_json::from_value(data)?),
        Mode::Short=>Self::Short(serde_json::from_value(data)?),
    })}
    pub(super) fn case(&self)->&str{match self{Self::Relative(q)=>&q.case_id,Self::Derivative(q)=>&q.case_id,Self::Short(q)=>&q.case_id}}
    pub(super) fn issue(&self)->Result<Value>{match self{
        Self::Relative(q)=>issue(Mode::Relative,q),Self::Derivative(q)=>issue(Mode::Derivative,q),Self::Short(q)=>issue(Mode::Short,q),
    }}
}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown frozen square prediction option".into());}
    let p=Path::new(required(opts,"--input")?);
    let q=match m{Mode::Relative=>Query::Relative(read_json(p)?),Mode::Derivative=>Query::Derivative(read_json(p)?),Mode::Short=>Query::Short(read_json(p)?)};
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&q.issue()?)?)
}

use clotho_core::iv_square_relative_contrast::{project_relative_contrast,RelativeContrast,RelativeStatus,VoltageDifference};
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Edge{from:usize,to:usize,voltage_v:[f64;2]}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct LossRequest{center_v:[f64;2],scale_v:f64,independent_scale_qualified:bool}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Relative {
    pub sides:[f64;5],pub actual_density:f64,has_reference:bool,edges:Vec<Edge>,
    qualified:bool,loss:Option<LossRequest>,
}
impl Relative {
    pub(super) fn model(&self)->Result<RelativeContrast>{
        if !self.actual_density.is_finite(){return Err("Invalid independently registered signed density".into());}
        let edges=self.edges.iter().map(|e|VoltageDifference{from:e.from,to:e.to,voltage_v:e.voltage_v}).collect::<Vec<_>>();
        Ok(project_relative_contrast(self.sides,self.has_reference,&edges,self.qualified)?)
    }
}
impl Forecast for Relative{
    fn forecast(&self)->Result<Value>{
        let f=self.model()?;
        let status=match f.status(){RelativeStatus::Bounded=>"bounded",RelativeStatus::Unbounded=>"hold_unbounded",
            RelativeStatus::Incompatible=>"incompatible",RelativeStatus::Unqualified=>"hold_unqualified"};
        let loss=if let Some(x)=&self.loss{
            if !x.independent_scale_qualified{return Err("Relative-contrast loss normalizer must be independently fixed".into());}
            f.worst_loss(x.center_v,x.scale_v)?.map(|b|json!({"normalized_bracket":b.bracket,"error_le_u32":b.error_le_u32,"scale_v":b.scale_v}))
        }else{None};
        Ok(json!({"status":status,"contrast_v":f.contrast_v().map(|x|json!({"lower":x.lower,"upper":x.upper})),
            "outward_contrast_enclosure":f.finite_contrast_enclosure(),"gauge_endpoint_witnesses":f.endpoint_witnesses(),
            "relative_only_loss":loss,
            "scope":"Qualified signed differences constrain the five-geometry voltage contrast. No absolute voltage or V1 calibration row is imputed; any endpoint witness has an arbitrary gauge."}))
    }
}

use clotho_core::iv_square_port_derivative::{forecast_square_port_derivative,DerivativeForecast,DerivativeStatus,DerivativeSweep};
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Sweep{side:f64,current_a:Vec<f64>,port_v:Vec<f64>,slope_bounds:Vec<Option<[f64;2]>>}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Derivative {
    sweeps:[Sweep;3],pub held_side:f64,pub query_port_v:Vec<f64>,series_ohm:f64,lead_cubic:f64,
    qualified_current_a:[f64;2],assumptions_qualified:bool,max_bisections:usize,
}
impl Derivative {
    pub(super) fn model(&self)->Result<DerivativeForecast>{
        let sweeps=std::array::from_fn(|i|{let s=&self.sweeps[i];DerivativeSweep{side:s.side,current_a:s.current_a.clone(),
            port_v:s.port_v.clone(),slope_bounds:s.slope_bounds.clone()}});
        Ok(forecast_square_port_derivative(&sweeps,self.held_side,&self.query_port_v,self.series_ohm,self.lead_cubic,
            self.qualified_current_a,self.assumptions_qualified,self.max_bisections)?)
    }
}
impl Forecast for Derivative {
    fn forecast(&self)->Result<Value>{
        let f=self.model()?;
        let status=match f.status{DerivativeStatus::Forecast=>"projected",DerivativeStatus::Hold=>"hold",DerivativeStatus::Incompatible=>"incompatible"};
        Ok(json!({"status":status,"reason":f.reason,"supported_knots":f.supported_knots,"supported_cells":f.supported_cells,
            "supported_components":f.supported_components,"points":f.points.into_iter().map(|x|json!({"port_v":x.port_v,
                "current_a":x.current_a,"reason":x.reason})).collect::<Vec<_>>(),
            "scope":"Exact common route and independently qualified local derivative bounds per source edge. Unsupported edges are not interpolated; marginal held current at each actual terminal voltage."}))
    }
}
use clotho_core::iv_square_short_uncertain::{forecast_square_short_uncertain,ShortCalibration,ShortComplexValue,
    UncertainShortDisk,UncertainShortForecast,UncertainShortStatus,UncertainTargetStatus};
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct ShortDisk{center:[f64;2],radius:f64}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Reference{side:f64,measured:[f64;2]}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Short {
    train_sides:[f64;3],source_measured:[[f64;2];3],short:ShortDisk,pub held_sides:Vec<f64>,
    calibration:Option<Reference>,pub frequency_hz:f64,qualified:bool,
}
impl Short {
    pub(super) fn model(&self)->Result<UncertainShortForecast>{
        if !self.frequency_hz.is_finite()||self.frequency_hz<=0.0{return Err("Finite positive registered frequency required".into());}
        let s=UncertainShortDisk{center:self.short.center,radius:self.short.radius};
        let cal=self.calibration.as_ref().map(|c|ShortCalibration{side:c.side,measured:c.measured});
        Ok(forecast_square_short_uncertain(self.train_sides,self.source_measured,s,&self.held_sides,cal,self.qualified)?)
    }
}
fn complex(c:ShortComplexValue)->Value {json!({"re":c.re,"im":c.im})}
impl Forecast for Short {
    fn forecast(&self)->Result<Value>{
        let f=self.model()?;
        let status=match f.status{UncertainShortStatus::Issued=>"issued",UncertainShortStatus::Unqualified=>"hold_unqualified",
            UncertainShortStatus::SourceSingularity=>"hold_source_singularity",UncertainShortStatus::CalibrationIncompatible=>"incompatible_calibration"};
        let points=f.points.into_iter().map(|p|{
            let region=match p.status{UncertainTargetStatus::Bounded=>"bounded_rational_image",UncertainTargetStatus::PolePossible=>"pole_possible",
                UncertainTargetStatus::OnlyPole=>"no_finite_value"};
            json!({"held_side":p.held_side,"region":region,"numerator":p.numerator.map(complex),"denominator":p.denominator.map(complex),
                "finite_values":p.finite_values.map(|a|a.into_iter().map(complex).collect::<Vec<_>>())})
        }).collect::<Vec<_>>();
        Ok(json!({"status":status,"short_candidates":f.short_candidates.map(|a|a.into_iter().map(complex).collect::<Vec<_>>()),
            "frequency_hz":self.frequency_hz,"points":points,
            "scope":"One common uncertain SHORT in the registered complex measured-terminal plane. Polynomial coefficients are displayed brackets in ascending degree, not an independent box model."}))
    }
}
