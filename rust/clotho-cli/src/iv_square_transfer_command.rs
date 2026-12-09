//! Label-free measured-port transfer, with registered fixture calibration.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Clone,Copy,PartialEq,Eq)]
pub(super) enum Mode {Port,Short}
impl Mode {
    fn stem(self)->&'static str{match self{Self::Port=>"registered-port",Self::Short=>"short-spectrum"}}
    pub(super) fn schema(self,suffix:&str)->String{format!("clotho.iv-square-{}-{suffix}.v1",self.stem())}
    pub(super) fn identify(cmd:&str,prefix:&str)->Option<Self>{
        let s=cmd.strip_prefix(prefix)?.strip_prefix("iv-square-")?;
        [Self::Port,Self::Short].into_iter().find(|m|m.stem()==s)
    }
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Wire<T>{pub schema:String,pub case_id:String,pub config:T}
pub(super) fn valid_id(s:&str)->bool{
    !s.is_empty()&&s.len()<=160&&s==s.trim()&&!s.chars().any(char::is_control)
}
pub(super) fn same(a:f64,b:f64)->bool {a.to_bits()==b.to_bits()}
pub(super) fn band(b:[f64;2])->Result<[f64;2]>{
    if b[0].is_finite()&&b[1].is_finite()&&b[0]<=b[1]{Ok(b)}else{Err("Expected finite ordered hard band".into())}
}
pub(super) trait Forecast{fn forecast(&self)->Result<Value>;}
fn issue<T:Forecast+Serialize>(m:Mode,q:&Wire<T>)->Result<Value>{
    if q.schema!=m.schema("query")||!valid_id(&q.case_id){return Err("Invalid measured-port query schema or case ID".into());}
    Ok(json!({"schema":m.schema("issued"),"case_id":q.case_id,"query":q,"forecast":q.config.forecast()?}))
}
pub(super) enum Query{Port(Wire<Port>),Short(Wire<Short>)}
impl Query{
    pub(super) fn decode(m:Mode,v:Value)->Result<Self>{Ok(match m{
        Mode::Port=>Self::Port(serde_json::from_value(v)?),Mode::Short=>Self::Short(serde_json::from_value(v)?),
    })}
    pub(super) fn id(&self)->&str{match self{Self::Port(x)=>&x.case_id,Self::Short(x)=>&x.case_id}}
    pub(super) fn issue(&self)->Result<Value>{match self{Self::Port(x)=>issue(Mode::Port,x),Self::Short(x)=>issue(Mode::Short,x)}}
}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown measured-port prediction option".into());}
    let p=Path::new(required(opts,"--input")?);
    let q=match m{Mode::Port=>Query::Port(read_json(p)?),Mode::Short=>Query::Short(read_json(p)?)};
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&q.issue()?)?)
}

use clotho_core::{
    iv_square_registered_port_iv::{forecast_square_registered_port_iv,MatchedLocalPair,PortSweep,PortIvForecast,PortIvStatus},
    iv_square_short_spectrum::{forecast_square_short_spectrum,ShortDisk,ShortSpectrumForecast,ShortSpectrumStatus,ShortTargetStatus},
};
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Pair{id:String,current_a:[f64;2],port_v:[f64;2],independently_matched:bool}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Sweep{side:f64,current_a:Vec<f64>,port_v:Vec<f64>,interpolate:Vec<bool>}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Port {
    pairs:[Pair;3],sweeps:[Sweep;3],pub held_side:f64,pub query_port_v:Vec<f64>,
    qualified_current_a:[f64;2],common_branch_and_path_qualified:bool,max_bisections:usize,
}
impl Port {
    pub(super) fn model(&self)->Result<PortIvForecast>{
        let p=std::array::from_fn(|i|{let p=&self.pairs[i];MatchedLocalPair{id:p.id.clone(),current_a:p.current_a,
            port_v:p.port_v,independently_matched:p.independently_matched}});
        let s=std::array::from_fn(|i|{let s=&self.sweeps[i];PortSweep{side:s.side,current_a:s.current_a.clone(),
            port_v:s.port_v.clone(),interpolate:s.interpolate.clone()}});
        Ok(forecast_square_registered_port_iv(&p,&s,self.held_side,&self.query_port_v,self.qualified_current_a,self.common_branch_and_path_qualified,self.max_bisections)?)
    }
}
impl Forecast for Port{
    fn forecast(&self)->Result<Value>{
        let f=self.model()?;
        let status=match f.status{PortIvStatus::Forecast=>"projected",PortIvStatus::Hold=>"hold",PortIvStatus::Incompatible=>"incompatible"};
        let points=f.points.into_iter().map(|p|json!({"port_v":p.port_v,"current_a":p.current_a,"reason":p.reason})).collect::<Vec<_>>();
        Ok(json!({"status":status,"reason":f.reason,"series_ohm":f.series_ohm,"lead_cubic":f.lead_cubic,"points":points,
            "scope":"Actual held terminal-voltage queries. Two separately matched local reference secants plus a frozen independent challenge; registered source support only."}))
    }
}

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Disk{center:[f64;2],radius:f64}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Short {
    train_sides:[f64;3],pub held_sides:Vec<f64>,pub frequency_hz:f64,short:[f64;2],sources:[Disk;3],qualified:bool,
}
impl Short{
    pub(super) fn model(&self)->Result<ShortSpectrumForecast>{
        if !self.frequency_hz.is_finite()||self.frequency_hz<=0.0{return Err("A finite positive physically registered frequency is required".into());}
        let sources=std::array::from_fn(|i|{let s=&self.sources[i];ShortDisk{center:s.center,radius:s.radius}});
        Ok(forecast_square_short_spectrum(self.train_sides,&self.held_sides,self.short,sources,self.qualified)?)
    }
}
impl Forecast for Short{
    fn forecast(&self)->Result<Value>{
        let f=self.model()?;
        let status=match f.status{ShortSpectrumStatus::Issued=>"issued",ShortSpectrumStatus::Unqualified=>"hold_unqualified",
            ShortSpectrumStatus::SourceAtShort=>"hold_source_at_short",ShortSpectrumStatus::SourceTouchesShort=>"hold_source_touches_short",
            ShortSpectrumStatus::SourceContainsShort=>"hold_source_contains_short"};
        let circle=|x:clotho_core::iv_square_short_spectrum::ShortCircle|json!({"center_re":x.center_re,"center_im":x.center_im,"radius":x.radius});
        let pts=f.points.into_iter().map(|p|{
            let r=match p.status{ShortTargetStatus::Bounded=>"bounded_closed_circle",ShortTargetStatus::BoundaryPole=>"closed_half_plane",
                ShortTargetStatus::InteriorPole=>"closed_exterior",ShortTargetStatus::OnlyPole=>"no_finite_value"};
            json!({"held_side":p.held_side,"region":r,"transformed_disk":circle(p.transformed_disk),
                "measured_circle":p.measured_circle.map(&circle),"measured_half_plane":p.measured_half_plane.map(|h|json!({
                    "normal_re":h.normal_re,"normal_im":h.normal_im,"lower_dot":h.lower_dot}))})
        }).collect::<Vec<_>>();
        Ok(json!({"status":status,"frequency_hz":self.frequency_hz,"points":pts,
            "scope":"Measured terminal complex quantity at one registered frequency and plane, fixed SHORT and independent source disks. Not material permittivity or full calibration."}))
    }
}
