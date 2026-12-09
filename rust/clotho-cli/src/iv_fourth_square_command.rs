//! Label-free held fabricated-geometry forecasts, with distinct physical contracts.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{
    iv_fourth_square_cubic::{forecast_fourth_square_cubic,FourthCubicForecast,FourthCubicStatus},
    iv_fourth_square_fixed_current::{forecast_fourth_square_fixed_current,FixedCurrentStatus,InverseSweep,VoltageSupport},
    iv_fourth_square_state_crossover::{forecast_fourth_square_state_crossover,StateCrossoverStatus},
    iv_fourth_square_sparse_density::{forecast_fourth_sparse_density,SparseDensityStatus,SparseDensityMode,SparseDensityForecast},
};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Clone,Copy,PartialEq,Eq)]
pub(super) enum Mode { Fixed, Sparse, Cubic, State }
impl Mode {
    pub(super) fn stem(self)->&'static str {
        match self {Self::Fixed=>"fixed-current",Self::Sparse=>"sparse-density",Self::Cubic=>"cubic",Self::State=>"state-crossover"}
    }
    pub(super) fn schema(self,suffix:&str)->String {format!("clotho.iv-fourth-square-{}-{suffix}.v1",self.stem())}
    pub(super) fn identify(cmd:&str,prefix:&str)->Option<Self> {
        let stem=cmd.strip_prefix(prefix)?.strip_prefix("iv-fourth-square-")?;
        [Self::Fixed,Self::Sparse,Self::Cubic,Self::State].into_iter().find(|m| m.stem()==stem)
    }
}

#[derive(Clone,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sweep {
    side:f64,current_a:Vec<f64>,voltage_v:Vec<f64>,interpolate:Vec<bool>,
}
#[derive(Clone,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FixedQuery {
    schema:String,case_id:String,common_qualified_path:bool,
    sweeps:[Sweep;3],held_side:f64,held_current_a:Vec<f64>,delta:[f64;2],
}
#[derive(Clone,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StateQuery {
    schema:String,case_id:String,common_qualified_path:bool,
    sides:[f64;3],conductance_s:[[f64;3];2],held_side:f64,
}

#[derive(Clone,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SparseQuery {
    schema:String,case_id:String,common_qualified_path:bool,
    train_sides:[f64;3],held_side:f64,reference:usize,
    anchor_density:f64,query_density:f64,anchor_v:[Option<[f64;2]>;3],reference_v:[f64;2],
}
impl SparseQuery {
    fn forecast(&self)->Result<SparseDensityForecast> {
        if self.schema!=Mode::Sparse.schema("query") {return Err("Wrong sparse-density query schema".into());}
        Ok(forecast_fourth_sparse_density(self.train_sides,self.held_side,self.reference,
            self.anchor_density,self.query_density,self.anchor_v,self.reference_v,self.common_qualified_path)?)
    }
}

#[derive(Clone,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CubicQuery {
    schema:String,case_id:String,common_qualified_path:bool,
    train_sides:[f64;3],held_side:f64,current_knots:[f64;4],train_voltage:[[f64;4];3],
    delta_band:[f64;2],max_bisections:usize,
}
impl CubicQuery {
    fn checked(&self)->Result<()> {
        if self.schema!=Mode::Cubic.schema("query") || !four_distinct(self.train_sides,self.held_side)
            || !bands(self.delta_band) || self.current_knots.iter().chain(self.train_voltage.iter().flatten()).any(|x|!x.is_finite()) {
            return Err("Invalid fixed four-knot cubic calibration schema or finite inputs".into());
        }
        Ok(())
    }
    fn forecast(&self)->Result<FourthCubicForecast> {
        Ok(forecast_fourth_square_cubic(self.train_sides,self.held_side,self.current_knots,
            self.train_voltage,self.delta_band,self.max_bisections)?)
    }
}

pub(super) enum Query { Fixed(FixedQuery), Sparse(SparseQuery), Cubic(CubicQuery), State(StateQuery) }

fn case_id_ok(s:&str)->bool {
    !s.is_empty() && s.len()<=160 && s.trim()==s && !s.chars().any(char::is_control)
}
fn positive(x:f64)->bool {x.is_finite() && x>0.}
fn bands(x:[f64;2])->bool {x[0].is_finite() && x[1].is_finite() && x[0]<=x[1]}
fn increasing_or_decreasing(a:&[f64])->bool {
    a.windows(2).all(|v|v[0]<v[1]) || a.windows(2).all(|v|v[0]>v[1])
}
fn four_distinct(sides:[f64;3],held:f64)->bool {
    positive(held) && sides.into_iter().all(positive)
        && sides[0]!=sides[1] && sides[0]!=sides[2] && sides[1]!=sides[2] && !sides.contains(&held)
}
fn support(x:VoltageSupport)->Value {
    json!({"lower":x.lower,"upper":x.upper,"lower_attained":x.lower_attained,"upper_attained":x.upper_attained})
}

impl FixedQuery {
    fn checked(&self)->Result<()> {
        if !four_distinct(std::array::from_fn(|i|self.sweeps[i].side),self.held_side)
            || !bands(self.delta) || !(1..=96).contains(&self.held_current_a.len())
            || self.held_current_a.iter().any(|x|!x.is_finite())
            || !increasing_or_decreasing(&self.held_current_a)
            || self.sweeps.iter().any(|t| !(1..=512).contains(&t.current_a.len())
                || t.current_a.len()!=t.voltage_v.len()
                || t.interpolate.len()+1!=t.current_a.len()
                || !increasing_or_decreasing(&t.current_a)
                || t.current_a.iter().chain(&t.voltage_v).any(|x|!x.is_finite())) {
            return Err("Invalid held current roster, exact δ band, geometry or frozen inverse sweep".into());
        }
        Ok(())
    }
    fn sweeps(&self)->[InverseSweep;3] {
        std::array::from_fn(|i| {
            let src=&self.sweeps[i]; InverseSweep{side:src.side,current_a:src.current_a.clone(),
                voltage_v:src.voltage_v.clone(),interpolate:src.interpolate.clone()}
        })
    }
}

impl Query {
    pub(super) fn from_value(mode:Mode,raw:Value)->Result<Self> {
        Ok(match mode {
            Mode::Fixed=>Self::Fixed(serde_json::from_value(raw)?),
            Mode::Sparse=>Self::Sparse(serde_json::from_value(raw)?),
            Mode::Cubic=>Self::Cubic(serde_json::from_value(raw)?),
            Mode::State=>Self::State(serde_json::from_value(raw)?),
        })
    }
    pub(super) fn identity(&self)->(&str,f64) {
        match self {Self::Fixed(q)=>(&q.case_id,q.held_side),Self::Sparse(q)=>(&q.case_id,q.held_side),Self::Cubic(q)=>(&q.case_id,q.held_side),Self::State(q)=>(&q.case_id,q.held_side)}
    }
    pub(super) fn issue(&self)->Result<Value> {
        let (id,held)=self.identity();
        if !case_id_ok(id) { return Err("Invalid registered fourth-geometry case ID".into()); }
        match self {
            Self::Fixed(q)=>{
                let m=Mode::Fixed;
                if q.schema!=m.schema("query"){return Err("Wrong fixed-current query schema".into());}
                q.checked()?;
                let sweeps=q.sweeps();
                let mut points=Vec::with_capacity(q.held_current_a.len());
                for &current_a in &q.held_current_a {
                    if !q.common_qualified_path {
                        points.push(json!({"current_a":current_a,"status":"hold_path","voltage_v":[]}));
                        continue;
                    }
                    let f=forecast_fourth_square_fixed_current(&sweeps,held,current_a,q.delta)?;
                    points.push(json!({"current_a":current_a,"status":match f.status {
                        FixedCurrentStatus::Complete=>"complete",FixedCurrentStatus::Partial=>"partial",
                        FixedCurrentStatus::NoSupport=>"no_support"},
                        "voltage_v":f.voltage_v.into_iter().map(support).collect::<Vec<Value>>() }));
                }
                Ok(json!({"schema":m.schema("issued"),"query":q,"case_id":id,"held_side":held,
                    "points":points,"scope":"Marginal support for each frozen signed held current under three same-state square sweeps and one common per-edge delta range. Registered adjacent interpolation only; no extrapolation or bridging. Individual feasibility at several currents does not certify any shared delta for an entire sweep."}))
            }
            Self::Sparse(q)=>{
                let m=Mode::Sparse;
                let f=q.forecast()?;
                let gain=f.uniform_read_error_gain();
                Ok(json!({"schema":m.schema("issued"),"query":q,"case_id":id,"held_side":held,
                    "status":match f.status {
                        SparseDensityStatus::Projected=>"projected",SparseDensityStatus::Unqualified=>"hold_path",
                        SparseDensityStatus::MissingAnchor=>"missing_anchor",SparseDensityStatus::IncompatibleReference=>"incompatible_reference",
                        SparseDensityStatus::OppositePolarity=>"opposite_polarity"},
                    "mode":match f.mode {
                        SparseDensityMode::ThreeAnchor=>"three_anchor",SparseDensityMode::BalancedContrast=>"balanced_contrast",
                        SparseDensityMode::SameDensity=>"same_density",SparseDensityMode::ZeroDensity=>"zero_density"},
                    "voltage_v":f.voltage_v.map(|v|json!({"lower":v.lower,"upper":v.upper})), "uniform_read_error_gain":gain,
                    "scope":"Signed common material density is externally registered in the same qualified branch and state. Only anchor and reference inputs enter. Held voltage at that density is not a physical-current label without an independently qualified area."}))
            }
            Self::Cubic(q)=>{
                let m=Mode::Cubic;
                q.checked()?;
                let mut out=json!({"schema":m.schema("issued"),"query":q,"case_id":id,"held_side":held,
                    "status":"hold_path","offset":null,"lead_cubic":null,"intrinsic_cubic":null,
                    "held_cubic":null,"train_cubic":null,"bisections":null,
                    "scope":"Four equal-current-spacing knots isolate a cubic contrast under a shared cubic lead and intrinsic density law. Offset is per edge. Directed outer uncertainty is not an attained range. This predicts a contrast coefficient, not absolute held voltage."});
                if q.common_qualified_path {
                    let f=q.forecast()?;
                    out["status"]=json!(match f.status{FourthCubicStatus::Exact=>"exact",FourthCubicStatus::Bounded=>"bounded",
                        FourthCubicStatus::Flat=>"flat",FourthCubicStatus::Incompatible=>"incompatible",FourthCubicStatus::Hold=>"hold"});
                    out["offset"]=json!(f.offset);out["lead_cubic"]=json!(f.lead_cubic);
                    out["intrinsic_cubic"]=json!(f.intrinsic_cubic);out["held_cubic"]=json!(f.held_cubic);
                    out["train_cubic"]=json!(f.train_cubic);out["bisections"]=json!(f.bisections);
                }
                Ok(out)
            }
            Self::State(q)=>{
                let m=Mode::State;
                if q.schema!=m.schema("query") || !four_distinct(q.sides,held)
                    || q.conductance_s.iter().flatten().any(|&x|!positive(x)) {
                    return Err("Wrong state-crossover schema or invalid positive fourth-shape calibration".into());
                }
                let mut out=json!({"schema":m.schema("issued"),"query":q,"case_id":id,"held_side":held,
                    "status":"hold_path","held_s":[null,null],"background_s":null,"series_ohm":null,"side_shift":null,
                    "scope":"Two separately reproduced local-ohmic state slopes and three shared square geometries. Background and series are common; side_shift is the full common shift, not the shift per edge. Held states are point predictions under the qualified model, not new-process validation or layer-scale material identification."});
                if q.common_qualified_path {
                    let f=forecast_fourth_square_state_crossover(q.sides,q.conductance_s,held)?;
                    out["status"]=json!(match f.status {
                        StateCrossoverStatus::Projected=>"projected",
                        StateCrossoverStatus::IndistinguishableStates=>"indistinguishable_states",
                        StateCrossoverStatus::IncompatibleStateMap=>"incompatible_state_map",
                        StateCrossoverStatus::IncompatibleGeometry=>"incompatible_geometry"});
                    out["held_s"]=json!(f.held_s);out["background_s"]=json!(f.background_s);
                    out["series_ohm"]=json!(f.series_ohm);out["side_shift"]=json!(f.side_shift);
                }
                Ok(out)
            }
        }
    }
    pub(super) fn held_fixed(&self,current:f64,band:[f64;2])->Result<Option<bool>> {
        let Self::Fixed(q)=self else {return Err("Wrong fixed-current forecast mode".into());};
        if !bands(band)||!current.is_finite()
            || !q.held_current_a.iter().any(|c|c.to_bits()==current.to_bits()) {
            return Err("Held voltage must bind a registered signed current knot and finite closed band".into());
        }
        if !q.common_qualified_path {return Ok(None);}
        Ok(forecast_fourth_square_fixed_current(&q.sweeps(),q.held_side,current,q.delta)?.accepts_held_band(band)?)
    }

    pub(super) fn held_sparse(&self,band:[f64;2],source:Option<usize>)->Result<Option<bool>> {
        let Self::Sparse(q)=self else {return Err("Wrong sparse-density forecast mode".into());};
        if !bands(band){return Err("Held voltage requires a finite closed band".into());}
        let f=q.forecast()?;
        Ok(match source {
            Some(slot)=>f.check_source_query(slot,band)?,
            None=>f.score_held_band(band)?,
        })
    }

    pub(super) fn held_source_queries(&self,source:[Option<[f64;2]>;3])->Result<Option<bool>> {
        let Self::Sparse(q)=self else {return Err("Wrong sparse-density source-check mode".into());};
        if !source.iter().flatten().all(|b|bands(*b)) || source.iter().all(Option::is_none) {
            return Err("Need at least one finite closed source voltage band".into());
        }
        Ok(q.forecast()?.check_source_queries(source)?)
    }

    pub(super) fn held_cubic(&self,band:[f64;2])->Result<Option<bool>> {
        let Self::Cubic(q)=self else {return Err("Wrong fourth-geometry cubic mode".into());};
        if !bands(band) {return Err("Held cubic coefficient needs a finite closed band".into());}
        if !q.common_qualified_path{return Ok(None);}
        Ok(q.forecast()?.accepts_held_band(band)?)
    }

    pub(super) fn held_state(&self,band:[[f64;2];2])->Result<Option<bool>> {
        let Self::State(q)=self else {return Err("Wrong state-crossover forecast mode".into());};
        if band.into_iter().any(|b|!bands(b)) {return Err("Held states must be ordered finite conductance bands".into());}
        if !q.common_qualified_path{return Ok(None);}
        Ok(forecast_fourth_square_state_crossover(q.sides,q.conductance_s,q.held_side)?.accepts_held_bands(band)?)
    }
}

pub(super) fn run(opts:&HashMap<String,String>,mode:Mode)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown fourth-geometry forecast option".into());}
    let path=Path::new(required(opts,"--input")?);
    let q=match mode {
        Mode::Fixed=>Query::Fixed(read_json(path)?),
        Mode::Sparse=>Query::Sparse(read_json(path)?),
        Mode::Cubic=>Query::Cubic(read_json(path)?),
        Mode::State=>Query::State(read_json(path)?),
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&q.issue()?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn held_current_knot_uses_same_actual_current_not_same_nominal_density() {
        let raw=json!({
            "schema":Mode::Fixed.schema("query"),"case_id":"square-4",
            "common_qualified_path":true,"held_side":3,"held_current_a":[1],"delta":[0,0],
            "sweeps":[{"side":1,"current_a":[0,16],"voltage_v":[0,16],"interpolate":[true]},
                      {"side":2,"current_a":[0,16],"voltage_v":[0,16],"interpolate":[true]},
                      {"side":4,"current_a":[0,16],"voltage_v":[0,16],"interpolate":[true]}]
        });
        let out=Query::from_value(Mode::Fixed,raw.clone()).unwrap().issue().unwrap();
        assert_eq!(out["points"][0]["voltage_v"][0]["lower"],json!([1.,1.]));
        let mut labeled=raw;
        labeled["held_voltage_v"]=json!([1,1]);
        assert!(Query::from_value(Mode::Fixed,labeled).is_err());
    }
    #[test]
    fn sparse_uses_only_anchor_and_reference_rows() {
        let raw=json!({
            "schema":Mode::Sparse.schema("query"),"case_id":"matched-J",
            "common_qualified_path":true,"train_sides":[2,4,8],"held_side":6,"reference":1,
            "anchor_density":1,"query_density":2,"anchor_v":[[4,4],null,[64,64]],"reference_v":[32,32]
        });
        let q=Query::from_value(Mode::Sparse,raw).unwrap();
        let out=q.issue().unwrap();
        assert_eq!(out["status"],"projected");
        assert_eq!(out["mode"],"balanced_contrast");
        assert_eq!(out["voltage_v"]["lower"],json!([72.,72.]));
    }
    #[test]
    fn state_crossover_keeps_two_distinct_effective_state_curves() {
        let raw=json!({"schema":Mode::State.schema("query"),"case_id":"crossover",
            "common_qualified_path":true,"held_side":3,"sides":[1,2,4],
            "conductance_s":[[80,120,152],[120,150,165]]});
        let q=Query::from_value(Mode::State,raw).unwrap();
        let out=q.issue().unwrap();
        assert_eq!(out["status"],"projected");
        let a=out["held_s"][0][0].as_f64().unwrap();
        let b=out["held_s"][0][1].as_f64().unwrap();
        assert_eq!(b.to_bits(),a.to_bits()+1);
        assert_eq!(q.held_state([[a,a],[160.,161.]]).unwrap(),Some(false));
        assert_eq!(q.held_state([[a,b],[160.,161.]]).unwrap(),Some(true));
    }
}
