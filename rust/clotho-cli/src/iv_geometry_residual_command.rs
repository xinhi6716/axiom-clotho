//! Offline four-arm fit/predict with a separate readback-only crossing scorer.
use super::{create_file, repeat_endpoint_command::read_json, required, Result};
use clotho_core::{
    iv_geometry_endpoint_audit::{
        paired_geometry_endpoints, summarize_geometry_endpoints, GeometryEndpoint, GeometryEndpointStatus,
    },
    iv_geometry_residual::GeometryResidual,
    iv_geometry_residual_model::{GeometryResidualKnot, GeometryResidualModel, RESIDUAL_ARMS},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Train {
    schema_version:u32, branches:Vec<String>,
    low_diameter:f64, high_diameter:f64, low_a:Vec<f64>, high_a:Vec<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query { schema_version:u32, diameter:f64 }
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved { schema_version:u32, kind:String, branches:Vec<String>, coefficients:Vec<SavedKnot> }
#[derive(Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
enum SavedKnot {
    Fallback { current_a:f64 },
    Model { log_mid_diameter:f64, log_mid_magnitude:f64, negative:bool, raw_exponent:f64,
            exponent:f64, clipped:bool, smooth_exponent:f64, half_exponent:f64 },
}
impl From<GeometryResidualKnot> for SavedKnot {
    fn from(value:GeometryResidualKnot)->Self {
        match value {
            GeometryResidualKnot::Fallback{current_a} => Self::Fallback{current_a},
            GeometryResidualKnot::Model{fit,smooth_exponent,half_exponent} => Self::Model{
                log_mid_diameter:fit.log_mid_diameter,log_mid_magnitude:fit.log_mid_magnitude,
                negative:fit.negative,raw_exponent:fit.raw_exponent,exponent:fit.exponent,
                clipped:fit.clipped,smooth_exponent,half_exponent},
        }
    }
}
impl From<SavedKnot> for GeometryResidualKnot {
    fn from(value:SavedKnot)->Self {
        match value {
            SavedKnot::Fallback{current_a} => Self::Fallback{current_a},
            SavedKnot::Model{log_mid_diameter,log_mid_magnitude,negative,raw_exponent,exponent,clipped,
                smooth_exponent,half_exponent} => Self::Model{
                    fit:GeometryResidual{log_mid_diameter,log_mid_magnitude,negative,
                        raw_exponent,exponent,clipped},smooth_exponent,half_exponent},
        }
    }
}
const KIND:&str="clotho.signed_geometry_midpoint";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Score {
    schema_version:u32, branches:Vec<String>, prediction:Vec<Option<f64>>,
    observed:Vec<Option<f64>>, threshold_a:f64,
}
fn schema(v:u32)->Result<()>{
    if v!=1 {return Err("Unsupported geometry residual schema version".into());}
    Ok(())
}
fn fit(d:Train)->Result<Value>{
    schema(d.schema_version)?;
    let m=GeometryResidualModel::fit(d.branches,d.low_diameter,d.high_diameter,&d.low_a,&d.high_a)?;
    Ok(serde_json::to_value(Saved{schema_version:1,kind:KIND.into(),branches:m.branches,
        coefficients:m.knots.into_iter().map(Into::into).collect()})?)
}
fn predict(saved:Saved,q:Query)->Result<Value>{
    schema(q.schema_version)?;
    schema(saved.schema_version)?;
    if saved.kind!=KIND{return Err("Wrong geometry residual artifact type".into());}
    let m=GeometryResidualModel{branches:saved.branches,knots:saved.coefficients.into_iter().map(Into::into).collect()};
    let v=m.predict(q.diameter)?;
    let arms:Vec<_>=RESIDUAL_ARMS.into_iter().zip(v).map(|(name,current_a)|json!({"name":name,"current_a":current_a})).collect();
    Ok(json!({"schema_version":1,"branches":m.branches,"arms":arms}))
}
fn endpoint(e:GeometryEndpoint)->Value {
    match e {
        GeometryEndpoint::Hit(ordinal)=>json!({"kind":"hit","ordinal":ordinal}),
        GeometryEndpoint::NoHit=>json!({"kind":"no_hit"}),
        GeometryEndpoint::Hold=>json!({"kind":"hold"}),
    }
}
fn status(s:GeometryEndpointStatus)->&'static str{
    use GeometryEndpointStatus::*;
    match s {SameHit=>"same_hit",BothNoHit=>"both_no_hit",PredictedEarly=>"predicted_early",
        PredictedLate=>"predicted_late",FalseHit=>"false_hit",Miss=>"miss",Hold=>"hold"}
}
fn score(d:Score)->Result<Value>{
    schema(d.schema_version)?;
    if d.branches.len()>4096{return Err("Geometry endpoint scoring roster too large".into());}
    let pairs=paired_geometry_endpoints(&d.branches,&d.prediction,&d.observed,d.threshold_a)?;
    let c=summarize_geometry_endpoints(&pairs)?;
    let pairs:Vec<_>=pairs.into_iter().map(|p|json!({"branch":p.branch,"predicted":endpoint(p.predicted),
        "observed":endpoint(p.observed),"status":status(p.status)})).collect();
    Ok(json!({"schema_version":1,"threshold_a":d.threshold_a,"pairs":pairs,
        "counts":{"same_hit":c.same_hit,"both_no_hit":c.both_no_hit,"predicted_early":c.predicted_early,
            "predicted_late":c.predicted_late,"false_hit":c.false_hit,"miss":c.miss,"hold":c.hold,
            "declared":c.declared(),"evaluable":c.evaluable(),"evaluable_observed_hits":c.evaluable_observed_hits()},
        "scope":"Signed first acquired knot at or above threshold; not a physical switching event."}))
}
pub(super) fn run(opts:&HashMap<String,String>,cmd:&str)->Result<()>{
    if opts.keys().any(|k| k!="--input"&&k!="--out" && !(cmd=="predict-iv-geometry-residual"&&k=="--artifact")){
        return Err("Unknown option for geometry residual workflow".into());
    }
    let p=Path::new(required(opts,"--input")?);
    let v=match cmd {
        "fit-iv-geometry-residual"=>fit(read_json(p)?)?,
        "predict-iv-geometry-residual"=>predict(read_json(Path::new(required(opts,"--artifact")?))?,read_json(p)?)?,
        "score-iv-geometry-residual"=>score(read_json(p)?)?,
        _=>return Err("Unknown geometry residual command".into()),
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec_pretty(&v)?)
}
