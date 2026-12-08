//! Predict a complete held factorial I–V corner from three preaggregated,
//! aligned training corners. The scoped model is additive at declared levels.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{
    iv_factorial_curve::{predict_factorial_curve,FactorialControl,FactorialKnot},
    iv_factorial_geometry::{FactorialGeometry,GeometryPoint},
};
use serde::{Deserialize,Serialize};
use std::{collections::HashMap,path::Path};

const PREDICT_REQUEST:&str="clotho.iv-factorial-predict-request.v1";
const PREDICTION:&str="clotho.iv-factorial-prediction.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Design {
    areas_um2:[f64;2], perimeters_um:[f64;2],
    area_tol_um2:f64, perimeter_tol_um:f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cell { corner:usize, area_um2:f64, perimeter_um:f64 }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainKnot { branch:String, voltage_v:f64, currents_a:[Option<f64>;4], errors_a:[Option<f64>;4] }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema:String, design:Design, cells:Vec<Cell>, held_cell:usize,
    knots:Vec<TrainKnot>,
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Band { center_a:f64, radius_a:f64 }

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictionKnot {
    branch:String, voltage_v:f64,
    additive:Band, area_only:Band, perimeter_only:Band,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Prediction {
    schema:String, held_cell:usize, knots:Vec<PredictionKnot>,
}

fn predict(r:Request)->Result<Prediction> {
    if r.schema!=PREDICT_REQUEST { return Err("Unknown factorial prediction request schema".into()); }
    let design=FactorialGeometry{areas_um2:r.design.areas_um2,perimeters_um:r.design.perimeters_um,
        area_tol_um2:r.design.area_tol_um2,perimeter_tol_um:r.design.perimeter_tol_um};
    let roster:Vec<_>=r.cells.into_iter().map(|c|(c.corner,GeometryPoint{
        area_um2:c.area_um2, perimeter_um:c.perimeter_um,
    })).collect();
    design.roster(&roster)?;
    // Input current vectors are explicitly canonical corner order, independent
    // of the presentation order of the geometry metadata rows above.
    let knots:Vec<_>=r.knots.into_iter().map(|k|FactorialKnot{branch:k.branch,voltage_v:k.voltage_v,
        currents_a:k.currents_a,errors_a:k.errors_a,
    }).collect();
    let fit=predict_factorial_curve(r.held_cell,&knots)?;
    let make=|r:FactorialControl|Band{center_a:r.center_a,radius_a:r.radius_a};
    let out=knots.into_iter().zip(fit).map(|(k,p)|PredictionKnot{
        branch:k.branch,voltage_v:k.voltage_v,
        additive:Band{center_a:p.additive.center_a,radius_a:p.additive.radius_a},
        area_only:make(p.area_only),perimeter_only:make(p.perimeter_only),
    }).collect();
    Ok(Prediction{schema:PREDICTION.into(),held_cell:r.held_cell,knots:out})
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|x|x!="--input" && x!="--out") { return Err("Unknown factorial predictor option".into()); }
    let r:Request=read_json(Path::new(required(opts,"--input")?))?;
    let p=predict(r)?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec_pretty(&p)?)
}
