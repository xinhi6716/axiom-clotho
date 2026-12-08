//! Predict a complete held factorial I–V corner from three preaggregated,
//! aligned training corners. The scoped model is additive at declared levels.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{
    iv_factorial_curve::{predict_factorial_curve,FactorialControl,FactorialKnot,FACTORIAL_MAX_KNOTS},
    iv_factorial_score::{compare_factorial_intervals,IntervalRelation},
    iv_factorial_geometry::{FactorialGeometry,GeometryPoint},
};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::{BTreeSet,HashMap,HashSet},path::Path};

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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservedKnot { branch:String, voltage_v:f64, observed:Band }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed { schema:String, held_cell:usize, knots:Vec<ObservedKnot> }

fn relation(x:IntervalRelation)->&'static str {
    match x {
        IntervalRelation::ObservedBelow=>"observed_below",
        IntervalRelation::OverlapOrTouch=>"overlap_or_touch",
        IntervalRelation::ObservedAbove=>"observed_above",
    }
}

fn score(p:Prediction,o:Observed)->Result<Value> {
    if p.schema!=PREDICTION || o.schema!="clotho.iv-factorial-observed.v1"
        || p.held_cell>=4 || o.held_cell!=p.held_cell || p.knots.len()!=o.knots.len()
        || !(1..=FACTORIAL_MAX_KNOTS).contains(&p.knots.len())
    {
        return Err("Incompatible geometry-factorial prediction and held observation rosters".into());
    }
    let mut seen=BTreeSet::new();
    let mut volts=HashSet::new();
    let mut prev="";
    let mut below=[0usize;3];
    let mut overlap=[0usize;3];
    let mut above=[0usize;3];
    let mut rows=Vec::with_capacity(p.knots.len());
    for (p,o) in p.knots.iter().zip(&o.knots) {
        if p.branch.trim().is_empty() || p.branch.len()>128 || p.branch!=o.branch
            || !p.voltage_v.is_finite() || p.voltage_v!=o.voltage_v
        {
            return Err("Held factorial observation is not exactly aligned to the issued acquisition knot".into());
        }
        if p.branch!=prev {
            prev=&p.branch;volts.clear();
            if !seen.insert(prev) { return Err("Factorial score branches must be contiguous".into()); }
        }
        if !volts.insert(if p.voltage_v==0.0 {0} else {p.voltage_v.to_bits()}) {
            return Err("Duplicate voltage in factorial scoring branch".into());
        }
        let mut rel=["";3];
        for (i,v) in [&p.additive,&p.area_only,&p.perimeter_only].into_iter().enumerate() {
            let found=compare_factorial_intervals(v.center_a,v.radius_a,o.observed.center_a,o.observed.radius_a)?;
            match found {
                IntervalRelation::ObservedBelow=>below[i]+=1,
                IntervalRelation::OverlapOrTouch=>overlap[i]+=1,
                IntervalRelation::ObservedAbove=>above[i]+=1,
            }
            rel[i]=relation(found);
        }
        rows.push(json!({"branch":p.branch,"voltage_v":p.voltage_v,"additive":rel[0],
            "area_only":rel[1],"perimeter_only":rel[2]}));
    }
    let counts=|i:usize|json!({"observed_below":below[i],"overlap_or_touch":overlap[i],"observed_above":above[i]});
    Ok(json!({"schema":"clotho.iv-factorial-score.v1","held_cell":p.held_cell,"paired_knots":rows.len(),
        "summary":{"additive":counts(0),"area_only":counts(1),"perimeter_only":counts(2)},"knots":rows,
        "scope":"Closed deterministic interval compatibility at supplied knots and error budgets; not probability or proof of a physical mechanism."}))
}

pub(super) fn run_score(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|x|x!="--input" && x!="--prediction" && x!="--out") {
        return Err("Unknown factorial score option".into());
    }
    let prediction=read_json(Path::new(required(opts,"--prediction")?))?;
    let observed=read_json(Path::new(required(opts,"--input")?))?;
    let result=score(prediction,observed)?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec_pretty(&result)?)
}
