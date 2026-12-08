//! Detached application of fitted branch-local signed-current corrections.
use super::{create_file, repeat_endpoint_command::read_json, required, Result};
use clotho_core::iv_shape_basis::{canonical_shape_id,shape_basis};
use clotho_core::iv_shape_correction::apply_shape_correction;
use clotho_core::iv_shape_map::ShapeMap;
use serde::{Deserialize,Serialize};
use std::{collections::{BTreeSet,HashMap},path::Path};

pub(super) type Grid = Vec<(String,f64)>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    degree: usize,
    encoding_penalty: f64,
    map_penalty: f64,
    current_scale_a: f64,
    clip_asinh: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireMap {
    feature_means: Vec<f64>,
    feature_scales: Vec<f64>,
    coefficient_intercept: Vec<f64>,
    coefficient_slopes: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema_version: String,
    grid: Grid,
    settings: Settings,
    shape_map: Option<WireMap>,
    feature_count: usize,
}

pub(super) struct Shape {
    pub(super) grid: Grid,
    pub(super) feature_count: usize,
    basis: Vec<Vec<f64>>,
    map: Option<ShapeMap>,
    scale: f64,
    clip: f64,
}

pub(super) fn same_grid(x:&Grid,y:&Grid)->bool {
    x.len()==y.len() && x.iter().zip(y).all(|((a,v),(b,w))| a==b && v.to_bits()==w.to_bits())
}

pub(super) fn read_shape(path:&Path)->Result<Shape> {
    let a:Artifact=read_json(path)?;
    let s=a.settings;
    if a.schema_version!="clotho.iv_residual_shape.v1" || !(1..=32).contains(&a.feature_count) ||
        !(1..=1024).contains(&a.grid.len()) ||
        [s.encoding_penalty,s.map_penalty,s.current_scale_a].iter().any(|x| !x.is_finite()||*x<=0.0) ||
        !s.clip_asinh.is_finite() || s.clip_asinh<0.0 {
        return Err("Invalid fitted I-V shape artifact".into());
    }
    let basis=shape_basis(&a.grid,s.degree)?;
    let map=if let Some(w)=a.shape_map {
        let x=ShapeMap {
            feature_means:w.feature_means,feature_scales:w.feature_scales,
            coefficient_intercept:w.coefficient_intercept,coefficient_slopes:w.coefficient_slopes
        };
        x.validate()?;
        if x.feature_means.len()!=a.feature_count || x.coefficient_intercept.len()!=basis[0].len() {
            return Err("Fitted shape map disagrees with signed grid or feature width".into());
        }
        Some(x)
    } else { None };
    Ok(Shape{grid:a.grid,feature_count:a.feature_count,basis,map,scale:s.current_scale_a,clip:s.clip_asinh})
}

impl Shape {
    pub(super) fn correct(&self,features:&[f64],baseline:&[Option<f64>])->Result<Vec<Option<f64>>> {
        if features.len()!=self.feature_count || features.iter().any(|f| !f.is_finite()) || baseline.len()!=self.grid.len() {
            return Err("Shape query has wrong input width or nonfinite features".into());
        }
        let delta=self.map.as_ref().map(|m| m.predict(features)).transpose()?;
        Ok(apply_shape_correction(baseline,&self.basis,delta.as_deref(),self.scale,self.clip)?)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    device_id: String,
    features: Vec<f64>,
    baseline_a: Vec<Option<f64>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    grid: Grid,
    queries: Vec<Query>,
}

#[derive(Serialize)]
struct Forecast {
    device_id:String,
    baseline_a:Vec<Option<f64>>,
    current_a:Vec<Option<f64>>,
}

#[derive(Serialize)]
struct Response {
    schema_version:&'static str,
    grid:Grid,
    curves:Vec<Forecast>,
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k| !["--artifact","--query","--out"].contains(&k.as_str())) {
        return Err("Unknown signed I-V shape option".into());
    }
    let shape=read_shape(Path::new(required(opts,"--artifact")?))?;
    let r:Request=read_json(Path::new(required(opts,"--query")?))?;
    if !same_grid(&shape.grid,&r.grid) || !(1..=4096).contains(&r.queries.len()) ||
        r.queries.len()*shape.grid.len()>150_000 {
        return Err("Signed I-V shape requires its exact ordered grid and bounded query roster".into());
    }
    let mut ids=BTreeSet::new();
    let mut curves=Vec::with_capacity(r.queries.len());
    for q in r.queries {
        if !canonical_shape_id(&q.device_id) || !ids.insert(q.device_id.clone()) {
            return Err("Duplicate or invalid physical query device identity".into());
        }
        let current_a=shape.correct(&q.features,&q.baseline_a)?;
        curves.push(Forecast{device_id:q.device_id,baseline_a:q.baseline_a,current_a});
    }
    let out=Response{schema_version:"clotho.iv_residual_shape_prediction.v1",grid:shape.grid,curves};
    create_file(Path::new(required(opts,"--out")?), &serde_json::to_vec(&out)?)
}
