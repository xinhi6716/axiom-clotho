//! Apply pre-calibrated simultaneous current tubes to an exact acquisition grid.
//! Run identity is caller-declared; the CLI cannot establish independent sampling.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{iv_current_envelope::{enclose_current,score_current},
    iv_first_hit_set::first_hit_support,iv_shape_basis::canonical_shape_id,
    iv_tube_rank::{calibrate_tube,GroupScore}};
use serde::{Deserialize,Serialize};
use std::{collections::{BTreeMap,BTreeSet,HashMap},path::Path};

type Grid=Vec<(String,f64)>;
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Design { model_id:String, grid:Grid, scale_a:f64, alpha:[u64;2] }

impl Design {
    fn validate(&self)->Result<()> {
        if self.model_id.len()!=64 || !self.model_id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) ||
            !self.scale_a.is_finite() || self.scale_a<=0.0 || self.alpha[0]==0 || self.alpha[0]>=self.alpha[1] ||
            !(1..=1024).contains(&self.grid.len()) {return Err("Invalid curve tube design".into());}
        let mut seen=BTreeSet::new();
        for (b,v) in &self.grid {
            if !canonical_shape_id(b)||!v.is_finite()||!seen.insert((b,if *v==0.0 {0} else {v.to_bits()})) {
                return Err("Invalid or repeated exact acquisition coordinate".into());
            }
        }
        Ok(())
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {schema_version:String, design:Design, rows:Vec<Calibration>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Calibration {group_id:String,device_id:String,predicted_a:Vec<Option<f64>>,observed_a:Vec<Option<f64>>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Tube {schema_version:String,design:Design,rank:usize,total_groups:usize,complete_groups:usize,radius:Option<f64>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Apply {schema_version:String,model_id:String,grid:Grid,branch:String,threshold_a:f64,rows:Vec<Query>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {device_id:String,predicted_a:Vec<Option<f64>>}
#[derive(Serialize)]
struct Acquisition {acquired_indices:Vec<usize>,no_hit:bool}
#[derive(Serialize)]
struct Predicted { device_id:String,status:&'static str,bounds_a:Vec<Option<[f64;2]>>,support:Acquisition }
#[derive(Serialize)]
struct Report {schema_version:&'static str,model_id:String,branch:String,threshold_a:f64,branch_grid_indices:Vec<usize>,curves:Vec<Predicted>}

fn roster(n:usize,grid:usize)->Result<()> {
    if !(1..=4096).contains(&n)||n*grid>150_000 {return Err("Curve tube roster outside budget".into());}
    Ok(())
}
fn vector(w:&[Option<f64>],n:usize)->Result<()> {
    if w.len()!=n||w.iter().flatten().any(|x|!x.is_finite()) {return Err("Curve tube vector differs from exact grid or contains a nonfinite knot".into());}
    Ok(())
}
fn fit(req:Fit)->Result<Tube> {
    if req.schema_version!="clotho.iv_tube_calibration.v1" {return Err("Unknown curve tube calibration schema".into());}
    req.design.validate()?;
    let n=req.design.grid.len();
    roster(req.rows.len(),n)?;
    let mut ids=BTreeSet::new();
    let mut groups=BTreeMap::<String,Vec<Option<f64>>>::new();
    for r in req.rows {
        if !canonical_shape_id(&r.device_id)||!canonical_shape_id(&r.group_id)||!ids.insert(r.device_id) {
            return Err("Repeated or invalid calibration device or group".into());
        }
        vector(&r.predicted_a,n)?;vector(&r.observed_a,n)?;
        let scores=groups.entry(r.group_id).or_default();
        for (p,y) in r.predicted_a.into_iter().zip(r.observed_a) {
            scores.push(match (p,y) { (Some(p),Some(y))=>Some(score_current(p,y,req.design.scale_a)?), _=>None });
        }
    }
    let g:Vec<_>=groups.into_iter().map(|(group_id,scores)|GroupScore{group_id,scores}).collect();
    let r=calibrate_tube(&g,req.design.alpha[0],req.design.alpha[1])?;
    Ok(Tube{schema_version:"clotho.iv_tube_radius.v1".into(), design:req.design,rank:r.rank,
        total_groups:r.total_groups,complete_groups:r.complete_groups,radius:r.radius})
}
fn apply(model:Tube,req:Apply)->Result<Report> {
    if model.schema_version!="clotho.iv_tube_radius.v1"||req.schema_version!="clotho.iv_tube_query.v1" {
        return Err("Unknown curve tube artifact or query schema".into());
    }
    model.design.validate()?;
    let [num,den]=model.design.alpha.map(u128::from);
    let rank=((model.total_groups as u128+1)*(den-num)).div_ceil(den);
    if !(1..=4096).contains(&model.total_groups)||model.complete_groups>model.total_groups||rank!=model.rank as u128||
        (model.rank<=model.complete_groups)!=model.radius.is_some()||
        model.radius.is_some_and(|x|!x.is_finite()||x<0.0) {return Err("Malformed calibrated tube radius".into());}
    if req.model_id!=model.design.model_id||!super::iv_shape_command::same_grid(&req.grid,&model.design.grid)||
        !req.threshold_a.is_finite()||!canonical_shape_id(&req.branch) {return Err("Query must match the frozen model ID and exact signed acquisition grid".into());}
    let slots:Vec<_>=req.grid.iter().enumerate().filter_map(|(i,(b,_))|(b==&req.branch).then_some(i)).collect();
    if slots.is_empty(){return Err("Unknown event acquisition branch".into());}
    roster(req.rows.len(),req.grid.len())?;
    let mut ids=BTreeSet::new();
    let mut curves=Vec::new();
    for r in req.rows {
        if !canonical_shape_id(&r.device_id)||!ids.insert(r.device_id.clone()) {return Err("Repeated or invalid target device".into());}
        vector(&r.predicted_a,req.grid.len())?;
        let (mut missing,mut numeric)=(false,false);
        let bounds:Vec<_>=r.predicted_a.into_iter().map(|v|match (model.radius,v) {
            (Some(rr),Some(v))=>enclose_current(v,model.design.scale_a,rr).map_err(|_|numeric=true).ok(),
            (Some(_),None)=>{missing=true;None},
            (None,_)=>None
        }).collect();
        let selected:Vec<_>=slots.iter().map(|&i|bounds[i]).collect();
        let h=first_hit_support(&selected,req.threshold_a)?;
        let status=if model.radius.is_none() {"HOLD_NO_FINITE_RADIUS"}
            else if numeric {"PARTIAL_UNREPRESENTABLE_KNOT"}
            else if missing {"PARTIAL_MISSING_KNOT"} else {"FINITE_GRID_TUBE"};
        curves.push(Predicted{device_id:r.device_id,status,bounds_a:bounds,
            support:Acquisition{acquired_indices:h.acquired_indices,no_hit:h.no_hit}});
    }
    Ok(Report{schema_version:"clotho.iv_tube_prediction.v1",model_id:req.model_id,branch:req.branch,
        threshold_a:req.threshold_a,branch_grid_indices:slots,curves})
}
pub(super) fn run(opts:&HashMap<String,String>,is_fit:bool)->Result<()> {
    let allowed=if is_fit {&["--input","--out"][..]} else {&["--artifact","--query","--out"][..]};
    if opts.keys().any(|k|!allowed.contains(&k.as_str())) {return Err("Unknown simultaneous curve tube option".into());}
    let bytes=if is_fit {serde_json::to_vec(&fit(read_json(Path::new(required(opts,"--input")?))?)?)?}
       else {serde_json::to_vec(&apply(read_json(Path::new(required(opts,"--artifact")?))?,
           read_json(Path::new(required(opts,"--query")?))?)?)?};
    create_file(Path::new(required(opts,"--out")?),&bytes)
}
