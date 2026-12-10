//! Apply pre-calibrated simultaneous current tubes to an exact acquisition grid.
//! Run identity is caller-declared; the CLI cannot establish independent sampling.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{iv_current_envelope::{enclose_current,enclose_modulated,score_current,score_modulated,signed_residual},
    iv_local_spread::{learn_spread,SpreadRow},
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
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LocalFit {schema_version:String,model_id:String,grid:Grid,asymmetric:bool,floor:f64,ceiling:f64,rows:Vec<Calibration>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Tube {schema_version:String,design:Design,rank:usize,total_groups:usize,complete_groups:usize,radius:Option<f64>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    local_spread:Option<Vec<[f64;2]>>}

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
fn local_profile(req:&Fit,training:LocalFit)->Result<Vec<[f64;2]>> {
    if training.schema_version!="clotho.iv_tube_local_training.v1" || training.model_id!=req.design.model_id ||
        !super::iv_shape_command::same_grid(&training.grid,&req.design.grid) {
        return Err("Residual scale training must bind the exact same ordered grid and model ID".into());
    }
    let n=req.design.grid.len();
    roster(training.rows.len(),n)?;
    let cal_groups:BTreeSet<_>=req.rows.iter().map(|r|r.group_id.as_str()).collect();
    let cal_devices:BTreeSet<_>=req.rows.iter().map(|r|r.device_id.as_str()).collect();
    let mut train_devices=BTreeSet::new();
    let mut rows=Vec::new();
    for r in training.rows {
        if !canonical_shape_id(&r.device_id)||!canonical_shape_id(&r.group_id)||cal_groups.contains(r.group_id.as_str())||
            cal_devices.contains(r.device_id.as_str())||!train_devices.insert(r.device_id) {
            return Err("Residual-scale training must have unique devices and disjoint declared calibration groups".into());
        }
        vector(&r.predicted_a,n)?;vector(&r.observed_a,n)?;
        let residuals=r.predicted_a.into_iter().zip(r.observed_a).map(|(p,o)|match(p,o) {
            (Some(p),Some(o))=>signed_residual(p,o,req.design.scale_a).map(Some),
            _=>Ok(None)
        }).collect::<std::result::Result<Vec<_>,String>>()?;
        rows.push(SpreadRow{group_id:r.group_id,residuals});
    }
    Ok(learn_spread(&rows,training.floor,training.ceiling,training.asymmetric)?)
}
fn fit(req:Fit,training:Option<LocalFit>)->Result<Tube> {
    if req.schema_version!="clotho.iv_tube_calibration.v1" {return Err("Unknown curve tube calibration schema".into());}
    req.design.validate()?;
    let n=req.design.grid.len();
    roster(req.rows.len(),n)?;
    let local_spread=training.map(|t|local_profile(&req,t)).transpose()?;
    let mut ids=BTreeSet::new();
    let mut groups=BTreeMap::<String,Vec<Option<f64>>>::new();
    for r in req.rows {
        if !canonical_shape_id(&r.device_id)||!canonical_shape_id(&r.group_id)||!ids.insert(r.device_id) {
            return Err("Repeated or invalid calibration device or group".into());
        }
        vector(&r.predicted_a,n)?;vector(&r.observed_a,n)?;
        let scores=groups.entry(r.group_id).or_default();
        for (i,(p,y)) in r.predicted_a.into_iter().zip(r.observed_a).enumerate() {
            scores.push(match (p,y) {
                (Some(p),Some(y))=>Some(match &local_spread {
                    Some(s)=>score_modulated(p,y,req.design.scale_a,s[i])?,
                    None=>score_current(p,y,req.design.scale_a)?
                }), _=>None });

        }
    }
    let g:Vec<_>=groups.into_iter().map(|(group_id,scores)|GroupScore{group_id,scores}).collect();
    let r=calibrate_tube(&g,req.design.alpha[0],req.design.alpha[1])?;
    Ok(Tube{schema_version:"clotho.iv_tube_radius.v1".into(), design:req.design,rank:r.rank,
        total_groups:r.total_groups,complete_groups:r.complete_groups,radius:r.radius,local_spread})
}
fn apply(model:Tube,req:Apply)->Result<Report> {
    if model.schema_version!="clotho.iv_tube_radius.v1"||req.schema_version!="clotho.iv_tube_query.v1" {
        return Err("Unknown curve tube artifact or query schema".into());
    }
    model.design.validate()?;
    if model.local_spread.as_ref().is_some_and(|s|s.len()!=model.design.grid.len()||
        s.iter().flatten().any(|x|!x.is_finite()||*x<=0.0)) {return Err("Malformed local curve spreads".into());}
    let [num,den]=model.design.alpha.map(u128::from);
    let numerator = (model.total_groups as u128 + 1) * (den - num);
    let rank = numerator / den + u128::from(numerator % den != 0);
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
        let bounds:Vec<_>=r.predicted_a.into_iter().enumerate().map(|(i,v)|match (model.radius,v) {
            (Some(rr),Some(v))=>match &model.local_spread {
                Some(s)=>enclose_modulated(v,model.design.scale_a,rr,s[i]),
                None=>enclose_current(v,model.design.scale_a,rr)
            }.map_err(|_|numeric=true).ok(),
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
pub(super) fn run(opts:&HashMap<String,String>,mode:&str)->Result<()> {
    let allowed=match mode {
        "fit-iv-local-tube"=>&["--training","--input","--out"][..],
        "fit-iv-tube"=>&["--input","--out"][..],
        _=>&["--artifact","--query","--out"][..]
    };
    if opts.keys().any(|k|!allowed.contains(&k.as_str())) {return Err("Unknown simultaneous curve tube option".into());}
    let bytes=if mode!="predict-iv-tube" {
        let train=if mode=="fit-iv-local-tube" {Some(read_json(Path::new(required(opts,"--training")?))?)} else {None};
        serde_json::to_vec(&fit(read_json(Path::new(required(opts,"--input")?))?,train)?)?
    }
       else {serde_json::to_vec(&apply(read_json(Path::new(required(opts,"--artifact")?))?,
           read_json(Path::new(required(opts,"--query")?))?)?)?};
    create_file(Path::new(required(opts,"--out")?),&bytes)
}
