//! Train, calibrate and issue a fit-only square-geometry quotient predictor.
use super::{create_file,iv_shared_lead_tree_score::read_frozen,iv_square_transfer_command::valid_id,
    repeat_endpoint_command::read_json,required,Result};
use clotho_core::iv_square_quotient_fit::{fit_square_quotient,QuotientArtifact,QuotientFit,QuotientTrainingLot};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

pub(super) const TRAIN:&str="clotho.iv-square-quotient-train.v1";
const SHRUNK_TRAIN:&str="clotho.iv-square-quotient-shrunk-train.v1";
const MODEL:&str="clotho.iv-square-quotient-model.v1";
pub(super) const CAL_INPUT:&str="clotho.iv-square-quotient-calibrate.v1";
const CAL:&str="clotho.iv-square-quotient-calibration.v1";
pub(super) const QUERY:&str="clotho.iv-square-quotient-query.v1";
pub(super) const ISSUED:&str="clotho.iv-square-quotient-issued.v1";

pub(super) fn hash(x:&[u8])->String{format!("{:x}",Sha256::digest(x))}
pub(super) fn owner(id:&str)->Result<String>{
    if !valid_id(id){return Err("Use a stable opaque physical lot ID for each declared owner".into());}
    // Deterministic linkage tags avoid storing plaintext in fitted objects.
    // These tags are not anonymization of guessable IDs.
    let mut h=Sha256::new();h.update(b"clotho.iv-square-quotient.owner.v1\0");h.update(id.as_bytes());
    Ok(format!("{:x}",h.finalize()))
}
pub(super) fn options(opts:&HashMap<String,String>,names:&[&str])->Result<()>{
    if opts.keys().any(|k|!names.contains(&k.as_str())){return Err("Unknown geometry quotient option".into());}
    Ok(())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Train {
    schema:String,sides:[f64;5],density_grid:Vec<f64>,ridge:f64,lots:Vec<TrainLot>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainLot {
    owner_id:String,process:f64,densities:Vec<f64>,voltage_v:Vec<[f64;5]>,matched_density_branch_qualified:bool,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct FitSnapshot {
    sides:[f64;5],density_grid:Vec<f64>,process_span:[f64;2],coefficients:[f64;4],ridge:f64,training_owners:Vec<String>,
}
impl From<QuotientArtifact> for FitSnapshot{
    fn from(m:QuotientArtifact)->Self{Self{sides:m.sides,density_grid:m.density_grid,process_span:m.process_span,
        coefficients:m.coefficients,ridge:m.ridge,training_owners:m.training_owners}}
}
impl From<FitSnapshot> for QuotientArtifact{
    fn from(m:FitSnapshot)->Self{Self{sides:m.sides,density_grid:m.density_grid,process_span:m.process_span,
        coefficients:m.coefficients,ridge:m.ridge,training_owners:m.training_owners}}
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct ModelFile{schema:String,artifact:FitSnapshot}
fn model_bytes(f:&QuotientFit)->Result<Vec<u8>>{
    Ok(serde_json::to_vec(&ModelFile{schema:MODEL.to_owned(),artifact:f.artifact().into()})?)
}
pub(super) fn model(p:&Path)->Result<(QuotientFit,String)>{
    let bytes=read_frozen(p)?;
    let a:ModelFile=serde_json::from_slice(&bytes)?;
    if a.schema!=MODEL{return Err("Wrong fitted geometry quotient schema".into());}
    let f=QuotientFit::restore(a.artifact.into())?;
    if model_bytes(&f)?!=bytes{return Err("Expected canonical fit-only geometry model".into());}
    Ok((f,hash(&bytes)))
}
pub(super) fn fit(opts:&HashMap<String,String>)->Result<()>{
    fit_variant(opts,false)
}
pub(super) fn fit_shrunk(opts:&HashMap<String,String>)->Result<()>{
    fit_variant(opts,true)
}
fn fit_variant(opts:&HashMap<String,String>,shrink:bool)->Result<()>{
    options(opts,&["--input","--out"])?;
    let q:Train=read_json(Path::new(required(opts,"--input")?))?;
    let schema=if shrink{SHRUNK_TRAIN}else{TRAIN};
    if q.schema!=schema{return Err("Wrong geometry training schema".into());}
    let lots=q.lots.into_iter().map(|r|->Result<QuotientTrainingLot>{
        Ok(QuotientTrainingLot{owner_id:owner(&r.owner_id)?,process:r.process,densities:r.densities,
            voltage_v:r.voltage_v,matched_density_branch_qualified:r.matched_density_branch_qualified})
    }).collect::<Result<Vec<_>>>()?;
    let out=Path::new(required(opts,"--out")?);
    if !shrink{
        return create_file(out,&model_bytes(&fit_square_quotient(q.sides,&q.density_grid,&lots,q.ridge)?)?);
    }
    use clotho_core::iv_square_quotient_shrinkage::{fit_square_quotient_shrinkage,ShrinkageStatus};
    use std::io::Write;
    let s=fit_square_quotient_shrinkage(q.sides,&q.density_grid,&lots,q.ridge)?;
    let status=match s.status{ShrinkageStatus::ZeroOofPrediction=>"zero_oof_prediction",
        ShrinkageStatus::ZeroBoundary=>"zero_boundary",ShrinkageStatus::Interior=>"interior",ShrinkageStatus::UnitBoundary=>"unit_boundary"};
    let bytes=model_bytes(&s.fit)?;
    let diagnostics=json!({"schema":"clotho.iv-square-quotient-shrinkage-receipt.v1","model_sha256":hash(&bytes),
        "status":status,"gate":s.gate,"optimal_gate_enclosure":s.optimal_gate_enclosure,"training_lots":s.training_lots,
        "oof_rows":s.oof_rows,"process_extrapolation_folds":s.process_extrapolation_folds,
        "zero_oof_mse":s.zero_oof_mse,"full_oof_mse":s.full_oof_mse,"gated_oof_mse":s.gated_oof_mse,
        "scope":"Gate selected exclusively with leave-one-training-lot-out residuals, not calibration or held labels. Squared errors in normalized contrast units."});
    create_file(out,&bytes)?;
    let mut stdout=std::io::stdout().lock();
    serde_json::to_writer(&mut stdout,&diagnostics)?;
    stdout.write_all(b"\n")?;
    Ok(())
}

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    pub schema:String,pub case_id:String,pub owner_id:String,pub process:f64,pub matched_density_branch_qualified:bool,pub rows:Vec<QueryRow>,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct QueryRow{pub density:f64,pub source_voltage_v:[Option<[f64;2]>;5]}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalibrationInput {
    schema:String,hidden:[bool;5],scale_v:Vec<f64>,scale_independent_qualified:bool,alpha:[u32;2],
    calibration_owner_ids:Vec<String>,held_owner_ids:Vec<String>,lots:Vec<CalLot>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalLot {owner_id:String,process:f64,rows:Vec<CalRow>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalRow {density:f64,voltage_v:[Option<[f64;2]>;5],matched_density_branch_qualified:bool}
fn point_id(i:usize)->String{format!("knot-{}",i+1)}
fn density_index(d:&[f64],v:f64)->Option<usize>{d.iter().position(|x|x.to_bits()==v.to_bits())}
fn finite_center(c:Option<[Option<f64>;2]>)->Option<[f64;2]>{
    c.and_then(|b|Some([b[0]?,b[1]?]))
}
fn held_mask(s:&[Option<[f64;2]>;5])->[bool;5]{std::array::from_fn(|i|s[i].is_none())}
pub(super) fn valid_query(q:&Query,a:&QuotientArtifact)->Result<()>{
    if q.schema!=QUERY||!valid_id(&q.case_id)||!q.process.is_finite(){return Err("Wrong geometry query schema, case or process value".into());}
    if q.rows.len()!=a.density_grid.len()||q.rows.iter().zip(&a.density_grid).any(|(r,d)|r.density.to_bits()!=d.to_bits()){
        return Err("Query requires the complete fitted signed-density roster in its original order".into());
    }
    let first=q.rows.first().ok_or("A geometry query needs a fitted nonempty density grid")?;
    let mask=held_mask(&first.source_voltage_v);
    if !(1..=2).contains(&mask.iter().filter(|&&b|b).count())||q.rows.iter().any(|r|held_mask(&r.source_voltage_v)!=mask){
        return Err("Declare the same one or two held geometry slots, with no label, at every fitted density".into());
    }
    Ok(())
}

fn point_outputs(q:&Query,f:&QuotientFit)->Result<Vec<Value>>{
    let who=owner(&q.owner_id)?;
    q.rows.iter().map(|r|{
        let p=f.predict_held(&who,q.process,r.density,r.source_voltage_v,q.matched_density_branch_qualified)?;
        Ok(json!({"density":r.density,"held_indices":p.held_indices,"held_weights":p.held_weights,
            "fixed_model_quantity_v":p.quantity_v.map(|b|json!({"lower":b.lower,"upper":b.upper})),
            "predicted_raw_contrast_v":p.predicted_contrast_v,"process_in_training_range":p.process_in_training_range,
            "scope":"Fit-only transfer at the estimated contrast; only hard source voltage uncertainty is represented."}))
    }).collect()
}

use clotho_core::iv_square_quotient_calibration::{
    calibrate_quotient,CalibrationArtifact,CalibrationLot,CalibrationRow,GridPoint,PredictionRow,QuotientCalibration,QuotientIssue,RadiusCode,
};
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Grid {id:String,scale_v:f64,hidden:[bool;5]}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Radius {error_le_u32:Vec<u32>,scale_v:f64}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CalibrationFile {
    schema:String,model_sha256:String,sides:[f64;5],grid:Vec<Grid>,training_lot_ids:Vec<String>,
    calibration_lot_ids:Vec<String>,held_lot_ids:Vec<String>,alpha_num:u32,alpha_den:u32,
    incomplete_groups:usize,radius:Option<Radius>,scales_fixed_before_calibration:bool,
}
impl CalibrationFile{
    fn from_artifact(a:CalibrationArtifact,model_sha256:String)->Self{
        Self{schema:CAL.to_owned(),model_sha256,sides:a.sides,grid:a.grid.into_iter().map(|g|Grid{id:g.id,scale_v:g.scale_v,hidden:g.hidden}).collect(),
            training_lot_ids:a.training_lot_ids,calibration_lot_ids:a.calibration_lot_ids,held_lot_ids:a.held_lot_ids,
            alpha_num:a.alpha_num,alpha_den:a.alpha_den,incomplete_groups:a.incomplete_groups,
            radius:a.radius.map(|r|Radius{error_le_u32:r.error_le_u32,scale_v:r.scale_v}),
            scales_fixed_before_calibration:a.scales_fixed_before_calibration}
    }
    fn into_artifact(self)->CalibrationArtifact{
        CalibrationArtifact{sides:self.sides,grid:self.grid.into_iter().map(|g|GridPoint{id:g.id,scale_v:g.scale_v,hidden:g.hidden}).collect(),
            training_lot_ids:self.training_lot_ids,calibration_lot_ids:self.calibration_lot_ids,held_lot_ids:self.held_lot_ids,
            alpha_num:self.alpha_num,alpha_den:self.alpha_den,incomplete_groups:self.incomplete_groups,
            radius:self.radius.map(|r|RadiusCode{error_le_u32:r.error_le_u32,scale_v:r.scale_v}),
            scales_fixed_before_calibration:self.scales_fixed_before_calibration}
    }
}
pub(super) fn calibrate(opts:&HashMap<String,String>)->Result<()>{
    options(opts,&["--model","--input","--out"])?;
    let (f,model_hash)=model(Path::new(required(opts,"--model")?))?;
    let a=f.artifact();
    let c:CalibrationInput=read_json(Path::new(required(opts,"--input")?))?;
    if c.schema!=CAL_INPUT||c.scale_v.len()!=a.density_grid.len()||!(1..=2).contains(&c.hidden.iter().filter(|&&v|v).count()){
        return Err("Calibration fixes one signed-grid normalizer and one held mask for all knots".into());
    }
    let grid=c.scale_v.iter().enumerate().map(|(i,&scale_v)|GridPoint{id:point_id(i),scale_v,hidden:c.hidden}).collect::<Vec<_>>();
    let cal_ids=c.calibration_owner_ids.iter().map(|x|owner(x)).collect::<Result<Vec<_>>>()?;
    let held_ids=c.held_owner_ids.iter().map(|x|owner(x)).collect::<Result<Vec<_>>>()?;
    let mut lots=Vec::new();
    for l in c.lots {
        let who=owner(&l.owner_id)?;
        if !l.process.is_finite(){return Err("A calibration process input must be finite".into());}
        let mut old=None;
        let mut rows=Vec::new();
        for r in l.rows {
            let i=density_index(&a.density_grid,r.density).ok_or("Calibration density not in the frozen signed roster")?;
            if old.is_some_and(|j|j>=i){return Err("Calibration points must preserve frozen signed grid order".into());}
            old=Some(i);
            let qualified=r.matched_density_branch_qualified;
            let center_v=finite_center(f.predict_contrast(&who,l.process,r.density,qualified)?);
            rows.push(CalibrationRow{point_id:point_id(i),center_v,voltage_v:r.voltage_v,qualified});
        }
        lots.push(CalibrationLot{lot_id:who,rows});
    }
    let fit=calibrate_quotient(a.sides,&grid,&a.training_owners,&cal_ids,&held_ids,&lots,c.alpha[0],c.alpha[1],c.scale_independent_qualified)?;
    let c=CalibrationFile::from_artifact(fit.artifact(),model_hash);
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&c)?)
}
pub(super) fn calibration(p:&Path,f:&QuotientFit,model_hash:&str)->Result<(QuotientCalibration,String)>{
    let data=read_frozen(p)?;
    let c:CalibrationFile=serde_json::from_slice(&data)?;
    let a=f.artifact();
    let eq_sides=c.sides.into_iter().zip(a.sides).all(|(x,y)|x.to_bits()==y.to_bits());
    if c.schema!=CAL||c.model_sha256!=model_hash||!eq_sides||c.training_lot_ids!=a.training_owners||
        c.grid.len()!=a.density_grid.len()||c.grid.iter().enumerate().any(|(i,g)|g.id!=point_id(i)){
        return Err("Calibration does not belong to this frozen training model and signed-grid roster".into());
    }
    let x=QuotientCalibration::restore(c.into_artifact())?;
    if serde_json::to_vec(&CalibrationFile::from_artifact(x.artifact(),model_hash.to_owned()))?!=data{
        return Err("Expected canonical label-free geometry calibration".into());
    }
    Ok((x,hash(&data)))
}
pub(super) fn model_issue(q:&Query,f:&QuotientFit,c:&QuotientCalibration)->Result<QuotientIssue>{
    let a=f.artifact();valid_query(q,&a)?;
    let who=owner(&q.owner_id)?;
    let rows=q.rows.iter().enumerate().map(|(i,r)|->Result<PredictionRow>{
        let qualified=q.matched_density_branch_qualified;
        let center_v=finite_center(f.predict_contrast(&who,q.process,r.density,qualified)?);
        Ok(PredictionRow{point_id:point_id(i),center_v,source_voltage_v:r.source_voltage_v,qualified})
    }).collect::<Result<Vec<_>>>()?;
    Ok(c.issue(&who,&rows)?)
}
pub(super) fn models(opts:&HashMap<String,String>)->Result<((QuotientFit,String),Option<(QuotientCalibration,String)>)>{
    let (f,h)=model(Path::new(required(opts,"--model")?))?;
    let c=opts.get("--calibration").map(|p|calibration(Path::new(p),&f,&h)).transpose()?;
    Ok(((f,h),c))
}

use clotho_core::iv_square_quotient_calibration::QuantityKind;
pub(super) fn issue(q:&Query,f:&QuotientFit,model_hash:&str,c:Option<(&QuotientCalibration,&str)>)->Result<Value>{
    valid_query(q,&f.artifact())?;
    let point=point_outputs(q,f)?;
    let result=if let Some((cal,h))=c {
        let pred=model_issue(q,f,cal)?;
        let s=cal.summary();
        let rows=pred.predictions().iter().zip(&q.rows).map(|(p,r)|{
            let kind=match p.kind{QuantityKind::AbsoluteVoltage=>"absolute_voltage",QuantityKind::WeightedContrast=>"weighted_contrast"};
            json!({"density":r.density,"held_indices":p.held_indices,"held_weights":p.held_weights,"kind":kind,
                "calibrated_quantity_v":p.quantity_v.as_ref().map(|b|json!({"lower":b.lower,"upper":b.upper}))})
        }).collect::<Vec<_>>();
        json!({"calibration_sha256":h,"status":if rows.iter().all(|r|!r["calibrated_quantity_v"].is_null()){"calibrated"}else{"hold_calibrated_band"},
            "calibration_groups":s.groups,"incomplete_groups":s.incomplete_groups,"rank":s.rank,"normalized_radius":s.radius,
            "calibrated_rows":rows,"scope":"Whole-lot simultaneous group calibration under qualified exchangeability; not a hard physical bound or a sign guarantee. Two held sizes have only one calibrated contrast."})
    }else{
        json!({"calibration_sha256":null,"status":if q.matched_density_branch_qualified{"fit_only"}else{"hold_fit_only"},
            "scope":"No calibration was supplied; predictions have no distributional coverage guarantee."})
    };
    Ok(json!({"schema":ISSUED,"case_id":q.case_id,"model_sha256":model_hash,"query":q,
        "fitted_rows":point,"forecast":result}))
}
pub(super) fn predict(opts:&HashMap<String,String>)->Result<()>{
    options(opts,&["--model","--calibration","--input","--out"])?;
    let ((f,h),c)=models(opts)?;
    let q:Query=read_json(Path::new(required(opts,"--input")?))?;
    let v=issue(&q,&f,&h,c.as_ref().map(|(x,h)|(x,h.as_str())))?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&v)?)
}
