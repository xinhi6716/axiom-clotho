//! Separate whole-lot observations cannot change a fitted or calibrated center.
use super::{create_file,iv_shared_lead_tree_score::read_frozen,iv_square_transfer_command::band,
    iv_square_quotient_command::{hash,issue,model_issue,models,options,owner,Query,ISSUED},
    repeat_endpoint_command::read_json,required,Result};
use clotho_core::iv_square_quotient_calibration::ObservedRow;
use serde::Deserialize;
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Deserialize)]
struct Replay{schema:String,query:Query}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema:String,case_id:String,owner_id:String,prediction_sha256:String,qualified:bool,rows:Vec<HeldRow>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HeldRow{density:f64,held_voltage_v:[Option<[f64;2]>;5]}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()>{
    options(opts,&["--model","--calibration","--prediction","--input","--out"])?;
    let ((f,model_hash),cal)=models(opts)?;
    let bytes=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let h:Held=read_json(Path::new(required(opts,"--input")?))?;
    let replay:Replay=serde_json::from_slice(&bytes)?;
    let r=&replay.query;
    if replay.schema!=ISSUED||h.schema!="clotho.iv-square-quotient-observed.v1"||h.case_id!=r.case_id||h.owner_id!=r.owner_id
        ||h.prediction_sha256!=hash(&bytes)||
        serde_json::to_vec(&issue(r,&f,&model_hash,cal.as_ref().map(|(x,h)|(x,h.as_str())))?)?!=bytes{
        return Err("Expected original canonical geometry issue and matching held lot, model and calibration".into());
    }
    let mut o=Vec::new();
    let mut old=None;
    for row in &h.rows{
        let index=r.rows.iter().position(|x|x.density.to_bits()==row.density.to_bits())
            .ok_or("Unregistered held density coordinate")?;
        if old.is_some_and(|k|k>=index) {return Err("Held signed densities must be unique in issued order".into());}
        old=Some(index);
        let row_query=&r.rows[index];
        let mut observed=Vec::new();
        for (source,held) in row_query.source_voltage_v.iter().zip(&row.held_voltage_v){
            if source.is_some()&&held.is_some(){return Err("Observation supplied a label at a source geometry".into());}
            if let Some(b)=held{band(*b)?;}
            if source.is_none(){observed.push(*held);}
        }
        o.push((index,observed,row.held_voltage_v));
    }
    let who=owner(&h.owner_id)?;
    let report:Value=if let Some((c,_))=cal.as_ref(){
        let issued=model_issue(r,&f,c)?;
        let rows=o.iter().map(|(i,_,held_voltage_v)|ObservedRow{
            point_id:format!("knot-{}",i+1),held_voltage_v:if h.qualified{*held_voltage_v}else{[None;5]}}).collect::<Vec<_>>();
        let s=issued.score(&who,&rows)?;
        if s.rows.len()!=r.rows.len(){return Err("Mismatched calibrated score roster".into());}
        let rows=s.rows.into_iter().zip(&r.rows).map(|(s,q)|json!({"density":q.density,"contained":s.contained,"intersects":s.intersects})).collect::<Vec<_>>();
        json!({"mode":"calibrated_whole_lot","rows":rows,"all_contained":s.all_contained,"all_intersect":s.all_intersect,
            "scope":"Overlap of an uncertain observation is not guaranteed containment; hold on missing information."})
    }else{
        let mut values=vec![None;r.rows.len()];
        for (i,b,_) in o {
            let Some(b)=b.into_iter().collect::<Option<Vec<_>>>() else {continue};
            let q=&r.rows[i];
            if h.qualified{
                values[i]=f.predict_held(&who,r.process,q.density,q.source_voltage_v,r.matched_density_branch_qualified)?.score_held_bands(&b)?;
            }
        }
        let all=if values.contains(&Some(false)){Some(false)}else if values.iter().all(|&v|v==Some(true)){Some(true)}else{None};
        let rows=values.into_iter().zip(&r.rows).map(|(s,q)|json!({"density":q.density,"intersects":s})).collect::<Vec<_>>();
        json!({"mode":"fit_only","rows":rows,"all_intersect":all,"scope":"Fit-only compatibility, not any claim of calibrated statistical coverage."})
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&json!({
        "schema":"clotho.iv-square-quotient-scored.v1","case_id":h.case_id,"prediction_sha256":h.prediction_sha256,"score":report,
        "provenance":"Hashes bind bytes; they do not establish manufacturing independence, metrology or acquisition chronology."
    }))?)
}
