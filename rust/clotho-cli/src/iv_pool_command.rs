//! Fit pool weights only from declared inner-held forecasts and keep cold starts separate.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{iv_pool_folds::{PoolDevice,PoolFold,validate_pool_folds},
    iv_pool_rps::{PoolRow,pool_rps_system},iv_pool_simplex::solve_pool_simplex,
    iv_pool_predict::mix_warm_endpoint,iv_shape_basis::canonical_shape_id};
use serde::{Deserialize,Serialize};
use std::{collections::{BTreeMap,BTreeSet,HashMap},path::Path};
pub(super) const ARMS:[&str;6]=["persistence","transition","geometry","fixed","uniform","stacked"];
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Train {schema_version:String,endpoint_id:String,bins:usize,shrink:f64,devices:Vec<Device>,folds:Vec<Fold>,rows:Vec<Row>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Device {device_id:String,group_id:String}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fold {held_device_id:String,training_device_ids:Vec<String>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {device_id:String,event_id:String,observed:usize,components:[Vec<f64>;3]}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {schema_version:String,endpoint_id:String,bins:usize,weights:[f64;3]}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {schema_version:String,endpoint_id:String,rows:Vec<Q>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Q {device_id:String,event_id:String,history:Option<History>,cold:Vec<f64>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct History {persistence:Vec<f64>,transition:Vec<f64>,geometry:Vec<f64>}
#[derive(Serialize)]
struct Forecast {device_id:String,event_id:String,mode:&'static str,arms:BTreeMap<&'static str,Vec<f64>>}
#[derive(Serialize)]
struct Prediction {schema_version:&'static str,endpoint_id:String,bins:usize,rows:Vec<Forecast>}

fn fit(r:Train)->Result<Model> {
    if r.schema_version!="clotho.iv_pool_training.v1"||!canonical_shape_id(&r.endpoint_id)||r.rows.len()>20_000 {
        return Err("Invalid blocked endpoint pool training schema".into());
    }
    let d=r.devices.into_iter().map(|x|PoolDevice{device_id:x.device_id,group_id:x.group_id}).collect::<Vec<_>>();
    let f=r.folds.into_iter().map(|x|PoolFold{held_device_id:x.held_device_id,training_device_ids:x.training_device_ids}).collect::<Vec<_>>();
    validate_pool_folds(&d,&f)?;
    let index=d.iter().map(|v|(v.device_id.as_str(),v.group_id.as_str())).collect::<BTreeMap<_,_>>();
    let mut seen=BTreeSet::new();
    let mut rows=Vec::new();
    for x in r.rows {
        let group_id=index.get(x.device_id.as_str()).ok_or("OOF row for undeclared held device")?.to_string();
        if !canonical_shape_id(&x.event_id) {return Err("Invalid pool event identity".into());}
        seen.insert(x.device_id.clone());
        rows.push(PoolRow{device_id:x.device_id,group_id,event_id:x.event_id,observed:x.observed,pmfs:x.components});
    }
    if seen.len()!=d.len(){return Err("Expected at least one held event for each declared OOF device".into());}
    let (g,y)=pool_rps_system(&rows,r.bins,r.shrink)?;
    Ok(Model{schema_version:"clotho.iv_pool_model.v1".into(),endpoint_id:r.endpoint_id,bins:r.bins,weights:solve_pool_simplex(g,y)?})
}
fn predict(m:Model,q:Query)->Result<Prediction> {
    if m.schema_version!="clotho.iv_pool_model.v1"||q.schema_version!="clotho.iv_pool_query.v1"||
        q.endpoint_id!=m.endpoint_id||!canonical_shape_id(&q.endpoint_id)||!(2..=512).contains(&m.bins)||
        !(1..=20_000).contains(&q.rows.len())||q.rows.len()*m.bins>1_000_000 {
        return Err("Pool query schema, endpoint identity or roster mismatch".into());
    }
    let weights=[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0],[0.5,0.25,0.25],[1.0/3.0;3],m.weights];
    let mut rows=Vec::new();let mut ids=BTreeSet::new();
    for d in q.rows {
        if !canonical_shape_id(&d.device_id)||!canonical_shape_id(&d.event_id)||d.cold.len()!=m.bins||
           !ids.insert((d.device_id.clone(),d.event_id.clone())) {return Err("Repeated or invalid endpoint pool query event".into());}
        let history=d.history.map(|h|[h.persistence,h.transition,h.geometry]);
        let mut arms=BTreeMap::new();
        for (name,w) in ARMS.into_iter().zip(weights) {
            arms.insert(name,mix_warm_endpoint(w,history.as_ref(),&d.cold)?);
        }
        rows.push(Forecast{device_id:d.device_id,event_id:d.event_id,mode:if history.is_some(){"observed_prior"}else{"cold_start"},arms});
    }
    Ok(Prediction{schema_version:"clotho.iv_pool_prediction.v1",endpoint_id:m.endpoint_id,bins:m.bins,rows})
}
pub(super) fn run(opts:&HashMap<String,String>,mode:&str)->Result<()> {
    let allowed=if mode=="fit-iv-pool" {&["--input","--out"][..]} else {&["--artifact","--query","--out"][..]};
    if opts.keys().any(|k|!allowed.contains(&k.as_str())) {return Err("Unknown endpoint pooling option".into());}
    let b=if mode=="fit-iv-pool" {serde_json::to_vec(&fit(read_json(Path::new(required(opts,"--input")?))?)?)?}
       else {serde_json::to_vec(&predict(read_json(Path::new(required(opts,"--artifact")?))?,
           read_json(Path::new(required(opts,"--query")?))?)?)?};
    create_file(Path::new(required(opts,"--out")?),&b)
}
