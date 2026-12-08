//! Fit and apply separate signed-grid diameter priors without carrying fit rows.
use super::{create_file,iv_geometry_score::{score_geometry,GeometryScoreRow},repeat_endpoint_command::read_json,required,Result};
use clotho_core::{iv_geometry_fixed::GeometryTrainRow,iv_geometry_model::{GeometryModel,fit_geometry_model},iv_shape_basis::canonical_shape_id};
use serde::{Deserialize,Serialize};
use std::{collections::{BTreeSet,HashMap},path::Path};

type Grid=Vec<(String,f64)>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {schema_version:String,grid:Grid,reference_um:f64,floor_a:f64,rows:Vec<Train>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Train {device_id:String,group_id:String,diameter_um:f64,current_a:Vec<f64>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {schema_version:String,grid:Grid,rows:Vec<QueryRow>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryRow {device_id:String,diameter_um:f64}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Score {schema_version:String,scale_a:f64,rows:Vec<GeometryScoreRow>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema_version:String,grid:Grid,reference_um:f64,floor_a:f64,diameters_um:Vec<f64>,
    fixed_reference_a:[Vec<f64>;3],learned_exponents:Vec<Option<f64>>,learned_reference_a:Vec<f64>,
}
fn grid_valid(g:&Grid)->Result<()> {
    let mut seen=BTreeSet::new();
    if !(1..=1024).contains(&g.len()) ||
        g.iter().any(|(b,v)|!canonical_shape_id(b)||!v.is_finite()||!seen.insert((b,if *v==0.0{0}else{v.to_bits()}))) {
        return Err("Invalid exact signed geometry grid".into());
    }
    Ok(())
}
fn roster(rows:usize,knots:usize)->Result<()> {
    if !(1..=4096).contains(&rows) || rows*knots>150_000 {return Err("Geometry roster outside budget".into());}
    Ok(())
}
fn fit(r:Fit)->Result<Artifact>{
    if r.schema_version!="clotho.iv_geometry_fit.v1" {return Err("Unknown geometry fit schema".into());}
    grid_valid(&r.grid)?;
    roster(r.rows.len(),r.grid.len())?;
    let mut seen=BTreeSet::new();
    let mut rows=Vec::new();
    for x in r.rows {
        if !canonical_shape_id(&x.device_id)||!canonical_shape_id(&x.group_id)||
            !seen.insert(x.device_id)||x.current_a.len()!=r.grid.len() {
            return Err("Invalid, duplicate or wrong-width geometry training row".into());
        }
        rows.push(GeometryTrainRow{group:x.group_id,diameter_um:x.diameter_um,current_a:x.current_a});
    }
    let m=fit_geometry_model(&rows,r.reference_um,r.floor_a)?;
    Ok(Artifact{schema_version:"clotho.iv_geometry_artifact.v1".into(),grid:r.grid,reference_um:m.reference_um,
        floor_a:m.floor_a,diameters_um:m.diameters_um,fixed_reference_a:m.fixed_reference_a,
        learned_exponents:m.learned_exponents,learned_reference_a:m.learned_reference_a})
}
fn predict(a:Artifact,q:Query)->Result<serde_json::Value>{
    if a.schema_version!="clotho.iv_geometry_artifact.v1" || q.schema_version!="clotho.iv_geometry_query.v1"
        || !super::iv_shape_command::same_grid(&a.grid,&q.grid) || a.learned_exponents.len()!=a.grid.len() {
        return Err("Geometry query must use the exact trained grid".into());
    }
    grid_valid(&a.grid)?;
    roster(q.rows.len(),q.grid.len())?;
    let m=GeometryModel{reference_um:a.reference_um,floor_a:a.floor_a,diameters_um:a.diameters_um,
        fixed_reference_a:a.fixed_reference_a,learned_exponents:a.learned_exponents,learned_reference_a:a.learned_reference_a};
    m.validate()?;
    let mut seen=BTreeSet::new();
    let mut rows=Vec::new();
    for r in q.rows {
        if !canonical_shape_id(&r.device_id)||!seen.insert(r.device_id.clone()) {
            return Err("Invalid or duplicate geometry query device".into());
        }
        let p=m.predict(r.diameter_um)?;
        rows.push(serde_json::json!({"device_id":r.device_id,"outside_diameter_support":p.outside_diameter_support,
            "predictions":{"p0":p.fixed_a[0],"p1":p.fixed_a[1],"p2":p.fixed_a[2],"learned_fallback":p.learned_a}}));
    }
    let unknown:Vec<_>=m.learned_exponents.iter().enumerate().filter_map(|(i,p)|p.is_none().then_some(i)).collect();
    Ok(serde_json::json!({"schema_version":"clotho.iv_geometry_prediction.v1","unit_current":"A","unit_diameter":"um",
        "grid":a.grid,"diameters_train_um":m.diameters_um,"learned_p0_fallback_indices":unknown,"rows":rows}))
}
pub(super) fn run(opts:&HashMap<String,String>,cmd:&str)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&!(cmd=="predict-iv-geometry"&&k=="--artifact")) {
        return Err("Unknown geometry option".into());
    }
    let p=Path::new(required(opts,"--input")?);
    let v=match cmd{
        "fit-iv-geometry"=>serde_json::to_value(fit(read_json(p)?)?)?,
        "predict-iv-geometry"=>predict(read_json(Path::new(required(opts,"--artifact")?))?, read_json(p)?)?,
        "score-iv-geometry"=>{
            let s:Score=read_json(p)?;
            if s.schema_version!="clotho.iv_geometry_score.v1" || s.rows.iter().any(|r|r.observed_a.is_empty()||r.observed_a.len()>1024) {
                return Err("Invalid geometry score schema or grid".into());
            }
            roster(s.rows.len(),s.rows.first().map(|r|r.observed_a.len()).unwrap_or(0))?;
            score_geometry(&s.rows,s.scale_a)?
        },
        _=>return Err("Unknown geometry command".into()),
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec_pretty(&v)?)
}
