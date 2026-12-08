//! Point predictors fitted from declared pre-fabrication features and paired reads.
use super::{create_file, iv_read_point_score::{score_point_rows, ReadPointScoreRow},
    repeat_endpoint_command::read_json, required, Result};
use clotho_core::{
    iv_read_parameterization::{decode_pair,encode_pair,ReadCoordinates},
    iv_read_plan::IvReadPlan,
    iv_read_point_median::read_coordinate_medians,
    iv_read_point_ridge::{fit_read_point_ridge,ReadPointLinear,ReadPointTrainRow},
    iv_read_projection::project_current_read,
    iv_shape_basis::canonical_shape_id,
};
use serde::{Deserialize,Serialize};
use std::{collections::{BTreeMap,BTreeSet,HashMap},path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    schema_version:String, voltage_v:Vec<f64>, scale_ua:f64, lambda:f64, rows:Vec<FitRow>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FitRow { device_id:String, group_id:String, feature:f64, currents_a:Vec<f64> }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query { schema_version:String, voltage_v:Vec<f64>, rows:Vec<QueryRow> }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryRow { device_id:String, feature:f64 }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Score { schema_version:String, rows:Vec<ReadPointScoreRow> }
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Linear {
    x_mean:f64, x_min:f64, x_max:f64, intercept:Vec<f64>, slope:Vec<f64>,
}
impl From<ReadPointLinear> for Linear {
    fn from(m:ReadPointLinear)->Self {
        Self{x_mean:m.x_mean,x_min:m.x_min,x_max:m.x_max,intercept:m.intercept,slope:m.slope}
    }
}
impl From<Linear> for ReadPointLinear {
    fn from(m:Linear)->Self {
        Self{x_mean:m.x_mean,x_min:m.x_min,x_max:m.x_max,intercept:m.intercept,slope:m.slope}
    }
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema_version:String, voltage_v:Vec<f64>, scale_ua:f64, lambda:f64,
    midgap:Linear, branches:Linear, median:Vec<f64>, median_gap:Vec<f64>,
}

fn validate_knots(v:&[f64]) -> Result<()> {
    if v.len()>32 { return Err("Too many read points".into()); }
    Ok(IvReadPlan{voltage_v:v.to_vec()}.validate()?)
}
fn validate_scale(scale:f64,lambda:f64)->Result<()> {
    if !scale.is_finite() || scale<=0.0 || !lambda.is_finite() || lambda<=0.0 {
        return Err("Read scale and ridge penalty must be finite and positive".into());
    }
    Ok(())
}
fn collect_encoded(x:&[f64],s:f64,m:ReadCoordinates) -> Result<Vec<f64>> {
    let mut out=Vec::with_capacity(x.len());
    for q in x.chunks_exact(2) {out.extend(encode_pair(q[0],q[1],s,m)?);}
    Ok(out)
}
fn collect_decoded(x:&[f64],s:f64,m:ReadCoordinates)->Result<Vec<f64>> {
    let mut out=Vec::with_capacity(x.len());
    for q in x.chunks_exact(2) {out.extend(decode_pair([q[0],q[1]],s,m)?);}
    Ok(out)
}
fn fit(req:Fit)->Result<Artifact> {
    if req.schema_version!="clotho.iv_read_point_fit.v1" || !(1..=4096).contains(&req.rows.len()) {
        return Err("Invalid point-fit schema or roster".into());
    }
    validate_knots(&req.voltage_v)?;
    validate_scale(req.scale_ua,req.lambda)?;
    let mut ids=BTreeSet::new();
    let (mut a,mut b,mut physical,mut gaps)=(Vec::new(),Vec::new(),Vec::new(),Vec::new());
    for r in req.rows {
        if !canonical_shape_id(&r.device_id) || !canonical_shape_id(&r.group_id)
            || !ids.insert(r.device_id) || r.currents_a.len()!=2*req.voltage_v.len() {
            return Err("Invalid training identity or invalid read pair count".into());
        }
        let x:Vec<f64>=r.currents_a.iter().map(|i| i*1e6).collect();
        a.push(ReadPointTrainRow{group:r.group_id.clone(),feature:r.feature,
            targets:collect_encoded(&x,req.scale_ua,ReadCoordinates::MidGap)?});
        b.push(ReadPointTrainRow{group:r.group_id.clone(),feature:r.feature,
            targets:collect_encoded(&x,req.scale_ua,ReadCoordinates::Branches)?});
        let contrast=x.chunks_exact(2).flat_map(|q| [q[0]*0.5+q[1]*0.5,q[1]-q[0]]).collect();
        physical.push((r.group_id.clone(),x));
        gaps.push((r.group_id,contrast));
    }
    let gap=read_coordinate_medians(&gaps)?;
    let median_gap=gap.chunks_exact(2).flat_map(|q| [q[0]-q[1]*0.5,q[0]+q[1]*0.5]).collect::<Vec<_>>();
    if median_gap.iter().any(|x| !x.is_finite()) {return Err("Reconstructed median currents overflow".into());}
    Ok(Artifact{schema_version:"clotho.iv_read_point_artifact.v1".into(),voltage_v:req.voltage_v,
        scale_ua:req.scale_ua,lambda:req.lambda,midgap:fit_read_point_ridge(&a,req.lambda)?.into(),
        branches:fit_read_point_ridge(&b,req.lambda)?.into(),median:read_coordinate_medians(&physical)?,median_gap})
}
fn quantities(v:&[f64],current:&[f64])->Result<Vec<f64>> {
    let mut values=Vec::new();
    for (&voltage,c) in v.iter().zip(current.chunks_exact(2)) {
        let (u,d)=(c[0],c[1]);
        values.extend(project_current_read(voltage,u,d,[u,u],[d,d])?.point);
    }
    Ok(values)
}
fn predict(model:Artifact, req:Query)->Result<serde_json::Value> {
    if model.schema_version!="clotho.iv_read_point_artifact.v1" ||
        req.schema_version!="clotho.iv_read_point_query.v1" || !(1..=4096).contains(&req.rows.len())
        || model.voltage_v.len()!=req.voltage_v.len() ||
        !model.voltage_v.iter().zip(&req.voltage_v).all(|(a,b)| a.to_bits()==b.to_bits()) {
        return Err("Query must use the artifact's exact ordered read knots".into());
    }
    validate_knots(&model.voltage_v)?;
    validate_scale(model.scale_ua,model.lambda)?;
    let a:ReadPointLinear=model.midgap.into();
    let b:ReadPointLinear=model.branches.into();
    a.validate()?; b.validate()?;
    let n=2*req.voltage_v.len();
    if a.intercept.len()!=n || b.intercept.len()!=n || model.median.len()!=n || model.median_gap.len()!=n ||
        [a.x_min,a.x_mean,a.x_max]!=[b.x_min,b.x_mean,b.x_max] {
        return Err("Malformed or inconsistent read-point artifact".into());
    }
    let mut seen=BTreeSet::new();
    let mut rows=Vec::new();
    for r in req.rows {
        if !canonical_shape_id(&r.device_id) || !seen.insert(r.device_id.clone()) {
            return Err("Invalid or duplicate read-point query identity".into());
        }
        let (za,clip)=a.predict(r.feature)?;
        let (zb,_)=b.predict(r.feature)?;
        let ua=collect_decoded(&za,model.scale_ua,ReadCoordinates::MidGap)?;
        let ub=collect_decoded(&zb,model.scale_ua,ReadCoordinates::Branches)?;
        let currents=BTreeMap::from([("midgap",&ua),("branches",&ub),("median",&model.median),("median_gap",&model.median_gap)]);
        let mut scores=BTreeMap::new();
        for (name,v) in &currents { scores.insert(*name,quantities(&model.voltage_v,v)?); }
        rows.push(serde_json::json!({"device_id":r.device_id,"extrapolated":clip,
            "predictions":scores,"paired_currents_ua":currents}));
    }
    Ok(serde_json::json!({"schema_version":"clotho.iv_read_point_prediction.v1","voltage_v":req.voltage_v,
        "per_voltage_axes":["signed_down_minus_up_ua","signed_up_terminal_power_uw","signed_down_terminal_power_uw"],
        "feature_support":[a.x_min,a.x_max],"rows":rows}))
}
pub(super) fn run(opts:&HashMap<String,String>, cmd:&str)->Result<()> {
    if opts.keys().any(|k|k!="--input" && k!="--out" && !(cmd=="predict-iv-read-point" && k=="--artifact")) {
        return Err("Unknown read-point option".into());
    }
    let input=Path::new(required(opts,"--input")?);
    let v=match cmd {
        "fit-iv-read-point"=>serde_json::to_value(fit(read_json(input)?)?)?,
        "predict-iv-read-point"=>predict(read_json(Path::new(required(opts,"--artifact")?))?,read_json(input)?)?,
        "score-iv-read-point"=>{
            let s:Score=read_json(input)?;
            if s.schema_version!="clotho.iv_read_point_score.v1"||!(1..=20_000).contains(&s.rows.len())
                || s.rows.iter().any(|r| !canonical_shape_id(&r.device_id)||!canonical_shape_id(&r.group_id)
                    || r.observed.is_empty()||r.observed.len()>96||r.predictions.len()>16) {
                return Err("Invalid read-point score roster".into());
            }
            score_point_rows(&s.rows)?
        },
        _=>return Err("Unknown read-point command".into()),
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec_pretty(&v)?)
}
