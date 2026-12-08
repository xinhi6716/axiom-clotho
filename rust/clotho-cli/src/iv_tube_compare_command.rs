//! Exposed estimators and paired evaluation for the endpoint and whole-curve tube.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{
    iv_ordinal_tube::{calibrate_ordinal,ordinal_support,train_ordinal_center,OrdinalGroup},
    iv_shape_basis::canonical_shape_id,
    iv_tube_compare::{compare_tubes,TubeCompareRow}
};
use serde::{Deserialize,Serialize};
use std::{collections::{HashMap,BTreeSet},path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Compare {schema_version:String,scale_a:f64,rows:Vec<Pair>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {group_id:String,device_id:String,observed:Vec<Option<f64>>,
    baseline:Vec<Option<[f64;2]>>,candidate:Vec<Option<[f64;2]>>}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ordinal {schema_version:String,sample_count:usize,alpha:[u64;2],training:Vec<OrdinalRows>,calibration:Vec<OrdinalRows>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OrdinalRows {group_id:String,outcomes:Vec<Option<usize>>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Endpoint {schema_version:String,sample_count:usize,center:usize,radius:Option<f64>,rank:usize,total_groups:usize,complete_groups:usize}

fn compare(r:Compare)->Result<serde_json::Value> {
    if r.schema_version!="clotho.iv_tube_comparison.v1" {return Err("Unknown paired I-V tube schema".into());}
    let rows=r.rows.into_iter().map(|x|TubeCompareRow{group_id:x.group_id,device_id:x.device_id,observed:x.observed,
        baseline:x.baseline,candidate:x.candidate}).collect::<Vec<_>>();
    let m=compare_tubes(&rows,r.scale_a)?;
    Ok(serde_json::json!({
        "schema_version":"clotho.iv_tube_comparison_result.v1","groups":m.groups,"devices":m.devices,
        "knots_per_device":m.knots_per_device,
        "baseline_group_covered":m.baseline_group_covered,"baseline_group_known_miss":m.baseline_group_known_miss,
        "baseline_group_unresolved":m.baseline_group_unresolved,"candidate_group_covered":m.candidate_group_covered,
        "candidate_group_known_miss":m.candidate_group_known_miss,"candidate_group_unresolved":m.candidate_group_unresolved,
        "paired_group_wins":m.paired_group_wins,"paired_group_losses":m.paired_group_losses,
        "paired_group_ties":m.paired_group_ties,"paired_group_unresolved":m.paired_group_unresolved,
        "paired_width_devices":m.paired_width_devices,"baseline_mean_asinh_width":m.baseline_mean_asinh_width,
        "candidate_mean_asinh_width":m.candidate_mean_asinh_width
    }))
}
fn endpoint(r:Ordinal)->Result<Endpoint> {
    if r.schema_version!="clotho.iv_ordinal_fit.v1"||r.training.len()>4096||r.calibration.len()>4096 {return Err("Unknown or oversized ordinal fit".into());}
    let mut enrolled=BTreeSet::new();
    let mut train=Vec::new();
    let mut cal=Vec::new();
    for x in r.training {
        if !canonical_shape_id(&x.group_id)||!enrolled.insert(x.group_id)||x.outcomes.is_empty()||train.len()+x.outcomes.len()>4096 {
            return Err("Invalid or repeated ordinal training group".into());
        }
        for y in x.outcomes {train.push(y.ok_or("Missing outcome in ordinal center training")?);}
    }
    for x in r.calibration {
        if !canonical_shape_id(&x.group_id)||!enrolled.insert(x.group_id.clone()) {
            return Err("Training and calibration ordinal groups must be disjoint".into());
        }
        cal.push(OrdinalGroup{group_id:x.group_id,outcomes:x.outcomes});
    }
    let center=train_ordinal_center(&train,r.sample_count)?;
    let result=calibrate_ordinal(&cal,r.sample_count,center,r.alpha)?;
    Ok(Endpoint{schema_version:"clotho.iv_ordinal_tube.v1".into(),sample_count:r.sample_count,center,
        radius:result.radius,rank:result.rank,total_groups:result.total_groups,complete_groups:result.complete_groups})
}
fn support(m:Endpoint)->Result<serde_json::Value> {
    if m.schema_version!="clotho.iv_ordinal_tube.v1"||!(1..=4096).contains(&m.total_groups)||m.complete_groups>m.total_groups||
       m.rank==0||m.rank>m.total_groups+1||m.radius.is_some()!=(m.rank<=m.complete_groups) {return Err("Malformed ordinal model".into());}
    let h=ordinal_support(m.sample_count,m.center,m.radius)?;
    Ok(serde_json::json!({"schema_version":"clotho.iv_ordinal_support.v1","acquired_indices":h.acquired_indices,"no_hit":h.no_hit}))
}
pub(super) fn run(opts:&HashMap<String,String>,mode:&str)->Result<()> {
    let arg=if mode=="predict-iv-ordinal-tube" {"--artifact"} else {"--input"};
    if opts.keys().any(|k|k!=arg&&k!="--out") {return Err("Unexpected paired tube or ordinal option".into());}
    let path=Path::new(required(opts,arg)?);
    let b=match mode {
        "compare-iv-tubes"=>serde_json::to_vec(&compare(read_json(path)?)?)?,
        "fit-iv-ordinal-tube"=>serde_json::to_vec(&endpoint(read_json(path)?)?)?,
        "predict-iv-ordinal-tube"=>serde_json::to_vec(&support(read_json(path)?)?)?,
        _=>return Err("Unknown curve comparison mode".into())
    };
    create_file(Path::new(required(opts,"--out")?),&b)
}
