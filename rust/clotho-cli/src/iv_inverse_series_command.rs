//! Native inverse-current-density audit and optional geometry-only projection.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{
    iv_effective_geometry::EffectiveGeometry,
    iv_inverse_series_audit::{audit_inverse_series,InverseSeriesTrace},
    iv_inverse_series_project::{audit_and_project_inverse_series,InverseProjectionStatus},
    iv_inverse_series_support::{SeriesBound,SeriesSupport},
    iv_monotone_inverse::MonotoneSample,
};
use serde::Deserialize;
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Geometry {area_um2:[f64;2],perimeter_um:[f64;2]}
impl From<Geometry> for EffectiveGeometry {
    fn from(v:Geometry)->Self {Self{area_um2:v.area_um2,perimeter_um:v.perimeter_um}}
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {voltage_v:[f64;2],current_a:[f64;2]}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trace {id:String,area_um2:[f64;2],perimeter_um:[f64;2],samples:Vec<Sample>}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema:String,branch:String,delta_um:[f64;2],rs_ohm:[f64;2],
    densities_a_per_um2:Vec<f64>,traces:Vec<Trace>,holdout:Option<Geometry>,
}

fn bound(x:&SeriesBound)->Value {json!({"numerator":x.numerator,"denominator":x.denominator})}

fn report(r:Request)->Result<Value> {
    if r.schema!="clotho.iv-inverse-series-request.v1" || r.branch.trim().is_empty() || r.branch.len()>128 {
        return Err("Unsupported inverse-series schema or branch".into());
    }
    let traces:Vec<_>=r.traces.into_iter().map(|x|InverseSeriesTrace{
        id:x.id,geometry:EffectiveGeometry{area_um2:x.area_um2,perimeter_um:x.perimeter_um},
        samples:x.samples.into_iter().map(|s|MonotoneSample{voltage_v:s.voltage_v,current_a:s.current_a}).collect(),
    }).collect();
    let q=&r.densities_a_per_um2;
    let (audit,projection)=match r.holdout {
        Some(g)=>{
            let (a,p)=audit_and_project_inverse_series(&traces,g.into(),q,r.delta_um,r.rs_ohm)?;
            (a,Some(p))
        }
        None=>(audit_inverse_series(&traces,q,r.delta_um,r.rs_ohm)?,None),
    };
    let (status,support,contradiction_rows)=match &audit.support {
        SeriesSupport::Contradiction{rows}=>("excluded",Value::Null,rows.clone()),
        SeriesSupport::Feasible{lower,upper}=>(
            if audit.rows.len()==audit.expected_rows {"outer_compatible"} else {"hold"},
            json!({"lower":bound(lower),"upper":bound(upper)}),Vec::new()),
    };
    let rows:Vec<_>=audit.rows.iter().map(|v|json!({"density_a_per_um2":v.density_a_per_um2,
        "j":traces[v.j].id,"k":traces[v.k].id,"coefficient":v.constraint.coefficient,
        "voltage_v":v.constraint.voltage_v})).collect();
    let inverse:Vec<_>=audit.brackets.iter().map(|v|json!({"density_a_per_um2":v.density_a_per_um2,
        "voltage_v":v.voltage_v})).collect();
    let projections=projection.map(|p|p.into_iter().map(|x|json!({
        "density_a_per_um2":x.density_a_per_um2,"current_a":x.current_a,"voltage_v":x.voltage_v,
        "source_brackets":x.source_brackets,"status":match x.status {
            InverseProjectionStatus::Bounded=>"bounded",
            InverseProjectionStatus::Insufficient=>"insufficient",
            InverseProjectionStatus::EmptyIntersection=>"empty_intersection",
            InverseProjectionStatus::TrainingExcluded=>"training_excluded",
        }
    })).collect::<Vec<_>>());
    Ok(json!({"schema":"clotho.iv-inverse-series-report.v1","branch":r.branch,
        "traces":traces.iter().map(|x|&x.id).collect::<Vec<_>>(),
        "delta_um":r.delta_um,"rs_ohm":r.rs_ohm,"disposition":status,"expected_rows":audit.expected_rows,
        "support":support,"contradiction_rows":contradiction_rows,"rows":rows,
        "inverse_brackets":inverse,"holdout_projection":projections,
        "scope":"Conditional on static shared transport on this monotone measured branch, valid conformal rectangular offsets and target density attainment. Outer compatibility is not identification."}))
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|p|p!="--input" && p!="--out") {return Err("Unknown inverse-series audit option".into());}
    let r=read_json(Path::new(required(opts,"--input")?))?;
    let v=report(r)?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec_pretty(&v)?)
}
