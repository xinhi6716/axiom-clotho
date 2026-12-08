//! Closed-box inverse offset exclusion with optional held forward current.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{
    iv_effective_geometry::EffectiveGeometry,
    iv_interval_partition::PartitionStatus,
    iv_inverse_offset_forward::search_and_forward_inverse_offset,
    iv_inverse_offset_search::{search_inverse_offset,InverseOffsetConfig},
    iv_inverse_series_audit::InverseSeriesTrace,
    iv_inverse_series_support::{SeriesBound,SeriesSupport},
    iv_monotone_inverse::MonotoneSample,
    iv_rect_offset_domain::RectangleOffsetDomain,
};
use serde::Deserialize;
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Geometry{area_um2:[f64;2],perimeter_um:[f64;2]}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample{voltage_v:[f64;2],current_a:[f64;2]}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trace{id:String,area_um2:[f64;2],perimeter_um:[f64;2],samples:Vec<Sample>}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request{
    schema:String,branch:String,delta_um:[f64;2],rs_ohm:[f64;2],
    max_depth:u8,max_leaves:usize,densities_a_per_um2:Vec<f64>,traces:Vec<Trace>,
    holdout:Option<Geometry>,query_voltage_v:Option<Vec<[f64;2]>>,
}

fn bound(x:&SeriesBound)->Value{json!({"numerator":x.numerator,"denominator":x.denominator})}

fn report(r:Request)->Result<Value>{
    if r.schema!="clotho.iv-inverse-offset-request.v1" || r.branch.trim().is_empty() || r.branch.len()>128 {
        return Err("Unsupported inverse-offset schema or branch".into());
    }
    let cfg=InverseOffsetConfig{delta_um:r.delta_um,rs_ohm:r.rs_ohm,
        max_depth:r.max_depth,max_leaves:r.max_leaves};
    let t:Vec<_>=r.traces.into_iter().map(|x|InverseSeriesTrace{id:x.id,
        geometry:EffectiveGeometry{area_um2:x.area_um2,perimeter_um:x.perimeter_um},
        samples:x.samples.into_iter().map(|s|MonotoneSample{voltage_v:s.voltage_v,current_a:s.current_a}).collect(),
    }).collect();
    let d=&r.densities_a_per_um2;
    let (search,p)=match (r.holdout,r.query_voltage_v){
        (None,None)=>(search_inverse_offset(&t,d,cfg)?,None),
        (Some(g),Some(q))=>{
            let (a,p)=search_and_forward_inverse_offset(&t,d,cfg,
                EffectiveGeometry{area_um2:g.area_um2,perimeter_um:g.perimeter_um},&q)?;
            (a,Some(p))
        }
        _=>return Err("A held geometry and voltage query roster must be supplied together".into()),
    };
    let status=if search.entirely_excluded {"excluded"} else {"outer_unresolved"};
    let cells:Vec<_>=search.cells.into_iter().map(|c|{
        let s=match c.status{
            PartitionStatus::Excluded=>"excluded",PartitionStatus::Retained=>"retained",
            PartitionStatus::ResolutionLimit=>"resolution_limit",PartitionStatus::BudgetLimit=>"budget_limit",
            PartitionStatus::Adjacent=>"adjacent",
        };
        let g=match c.evidence.geometry{
            RectangleOffsetDomain::Certified=>"certified",RectangleOffsetDomain::Unresolved=>"unresolved",
            RectangleOffsetDomain::Invalid=>"invalid",
        };
        let support=match c.evidence.support{
            Some(SeriesSupport::Feasible{lower,upper})=>json!({"lower":bound(&lower),"upper":bound(&upper)}),
            _=>Value::Null,
        };
        let witness:Vec<_>=c.evidence.witness.into_iter().map(|w|json!({
            "j":t[w.j].id,"k":t[w.k].id,"density_a_per_um2":w.density_a_per_um2,
            "coefficient":w.constraint.coefficient,"voltage_v":w.constraint.voltage_v,
        })).collect();
        json!({"delta_um":c.bounds,"depth":c.depth,"status":s,"geometry":g,
            "usable_rows":c.evidence.usable_rows,"expected_rows":c.evidence.expected_rows,
            "support":support,"witness":witness})
    }).collect();
    let forward=p.map(|v|v.into_iter().map(|r|{
        let alternatives:Vec<_>=r.alternatives.into_iter().map(|v|json!({
            "cell":v.cell,"current_a":v.current_a,"anchors":v.anchors,
        })).collect();
        json!({"query_v":r.query_v,"alternatives":alternatives,"current_union_a":r.current_union_a,
            "current_hull_a":r.current_hull_a})
    }).collect::<Vec<_>>());
    Ok(json!({"schema":"clotho.iv-inverse-offset-report.v1","branch":r.branch,
        "disposition":status,"delta_um":r.delta_um,"rs_ohm":r.rs_ohm,
        "max_depth":r.max_depth,"max_leaves":r.max_leaves,"cells":cells,"forward":forward,
        "scope":"Outer parameter cover, not an inner feasible set. Forward bounds are conditional on jointly attained density anchors on the same static monotone branch. Null interval sides remain unbounded, and no held outcome is used. The same parameter cell must be tracked across queries in any joint curve decision."}))
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()>{
    if opts.keys().any(|x|x!="--input" && x!="--out"){return Err("Unknown inverse-offset option".into());}
    let r=read_json(Path::new(required(opts,"--input")?))?;
    let v=report(r)?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec_pretty(&v)?)
}
