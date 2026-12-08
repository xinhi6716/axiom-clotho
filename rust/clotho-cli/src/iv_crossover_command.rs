//! Verified roster/byte binding around retrospective crossover calibration.
//! No command controls a measurement instrument or certifies its source bounds.
use super::{create_file,numeric_json::reject_numeric_underflow,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{
    iv_affine_coupon_projection::{project_affine_coupon,AffineCouponStatus},
    iv_crossover_target_plan::{build_crossover_target_plan,CrossoverTargetCell,CrossoverTargetPlan},
    iv_inverse_noisy_probe::{condition_noisy_probe,NoisyProbeStatus},
    iv_inverse_offset_forward::CurrentBound,
    iv_offset_abba_observation::{reduce_abba_observation,AbbaStatus},
    iv_offset_coupon_condition::{condition_offset_coupon,CouponCondition,CouponConditionStatus},
    iv_offset_coupon_design::CouponDesignStatus,
    iv_port_crossover::PortCouponBand,
};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::{HashMap,HashSet},fs::File,io::Read,path::Path};

const ISSUED:&str="clotho.iv-port-crossover-issued.v1";
const MAX_BYTES:u64=32*1024*1024;

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Port {
    active_a:CurrentBound,reference_a:CurrentBound,gain:[f64;2],
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Cell {cell:usize,ports:[Port;2],target_a:Vec<CurrentBound>}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema:String,
    target_id:String,active_id:String,reference_id:String,ports:[String;2],
    voltage_v:[f64;2],target_voltage_v:Vec<[f64;2]>,
    criterion_target_ordinal:usize,error_a:f64,residue_a:CurrentBound,cells:Vec<Cell>,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Issued {
    schema:String,
    plan:Plan,
    prior_target:Vec<Value>,
    contrasts:Vec<CurrentBound>,
    design:Value,
    scope:String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadSample {device:String,port:String,time:f64,reading_a:Option<[f64;2]>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {schema:String,prediction_sha256:String,reads:[ReadSample;4]}

fn ordered([a,b]:[f64;2])->bool{a.is_finite()&&b.is_finite()&&a<=b}
fn setup(r:&Plan)->Result<CrossoverTargetPlan>{
    let ids=[&r.target_id,&r.active_id,&r.reference_id,&r.ports[0],&r.ports[1]];
    if r.schema!="clotho.iv-port-crossover-plan.v1"||!ordered(r.voltage_v)
        ||r.target_voltage_v.iter().any(|&v| !ordered(v))
        ||ids.iter().any(|v| v.trim().is_empty()||v.len()>128)
        ||ids.into_iter().collect::<HashSet<_>>().len()!=5
    {
        return Err("Invalid crossover schema, registered voltage roster, or device/port identity".into());
    }
    let c:Vec<_>=r.cells.iter().map(|c| CrossoverTargetCell{
        cell:c.cell,ports:std::array::from_fn(|k| PortCouponBand {
            active_a:c.ports[k].active_a,reference_a:c.ports[k].reference_a,gain:c.ports[k].gain,
        }),target_a:c.target_a.clone(),
    }).collect();
    Ok(build_crossover_target_plan(&c,r.target_voltage_v.len(),r.criterion_target_ordinal,r.residue_a,r.error_a)?)
}
fn target(c:&CouponCondition)->Vec<Value>{
    c.target.iter().map(|x| json!({"current_union_a":x.union_a,"current_hull_a":x.hull_a,"component_cells":x.component_cells})).collect()
}
fn design(p:&CrossoverTargetPlan)->Value{
    let d=&p.design.ranked[0];
    json!({"status":match d.status {
        CouponDesignStatus::Finite=>"finite",CouponDesignStatus::Unbounded=>"unbounded",CouponDesignStatus::NoCells=>"no_training_leaves",
    },"compatible_pairs":d.compatible_pairs,"worst_target_a":d.worst_target_a,"worst_cells":d.worst_cells})
}
fn contrasts(p:&CrossoverTargetPlan)->Vec<CurrentBound>{
    p.leaves.iter().map(|l| l.coupon_a[0]).collect()
}
fn create(r:Plan)->Result<Issued>{
    let p=setup(&r)?;
    Ok(Issued {schema:ISSUED.into(),plan:r,prior_target:target(&p.prior),contrasts:contrasts(&p),design:design(&p),
        scope:"Caller-supplied, aligned training cell bounds. A/P1, B/P1, B/P2, A/P2 cancels each static port offset separately and simultaneously cancels common affine time drift if effective time centroids are balanced. Path gain bounds are common within each port only. No measurement labels, provenance guarantee, or physical identifiability claim.".into()})
}
fn score(a:Issued,h:Observation,digest:&str)->Result<Value>{
    if a.schema!=ISSUED||h.schema!="clotho.iv-port-crossover-observation.v1"||h.prediction_sha256!=digest{
        return Err("Crossover observation schema or issued-file digest mismatch".into());
    }
    let p=setup(&a.plan)?;
    if contrasts(&p)!=a.contrasts||target(&p.prior)!=a.prior_target||design(&p)!=a.design{
        return Err("Crossover issued certificates disagree with the frozen training boxes".into());
    }
    let r=&a.plan;
    let expected=[(&r.active_id,&r.ports[0]),(&r.reference_id,&r.ports[0]),
                  (&r.reference_id,&r.ports[1]),(&r.active_id,&r.ports[1])];
    if !h.reads.iter().zip(expected).all(|(got,(d,p))| &got.device==d&&&got.port==p){
        return Err("Observed order must match issued A/P1,B/P1,B/P2,A/P2 identities".into());
    }
    let t=std::array::from_fn(|i| h.reads[i].time);
    let y=std::array::from_fn(|i| h.reads[i].reading_a);
    let result=reduce_abba_observation(t,y)?;
    let (observed,measured)=match (result.status,result.contrast_a){
        (AbbaStatus::Bounded,Some([Some(a),Some(b)]))=>("balanced_crossover",Some([a,b])),
        (AbbaStatus::Bounded,_)=>("hold_unbounded_contrast",None),
        (AbbaStatus::MissingReadings,_)=>("hold_missing_readings",None),
        (AbbaStatus::UnbalancedTimes,_)=>("hold_unbalanced_times",None),
    };
    let q=condition_offset_coupon(&p.leaves,&[measured],r.target_voltage_v.len())?;
    Ok(json!({
        "schema":"clotho.iv-port-crossover-conditioned.v1","prediction_sha256":digest,
        "target_id":r.target_id,"status":match q.status{
            CouponConditionStatus::NoTrainingLeaves=>"no_training_leaves",
            CouponConditionStatus::Unobserved=>"unobserved",
            CouponConditionStatus::AllContradicted=>"all_contradicted",
            CouponConditionStatus::RetainedUnbounded=>"retained_unbounded_contrast",
            CouponConditionStatus::RetainedFinite=>"retained_finite_contrast",
        },
        "observation_status":observed,"time_balanced":result.balanced,
        "observed_contrast_a":measured,"missing_ordinals":result.missing_ordinals,
        "prior_cells":p.prior.surviving_cells,"surviving_cells":q.surviving_cells,
        "first_disjoint_contrast":q.first_disjoint,"prior_target":target(&p.prior),"conditioned_target":target(&q),
        "scope":"Conditional on the declared physical roles, actual effective time centroids, stable responses and within-port gain. This does not cancel coupon-attached series resistance, nonlinear drift or independent time slopes at each port. The digest is not a timestamp. Full raw single-port affine projection is a different assumption and is not applied to these crossed-port observations."
    }))
}

fn read_issue(path:&Path)->Result<(Issued,String)>{
    if !path.metadata()?.is_file(){return Err("Crossover issue must be a regular file".into());}
    let f=File::open(path)?;
    if !f.metadata()?.is_file(){return Err("Crossover issue must be a regular file".into());}
    let mut v=Vec::new();f.take(MAX_BYTES+1).read_to_end(&mut v)?;
    if v.len() as u64>MAX_BYTES{return Err("Crossover issue exceeds 32 MiB".into());}
    reject_numeric_underflow(&v)?;
    Ok((serde_json::from_slice(&v)?,format!("{:x}",Sha256::digest(&v))))
}
pub(super) fn run(opts:&HashMap<String,String>,scoring:bool)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&(!scoring||k!="--prediction")){
        return Err("Unknown crossover option".into());
    }
    let i=Path::new(required(opts,"--input")?);
    let v=if scoring {
        let (a,d)=read_issue(Path::new(required(opts,"--prediction")?))?;
        serde_json::to_vec(&score(a,read_json(i)?,&d)?)?
    }else{
        serde_json::to_vec(&create(read_json(i)?)?)?
    };
    if v.len() as u64>MAX_BYTES{return Err("Crossover output exceeds 32 MiB".into());}
    create_file(Path::new(required(opts,"--out")?),&v)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AffineRequest{schema:String,times:[f64;4],readings_a:[Option<[f64;2]>;4]}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoisyRequest{schema:String,prior_current_a:[f64;2],reached_current_a:f64,residual_v:Option<[f64;2]>,min_secant_ohm:f64}

pub(super) fn run_aux(opts:&HashMap<String,String>,affine:bool)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown affine/noisy inverse option".into());}
    let input=Path::new(required(opts,"--input")?);
    let v=if affine {
        let q:AffineRequest=read_json(input)?;
        if q.schema!="clotho.iv-affine-coupon-request.v1"{return Err("Unknown affine projection schema".into());}
        let x=project_affine_coupon(q.times,q.readings_a)?;
        json!({"schema":"clotho.iv-affine-coupon-report.v1","status":match x.status{
            AffineCouponStatus::Projected=>"projected",AffineCouponStatus::Contradiction=>"contradiction",
            AffineCouponStatus::MissingReadings=>"missing_readings",
        },"contrast_a":x.contrast_a,"missing_ordinals":x.missing_ordinals,
        "scope":"Single-port ABBA readings with a stable treatment contrast, one intercept and one common affine drift slope. An incompatible raw packet can have a plausible scalar ABBA score. No port heterogeneity, state change or nonlinear drift is inferred."})
    }else{
        let q:NoisyRequest=read_json(input)?;
        if q.schema!="clotho.iv-noisy-probe-request.v1"{return Err("Unknown inverse probe schema".into());}
        let x=condition_noisy_probe(q.prior_current_a,q.reached_current_a,q.residual_v,q.min_secant_ohm)?;
        json!({"schema":"clotho.iv-noisy-probe-report.v1","status":match x.status {
            NoisyProbeStatus::NoObservation=>"no_observation",NoisyProbeStatus::Excluded=>"excluded",NoisyProbeStatus::Retained=>"retained",
        },"outer_current_a":x.outer_current_a,"lower_attained":x.lower_attained,"upper_attained":x.upper_attained,
        "scope":"One actually reached current on the same increasing branch, one target-equivalent voltage residual, and an independently calibrated strictly positive lower terminal secant slope. A reported interval is an outer bound. It does not certify a material mechanism or operation of an instrument."})
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&v)?)
}
