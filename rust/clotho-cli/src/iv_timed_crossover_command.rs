//! Retrospective calibration only. The native CLI never controls an instrument.
use super::{create_file,numeric_json::reject_numeric_underflow,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{
    iv_crossover_target_plan::CrossoverTargetCell,
    iv_crossover_voltage_admission::{
        admit_crossover_voltage,CrossoverVoltageAdmission,DeliveredVoltageRead,RegisteredVoltageRead,
        VoltagePlaneStatus,VoltageWindowRelation,voltage_over_read_aperture,ReadTimeWindow,MeasuredVoltageEnvelope,
    },
    iv_inverse_offset_forward::CurrentBound,
    iv_offset_coupon_condition::{condition_offset_coupon,CouponCondition,CouponConditionStatus},
    iv_offset_coupon_design::CouponDesignStatus,
    iv_port_crossover::PortCouponBand,
    iv_port_triplet_drift::{reduce_port_triplets,PortTripletStatus},
    iv_timed_crossover_plan::{build_timed_crossover_plan,TimedCrossoverPlan},
    iv_weighted_port_crossover::{weighted_port_observation,WeightedSchedule},
};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::{HashMap,HashSet},fs::File,io::Read,path::Path};

const ISSUE:&str="clotho.iv-timed-port-crossover-issued.v1";
const MAX_BYTES:u64=32*1024*1024;
const FOUR:[(usize,usize);4]=[(0,0),(1,0),(1,1),(0,1)];
const SIX:[(usize,usize);6]=[(0,0),(1,0),(0,0),(1,1),(0,1),(1,1)];

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Port{active_a:CurrentBound,reference_a:CurrentBound,gain:[f64;2]}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Cell{cell:usize,ports:[Port;2],target_a:Vec<CurrentBound>}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Registration{id:String,device:String,port:String,sense_plane:String,voltage_v:[f64;2]}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Plan{
    schema:String,protocol:String,effective_times:Option<[f64;4]>,
    active_id:String,reference_id:String,target_id:String,ports:[String;2],
    registered_reads:Vec<Registration>,target_voltage_v:Vec<[f64;2]>,
    criterion_target_ordinal:usize,error_a:f64,residue_a:CurrentBound,cells:Vec<Cell>,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Issued{
    schema:String,plan:Plan,forecast_weight_bounds:[[f64;2];2],contrasts:Vec<CurrentBound>,
    prior_target:Vec<Value>,design:Value,scope:String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TimeWindow{clock:String,time_s:[f64;2]}
impl TimeWindow{
    fn native(&self)->ReadTimeWindow<'_>{ReadTimeWindow{clock:&self.clock,time_s:self.time_s}}
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reading{
    id:String,device:String,port:String,effective_time:f64,reading_a:Option<[f64;2]>,
    sense_plane:Option<String>,delivered_v:Option<[f64;2]>,
    current_aperture:Option<TimeWindow>,voltage_coverage:Option<TimeWindow>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation{schema:String,prediction_sha256:String,reads:Vec<Reading>}

fn valid_id(s:&str)->bool{!s.trim().is_empty()&&s.len()<=128}
fn ordered([l,h]:[f64;2])->bool{l.is_finite()&&h.is_finite()&&l<=h}
fn boxes(p:&CouponCondition)->Vec<Value>{
    p.target.iter().map(|r|json!({"current_union_a":r.union_a,
        "current_hull_a":r.hull_a,"component_cells":r.component_cells})).collect()
}
fn design(p:&TimedCrossoverPlan)->Value{
    let d=&p.design.ranked[0];
    json!({"status":match d.status {
        CouponDesignStatus::Finite=>"finite",CouponDesignStatus::Unbounded=>"unbounded",CouponDesignStatus::NoCells=>"no_training_leaves",
    },"compatible_pairs":d.compatible_pairs,"worst_target_a":d.worst_target_a,"worst_cells":d.worst_cells})
}
fn weights(s:Option<&WeightedSchedule>)->[[f64;2];2]{
    s.map_or([[0.5;2];2],WeightedSchedule::weight_bounds)
}
fn contrasts(p:&TimedCrossoverPlan)->Vec<CurrentBound>{
    p.leaves.iter().map(|l| l.coupon_a[0]).collect()
}
fn registrations(r:&Plan)->Vec<RegisteredVoltageRead<'_>>{
    r.registered_reads.iter().map(|k|RegisteredVoltageRead {id:&k.id,sense_plane:&k.sense_plane,voltage_v:k.voltage_v}).collect()
}
fn setup(r:&Plan)->Result<(TimedCrossoverPlan,Option<WeightedSchedule>)>{
    let (roles,schedule):(&[(usize,usize)],_)=match (r.protocol.as_str(),r.effective_times){
        ("weighted_four",Some(t))=>(&FOUR,Some(WeightedSchedule::new(t)?)),
        ("independent_six",None)=>(&SIX,None),
        _=>return Err("Expected weighted_four with four effective times or independent_six with no four-time schedule".into()),
    };
    let defs=[&r.active_id,&r.reference_id];
    let ids=[defs[0],defs[1],&r.target_id,&r.ports[0],&r.ports[1]];
    if r.schema!="clotho.iv-timed-port-crossover-plan.v1"
        ||r.target_voltage_v.iter().any(|&v|!ordered(v))
        ||ids.iter().any(|s|!valid_id(s))||ids.into_iter().collect::<HashSet<_>>().len()!=5
        ||r.registered_reads.len()!=roles.len()
        ||r.registered_reads.iter().zip(roles).any(|(p,&(d,k))|&p.device!=defs[d]||p.port!=r.ports[k])
    {
        return Err("Invalid timed crossover schema, target roster, or registered role order".into());
    }
    let regs=registrations(r);
    let absent:Vec<_>=regs.iter().map(|q|DeliveredVoltageRead{id:q.id,sense_plane:None,voltage_v:None}).collect();
    admit_crossover_voltage(&regs,&absent)?; // validate declared identities and windows before issuance
    let cells:Vec<_>=r.cells.iter().map(|q|CrossoverTargetCell {
        cell:q.cell,ports:std::array::from_fn(|i|PortCouponBand {
            active_a:q.ports[i].active_a,reference_a:q.ports[i].reference_a,gain:q.ports[i].gain,
        }),target_a:q.target_a.clone(),
    }).collect();
    let p=build_timed_crossover_plan(&cells,r.target_voltage_v.len(),r.criterion_target_ordinal,r.residue_a,r.error_a,schedule.as_ref())?;
    Ok((p,schedule))
}
fn issue(r:Plan)->Result<Issued>{
    let (p,s)=setup(&r)?;
    Ok(Issued{
        schema:ISSUE.into(),plan:r,forecast_weight_bounds:weights(s.as_ref()),contrasts:contrasts(&p),
        prior_target:boxes(&p.prior),design:design(&p),
        scope:"No target outcomes. Caller supplies complete, same-cell raw current outer boxes valid over every registered delivered voltage band for the role, at its sensing plane. Weighted four cancels a common affine slope; independent six cancels separate affine port slopes. Neither cancels coupon-attached effects, nonlinear drift, changes of state, or an unverified sensing plane.".into(),
    })
}
fn voltage(v:&CrossoverVoltageAdmission)->Value{
    let rows:Vec<_>=v.reads.iter().map(|r|json!({"id":r.id,"admitted":r.admitted,"reported":r.reported,
        "plane":match r.plane {VoltagePlaneStatus::Match=>"match",VoltagePlaneStatus::Missing=>"missing",VoltagePlaneStatus::Mismatch=>"mismatch"},
        "relation":match r.relation{
            VoltageWindowRelation::Missing=>"missing",VoltageWindowRelation::Contained=>"contained",
            VoltageWindowRelation::TouchesOutside=>"touches_outside",VoltageWindowRelation::PartialOverlap=>"partial_overlap",
            VoltageWindowRelation::Disjoint=>"disjoint",
        }
    })).collect();
    json!({"admitted":v.admitted,"reads":rows})
}
fn evaluate(raw:Issued,h:Observation,digest:&str)->Result<Value>{
    if raw.schema!=ISSUE||h.schema!="clotho.iv-timed-port-crossover-observation.v1"||h.prediction_sha256!=digest{
        return Err("Timed crossover schema or exact issued SHA-256 mismatched".into());
    }
    let r=&raw.plan;
    let (p,s)=setup(r)?;
    if raw.forecast_weight_bounds!=weights(s.as_ref())||raw.contrasts!=contrasts(&p)
        ||raw.prior_target!=boxes(&p.prior)||raw.design!=design(&p){
        return Err("Issued timed crossover certificate disagrees with its frozen boxes and time functional".into());
    }
    if h.reads.len()!=r.registered_reads.len()||h.reads.iter().zip(&r.registered_reads).any(|(a,b)|
        a.id!=b.id||a.device!=b.device||a.port!=b.port){
        return Err("Actual acquisition identity, roles, or order differs from the issued plan".into());
    }
    if h.reads.iter().any(|x|!x.effective_time.is_finite()||x.reading_a.is_some_and(|r|!ordered(r))){
        return Err("Nonfinite effective time or unordered/nonfinite observed current interval".into());
    }
    let reg=registrations(r);
    let delivered:Vec<_>=h.reads.iter().map(|u|{
        let a=u.current_aperture.as_ref().map(TimeWindow::native);
        let b=u.voltage_coverage.as_ref().map(TimeWindow::native);
        for q in [a,b].into_iter().flatten(){
            if !valid_id(q.clock)||!ordered(q.time_s){
                return Err("Malformed declared aperture or voltage coverage window");
            }
        }
        if a.is_some_and(|q| u.effective_time<q.time_s[0]||u.effective_time>q.time_s[1]){
            return Err("Effective time is outside its declared current aperture");
        }
        // Do not let incomplete optional coverage metadata promote a point
        // sample to a whole-aperture observation. An absent metadata pair
        // leaves the original caller-certified aperture-wide band contract.
        let v=if a.is_some()||b.is_some(){
            voltage_over_read_aperture(a,b.zip(u.delivered_v).map(|(covered,voltage_v)|
                MeasuredVoltageEnvelope{covered,voltage_v}))
                .map_err(|_|"Malformed supplied voltage aperture")?
        }else{u.delivered_v};
        if u.delivered_v.is_some_and(|v|!ordered(v)){
            return Err("Unordered or nonfinite delivered voltage interval");
        }
        Ok(DeliveredVoltageRead{id:&u.id,sense_plane:u.sense_plane.as_deref(),voltage_v:v})
    }).collect::<std::result::Result<_,&str>>()?;
    let volt=admit_crossover_voltage(&reg,&delivered)?;
    let missing:Vec<_>=h.reads.iter().enumerate().filter_map(|(i,q)|q.reading_a.is_none().then_some(i)).collect();
    let clocks:HashSet<_>=h.reads.iter().filter_map(|u|u.current_aperture.as_ref().map(|w|&w.clock)).collect();
    let common_clock=clocks.len()<=1;
    let (same,actual,contrast)=if !common_clock {
        // Numerically similar readings on explicitly different clocks do not
        // supply one comparable effective timeline. Do not fabricate a ratio
        // or compare the raw stamp order across those clocks.
        (None,None,None)
    }else if let Some(schedule)=s.as_ref(){
        let found=WeightedSchedule::new(std::array::from_fn(|i|h.reads[i].effective_time))?;
        let same=schedule.same_weights(&found);
        let value=if same&&volt.admitted&&missing.is_empty(){
            Some(weighted_port_observation(schedule,std::array::from_fn(|i|h.reads[i].reading_a.unwrap()))?)
        }else{None};
        (Some(same),Some(weights(Some(&found))),value)
    }else{
        let u=reduce_port_triplets(std::array::from_fn(|i|h.reads[i].effective_time),
                                   std::array::from_fn(|i|h.reads[i].reading_a))?;
        let value=if volt.admitted&&u.status==PortTripletStatus::Projected{u.contrast_a}else{None};
        (None,None,value)
    };
    let v=contrast.and_then(|q| match q {[Some(l),Some(h)]=>Some([l,h]),_=>None});
    let disposition=if !volt.admitted{"hold_voltage_admission"}
        else if !common_clock{"hold_clock_mismatch"}
        else if same==Some(false){"hold_time_weights"}
        else if !missing.is_empty(){"hold_missing_readings"}
        else if v.is_none(){"hold_unbounded_contrast"}
        else if s.is_some(){"weighted_four"}else{"independent_six"};
    let q=condition_offset_coupon(&p.leaves,&[v],r.target_voltage_v.len())?;
    Ok(json!({
        "schema":"clotho.iv-timed-port-crossover-conditioned.v1","prediction_sha256":digest,
        "protocol":r.protocol,"target_id":r.target_id,"status":match q.status{
            CouponConditionStatus::NoTrainingLeaves=>"no_training_leaves",CouponConditionStatus::Unobserved=>"unobserved",
            CouponConditionStatus::AllContradicted=>"all_contradicted",CouponConditionStatus::RetainedUnbounded=>"retained_unbounded_contrast",
            CouponConditionStatus::RetainedFinite=>"retained_finite_contrast",
        },
        "observation_status":disposition,"forecast_weight_bounds":raw.forecast_weight_bounds,
        "observed_weight_bounds":actual,"exact_four_weight_match":same,"acquisition_clock_consistent":common_clock,
        "missing_current_ordinals":missing,
        "voltage_admission":voltage(&volt),"observed_contrast_a":v,"prior_cells":p.prior.surviving_cells,
        "surviving_cells":q.surviving_cells,"first_disjoint_contrast":q.first_disjoint,
        "prior_target":boxes(&p.prior),"conditioned_target":boxes(&q),
        "scope":"A voltage window must enclose each measured delivered band at the preregistered sensing plane. Effective times must be on one attested clock; explicitly mixed aperture clocks are held and are not converted. Current intervals already include reader uncertainty; planning error_a is not added again. The digest is not a timestamp. Holds preserve the prior."
    }))
}

fn read_issue(p:&Path)->Result<(Issued,String)>{
    if !p.metadata()?.is_file(){return Err("Timed crossover issue must be a regular file".into());}
    let f=File::open(p)?;
    if !f.metadata()?.is_file(){return Err("Timed crossover issue must be a regular file".into());}
    let mut v=Vec::new();f.take(MAX_BYTES+1).read_to_end(&mut v)?;
    if v.len() as u64>MAX_BYTES{return Err("Timed crossover issue exceeds 32 MiB".into());}
    reject_numeric_underflow(&v)?;
    Ok((serde_json::from_slice(&v)?,format!("{:x}",Sha256::digest(&v))))
}
pub(super) fn run(opts:&HashMap<String,String>,scoring:bool)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&(!scoring||k!="--prediction")){
        return Err("Unknown timed crossover option".into());
    }
    let input=Path::new(required(opts,"--input")?);
    let v=if scoring {
        let (a,d)=read_issue(Path::new(required(opts,"--prediction")?))?;
        serde_json::to_vec(&evaluate(a,read_json(input)?,&d)?)?
    }else{
        serde_json::to_vec(&issue(read_json(input)?)?)?
    };
    if v.len() as u64>MAX_BYTES{return Err("Timed crossover output exceeds 32 MiB".into());}
    create_file(Path::new(required(opts,"--out")?),&v)
}
