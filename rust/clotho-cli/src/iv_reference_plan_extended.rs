//! Two explicit finite-aperture designs: unequal pinned endpoints, and a
//! symmetric endpoint bank ranked by delivery deadline. Neither wire
//! conflates a finite average with an instantaneous report.
use super::{create_file,iv_shared_lead_tree_score::read_frozen,iv_square_transfer_command::valid_id,required,Result};
use clotho_core::iv_range_aperture_contrast::{
    ApertureTimeAtom,
    reference::{asymmetric::rank_pinned_reference_apertures,
        design::{ReferenceCandidate,deadline::{DeadlineCandidate,DeadlineClock,rank_reference_by_deadline}}},
};
use serde::{Deserialize,Serialize};
use serde_json::json;
use std::{collections::{BTreeSet,HashMap},path::Path};

const PINNED:&str="clotho.iv-pinned-reference-design-query.v1";
const DEADLINE:&str="clotho.iv-finite-reference-deadline-query.v1";

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Atom {time_s:f64,weight:u32}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Operator {id:String,atoms:Vec<Atom>}
impl Operator {
    fn core(&self)->Vec<ApertureTimeAtom> {self.atoms.iter().map(|a|ApertureTimeAtom{time_s:a.time_s,weight:a.weight}).collect()}
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {operator:Operator,independent_of_targets:bool,symmetric_read_error_v:Option<f64>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema:String,endpoint_times_s:[f64;2],endpoint_zero_v:[f64;2],
    rate_v_per_s:Option<f64>,assumptions_qualified:bool,first:Operator,second:Operator,candidates:Vec<Candidate>,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct TimedCandidate {operator:Candidate,receipt_clock_id:String,receipt_window_s:Option<[f64;2]>,may_drop:bool}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Clock {
    clock_id:String,plan_at_s:f64,deadline_s:f64,prior_available_at_s:Option<f64>,
    qualified_common_clock:bool,ordered_ties:bool,
    external_prior_not_future_measurement:bool,noninformative_delivery:bool,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Timed {
    schema:String,endpoint_times_s:[f64;2],same_endpoint_zero_v:f64,
    rate_v_per_s:Option<f64>,assumptions_qualified:bool,first:Operator,second:Operator,
    candidates:Vec<TimedCandidate>,clock:Clock,
}
fn roster<'a>(a:&'a Operator,b:&'a Operator,cs:impl Iterator<Item=&'a Candidate>)->Result<()> {
    let mut used=BTreeSet::new();
    let ids=[a.id.as_str(),b.id.as_str()].into_iter().chain(cs.map(|c|c.operator.id.as_str()));
    if ids.into_iter().any(|id|!valid_id(id)||!used.insert(id)) {
        return Err("Expected distinct valid target and calibration operator IDs".into());
    }
    Ok(())
}
fn pack<'a>(a:&'a Candidate, atoms:&'a [ApertureTimeAtom])->ReferenceCandidate<'a> {
    ReferenceCandidate{id:&a.operator.id,atoms,symmetric_read_error_v:a.symmetric_read_error_v}
}
pub(super) fn run(cmd:&str,opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out") {return Err("Unknown extended finite reference option".into());}
    let input=read_frozen(Path::new(required(opts,"--input")?))?;
    let out=if cmd=="plan-iv-pinned-reference-aperture" {
        let q:Request=serde_json::from_slice(&input)?;
        if q.schema!=PINNED {return Err("Expected pinned-reference design query".into());}
        roster(&q.first,&q.second,q.candidates.iter())?;
        let atoms=q.candidates.iter().map(|c|c.operator.core()).collect::<Vec<_>>();
        let bank=q.candidates.iter().zip(&atoms).map(|(c,a)|pack(c,a)).collect::<Vec<_>>();
        let plan=rank_pinned_reference_apertures(&q.first.core(),&q.second.core(),q.endpoint_times_s,
            q.endpoint_zero_v,q.rate_v_per_s,q.assumptions_qualified&&q.candidates.iter().all(|c|c.independent_of_targets),&bank)?;
        let rows=plan.candidates().iter().map(|c|json!({"id":c.id(),"worst_width_cf":c.worst_width_cf(),
            "worst_report_range_cf":c.worst_report_range_cf(),"contrast_at_worst_cf":c.contrast_at_worst_cf(),
            "witness_paths_cf":c.witness_paths_cf()})).collect::<Vec<_>>();
        json!({"schema":"clotho.iv-pinned-reference-designed.v1","query":q,"status":plan.status(),
            "winner_id":plan.winner_id(),"tied_best_ids":plan.tied_best_ids(),
            "unconditioned_width_cf":plan.unconditioned_width_cf(),"candidates":rows,
            "scope":"Exact worst width over possible reported finite averages given both pinned endpoints and hard error. A worst report is hypothetical. Unequal endpoints need not have a centered worst report. This conditional design does not establish timing of endpoint evidence."})
    } else {
        let q:Timed=serde_json::from_slice(&input)?;
        if q.schema!=DEADLINE || !valid_id(&q.clock.clock_id)
            || q.candidates.iter().any(|c|!valid_id(&c.receipt_clock_id)) {
            return Err("Expected timed-reference design query and valid clock IDs".into());
        }
        roster(&q.first,&q.second,q.candidates.iter().map(|c|&c.operator))?;
        let atoms=q.candidates.iter().map(|c|c.operator.operator.core()).collect::<Vec<_>>();
        let bank=q.candidates.iter().zip(&atoms).map(|(c,a)|DeadlineCandidate{
            reference:pack(&c.operator,a),receipt_clock_id:&c.receipt_clock_id,
            receipt_window_s:c.receipt_window_s,may_drop:c.may_drop,
        }).collect::<Vec<_>>();
        let clock=DeadlineClock {clock_id:&q.clock.clock_id,plan_at_s:q.clock.plan_at_s,deadline_s:q.clock.deadline_s,
            prior_available_at_s:q.clock.prior_available_at_s,qualified_common_clock:q.clock.qualified_common_clock,
            ordered_ties:q.clock.ordered_ties};
        let qualified=q.assumptions_qualified&&q.clock.external_prior_not_future_measurement
            &&q.clock.noninformative_delivery&&q.candidates.iter().all(|c|c.operator.independent_of_targets);
        let plan=rank_reference_by_deadline(&q.first.core(),&q.second.core(),q.endpoint_times_s,q.same_endpoint_zero_v,
            q.rate_v_per_s,qualified,&clock,&bank)?;
        let rows=plan.candidates().iter().map(|c|json!({"id":c.id(),"arrival_status":c.arrival_status(),
            "on_time_width_cf":c.on_time_width_cf(),"deadline_worst_width_cf":c.worst_width_cf(),
            "no_arrival_width_cf":c.no_arrival_width_cf()})).collect::<Vec<_>>();
        json!({"schema":"clotho.iv-finite-reference-deadline-designed.v1","query":q,"status":plan.status(),
            "winner_id":plan.winner_id(),"tied_best_ids":plan.tied_best_ids(),
            "on_time_only_winner_id":plan.on_time_only_winner_id(),"prior_width_cf":plan.prior_width_cf(),"candidates":rows,
            "scope":"Conditional finite-aperture design, not an actual as-of issue record. Both endpoint constraints must be independently known by planning; a future measured endpoint is not eligible. On possible non-informative missing delivery the original support applies. Clock, latency and delivery are externally attested."})
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&out)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    use serde_json::Value;
    fn op(id:&str,times:&[f64])->Value {
        json!({"id":id,"atoms":times.iter().map(|t|json!({"time_s":t,"weight":1})).collect::<Vec<_>>()})
    }
    fn cand(id:&str,times:&[f64],e:f64)->Value {
        json!({"operator":op(id,times),"independent_of_targets":true,"symmetric_read_error_v":e})
    }
    #[test]
    fn unequal_endpoint_geometry_uses_actual_worst_section() {
        let t=Temp::new();
        t.write("q",&json!({"schema":PINNED,"endpoint_times_s":[0.,3.],"endpoint_zero_v":[0.,1.],
            "rate_v_per_s":1.,"assumptions_qualified":true,"first":op("target",&[1.]),"second":op("start",&[0.]),
            "candidates":[cand("A",&[2.],0.),cand("B",&[1.],0.75)]}));
        run("plan-iv-pinned-reference-aperture",&t.opts(&[("--input","q"),("--out","r")])).unwrap();
        let out=t.read("r");assert_eq!(out["winner_id"],"B");
        assert_eq!(out["candidates"][0]["worst_width_cf"],json!([false,["10"]]));
        assert_eq!(out["candidates"][1]["worst_width_cf"],json!([false,["1","10"]]));
    }
    #[test]
    fn finite_plan_never_calls_either_unknown_delivery_a_guaranteed_gain() {
        let t=Temp::new();let q=json!({"schema":DEADLINE,"endpoint_times_s":[0.,4.],"same_endpoint_zero_v":0.,
            "rate_v_per_s":1.,"assumptions_qualified":true,"first":op("later",&[3.]),"second":op("end",&[4.]),
            "candidates":[{"operator":cand("A",&[1.],0.),"receipt_clock_id":"clock","receipt_window_s":[1.,2.5],"may_drop":true},
                {"operator":cand("B",&[1.,2.],0.),"receipt_clock_id":"clock","receipt_window_s":null,"may_drop":false}],
            "clock":{"clock_id":"clock","plan_at_s":0.5,"deadline_s":3.,"prior_available_at_s":0.,
                "qualified_common_clock":true,"ordered_ties":true,"external_prior_not_future_measurement":true,"noninformative_delivery":true}});
        t.write("q",&q);run("plan-iv-finite-reference-by-deadline",&t.opts(&[("--input","q"),("--out","r")])).unwrap();
        let out=t.read("r");assert!(out["winner_id"].is_null());
        for c in out["candidates"].as_array().unwrap(){assert_eq!(c["no_arrival_width_cf"],out["prior_width_cf"]);}
    }
}
