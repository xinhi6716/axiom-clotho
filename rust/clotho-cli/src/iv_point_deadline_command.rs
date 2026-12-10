//! Label-free point control plan and issue-as-of-deadline using one frozen read.
use super::{create_file, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, Result};
use clotho_core::iv_point_deadline::{plan_point_by_deadline, PlannedPoint, PointDeadline, PointDeadlinePlan, ReceivedPoint};
use serde::{Deserialize,Serialize};
use serde_json::json;
use sha2::{Digest,Sha256};
use std::{collections::{BTreeSet,HashMap},path::Path};

const QUERY:&str="clotho.iv-point-deadline-query.v1";
const PLAN:&str="clotho.iv-point-deadline-plan.v1";
const RECEIPT:&str="clotho.iv-point-deadline-receipt.v1";
const ISSUED:&str="clotho.iv-point-deadline-issued.v1";

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema:String,case_id:String,clock_id:String,clock_qualified:bool,ordered_ties:bool,
    plan_at_s:f64,issue_at_s:f64,target_id:String,target_s:f64,rate_v_per_s:Option<f64>,
    drift_qualified:bool,noninformative_delivery:bool,anchor:Anchor,candidates:Vec<Candidate>,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Anchor {id:String,time_s:f64,available_at_s:Option<f64>,zero_v:[f64;2]}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Candidate {id:String,time_s:f64,error_v:f64,latest_receipt_s:Option<f64>,may_drop:bool,receipt_clock_id:String}

impl Request {
    fn build(&self)->Result<(Vec<u8>,PointDeadlinePlan)> {
        let mut seen=BTreeSet::new();
        let ids=[self.anchor.id.as_str(),self.target_id.as_str()].into_iter()
            .chain(self.candidates.iter().map(|c|c.id.as_str()));
        if self.schema!=QUERY || !valid_id(&self.case_id) || !valid_id(&self.clock_id)
            || ids.into_iter().any(|id|!valid_id(id)||!seen.insert(id))
            || self.candidates.iter().any(|c|!valid_id(&c.receipt_clock_id)) {
            return Err("Expected forward point query with valid distinct physical identities and named clocks".into());
        }
        let bank=self.candidates.iter().map(|a|PlannedPoint {
            id:&a.id,time:a.time_s,error:a.error_v,latest_receipt:a.latest_receipt_s,
            same_clock:a.receipt_clock_id==self.clock_id,may_drop:a.may_drop,
        }).collect::<Vec<_>>();
        let model=PointDeadline {plan_at:self.plan_at_s,issue_at:self.issue_at_s,target_at:self.target_s,
            clock_qualified:self.clock_qualified,ordered_ties:self.ordered_ties,drift_qualified:self.drift_qualified,
            noninformative_delivery:self.noninformative_delivery,rate:self.rate_v_per_s,anchor_time:self.anchor.time_s,
            anchor_available_at:self.anchor.available_at_s,anchor_zero:self.anchor.zero_v};
        let plan=plan_point_by_deadline(model,&bank)?;
        let rows:Vec<_>=plan.candidates().iter().map(|c|json!({
            "id":c.id(),"arrival_status":c.arrival_status(),"on_time_width_cf":c.on_time_width_cf(),
            "deadline_worst_width_cf":c.robust_width_cf(),
        })).collect();
        let out=json!({"schema":PLAN,"query":self,"status":plan.status(),"winner_id":plan.winner_id(),
            "tied_best_ids":plan.tied_best_ids(),"on_time_only_winner_id":plan.on_time_only_winner_id(),
            "unchanged_prior_cf":plan.prior_cf(),"unchanged_prior_width_cf":plan.prior_width_cf(),
            "candidates":rows,
            "scope":"One already-visible anchor, one future target and at most one chosen independent point. Arrival/drop models are external qualifications, not inferred from timestamps. With noninformative delivery, the no-arrival branch is the whole prior. Conditional-on-receipt widths are not deadline guarantees."});
        Ok((serde_json::to_vec(&out)?,plan))
    }
}

#[derive(Deserialize)]
struct Frozen {query:Request}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IssueRequest {
    schema:String,case_id:String,plan_sha256:String,receipt:Option<Receipt>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    id:String,event_clock_id:String,event_at_s:f64,
    available_clock_id:String,available_at_s:Option<f64>,report_v:f64,
}

fn issue(plan:&[u8], payload:&[u8])->Result<Vec<u8>> {
    let f:Frozen=serde_json::from_slice(plan)?;
    let q:IssueRequest=serde_json::from_slice(payload)?;
    let sha=format!("{:x}",Sha256::digest(plan));
    if q.schema!=RECEIPT || q.case_id!=f.query.case_id || q.plan_sha256!=sha {
        return Err("Receipt does not bind the case and exact frozen plan".into());
    }
    let (b,p)=f.query.build()?;
    if b!=plan {return Err("Expected canonical point plan rather than altered ranking or target".into());}
    if q.receipt.as_ref().map_or(false,|x|x.event_clock_id!=f.query.clock_id || !valid_id(&x.available_clock_id)) {
        return Err("Wrong registered event clock or invalid receipt clock".into());
    }
    let read=q.receipt.as_ref().map(|a|ReceivedPoint{id:&a.id,event_at:a.event_at_s,
        available_at:a.available_at_s,same_clock:a.available_clock_id==f.query.clock_id,report:a.report_v});
    let result=p.issue(read)?;
    // No unqualified outcome or digest of the receipt payload may enter a
    // deadline issue. All equally unavailable reports yield identical bytes.
    let r=json!({"schema":ISSUED,"case_id":q.case_id,"plan_sha256":sha,
        "selected_id":p.winner_id(),"issue_at_s":f.query.issue_at_s,"target_id":f.query.target_id,
        "target_s":f.query.target_s,"status":result.status(),"target_support_cf":result.support_cf(),
        "scope":"As-of support under the declared receipt and clock, not proof a message was seen in a real system. A late/missing result never causes a retrospective narrowing of the as-of artifact."});
    Ok(serde_json::to_vec(&r)?)
}
pub(super) fn run(cmd:&str,opts:&HashMap<String,String>)->Result<()> {
    let issuing=cmd=="issue-iv-point-by-deadline";
    if opts.keys().any(|k| k!="--input" && k!="--out" && (k!="--prediction" || !issuing)) {
        return Err("Unknown point deadline option".into());
    }
    let input=read_frozen(Path::new(required(opts,"--input")?))?;
    let bytes=if issuing {issue(&read_frozen(Path::new(required(opts,"--prediction")?))?,&input)?}
        else {serde_json::from_slice::<Request>(&input)?.build()?.0};
    create_file(Path::new(required(opts,"--out")?),&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    use serde_json::Value;
    fn query()->Value {
        json!({"schema":QUERY,"case_id":"case","clock_id":"calibrated","clock_qualified":true,"ordered_ties":true,
            "plan_at_s":0.,"issue_at_s":3.,"target_id":"later","target_s":4.,"rate_v_per_s":1.,
            "drift_qualified":true,"noninformative_delivery":true,
            "anchor":{"id":"known","time_s":0.,"available_at_s":0.,"zero_v":[0.,0.]},
            "candidates":[{"id":"A","time_s":1.,"error_v":0.,"latest_receipt_s":2.,"may_drop":false,"receipt_clock_id":"calibrated"},
                {"id":"B","time_s":2.,"error_v":0.,"latest_receipt_s":3.5,"may_drop":false,"receipt_clock_id":"calibrated"}]})
    }
    fn read(plan:&[u8],report:f64,release:f64)->Value {
        json!({"schema":RECEIPT,"case_id":"case","plan_sha256":format!("{:x}",Sha256::digest(plan)),
            "receipt":{"id":"A","event_clock_id":"calibrated","event_at_s":1.,"available_clock_id":"calibrated",
                "available_at_s":release,"report_v":report}})
    }
    #[test]
    fn outcome_of_late_best_on_time_cannot_change_the_frozen_live_decision() {
        let t=Temp::new();t.write("q",&query());
        run("plan-iv-point-by-deadline",&t.opts(&[("--input","q"),("--out","plan")])).unwrap();
        let p=t.read("plan");assert_eq!(p["winner_id"],"A");assert_eq!(p["on_time_only_winner_id"],"B");
        let bytes=std::fs::read(t.0.join("plan")).unwrap();
        let late1=issue(&bytes,&serde_json::to_vec(&read(&bytes,0.,3.25)).unwrap()).unwrap();
        let late2=issue(&bytes,&serde_json::to_vec(&read(&bytes,100.,3.25)).unwrap()).unwrap();
        assert_eq!(late1,late2);
        let l:Value=serde_json::from_slice(&late1).unwrap();
        assert_eq!(l["target_support_cf"],p["unchanged_prior_cf"]);
        let mut r=read(&bytes,1.,2.);
        t.write("r",&r);run("issue-iv-point-by-deadline",&t.opts(&[("--input","r"),("--prediction","plan"),("--out","issued")])).unwrap();
        assert_eq!(t.read("issued")["status"],"conditioned_by_issue");
        r["receipt"]["id"]=json!("B");t.write("r",&r);
        assert!(run("issue-iv-point-by-deadline",&t.opts(&[("--input","r"),("--prediction","plan"),("--out","wrong")])).is_err());
        assert!(!t.0.join("wrong").exists());
    }
    #[test]
    fn plan_has_no_measured_candidate_voltage_and_rejects_rehashed_tampering() {
        let t=Temp::new();let mut q=query();q["candidates"][0]["report_v"]=json!(1.);
        t.write("q",&q);assert!(run("plan-iv-point-by-deadline",&t.opts(&[("--input","q"),("--out","wrong")])).is_err());
        let (b,_)=serde_json::from_value::<Request>(query()).unwrap().build().unwrap();
        let mut p:Value=serde_json::from_slice(&b).unwrap();p["winner_id"]=json!("B");
        let altered=serde_json::to_vec(&p).unwrap();
        assert!(issue(&altered,&serde_json::to_vec(&read(&altered,0.,2.)).unwrap()).is_err());
    }
}
