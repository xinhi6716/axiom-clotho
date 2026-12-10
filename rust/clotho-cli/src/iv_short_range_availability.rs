//! Keep event time and the point at which prediction may consume a value separate.
use super::{create_file, iv_shared_lead_tree_score::read_frozen,
    iv_short_range_bridge_command::Query as Bridge, iv_square_transfer_command::valid_id,
    required, Result};
use clotho_core::availability_contract::{
    audit_availability, AvailabilityMode, ClockInstant, EventWindow, InputEvent, InputRole, TargetEvent,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::{BTreeMap,HashMap}, path::Path};

const QUERY:&str="clotho.iv-short-range-available-query.v1";
const ISSUED:&str="clotho.iv-short-range-available-issued.v1";

#[derive(Clone,Copy,Debug,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
enum Mode {Live, Retrospective}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Instant { clock_id:String, time_s:f64 }
impl Instant {
    fn core(&self)->ClockInstant<'_> {ClockInstant{clock_id:&self.clock_id,at:self.time_s}}
}

#[derive(Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Span { id:String, start:Instant, end:Instant }
impl Span {
    fn core(&self)->EventWindow<'_> {EventWindow{
        clock_id:&self.start.clock_id,start:self.start.time_s,end:self.end.time_s}}
}

#[derive(Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt { event:Span, available_at:Option<Instant> }

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema:String,
    mode:Mode,
    shared_clock_qualified:bool,
    issue_at:Instant,
    receipts:Vec<Receipt>,
    targets:Vec<Span>,
    bridge_query:Bridge,
}

fn cover(s:&Span, required:[f64;2])->bool {
    s.start.time_s<=required[0] && required[1]<=s.end.time_s
}

impl Query {
    fn audit(&self)->Result<(&'static str,bool)> {
        let spans=self.receipts.iter().map(|r| &r.event).chain(self.targets.iter());
        for span in spans {
            if !valid_id(&span.start.clock_id) || !valid_id(&span.end.clock_id) || !valid_id(&span.id) {
                return Err("Invalid acquired or held clock/record identifier".into());
            }
            if span.start.clock_id!=span.end.clock_id {return Ok(("mixed_event_clocks",false));}
        }
        let inputs:Vec<_>=self.receipts.iter().map(|r| InputEvent{
            id:&r.event.id,role:InputRole::Required,event:r.event.core(),
            available_at:r.available_at.as_ref().map(Instant::core),
        }).collect();
        let targets:Vec<_>=self.targets.iter().map(|r|TargetEvent{id:&r.id,event:r.core()}).collect();
        let mode=match self.mode { Mode::Live=>AvailabilityMode::Live, Mode::Retrospective=>AvailabilityMode::Retrospective };
        let audit=audit_availability(mode,self.issue_at.core(),&targets,&inputs,self.shared_clock_qualified)?;
        Ok((audit.status().as_str(),audit.selected_indices().len()==inputs.len()))
    }

    fn build(&self)->Result<(Vec<u8>,Option<Vec<u8>>)> {
        if self.schema!=QUERY || !valid_id(&self.issue_at.clock_id) {
            return Err("Expected SHORT availability query and a valid issue clock identifier".into());
        }
        let (input,target)=self.bridge_query.chronology_roster()?;
        let mut receipts=BTreeMap::new();
        let mut target_spans=BTreeMap::new();
        if self.receipts.len()!=input.len() || self.targets.len()!=target.len() || self.receipts.len()>75 {
            return Err("Supply exactly one receipt per acquired input and one span per held role".into());
        }
        for row in &self.receipts {
            if receipts.insert(row.event.id.as_str(),row).is_some() {
                return Err("Duplicate acquired receipt ID".into());
            }
        }
        for span in &self.targets {
            if target_spans.insert(span.id.as_str(),span).is_some() || receipts.contains_key(span.id.as_str()) {
                return Err("Duplicate or reused held ID".into());
            }
        }
        for (id,points) in &input {
            let row=receipts.get(id).ok_or("Missing role-matched acquired receipt")?;
            if row.event.start.clock_id == self.issue_at.clock_id && row.event.start.clock_id == row.event.end.clock_id && !cover(&row.event,*points) {
                return Err("Acquired span does not cover its registered measurement support".into());
            }
        }
        for (id,points) in target {
            let row=target_spans.get(id).ok_or("Missing role-matched held span")?;
            if row.start.clock_id == self.issue_at.clock_id && row.start.clock_id == row.end.clock_id && !cover(row,points) {
                return Err("Held span does not cover its registered measurement support".into());
            }
        }
        let (status,use_bridge)=self.audit()?;
        let mut output=json!({"schema":ISSUED,"case_id":self.bridge_query.case_id,
            "mode":self.mode,"chronology_status":status,
            "scope":"Attested clocks and receipts distinguish the attained event, the registered availability of its result, and issue. Unverified or late required data cannot drive a live forecast. Retrospective replays are not live evidence. This tool does not authenticate clocks, receipts or input values."});
        if !use_bridge {
            // Do not echo or hash unusable measurement values. Two unavailable
            // outcomes with identical chronology must have the same output.
            output["issue_at"]=json!(self.issue_at);
            return Ok((serde_json::to_vec(&output)?,None));
        }
        let (issued,_)=self.bridge_query.build()?;
        output["query"]=serde_json::to_value(self)?;
        output["bridge_issued"]=serde_json::from_slice(&issued)?;
        Ok((serde_json::to_vec(&output)?,Some(issued)))
    }
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k| !matches!(k.as_str(),"--input"|"--out")) {
        return Err("Unknown SHORT availability issue option".into());
    }
    let bytes=read_frozen(Path::new(required(opts,"--input")?))?;
    let q:Query=serde_json::from_slice(&bytes)?;
    let (out,_)=q.build()?;
    create_file(Path::new(required(opts,"--out")?),&out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use crate::{iv_short_range_bridge_command::tests::raw_time_query,iv_short_seventh_joint_command::tests::Temp};

    fn point(t:f64)->Value {json!({"clock_id":"same-clock","time_s":t})}
    fn span(id:&str,start:f64,end:f64)->Value {json!({"id":id,"start":point(start),"end":point(end)})}
    pub(super) fn query()->Value {
        let mut q=raw_time_query();
        // The ordinary v3 test may intentionally place some mathematical times out
        // of event order. Freeze this case with a distinct future held epoch.
        q["bridge"]["raw_time_transport"]["post_time_s"]=json!(8.);
        for atom in q["held_short"]["window"]["atoms"].as_array_mut().unwrap(){atom["time"]=json!(8.);}
        let receipt=|id:&str,t:f64,available:f64| json!({"event":span(id,t,t),"available_at":point(available)});
        let mut rows=vec![];
        let first=q["training_pair"]["pair"]["registration"]["id"].as_str().unwrap();
        rows.push(receipt(first,1.,1.));
        for r in q["references"].as_array().unwrap(){
            let t=r["window"]["atoms"][0]["time"].as_f64().unwrap();
            rows.push(receipt(r["window"]["id"].as_str().unwrap(),t,t));
        }
        for (id,t) in [("l0",0.),("h0",0.),("l1",4.),("h1",4.)] {rows.push(receipt(id,t,t));}
        let targets=[span(q["held_short"]["window"]["id"].as_str().unwrap(),8.,8.),
            span(q["held_size"]["registration"]["id"].as_str().unwrap(),8.,8.)];
        json!({"schema":QUERY,"mode":"live","shared_clock_qualified":true,
            "issue_at":point(7.),"receipts":rows,"targets":targets,"bridge_query":q})
    }
    pub(super) fn issue(t:&Temp,q:&Value,dst:&str)->Result<()> {
        t.write("chronology-query",q);
        run(&t.opts(&[("--input","chronology-query"),("--out",dst)]))
    }
    #[test]
    fn early_event_delivered_late_cannot_alter_live_artifact() {
        let mut q=query();let t=Temp::new();
        issue(&t,&q,"early").unwrap();
        assert_eq!(t.read("early")["chronology_status"],"live_prefix");
        assert!(t.read("early").get("bridge_issued").is_some());
        q["receipts"][10]["available_at"]=point(7.25);
        issue(&t,&q,"late").unwrap();
        let late=t.read("late");
        assert!(late.get("bridge_issued").is_none() && late.get("query").is_none());
        q["bridge_query"]["bridge"]["raw_time_transport"]["reference"]["post_high"]["raw_v"]=json!([0.25,0.25]);
        issue(&t,&q,"different-unavailable").unwrap();
        assert_eq!(std::fs::read(t.0.join("late")).unwrap(),std::fs::read(t.0.join("different-unavailable")).unwrap());
        q["mode"]=json!("retrospective");issue(&t,&q,"replay").unwrap();
        assert_eq!(t.read("replay")["chronology_status"],"retrospective_only");
        assert!(t.read("replay").get("bridge_issued").is_some());
    }
    #[test]
    fn acquired_role_ids_and_actual_aperture_support_cannot_be_relabelled() {
        let t=Temp::new();let mut q=query();
        q["receipts"][0]["event"]["id"]=json!("different-input");
        assert!(issue(&t,&q,"id").is_err());
        let mut q=query();
        q["targets"][0]["start"]=point(8.25);q["targets"][0]["end"]=point(8.25);
        assert!(issue(&t,&q,"target").is_err());
        assert!(!t.0.join("id").exists() && !t.0.join("target").exists());
    }
    #[test]
    fn an_atom_before_issue_cannot_be_hidden_by_the_later_epoch_or_centroid() {
        let t=Temp::new();let mut q=query();
        q["bridge_query"]["held_short"]["window"]["atoms"]=json!([
            {"time":6.75,"current_a":0.5,"weight":1},{"time":8.0,"current_a":0.5,"weight":3}
        ]);
        assert!(issue(&t,&q,"omitted-early-atom").is_err());
        q["targets"][0]["start"]=point(6.75);
        issue(&t,&q,"already-acquiring").unwrap();
        assert_eq!(t.read("already-acquiring")["chronology_status"],"issue_after_target_start");
        assert!(t.read("already-acquiring").get("bridge_issued").is_none());
        let mut q=query();
        q["receipts"][10]["available_at"]=point(3.75);
        assert!(issue(&t,&q,"released-before-close").is_err());
        assert!(!t.0.join("released-before-close").exists());
    }
    #[test]
    fn missing_receipt_mixed_clock_and_past_target_never_authorize_live() {
        let t=Temp::new();
        for (i,name) in ["missing","mixed","past","unqualified"].into_iter().enumerate(){
            let mut q=query();
            match i {0=>q["receipts"][10]["available_at"]=Value::Null,
                1=>q["receipts"][10]["available_at"]["clock_id"]=json!("different-clock"),
                2=>q["issue_at"]=point(9.),
                _=>q["shared_clock_qualified"]=json!(false)}
            issue(&t,&q,name).unwrap();
            let s=t.read(name);
            assert_ne!(s["chronology_status"],"live_prefix");
            assert!(s.get("bridge_issued").is_none());
        }
    }
}
