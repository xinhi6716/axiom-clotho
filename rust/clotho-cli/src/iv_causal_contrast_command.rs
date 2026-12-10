//! A cold signed contrast from an admitted prefix, then delayed joint scoring.
//! The original issue is never replaced by a narrower hindsight result.
use super::{create_file,iv_joint_lead_plan::Plane,iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id,iv_swapped_reference_command::BridgePacket,required,Result};
use clotho_core::{
    availability_contract::{audit_availability, AvailabilityMode, ClockInstant, EventWindow, InputEvent, InputRole, TargetEvent},
    iv_bridge_time_transfer::TimeAnchor,
    iv_causal_last_anchor::{condition_last_anchor,CausalContrastTerm,CausalPathForecast,CausalPathWitness},
};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::{BTreeMap,HashMap},path::Path};

const QUERY:&str="clotho.iv-causal-contrast-query.v1";
const ISSUED:&str="clotho.iv-causal-contrast-issued.v1";
const OBSERVED:&str="clotho.iv-causal-contrast-observed.v1";
const SCORED:&str="clotho.iv-causal-contrast-scored.v1";

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema:String,case_id:String,plane:Plane,clock_id:String,clock_qualified:bool,ordered_ties:bool,
    issue_at_s:f64,rate_v_per_s:Option<f64>,rate_qualified:bool,
    calibration_times_s:[f64;2],reference:BridgePacket,anchors:Vec<Anchor>,
    receipts:Vec<Receipt>,future:Vec<Term>,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Anchor {id:String,time_s:f64,zero_v:[f64;2]}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Receipt {id:String,start_s:f64,close_s:f64,available_at_s:Option<f64>,available_clock_id:String}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Term {id:String,time_s:f64,weight:f64}

fn witness(w:CausalPathWitness)->Value {
    json!({"original_raw_cf":w.raw_cf(),"clock_path_cf":w.path_cf()})
}

impl Request {
    fn build(&self)->Result<(Vec<u8>,Option<CausalPathForecast>)> {
        self.plane.check()?;
        if self.schema!=QUERY || !valid_id(&self.case_id) || !valid_id(&self.clock_id) ||
            self.anchors.len()>64 || self.future.is_empty() || self.future.len()>256 ||
            self.future.iter().any(|t|!valid_id(&t.id)||!t.time_s.is_finite()||!t.weight.is_finite()) ||
            self.receipts.len()!=self.anchors.len()+4 || !self.issue_at_s.is_finite() ||
            self.calibration_times_s.iter().any(|t|!t.is_finite()) {
            return Err("Expected causal contrast schema, qualified role IDs, 1..256 terms and complete point-calibration receipts".into());
        }
        let ids=self.reference.record_ids();
        let mut seen=BTreeMap::new();
        for (id,time) in ids.into_iter().zip([self.calibration_times_s[0],self.calibration_times_s[0],self.calibration_times_s[1],self.calibration_times_s[1]])
             .chain(self.anchors.iter().map(|a|(a.id.as_str(),a.time_s))) {
            if !valid_id(id) || matches!(id,x if x==self.reference.id||x==self.reference.pre_epoch_id||x==self.reference.post_epoch_id)
                || !time.is_finite() || seen.insert(id,time).is_some() {
                return Err("Point records must have disjoint IDs and finite times".into());
            }
        }
        let clock=|at|ClockInstant{clock_id:&self.clock_id,at};
        let mut inputs=Vec::with_capacity(self.receipts.len());
        for a in &self.receipts {
            let t=*seen.get(a.id.as_str()).ok_or("Receipt does not match a required calibration role")?;
            if !(a.start_s<=t&&t<=a.close_s) || !valid_id(&a.available_clock_id) {
                return Err("Receipt must cover its registered physical event on the qualified clock".into());
            }
            inputs.push(InputEvent{id:&a.id,role:InputRole::Required,
                event:EventWindow{clock_id:&self.clock_id,start:a.start_s,end:a.close_s},
                available_at:a.available_at_s.map(|at|ClockInstant{clock_id:&a.available_clock_id,at})});
        }
        let targets=self.future.iter().map(|a|TargetEvent{id:&a.id,event:EventWindow{
            clock_id:&self.clock_id,start:a.time_s,end:a.time_s}}).collect::<Vec<_>>();
        let unresolved=!self.ordered_ties && (self.future.iter().any(|a|a.time_s==self.issue_at_s)
            ||self.receipts.iter().any(|a|a.available_clock_id==self.clock_id&&a.available_at_s.map_or(false,|t|t==a.close_s||t==self.issue_at_s)));
        let audit=audit_availability(AvailabilityMode::Live,clock(self.issue_at_s),&targets,&inputs,self.clock_qualified&&!unresolved)?;
        if !audit.is_live() {
            let hold=json!({"schema":ISSUED,"case_id":self.case_id,"status":audit.status().as_str(),"issue_at_s":self.issue_at_s});
            return Ok((serde_json::to_vec(&hold)?,None));
        }
        let raw=self.reference.calibrate()?;
        let anchors=self.anchors.iter().map(|a|TimeAnchor {time:a.time_s,zero_v:a.zero_v}).collect::<Vec<_>>();
        let prior=condition_last_anchor(&raw,self.calibration_times_s,&anchors,self.rate_v_per_s,self.rate_qualified)?;
        let f=prior.forecast_path(&self.future.iter().map(|a|CausalContrastTerm{time:a.time_s,weight:a.weight}).collect::<Vec<_>>())?;
        let out=json!({"schema":ISSUED,"query":self,"status":f.status(),"cold_contrast_band_cf":f.contrast_band_cf(),
            "cold_witnesses":f.extreme_witnesses().map(|v|v.map(witness)),
            "scope":"Signed contrast of registered point offsets on one trajectory, based only on a qualified available four-read prefix. Explicit clocks and receipts are external claims. The delayed data is not part of this immutable issue."});
        Ok((serde_json::to_vec(&out)?,Some(f)))
    }
}

#[derive(Deserialize)]
struct Frozen {query:Request}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    schema:String,case_id:String,plane:Plane,clock_id:String,prediction_sha256:String,
    point_bands:Vec<Held>,contrast_band:Option<[f64;2]>,still_qualified:bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {id:String,time_s:f64,band_v:Option<[f64;2]>}

fn score(raw:&[u8],obs:&[u8])->Result<Vec<u8>> {
    let q:Frozen=serde_json::from_slice(raw)?;
    let h:Observed=serde_json::from_slice(obs)?;
    let check=format!("{:x}",Sha256::digest(raw));
    if h.schema!=OBSERVED || h.case_id!=q.query.case_id || h.plane!=q.query.plane ||
        h.clock_id!=q.query.clock_id || h.prediction_sha256!=check || h.point_bands.len()!=q.query.future.len()
        || h.point_bands.iter().zip(&q.query.future).any(|(a,b)|a.id!=b.id||a.time_s.to_bits()!=b.time_s.to_bits()) {
        return Err("Delayed evidence must bind the canonical issued bytes and all registered point roles, clock and case".into());
    }
    let (b,p)=q.query.build()?;
    if b!=raw {return Err("Expected original cold contrast issue artifact".into());}
    let f=p.ok_or("Cannot score an unavailable chronology prefix")?;
    let valid=|b:[f64;2]|b[0].is_finite()&&b[1].is_finite()&&b[0]<=b[1];
    if h.contrast_band.map_or(false,|x|!valid(x)) || h.point_bands.iter().any(|b|b.band_v.map_or(false,|x|!valid(x))) {
        return Err("Expected finite ordered independent hard bands".into());
    }
    let out=if !h.still_qualified {
        json!({"status":"acquisition_unqualified","conditioned_contrast_cf":null,"joint_witness":null})
    } else {
        let d=f.condition_on_bands(&h.point_bands.iter().map(|a|a.band_v).collect::<Vec<_>>())?;
        let fit=match h.contrast_band {Some(x)=>d.witness_for_contrast_cf(x)?.map(|(contrast,w)|
            json!({"simultaneous_contrast_cf":contrast,"original_witness":witness(w)})),None=>None};
        json!({"status":d.status(),"conditioned_contrast_cf":d.contrast_band_cf(),
            "conditioned_witnesses":d.extreme_witnesses().map(|v|v.map(witness)),
            "held_contrast_compatible":h.contrast_band.map(|_|fit.is_some()),"joint_witness":fit})
    };
    let r=json!({"schema":SCORED,"case_id":q.query.case_id,"prediction_sha256":check,
        "cold_contrast_cf":f.contrast_band_cf(),"result":out,
        "scope":"Delayed joint fit only, not a revised live prediction. Every endpoint and optional held contrast uses one satisfying path and the original raw prefix."});
    Ok(serde_json::to_vec(&r)?)
}

pub(super) fn run(cmd:&str,opts:&HashMap<String,String>)->Result<()> {
    let scoring=cmd=="score-iv-causal-contrast";
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&(k!="--prediction"||!scoring)) {
        return Err("Unknown causal contrast option".into());
    }
    let b=read_frozen(Path::new(required(opts,"--input")?))?;
    let result=if scoring {score(&read_frozen(Path::new(required(opts,"--prediction")?))?,&b)?}
        else {serde_json::from_slice::<Request>(&b)?.build()?.0};
    create_file(Path::new(required(opts,"--out")?),&result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    fn query()->Value {
        let raw=|id:&str,operator:&str|json!({"id":id,"operator_id":operator,"raw_v":[0.,0.]});
        let receipt=|id:&str|json!({"id":id,"start_s":0.,"close_s":0.,"available_at_s":0.125,"available_clock_id":"t"});
        json!({"schema":QUERY,"case_id":"causal","plane":{"cohort_id":"synthetic","plane_id":"sense","branch_id":"branch","state_id":"fixed"},
            "clock_id":"t","clock_qualified":true,"ordered_ties":false,"issue_at_s":0.5,"rate_v_per_s":1.,"rate_qualified":true,
            "calibration_times_s":[0.,0.],"anchors":[],
            "reference":{"id":"ref","pre_epoch_id":"epoch1","post_epoch_id":"epoch2","qualified":true,
                "matched_operators_qualified":true,"independent_bounds_qualified":true,"independent_of_held_qualified":true,
                "pre_low":raw("low1","A"),"pre_high":raw("high1","B"),"post_low":raw("low2","B"),"post_high":raw("high2","A"),
                "pre_shape_v":[0.,0.],"baseline_drift_v":[0.,0.],"shape_drift_v":[0.,0.],
                "pre_zero_v":[0.,0.],"post_zero_v":[0.,0.]},
            "receipts":[receipt("low1"),receipt("high1"),receipt("low2"),receipt("high2")],
            "future":[{"id":"one","time_s":1.,"weight":1.},{"id":"two","time_s":2.,"weight":-2.},{"id":"three","time_s":3.,"weight":1.}]})
    }
    #[test]
    fn independently_plausible_future_read_and_contrast_are_not_jointly_plausible() {
        let t=Temp::new();let q=query();t.write("q",&q);
        run("predict-iv-causal-contrast",&t.opts(&[("--input","q"),("--out","issued")])).unwrap();
        let p=t.read("issued");assert_eq!(p["cold_contrast_band_cf"],json!([[true,["10"]],[false,["10"]]]));
        let raw=std::fs::read(t.0.join("issued")).unwrap();
        let mut h=json!({"schema":OBSERVED,"case_id":"causal","clock_id":"t","plane":q["plane"],"still_qualified":true,
            "prediction_sha256":format!("{:x}",Sha256::digest(&raw)),"contrast_band":[2.,2.],
            "point_bands":[{"id":"one","time_s":1.,"band_v":null},
                {"id":"two","time_s":2.,"band_v":[2.,2.]},{"id":"three","time_s":3.,"band_v":null}]});
        let r:Value=serde_json::from_slice(&score(&raw,&serde_json::to_vec(&h).unwrap()).unwrap()).unwrap();
        assert_eq!(r["result"]["conditioned_contrast_cf"],json!([[true,["10"]],[false,["0"]]]));
        assert_eq!(r["result"]["held_contrast_compatible"],false);
        h["contrast_band"]=json!([-1.,-1.]);
        let r:Value=serde_json::from_slice(&score(&raw,&serde_json::to_vec(&h).unwrap()).unwrap()).unwrap();
        assert_eq!(r["result"]["held_contrast_compatible"],true);
        assert_eq!(r["result"]["joint_witness"]["original_witness"]["original_raw_cf"].as_array().unwrap().len(),10);
        h["point_bands"].as_array_mut().unwrap().swap(0,1);
        assert!(score(&raw,&serde_json::to_vec(&h).unwrap()).is_err());
        assert_eq!(std::fs::read(t.0.join("issued")).unwrap(),raw);
    }
    #[test]
    fn late_reference_value_never_drives_cold_path() {
        let t=Temp::new();let mut q=query();q["receipts"][0]["available_at_s"]=json!(0.75);
        let opts=|out|t.opts(&[("--input","q"),("--out",out)]);
        t.write("q",&q);run("predict-iv-causal-contrast",&opts("a")).unwrap();
        q["reference"]["pre_low"]["raw_v"]=json!([123.,124.]);t.write("q",&q);
        run("predict-iv-causal-contrast",&opts("b")).unwrap();
        let a=t.read("a");assert_eq!(a,t.read("b"));
        assert!(a.get("query").is_none()&&a.get("cold_contrast_band_cf").is_none());
    }
}
