//! Freeze the two held observations with explicit epochs and shared range offsets.
use super::{
    create_file, iv_joint_lead_plan::Plane, iv_shared_lead_tree_score::read_frozen,
    iv_short_seventh_joint_command::{Model, RawPair, Size, Window},
    iv_swapped_reference_command::BridgePacket, iv_square_transfer_command::valid_id, required, Result,
};
use clotho_core::{
    iv_bridge_time_transfer::{issue_time_transfer, TimeAnchor},
    iv_joint_raw_time_bridge::issue_joint_raw_time_bridge,
    iv_short_clock_moments::range_bridge::{
        issue_with_raw_time_bridge, issue_with_time_transfer, RangeBridge, RangeForecast, RangePair, RangeRead, RangeSize, RangeWindow,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-short-range-bridge-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-short-range-bridge-issued.v1";
const TIME_QUERY: &str = "clotho.iv-short-range-bridge-query.v2";
pub(super) const TIME_ISSUED: &str = "clotho.iv-short-range-bridge-issued.v2";
const RAW_TIME_QUERY: &str = "clotho.iv-short-range-bridge-query.v3";
pub(super) const RAW_TIME_ISSUED: &str = "clotho.iv-short-range-bridge-issued.v3";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    pub(super) case_id: String,
    pub(super) plane: Plane,
    model: Model,
    training_pair: TrainingPair,
    references: Vec<Reference>,
    pub(super) held_size: HeldSize,
    pub(super) held_short: HeldShort,
    bridge: Bridge,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingPair { pair: RawPair, range: [f64;2] }

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference { window: Window, range: f64, raw_v: f64 }

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct HeldSize { registration: Size, range: [f64;2] }

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct HeldShort { window: Window, range: f64 }

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Bridge {
    id: String,
    pre_zero_v: [f64;2],
    post_zero_v: [f64;2],
    post_minus_pre_v: [f64;2],
    qualified: bool,
    require_nonnegative_metal_linear: bool,
    #[serde(default, skip_serializing_if="Option::is_none", deserialize_with="present")]
    time_transport: Option<TimeTransportRequest>,
    #[serde(default, skip_serializing_if="Option::is_none", deserialize_with="present")]
    raw_time_transport: Option<RawTimeTransportRequest>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TimeTransportRequest {
    rate_v_per_s: Option<f64>,
    rate_qualified: bool,
    pre_time_s: f64,
    post_time_s: f64,
    anchors: Vec<Anchor>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTimeTransportRequest {
    rate_v_per_s: Option<f64>,
    rate_qualified: bool,
    calibration_times_s: [f64;2],
    pre_time_s: f64,
    post_time_s: f64,
    anchors: Vec<Anchor>,
    reference: BridgePacket,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Anchor { id: String, time_s: f64, zero_v: [f64;2] }

// An optional *field*, not an explicit null. Keep the v1 wire strict.
pub(super) fn present<'de,D:serde::Deserializer<'de>,T:Deserialize<'de>>(d:D)
    ->std::result::Result<Option<T>,D::Error> {
    T::deserialize(d).map(Some)
}

impl HeldSize {
    pub(super) fn same_as(&self,other:&Self)->bool {
        self.registration.same_as(&other.registration)
            && self.range.map(f64::to_bits)==other.range.map(f64::to_bits)
    }
}
impl HeldShort {
    pub(super) fn same_as(&self,other:&Self)->bool {
        self.window.same_as(&other.window) && self.range.to_bits()==other.range.to_bits()
    }
}

impl Query {
    pub(super) fn bridge_id(&self)->&str { &self.bridge.id }

    pub(super) fn time_epochs(&self)->Option<[f64;2]> {
        self.bridge.time_transport.as_ref().map(|t|[t.pre_time_s,t.post_time_s])
            .or_else(||self.bridge.raw_time_transport.as_ref().map(|t|[t.pre_time_s,t.post_time_s]))
    }

    pub(super) fn raw_reference_id(&self)->Option<&str> {
        self.bridge.raw_time_transport.as_ref().map(|t|t.reference.id.as_str())
    }

    // Each chronology role must cover its actual registered point or atom support.
    // Training and held size have no time atoms; their epoch points are necessary,
    // not a substitute for the separately attested attained aperture.
    pub(super) fn chronology_roster(&self) -> Result<(Vec<(&str,[f64;2])>,[(&str,[f64;2]);2])> {
        let t=self.bridge.raw_time_transport.as_ref().ok_or("Expected v3 raw bridge")?;
        if self.schema!=RAW_TIME_QUERY || self.bridge.time_transport.is_some() {
            return Err("Expected only the v3 raw bridge query".into());
        }
        let mut inputs=vec![(self.training_pair.pair.id(),[t.pre_time_s;2])];
        for r in &self.references {
            let [lo,hi]=r.window.support_times().ok_or("Missing finite registered SHORT atoms")?;
            inputs.push((r.window.id(),[lo,hi]));
        }
        for (i,id) in t.reference.record_ids().into_iter().enumerate() {
            inputs.push((id,[t.calibration_times_s[i/2];2]));
        }
        inputs.extend(t.anchors.iter().map(|a|(a.id.as_str(),[a.time_s;2])));
        let [lo,hi]=self.held_short.window.support_times().ok_or("Missing finite held SHORT atoms")?;
        Ok((inputs,[(self.held_size.registration.id(),[t.post_time_s;2]),
            (self.held_short.window.id(),[lo.min(t.post_time_s),hi.max(t.post_time_s)])]))
    }

    pub(super) fn build(&self)->Result<(Vec<u8>,RangeForecast)> {
        self.plane.check()?;
        let b=&self.bridge;
        let (query_schema,issued_schema)=match (&b.time_transport,&b.raw_time_transport) {
            (None,None)=>(QUERY,ISSUED),
            (Some(_),None)=>(TIME_QUERY,TIME_ISSUED),
            (None,Some(_))=>(RAW_TIME_QUERY,RAW_TIME_ISSUED),
            (Some(_),Some(_))=>return Err("Select exactly one time-bridge mode".into()),
        };
        if self.schema!=query_schema || !valid_id(&self.case_id) || !valid_id(&b.id)
            || [self.training_pair.pair.id(), self.held_size.registration.id(), self.held_short.window.id()]
                .into_iter().any(|x| x==b.id.as_str())
            || self.references.iter().any(|r| r.window.id()==b.id)
        {
            return Err("Need valid case and independent bridge ID for range-bridge query".into());
        }
        let training=RangePair{pair:self.training_pair.pair.to_core(),range:self.training_pair.range};
        let references:Vec<_>=self.references.iter().map(|s|RangeRead{
            window:s.window.to_core(),range:s.range,raw_v:s.raw_v}).collect();
        let size=RangeSize{registration:self.held_size.registration.to_core(),range:self.held_size.range};
        let short=RangeWindow{window:self.held_short.window.to_core(),range:self.held_short.range};
        let bridge=RangeBridge{pre_zero_v:b.pre_zero_v,post_zero_v:b.post_zero_v,
            post_minus_pre_v:b.post_minus_pre_v,qualified:b.qualified,
            require_nonnegative_metal_linear:b.require_nonnegative_metal_linear};
        let validate_independent=|ids_in:&[&str]| -> Result<()> {
            let mut seen=std::collections::BTreeSet::new();
            for &id in ids_in {
                if !valid_id(id) || !seen.insert(id)
                    || [self.case_id.as_str(),b.id.as_str(),self.training_pair.pair.id(),
                        self.held_size.registration.id(),self.held_short.window.id()].contains(&id)
                    || self.references.iter().any(|r|r.window.id()==id)
                {
                    return Err("Need distinct independent calibration IDs, not training or held observations".into());
                }
            }
            Ok(())
        };
        let anchors_to_core=|rows:&[Anchor]|rows.iter().map(|a|
            TimeAnchor{time:a.time_s,zero_v:a.zero_v}).collect::<Vec<_>>();
        let (p, temporal,raw_temporal)=if let Some(t)=&b.raw_time_transport {
            let ids=t.anchors.iter().map(|a|a.id.as_str())
                .chain([t.reference.id.as_str(),t.reference.pre_epoch_id.as_str(),t.reference.post_epoch_id.as_str()])
                .chain(t.reference.record_ids()).collect::<Vec<_>>();
            validate_independent(&ids)?;
            let raw=t.reference.calibrate()?;
            let joint=issue_joint_raw_time_bridge(&raw,t.calibration_times_s,[t.pre_time_s,t.post_time_s],
                &anchors_to_core(&t.anchors),t.rate_v_per_s,t.rate_qualified)?;
            let summary=json!({"status":joint.status(),"vertices_cf":joint.vertices_cf(),"bands_cf":joint.bands_cf(),
                "band_order":["pre_zero_v","post_zero_v","post_minus_pre_v","post_plus_pre_v"]});
            let forecast=issue_with_raw_time_bridge(&training,&references,&size,&short,self.model.to_core(),bridge,joint)?;
            (forecast,None,Some(summary))
        } else if let Some(t)=&b.time_transport {
            validate_independent(&t.anchors.iter().map(|a|a.id.as_str()).collect::<Vec<_>>())?;
            let clock=issue_time_transfer(&anchors_to_core(&t.anchors),[t.pre_time_s,t.post_time_s],t.rate_v_per_s,t.rate_qualified)?;
            let summary=json!({"status":clock.status(),"bands_cf":clock.bounds_cf(),
                "band_order":["pre_zero_v","post_zero_v","post_minus_pre_v"]});
            let forecast=issue_with_time_transfer(&training,&references,&size,&short,self.model.to_core(),bridge,Some(clock))?;
            (forecast,Some(summary),None)
        } else {
            (issue_with_time_transfer(&training,&references,&size,&short,self.model.to_core(),bridge,None)?,None,None)
        };
        let mut out=json!({
            "schema":issued_schema,"case_id":self.case_id,"query":self,
            "result":{"status":p.status(),"vertices":p.vertices(),"vertices_cf":p.vertices_cf(),
                "marginals_cf":p.marginals_cf(),
                "coordinate_order":["seventh_raw_short_v","second_size_raw_array_minus_single_v"]},
            "scope":"The six reference SHORTs and first size are pre-epoch point observations; both held measurements belong to the post epoch. Their known range coefficients use one offset per epoch, linked by an independently qualified bridge bound. The two held outcomes are not part of issuance. Optional nonnegative extra metal linear response is imposed at the preregistered time origin t=0, not across all times. IDs and declared bounds do not prove calibration independence or the actual instrument range."
        });
        if let Some(evidence)=temporal {
            out["time_transport_result"]=evidence;
            out["scope"]=json!("The six reference SHORTs and first size share one pre-epoch zero; the two held reads share one post-epoch zero. An independent qualified point-anchor trajectory with a hard Lipschitz rate adds three jointly exact closed bounds; the original bridge constraints still apply. Each epoch must already have qualified common-zero stability across its measurements. Epoch seconds are not aperture atoms or measurement-start evidence of stability. The two held voltage outcomes are not inputs. Bracketing with anchors acquired after the held epoch is a blinded replay, not a live forecast made before that epoch. IDs and attestation do not verify physical independence, the rate, or instrument settings.");
        }
        if let Some(evidence)=raw_temporal {
            out["raw_time_transport_result"]=evidence;
            out["scope"]=json!("Four independent acquired reference bands and their matched operators calibrate a joint pair of range offsets. This projection transports their full coupled domain, including the sum direction, on one trajectory with a separately qualified hard drift rate. Reference and model target epochs may differ. Explicit bridge limits and independently qualified within-epoch common-zero stability still apply. If calibration arrives after the held epoch this is blinded replay, not a live forward forecast. IDs and declarations cannot prove acquisition, physical comparability, independence, temporal stability, or rate. Neither held voltage is an issue input.");
        }
        Ok((serde_json::to_vec(&out)?,p))
    }
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k| k!="--input" && k!="--out"){
        return Err("Unknown SHORT range bridge issue option".into());
    }
    let bytes=read_frozen(Path::new(required(opts,"--input")?))?;
    let q:Query=serde_json::from_slice(&bytes)?;
    let (out,_)=q.build()?;
    create_file(Path::new(required(opts,"--out")?),&out)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::query as seed;
    use serde_json::Value;

    pub(crate) fn query()->Value {
        let s=seed();
        let v=[-3.0/4.0,-9.0/32.0,9.0/32.0,-3.0/4.0,3.0/4.0,33.0/256.0];
        let refs:Vec<_>=s["references"].as_array().unwrap().iter().enumerate().map(|(i,w)|
            json!({"window":w["window"],"range":if i==5{1.0}else{0.0},"raw_v":v[i]})).collect();
        let eta=365.0/8192.0;
        json!({"schema":QUERY,"case_id":"shared-range-offset",
            "plane":s["plane"],"model":s["model"],
            "training_pair":{"pair":s["training_pair"],"range":[0.0,0.0]},
            "references":refs,"held_size":{"registration":s["held_size"],"range":[0.0,0.0]},
            "held_short":{"window":s["held_short"],"range":1.0},
            "bridge":{"id":"independent-bridge","pre_zero_v":[-eta,eta],"post_zero_v":[-eta,eta],
                "post_minus_pre_v":[0.0,0.0],"qualified":true,"require_nonnegative_metal_linear":false}})
    }

    pub(crate) fn time_query()->Value {
        let mut q=query();
        q["schema"]=json!(TIME_QUERY);
        for key in ["pre_zero_v","post_zero_v","post_minus_pre_v"] {
            q["bridge"][key]=json!([-1.,1.]);
        }
        q["bridge"]["time_transport"]=json!({
            "rate_v_per_s":0.0625,"rate_qualified":true,"pre_time_s":0.,"post_time_s":1.,
            "anchors":[{"id":"bracket-before","time_s":0.,"zero_v":[0.,0.]},
                       {"id":"bracket-after","time_s":2.,"zero_v":[0.,0.]}]
        });
        q
    }

    pub(crate) fn raw_time_query()->Value {
        let mut q=query();
        q["schema"]=json!(RAW_TIME_QUERY);
        for key in ["pre_zero_v","post_zero_v","post_minus_pre_v"] {
            q["bridge"][key]=json!([-1.,1.]);
        }
        let read=|id:&str,op:&str|json!({"id":id,"operator_id":op,"raw_v":[0.,0.]});
        q["bridge"]["raw_time_transport"]=json!({
            "rate_v_per_s":0.25,"rate_qualified":true,"calibration_times_s":[0.,4.],
            "pre_time_s":1.,"post_time_s":3.,"anchors":[],
            "reference":{"id":"swapped-ref","pre_epoch_id":"cal-before","post_epoch_id":"cal-after",
                "qualified":true,"matched_operators_qualified":true,"independent_bounds_qualified":true,
                "independent_of_held_qualified":true,
                "pre_low":read("l0","A"),"pre_high":read("h0","B"),"post_low":read("l1","B"),"post_high":read("h1","A"),
                "pre_shape_v":[-1.,1.],"baseline_drift_v":[-1.,1.],"shape_drift_v":[0.,0.],
                "pre_zero_v":[-1.,1.],"post_zero_v":[-1.,1.]}
        });
        q
    }

    #[test]
    fn independently_calibrated_raw_time_query_preserves_joint_sum() {
        use crate::iv_short_seventh_joint_command::tests::Temp;
        let t=Temp::new();
        let issue=|q:&Value,n:&str| {
            t.write("input",q);
            run(&t.opts(&[("--input","input"),("--out",n)]))
        };
        let q=raw_time_query();
        issue(&q,"good").unwrap();
        let good=t.read("good");
        assert_eq!(good["schema"],RAW_TIME_ISSUED);
        assert_eq!(good["result"]["status"],"issued");
        assert_eq!(good["raw_time_transport_result"]["bands_cf"][3],
            json!([[true,["0","10"]],[false,["0","10"]]]));
        let mut bad=q.clone();
        bad["bridge"]["raw_time_transport"]["reference"]["pre_low"]["id"]=bad["held_short"]["window"]["id"].clone();
        assert!(issue(&bad,"reused").is_err());
        let mut both=q.clone();
        both["bridge"]["time_transport"]=time_query()["bridge"]["time_transport"].clone();
        assert!(issue(&both,"two").is_err());
        let mut qualified=q.clone();
        qualified["bridge"]["raw_time_transport"]["reference"]["independent_of_held_qualified"]=json!(false);
        issue(&qualified,"hold").unwrap();
        assert_ne!(t.read("hold")["result"]["status"],"issued");
        assert!(!t.0.join("reused").exists() && !t.0.join("two").exists());
    }

    #[test]
    fn time_bridge_registrations_cannot_reuse_voltage_rows_or_downgrade() {
        use crate::iv_short_seventh_joint_command::tests::Temp;
        let t=Temp::new();
        let issue=|q:&Value,n:&str| {
            t.write("input",q);
            run(&t.opts(&[("--input","input"), ("--out",n)]))
        };
        let q=time_query();
        issue(&q,"time").unwrap();
        assert_eq!(t.read("time")["schema"],TIME_ISSUED);
        assert_eq!(t.read("time")["time_transport_result"]["status"],"issued");
        assert_eq!(t.read("time")["result"]["status"],"issued");
        let mut missing=q.clone();
        missing["bridge"]["time_transport"]["rate_v_per_s"]=Value::Null;
        issue(&missing,"missing").unwrap();
        assert_eq!(t.read("missing")["result"]["status"],"missing_drift_rate");
        let mut bad=q.clone();
        bad["bridge"]["time_transport"]["anchors"][0]["id"]=bad["held_short"]["window"]["id"].clone();
        assert!(issue(&bad,"bad").is_err());
        let mut v1=q.clone();v1["schema"]=json!(QUERY);
        assert!(issue(&v1,"downgrade").is_err());
        let mut nil=query();nil["bridge"]["time_transport"]=Value::Null;
        assert!(issue(&nil,"nil").is_err());
        for name in ["bad","downgrade","nil"] {assert!(!t.0.join(name).exists());}
    }

    #[test]
    fn bridge_ties_one_pre_and_post_offset_in_label_free_issue() {
        use crate::iv_short_seventh_joint_command::tests::Temp;
        let t=Temp::new();let mut q=query();
        t.write("input",&q);run(&t.opts(&[("--input","input"),("--out","issued")])).unwrap();
        let i=t.read("issued");
        assert_eq!(i["result"]["status"],"issued");
        assert_eq!(i["result"]["vertices_cf"].as_array().unwrap().len(),2);
        q["bridge"]["post_minus_pre_v"]=json!([-1.0,1.0]);t.write("input",&q);
        run(&t.opts(&[("--input","input"),("--out","unlinked")])).unwrap();
        assert_eq!(t.read("unlinked")["result"]["vertices_cf"].as_array().unwrap().len(),4);
    }

    #[test]
    fn bridge_registration_disallows_reuse_and_label_leakage() {
        use crate::iv_short_seventh_joint_command::tests::Temp;
        let t=Temp::new();let mut q=query();
        q["bridge"]["id"]=q["references"][0]["window"]["id"].clone();t.write("input",&q);
        assert!(run(&t.opts(&[("--input","input"),("--out","reuse")])).is_err());
        let mut q=query();
        q["held_size"]["single_terminal_v"]=json!([8.0,8.0]);t.write("input",&q);
        assert!(run(&t.opts(&[("--input","input"),("--out","label")])).is_err());
        assert!(!t.0.join("label").exists());
    }
}
