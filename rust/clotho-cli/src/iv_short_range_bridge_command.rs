//! Freeze the two held observations with explicit epochs and shared range offsets.
use super::{
    create_file, iv_joint_lead_plan::Plane, iv_shared_lead_tree_score::read_frozen,
    iv_short_seventh_joint_command::{Model, RawPair, Size, Window},
    iv_square_transfer_command::valid_id, required, Result,
};
use clotho_core::{
    iv_bridge_time_transfer::{issue_time_transfer, TimeAnchor},
    iv_short_clock_moments::range_bridge::{
        issue_with_time_transfer, RangeBridge, RangeForecast, RangePair, RangeRead, RangeSize, RangeWindow,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-short-range-bridge-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-short-range-bridge-issued.v1";
const TIME_QUERY: &str = "clotho.iv-short-range-bridge-query.v2";
pub(super) const TIME_ISSUED: &str = "clotho.iv-short-range-bridge-issued.v2";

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
    }

    pub(super) fn build(&self)->Result<(Vec<u8>,RangeForecast)> {
        self.plane.check()?;
        let b=&self.bridge;
        let query_schema=if b.time_transport.is_some(){TIME_QUERY}else{QUERY};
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
        let time_transfer=if let Some(t)=&b.time_transport {
            let mut seen=std::collections::BTreeSet::new();
            for a in &t.anchors {
                if !valid_id(&a.id) || !seen.insert(a.id.as_str())
                    || [self.case_id.as_str(),b.id.as_str(),self.training_pair.pair.id(),
                        self.held_size.registration.id(),self.held_short.window.id()].contains(&a.id.as_str())
                    || self.references.iter().any(|r|r.window.id()==a.id)
                {
                    return Err("Need distinct independent time-anchor IDs, not training or held observations".into());
                }
            }
            let anchors:Vec<_>=t.anchors.iter().map(|a|TimeAnchor{time:a.time_s,zero_v:a.zero_v}).collect();
            Some(issue_time_transfer(&anchors,[t.pre_time_s,t.post_time_s],t.rate_v_per_s,t.rate_qualified)?)
        } else {None};
        let temporal=time_transfer.as_ref().map(|t|json!({
            "status":t.status(),"bands_cf":t.bounds_cf(),
            "band_order":["pre_zero_v","post_zero_v","post_minus_pre_v"]
        }));
        let p=issue_with_time_transfer(&training,&references,&size,&short,self.model.to_core(),bridge,time_transfer)?;
        let mut out=json!({
            "schema":if temporal.is_some(){TIME_ISSUED}else{ISSUED},"case_id":self.case_id,"query":self,
            "result":{"status":p.status(),"vertices":p.vertices(),"vertices_cf":p.vertices_cf(),
                "marginals_cf":p.marginals_cf(),
                "coordinate_order":["seventh_raw_short_v","second_size_raw_array_minus_single_v"]},
            "scope":"The six reference SHORTs and first size are pre-epoch point observations; both held measurements belong to the post epoch. Their known range coefficients use one offset per epoch, linked by an independently qualified bridge bound. The two held outcomes are not part of issuance. Optional nonnegative extra metal linear response is imposed at the preregistered time origin t=0, not across all times. IDs and declared bounds do not prove calibration independence or the actual instrument range."
        });
        if let Some(evidence)=temporal {
            out["time_transport_result"]=evidence;
            out["scope"]=json!("The six reference SHORTs and first size share one pre-epoch zero; the two held reads share one post-epoch zero. An independent qualified point-anchor trajectory with a hard Lipschitz rate adds three jointly exact closed bounds; the original bridge constraints still apply. Each epoch must already have qualified common-zero stability across its measurements. Epoch seconds are not aperture atoms or measurement-start evidence of stability. The two held voltage outcomes are not inputs. Bracketing with anchors acquired after the held epoch is a blinded replay, not a live forecast made before that epoch. IDs and attestation do not verify physical independence, the rate, or instrument settings.");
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
