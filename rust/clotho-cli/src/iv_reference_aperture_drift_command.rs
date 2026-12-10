//! Read-only conditioning on a separately acquired finite reference average.
use super::{create_file,iv_shared_lead_tree_score::read_frozen,iv_square_transfer_command::valid_id,required,Result};
use clotho_core::iv_range_aperture_contrast::{ApertureTimeAtom,reference::condition_aperture_drift};
use serde::{Deserialize,Serialize};
use serde_json::json;
use std::{collections::HashMap,path::Path};

const QUERY:&str="clotho.iv-reference-aperture-drift-query.v1";

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema:String,
    endpoint_times_s:[f64;2],
    same_endpoint_zero_v:f64,
    rate_v_per_s:Option<f64>,
    independently_qualified:bool,
    first:Target,
    second:Target,
    reference:AcquiredReference,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Target { id:String, atoms:Vec<Atom> }
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct AcquiredReference {
    id:String, atoms:Vec<Atom>, mean_v:Option<[f64;2]>, independent_of_targets:bool,
}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Atom { time_s:f64, weight:u32 }
fn core_atoms(x:&[Atom])->Vec<ApertureTimeAtom>{
    x.iter().map(|v|ApertureTimeAtom{time_s:v.time_s,weight:v.weight}).collect()
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("unknown reference aperture drift option".into());}
    let q:Query=serde_json::from_slice(&read_frozen(Path::new(required(opts,"--input")?))?)?;
    let ids=[q.first.id.as_str(),q.second.id.as_str(),q.reference.id.as_str()];
    if q.schema!=QUERY || ids.iter().any(|id|!valid_id(id)) || ids[0]==ids[1] || ids[0]==ids[2] || ids[1]==ids[2] {
        return Err("need valid schema and three distinct acquisition IDs; the reference cannot reuse a target read".into());
    }
    let solve=condition_aperture_drift(&core_atoms(&q.first.atoms),&core_atoms(&q.second.atoms),
        &core_atoms(&q.reference.atoms),q.endpoint_times_s,q.same_endpoint_zero_v,q.rate_v_per_s,
        q.reference.mean_v,q.independently_qualified&&q.reference.independent_of_targets)?;
    let out=json!({"schema":"clotho.iv-reference-aperture-drift-bound.v1","query":q,"status":solve.status(),
        "bounds_cf":solve.bounds_cf(),"reference_support_cf":solve.reference_support_cf(),
        "attained_reference_cf":solve.attained_reference_cf(),"witness_paths_cf":solve.witness_paths_cf(),
        "contrast":"first_mean_minus_second_mean","knot_order":["time_s","range_zero_v"],
        "scope":"Conditional min/max for one common Lipschitz drift trace. The third record is an independently acquired finite reference mean with a hard absolute-voltage band, not a point observation at its average timestamp. Each extremum reconstructs the same trace for all three attained discrete measures. Equal endpoint offsets, hard rate, measured masses and path compatibility need independent support. IDs do not verify those conditions. No target voltage is used; a reference observed later cannot serve as an earlier live forecast."});
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&out)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    use serde_json::Value;
    fn fixture()->Value{
        let atom=|t:f64|json!({"time_s":t,"weight":1});
        json!({"schema":QUERY,"endpoint_times_s":[0.,1.],"same_endpoint_zero_v":2.,"rate_v_per_s":1.,
            "independently_qualified":true,"first":{"id":"first","atoms":[atom(0.5)]},
            "second":{"id":"second","atoms":[atom(0.),atom(1.)]},
            "reference":{"id":"independent","atoms":[atom(0.25),atom(0.75)],"mean_v":[2.125,2.125],
                         "independent_of_targets":true}})
    }
    #[test]
    fn file_entrypoint_preserves_absolute_reference_band_and_directed_paths(){
        let t=Temp::new();let mut q=fixture();
        t.write("q",&q);
        let opts=t.opts(&[("--input","q"),("--out","r")]);
        run(&opts).unwrap();let out=t.read("r");
        // -1/8, +3/8; magnitudes encoded by binary CF digits.
        assert_eq!(out["bounds_cf"],json!([[true,["0","1000"]],[false,["0","10","1","10"]]]));
        assert_eq!(out["query"]["reference"]["mean_v"],json!([2.125,2.125]));
        assert_eq!(out["witness_paths_cf"][0].as_array().unwrap().len(),5);
        assert!(run(&opts).is_err());assert_eq!(t.read("r"),out);
        q["reference"]["independent_of_targets"]=json!(false);t.write("q",&q);
        run(&t.opts(&[("--input","q"),("--out","hold")])).unwrap();
        assert_eq!(t.read("hold")["status"],"unqualified_reference_aperture");
        assert!(t.read("hold")["bounds_cf"].is_null());
    }
    #[test]
    fn reusing_held_identity_or_supplying_target_voltage_is_not_a_reference(){
        let t=Temp::new();let mut q=fixture();q["reference"]["id"]=q["first"]["id"].clone();
        t.write("q",&q);let opts=t.opts(&[("--input","q"),("--out","bad")]);
        assert!(run(&opts).is_err());
        let mut q=fixture();q["first"]["mean_v"]=json!([1.,2.]);t.write("q",&q);
        assert!(run(&opts).is_err());assert!(!t.0.join("bad").exists());
    }
}
