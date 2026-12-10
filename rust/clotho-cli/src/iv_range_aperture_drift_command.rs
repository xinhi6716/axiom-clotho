//! Conditional bound on the difference of two attained range-error apertures.
use super::{create_file,iv_shared_lead_tree_score::read_frozen,required,Result};
use clotho_core::iv_range_aperture_contrast::{aperture_drift_contrast,ApertureTimeAtom};
use serde::Deserialize;
use serde_json::json;
use std::{collections::HashMap,path::Path};

const INPUT:&str="clotho.iv-range-aperture-drift-query.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema:String,
    endpoint_times_s:[f64;2],
    same_endpoint_zero_v:f64,
    rate_v_per_s:Option<f64>,
    independently_qualified:bool,
    first:Vec<Atom>,
    second:Vec<Atom>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Atom { time_s:f64, weight:u32 }

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k|k!="--input" && k!="--out") {return Err("Unknown range aperture drift option".into());}
    let q:Query=serde_json::from_slice(&read_frozen(Path::new(required(opts,"--input")?))?)?;
    if q.schema!=INPUT {return Err("Wrong range aperture drift query schema".into());}
    let to_atoms=|atoms:Vec<Atom>|atoms.into_iter().map(|x|ApertureTimeAtom{time_s:x.time_s,weight:x.weight}).collect::<Vec<_>>();
    let result=aperture_drift_contrast(&to_atoms(q.first),&to_atoms(q.second),
        q.endpoint_times_s,q.same_endpoint_zero_v,q.rate_v_per_s,q.independently_qualified)?;
    let output=json!({"schema":"clotho.iv-range-aperture-drift-bound.v1","status":result.status(),
        "bounds_cf":result.bounds_cf(),"witness_paths_cf":result.witness_paths_cf(),
        "contrast":"first_mean_minus_second_mean","knot_order":["time_s","range_zero_v"],
        "scope":"Bounds drift contrast for one shared Lipschitz zero trajectory and two attained weighted discrete apertures. Endpoint zeros must already be independently shown equal and the hard rate qualified. Lines between witness knots attain the endpoints. Neither instrument settings alone nor the two timestamp centroids validate these premises; this does not bound an unknown continuous aperture."});
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&output)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;

    #[test]
    fn two_equal_mean_times_give_a_nonzero_bound_and_explicit_limit_paths(){
        let t=Temp::new();
        let mut q=json!({"schema":INPUT,"endpoint_times_s":[0.,1.],
            "same_endpoint_zero_v":0.,"rate_v_per_s":1.,"independently_qualified":true,
            "first":[{"time_s":0.5,"weight":1}],
            "second":[{"time_s":0.,"weight":1},{"time_s":1.,"weight":1}]});
        let exec=|q:&serde_json::Value,output:&str|{t.write("in",q);
            run(&t.opts(&[("--input","in"),("--out",output)]))};
        exec(&q,"issued").unwrap();
        let r=t.read("issued");
        assert_eq!(r["status"],"issued");
        assert_eq!(r["bounds_cf"],json!([[true,["0","10"]],[false,["0","10"]]]));
        assert_eq!(r["witness_paths_cf"][1][1][1],r["bounds_cf"][1]);
        q["rate_v_per_s"]=serde_json::Value::Null;
        exec(&q,"missing").unwrap();
        assert_eq!(t.read("missing")["status"],"missing_drift_rate");
        assert!(t.read("missing")["bounds_cf"].is_null());
        q["first"][0]["time_s"]=json!(2.);
        assert!(exec(&q,"outside").is_err());
        assert!(!t.0.join("outside").exists());
    }
}
