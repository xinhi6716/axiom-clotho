//! Bind two delayed raw standards to a frozen seventh-SHORT joint issue.
use super::{
    create_file, iv_joint_lead_plan::Plane, iv_shared_lead_tree_score::read_frozen,
    iv_short_seventh_joint_command::{Query,Size,Window,ISSUED}, required, Result,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

const OBSERVED:&str="clotho.iv-short-seventh-joint-observed.v1";
const SCORED:&str="clotho.iv-short-seventh-joint-scored.v1";

#[derive(Deserialize)]
struct Frozen { schema:String,query:Query }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema:String,
    case_id:String,
    plane:Plane,
    prediction_sha256:String,
    still_qualified:bool,
    held_size:Size,
    held_short:Window,
    single_terminal_v:[f64;2],
    array_terminal_v:[f64;2],
    short_voltage_v:[f64;2],
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k| k!="--input" && k!="--out" && k!="--prediction") {
        return Err("Unknown withheld-SHORT joint score option".into());
    }
    let raw=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let o=read_frozen(Path::new(required(opts,"--input")?))?;
    let f:Frozen=serde_json::from_slice(&raw)?;
    let h:Held=serde_json::from_slice(&o)?;
    if f.schema!=ISSUED || h.schema!=OBSERVED
        || h.prediction_sha256!=format!("{:x}",Sha256::digest(&raw)) {
        return Err("Wrong withheld-SHORT joint schema or issued SHA-256".into());
    }
    if f.query.case_id!=h.case_id || f.query.plane!=h.plane
        || !f.query.held_size.same_as(&h.held_size) || !f.query.held_short.same_as(&h.held_short) {
        return Err("Wrong withheld-SHORT joint identity, plane or frozen raw operator".into());
    }
    let (canonical,p)=f.query.build()?;
    if canonical!=raw{return Err("Expected original withheld-SHORT joint issue bytes".into());}
    let s=p.score(h.short_voltage_v,h.single_terminal_v,h.array_terminal_v,h.still_qualified)?;
    let o=json!({
        "schema":SCORED,"case_id":h.case_id,"prediction_sha256":h.prediction_sha256,
        "score":{"status":s.status(),"marginal_hits":s.marginal_hits(),"witness_cf":s.witness_cf(),
            "marginal_order":["seventh_raw_short","second_size_contrast"],
            "witness_order":["r","k","training_single","training_array","held_single","held_array",
                "seventh_short","short_1","short_2","short_3","short_4","short_5","short_6",
                "offset","time_linear","time_squared","total_linear_current","time_current"]},
        "scope":"One shared fit must explain both independently delayed standards. Two marginal hits are not enough. Originals and exact mathematics, not instrument provenance, acquisition order or fault attribution."
    });
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&o)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::{self as issue,tests::{query,Temp}};
    use serde_json::Value;
    use std::fs;

    fn begin(t:&Temp)->Value{
        let q=query();t.write("query",&q);
        issue::run(&t.opts(&[("--input","query"),("--out","issued")])).unwrap();
        let hash=format!("{:x}",Sha256::digest(fs::read(t.0.join("issued")).unwrap()));
        // Changing k by d leaves the first five raw voltages fixed with
        // [do,db,dq,dL,dJ]/d=[23/4,-43/8,9/8,19/4,-2]. Then dS/d=21/2
        // but dD/d=−21/8. D and S are taken from different feasible worlds.
        let high_s=9.0/32.0+21.0/256.0;
        let high_d=43.0/32.0+21.0/1024.0;
        json!({"schema":OBSERVED,"case_id":q["case_id"],"plane":q["plane"],
            "prediction_sha256":hash,"still_qualified":true,
            "held_size":q["held_size"],"held_short":q["held_short"],
            "single_terminal_v":[8.0,8.0],"array_terminal_v":[8.0+high_d,8.0+high_d],
            "short_voltage_v":[high_s,high_s]})
    }
    fn score(t:&Temp,h:&Value,n:&str)->Result<()> {
        t.write("held",h);run(&t.opts(&[("--prediction","issued"),("--input","held"),("--out",n)]))
    }
    #[test]
    fn passes_separate_marginals_but_requires_one_raw_witness() {
        let t=Temp::new();let mut h=begin(&t);
        score(&t,&h,"miss").unwrap();
        let out=t.read("miss");
        assert_eq!(out["score"]["status"],"incompatible_joint");
        assert_eq!(out["score"]["marginal_hits"],json!([true,true]));
        assert!(out["score"]["witness_cf"].is_null());
        let low_s=9.0/32.0-21.0/256.0;
        h["short_voltage_v"]=json!([low_s,low_s]);
        score(&t,&h,"hit").unwrap();
        let out=t.read("hit");
        assert_eq!(out["score"]["status"],"compatible");
        assert_eq!(out["score"]["witness_cf"].as_array().unwrap().len(),18);
    }
    #[test]
    fn delayed_identity_binds_operators_and_exact_canonical_issue() {
        let t=Temp::new();let h=begin(&t);
        let mut bad=h.clone();
        bad["held_size"]["atoms"][0]["weight"]=json!(2);
        assert!(score(&t,&bad,"wrong_mix").is_err());
        assert!(!t.0.join("wrong_mix").exists());
        let mut blocked=h.clone();
        blocked["still_qualified"]=json!(false);
        score(&t,&blocked,"hold").unwrap();
        assert!(t.read("hold")["score"]["witness_cf"].is_null());
        let mut raw=fs::read(t.0.join("issued")).unwrap();
        raw.push(b'\n');fs::write(t.0.join("issued"),&raw).unwrap();
        let mut resign=h;
        resign["prediction_sha256"]=json!(format!("{:x}",Sha256::digest(&raw)));
        assert!(score(&t,&resign,"resign").is_err());
        assert!(!t.0.join("resign").exists());
    }
}
