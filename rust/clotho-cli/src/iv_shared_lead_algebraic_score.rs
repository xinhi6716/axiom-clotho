//! Immutable held-triple validation, with unknown orientations kept unknown.
use super::{
    create_file, iv_shared_lead_algebraic_command::{issue,Query,ISSUED},
    iv_shared_lead_tree_command::{valid_roster,Directed},
    iv_shared_lead_tree_score::{classify,read_frozen},
    repeat_endpoint_command::read_json,required,Result,
};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

const OBSERVED:&str="clotho.iv-shared-lead-algebraic-observed.v1";
const SCORED:&str="clotho.iv-shared-lead-algebraic-scored.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation{
    schema:String,prediction_sha256:String,branch_ids:[String;3],
    voltage_v:f64,common_qualified_path:bool,triple_s:Option<[f64;2]>,
}
#[derive(Deserialize)]
struct Replay{schema:String,query:Query}
#[derive(Deserialize)]
struct Shape{
    mode:String,status:String,triple_s:Option<Directed>,orientations:[Option<Arm>;3],
}
#[derive(Deserialize)]
struct Arm{
    status:String,lower_s:Option<Directed>,upper_s:Option<Directed>,
    lower_attained:Option<bool>,upper_attained:Option<bool>,
}
fn evaluate(f:Shape,y:[f64;2])->Result<(&'static str,&'static str)> {
    let mut have=false;
    let mut unresolved=false;
    if f.mode=="reciprocal" && f.status=="projected" {
        let t=f.triple_s.ok_or("Missing exact reciprocal prediction")?;
        if classify(t,t,true,true,y)=="intersects_support" {
            return Ok(("intersects_support","conditional_not_contradicted"));
        }
        return Ok(("outside_support","withheld_triple_contradiction"));
    }
    for a in f.orientations.into_iter().flatten() {
        match a.status.as_str() {
            "projected"=>{
                let (Some(lo),Some(hi),Some(lc),Some(hc))=
                    (a.lower_s,a.upper_s,a.lower_attained,a.upper_attained) else {
                    return Err("Missing exact anchored tree support endpoints".into());
                };
                have=true;
                if classify(lo,hi,lc,hc,y)=="intersects_support" {
                    return Ok(("intersects_support","conditional_not_contradicted"));
                }
            }
            "unresolved"=>unresolved=true,
            "excluded"=>{},
            _=>return Err("Unrecognized canonical algebraic orientation state".into()),
        }
    }
    Ok(if unresolved {("unresolved_orientation","hold_unvalidated")}
       else if have {("outside_support","withheld_triple_contradiction")}
       else {("hold_unvalidated","hold_unvalidated")})
}
fn score(bytes:&[u8],o:Observation)->Result<Value> {
    let hash=format!("{:x}",Sha256::digest(bytes));
    let r:Replay=serde_json::from_slice(bytes)?;
    if r.schema!=ISSUED || o.schema!=OBSERVED || o.prediction_sha256!=hash
        || !valid_roster(&o.branch_ids,o.voltage_v) || r.query.branch_ids!=o.branch_ids
        || r.query.voltage_v.to_bits()!=o.voltage_v.to_bits()
        || o.triple_s.is_some_and(|[a,b]|!a.is_finite() || !b.is_finite() || a>b) {
        return Err("Frozen algebraic forecast digest, held reading or branch/bias mismatch".into());
    }
    let frozen=issue(r.query)?;
    if serde_json::to_vec(&frozen)?!=bytes {
        return Err("Algebraic forecast is not the canonical issued forecast".into());
    }
    let (rel,authority)=match (o.common_qualified_path,o.triple_s) {
        (true,Some(y))=>evaluate(serde_json::from_value(frozen)?,y)?,
        _=>("hold_unvalidated","hold_unvalidated"),
    };
    Ok(json!({"schema":SCORED,"prediction_sha256":hash,"relation":rel,
        "target_authority":authority,"observed_triple_s":o.triple_s,
        "scope":"Checks frozen mathematical support without fitting to a held value. A feasible exact orientation is sufficient for intersection; an unresolved orientation prevents exclusion. No digest certifies chronology, standards, state or wiring."}))
}
pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k|k!="--input" && k!="--prediction" && k!="--out") {
        return Err("Unknown algebraic scoring option".into());
    }
    let b=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let o=read_json(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&score(&b,o)?)?)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_held_exclusion_when_any_orientation_is_unknown() {
        let f=|status:&str|Shape{mode:"tree_anchor".into(),status:"partial".into(),triple_s:None,
            orientations:[Some(Arm{status:status.into(),lower_s:None,upper_s:None,lower_attained:None,upper_attained:None}),
                Some(Arm{status:"projected".into(),lower_s:Some([Some(1.);2]),upper_s:Some([Some(2.);2]),
                    lower_attained:Some(false),upper_attained:Some(true)}),None]};
        assert_eq!(evaluate(f("excluded"),[1.,1.]).unwrap().0,"outside_support");
        assert_eq!(evaluate(f("unresolved"),[1.,1.]).unwrap().0,"unresolved_orientation");
        assert_eq!(evaluate(f("unresolved"),[2.,2.]).unwrap().0,"intersects_support");
    }
}
