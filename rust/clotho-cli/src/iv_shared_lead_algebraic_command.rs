//! Exact algebraic tree anchors and a separate rational reciprocal baseline.
use super::{
    create_file, iv_shared_lead_tree_command::valid_roster,
    repeat_endpoint_command::read_json, required, Result,
};
use clotho_core::iv_reciprocal_three_port::{forecast_reciprocal_three_port, ReciprocalStatus};
use serde::{Deserialize, Serialize};
use serde_json::{json,Value};
use std::{collections::HashMap,path::Path};

const ANCHOR:&str="clotho.iv-shared-lead-anchor-query.v1";
const RECIPROCAL:&str="clotho.iv-reciprocal-three-port-query.v1";
pub(super) const ISSUED:&str="clotho.iv-shared-lead-algebraic-issued.v1";
const ANCHOR_SCOPE:&str="At one stable signed corrected terminal bias, passive unchanged locally ohmic leaves and open inactive branches are caller-attested. A fully point-valued cross mask can algebraically determine the candidate's trunk; other masks are joint hard bounds. Without a cross anchor the orientation stays unresolved even if no finite sampling point works. Supports do not identify wiring, actual measurement calibration or statistical coverage.";
const RECIPROCAL_SCOPE:&str="Three exact positive singleton and pair conductance points, one equal signed terminal bias, reciprocal linear passive grounded network, and every unselected port electrically open. Numerical output is certified only if the inferred mutual terms are rational and the grounded response is passive. Nonrational mutuals cause HOLD, not physical rejection. Effective-tree compatibility is a port-response condition, not proof of actual wiring.";

#[derive(Clone,Copy,Serialize,Deserialize)]
#[serde(untagged)]
enum Read { Point(f64), Band([f64;2]) }
impl Read {
    fn band(self)->[f64;2] { match self { Self::Point(x)=>[x,x],Self::Band(b)=>b } }
    fn point(self)->Option<f64> { match self { Self::Point(x)=>Some(x), Self::Band(_)=>None } }
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema:String,
    pub(super) branch_ids:[String;3],
    pub(super) voltage_v:f64,
    common_qualified_path:bool,
    singles_s:[Read;3],
    pairs_s:[Option<Read>;3],
    trunk_ohm:Option<[f64;2]>,
}
impl Query {
    fn anchor(&self)->Result<bool> { match self.schema.as_str() {
        ANCHOR=>Ok(true),RECIPROCAL=>Ok(false),
        _=>Err("Unknown algebraic forecast input schema".into()),
    }}
}

pub(super) fn issue(q:Query)->Result<Value> {
    let anchored=q.anchor()?;
    if !valid_roster(&q.branch_ids,q.voltage_v)
        || q.singles_s.iter().chain(q.pairs_s.iter().flatten()).any(|&r|{
            let [a,b]=r.band(); !a.is_finite() || !b.is_finite() || a<=0. || a>b
        }) || q.pairs_s.iter().flatten().count()<2 {
        return Err("Invalid algebraic forecast branch roster, bias or positive reading bands".into());
    }
    if anchored {
        match q.trunk_ohm {
            Some([a,b]) if a.is_finite()&&b.is_finite()&&a>=0.&&a<=b=>{},
            _=>return Err("Algebraic tree anchor requires a finite nonnegative trunk bracket".into()),
        }
    } else if q.trunk_ohm.is_some() || q.singles_s.iter().any(|x|x.point().is_none())
        || q.pairs_s.iter().any(|x|x.and_then(Read::point).is_none()) {
        return Err("Reciprocal forecast requires exactly six numeric positive point readings and no trunk bracket".into());
    }
    let mut out=json!({"schema":ISSUED,"query":q,"branch_ids":q.branch_ids,
        "voltage_v":q.voltage_v,"mode":if anchored{"tree_anchor"}else{"reciprocal"},
        "scope":if anchored{ANCHOR_SCOPE}else{RECIPROCAL_SCOPE},
        "status":"hold_path","orientations":[null,null,null],
        "triple_s":null,"mutual_ohm":null,"mutual_minimum_repeated":null,"effective_tree_compatible":null});
    if !q.common_qualified_path { return Ok(out); }
    if anchored {
        return anchor_issue(q,out);
    }
    let f=forecast_reciprocal_three_port(q.singles_s.map(|v|v.point().unwrap()),
        q.pairs_s.map(|v|v.and_then(Read::point).unwrap()))?;
    out["status"]=json!(match f.status {
        ReciprocalStatus::Projected=>"projected",
        ReciprocalStatus::IncompatiblePair=>"incompatible_pair",
        ReciprocalStatus::NonRationalMutual=>"hold_nonrational_mutual",
        ReciprocalStatus::NotPositiveDefinite=>"not_positive_definite",
        ReciprocalStatus::NonPassiveAdmittance=>"nonpassive_admittance",
    });
    out["triple_s"]=json!(f.triple_s);
    out["mutual_ohm"]=json!(f.mutual_ohm);
    out["effective_tree_compatible"]=json!(f.effective_tree_compatible);
    out["mutual_minimum_repeated"]=json!(f.mutual_minimum_repeated);
    Ok(out)
}

pub(super) fn run(opts:&HashMap<String,String>,anchored:bool)->Result<()> {
    if opts.keys().any(|k|k!="--input" && k!="--out") {return Err("Unknown algebraic forecast option".into());}
    let q:Query=read_json(Path::new(required(opts,"--input")?))?;
    if q.anchor()?!=anchored {return Err("Algebraic forecast schema does not match the invoked mode".into());}
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&issue(q)?)?)
}

fn anchor_issue(q:Query,mut out:Value)->Result<Value> {
    use clotho_core::iv_shared_lead_forest_anchor::{forecast_anchored_trunks,AnchorOrientation};
    let f=forecast_anchored_trunks(q.singles_s.map(Read::band),
        q.pairs_s.map(|o|o.map(Read::band)),q.trunk_ohm.unwrap())?;
    let unresolved=f.iter().any(|v|matches!(v,AnchorOrientation::Unresolved));
    let projected=f.iter().any(|v|matches!(v,AnchorOrientation::Projected{..}));
    out["status"]=json!(match (projected,unresolved) {
        (true,true)=>"projected_partial",(true,false)=>"projected",
        (false,true)=>"unresolved",(false,false)=>"incompatible",
    });
    out["orientations"]=json!(f.map(|v|match v {
        AnchorOrientation::Unresolved=>json!({"status":"unresolved"}),
        AnchorOrientation::Excluded{anchor_pair}=>json!({"status":"excluded","anchor_pair":anchor_pair}),
        AnchorOrientation::Projected{anchor_pair,trunk_ohm,triple_s:s,star_compatible}=>json!({
            "status":"projected","anchor_pair":anchor_pair,"trunk_ohm":trunk_ohm,
            "outer_s":[s.lower_s[0],s.upper_s[1]],"lower_s":s.lower_s,"upper_s":s.upper_s,
            "lower_attained":s.lower_attained,"upper_attained":s.upper_attained,
            "star_compatible":star_compatible
        }),
    }));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn genuine_loop_recovers_held_triple_without_claiming_tree() {
        let r:Query=serde_json::from_value(json!({
            "schema":RECIPROCAL,"branch_ids":["A","B","C"],"voltage_v":-0.125,"common_qualified_path":true,
            "singles_s":[17480.,18354.,19320.],"pairs_s":[22610.,22344.,21945.],
        })).unwrap();
        let q=issue(r).unwrap();
        assert_eq!(q["status"],"projected");
        assert_eq!(q["triple_s"],json!([23940.,23940.]));
        assert_eq!(q["effective_tree_compatible"],false);
    }

    #[test]
    fn interval_singleton_can_leave_other_orientations_unresolved() {
        let r:Query=serde_json::from_value(json!({
            "schema":ANCHOR,"branch_ids":["A","B","C"],"voltage_v":0.2,"common_qualified_path":true,
            "singles_s":[1.,1.,[1.9,2.1]],"pairs_s":[1.5,[2.4,2.6],null],"trunk_ohm":[0.,0.5]
        })).unwrap();
        let q=issue(r).unwrap();
        assert_eq!(q["orientations"][0]["status"],"unresolved");
        assert_eq!(q["orientations"][1]["anchor_pair"],0);
        assert_eq!(q["orientations"][2]["anchor_pair"],0);
    }
}
