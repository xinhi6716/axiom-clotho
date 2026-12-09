//! All-single uncertainty: separately issue an exact calibrated-trunk
//! projection or a conservative bounded-unknown-trunk relaxation.
use super::{
    create_file, iv_shared_lead_tree_command::valid_roster,
    repeat_endpoint_command::read_json, required, Result,
};
use clotho_core::{
    iv_shared_lead_forest_fixed::forecast_fixed_trunk,
    iv_shared_lead_forest_slab::forecast_forest_slabs,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-shared-lead-forest-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-shared-lead-forest-issued.v1";
const SCOPE: &str = "Conditional on one passive, locally ohmic three-leaf tree, same corrected terminal bias and unchanged branch states. Unused branches must be open or high impedance. All input boxes are declared closed simultaneous hard limits. Nothing here independently measures the path or supplies statistical coverage. Fixed trunk gives exact per-orientation supports and component enclosures of one reconstructible witness, not separately selectable values. A bounded unknown trunk gives conservative per-orientation outer hulls, not attained boundaries, and a witness at a sampled trunk for calibration inputs only. Neither mode assumes all orientation projections form one interval.";

#[derive(Clone,Serialize,Deserialize)]
#[serde(untagged)]
enum Trunk {
    Fixed(f64),
    Slab([f64;2]),
}

#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema:String,
    pub(super) branch_ids:[String;3],
    pub(super) voltage_v:f64,
    common_qualified_path:bool,
    singles_s:[[f64;2];3],
    pairs_s:[Option<[f64;2]>;3],
    trunk_ohm:Trunk,
    max_depth:Option<usize>,
    max_tiles:Option<usize>,
}

impl Query {
    pub(super) fn freeze_for_joint(&self) -> Result<Option<clotho_core::iv_shared_lead_forest_joint::FixedForestJoint>> {
        use clotho_core::iv_shared_lead_forest_joint::freeze_fixed_forest_joint;
        let Trunk::Fixed(r) = self.trunk_ohm else {
            return Err("Joint held scoring requires one independently calibrated fixed trunk".into());
        };
        if self.pairs_s.iter().flatten().count()!=2 {
            return Err("Joint held scoring requires exactly one withheld pair".into());
        }
        if self.common_qualified_path {
            Ok(Some(freeze_fixed_forest_joint(self.singles_s,self.pairs_s,r)?))
        } else {
            Ok(None)
        }
    }

    pub(super) fn omitted_pair(&self) -> Option<usize> {
        self.pairs_s.iter().position(Option::is_none)
    }
}

pub(super) fn issue(q:Query)->Result<Value> {
    let mode=match q.trunk_ohm {
        Trunk::Fixed(r) if r.is_finite() && r>=0. && q.max_depth.is_none() && q.max_tiles.is_none() => "fixed",
        Trunk::Slab([a,b]) if a.is_finite() && b.is_finite() && a>=0. && a<=b
            && q.max_depth.map_or(true,|d|d<=64)
            && q.max_tiles.map_or(true,|n|(1..=2047).contains(&n)) => "slab",
        _ => return Err("Invalid trunk bounds or unsupported fixed/slab search budget".into()),
    };
    if q.schema!=QUERY || !valid_roster(&q.branch_ids,q.voltage_v)
        || q.singles_s.iter().chain(q.pairs_s.iter().flatten())
            .any(|[a,b]|!a.is_finite() || !b.is_finite() || *a<=0. || a>b)
        || q.pairs_s.iter().flatten().count()<2 {
        return Err("Invalid shared-lead forest roster, bias, readings, or pair count".into());
    }
    let mut out=json!({"schema":ISSUED,"query":q,"scope":SCOPE,
        "branch_ids":q.branch_ids,"voltage_v":q.voltage_v,"mode":mode,"status":"hold_path",
        "orientations":[null,null,null],"star_compatible":null,"tiles_examined":null,"tiles_retained":null});
    if !q.common_qualified_path { return Ok(out); }
    match q.trunk_ohm {
        Trunk::Fixed(r)=>{
            let f=forecast_fixed_trunk(q.singles_s,q.pairs_s,r)?;
            out["status"]=json!(if f.orientations.iter().any(Option::is_some) {"projected"} else {"incompatible"});
            out["star_compatible"]=json!(f.star_compatible);
            out["orientations"]=json!(std::array::from_fn::<_,3,_>(|j|
                f.orientations[j].as_ref().map(|x|json!({
                "lower_s":x.lower_s,"upper_s":x.upper_s,"lower_attained":x.lower_attained,
                "upper_attained":x.upper_attained,"outer_s":[x.lower_s[0],x.upper_s[1]],
                "witness":f.witnesses[j].as_ref().map(|w|json!({
                    "singleton_downstream_s":w.singleton_downstream_s,
                    "nested_downstream_s":w.nested_downstream_s,
                    "triple_terminal_s":w.triple_terminal_s
                }))
            }))));
        }
        Trunk::Slab(r)=>{
            let f=forecast_forest_slabs(q.singles_s,q.pairs_s,r,q.max_depth.unwrap_or(32),q.max_tiles.unwrap_or(127))?;
            out["status"]=json!(if f.orientations.iter().any(|x|x.witness_trunk_ohm.is_some()) {"outer_witnessed"}
                else if f.orientations.iter().any(|x|x.outer_s.is_some()) {"outer_unresolved"} else {"incompatible"});
            out["tiles_examined"]=json!(f.tiles_examined);
            out["tiles_retained"]=json!(f.tiles_retained);
            out["orientations"]=json!(f.orientations.map(|x|x.outer_s.map(|b|json!({
                "outer_s":b,"witness_trunk_ohm":x.witness_trunk_ohm,"witness_address":x.witness_address,"surviving_tiles":x.surviving_tiles,
            }))));
        }
    }
    Ok(out)
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k|k!="--input" && k!="--out") { return Err("Unknown shared-lead forest option".into()); }
    let q=read_json(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&issue(q)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_orientation_is_not_a_star_under_uncertain_singles() {
        let request=json!({"schema":QUERY,"branch_ids":["A","B","C"],"voltage_v":-0.125,
            "common_qualified_path":true,"singles_s":[[1.,1.],[1.5,2.],[1.5,2.]],
            "pairs_s":[[2.5,2.5],[2.5,2.5],[3.5,3.5]],"trunk_ohm":0.});
        let issued=issue(serde_json::from_value(request.clone()).unwrap()).unwrap();
        assert_eq!(issued["status"],"projected");
        assert_eq!(issued["star_compatible"],false);
        assert_eq!(issued["orientations"][0]["lower_s"],json!([4.,4.]));
        assert_eq!(issued["orientations"][1]["upper_s"],json!([4.,4.]));
        assert!(issued["orientations"][2].is_null());

        let mut leak=request;
        leak["observed_triple_s"]=json!(4.);
        assert!(serde_json::from_value::<Query>(leak).is_err());
    }
}
