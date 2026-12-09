//! Fixed-single, hard pair-box prediction; never replace a box by its midpoint.
use super::{
    create_file, iv_shared_lead_tree_command::{valid_roster, Directed},
    repeat_endpoint_command::read_json, required, Result,
};
use clotho_core::{
    iv_shared_lead_tree::TreeSupport,
    iv_shared_lead_tree_box::forecast_three_pair_boxes,
    iv_shared_lead_tree_box_two::forecast_two_pair_boxes,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-shared-lead-tree-box-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-shared-lead-tree-box-issued.v1";
const SCOPE: &str = "Conditional model for one passive locally ohmic three-leaf tree, same signed terminal bias and unchanged states. Unused branches must be open/high-Z. Singles are exact positive corrected points, not uncertain midpoints. Pair intervals are supplied closed simultaneous hard bounds, not probabilistic coverage or an assumption that errors are independent. Physical path and background correction are caller-attested, not verified here. Triple and omitted-pair supports are marginal projections of one model and not an independent joint rectangle.";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    pub(super) branch_ids: [String; 3],
    pub(super) voltage_v: f64,
    mode: String,
    common_qualified_path: bool,
    singles_s: [Option<f64>; 3],
    pairs_s: [Option<[f64; 2]>; 3],
}

fn set_support(o: &mut Value, triple: bool, s: TreeSupport) {
    let [bounds,lower,upper,lc,hc] = if triple {
        ["triple_s","triple_lower_s","triple_upper_s","triple_lower_attained","triple_upper_attained"]
    } else {
        ["omitted_pair_s","omitted_pair_lower_s","omitted_pair_upper_s","omitted_pair_lower_attained","omitted_pair_upper_attained"]
    };
    o[bounds]=json!([s.lower_s[0],s.upper_s[1]]);
    o[lower]=json!(s.lower_s);
    o[upper]=json!(s.upper_s);
    o[lc]=json!(s.lower_attained);
    o[hc]=json!(s.upper_attained);
}

pub(super) fn issue(q: Query) -> Result<Value> {
    let expect = match q.mode.as_str() {
        "two_pairs" => 2,
        "three_pairs" => 3,
        _ => return Err("Unknown shared-lead tree box mode".into()),
    };
    let n_present=q.pairs_s.iter().flatten().count();
    if q.schema != QUERY || !valid_roster(&q.branch_ids,q.voltage_v)
        || q.singles_s.iter().flatten().any(|v| !v.is_finite() || *v<=0.0)
        || q.pairs_s.iter().flatten().any(|[a,b]| !a.is_finite() || !b.is_finite() || *a<=0.0 || a>b)
        || n_present>expect {
        return Err("Invalid shared-lead tree box roster, bias, pair count or bounds".into());
    }
    let mut o=json!({
        "schema":ISSUED, "query":q, "scope":SCOPE, "branch_ids":q.branch_ids, "voltage_v":q.voltage_v,
        "mode":q.mode, "status":"missing_readings", "triple_s":null,
        "triple_lower_s":null,"triple_upper_s":null,"triple_lower_attained":null,"triple_upper_attained":null,
        "omitted_pair":null,"omitted_pair_s":null,"omitted_pair_lower_s":null,"omitted_pair_upper_s":null,
        "omitted_pair_lower_attained":null,"omitted_pair_upper_attained":null,
        "common_resistance_bounds_ohm":null,"forced_nested_pair":null,"tie_possible":null,"star_compatible":null,"compatible_orientations":null,"orientations":null
    });
    if !q.common_qualified_path {
        o["status"]=json!("hold_path");
        return Ok(o);
    }
    let [Some(a),Some(b),Some(c)] = q.singles_s else { return Ok(o); };
    if n_present!=expect { return Ok(o); }
    if expect==2 {
        let f=forecast_two_pair_boxes([a,b,c],q.pairs_s)?;
        o["status"]=json!("projected");
        o["forced_nested_pair"]=json!(f.forced_nested_pair_slot);
        o["omitted_pair"]=json!(f.omitted_pair_slot);
        o["tie_possible"]=json!(f.tie_possible);
        o["common_resistance_bounds_ohm"]=json!([f.common_lower_ohm,f.common_upper_ohm]);
        set_support(&mut o,true,f.triple_s);
        set_support(&mut o,false,f.omitted_pair_s);
    } else if let [Some(ab),Some(ac),Some(bc)] = q.pairs_s {
        let f=forecast_three_pair_boxes([a,b,c],[ab,ac,bc])?;
        o["star_compatible"]=json!(f.star_compatible);
        o["compatible_orientations"]=json!(std::array::from_fn::<_,3,_>(|j| f.orientations[j].is_some()));
        o["orientations"]=json!(f.orientations.map(|r|r.map(|x|json!({
            "positive_extra_possible":x.positive_extra_possible,
            "common_resistance_bounds_ohm":x.common_resistance_ohm,
            "triple_bounds_s":x.triple_s,
        }))));
        if let Some([lower_s,upper_s])=f.triple_s {
            o["status"]=json!("projected");
            set_support(&mut o,true,TreeSupport{lower_s,upper_s,lower_attained:true,upper_attained:true});
        } else {
            o["status"]=json!("incompatible_boxes");
        }
    }
    Ok(o)
}

// A typed view over the canonical generated support for independent scoring.
#[derive(Deserialize)]
pub(super) struct IssuedSupport {
    pub(super) triple_lower_s:Option<Directed>,
    pub(super) triple_upper_s:Option<Directed>,
    pub(super) triple_lower_attained:Option<bool>,
    pub(super) triple_upper_attained:Option<bool>,
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out") {
        return Err("Unknown shared-lead tree box option".into());
    }
    let q=read_json(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&issue(q)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_endpoint_keeps_its_exact_display_and_no_held_triple() {
        let raw=json!({"schema":QUERY,"mode":"two_pairs","branch_ids":["A","B","C"],
            "voltage_v":-0.125,"common_qualified_path":true,"singles_s":[1.,2.,1.],
            "pairs_s":[[2.5,3.],[2.,2.],null]});
        let issued=issue(serde_json::from_value(raw.clone()).unwrap()).unwrap();
        assert_eq!(issued["status"],"projected");
        assert_eq!(issued["triple_s"],json!([3.,4.]));
        assert_eq!(issued["triple_lower_attained"],false);
        assert_eq!(issued["triple_upper_attained"],true);
        assert_eq!(issued["omitted_pair_s"],json!([2.,3.]));
        for (k,v) in [("triple_s",json!(3.7)),("singles_s",json!([[0.9,1.1],2.,1.]))] {
            let mut bad=raw.clone();
            bad[k]=v;
            assert!(serde_json::from_value::<Query>(bad).is_err());
        }
    }

    #[test]
    fn all_pairs_are_not_allowed_in_the_two_pair_forecast() {
        let mut raw=json!({"schema":QUERY,"mode":"two_pairs","branch_ids":["A","B","C"],
            "voltage_v":0.125,"common_qualified_path":true,"singles_s":[1.,1.,1.],
            "pairs_s":[[1.5,1.5],[1.5,1.5],[1.5,1.5]]});
        assert!(issue(serde_json::from_value(raw.clone()).unwrap()).is_err());
        raw["mode"]=json!("three_pairs");
        let star=issue(serde_json::from_value(raw).unwrap()).unwrap();
        assert_eq!(star["star_compatible"],true);
        assert_eq!(star["compatible_orientations"],json!([true,true,true]));
        assert!(star["orientations"].as_array().unwrap().iter().all(|t|t["positive_extra_possible"]==false));
    }
}
