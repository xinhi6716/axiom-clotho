//! Issue a conditional forecast from two pairs, or audit a fully measured pair roster.
use super::{create_file, repeat_endpoint_command::read_json, required, Result};
use clotho_core::{
    iv_shared_lead_tree::{forecast_shared_lead_tree, TreeSupport},
    iv_shared_lead_tree_audit::{audit_three_leaf_tree, ThreeLeafAuditStatus},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::{HashMap, HashSet}, path::Path};

const REQUEST: &str = "clotho.iv-shared-lead-tree-query.v1";
const AUDIT_REQUEST: &str = "clotho.iv-shared-lead-tree-audit-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-shared-lead-tree-issued.v1";
const AUDITED: &str = "clotho.iv-shared-lead-tree-audited.v1";
const SCOPE: &str = "Conditional on a passive, locally ohmic three-leaf tree at one declared, stable, nonzero signed terminal bias. Caller attests independent background correction, unchanged leaf state and open unused branches on a common path. Exact supplied binary64 points, not noisy measurements or rounded equality. No independent topology or chronology verification.";

pub(super) type Directed = [Option<f64>; 2];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    pub(super) branch_ids: [String; 3],
    pub(super) voltage_v: f64,
    common_qualified_path: bool,
    singles_s: [Option<f64>; 3],
    pairs_s: [Option<f64>; 3], // AB, AC, BC in declared ID order
}

pub(super) fn valid_roster(ids: &[String; 3], v: f64) -> bool {
    v.is_finite() && v != 0.0 &&
        ids.iter().all(|s| !s.is_empty() && s.len() <= 128 && s.trim() == s &&
            !s.chars().any(char::is_control)) &&
        ids.iter().collect::<HashSet<_>>().len() == 3
}

#[derive(Serialize)]
pub(super) struct Issued {
    schema: &'static str,
    scope: &'static str,
    branch_ids: [String; 3],
    voltage_v: f64,
    query: Query,
    status: &'static str,
    common_resistance_ohm: Option<Directed>,
    nested_pair: Option<usize>,
    omitted_pair: Option<usize>,
    triple_s: Option<Directed>,
    pub(super) triple_lower_s: Option<Directed>,
    pub(super) triple_upper_s: Option<Directed>,
    pub(super) triple_lower_attained: Option<bool>,
    pub(super) triple_upper_attained: Option<bool>,
    omitted_pair_s: Option<Directed>,
    omitted_pair_lower_s: Option<Directed>,
    omitted_pair_upper_s: Option<Directed>,
    omitted_pair_lower_attained: Option<bool>,
    omitted_pair_upper_attained: Option<bool>,
}

impl Query {
    fn validate(&self, audit: bool) -> Result<()> {
        if self.schema != if audit { AUDIT_REQUEST } else { REQUEST } ||
            !valid_roster(&self.branch_ids, self.voltage_v) ||
            self.singles_s.iter().chain(self.pairs_s.iter()).flatten()
                .any(|&g| !g.is_finite() || g <= 0.0) {
            return Err("Invalid shared-lead tree schema, roster, bias, or nonpositive reading".into());
        }
        if !audit && self.pairs_s.iter().flatten().count() > 2 {
            return Err("Two-pair forecasting cannot accept the omitted pair; use the all-pair audit".into());
        }
        Ok(())
    }
}

fn outer(s: &TreeSupport) -> Directed { [s.lower_s[0], s.upper_s[1]] }

pub(super) fn issue(query: Query) -> Result<Issued> {
    query.validate(false)?;
    let mut result = Issued {
        schema: ISSUED, scope: SCOPE, branch_ids: query.branch_ids.clone(), voltage_v: query.voltage_v,
        query, status: "missing_readings", common_resistance_ohm: None, nested_pair: None,
        omitted_pair: None, triple_s: None, triple_lower_s: None, triple_upper_s: None,
        triple_lower_attained: None, triple_upper_attained: None, omitted_pair_s: None,
        omitted_pair_lower_s: None, omitted_pair_upper_s: None,
        omitted_pair_lower_attained: None, omitted_pair_upper_attained: None,
    };
    if !result.query.common_qualified_path {
        result.status = "hold_path";
        return Ok(result);
    }
    let [Some(a), Some(b), Some(c)] = result.query.singles_s else { return Ok(result); };
    if result.query.pairs_s.iter().flatten().count() < 2 { return Ok(result); }
    let f = forecast_shared_lead_tree([a, b, c], result.query.pairs_s)?;
    result.status = if f.forced_nested_pair_slot.is_some() { "point_projected" } else { "interval_projected" };
    result.common_resistance_ohm = Some(f.common_resistance_ohm);
    result.nested_pair = f.forced_nested_pair_slot;
    result.omitted_pair = Some(f.omitted_pair_slot);
    result.triple_s = Some(outer(&f.triple_s));
    result.triple_lower_s = Some(f.triple_s.lower_s);
    result.triple_upper_s = Some(f.triple_s.upper_s);
    result.triple_lower_attained = Some(f.triple_s.lower_attained);
    result.triple_upper_attained = Some(f.triple_s.upper_attained);
    result.omitted_pair_s = Some(outer(&f.omitted_pair_s));
    result.omitted_pair_lower_s = Some(f.omitted_pair_s.lower_s);
    result.omitted_pair_upper_s = Some(f.omitted_pair_s.upper_s);
    result.omitted_pair_lower_attained = Some(f.omitted_pair_s.lower_attained);
    result.omitted_pair_upper_attained = Some(f.omitted_pair_s.upper_attained);
    Ok(result)
}

fn audit(query: Query) -> Result<Value> {
    query.validate(true)?;
    let mut out = json!({"schema": AUDITED, "scope": SCOPE, "branch_ids": query.branch_ids,
        "voltage_v": query.voltage_v, "status": "missing_readings", "triple_s": null,
        "nested_pair": null, "common_resistance_ohm": null, "pair_resistance_ohm": null, "minimum_pairs": null});
    if !query.common_qualified_path {
        out["status"] = json!("hold_path");
        return Ok(out);
    }
    let [Some(a), Some(b), Some(c)] = query.singles_s else { return Ok(out); };
    let [Some(ab), Some(ac), Some(bc)] = query.pairs_s else { return Ok(out); };
    let r = audit_three_leaf_tree([a,b,c], [ab,ac,bc])?;
    out["status"] = json!(match r.status {
        ThreeLeafAuditStatus::StarCompatible => "star_compatible",
        ThreeLeafAuditStatus::NestedCompatible => "nested_compatible",
        ThreeLeafAuditStatus::IncompatibleRoots => "incompatible_roots",
        ThreeLeafAuditStatus::IncompatiblePole => "incompatible_pole",
    });
    out["nested_pair"] = json!(r.nested_pair);
    out["minimum_pairs"] = json!(r.minimum_pairs);
    out["pair_resistance_ohm"] = json!(r.pair_resistance_ohm);
    out["common_resistance_ohm"] = json!(r.common_resistance_ohm);
    out["triple_s"] = json!(r.triple_s);
    Ok(out)
}

pub(super) fn run(opts: &HashMap<String, String>, all_pairs: bool) -> Result<()> {
    if opts.keys().any(|key| key != "--input" && key != "--out") {
        return Err("Unknown shared-lead tree option".into());
    }
    let query = read_json(Path::new(required(opts, "--input")?))?;
    let result = if all_pairs { serde_json::to_vec(&audit(query)?)? }
        else { serde_json::to_vec(&issue(query)?)? };
    create_file(Path::new(required(opts, "--out")?), &result)
}
