use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_common_decay_contrast::Fraction,
    iv_shared_origin_clock_bundle::{choose, World},
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    id: String,
    reference_ticks: Vec<Fraction>,
    curve_a: Vec<Fraction>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    id: String,
    terminal_reference_ids: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    clock_id: String,
    path_id: String,
    signal_unit: String,
    declared_tick: i64,
    issue_tick: i64,
    capture_tick: i64,
    target_tick: i64,
    #[serde(default)]
    exhaustive_finite_attained_worlds_qualified: bool,
    #[serde(default)]
    independently_bounded_event_timestamp_errors_qualified: bool,
    #[serde(default)]
    equal_cost_bundles_qualified: bool,
    grid: Vec<Knot>,
    reference_ids: Vec<String>,
    origin_reference_id: String,
    event_error_ticks: Vec<Fraction>,
    worlds: Vec<State>,
    bundles: Vec<Bundle>,
}
fn unique<'a>(xs: impl Iterator<Item = &'a String>) -> bool {
    let mut seen = BTreeSet::new();
    xs.map(String::as_str)
        .all(|s| valid_id(s) && seen.insert(s))
}
fn process(raw: &[u8]) -> Result<Value> {
    let q: Query = serde_json::from_slice(raw)?;
    if q.schema != "clotho.iv-shared-origin-clock-bundle.v1"
        || q.signal_unit != "A"
        || !valid_id(&q.clock_id)
        || !valid_id(&q.path_id)
        || !unique(q.reference_ids.iter())
        || !unique(q.worlds.iter().map(|w| &w.id))
        || !unique(q.bundles.iter().map(|b| &b.id))
        || q.reference_ids.len() != q.event_error_ticks.len()
        || q.worlds.iter().any(|w| w.curve_a.len() != q.grid.len())
    {
        return Err("invalid shared-origin bundle identity, scope, or signed grid size".into());
    }
    check_signed_grid(&q.grid)?;
    let mut out = json!({"schema":"clotho.iv-shared-origin-clock-bundle-result.v1",
        "query_sha256":format!("{:x}",Sha256::digest(raw)),"path_id":q.path_id,"clock_id":q.clock_id,
        "issue_tick":q.issue_tick,"capture_tick":q.capture_tick,"target_tick":q.target_tick,
        "signal_unit":"A","result":null,"scope":"Finite attained worlds only; no interpolation or assumed device performance."});
    if !(q.declared_tick < q.issue_tick
        && q.issue_tick < q.capture_tick
        && q.capture_tick < q.target_tick)
        || !q.exhaustive_finite_attained_worlds_qualified
        || !q.independently_bounded_event_timestamp_errors_qualified
        || !q.equal_cost_bundles_qualified
    {
        out["status"] = json!("hold_unqualified_or_nonprospective_bundle");
        return Ok(out);
    }
    let find = |v: &str| {
        q.reference_ids
            .iter()
            .position(|s| s == v)
            .ok_or("unregistered past reference")
    };
    let origin = find(&q.origin_reference_id)?;
    let mut seen = BTreeSet::new();
    let mut bundles = vec![];
    for b in &q.bundles {
        let members = b
            .terminal_reference_ids
            .iter()
            .map(|s| find(s))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut sorted = members.clone();
        sorted.sort_unstable();
        if !seen.insert(sorted) {
            return Err("duplicate candidate bundle".into());
        }
        bundles.push(members);
    }
    let worlds = q
        .worlds
        .iter()
        .map(|s| {
            if s.reference_ticks.iter().any(|[a, b]| {
                *b <= 0 || i128::from(*a) >= i128::from(*b) * i128::from(q.capture_tick)
            }) {
                return Err("reference time must be rational and precede bundle capture");
            }
            Ok(World {
                timestamps: s.reference_ticks.clone(),
                currents: s.curve_a.clone(),
            })
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let r = choose(&worlds, origin, &q.event_error_ticks, &bundles)?;
    out["status"] = json!(if r.selected.is_some() {
        "strict_worst_case_improvement"
    } else {
        "no_strict_worst_case_improvement"
    });
    out["result"] = json!({"baseline_diameter_a_cf":r.baseline,"selected_bundle_index":r.selected,
        "selected_bundle_id":r.selected.map(|i|&q.bundles[i].id),
        "bundles":r.bundles.iter().zip(&q.bundles).map(|(z,b)|json!({
            "id":b.id,"terminals":b.terminal_reference_ids,"joint_diameter_a_cf":z.exact_diameter,
            "marginal_rectangle_diameter_a_cf":z.rectangle_diameter,"marginal_only_aliased_world_pairs":z.marginal_aliased_pairs,
            "witness": {"world_ids":z.exact_witness.worlds.map(|i|&q.worlds[i].id),"knot_index":z.exact_witness.knot,
            "origin_error_difference_cf":z.exact_witness.origin_error_difference,"common_lag_reports_cf":z.exact_witness.common_report}})).collect::<Vec<_>>()});
    Ok(out)
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unsupported shared-origin clock option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    publish(
        Path::new(required(o, "--out")?),
        &serde_json::to_vec(&process(&raw)?)?,
    )
}
