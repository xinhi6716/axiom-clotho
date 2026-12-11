//! Label-free choice of one additional standard after the fixed signed triple.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_common_decay_contrast::Fraction,
    iv_fourth_odd_standard::{design, optima},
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
struct Candidate {
    id: String,
    path_id: String,
    level: Fraction,
    read_half_error: Fraction,
    planned_tick: i64,
    cost_units: u32,
    qualified_attainable: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    path_id: String,
    reference_unit: String,
    reference_half_span: Fraction,
    response_unit: String,
    valid_ticks: [i64; 2],
    anchor_ticks: [i64; 3],
    decision_tick: i64,
    cost_units: u32,
    attained_anchor_triple: bool,
    stable_cubic_on_path: bool,
    cartesian_hard_errors: bool,
    anchor_half_errors: [Fraction; 3],
    operating_level: Fraction,
    coefficient_of_interest: Fraction,
    candidates: Vec<Candidate>,
}
fn plan(q: Query, input: &[u8]) -> Result<Value> {
    if q.schema != "clotho.iv-fourth-odd-standard-design.v1"
        || !valid_id(&q.case_id)
        || !valid_id(&q.path_id)
        || !matches!(q.reference_unit.as_str(), "A" | "V")
        || !matches!(q.response_unit.as_str(), "A" | "V")
        || q.reference_half_span[0] <= 0
        || q.reference_half_span[1] <= 0
        || q.cost_units == 0
        || q.candidates.is_empty()
        || q.candidates.len() > 128
        || q.candidates
            .iter()
            .any(|v| !valid_id(&v.id) || !valid_id(&v.path_id) || v.cost_units == 0)
        || q.candidates
            .iter()
            .map(|v| &v.id)
            .collect::<BTreeSet<_>>()
            .len()
            != q.candidates.len()
    {
        return Err("require odd-standard design schema, named path and candidates, A/V units, positive span/cost and 1..128 unique IDs".into());
    }
    let [lo, hi] = q.valid_ticks;
    let why = if !q.attained_anchor_triple || !q.stable_cubic_on_path || !q.cartesian_hard_errors {
        Some("hold_unqualified_anchor_family_or_errors")
    } else if lo > q.decision_tick
        || q.decision_tick >= hi
        || q.anchor_ticks
            .iter()
            .any(|t| *t < lo || *t >= q.decision_tick)
        || q.anchor_ticks.iter().collect::<BTreeSet<_>>().len() != 3
    {
        Some("hold_anchor_clock_or_validity")
    } else {
        None
    };
    let mut o = json!({"schema":"clotho.iv-fourth-odd-standard-plan.v1","case_id":q.case_id,
        "design_sha256":format!("{:x}",Sha256::digest(input)),"path_id":q.path_id,"status":null,
        "node_order":["minus_one","zero","plus_one","candidate"],"reference_unit":q.reference_unit,
        "reference_half_span":q.reference_half_span,"response_unit":q.response_unit,
        "operating_level":q.operating_level,"coefficient_of_interest":q.coefficient_of_interest,
        "optimal_ids":null,"candidates":null});
    // Validate the entire submitted numeric contract even if a declared gate holds.
    let all = q
        .candidates
        .iter()
        .map(|v| {
            let [a, b, c] = q.anchor_half_errors;
            design(
                v.level,
                [a, b, c, v.read_half_error],
                q.operating_level,
                q.coefficient_of_interest,
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if let Some(reason) = why {
        o["status"] = json!(reason);
        return Ok(o);
    }
    let mut eligible = Vec::new();
    let mut ids = Vec::new();
    let mut rows = Vec::new();
    for (v, r) in q.candidates.iter().zip(all) {
        let skip = if v.path_id != q.path_id {
            Some("different_path")
        } else if !v.qualified_attainable {
            Some("unqualified_attainment")
        } else if v.cost_units != q.cost_units {
            Some("unequal_cost")
        } else if v.planned_tick <= q.decision_tick || v.planned_tick > hi {
            Some("outside_future_window")
        } else {
            None
        };
        if let Some(reason) = skip {
            rows.push(json!({"id":v.id,"status":reason}));
            continue;
        }
        rows.push(json!({"id":v.id,"status":"eligible","level":v.level,
            "planned_tick":v.planned_tick,"coefficient_weights_cf":r.weights,
            "coefficient_radius_cf":r.radius,"largest_blind_coefficient_cf":r.blind_coefficient,
            "largest_blind_odd_effect_at_operating_cf":r.blind_operating_effect,
            "guaranteed_nonquadratic_at_magnitude":r.guaranteed_separation,
            "blind_pair":{"quadratic":"zero","cubic_coefficients_ascending_cf":r.cubic,
            "common_reports_cf":r.common_reports}}));
        ids.push(&v.id);
        eligible.push(r);
    }
    o["candidates"] = json!(rows);
    o["status"] = json!(if eligible.is_empty() {
        "hold_no_eligible_future_standard"
    } else {
        "planned"
    });
    if !eligible.is_empty() {
        o["optimal_ids"] = json!(optima(&eligible)
            .into_iter()
            .map(|i| ids[i])
            .collect::<Vec<_>>());
    }
    Ok(o)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|s| !matches!(s.as_str(), "--input" | "--out"))
    {
        return Err("unexpected fourth-odd-standard option".into());
    }
    let input = read_frozen(Path::new(required(opts, "--input")?))?;
    let result = plan(serde_json::from_slice(&input)?, &input)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
