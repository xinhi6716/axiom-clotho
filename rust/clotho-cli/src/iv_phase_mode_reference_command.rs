#[path = "iv_past_reference_timing_command.rs"]
pub(super) mod past_timing;
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_center_standard::same_fraction,
    iv_common_decay_contrast::{Band, Fraction},
    iv_phase_mode_reference::{
        past_timing::{clip, Probe},
        predict, Cell, Vector, Witness,
    },
    iv_spacetime_reference_band::Family,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    reference_id: String,
    path_id: String,
    clock_id: Option<String>,
    signal_unit: String,
    event_tick: i64,
    received_tick: Option<i64>,
    #[serde(default)]
    independent_attainment: bool,
    achieved: Option<Fraction>,
    report: Option<Fraction>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Target {
    x: Fraction,
    tick: i64,
    threshold: Fraction,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Mode {
    id: String,
    qualified_by_tick: Option<i64>,
    path_id: String,
    clock_id: Option<String>,
    #[serde(default)]
    exact_convex_cell_qualified: bool,
    offsets: Vec<Vector>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Query<R = Read> {
    schema: String,
    path_id: String,
    clock_id: Option<String>,
    signal_unit: String,
    reference_ids: [String; 4],
    plan_tick: i64,
    clock_contract_ready_tick: Option<i64>,
    response_contract_ready_tick: Option<i64>,
    issue_tick: i64,
    valid_ticks: [i64; 2],
    #[serde(default)]
    same_path_qualified: bool,
    #[serde(default)]
    cartesian_read_error_qualified: bool,
    #[serde(default)]
    spatial_fourth_derivative_qualified: bool,
    #[serde(default)]
    additive_affine_drift_through_target_qualified: bool,
    #[serde(default)]
    independent_slope_bound_qualified: bool,
    #[serde(default)]
    common_clock_phase_qualified: bool,
    #[serde(default)]
    exhaustive_joint_clock_modes_qualified: bool,
    modes: Vec<Mode>,
    #[serde(default)]
    clock_offsets_independent_of_response_nuisances_qualified: bool,
    slope_per_tick: Option<Band>,
    radius: Fraction,
    errors: [Fraction; 4],
    fourth_derivative_abs: Fraction,
    target: Target,
    reads: [R; 4],
}
fn witness(w: &Witness) -> Value {
    json!({"response_cf":w.response_cf,"slope_per_tick_cf":w.slope_per_tick_cf,
        "sensitivity_ticks_cf":w.sensitivity_ticks_cf,"vertex_indices":w.vertex_indices,
        "second_weight_cf":w.second_weight_cf,"clock_offsets_cf":w.clock_offsets_cf,
        "read_errors_cf":w.read_errors_cf,"quartic_coefficient_cf":w.quartic_coefficient_cf})
}
fn process(raw: &[u8]) -> Result<Value> {
    let q: Query = serde_json::from_slice(raw)?;
    process_with(q, format!("{:x}", Sha256::digest(raw)), None)
}
fn process_with(q: Query, digest: String, probe: Option<&Probe>) -> Result<Value> {
    if q.schema != "clotho.iv-phase-mode-reference.v1"
        || !matches!(q.signal_unit.as_str(), "V" | "A")
        || !valid_id(&q.path_id)
        || q.clock_id.as_ref().map_or(false, |s| !valid_id(s))
        || q.reference_ids.iter().any(|s| !valid_id(s))
        || q.reference_ids.iter().collect::<BTreeSet<_>>().len() != 4
        || q.reads
            .iter()
            .zip(&q.reference_ids)
            .any(|(r, id)| &r.reference_id != id)
        || !(1..=32).contains(&q.modes.len())
        || q.modes.iter().any(|m| {
            !valid_id(&m.id)
                || !valid_id(&m.path_id)
                || m.clock_id.as_ref().map_or(false, |c| !valid_id(c))
        })
        || q.modes.iter().map(|m| &m.id).collect::<BTreeSet<_>>().len() != q.modes.len()
        || q.radius[0] <= 0
        || q.radius[0] >= q.radius[1]
    {
        return Err(
            "require phase-mode schema, A/V, valid four-node reference roster and 0 < radius < 1"
                .into(),
        );
    }
    let mut out = json!({"schema":"clotho.iv-phase-mode-reference-predicted.v1",
        "query_sha256":digest,"path_id":q.path_id,"clock_id":q.clock_id,
        "signal_unit":q.signal_unit,"reference_ids":q.reference_ids,"issue_tick":q.issue_tick,
        "target":q.target,"status":null,"result":null});
    let hold = if !q.same_path_qualified
        || !q.cartesian_read_error_qualified
        || !q.spatial_fourth_derivative_qualified
        || q.reads.iter().any(|r| {
            !r.independent_attainment || r.path_id != q.path_id || r.signal_unit != q.signal_unit
        }) {
        Some("hold_unqualified_path_noise_or_spatial_bound")
    } else if !matches!(q.response_contract_ready_tick,Some(t) if t<=q.plan_tick)
        || !q.additive_affine_drift_through_target_qualified
        || (q.slope_per_tick.is_some() && !q.independent_slope_bound_qualified)
    {
        Some("hold_unqualified_additive_drift_or_slope_bound")
    } else if !q.exhaustive_joint_clock_modes_qualified
        || q.modes.iter().any(|m| {
            !m.exact_convex_cell_qualified
                || m.path_id != q.path_id
                || m.clock_id != q.clock_id
                || !matches!(m.qualified_by_tick,Some(t) if t<=q.plan_tick)
        })
        || !q.common_clock_phase_qualified
        || !q.clock_offsets_independent_of_response_nuisances_qualified
        || !matches!(q.clock_contract_ready_tick,Some(t) if t<=q.plan_tick)
    {
        Some("hold_unqualified_clock_support")
    } else if q.clock_id.is_none()
        || q.reads
            .iter()
            .any(|r| r.clock_id != q.clock_id || r.received_tick.is_none())
    {
        Some("hold_missing_clock_or_event_support")
    } else if q
        .reads
        .iter()
        .any(|r| r.achieved.is_none() || r.report.is_none())
    {
        Some("hold_missing_achieved_or_reported_standard")
    } else {
        None
    };
    if let Some(why) = hold {
        out["status"] = json!(why);
        return Ok(out);
    }
    let cells = q
        .modes
        .iter()
        .map(|m| Cell::new(&m.offsets))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let ticks = std::array::from_fn(|i| {
        if i == 4 {
            q.target.tick
        } else {
            q.reads[i].event_tick
        }
    });
    if cells.iter().any(|cell| {
        !cell.chronological(
            ticks,
            std::array::from_fn(|i| q.reads[i].received_tick.unwrap()),
            q.plan_tick,
            q.issue_tick,
            q.valid_ticks,
        )
    }) {
        out["status"] = json!("hold_clock_mode_chronology");
        return Ok(out);
    }
    for (r, x) in q
        .reads
        .iter()
        .zip([[-1, 1], [1, 1], [-q.radius[0], q.radius[1]], q.radius])
    {
        if !same_fraction(r.achieved.unwrap(), x)? {
            out["status"] = json!("hold_unmatched_achieved_level");
            return Ok(out);
        }
    }
    let fam = Family::new(
        q.radius,
        q.errors,
        q.fourth_derivative_abs,
        std::array::from_fn(|i| q.reads[i].report.unwrap()),
        std::array::from_fn(|i| ticks[i]),
        q.slope_per_tick,
    )?;
    let ids: Vec<_> = q.modes.iter().map(|m| m.id.as_str()).collect();
    let (cells, ids) = if let Some(probe) = probe {
        // Check chronology on the entire original family above. A lucky
        // observation must never rehabilitate an inadmissible prior contract.
        let slices = clip(&cells, probe)?;
        let mut retained = Vec::new();
        let mut names = Vec::new();
        let mut records = Vec::new();
        for (id, s) in ids.into_iter().zip(slices) {
            records.push(json!({"id":id,"prior_delta_ticks_cf":s.prior_ticks_cf,
                "retained_delta_ticks_cf":s.retained_ticks_cf,"generators":s.generators.iter().map(|g|json!({
                    "parent_indices":g.parent_indices,"second_weight_cf":g.second_weight_cf
                })).collect::<Vec<_>>()}));
            if let Some(c) = s.cell {
                retained.push(c);
                names.push(id);
            }
        }
        out["conditioning"] =
            json!({"observation_slab_ticks_cf":probe.limits_cf(),"modes":records});
        if retained.is_empty() {
            out["status"] = json!("hold_past_timing_inconsistent_with_all_modes");
            return Ok(out);
        }
        (retained, names)
    } else {
        (cells, ids)
    };
    let p = predict(&fam, &cells, q.target.x, ticks[4], q.target.threshold)?;
    out["status"] = json!(if p.union_cf.is_some() {
        "predicted"
    } else {
        "all_real_support"
    });
    out["result"] = json!({
        "baseline_cf":p.baseline_cf,"weights_cf":p.weights_cf,"support_union_cf":p.union_cf,
        "threshold_attainable":p.threshold_attainable,"decision":p.decision,
        "modes":p.modes.iter().zip(ids).map(|(m,s)|json!({"id":s,
          "sensitivity_ticks_cf":m.sensitivity_cf,"support_cf":m.support_cf,
          "endpoint_witnesses":m.endpoints.as_ref().map(|w|[witness(&w[0]),witness(&w[1])]),
          "threshold_witness":m.threshold_witness.as_ref().map(witness)})).collect::<Vec<_>>()
    });
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unknown phase-mode forecast option".into());
    }
    let raw = read_frozen(Path::new(required(opts, "--input")?))?;
    let v = process(&raw)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&v)?,
    )
}
