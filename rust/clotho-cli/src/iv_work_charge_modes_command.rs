//! Multimode elapsed-time envelope of signed work and charge.
use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot as GridKnot},
    iv_shared_lead_tree_score::read_frozen,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_affine_gain_target::Fraction,
    iv_work_charge_modes::{self, CurveKnot},
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    origin: Fraction,
    gain_loading: Fraction,
    zero_loading: Fraction,
    residual_radius: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Schedule {
    id: String,
    route: String,
    clock: Option<String>,
    ready_tick: i64,
    achieved_timing_support_qualified: bool,
    elapsed_ticks: Vec<i64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    owner: String,
    route: String,
    clock: Option<String>,
    signal_unit: String,
    grid: Vec<GridKnot>,
    rows: Vec<Row>,
    support: Vec<[Fraction; 2]>,
    tick_ns: Fraction,
    frozen_tick: i64,
    support_ready_tick: i64,
    issue_tick: i64,
    target_not_before_tick: i64,
    same_path_hard_residual_box_qualified: bool,
    exhaustive_elapsed_modes_qualified: bool,
    linear_segments_and_dwell_invariant_curve_family_qualified: bool,
    schedules: Vec<Schedule>,
    design_target_j_c: [Fraction; 2],
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unknown timing modes option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&raw)?;
    let id = |s: &str| {
        !s.is_empty()
            && s.len() <= 64
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    };
    let mut ids = BTreeSet::new();
    if q.schema != "clotho.iv-work-charge-modes-query.v1"
        || !id(&q.owner)
        || !id(&q.route)
        || q.clock.as_deref().map_or(false, |s| !id(s))
        || !matches!(q.signal_unit.as_str(), "A" | "uA")
        || q.rows.len() != q.grid.len()
        || !(4..=iv_work_charge_modes::MAX_KNOTS).contains(&q.rows.len())
        || !(1..=iv_work_charge_modes::MAX_MODES).contains(&q.schedules.len())
        || !(1..=iv_work_charge_modes::MAX_CAL_VERTICES).contains(&q.support.len())
        || q.schedules.iter().any(|s| {
            !id(&s.id)
                || !id(&s.route)
                || s.clock.as_deref().map_or(false, |s| !id(s))
                || !ids.insert(s.id.as_str())
        })
    {
        return Err("invalid schema, labels, signal unit, grid, or repeated timing mode id".into());
    }
    check_signed_grid(&q.grid)?;
    let rows = q
        .rows
        .iter()
        .zip(&q.grid)
        .map(|(r, k)| CurveKnot {
            bias_uv: k.bias_uv,
            origin: r.origin,
            gain_loading: r.gain_loading,
            zero_loading: r.zero_loading,
            residual_radius: r.residual_radius,
        })
        .collect::<Vec<_>>();
    let elapsed = q
        .schedules
        .iter()
        .map(|s| s.elapsed_ticks.clone())
        .collect::<Vec<_>>();
    iv_work_charge_modes::validate(&q.support, &rows, &elapsed, q.tick_ns, q.design_target_j_c)?;
    let mut v = json!({"schema":"clotho.iv-work-charge-modes-issued.v1","query_sha256":format!("{:x}",Sha256::digest(&raw)),
        "owner":q.owner,"route":q.route,"clock":q.clock,"grid":q.grid,"signal_unit":q.signal_unit,"time_per_tick_ns":q.tick_ns,
        "issue_tick":q.issue_tick,"target_not_before_tick":q.target_not_before_tick,"design_target_j_c":q.design_target_j_c,
        "status":null,"attainable":null,"modes":null});
    if q.clock.is_none()
        || !q.same_path_hard_residual_box_qualified
        || !q.exhaustive_elapsed_modes_qualified
        || !q.linear_segments_and_dwell_invariant_curve_family_qualified
        || q.schedules.iter().any(|s| {
            !s.achieved_timing_support_qualified || s.route != q.route || s.clock != q.clock
        })
    {
        v["status"] = json!("hold_unqualified_path_timing_or_history");
    } else if !(q.frozen_tick <= q.support_ready_tick
        && q.support_ready_tick < q.issue_tick
        && q.issue_tick < q.target_not_before_tick
        && q.schedules
            .iter()
            .all(|s| q.frozen_tick <= s.ready_tick && s.ready_tick < q.issue_tick))
    {
        v["status"] = json!("hold_ineligible_chronology");
    } else {
        let r = iv_work_charge_modes::predict(
            &q.support,
            &rows,
            &elapsed,
            q.tick_ns,
            q.signal_unit == "uA",
            q.design_target_j_c,
        )?;
        v["status"] = json!("issued");
        v["attainable"] = json!(r.iter().any(|m| m.witness.is_some()));
        v["modes"]=json!(r.iter().zip(&q.schedules).map(|(m,s)|json!({
            "id":s.id, "elapsed_ticks":s.elapsed_ticks,
            "vertices":m.vertices.iter().map(|v| json!({"work_charge_cf":v.work_charge_cf,"gain_zero_cf":v.gain_zero_cf,"currents_cf":v.currents_cf})).collect::<Vec<_>>(),
            "witness":m.witness.as_ref().map(|w|json!({"vertex_weights_cf":w.weights_cf,"gain_zero_cf":w.gain_zero_cf,"currents_cf":w.currents_cf}))
        })).collect::<Vec<_>>());
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
