use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_center_standard::same_fraction,
    iv_common_decay_contrast::{Band, Fraction},
    iv_spacetime_reference_band::Family,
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
pub(super) struct Read {
    pub(super) reference_id: String,
    pub(super) path_id: String,
    pub(super) clock_id: Option<String>,
    pub(super) signal_unit: String,
    pub(super) event_tick: i64,
    received_tick: Option<i64>,
    independent_attainment: bool,
    achieved: Option<Fraction>,
    report: Option<Fraction>,
}
#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Target {
    pub(super) x: Fraction,
    pub(super) tick: i64,
    pub(super) threshold: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    pub(super) path_id: String,
    pub(super) clock_id: Option<String>,
    pub(super) signal_unit: String,
    reference_ids: [String; 4],
    pub(super) plan_tick: i64,
    pub(super) issue_tick: i64,
    pub(super) valid_ticks: [i64; 2],
    same_path_qualified: bool,
    cartesian_read_error_qualified: bool,
    spatial_fourth_derivative_qualified: bool,
    #[serde(default)]
    additive_affine_drift_through_target_qualified: bool,
    #[serde(default)]
    pub(super) independent_slope_bound_qualified: bool,
    #[serde(default)]
    read_and_target_clock_ticks_exact_qualified: bool,
    pub(super) slope_per_tick: Option<Band>,
    radius: Fraction,
    errors: [Fraction; 4],
    fourth_derivative_abs: Fraction,
    pub(super) targets: Vec<Target>,
    pub(super) reads: [Read; 4],
}
pub(super) fn prepare(
    o: &HashMap<String, String>,
    schema: &str,
) -> Result<(Query, Value, Option<Family>)> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unexpected spacetime reference option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    prepare_query(serde_json::from_slice(&raw)?, &raw, schema)
}
pub(super) fn prepare_query(
    q: Query,
    raw: &[u8],
    schema: &str,
) -> Result<(Query, Value, Option<Family>)> {
    if q.schema != schema
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || !valid_id(&q.path_id)
        || q.clock_id.as_ref().map_or(false, |c| !valid_id(c))
        || q.reference_ids.iter().any(|s| !valid_id(s))
        || q.reference_ids.iter().collect::<BTreeSet<_>>().len() != 4
        || q.reads
            .iter()
            .zip(&q.reference_ids)
            .any(|(i, r)| i.reference_id != *r)
        || !(1..=64).contains(&q.targets.len())
        || q.radius[0] <= 0
        || q.radius[0] >= q.radius[1]
    {
        return Err("schema, route, A/V unit, 4 registered references in node order and 1..64 targets required".into());
    }
    let mut why = None;
    let [lo, hi] = q.valid_ticks;
    if !q.same_path_qualified
        || !q.cartesian_read_error_qualified
        || !q.spatial_fourth_derivative_qualified
        || q.reads.iter().any(|r| {
            !r.independent_attainment || r.path_id != q.path_id || r.signal_unit != q.signal_unit
        })
    {
        why = Some("hold_unqualified_path_noise_or_spatial_bound");
    } else if !q.additive_affine_drift_through_target_qualified
        || (q.slope_per_tick.is_some() && !q.independent_slope_bound_qualified)
    {
        why = Some("hold_unqualified_additive_drift_or_slope_bound");
    } else if !q.read_and_target_clock_ticks_exact_qualified {
        why = Some("hold_unqualified_exact_clock_attainment");
    } else if q.clock_id.is_none()
        || lo > hi
        || q.plan_tick >= q.issue_tick
        || !((lo..=hi).contains(&q.issue_tick))
        || q.targets
            .iter()
            .any(|t| t.tick < q.issue_tick || t.tick > hi)
        || q.reads
            .iter()
            .map(|r| r.event_tick)
            .collect::<BTreeSet<_>>()
            .len()
            != 4
        || q.reads.iter().any(|r| {
            r.clock_id != q.clock_id
                || r.event_tick <= q.plan_tick
                || !(lo..=hi).contains(&r.event_tick)
                || !matches!(r.received_tick,Some(t) if r.event_tick<=t && t<q.issue_tick)
        })
    {
        why = Some("hold_unqualified_clock_or_chronology");
    } else if q
        .reads
        .iter()
        .any(|r| r.report.is_none() || r.achieved.is_none())
    {
        why = Some("hold_missing_achieved_or_reported_standard");
    } else {
        for (r, x) in q
            .reads
            .iter()
            .zip([[-1, 1], [1, 1], [-q.radius[0], q.radius[1]], q.radius])
        {
            if !same_fraction(r.achieved.unwrap(), x)? {
                why = Some("hold_unmatched_achieved_level");
                break;
            }
        }
    }
    let o = json!({"query_sha256":format!("{:x}",Sha256::digest(raw)),"path_id":q.path_id,"clock_id":q.clock_id,"signal_unit":q.signal_unit,
   "reference_ids":q.reference_ids,"issue_tick":q.issue_tick,"targets":q.targets,"status":why.unwrap_or("predicted"),"result":null});
    let f = if why.is_none() {
        Some(Family::new(
            q.radius,
            q.errors,
            q.fourth_derivative_abs,
            std::array::from_fn(|i| q.reads[i].report.unwrap()),
            std::array::from_fn(|i| q.reads[i].event_tick),
            q.slope_per_tick,
        )?)
    } else {
        None
    };
    Ok((q, o, f))
}
pub(super) fn publish(o: &HashMap<String, String>, v: &Value) -> Result<()> {
    create_file(Path::new(required(o, "--out")?), &serde_json::to_vec(v)?)
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    let (q, mut v, f) = prepare(o, "clotho.iv-spacetime-reference-band.v1")?;
    v["schema"] = json!("clotho.iv-spacetime-reference-band-predicted.v1");
    evaluate(&q, &mut v, f)?;
    publish(o, &v)
}
pub(super) fn evaluate(q: &Query, v: &mut Value, f: Option<Family>) -> Result<()> {
    if let Some(f) = f {
        let rows = q
            .targets
            .iter()
            .map(|t| f.point(t.x, t.tick, t.threshold))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if rows.iter().all(|t| t.support_cf.is_none()) {
            v["status"] = json!("hold_unbounded_uncancelled_drift");
        } else if rows.iter().any(|t| t.support_cf.is_none()) {
            v["status"] = json!("partially_predicted");
        }
        v["result"]=json!(rows.into_iter().map(|t|json!({"baseline_cf":t.baseline_cf,"sensitivity_ticks_cf":t.sensitivity_ticks_cf,
       "noise_cf":t.noise_cf,"spatial_remainder_cf":t.spatial_remainder_cf,"support_cf":t.support_cf,"decision":t.decision,
       "witnesses":t.witnesses.map(|a|a.map(|w|json!({"slope_per_tick_cf":w.slope_per_tick_cf,"read_errors_cf":w.read_errors_cf,
       "quartic_coefficient_cf":w.quartic_coefficient_cf})))
    })).collect::<Vec<_>>());
    }
    Ok(())
}
