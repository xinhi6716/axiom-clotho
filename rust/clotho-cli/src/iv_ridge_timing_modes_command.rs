//! Disjunctive timing action on a replayed, row-free Ridge forecast.
use super::*;
use clotho_core::iv_work_charge_modes::{MAX_KNOTS, MAX_MODES};
use std::collections::BTreeSet;

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Schedule {
    pub(super) id: String,
    pub(super) ticks: Vec<i64>,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct TimeSupport {
    pub(super) clock_id: Option<String>,
    pub(super) tick_ns: Fraction,
    pub(super) schedules: Vec<Schedule>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PlanModes {
    pub(super) registered_tick: i64,
    pub(super) time_support: TimeSupport,
    pub(super) target_j_c: [Fraction; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ModeCertificate {
    model_sha256: String,
    query_sha256: String,
    lift_sha256: String,
    owner: String,
    scales_a: Vec<Fraction>,
    radius: Fraction,
    support: Vec<[Fraction; 2]>,
    time_support: TimeSupport,
    #[serde(default)]
    independently_qualified_common_bridge_clock: bool,
    independently_qualified_exhaustive_achieved_schedules: bool,
    independently_qualified_linear_voltage_and_current: bool,
    independently_qualified_full_curve_family_for_each_schedule: bool,
}

pub(super) fn valid_shape(p: &Plan, m: &PlanModes) -> Result<()> {
    let s = &m.time_support;
    let mut ids = BTreeSet::new();
    let mut scheds = BTreeSet::new();
    if !(1..=MAX_MODES).contains(&s.schedules.len())
        || !(4..=MAX_KNOTS).contains(&p.spec.grid.len())
        || s.clock_id
            .as_deref()
            .map_or(false, |k| !canonical_shape_id(k))
        || s.tick_ns[0] <= 0
        || s.tick_ns[1] <= 0
        || m.target_j_c.iter().any(|v| v[1] <= 0)
        || s.schedules.iter().any(|v| {
            !canonical_shape_id(&v.id)
                || !ids.insert(v.id.as_str())
                || !scheds.insert(&v.ticks)
                || v.ticks.len() != p.spec.grid.len()
                || v.ticks.first() != Some(&p.sweep_start_tick)
                || v.ticks.last() != Some(&p.sweep_end_tick)
                || v.ticks.windows(2).any(|p| p[0] >= p[1])
        })
    {
        return Err("require positive clock scale, rational J/C target and 1..8 distinct complete clock modes on 4..16 ordered knots with frozen sweep boundaries".into());
    }
    Ok(())
}

pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--artifact"
                | "--query"
                | "--lift"
                | "--plan"
                | "--qualification"
                | "--issue"
                | "--out"
        )
    }) {
        return Err(
            "only issue-bound Ridge sources; no timing, metric, current or outcome override".into(),
        );
    }
    let (p, issued, family) = publication(o)?;
    let bytes = frozen(o, "--issue")?;
    if serde_json::to_vec(&issued)? != bytes {
        return Err("issued Ridge bridge bytes differ from canonical replay".into());
    }
    let mut out = json!({"schema":"clotho.iv-ridge-work-charge-modes.v1",
        "issue_sha256":hash(&bytes),"plan_sha256":issued["plan_sha256"],
        "model_sha256":p.model_sha256,"query_sha256":p.query_sha256,"lift_sha256":p.lift_sha256,
        "qualification_sha256":p.qualification_sha256,"owner":p.owner,"spec":p.spec,
        "work_unit":"J","charge_unit":"C","status":issued["status"],"result":null});
    if let Some(f) = family {
        let bytes = frozen(o, "--qualification")?;
        if hash(&bytes) != p.qualification_sha256 {
            return Err("qualification changed after replay".into());
        }
        let c: super::Qualification = serde_json::from_slice(&bytes)?;
        if p.terminal_work.is_some() || c.terminal_work.is_some() {
            return Err(
                "single attained clock contract must not coexist with disjunctive clocks".into(),
            );
        }
        match (&p.timing_modes, c.timing_modes) {
            (Some(m), Some(k)) => {
                valid_shape(&p, m)?;
                if k.model_sha256 != p.model_sha256
                    || k.query_sha256 != p.query_sha256
                    || k.lift_sha256 != p.lift_sha256
                    || k.owner != p.owner
                    || k.scales_a != p.scales_a
                    || k.radius != p.radius
                    || k.support != c.support
                    || k.time_support.schedules != m.time_support.schedules
                    || k.time_support.tick_ns != m.time_support.tick_ns
                    || matches!((&k.time_support.clock_id,&m.time_support.clock_id),(Some(a),Some(b)) if a != b)
                {
                    return Err("mode certificate must match the frozen forecast, ordered hard box, calibration hull and full ordered time support".into());
                }
                if m.time_support.clock_id.is_none()
                    || k.time_support.clock_id.is_none()
                    || !k.independently_qualified_common_bridge_clock
                    || issued["hard_residual_box_qualified"] != true
                    || !k.independently_qualified_exhaustive_achieved_schedules
                    || !k.independently_qualified_linear_voltage_and_current
                    || !k.independently_qualified_full_curve_family_for_each_schedule
                {
                    out["status"] = json!("hold_unqualified_timing_or_conditional_curve_family");
                } else if m.registered_tick < p.design_frozen_tick
                    || m.registered_tick >= p.issue_tick
                {
                    out["status"] = json!("hold_late_timing_design");
                } else {
                    let mut modes = Vec::new();
                    let mut ids = Vec::new();
                    for s in &m.time_support.schedules {
                        let grid = p
                            .spec
                            .grid
                            .iter()
                            .zip(&s.ticks)
                            .map(|(k, &t)| (k.bias_uv, t))
                            .collect::<Vec<_>>();
                        let mode = f.work_charge_mode_target(
                            &grid,
                            m.time_support.tick_ns,
                            false,
                            m.target_j_c,
                        )?;
                        if mode.witness.is_some() {
                            ids.push(&s.id);
                        }
                        modes.push(json!({"id":s.id,"ticks":s.ticks,
                            "vertices":mode.vertices.iter().map(|v|json!({"work_charge_cf":v.work_charge_cf,
                                "gain_zero_cf":v.gain_zero_cf,"currents_cf":v.currents_cf})).collect::<Vec<_>>(),
                            "witness":mode.witness.map(|w|json!({"vertex_weights_cf":w.weights_cf,
                                "gain_zero_cf":w.gain_zero_cf,"currents_cf":w.currents_cf}))}));
                    }
                    out["status"] = json!("issued");
                    out["result"] = json!({"clock_id":m.time_support.clock_id,"tick_ns":m.time_support.tick_ns,
                        "target_j_c":m.target_j_c,"attainable":!ids.is_empty(),"attaining_mode_ids":ids,"modes":modes});
                }
            }
            _ => out["status"] = json!("hold_missing_timing_modes_or_qualification"),
        }
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
