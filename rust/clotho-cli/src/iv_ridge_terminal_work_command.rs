//! Apply an externally qualified time-domain functional to the replayed Ridge
//! family. No held file, caller-provided coefficients, substitute clock, or dt.
use super::*;

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Schedule {
    clock_id: String,
    tick_ns: Fraction,
    ticks: Vec<i64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Qualification {
    schedule: Schedule,
    independently_qualified_linear_voltage_and_current: bool,
    independently_qualified_achieved_schedule: bool,
    independently_qualified_joint_residual_box: bool,
}

pub(super) fn run(o: &HashMap<String, String>, joint_charge: bool) -> Result<()> {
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
            "only frozen Ridge issue inputs accepted; no held, duration or coefficient override"
                .into(),
        );
    }
    let dest = Path::new(required(o, "--out")?);
    let (p, issued, f) = publication(o)?;
    let issue_bytes = frozen(o, "--issue")?;
    if serde_json::to_vec(&issued)? != issue_bytes {
        return Err("issued Ridge bridge bytes differ from canonical replay".into());
    }
    let mut out = json!({"schema":"clotho.iv-ridge-terminal-work.v1",
        "status":issued["status"],"issue_sha256":hash(&issue_bytes),"plan_sha256":issued["plan_sha256"],
        "model_sha256":p.model_sha256,"query_sha256":p.query_sha256,"lift_sha256":p.lift_sha256,
        "qualification_sha256":p.qualification_sha256,"owner":p.owner,"spec":p.spec,
        "signal_unit":p.spec.signal_unit,"work_unit":"J","schedule":p.terminal_work,"result":null});
    if joint_charge {
        out["schema"] = json!("clotho.iv-ridge-work-charge.v1");
        out["charge_unit"] = json!("C");
    }
    if let Some(family) = f {
        // Read only the same content-addressed qualification. Even if the
        // certificate pathname changes mid-run, different bytes are refused.
        let bytes = frozen(o, "--qualification")?;
        if hash(&bytes) != p.qualification_sha256 {
            return Err("qualification changed after replay".into());
        }
        let c: super::Qualification = serde_json::from_slice(&bytes)?;
        match (p.terminal_work, c.terminal_work) {
            (Some(s), Some(q)) => {
                if !canonical_shape_id(&s.clock_id)
                    || s.tick_ns[0] <= 0
                    || s.tick_ns[1] <= 0
                    || s.ticks.len() != p.spec.grid.len()
                    || s.ticks.first() != Some(&p.sweep_start_tick)
                    || s.ticks.last() != Some(&p.sweep_end_tick)
                    || s.ticks.windows(2).any(|w| w[0] >= w[1])
                {
                    return Err("schedule must cover each registered knot strictly in acquisition order, at both frozen sweep boundaries".into());
                }
                if s != q.schedule {
                    return Err("the external timing qualification does not match the exact frozen clock, tick scale and acquired grid".into());
                }
                if !q.independently_qualified_achieved_schedule
                    || !q.independently_qualified_linear_voltage_and_current
                    || !q.independently_qualified_joint_residual_box
                    || issued["hard_residual_box_qualified"] != true
                {
                    out["status"] = json!("hold_unqualified_work_schedule_or_residuals");
                } else {
                    let grid: Vec<_> = p
                        .spec
                        .grid
                        .iter()
                        .zip(s.ticks)
                        .map(|(k, t)| (k.bias_uv, t))
                        .collect();
                    // Ridge Spec::check requires ampere targets. Never reinterpret a feature unit as current.
                    if p.spec.signal_unit != "A" {
                        return Err("ampere-valued Ridge targets required".into());
                    }
                    out["status"] = json!("issued");
                    if joint_charge {
                        let points = family.work_charge(&grid, s.tick_ns, false)?;
                        out["result"] = json!({
                            "axes":["work_j","charge_c"],
                            "vertices":points.iter().map(|v| json!({
                                "work_charge_cf":v.work_charge_cf,"gain_zero_cf":v.gain_zero_cf,
                                "currents_cf":v.currents_cf})).collect::<Vec<_>>()
                        });
                    } else {
                        let w = family.terminal_work(&grid, s.tick_ns, false)?;
                        out["result"] = json!({"work_j_cf":w.work_j_cf,"independent_knots_work_j_cf":w.independent_knots_work_j_cf,
                            "coefficients_j_per_signal_cf":w.coefficients_j_per_signal_cf,"witnesses":w.witnesses.iter()
                                .map(|a| json!({"gain_zero_cf":a.gain_zero_cf,"currents_cf":a.currents_cf,"work_j_cf":a.work_j_cf})).collect::<Vec<_>>()});
                    }
                }
            }
            _ => out["status"] = json!("hold_missing_work_schedule_or_qualification"),
        }
    }
    publish(dest, &serde_json::to_vec(&out)?)
}
