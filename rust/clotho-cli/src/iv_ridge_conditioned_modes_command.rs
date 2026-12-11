//! Project the complete joint gain/zero/residual family allowed on EACH clock
//! mode; independence between learned error and elapsed schedule is not assumed.
use super::*;
use clotho_core::iv_curve_plane::conditioned_mode::Atom;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Certificate {
    evidence_sha256: String,
    #[serde(default)]
    independently_qualified_common_bridge_clock: bool,
    #[serde(default)]
    independently_qualified_exhaustive_achieved_schedules: bool,
    #[serde(default)]
    independently_qualified_linear_voltage_and_current: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    gain_zero: [Fraction; 2],
    residual_a: Vec<Fraction>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModeEvidence {
    id: String,
    ticks: Vec<i64>,
    qualified_at_tick: i64,
    valid_through_tick: i64,
    #[serde(default)]
    independently_qualified_exact_joint_convex_support: bool,
    atoms: Vec<Profile>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    schema: String,
    model_sha256: String,
    query_sha256: String,
    lift_sha256: String,
    owner: String,
    protocol_id: String,
    fixture_id: String,
    grid: Vec<Knot>,
    scales_a: Vec<Fraction>,
    radius: Fraction,
    support: Vec<[Fraction; 2]>,
    calibration_owners: Vec<String>,
    clock_id: Option<String>,
    tick_ns: Fraction,
    modes: Vec<ModeEvidence>,
}
#[path = "iv_ridge_held_conditioned_curve_command.rs"]
mod held_curve;
pub(super) fn score(o: &HashMap<String, String>) -> Result<()> {
    held_curve::run(o)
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
                | "--evidence"
                | "--out"
        )
    }) {
        return Err("only issue-bound fit and preregistered mode evidence accepted".into());
    }
    let (_, out, _, _) = replay(o)?;
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
// Return the full joint atoms as well as the published 2D boundary. Different
// full curves may project to the same (work,charge) vertex.
fn replay(o: &HashMap<String, String>) -> Result<(Plan, Value, Option<Family>, Vec<Vec<Atom>>)> {
    let mut retained = Vec::new();
    let (p, issued, family) = publication(o)?;
    let issue = frozen(o, "--issue")?;
    if serde_json::to_vec(&issued)? != issue {
        return Err("issue bytes differ from canonical fit and plan replay".into());
    }
    let raw = frozen(o, "--evidence")?;
    let digest = hash(&raw);
    let mut out = json!({"schema":"clotho.iv-ridge-conditioned-work-charge.v1","owner":p.owner,
        "spec":p.spec,"issue_sha256":hash(&issue),"plan_sha256":issued["plan_sha256"],
        "qualification_sha256":p.qualification_sha256,"evidence_sha256":digest,
        "model_sha256":p.model_sha256,"query_sha256":p.query_sha256,"lift_sha256":p.lift_sha256,
        "work_unit":"J","charge_unit":"C","status":issued["status"],"result":null});
    if let Some(ref f) = family {
        let c_raw = frozen(o, "--qualification")?;
        if hash(&c_raw) != p.qualification_sha256 {
            return Err("qualification changed after source replay".into());
        }
        let c: Qualification = serde_json::from_slice(&c_raw)?;
        if p.terminal_work.is_some() || c.terminal_work.is_some() || c.timing_modes.is_some() {
            return Err(
                "do not mix conditional, unconditional or single-clock qualifications".into(),
            );
        }
        if let (Some(m), Some(cert)) = (&p.timing_modes, &c.conditioned_modes) {
            timing_modes::valid_shape(&p, m)?;
            if cert.evidence_sha256 != digest {
                return Err("conditional evidence digest differs from frozen qualification".into());
            }
            let e: Evidence = serde_json::from_slice(&raw)?;
            if e.schema != "clotho.iv-ridge-conditioned-modes-evidence.v1"
                || e.model_sha256 != p.model_sha256
                || e.query_sha256 != p.query_sha256
                || e.lift_sha256 != p.lift_sha256
                || e.owner != p.owner
                || e.protocol_id != p.spec.protocol_id
                || e.fixture_id != p.spec.fixture_id
                || e.grid != p.spec.grid
                || e.scales_a != p.scales_a
                || e.radius != p.radius
                || e.support != c.support
                || e.calibration_owners != c.calibration_owners
                || e.tick_ns != m.time_support.tick_ns
                || matches!((&e.clock_id,&m.time_support.clock_id),(Some(a),Some(b)) if a!=b)
                || e.modes.len() != m.time_support.schedules.len()
                || e.modes
                    .iter()
                    .zip(&m.time_support.schedules)
                    .any(|(a, b)| a.id != b.id || a.ticks != b.ticks)
            {
                return Err("conditional evidence does not match model, owner, route, clock, ordered schedule labels, calibration or outer box".into());
            }
            if issued["hard_residual_box_qualified"] != true
                || e.clock_id.is_none()
                || m.time_support.clock_id.is_none()
                || !cert.independently_qualified_common_bridge_clock
                || !cert.independently_qualified_exhaustive_achieved_schedules
                || !cert.independently_qualified_linear_voltage_and_current
                || e.modes
                    .iter()
                    .any(|v| !v.independently_qualified_exact_joint_convex_support)
            {
                out["status"] = json!("hold_unqualified_conditional_timing_or_curve_support");
            } else if m.registered_tick < p.design_frozen_tick
                || m.registered_tick >= p.issue_tick
                || e.modes.iter().any(|v| {
                    v.qualified_at_tick < p.design_frozen_tick
                        || v.qualified_at_tick >= p.issue_tick
                        || v.valid_through_tick < p.sweep_end_tick
                        || v.qualified_at_tick > c.qualified_at_tick
                })
            {
                out["status"] = json!("hold_conditional_evidence_chronology");
            } else {
                let mut modes = Vec::new();
                let mut ids = Vec::new();
                for z in e.modes {
                    let grid = p
                        .spec
                        .grid
                        .iter()
                        .zip(&z.ticks)
                        .map(|(k, &t)| (k.bias_uv, t))
                        .collect::<Vec<_>>();
                    let atoms = z
                        .atoms
                        .into_iter()
                        .map(|a| Atom {
                            gain_zero: a.gain_zero,
                            residual_a: a.residual_a,
                        })
                        .collect::<Vec<_>>();
                    let v = f.conditioned_work_charge(&grid, e.tick_ns, &atoms, m.target_j_c)?;
                    if v.mode.witness.is_some() {
                        ids.push(z.id.clone());
                    }
                    let vertices=v.mode.vertices.iter().zip(&v.atom_indices).map(|(u,&i)|json!({"atom_index":i,
                        "work_charge_cf":u.work_charge_cf,"gain_zero_cf":u.gain_zero_cf,"currents_cf":u.currents_cf})).collect::<Vec<_>>();
                    let witness=v.mode.witness.map(|w| json!({
                        "atom_weights_cf":w.weights_cf.into_iter().map(|(i,x)|(v.atom_indices[i],x)).collect::<Vec<_>>(),
                        "gain_zero_cf":w.gain_zero_cf,"currents_cf":w.currents_cf}));
                    modes.push(json!({"id":z.id,"ticks":z.ticks,"atom_count":atoms.len(),"vertices":vertices,"witness":witness}));
                    retained.push(atoms);
                }
                out["status"] = json!("issued");
                out["result"] = json!({"clock_id":e.clock_id,"tick_ns":e.tick_ns,"target_j_c":m.target_j_c,
                    "attainable":!ids.is_empty(),"attaining_mode_ids":ids,"modes":modes});
            }
        } else {
            out["status"] = json!("hold_missing_conditioned_plan_or_evidence_declaration");
        }
    }
    Ok((p, out, family, retained))
}
