//! A prediction from two immutable, separately replayed curve issues; no held currents.
use super::*;
use clotho_core::iv_curve_plane::paired_gain_area::PairedAreaWitness;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Contract {
    arm_index: usize,
    policy: Policy,
}
#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Policy {
    pair_id: String,
    clock_id: String,
    transfer_epoch_id: String,
    history_ids: [String; 2],
    arm_payload_sha256: [String; 2],
    reference_sha256: String,
    registered_tick: i64,
    pair_issue_tick: i64,
    common_gain_zero_qualified: bool,
    joint_residual_box_qualified: bool,
    repeat_voltage_grid_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    schema: String,
    reference_id: String,
    protocol_id: String,
    fixture_id: String,
    clock_id: String,
    transfer_epoch_id: String,
    measured_tick: i64,
    valid_through_tick: i64,
    terminal_voltage_qualified: bool,
    grid: Vec<Knot>,
}
struct Arm {
    plan: Plan,
    family: Family,
    ph: String,
    ih: String,
    body: String,
}
fn read(o: &HashMap<String, String>, k: &str) -> Result<Vec<u8>> {
    let p = Path::new(required(o, k)?);
    if !p.symlink_metadata()?.is_file() {
        return Err("expected regular frozen input".into());
    }
    read_frozen(p)
}
fn arm(o: &HashMap<String, String>, pk: &str, ik: &str) -> Result<Arm> {
    let raw = read(o, pk)?;
    // Strongly typed parsing rejects duplicated fields before the canonical
    // Value pass. All JSON fields in accepted plans are integer/string/bool/null.
    let plan: Plan = serde_json::from_slice(&raw)?;
    let family = plan.check()?;
    let ph = sha(&raw);
    let ib = read(o, ik)?;
    if ib != serde_json::to_vec(&issue(&plan, &family, &ph))? {
        return Err("single-arm issue differs from deterministic frozen-plan replay".into());
    }
    let mut v: Value = serde_json::from_slice(&raw)?;
    v.as_object_mut()
        .ok_or("expected object plan")?
        .remove("paired_area_contract");
    Ok(Arm {
        plan,
        family,
        ph,
        ih: sha(&ib),
        body: sha(&serde_json::to_vec(&v)?),
    })
}
fn witness(w: &PairedAreaWitness) -> Value {
    json!({"pair_cf":w.pair_cf,"h1_currents_cf":w.h1_currents_cf,
        "h2_currents_cf":w.h2_currents_cf,"contrast_cf":w.contrast_cf})
}
pub(crate) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--input" | "--h1-plan" | "--h1-issue" | "--h2-plan" | "--h2-issue" | "--out"
        )
    }) {
        return Err("unknown paired gain-area option; no target currents accepted".into());
    }
    let a = arm(o, "--h1-plan", "--h1-issue")?;
    let b = arm(o, "--h2-plan", "--h2-issue")?;
    let raw = read(o, "--input")?;
    let rh = sha(&raw);
    let reference: Reference = serde_json::from_slice(&raw)?;
    if reference.schema != "clotho.iv-paired-gain-grid-reference.v1"
        || !canonical_shape_id(&reference.reference_id)
    {
        return Err("invalid independent terminal voltage reference".into());
    }
    let p = &a.plan;
    let q = &b.plan;
    if p.owner != q.owner
        || p.protocol_id != q.protocol_id
        || p.fixture_id != q.fixture_id
        || p.signal_unit != q.signal_unit
        || p.grid != q.grid
        || p.fixture_id != reference.fixture_id
        || p.protocol_id != reference.protocol_id
        || reference.grid != p.grid
    {
        return Err("both arms and reference need the same terminal protocol, fixture, and ordered voltage grid; arms need same owner and unit".into());
    }
    // Preserve every measured branch boundary; the projector checks closure before prediction.
    let mut g = Vec::with_capacity(p.grid.len());
    let mut br = 0usize;
    for (i, k) in p.grid.iter().enumerate() {
        if i > 0 && k.branch != p.grid[i - 1].branch {
            br += 1;
        }
        g.push((br, k.bias_uv));
    }
    let output = Path::new(required(o, "--out")?);
    let mut j = json!({"schema":"clotho.iv-paired-gain-area-prediction.v1","status":"hold_missing_paired_preregistration",
        "owner":p.owner,"fixture_id":p.fixture_id,"protocol_id":p.protocol_id,
        "h1_plan_sha256":a.ph,"h2_plan_sha256":b.ph,"h1_issue_sha256":a.ih,"h2_issue_sha256":b.ih,
        "reference_sha256":rh,"reference_id":reference.reference_id,"pair_id":null,"history_ids":null,"pair_issue_tick":null,
        "area_unit":format!("{}*V",p.signal_unit),"sign":null,"weights_v_cf":null,"shared_bounds_cf":null,
        "separate_gain_zero_bounds_cf":null,"joint_witnesses":null,
        "semantics":"H2_minus_H1_signed_polygonal_integral_IdV_conditional_on_registered_terminal_grid_not_energy"});
    if let (Some(c), Some(d)) = (&p.paired_area_contract, &q.paired_area_contract) {
        let s = &c.policy;
        if c.arm_index != 0
            || d.arm_index != 1
            || s != &d.policy
            || ![
                &s.pair_id,
                &s.clock_id,
                &s.transfer_epoch_id,
                &s.history_ids[0],
                &s.history_ids[1],
            ]
            .iter()
            .all(|id| canonical_shape_id(id))
            || s.history_ids[0] == s.history_ids[1]
            || s.arm_payload_sha256[0] != a.body
            || s.arm_payload_sha256[1] != b.body
            || a.body == b.body
            || s.reference_sha256 != rh
            || reference.clock_id != s.clock_id
            || reference.transfer_epoch_id != s.transfer_epoch_id
        {
            return Err("both issues must preregister the same oriented distinct arms, exact source payloads, clock, epoch and terminal-reference bytes".into());
        }
        j["pair_id"] = json!(s.pair_id);
        j["history_ids"] = json!(s.history_ids);
        j["pair_issue_tick"] = s.pair_issue_tick.into();
        let status = if p.status() != "issued" {
            p.status()
        } else if q.status() != "issued" {
            q.status()
        } else if !(s.common_gain_zero_qualified
            && s.joint_residual_box_qualified
            && s.repeat_voltage_grid_qualified
            && reference.terminal_voltage_qualified)
        {
            "hold_uncertified_paired_transfer"
        } else if !(reference.measured_tick <= s.registered_tick
            && s.registered_tick <= p.design_frozen_tick.min(q.design_frozen_tick)
            && p.issue_tick.max(q.issue_tick) <= s.pair_issue_tick
            && s.pair_issue_tick < p.sweep_start_tick.min(q.sweep_start_tick)
            && (p.sweep_end_tick <= q.sweep_start_tick || q.sweep_end_tick <= p.sweep_start_tick)
            && p.sweep_end_tick.max(q.sweep_end_tick)
                <= p.valid_through_tick
                    .min(q.valid_through_tick)
                    .min(reference.valid_through_tick))
        {
            "hold_ineligible_paired_clock"
        } else if a.family.support() != b.family.support() {
            "hold_unequal_transfer_support"
        } else {
            "predicted"
        };
        j["status"] = status.into();
        if status == "predicted" {
            let v = a.family.paired_gain_area(&b.family, &g)?;
            j["weights_v_cf"] = json!(v.weights_v_cf);
            j["shared_bounds_cf"] = json!(v.shared_bounds_cf);
            j["separate_gain_zero_bounds_cf"] = json!(v.separate_gain_zero_bounds_cf);
            j["sign"] = v.sign.into();
            j["joint_witnesses"] = json!(v.joint_witnesses.iter().map(witness).collect::<Vec<_>>());
        }
    }
    publish(output, &serde_json::to_vec(&j)?)
}
