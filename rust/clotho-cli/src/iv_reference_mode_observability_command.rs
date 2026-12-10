//! Conditional forecast of one fixture term, never a fifth DUT reading.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_reference_mode_observability::{
    fifth_fixture_support, timing_eligible, Fraction as F, Support,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Clock {
    origin_s: F,
    spacing_s: F,
    calibration_frozen_s: F,
    as_of_s: F,
    reference_ticks: [u8; 2],
    attained_reference_s: [F; 2],
    received_reference_s: [F; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Transfer {
    rates_per_tick: [F; 2],
    monitor_loadings: [[F; 2]; 2],
    fifth_loading: [F; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Qualifications {
    independently_calibrated_modes_and_loadings: bool,
    common_amplitudes_and_offset_correction: bool,
    achieved_point_grid_and_same_plane: bool,
    known_timing_and_provenance: bool,
    joint_reference_bounds: bool,
}
impl Qualifications {
    fn eligible(&self) -> bool {
        self.independently_calibrated_modes_and_loadings
            && self.common_amplitudes_and_offset_correction
            && self.achieved_point_grid_and_same_plane
            && self.known_timing_and_provenance
            && self.joint_reference_bounds
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet {
    schema: String,
    case_id: String,
    signal_unit: String,
    read_ids: [String; 2],
    qualifications: Qualifications,
    clock: Option<Value>,
    transfer: Option<Value>,
    reference_truth_bands: Option<Value>,
}
fn score(p: Packet) -> Result<Value> {
    if p.schema != "clotho.iv-two-mode-reference-query.v1"
        || !valid_id(&p.case_id)
        || !matches!(p.signal_unit.as_str(), "A" | "V")
        || p.read_ids.iter().any(|id| !valid_id(id))
    {
        return Err("expected two-mode reference query schema, A/V and valid IDs".into());
    }
    let mut v = json!({"schema":"clotho.iv-two-mode-reference-result.v1","case_id":p.case_id,
        "signal_unit":p.signal_unit,"status":null,"reference_rank":null,"fifth_fixture_bounds_cf":null,"amplitude_null_direction_cf":null,
        "scope":"Conditional additive fixture term at the registered fifth point only. No fifth DUT value, attribution, material transfer, or authentication of time; true joint reference bands and calibrated transfers are supplied."});
    let hold = if !p.qualifications.eligible() {
        Some("hold_unqualified_reference_transfer")
    } else if p.read_ids[0] == p.read_ids[1] {
        Some("hold_repeated_acquisition_identity")
    } else if p.clock.is_none() {
        Some("hold_unknown_clock")
    } else {
        None
    };
    if let Some(s) = hold {
        v["status"] = json!(s);
        return Ok(v);
    }
    let c: Clock = serde_json::from_value(p.clock.unwrap())?;
    if !timing_eligible(
        c.origin_s,
        c.spacing_s,
        c.reference_ticks,
        c.attained_reference_s,
        c.received_reference_s,
        c.calibration_frozen_s,
        c.as_of_s,
    )? {
        v["status"] = json!("hold_misaligned_or_out_of_time");
        return Ok(v);
    }
    let (Some(t),Some(b))=(p.transfer,p.reference_truth_bands) else {v["status"]=json!("hold_missing_transfer_or_read"); return Ok(v); };
    let t: Transfer = serde_json::from_value(t)?;
    let support = fifth_fixture_support(
        t.rates_per_tick,
        c.reference_ticks,
        t.monitor_loadings,
        t.fifth_loading,
        serde_json::from_value(b)?,
    )?;
    match support {
        Support::Empty { rank } => {
            v["status"] = json!("incompatible_reference_bands");
            v["reference_rank"] = json!(rank);
        }
        Support::Bounded { rank, fixture_cf } => {
            v["status"] = json!("bounded_fixture_at_fifth");
            v["reference_rank"] = json!(rank);
            v["fifth_fixture_bounds_cf"] = json!(fixture_cf);
        }
        Support::Unbounded {
            rank,
            null_direction_cf,
        } => {
            v["status"] = json!("unbounded_fixture_at_fifth");
            v["reference_rank"] = json!(rank);
            v["amplitude_null_direction_cf"] = json!(null_direction_cf);
        }
    }
    Ok(v)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected two-mode reference option".into());
    }
    let p = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&score(p)?)?,
    )
}
