//! Forecast a same-load, offset-corrected reference value only (never a DUT).
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_banded_two_mode_reference::{
    fifth_fixture_support, Endpoint, Fraction, Support,
};
use clotho_core::iv_reference_mode_observability::timing_eligible;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Clock {
    origin_s: Fraction,
    spacing_s: Fraction,
    calibration_frozen_s: Fraction,
    as_of_s: Fraction,
    reference_ticks: [u8; 2],
    attained_reference_s: [Fraction; 2],
    received_reference_s: [Fraction; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Qualifications {
    independently_calibrated_disjoint_rate_bands: Option<bool>,
    common_same_loading_and_offset_corrected: Option<bool>,
    known_achieved_points_same_plane: Option<bool>,
    known_timing_and_provenance: Option<bool>,
    joint_cartesian_rate_and_reference_bounds: Option<bool>,
}
impl Qualifications {
    fn qualified(&self) -> bool {
        [
            self.independently_calibrated_disjoint_rate_bands,
            self.common_same_loading_and_offset_corrected,
            self.known_achieved_points_same_plane,
            self.known_timing_and_provenance,
            self.joint_cartesian_rate_and_reference_bounds,
        ]
        .iter()
        .all(|q| *q == Some(true))
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    signal_unit: String,
    read_ids: [String; 2],
    qualifications: Option<Qualifications>,
    clock: Option<Value>,
    rate_bands: Option<Value>,
    reference_truth_bands: Option<Value>,
}
fn witness(w: &Endpoint) -> Value {
    json!({"rates_cf":w.rates_cf,"reference_cf":w.reference_cf,"amplitudes_cf":w.amplitudes_cf,
           "fifth_fixture_cf":w.fifth_fixture_cf})
}
fn contains_unknown(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Array(a) => a.iter().any(contains_unknown),
        Value::Object(o) => o.values().any(contains_unknown),
        _ => false,
    }
}
fn score(p: Query) -> Result<Value> {
    if p.schema != "clotho.iv-banded-two-mode-reference-query.v1"
        || !valid_id(&p.case_id)
        || !matches!(p.signal_unit.as_str(), "A" | "V")
        || p.read_ids.iter().any(|id| !valid_id(id))
    {
        return Err("expected banded two-mode query schema, A/V and valid IDs".into());
    }
    let mut report = json!({"schema":"clotho.iv-banded-two-mode-reference-result.v1","case_id":p.case_id,
        "signal_unit":p.signal_unit,"status":null,"fifth_fixture_bounds_cf":null,
        "independent_coeff_bounds_cf":null,"endpoint_witnesses":null,
        "scope":"Conditional tick-four fixture support only. No held DUT value, waveform reconstruction, identification of poles, or physical validation."});
    let hold = |mut v: Value, reason: &str| {
        v["status"] = json!(reason);
        Ok(v)
    };
    if !p
        .qualifications
        .as_ref()
        .map_or(false, Qualifications::qualified)
    {
        return hold(report, "hold_unqualified_same_load_reference");
    }
    if p.read_ids[0] == p.read_ids[1] {
        return hold(report, "hold_repeated_acquisition_identity");
    }
    let Some(clock) = p.clock else {
        return hold(report, "hold_unknown_clock");
    };
    // Missing timing metadata is unknown; an unrecognized supplied field is
    // malformed, not a way to pass a null held label inside the clock.
    const CLOCK_KEYS: [&str; 7] = [
        "origin_s",
        "spacing_s",
        "calibration_frozen_s",
        "as_of_s",
        "reference_ticks",
        "attained_reference_s",
        "received_reference_s",
    ];
    let keys = clock.as_object().ok_or("clock must be an object")?;
    if keys.keys().any(|k| !CLOCK_KEYS.contains(&k.as_str())) {
        return Err("unknown clock field".into());
    }
    if keys.len() != CLOCK_KEYS.len() || contains_unknown(&clock) {
        return hold(report, "hold_unknown_clock");
    }
    let c: Clock = serde_json::from_value(clock)?;
    if c.reference_ticks != [0, 2]
        || !timing_eligible(
            c.origin_s,
            c.spacing_s,
            c.reference_ticks,
            c.attained_reference_s,
            c.received_reference_s,
            c.calibration_frozen_s,
            c.as_of_s,
        )?
    {
        return hold(report, "hold_misaligned_or_out_of_time");
    }
    let (Some(rr), Some(mm)) = (p.rate_bands, p.reference_truth_bands) else {
        return hold(report, "hold_missing_rate_or_reference");
    };
    if contains_unknown(&rr) || contains_unknown(&mm) {
        return hold(report, "hold_missing_rate_or_reference");
    }
    let support = fifth_fixture_support(serde_json::from_value(rr)?, serde_json::from_value(mm)?)?;
    match support {
        Support::HoldOverlappingRates => hold(report, "hold_overlapping_or_touching_rates"),
        Support::Bounded(b) => {
            report["status"] = json!("bounded_fixture_at_fifth");
            report["fifth_fixture_bounds_cf"] = json!(b.fifth_fixture_bounds_cf);
            report["independent_coeff_bounds_cf"] = json!(b.independent_coeff_bounds_cf);
            report["endpoint_witnesses"] = json!([
                witness(&b.endpoint_witnesses[0]),
                witness(&b.endpoint_witnesses[1])
            ]);
            Ok(report)
        }
    }
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected banded two-mode reference option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&score(q)?)?,
    )
}
