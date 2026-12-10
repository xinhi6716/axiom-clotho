use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_multivoltage_shared_gain::{solve, Band, Fraction, Row};
use serde::{de::IgnoredAny, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<G, R> {
    schema: String,
    same_transfer_qualified: bool,
    joint_hard_boxes_qualified: bool,
    independent_gain_calibration_qualified: bool,
    latent_bands_prespecified: bool,
    matched_voltages_qualified: bool,
    calibrated_gain: Option<G>,
    rows: Option<R>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRow {
    id: String,
    voltage: Fraction,
    device: Band,
    reference: Band,
    latent: Band,
}

fn evaluate(bytes: &[u8]) -> Result<Value> {
    let gate: Packet<IgnoredAny, IgnoredAny> = serde_json::from_slice(bytes)?;
    if gate.schema != "clotho.iv-multivoltage-shared-gain-query.v1" {
        return Err("unsupported multivoltage shared-gain schema".into());
    }
    let schema = "clotho.iv-multivoltage-shared-gain-result.v1";
    let hold = |reason| {
        json!({"schema":schema, "status":"hold", "reason":reason,
        "joint_gain_cf":null,"all_separate_compatible":null,"constraint_extrema":null,
        "marginals":null,"witness_gain_cf":null,"witness_rows":null})
    };
    if !gate.same_transfer_qualified
        || !gate.joint_hard_boxes_qualified
        || !gate.independent_gain_calibration_qualified
        || !gate.latent_bands_prespecified
        || !gate.matched_voltages_qualified
    {
        return Ok(hold("unqualified_comparison"));
    }
    if gate.calibrated_gain.is_none() || gate.rows.is_none() {
        return Ok(hold("missing_qualified_packet"));
    }
    let data: Packet<Band, Vec<WireRow>> = serde_json::from_slice(bytes)?;
    let rows: Vec<_> = data
        .rows
        .ok_or("missing rows")?
        .into_iter()
        .map(|r| Row {
            id: r.id,
            voltage: r.voltage,
            device: r.device,
            reference: r.reference,
            latent: r.latent,
        })
        .collect();
    let z = solve(data.calibrated_gain.ok_or("missing gain band")?, &rows)?;
    let e = z.constraint_extrema;
    let marginals: Vec<_> = z
        .marginals
        .iter()
        .map(|x| json!({"id":x.id,"gain_cf":x.gain_cf}))
        .collect();
    let witnesses = z.witness_rows.map(|w| {
        w.into_iter().map(|x| json!({
        "id":x.id,"device_cf":x.device_cf,"reference_cf":x.reference_cf,"latent_cf":x.latent_cf
    })).collect::<Vec<_>>()
    });
    Ok(
        json!({"schema":schema, "status":if z.joint_gain_cf.is_some() {"compatible"} else {"incompatible"}, "reason":null,
        "joint_gain_cf":z.joint_gain_cf,"all_separate_compatible":z.all_separate_compatible,
        "constraint_extrema":{"lower_cf":e.lower_cf,"upper_cf":e.upper_cf,"lower_ids":e.lower_ids,"upper_ids":e.upper_ids,
            "lower_calibration":e.lower_calibration,"upper_calibration":e.upper_calibration,"constant_conflict_ids":e.constant_conflict_ids},
        "marginals":marginals,"witness_gain_cf":z.witness_gain_cf,"witness_rows":witnesses}),
    )
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown multivoltage shared-gain option".into());
    }
    let data = read_frozen(Path::new(required(opts, "--input")?))?;
    let result = evaluate(&data)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
