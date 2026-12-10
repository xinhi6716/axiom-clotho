//! Offline issue after a registered probe and strictly before the held target.
use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_affine_gain_target::{
    attained_read::{condition, Completion, Knot, Outcome, Probe},
    Band, Fraction, Row, RowWitness,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    case_id: String,
    chain_id: String,
    scope_qualified: bool,
    gain: Band,
    offset: Band,
    calibration: Vec<Past>,
    probe: ProbeWire,
    targets: Vec<KnotWire>,
    registered_tick: i64,
    issue_tick: i64,
    target_tick: i64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Past {
    id: String,
    voltage: Fraction,
    acquired_tick: i64,
    received_tick: i64,
    device: Band,
    reference: Band,
    latent: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbeWire {
    id: String,
    voltage: Fraction,
    acquisition_window: [i64; 2],
    reference: Band,
    latent: Band,
    error: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KnotWire {
    id: String,
    voltage: Fraction,
    weight: Fraction,
    reference: Band,
    latent: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seal {
    schema: String,
    case_id: String,
    plan_sha256: String,
    qualified: bool,
    tick: i64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    schema: String,
    case_id: String,
    chain_id: String,
    id: String,
    voltage: Fraction,
    acquired_tick: i64,
    reported: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String,
    case_id: String,
    plan_sha256: String,
    read_sha256: String,
    qualified: bool,
    tick: i64,
}

fn valid(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|u| u.is_ascii_alphanumeric() || matches!(u, b'_' | b'.' | b'-'))
}
fn row(r: &RowWitness) -> Value {
    json!({"id":r.id,"device_cf":r.device_cf,"reference_cf":r.reference_cf,"latent_cf":r.latent_cf})
}
fn world(c: &Completion) -> Value {
    json!({"gain_cf":c.gain_cf,"offset_cf":c.offset_cf,"summary_cf":c.summary_cf,
        "knots":c.knots.iter().map(row).collect::<Vec<_>>(),
        "calibration_rows":c.calibration_rows.iter().map(row).collect::<Vec<_>>(),
        "probe":{"id":c.probe.id,"true_cf":c.probe.device_cf,"error_cf":c.error_cf,
             "reference_cf":c.probe.reference_cf,"latent_cf":c.probe.latent_cf}})
}
fn equal_volts([a, b]: Fraction, [c, d]: Fraction) -> Result<bool> {
    if b <= 0 || d <= 0 {
        return Err("positive voltage denominators required".into());
    }
    Ok(i128::from(a) * i128::from(d) == i128::from(c) * i128::from(b))
}
fn execute(opts: &HashMap<String, String>) -> Result<Value> {
    let content = read_frozen(Path::new(required(opts, "--plan")?))?;
    let ph = format!("{:x}", Sha256::digest(&content));
    let p: Plan = serde_json::from_slice(&content)?;
    let seal: Seal = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--seal")?))?)?;
    if p.schema != "clotho.iv-attained-read-plan.v1"
        || seal.schema != "clotho.iv-attained-read-seal.v1"
        || !valid(&p.case_id)
        || !valid(&p.chain_id)
        || !valid(&p.probe.id)
    {
        return Err("invalid registered design or seal schema".into());
    }
    if seal.plan_sha256 != ph {
        return Err("plan bytes disagree with supplied pre-acquisition seal".into());
    }
    let result = |status: &str, rh: Option<&str>| {
        json!({"schema":"clotho.iv-attained-read-result.v1","case_id":p.case_id,
        "plan_sha256":ph,"read_sha256":rh,"status":status,"registered_target_count":p.targets.len(),
        "prior_support_cf":null,"target_support_cf":null,"witnesses":null,"width_reduction_cf":null})
    };
    if seal.case_id != p.case_id || !seal.qualified || !p.scope_qualified {
        return Ok(result("hold_plan_qualification", None));
    }
    let [start, end] = p.probe.acquisition_window;
    if !(p.registered_tick <= seal.tick
        && seal.tick < start
        && start <= end
        && end < p.issue_tick
        && p.issue_tick < p.target_tick)
        || p.calibration
            .iter()
            .any(|r| !(r.acquired_tick <= r.received_tick && r.received_tick < p.registered_tick))
    {
        return Ok(result("hold_plan_timing", None));
    }
    let (input, receipt) = match (opts.get("--input"), opts.get("--receipt")) {
        (None, None) => return Ok(result("hold_missing_read", None)),
        (Some(a), Some(b)) => (a, b),
        _ => return Err("provide both read and receipt, or neither".into()),
    };
    let raw = read_frozen(Path::new(input))?;
    let rh = format!("{:x}", Sha256::digest(&raw));
    let rec: Receipt = serde_json::from_slice(&read_frozen(Path::new(receipt))?)?;
    if rec.schema != "clotho.iv-attained-read-receipt.v1"
        || rec.read_sha256 != rh
        || rec.plan_sha256 != ph
    {
        return Err(
            "receipt does not bind the exact registered plan and actual report bytes".into(),
        );
    }
    let obs: Read = serde_json::from_slice(&raw)?;
    if obs.schema != "clotho.iv-attained-read-observation.v1" {
        return Err("invalid observation schema".into());
    }
    if !rec.qualified {
        return Ok(result("hold_read_qualification", Some(&rh)));
    }
    if rec.case_id != p.case_id
        || obs.case_id != p.case_id
        || obs.chain_id != p.chain_id
        || obs.id != p.probe.id
        || !equal_volts(obs.voltage, p.probe.voltage)?
    {
        return Ok(result("hold_read_identity", Some(&rh)));
    }
    if !(start <= obs.acquired_tick
        && obs.acquired_tick <= end
        && obs.acquired_tick < rec.tick
        && rec.tick < p.issue_tick)
    {
        return Ok(result("hold_read_timing", Some(&rh)));
    }
    let rows: Vec<_> = p
        .calibration
        .iter()
        .map(|x| Row {
            id: x.id.clone(),
            voltage: x.voltage,
            acquired_tick: x.acquired_tick,
            received_tick: x.received_tick,
            device: x.device,
            reference: x.reference,
            latent: x.latent,
        })
        .collect();
    let probe = Probe {
        id: p.probe.id.clone(),
        voltage: p.probe.voltage,
        reference: p.probe.reference,
        latent: p.probe.latent,
        error: p.probe.error,
    };
    let knots = p
        .targets
        .iter()
        .map(|x| Knot {
            id: x.id.clone(),
            voltage: x.voltage,
            reference: x.reference,
            latent: x.latent,
            weight: x.weight,
        })
        .collect::<Vec<_>>();
    Ok(
        match condition(p.gain, p.offset, &rows, &probe, &knots, obs.reported)? {
            Outcome::PriorIncompatible => result("prior_incompatible", Some(&rh)),
            Outcome::ReadIncompatible { prior_support_cf } => {
                let mut o = result("read_incompatible", Some(&rh));
                o["prior_support_cf"] = json!(prior_support_cf);
                o
            }
            Outcome::Conditioned(z) => {
                let mut o = result("conditioned", Some(&rh));
                o["prior_support_cf"] = json!(z.prior_support_cf);
                o["target_support_cf"] = json!(z.target_support_cf);
                o["width_reduction_cf"] = json!(z.width_reduction_cf);
                o["witnesses"] = json!([world(&z.witnesses[0]), world(&z.witnesses[1])]);
                o
            }
        },
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--plan" | "--seal" | "--input" | "--receipt" | "--out"
        )
    }) {
        return Err("unexpected attained read option".into());
    }
    let out = required(opts, "--out")?;
    create_file(Path::new(out), &serde_json::to_vec(&execute(opts)?)?)
}
