use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_common_error_pair::{predict, Outcome, Probe, Target, Witness},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    qualified: bool,
    clock: [i64; 3],
    gain: Band,
    offset: Band,
    common_error: Band,
    probes: [P; 2],
    target: T,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct P {
    id: String,
    voltage: Fraction,
    acquired_tick: i64,
    received_tick: i64,
    report: Fraction,
    reference: Fraction,
    latent: Fraction,
    error: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct T {
    id: String,
    voltage: Fraction,
    available_tick: i64,
    reference: Fraction,
    latent: Fraction,
}
fn to_json(x: &Witness) -> Value {
    json!({"gain_cf":x.gain_cf,"offset_cf":x.offset_cf,"shared_error_cf":x.shared_error_cf,"local_errors_cf":x.local_errors_cf,"target_cf":x.target_cf})
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown common error pair option".into());
    }
    let q: Query = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    if q.schema != "clotho.iv-common-error-pair-query.v1" {
        return Err("unsupported common error pair schema".into());
    }
    let schema = "clotho.iv-common-error-pair-result.v1";
    let hold = |reason: &str| json!({"schema":schema,"status":"hold","reason":reason,"target_cf":null,"independent_target_cf":null,"witnesses":null});
    let z = if !q.qualified {
        hold("unqualified_pair")
    } else {
        let p = q.probes.map(|x| Probe {
            id: x.id,
            voltage: x.voltage,
            acquired_tick: x.acquired_tick,
            received_tick: x.received_tick,
            report: x.report,
            reference: x.reference,
            latent: x.latent,
            error: x.error,
        });
        let t = q.target;
        match predict(
            q.gain,
            q.offset,
            q.common_error,
            q.clock,
            &p,
            &Target {
                id: t.id,
                voltage: t.voltage,
                reference: t.reference,
                latent: t.latent,
                available_tick: t.available_tick,
            },
        )? {
            Outcome::Hold => hold("unmatched_or_late"),
            Outcome::Incompatible {
                independent_target_cf,
            } => {
                json!({"schema":schema,"status":"incompatible","reason":"no_shared_error_world","target_cf":null,"independent_target_cf":independent_target_cf,"witnesses":null})
            }
            Outcome::Predicted {
                target_cf,
                independent_target_cf,
                witnesses,
            } => {
                json!({"schema":schema,"status":"predicted","reason":null,"target_cf":target_cf,"independent_target_cf":independent_target_cf,"witnesses":[to_json(&witnesses[0]),to_json(&witnesses[1])]})
            }
        }
    };
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&z)?,
    )
}
