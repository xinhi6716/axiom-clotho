use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_regime_union::{predict, Entry, Mode, Outcome, Probe, Target, Witness},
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
    probes: [P; 2],
    target: T,
    modes: Vec<M>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct P {
    id: String,
    voltage: Fraction,
    reference: Fraction,
    latent: Fraction,
    report: Fraction,
    acquired_tick: i64,
    received_tick: i64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct T {
    id: String,
    voltage: Fraction,
    reference: Fraction,
    latent: Fraction,
    available_tick: i64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct M {
    id: String,
    bias: [Fraction; 2],
    errors: [Band; 2],
}
fn witness(w: &Witness) -> Value {
    json!({"target_cf":w.target_cf,"gain_cf":w.gain_cf,"offset_cf":w.offset_cf,"errors_cf":w.errors_cf})
}
fn entries(v: Vec<Entry>) -> Vec<Value> {
    v.into_iter().map(|e|json!({"id":e.id,"target_cf":e.target_cf,"witnesses":e.witnesses.map(|w|w.map(|x|witness(&x)))})).collect()
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown regime union option".into());
    }
    let p: Query = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    if p.schema != "clotho.iv-regime-union-query.v1" {
        return Err("unsupported regime union schema".into());
    }
    let schema = "clotho.iv-regime-union-result.v1";
    let hold = |reason: &str| json!({"schema":schema,"status":"hold","reason":reason,"components":null,"hull_cf":null,"regimes":null});
    let z = if !p.qualified {
        hold("unqualified_regime_catalogue")
    } else {
        let obs = p.probes.map(|p| Probe {
            id: p.id,
            voltage: p.voltage,
            reference: p.reference,
            latent: p.latent,
            report: p.report,
            acquired_tick: p.acquired_tick,
            received_tick: p.received_tick,
        });
        let t = p.target;
        let t = Target {
            id: t.id,
            voltage: t.voltage,
            reference: t.reference,
            latent: t.latent,
            available_tick: t.available_tick,
        };
        let modes = p
            .modes
            .into_iter()
            .map(|x| Mode {
                id: x.id,
                bias: x.bias,
                errors: x.errors,
            })
            .collect::<Vec<_>>();
        match predict(p.gain, p.offset, p.clock, &obs, &t, &modes)? {
            Outcome::Hold => hold("ineligible_chronology"),
            Outcome::Incompatible(v) => {
                json!({"schema":schema,"status":"incompatible","reason":"no_compatible_registered_regime","components":[],"hull_cf":null,"regimes":entries(v)})
            }
            Outcome::Predicted {
                components,
                hull_cf,
                regimes,
            } => {
                let c = components
                    .into_iter()
                    .map(|x| json!({"bounds_cf":x.bounds_cf,"regime_ids":x.regime_ids}))
                    .collect::<Vec<_>>();
                json!({"schema":schema,"status":"predicted","components":c,"hull_cf":hull_cf,"regimes":entries(regimes)})
            }
        }
    };
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&z)?,
    )
}
