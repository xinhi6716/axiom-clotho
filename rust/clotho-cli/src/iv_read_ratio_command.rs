use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::{
    iv_affine_gain_target::{Band, Clock, Fraction, Row, Target},
    iv_read_ratio::{predict, Outcome, Witness},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    qualified: bool,
    calibrated_gain: Band,
    calibrated_offset: Band,
    clock: [i64; 3],
    rows: Vec<Past>,
    numerator: Knot,
    denominator: Knot,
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
struct Knot {
    id: String,
    voltage: Fraction,
    available_tick: i64,
    reference: Band,
    latent: Band,
}
impl From<Knot> for Target {
    fn from(x: Knot) -> Target {
        Target {
            id: x.id,
            voltage: x.voltage,
            available_tick: x.available_tick,
            reference: x.reference,
            latent: x.latent,
        }
    }
}
fn witness(w: &Witness) -> Value {
    let rows=w.calibration_rows.iter().map(|r|json!({"id":r.id,"device_cf":r.device_cf,"reference_cf":r.reference_cf,"latent_cf":r.latent_cf})).collect::<Vec<_>>();
    json!({"gain_cf":w.gain_cf,"offset_cf":w.offset_cf,"numerator_cf":w.numerator_cf,"denominator_cf":w.denominator_cf,
        "numerator_reference_cf":w.numerator_reference_cf,"numerator_latent_cf":w.numerator_latent_cf,
        "denominator_reference_cf":w.denominator_reference_cf,"denominator_latent_cf":w.denominator_latent_cf,"calibration_rows":rows})
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown read ratio option".into());
    }
    let p: Query = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    if p.schema != "clotho.iv-read-ratio-query.v1" {
        return Err("unsupported read ratio schema".into());
    }
    let empty = |status: &str, reason: &str| json!({"schema":"clotho.iv-read-ratio-result.v1","status":status,"reason":reason,"ratio_cf":null,"independent_ratio_cf":null,"witnesses":null});
    let out = if p.qualified {
        let [calibration_ready_tick, issue_tick, target_tick] = p.clock;
        let clock = Clock {
            calibration_ready_tick,
            issue_tick,
            target_tick,
        };
        let rows = p
            .rows
            .into_iter()
            .map(|x| Row {
                id: x.id,
                voltage: x.voltage,
                acquired_tick: x.acquired_tick,
                received_tick: x.received_tick,
                device: x.device,
                reference: x.reference,
                latent: x.latent,
            })
            .collect::<Vec<_>>();
        match predict(
            p.calibrated_gain,
            p.calibrated_offset,
            &clock,
            &rows,
            &p.numerator.into(),
            &p.denominator.into(),
        )? {
            Outcome::Hold(reason) => empty("hold", reason),
            Outcome::IncompatibleCalibration => {
                empty("incompatible_calibration", "no_common_calibration")
            }
            Outcome::Predicted(r) => {
                json!({"schema":"clotho.iv-read-ratio-result.v1","status":"predicted","reason":null,"ratio_cf":r.ratio_cf,"independent_ratio_cf":r.independent_ratio_cf,"witnesses":[witness(&r.witnesses[0]),witness(&r.witnesses[1])]})
            }
        }
    } else {
        empty("hold", "unqualified")
    };
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
