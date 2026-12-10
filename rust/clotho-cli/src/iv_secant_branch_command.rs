use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::{
    iv_affine_gain_target::{Band, Clock, Fraction, Row, Target},
    iv_secant_branch::{predict, Outcome, Witness},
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
    slope: Band,
    rows: Vec<Past>,
    knots: Vec<Knot>,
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
fn witness(w: &Witness) -> Value {
    let rows=w.calibration_rows.iter().map(|r|json!({"id":r.id,"device_cf":r.device_cf,"reference_cf":r.reference_cf,"latent_cf":r.latent_cf})).collect::<Vec<_>>();
    json!({"gain_cf":w.gain_cf,"offset_cf":w.offset_cf,"device_cf":w.device_cf,"calibration_rows":rows})
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown secant branch option".into());
    }
    let p: Query = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    if p.schema != "clotho.iv-secant-branch-query.v1" {
        return Err("unsupported secant branch schema".into());
    }
    let empty = |status: &str, reason: &str| json!({"schema":"clotho.iv-secant-branch-result.v1","status":status,"reason":reason,"gain_cf":null,"witnesses":null});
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
        let knots = p
            .knots
            .into_iter()
            .map(|x| Target {
                id: x.id,
                voltage: x.voltage,
                available_tick: x.available_tick,
                reference: x.reference,
                latent: x.latent,
            })
            .collect::<Vec<_>>();
        match predict(
            p.calibrated_gain,
            p.calibrated_offset,
            p.slope,
            &clock,
            &rows,
            &knots,
        )? {
            Outcome::Hold => empty("hold", "ineligible_timing"),
            Outcome::IncompatibleCalibration => {
                empty("incompatible_calibration", "no_common_calibration")
            }
            Outcome::IncompatibleSlope => empty("incompatible_slope", "no_joint_secant_selection"),
            Outcome::Feasible { gain_cf, witnesses } => {
                json!({"schema":"clotho.iv-secant-branch-result.v1","status":"feasible","reason":null,"gain_cf":gain_cf,"witnesses":[witness(&witnesses[0]),witness(&witnesses[1])]})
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
