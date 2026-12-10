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

// The base command parses its unchanged original schema. This uses the
// same wire fields with an additional strictly registered target ID.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetQuery {
    schema: String,
    qualified: bool,
    calibrated_gain: Band,
    calibrated_offset: Band,
    clock: [i64; 3],
    slope: Band,
    rows: Vec<Past>,
    knots: Vec<Knot>,
    target_id: String,
}
pub(super) fn run_target(opts: &HashMap<String, String>) -> Result<()> {
    use clotho_core::iv_secant_branch::target::{predict, Outcome};
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown secant target option".into());
    }
    let q: TargetQuery =
        serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    if q.schema != "clotho.iv-secant-target-query.v1" {
        return Err("unsupported secant target schema".into());
    }
    let schema = "clotho.iv-secant-target-result.v1";
    let empty = |status: &str, reason: &str| json!({"schema":schema,"status":status,"reason":reason,"target_cf":null,"unconstrained_target_cf":null,"witnesses":null});
    let z = if !q.qualified {
        empty("hold", "unqualified")
    } else {
        let [calibration_ready_tick, issue_tick, target_tick] = q.clock;
        let clock = Clock {
            calibration_ready_tick,
            issue_tick,
            target_tick,
        };
        let rows = q
            .rows
            .into_iter()
            .map(|r| Row {
                id: r.id,
                voltage: r.voltage,
                acquired_tick: r.acquired_tick,
                received_tick: r.received_tick,
                device: r.device,
                reference: r.reference,
                latent: r.latent,
            })
            .collect::<Vec<_>>();
        let knots = q
            .knots
            .into_iter()
            .map(|k| Target {
                id: k.id,
                voltage: k.voltage,
                available_tick: k.available_tick,
                reference: k.reference,
                latent: k.latent,
            })
            .collect::<Vec<_>>();
        match predict(
            q.calibrated_gain,
            q.calibrated_offset,
            q.slope,
            &clock,
            &rows,
            &knots,
            &q.target_id,
        )? {
            Outcome::Hold => empty("hold", "ineligible_timing"),
            Outcome::IncompatibleCalibration => {
                empty("incompatible_calibration", "no_common_calibration")
            }
            Outcome::IncompatibleSlope => empty("incompatible_slope", "no_joint_secant_selection"),
            Outcome::Predicted {
                target_cf,
                unconstrained_target_cf,
                witnesses,
            } => {
                json!({"schema":schema,"status":"predicted","reason":null,"target_id":q.target_id,"target_cf":target_cf,"unconstrained_target_cf":unconstrained_target_cf,"witnesses":[witness(&witnesses[0]),witness(&witnesses[1])]})
            }
        }
    };
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&z)?,
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChordQuery {
    schema: String,
    qualified: bool,
    calibrated_gain: Band,
    calibrated_offset: Band,
    clock: [i64; 3],
    slope: Band,
    rows: Vec<Past>,
    knots: Vec<Knot>,
    left_id: String,
    right_id: String,
}
pub(super) fn run_chord(opts: &HashMap<String, String>) -> Result<()> {
    use clotho_core::iv_secant_branch::chord::{predict, Outcome};
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown secant chord option".into());
    }
    let q: ChordQuery =
        serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    if q.schema != "clotho.iv-secant-chord-query.v1" {
        return Err("unsupported secant chord schema".into());
    }
    let schema = "clotho.iv-secant-chord-result.v1";
    let empty = |status: &str, reason: &str| json!({"schema":schema,"status":status,"reason":reason,"chord_cf":null,"unconstrained_chord_cf":null,"witnesses":null});
    let out = if !q.qualified {
        empty("hold", "unqualified")
    } else {
        let [calibration_ready_tick, issue_tick, target_tick] = q.clock;
        let clock = Clock {
            calibration_ready_tick,
            issue_tick,
            target_tick,
        };
        let rows = q
            .rows
            .into_iter()
            .map(|p| Row {
                id: p.id,
                voltage: p.voltage,
                acquired_tick: p.acquired_tick,
                received_tick: p.received_tick,
                device: p.device,
                reference: p.reference,
                latent: p.latent,
            })
            .collect::<Vec<_>>();
        let knots = q
            .knots
            .into_iter()
            .map(|p| Target {
                id: p.id,
                voltage: p.voltage,
                available_tick: p.available_tick,
                reference: p.reference,
                latent: p.latent,
            })
            .collect::<Vec<_>>();
        match predict(
            q.calibrated_gain,
            q.calibrated_offset,
            q.slope,
            &clock,
            &rows,
            &knots,
            &q.left_id,
            &q.right_id,
        )? {
            Outcome::Hold => empty("hold", "ineligible_timing"),
            Outcome::IncompatibleCalibration => {
                empty("incompatible_calibration", "no_common_calibration")
            }
            Outcome::IncompatibleSlope => empty("incompatible_slope", "no_joint_secant_selection"),
            Outcome::Predicted {
                chord_cf,
                unconstrained_chord_cf,
                witnesses,
            } => {
                json!({"schema":schema,"status":"predicted","left_id":q.left_id,"right_id":q.right_id,"chord_cf":chord_cf,"unconstrained_chord_cf":unconstrained_chord_cf,"witnesses":[witness(&witnesses[0]),witness(&witnesses[1])]})
            }
        }
    };
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
