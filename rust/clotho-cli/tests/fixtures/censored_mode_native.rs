#![allow(dead_code)]
#[path = "paired_mode_native.rs"]
pub mod common;
pub use common::{cleanup, cmd, hash, read, write};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
pub const ARGS: [(&str, &str); 7] = [
    ("--artifact", "model"),
    ("--plan", "cp"),
    ("--calibration", "cc"),
    ("--cal-seal", "cs"),
    ("--cal-issued", "cr"),
    ("--cal-query", "cq"),
    ("--input", "q"),
];
pub const PRED: &str = "predict-iv-ridge-censored-owner-band";
pub fn calibrate(d: &Path, n: &str) -> Value {
    cmd(
        d,
        "calibrate-iv-censored-owner-band",
        &[("--plan", "cp"), ("--input", "cc"), ("--seal", "cs")],
        n,
        true,
    )
    .unwrap()
}
pub fn reseal(d: &Path, p: &Value, c: &mut Value) {
    let ph = hash(&write(d, "cp", p));
    c["plan_sha256"] = json!(ph);
    write(d, "cc", c);
    write(
        d,
        "cs",
        &json!({"schema":"clotho.iv-censored-owner-seal.v1","plan_sha256":ph,"recorded_tick":7,"independent_pre_acquisition_publication_qualified":true}),
    );
}
pub fn setup(key: &str) -> PathBuf {
    let (d, _) = common::setup(key);
    let mut p = read(&d, "plan");
    let c = read(&d, "cal");
    p["schema"] = json!("clotho.iv-censored-owner-plan.v1");
    p["signal_unit"] = json!("A");
    p["finite_numerical_targets_predeclared"] = json!(true);
    p["issue_tick"] = json!(6);
    let mut centers = vec![];
    let mut cells = vec![];
    for row in c["rows"].as_array().unwrap() {
        centers.push(json!({"owner":row["owner"],"mode":row["mode"],"predicted_a":row["predicted_a"],"sweep_start_tick":row["sweep_start_tick"]}));
        let reps = row["repeats"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                // Hard amperage bounds, not synthetic pseudo-label midpoints.
                let ranges: Vec<_> = (0..4).map(|_| json!([[-3, 1], [3, 1]])).collect();
                json!({"id":r["id"],"tick":r["tick"],"bounds_a":ranges})
            })
            .collect::<Vec<_>>();
        cells.push(json!({"owner":row["owner"],"mode":row["mode"],"target_status":"defined","actual_sweep_start_tick":row["sweep_start_tick"],"released_tick":row["revealed_tick"],"repeats":reps}));
    }
    p["centers"] = json!(centers);
    let mut cc = json!({"schema":"clotho.iv-censored-owner-calibration.v1","ready_tick":25,
      "same_policy_exchangeable_owners_qualified":true,"matched_actual_waveform_and_hard_bounds_qualified":true,"rows":cells});
    reseal(&d, &p, &mut cc);
    let mut cq = read(&d, "cq");
    for m in cq["queries"].as_array_mut().unwrap() {
        for r in m["rows"].as_array_mut().unwrap() {
            r["issue_tick"] = json!(6);
        }
    }
    write(&d, "cq", &cq);
    let cr = calibrate(&d, "cr");
    assert_eq!(cr["status"], "calibrated");
    d
}
