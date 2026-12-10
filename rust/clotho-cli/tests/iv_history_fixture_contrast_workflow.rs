//! Run the shipped binary and a named, explicitly synthetic input without I/O to devices.
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const INPUT: &str = include_str!("../../../examples/history-fixture-contrast/query.json");
static SERIAL: AtomicUsize = AtomicUsize::new(0);
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-hist-fixture-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, raw: &str) -> Option<Value> {
        let q = self.0.join("in.json");
        let out = self.0.join("new.json");
        fs::write(&q, raw).unwrap();
        let s = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("bound-iv-history-fixture-contrast")
            .arg("--input")
            .arg(&q)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        if !s.status.success() {
            assert!(!out.exists());
            return None;
        }
        let data = fs::read(&out).unwrap();
        fs::remove_file(&out).unwrap();
        Some(serde_json::from_slice(&data).unwrap())
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn cf(x: i64) -> Value {
    json!([x < 0, [format!("{:b}", x.unsigned_abs())]])
}
fn band(x: i64, y: i64) -> Value {
    json!([cf(x), cf(y)])
}
fn parse() -> Value {
    serde_json::from_str(INPUT).unwrap()
}

#[test]
fn actual_cli_sign_reversal_common_mode_and_touching_zero() {
    let d = Dir::new();
    let mut q = parse();
    let issued = d.run(INPUT).unwrap();
    assert_eq!(issued["status"], "issued");
    assert_eq!(issued["adjusted_contrast_cf"], band(1, 1));
    assert_eq!(issued["unlinked_adjusted_contrast_cf"], band(-1, 3));
    assert_eq!(issued["strict_gain"], true);
    q["histories"].as_array_mut().unwrap().swap(0, 1);
    let neg = d.run(&q.to_string()).unwrap();
    assert_eq!(neg["decision"], "negative");
    assert_eq!(neg["adjusted_contrast_cf"], band(-1, -1));
    q["fixture"]["differential_change"] = json!([-1, 0]);
    let touching = d.run(&q.to_string()).unwrap();
    assert_eq!(touching["adjusted_contrast_cf"], band(-1, 0));
    assert_eq!(touching["decision"], "zero_not_excluded");
}
#[test]
fn missing_unmatched_or_unqualified_zeros_never_become_evidence() {
    let d = Dir::new();
    for flag in [
        "matched_triggers_qualified",
        "matched_point_probe_qualified",
        "matched_preparation_qualified",
        "additive_reference_qualified",
        "joint_hard_bands_qualified",
    ] {
        let mut q = parse();
        q[flag] = json!(null);
        q["histories"][0]["points"][0]["band"] = json!("MASKME");
        let r = d
            .run(&q.to_string().replace("\"MASKME\"", "[1e999,-3]"))
            .unwrap();
        assert_eq!(r["status"], "hold_unqualified_matching_or_readout");
        assert!(r["adjusted_contrast_cf"].is_null());
    }
    for (i, v) in [
        ("device_id", json!("other")),
        ("plane_id", json!("other")),
        ("path_id", json!("other")),
        ("reference_id", json!(null)),
        ("probe_protocol_id", json!("unknown")),
        ("history_id", json!("H1")),
    ] {
        let mut q = parse();
        q["histories"][1][i] = v;
        assert_eq!(
            d.run(&q.to_string()).unwrap()["status"],
            "hold_history_identity_or_configuration"
        );
    }
    for origin in [10, 12, 13] {
        // complete alias, overlap, touching
        let mut q = parse();
        q["histories"][1]["trigger_at_s"] = json!(origin);
        for (i, lag) in [1, 3].iter().enumerate() {
            q["histories"][1]["points"][i]["acquired_at_s"] = json!(origin + lag);
            q["histories"][1]["points"][i]["available_at_s"] = json!(origin + lag + 1);
        }
        assert_eq!(
            d.run(&q.to_string()).unwrap()["status"],
            "hold_overlapping_single_device_histories"
        );
    }
    let mut q = parse();
    q["histories"][1]["points"][1]["acquired_at_s"] = json!(23.25);
    assert_eq!(
        d.run(&q.to_string()).unwrap()["status"],
        "hold_unmatched_attained_delays"
    );
    q["histories"][1]["points"][1]["available_at_s"] = json!(40);
    q["histories"][1]["points"][1]["band"] = json!("do-not-touch");
    let r = d.run(&q.to_string()).unwrap();
    assert_eq!(r["status"], "hold_report_not_received_before_cutoff");
    assert!(r["observed_contrast_cf"].is_null());
}
#[test]
fn unlike_unlinked_control_mandatory_qualification_cannot_be_bypassed() {
    let d = Dir::new();
    let mut q = parse();
    q["unlinked_control"]["available_at_s"] = json!(10);
    q["unlinked_control"]["history_changes"] = json!("MASKME");
    let raw = q.to_string().replace("\"MASKME\"", "1e-9999");
    let z = d.run(&raw).unwrap();
    assert_eq!(z["status"], "issued");
    assert!(z["strict_gain"].is_null());
    assert!(z["unlinked_fixture_contrast_cf"].is_null());
    q["fixture"]["available_at_s"] = json!(10);
    assert_eq!(
        d.run(&q.to_string()).unwrap()["status"],
        "hold_fixture_not_available_before_histories"
    );
    q["fixture"] = Value::Null;
    assert_eq!(
        d.run(&q.to_string()).unwrap()["status"],
        "hold_unqualified_differential_fixture_change"
    );
    let mut q = parse();
    q["fixture"]["differential_change"] = json!([3, 4]);
    let r = d.run(&q.to_string()).unwrap();
    assert_eq!(r["status"], "hold_incompatible_fixture_calibrations");
    assert!(r["decision"].is_null());
    assert!(r["adjusted_contrast_cf"].is_null());
    let mut q = parse();
    q["histories"][0]["points"][0]["band"] = json!([2, 1]);
    assert!(d.run(&q.to_string()).is_none());
    let mut q = parse();
    q["histories"][0]["points"][0]["band"] = json!("MASKME");
    assert!(d
        .run(&q.to_string().replace("\"MASKME\"", "[1e999,1e999]"))
        .is_none());
    let mut q = parse();
    q["device_truth"] = json!(0);
    assert!(d.run(&q.to_string()).is_none());
}
