use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static N: AtomicUsize = AtomicUsize::new(0);
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-drift-center-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn run(d: &Path, q: &Value) -> (bool, Option<Value>) {
    let input = d.join("input.json");
    let out = d.join("issue.json");
    fs::write(&input, serde_json::to_vec(q).unwrap()).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("forecast-iv-drift-center")
        .arg("--input")
        .arg(input)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap()
        .status;
    (
        status.success(),
        fs::read(&out)
            .ok()
            .map(|b| serde_json::from_slice(&b).unwrap()),
    )
}
fn fixture() -> Value {
    serde_json::from_str(include_str!("../../../examples/iv-drift-center/query.json")).unwrap()
}
fn one(q: &Value) -> Value {
    let d = Dir::new();
    let (ok, o) = run(&d.0, q);
    assert!(ok);
    o.unwrap()
}
fn rat(cf: &Value) -> (i128, i128) {
    let digits = cf[1].as_array().unwrap();
    let (mut p, mut q) = (1i128, 0i128);
    for k in digits.iter().rev() {
        let a = i128::from_str_radix(k.as_str().unwrap(), 2).unwrap();
        (p, q) = (a * p + q, p);
    }
    (if cf[0] == true { -p } else { p }, q)
}
#[test]
fn prediction_before_reveal_is_sharp_and_create_new() {
    let q = fixture();
    let d = Dir::new();
    let (ok, o) = run(&d.0, &q);
    assert!(ok);
    let o = o.unwrap();
    assert_eq!(o["status"], "issued");
    assert_eq!(rat(&o["weights_cf"][0]), (-3, 4));
    assert_eq!(rat(&o["weights_cf"][2]), (5, 4));
    assert_eq!(rat(&o["latent_cf"][0]), (-5, 64));
    assert_eq!(rat(&o["raw_cf"][1]), (7, 64));
    assert_eq!(
        rat(&o["endpoint_witnesses"][0]["anchor_errors_cf"][0]),
        (-1, 32)
    );
    let (ok, unchanged) = run(&d.0, &q);
    assert!(!ok);
    assert_eq!(unchanged, Some(o));
}
#[test]
fn three_noninterchangeable_chronology_gates() {
    for (field, val, status) in [
        ("target_tick", json!(5), "hold_clock_or_validity"),
        (
            "anchor_event_ticks",
            json!([0, 4, 2]),
            "hold_clock_or_validity",
        ),
        (
            "anchor_received_ticks",
            json!([0, 1, 5]),
            "hold_anchor_receipt",
        ),
        (
            "anchor_received_ticks",
            json!([null, 3, 5]),
            "hold_anchor_receipt",
        ),
        ("valid_ticks", json!([-2, 5]), "hold_clock_or_validity"),
        ("design_tick", json!(0), "hold_clock_or_validity"),
        (
            "anchor_reports",
            json!([null, [1, 1], [-1, 1]]),
            "hold_missing_report",
        ),
    ] {
        let mut q = fixture();
        q[field] = val;
        let o = one(&q);
        assert_eq!(o["status"], status, "{field}");
        assert!(o["raw_cf"].is_null());
        assert!(o["endpoint_witnesses"].is_null());
    }
}
#[test]
fn unqualified_transfer_error_and_drift_are_not_zero_width_certificates() {
    for (field, val, status) in [
        (
            "anchor_paths",
            json!([
                "fixed-clock-range-plane",
                "other",
                "fixed-clock-range-plane"
            ]),
            "hold_path_or_transfer",
        ),
        ("target_path", json!("other"), "hold_path_or_transfer"),
        (
            "same_transfer_qualified",
            json!(false),
            "hold_path_or_transfer",
        ),
        (
            "achieved_points_qualified",
            json!(false),
            "hold_unqualified_anchors_or_error_box",
        ),
        (
            "independent_error_boxes_qualified",
            json!(false),
            "hold_unqualified_anchors_or_error_box",
        ),
        (
            "zero_acceleration_bound",
            Value::Null,
            "hold_missing_drift_bound",
        ),
    ] {
        let mut q = fixture();
        q[field] = val;
        let o = one(&q);
        assert_eq!(o["status"], status);
        assert!(o["weights_cf"].is_null());
        assert!(o["raw_cf"].is_null());
    }
    let mut q = fixture();
    q["anchor_levels"] = json!([[-1, 1], [0, 1], [1, 1]]);
    assert_eq!(one(&q)["status"], "hold_singular_design");
}
#[test]
fn held_report_hidden_fields_and_invalid_numerics_do_not_publish() {
    for (field, val) in [
        ("target_report", json!([1, 1])),
        ("anchor_ids", json!(["a", "a", "b"])),
        ("zero_acceleration_bound", json!([-1, 1])),
        ("target_error", json!([[1, 1], [-1, 1]])),
        ("anchor_reports", json!([{"leak":1},[1,1],[-1,1]])),
    ] {
        let mut q = fixture();
        q[field] = val;
        let d = Dir::new();
        let (ok, o) = run(&d.0, &q);
        assert!(!ok, "unexpected issue for {field}");
        assert_eq!(o, None);
    }
}
#[test]
fn fractional_kernel_crossover_has_realizable_witness() {
    let mut q = fixture();
    q["anchor_levels"] = json!([[1, 1], [-1, 1], [-1, 1]]);
    q["anchor_reports"] = json!([[0, 1], [0, 1], [0, 1]]);
    q["target_error"] = json!([[0, 1], [0, 1]]);
    q["anchor_errors"] = json!([[[0, 1], [0, 1]], [[0, 1], [0, 1]], [[0, 1], [0, 1]]]);
    q["anchor_event_ticks"] = json!([0, 1, 2]);
    q["anchor_received_ticks"] = json!([0, 1, 2]);
    q["target_tick"] = json!(3);
    q["issue_tick"] = json!(2);
    q["zero_acceleration_bound"] = json!([3, 7]);
    let o = one(&q);
    assert_eq!(rat(&o["kernel_l1_cf"]), (7, 6));
    assert_eq!(rat(&o["latent_cf"][0]), (-1, 2));
    assert_eq!(rat(&o["raw_cf"][1]), (1, 2));
    assert_eq!(
        rat(&o["endpoint_witnesses"][1]["accelerations_cf"][1][1]),
        (4, 3)
    );
    assert_eq!(
        rat(&o["endpoint_witnesses"][1]["accelerations_cf"][2][2]),
        (3, 7)
    );
}
