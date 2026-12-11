//! Exercise the actual issue command; calibration is visible before later DUT.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Tmp(PathBuf);
impl Tmp {
    fn new() -> Self {
        let d = std::env::temp_dir().join(format!(
            "clotho-bow-inverse-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&d).unwrap();
        Self(d)
    }
    fn run(&self, v: &Value, n: &str) -> bool {
        fs::write(self.0.join("q"), serde_json::to_vec(v).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .args(["issue-iv-signed-bow-inverse", "--input", "q", "--out", n])
            .current_dir(&self.0)
            .output()
            .unwrap()
            .status
            .success()
    }
    fn read(&self, n: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()
    }
    fn check(&self, q: Value, status: &str, n: &str) {
        assert!(self.run(&q, n));
        let p = self.read(n);
        assert_eq!(p["status"], status);
        assert!(p["affine"].is_null() && p["bounded_even_bow"].is_null());
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn q() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/iv-signed-bow-inverse/query.json"
    ))
    .unwrap()
}
#[test]
fn actual_native_reports_two_calibration_hypotheses_and_signed_certificate() {
    let d = Tmp::new();
    assert!(d.run(&q(), "issue"));
    let o = d.read("issue");
    assert_eq!(
        o["query_sha256"],
        format!("{:x}", Sha256::digest(fs::read(d.0.join("q")).unwrap()))
    );
    assert_eq!(o["bounded_even_bow"]["vertices"], 1);
    assert_eq!(o["affine"]["status"], "incompatible_standards");
    for v in o["bounded_even_bow"]["endpoints"].as_array().unwrap() {
        assert_eq!(v["sign"], -1);
        assert!(v["rational_x_cf"].is_null());
        assert_eq!(v["params_a_d_bow_cf"][2], json!([false, ["0", "100"]]));
        assert_eq!(v["polynomial_cf"][2], json!([true, ["0", "100"]]));
        assert_eq!(
            v["standard_errors_cf"],
            json!([[false, ["0"]], [false, ["0"]], [false, ["0"]]])
        );
    }
    let mut altered = q();
    altered["standards"][1]["reported"] = json!([-1, 4]);
    assert!(!d.run(&altered, "issue"));
    assert_eq!(o, d.read("issue"));
    assert!(d.run(&altered, "negative"));
    assert_eq!(
        d.read("negative")["bounded_even_bow"]["endpoints"][0]["sign"],
        1
    );
}
#[test]
fn visible_information_and_independent_same_route_are_conditions_not_diagnostics() {
    let d = Tmp::new();
    let mut a = q();
    a["qualification"]["family"] = json!("unknown");
    d.check(a, "hold_unqualified_transfer_or_error_model", "family");
    let mut a = q();
    a["forecast"]["path"]["range_id"] = json!("other");
    d.check(a, "hold_path_mismatch", "range");
    let mut a = q();
    a["standards"][1]["path"]["route_id"] = json!("alternate");
    d.check(a, "hold_path_mismatch", "route");
    let mut a = q();
    a["standards"][2]["received_tick"] = json!(6);
    d.check(a, "hold_missing_or_late_receipt", "late");
    let mut a = q();
    a["standards"][1]["event_tick"] = json!(1);
    d.check(a, "hold_unresolved_standard_events", "unresolved");
    let mut a = q();
    a["forecast"]["target_tick"] = json!(5);
    d.check(a, "hold_time_scope", "future");
    let mut a = q();
    a["forecast"]["target_free"] = json!(false);
    d.check(a, "hold_unqualified_attainment_or_forecast", "label");
    let mut a = q();
    a["standards"][1]["achieved"] = json!([1, 20]);
    d.check(a, "hold_unmatched_achieved_standard", "achieved");
    let mut a = q();
    a["qualification"]["bow_band"] = Value::Null;
    d.check(a, "hold_missing_bounds_or_standard", "bound");
    let mut a = q();
    a["standards"][2]["reported"] = Value::Null;
    d.check(a, "hold_missing_bounds_or_standard", "reference");
}
#[test]
fn closed_endpoint_domain_and_incompatible_are_not_interchangeable() {
    let d = Tmp::new();
    let mut a = q();
    a["standards"][1]["reported"] = json!([0, 9]);
    a["forecast"]["raw_report_band"] = json!([[-1, 1], [1, 1]]);
    assert!(d.run(&a, "equal"));
    let o = d.read("equal");
    for model in ["affine", "bounded_even_bow"] {
        assert_eq!(o[model]["status"], "issued");
        let r = &o[model]["endpoints"];
        assert_eq!(r[0]["rational_x_cf"], json!([true, ["1"]]));
        assert_eq!(r[1]["rational_x_cf"], json!([false, ["1"]]));
    }
    a["forecast"]["raw_report_band"] = json!([[-1, 1], [1000001, 1000000]]);
    assert!(d.run(&a, "outside"));
    assert_eq!(
        d.read("outside")["bounded_even_bow"]["status"],
        "hold_outside_common_raw_domain"
    );
    a["standards"][1]["reported"] = json!([2, 1]);
    assert!(d.run(&a, "nofit"));
    assert_eq!(
        d.read("nofit")["bounded_even_bow"]["status"],
        "incompatible_standards"
    );
}
#[test]
fn target_label_alias_malformed_error_or_duplicate_standard_rejected_without_output() {
    let d = Tmp::new();
    let mut a = q();
    a["forecast"]["held_dut"] = json!([7, 1]);
    assert!(!d.run(&a, "leak"));
    let mut a = q();
    a["standards"][1]["id"] = a["standards"][0]["id"].clone();
    assert!(!d.run(&a, "same"));
    let mut a = q();
    a["forecast"]["error"] = json!([[0, 0], [1, 1]]);
    assert!(!d.run(&a, "bad"));
    for n in ["leak", "same", "bad"] {
        assert!(!d.0.join(n).exists());
    }
}
