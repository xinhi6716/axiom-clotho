use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const DEMO: &str = include_str!("../../../examples/fifth-c2/before-fifth.json");
struct Tmp(PathBuf);
impl Tmp {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "fifth-c2-cli-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, q: &Value, out: &str) -> bool {
        fs::write(self.0.join("q"), q.to_string()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args(["predict-iv-fifth-c2", "--input", "q", "--out", out])
            .output()
            .unwrap()
            .status
            .success()
    }
    fn read(&self, out: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(out)).unwrap()).unwrap()
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn immutable_forecast_and_held_label_refused() {
    let d = Tmp::new();
    let mut q: Value = serde_json::from_str(DEMO).unwrap();
    assert!(d.run(&q, "out"));
    let result = d.read("out");
    assert_eq!(result["status"], "conditional_fifth_point_forecast");
    assert_eq!(
        result["certificate"]["upper_endpoint_cf"],
        json!([[false, ["11", "100", "10"]], [false, ["11", "100", "10"]]])
    );
    assert!(!d.run(&q, "out"));
    assert_eq!(result, d.read("out"));
    q["fifth_report"] = json!([29, 9]);
    assert!(!d.run(&q, "out2"));
    assert!(!d.0.join("out2").exists());
}
#[test]
fn unsupported_designs_and_late_payloads_do_not_issue() {
    for (key, val, status) in [
        ("zero_error_qualified", json!(false), "hold_unqualified"),
        (
            "pole_ratio",
            json!([1, 3]),
            "hold_requires_registered_half_pole",
        ),
        ("issue_s", json!([4, 1]), "hold_target_not_strictly_future"),
        (
            "target_s",
            json!([401, 100]),
            "hold_nonpositive_or_unequal_point_spacing",
        ),
        ("acquired_s", Value::Null, "hold_missing_clock"),
    ] {
        let d = Tmp::new();
        let mut q: Value = serde_json::from_str(DEMO).unwrap();
        q[key] = val;
        q["prefix_reports"] = json!("not opened");
        assert!(d.run(&q, "out"));
        assert_eq!(d.read("out")["status"], status);
        assert_eq!(d.read("out")["certificate"], Value::Null);
    }
}
