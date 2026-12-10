//! Black-box workflow: neither windows nor outcome labels may be replaced
//! by a host receipt timestamp. The signed plan and actual issue must agree.
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-curvature-aperture-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, cmd: &str, b: &Value, n: &str) -> Option<Value> {
        let input = self.0.join(format!("{}.input", n));
        let output = self.0.join(format!("{}.output", n));
        fs::write(&input, serde_json::to_vec(b).unwrap()).unwrap();
        let p = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg(cmd)
            .arg("--input")
            .arg(input)
            .arg("--out")
            .arg(&output)
            .output()
            .unwrap();
        if !p.status.success() {
            assert!(!output.exists());
            return None;
        }
        Some(serde_json::from_slice(&fs::read(output).unwrap()).unwrap())
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn bank() -> Value {
    json!({
      "schema":"clotho.iv-curvature-aperture-bank-query.v1","case_id":"aperture-choice","signal_unit":"A",
      "design_at_s":-1,"issue_at_s":0.375,"bounds_available_at_s":-2,"qualified_design":true,
      "curvature_cap":1,"recent_window":{"kind":"boxcar","start_s":-0.25,"end_s":0.25},
      "recent_receipt_by_s":0.3125,"recent_error":[-0.03125,0.03125],
      "target_window":{"kind":"point","at_s":0.5},"fixed_baseline":"middle","candidates":[
        {"id":"short","window":{"kind":"point","at_s":-0.25},"receipt_by_s":-0.25,"error":[-0.03125,0.03125]},
        {"id":"middle","window":{"kind":"point","at_s":-0.5},"receipt_by_s":-0.5,"error":[-0.03125,0.03125]}
      ]
    })
}
#[test]
fn documentation_example_replays_in_the_prospective_issuer() {
    let d = Temp::new();
    let mut q = bank();
    let design = d
        .run("plan-iv-curvature-aperture-bank", &q, "planned")
        .unwrap();
    assert_eq!(design["selected"], "short");
    assert_eq!(design["converted_selected"], "middle");
    assert_eq!(design["sharp_gain_over_converted_choice"], true);
    let best = &design["rows"][1];
    assert_eq!(best["id"], "short");
    let mut input = json!({
      "schema":"clotho.iv-curvature-aperture-query.v1","case_id":"aperture-choice","signal_unit":"A",
      "issue_at_s":0.375,"operators_available_at_s":-2,"bounds_available_at_s":-2,
      "received_at_s":[-0.25,0.3125],"qualified_clock":true,"ordered_ties":true,
      "operators_qualified":true,"independent_bounds_qualified":true,
      "windows":[q["candidates"][0]["window"].clone(),q["recent_window"].clone(),q["target_window"].clone()],
      "curvature_cap":1,"readings":[1,1],"errors":[[-0.03125,0.03125],[-0.03125,0.03125]]
    });
    let issued = d
        .run("issue-iv-curvature-aperture", &input, "issued")
        .unwrap();
    assert_eq!(issued["status"], "issued");
    assert_eq!(issued["width_cf"], best["sharp_width_cf"]);
    assert_eq!(
        issued["converted_baseline_width_cf"],
        best["converted_width_cf"]
    );
    q["candidates"][0]["receipt_by_s"] = json!(0.375);
    let late = d
        .run("plan-iv-curvature-aperture-bank", &q, "deadline")
        .unwrap();
    assert_eq!(late["selected"], "middle");
    assert!(!late["sharp_gain_over_converted_choice"].as_bool().unwrap());
    input["received_at_s"][1] = json!(0.5);
    let a = d
        .run("issue-iv-curvature-aperture", &input, "late-a")
        .unwrap();
    input["readings"][1] = json!(-999);
    let b = d
        .run("issue-iv-curvature-aperture", &input, "late-b")
        .unwrap();
    assert_eq!(a, b);
    assert!(a["width_cf"].is_null());
}
#[test]
fn planning_never_accepts_results_and_issue_rejects_an_already_started_target() {
    let d = Temp::new();
    let mut q = bank();
    q["candidates"][0]["report"] = json!(12);
    assert!(d
        .run("plan-iv-curvature-aperture-bank", &q, "hidden")
        .is_none());
    let mut q = bank();
    q["target_window"] = json!({"kind":"boxcar","start_s":0.36,"end_s":0.60});
    assert!(d
        .run("plan-iv-curvature-aperture-bank", &q, "straddle")
        .is_none());
}
