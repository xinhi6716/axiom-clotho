use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

struct Temp(std::path::PathBuf);
impl Temp {
    fn new() -> Self {
        use std::sync::atomic::{AtomicU32, Ordering};
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-clock-threshold-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn run(input: &Path, output: &Path) -> bool {
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("plan-iv-clock-threshold")
        .arg("--input")
        .arg(input)
        .arg("--out")
        .arg(output)
        .output()
        .unwrap()
        .status
        .success()
}

#[test]
fn separating_clock_bit_is_exact_and_does_not_fill_mode_gaps() {
    let fixture = include_bytes!("../../../examples/iv_clock_threshold/separating.json");
    let dir = Temp::new();
    let input = dir.path().join("plan.json");
    let output = dir.path().join("selected.json");
    fs::write(&input, fixture).unwrap();
    assert!(run(&input, &output));
    let bytes = fs::read(&output).unwrap();
    let result: Value = serde_json::from_slice(&bytes).unwrap();
    let p = &result["result"];
    assert_eq!(p["selected_cut"], json!([0, 1]));
    assert_eq!(p["baseline_diameter_cf"], json!([false, ["1"]]));
    assert_eq!(
        p["cuts"][0]["worst_posterior_diameter_cf"],
        json!([false, ["0"]])
    );
    assert!(p["cuts"][0]["low_possible"]["mode_bounds_cf"][1].is_null());
    assert!(p["cuts"][0]["high_possible"]["mode_bounds_cf"][0].is_null());
    assert!(p["cuts"][2]["high_possible"]["response_bounds_cf"].is_null());
    assert!(!run(&input, &output));
    assert_eq!(fs::read(output).unwrap(), bytes);
}

#[test]
fn same_visible_clock_and_boundary_ties_do_not_credit_foresight() {
    let fixture = include_bytes!("../../../examples/iv_clock_threshold/separating.json");
    let dir = Temp::new();
    let input = dir.path().join("plan.json");
    let mut q: Value = serde_json::from_slice(fixture).unwrap();
    q["cells"][1]["vertices"][0]["lag"] = json!([-1, 1]);
    fs::write(&input, serde_json::to_vec(&q).unwrap()).unwrap();
    let output = dir.path().join("no_information.json");
    assert!(run(&input, &output));
    let result: Value = serde_json::from_slice(&fs::read(output).unwrap()).unwrap();
    assert_eq!(result["status"], "no_strict_worst_case_improvement");
    assert!(result["result"]["selected_cut"].is_null());

    q["cells"][1]["vertices"][0]["lag"] = json!([1, 1]);
    q["ambiguity"] = json!([1, 1]);
    q["cuts"] = json!([[0, 1]]);
    fs::write(&input, serde_json::to_vec(&q).unwrap()).unwrap();
    let output = dir.path().join("boundary.json");
    assert!(run(&input, &output));
    let result: Value = serde_json::from_slice(&fs::read(output).unwrap()).unwrap();
    assert!(result["result"]["selected_cut"].is_null());
    assert_eq!(
        result["result"]["cuts"][0]["low_possible"],
        result["result"]["cuts"][0]["high_possible"]
    );

    q["probe_tick"] = q["target_tick"].clone();
    fs::write(&input, serde_json::to_vec(&q).unwrap()).unwrap();
    let output = dir.path().join("hold.json");
    assert!(run(&input, &output));
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(output).unwrap()).unwrap()["status"],
        "hold_unqualified_or_not_prospective"
    );
    q["future_observed_current"] = json!([23, 1]);
    fs::write(&input, serde_json::to_vec(&q).unwrap()).unwrap();
    let output = dir.path().join("refused.json");
    assert!(!run(&input, &output));
    assert!(!output.exists());
}
