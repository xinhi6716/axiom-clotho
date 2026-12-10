use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const EX: &str = include_str!("../../../examples/two-mode-reference-plan/unequal-noise.json");
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static I: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-pair-plan-{}-{}",
            std::process::id(),
            I.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, v: &Value, name: &str) -> bool {
        fs::write(self.0.join("q"), v.to_string()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args([
                "plan-iv-two-mode-reference-pair",
                "--input",
                "q",
                "--out",
                name,
            ])
            .output()
            .unwrap()
            .status
            .success()
    }
    fn read(&self, name: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn band(v: &Value) -> (i64, i64) {
    let a = v.as_array().unwrap();
    let mut n = 1;
    let mut d = 0;
    for x in a[1].as_array().unwrap().iter().rev() {
        let q = i64::from_str_radix(x.as_str().unwrap(), 2).unwrap();
        (n, d) = (q * n + d, n);
    }
    if a[0] == json!(true) {
        n = -n;
    }
    (n, d)
}
#[test]
fn heterogeneous_noise_changes_the_optimum_and_keeps_fair_controls() {
    let t = Temp::new();
    let mut q: Value = serde_json::from_str(EX).unwrap();
    assert!(t.run(&q, "unequal"));
    let p = t.read("unequal");
    let c = &p["certificate"];
    assert_eq!(p["status"], "planned");
    assert_eq!(c["pairs"].as_array().unwrap().len(), 6);
    assert_eq!(c["optimal_indices"], json!([4]));
    assert_eq!(c["optimal_tick_zero_indices"], json!([2]));
    assert_eq!(c["latest_index"], 5);
    assert_eq!(band(&c["pairs"][4]["halfwidth_cf"]), (217, 256));
    assert_eq!(band(&c["pairs"][2]["halfwidth_cf"]), (107, 104));
    assert_eq!(band(&c["pairs"][5]["halfwidth_cf"]), (19, 16));
    q["options"][0]["halfwidth"] = json!([1, 1]);
    assert!(!t.run(&q, "unequal"));
    assert_eq!(t.read("unequal"), p);
    assert!(t.run(&q, "equal"));
    let c = &t.read("equal")["certificate"];
    assert_eq!(c["optimal_indices"], json!([1]));
    assert_eq!(band(&c["pairs"][1]["halfwidth_cf"]), (169, 256));
}
#[test]
fn receipt_on_target_is_ineligible_and_zero_width_ties_remain() {
    let t = Temp::new();
    let mut q: Value = serde_json::from_str(EX).unwrap();
    q["options"][3]["max_receipt_delay_s"] = json!([1, 1]);
    for a in q["options"].as_array_mut().unwrap() {
        a["halfwidth"] = json!([0, 1]);
    }
    assert!(t.run(&q, "ties"));
    let c = &t.read("ties")["certificate"];
    assert_eq!(c["optimal_indices"], json!([0, 1, 2]));
    assert_eq!(c["latest_index"], 2);
    assert_eq!(
        c["availability"][3]["status"],
        "not_guaranteed_before_target"
    );
    q["clock"]["as_of_s"] = json!([1, 1]);
    assert!(t.run(&q, "late"));
    let p = t.read("late");
    assert_eq!(p["status"], "hold_insufficient_attainable_schedule");
    assert_eq!(
        p["certificate"]["availability"][1]["status"],
        "not_strictly_future"
    );
    assert_eq!(p["certificate"]["latest_index"], Value::Null);
}
#[test]
fn unqualified_metadata_and_malformed_active_design_are_distinct() {
    let t = Temp::new();
    let mut q: Value = serde_json::from_str(EX).unwrap();
    q["options"][1]["id"] = q["options"][0]["id"].clone();
    assert!(!t.run(&q, "bad"));
    assert!(!t.0.join("bad").exists());
    q["signed_error_and_receipt_limits_qualified"] = json!(false);
    assert!(t.run(&q, "hold"));
    let p = t.read("hold");
    assert_eq!(p["status"], "hold_unqualified_design");
    assert_eq!(p["certificate"], Value::Null);
}
