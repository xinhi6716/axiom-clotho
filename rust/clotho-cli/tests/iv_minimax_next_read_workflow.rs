use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const EX: &str = include_str!("../../../examples/iv-minimax-next-read/synthetic-gain.json");
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static C: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-next-read-{}-{}",
            std::process::id(),
            C.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn call(&self, q: &Value, name: &str) -> bool {
        fs::write(self.0.join("q"), q.to_string()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args(["plan-iv-minimax-next-read", "--input", "q", "--out", name])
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
fn load() -> Value {
    serde_json::from_str(EX).unwrap()
}
fn pair(x: &Value) -> (i64, i64) {
    let mut p = 1_i64;
    let mut q = 0_i64;
    for term in x[1].as_array().unwrap().iter().rev() {
        let a = i64::from_str_radix(term.as_str().unwrap(), 2).unwrap();
        (p, q) = (a * p + q, p);
    }
    if x[0] == true {
        p = -p;
    }
    (p, q)
}
#[test]
fn known_gain_flat_control_and_no_overwrite() {
    let t = Temp::new();
    let q = load();
    assert!(t.call(&q, "o"));
    let out = t.read("o");
    assert_eq!(out["status"], "planned");
    let c = &out["certificate"];
    assert_eq!(pair(&c["no_read"]["width_cf"]), (1, 1));
    assert_eq!(pair(&c["candidates"][0]["worst_case"]["width_cf"]), (1, 10));
    assert_eq!(pair(&c["candidates"][1]["worst_case"]["width_cf"]), (1, 1));
    assert_eq!(c["best_ids"], json!(["tracks-gain"]));
    assert_eq!(c["recommend_no_read"], false);
    assert!(!t.call(&q, "o"));
    assert_eq!(t.read("o"), out);
}
#[test]
fn signed_contrast_unknown_offset_and_asymmetric_error() {
    let t = Temp::new();
    let mut q = load();
    q["offset"] = json!([[0, 1], [1, 1]]);
    q["target"] = json!([{"id":"zero","voltage":[3,1],"reference":[[0,1],[0,1]],"latent":[[0,1],[0,1]],"weight":[-1,1]},
       {"id":"sense","voltage":[4,1],"reference":[[1,1],[1,1]],"latent":[[0,1],[0,1]],"weight":[1,1]}]);
    q["candidates"][1]["reference"] = json!([[2, 1], [2, 1]]);
    for x in q["candidates"].as_array_mut().unwrap() {
        x["error"] = json!([[-1, 20], [3, 20]]);
    }
    assert!(t.call(&q, "a"));
    let c = t.read("a")["certificate"].clone();
    assert_eq!(pair(&c["candidates"][0]["worst_case"]["width_cf"]), (1, 1));
    let w = &c["candidates"][1]["worst_case"];
    assert_eq!(pair(&w["width_cf"]), (3, 5));
    assert_eq!(c["best_ids"], json!(["flat"]));
    for name in ["low_world", "high_world"] {
        assert_eq!(w[name]["knots_cf"].as_array().unwrap().len(), 2);
        assert!(w[name]["observation"]["true_cf"].is_array());
    }
    // With offset incorrectly clamped to zero the two widths would be 1/5,1/10.
    q["offset"] = json!([[0, 1], [0, 1]]);
    assert!(t.call(&q, "fixed"));
    let v = t.read("fixed");
    assert_eq!(
        pair(&v["certificate"]["candidates"][1]["worst_case"]["width_cf"]),
        (1, 10)
    );
}
#[test]
fn calibration_equality_segment_can_eliminate_every_read_advantage() {
    let t = Temp::new();
    let mut q = load();
    q["offset"] = json!([[0, 1], [1, 1]]);
    q["calibration"] = json!([{"id":"past","voltage":[-1,1],"acquired_tick":1,"received_tick":3,
       "device":[[2,1],[2,1]],"reference":[[1,1],[1,1]],"latent":[[0,1],[0,1]]}]);
    assert!(t.call(&q, "segment"));
    let c = t.read("segment")["certificate"].clone();
    assert_eq!(pair(&c["no_read"]["width_cf"]), (0, 1));
    assert_eq!(c["best_ids"], json!(["tracks-gain", "flat"]));
    assert_eq!(c["recommend_no_read"], true);
    q["calibration"][0]["device"] = json!([[10, 1], [10, 1]]);
    assert!(t.call(&q, "impossible"));
    assert_eq!(t.read("impossible")["status"], "calibration_incompatible");
    q["calibration"][0]["received_tick"] = json!(5);
    assert!(t.call(&q, "late"));
    assert_eq!(t.read("late")["status"], "hold_timing");
}
#[test]
fn late_choice_is_retained_distinct_from_unattainable_or_missing() {
    let t = Temp::new();
    let mut q = load();
    q["candidates"][0]["available_tick"] = json!(15);
    assert!(t.call(&q, "one"));
    let c = t.read("one")["certificate"].clone();
    assert_eq!(c["candidates"][0]["status"], "hold_timing");
    assert!(c["candidates"][0]["worst_case"].is_null());
    assert_eq!(c["latest_ids"], json!(["flat"]));
    assert_eq!(c["eligible_count"], 1);
    assert_eq!(c["registered_count"], 2);
    q["candidates"][1]["attainable"] = json!(false);
    assert!(t.call(&q, "none"));
    let a = t.read("none");
    assert_eq!(a["status"], "hold_no_eligible");
    assert!(a["certificate"]["best_ids"].as_array().unwrap().is_empty());
    q["clock"] = Value::Null;
    assert!(t.call(&q, "missing"));
    assert_eq!(t.read("missing")["status"], "hold_missing_input");
    q["nondisturbing_route_qualified"] = json!(false);
    assert!(t.call(&q, "dis"));
    assert_eq!(t.read("dis")["status"], "hold_unqualified");
}
#[test]
fn future_labels_duplicate_voltages_mixed_costs_and_bad_calibration_refused() {
    for path in ["label", "duplicate", "cost", "invalid"] {
        let mut q = load();
        let t = Temp::new();
        match path {
            "label" => q["candidates"][0]["observed_report"] = json!([1, 1]),
            "duplicate" => q["target"][0]["voltage"] = q["candidates"][0]["voltage"].clone(),
            "cost" => q["candidates"][1]["cost"] = json!(2),
            _ => q["gain"] = json!([[0, 1], [1, 1]]),
        }
        assert!(!t.call(&q, path));
        assert!(!t.0.join(path).exists());
    }
}
