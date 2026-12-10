use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const EX: &str = include_str!("../../../examples/iv_boxed_affine_fifth.json");
const CMD: &str = "predict-iv-boxed-affine-fifth";
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "clotho-boxed-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&d).unwrap();
        Self(d)
    }
    fn run(&self, v: &Value, out: &str) -> bool {
        fs::write(self.0.join("q"), v.to_string()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args([CMD, "--query", "q", "--out", out])
            .output()
            .unwrap()
            .status
            .success()
    }
    fn get(&self, out: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(out)).unwrap()).unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn ex() -> Value {
    serde_json::from_str(EX).unwrap()
}
#[test]
fn serialized_common_witnesses_and_no_overwrite() {
    let t = Temp::new();
    let q = ex();
    assert!(t.run(&q, "p"));
    let p = t.get("p");
    assert_eq!(p["status"], "issued");
    let r = &p["result"];
    assert_eq!(r["witnesses"][0]["reported_cf"], r["reported_band_cf"][0]);
    assert_eq!(r["witnesses"][1]["reported_cf"], r["reported_band_cf"][1]);
    assert_eq!(r["witnesses"][0]["rate_cf"], json!([false, ["0", "100"]]));
    assert_eq!(
        r["witnesses"][0]["past_cf"][3],
        json!([false, ["11", "1", "11"]])
    );
    assert_eq!(p["query"], q);
    assert!(!t.run(&q, "p"));
    assert_eq!(t.get("p"), p);
}
#[test]
fn eligibility_precedes_numbers_and_blocks_time_travel() {
    let t = Temp::new();
    for (key, val, status) in [
        ("operator", json!("boxcar"), "hold_nonpoint_operator"),
        ("same_clock_qualified", json!(false), "hold_clock"),
        ("independent_bounds_qualified", json!(false), "hold_bounds"),
        ("registered_tick", json!(10), "hold_chronology"),
        ("received_ticks", json!([9, 22, 32, 42]), "hold_chronology"),
        ("received_ticks", json!([44, 22, 32, 42]), "hold_chronology"),
        ("sample_ticks", json!([10, 20, 30, 41]), "hold_grid"),
        ("target_tick", json!(51), "hold_grid"),
        ("issue_tick", json!(50), "hold_chronology"),
    ]
    .into_iter()
    {
        let mut q = ex();
        q[key] = val;
        q["readings"] = json!("ineligible-payload");
        let name = format!("p{}", fs::read_dir(&t.0).unwrap().count());
        assert!(t.run(&q, &name));
        let p = t.get(&name);
        assert_eq!(p["status"], status);
        assert!(p["result"].is_null() && p["query"]["readings"].is_null());
    }
}
#[test]
fn impossible_invalid_missing_and_held_are_distinct() {
    let t = Temp::new();
    let mut q = ex();
    q["readings"] = json!([[0, 1], [0, 1], [0, 1], [20, 1]]);
    assert!(t.run(&q, "impossible"));
    assert_eq!(t.get("impossible")["status"], "prefix_incompatible");
    q["rate_band"] = Value::Null;
    assert!(t.run(&q, "missing"));
    assert_eq!(t.get("missing")["status"], "hold_missing_model_inputs");
    let mut q = ex();
    q["held_report"] = json!([6, 1]);
    assert!(!t.run(&q, "injected"));
    assert!(!t.0.join("injected").exists());
    let mut q = ex();
    q["rate_band"] = json!([[1, 3], [1, 4]]);
    assert!(!t.run(&q, "badband"));
    assert!(!t.0.join("badband").exists());
}
