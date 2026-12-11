//! Run the public label-free planner through the sampler's actual entry point.
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-odd-design-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, q: &Value, out: &str) -> bool {
        fs::write(self.0.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args(["plan-iv-fourth-odd-standard", "--input", "q", "--out", out])
            .output()
            .unwrap()
            .status
            .success()
    }
    fn read(&self, out: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(out)).unwrap()).unwrap()
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn query() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/iv-fourth-odd-standard/design.json"
    ))
    .unwrap()
}

#[test]
fn equal_cost_changes_the_guaranteed_decision() {
    let s = Work::new();
    let q = query();
    assert!(s.run(&q, "a"));
    let v = s.read("a");
    assert_eq!(
        v["optimal_ids"],
        json!(["plus-three-fifths", "minus-three-fifths"])
    );
    assert_eq!(
        v["candidates"][0]["guaranteed_nonquadratic_at_magnitude"],
        false
    );
    assert_eq!(
        v["candidates"][2]["guaranteed_nonquadratic_at_magnitude"],
        true
    );
    assert!(v["candidates"][0]["blind_pair"]["cubic_coefficients_ascending_cf"].is_array());
    assert_eq!(v["candidates"][5]["status"], "different_path");
    let original = fs::read(s.0.join("a")).unwrap();
    assert!(!s.run(&q, "a"));
    assert_eq!(original, fs::read(s.0.join("a")).unwrap());
}
#[test]
fn chronology_attainment_path_and_leakage_are_not_assumed() {
    let s = Work::new();
    let mut q = query();
    q["anchor_ticks"] = json!([1, 2, 4]);
    assert!(s.run(&q, "clock"));
    assert_eq!(s.read("clock")["status"], "hold_anchor_clock_or_validity");
    q = query();
    q["cartesian_hard_errors"] = json!(false);
    assert!(s.run(&q, "held"));
    assert!(s.read("held")["candidates"].is_null());
    q = query();
    for x in q["candidates"].as_array_mut().unwrap() {
        x["planned_tick"] = json!(4);
    }
    q["candidates"][0]["qualified_attainable"] = json!(false);
    q["candidates"][1]["cost_units"] = json!(2);
    assert!(s.run(&q, "none"));
    let o = s.read("none");
    assert_eq!(o["status"], "hold_no_eligible_future_standard");
    assert_eq!(o["candidates"][0]["status"], "unqualified_attainment");
    assert_eq!(o["candidates"][1]["status"], "unequal_cost");
    assert_eq!(o["candidates"][2]["status"], "outside_future_window");
    assert!(o["optimal_ids"].is_null());
    q = query();
    q["future_report"] = json!([0, 1]);
    assert!(!s.run(&q, "leaked"));
    assert!(!s.0.join("leaked").exists());
    q = query();
    q["candidates"][0]["level"] = json!([2, 2]);
    assert!(!s.run(&q, "singular"));
    assert!(!s.0.join("singular").exists());
}
