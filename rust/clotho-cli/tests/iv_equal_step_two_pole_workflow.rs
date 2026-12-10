use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const EX: &str = include_str!("../../../examples/equal-step-two-pole/pure-fixture.json");

struct TestDir(PathBuf);
impl TestDir {
    fn new() -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "clotho-two-fixed-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        TestDir(path)
    }
    fn run(&self, input: &Value, output: &str) -> bool {
        fs::write(self.0.join("q.json"), input.to_string()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args([
                "audit-iv-equal-step-two-pole",
                "--input",
                "q.json",
                "--out",
                output,
            ])
            .output()
            .unwrap()
            .status
            .success()
    }
    fn read(&self, output: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(output)).unwrap()).unwrap()
    }
}
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn pure_fixture_remains_compatible_and_no_overwrite() {
    let t = TestDir::new();
    let mut q: Value = serde_json::from_str(EX).unwrap();
    assert!(t.run(&q, "pure"));
    let p = t.read("pure");
    assert_eq!(p["status"], "two_fixed_poles_compatible");
    assert_eq!(p["certificate"]["endpoints_attained"], true);
    q["reports"][4] = json!([42, 128]);
    assert!(!t.run(&q, "pure"));
    assert_eq!(t.read("pure"), p);
    assert!(t.run(&q, "departure"));
    assert_eq!(t.read("departure")["status"], "two_fixed_poles_excluded");
}

#[test]
fn open_ends_relaxation_and_missing_qualification() {
    let t = TestDir::new();
    let mut q: Value = serde_json::from_str(EX).unwrap();
    q["pole_ratios"] = json!([[1, 4], [1, 2]]);
    q["curvature_cap"] = json!([1, 1]);
    q["reports"] = json!([[0, 1], [0, 1], [0, 1], [0, 1], [75, 56]]);
    assert!(t.run(&q, "boundary"));
    let p = t.read("boundary");
    assert_eq!(p["status"], "two_fixed_poles_excluded");
    assert_eq!(p["certificate"]["independent_compatible"], true);
    assert_eq!(p["certificate"]["endpoints_attained"], false);
    q["independent_calibration_qualified"] = json!(false);
    q["pole_ratios"] = json!("not registered");
    assert!(t.run(&q, "hold"));
    assert_eq!(
        t.read("hold"),
        json!({"schema":"clotho.iv-equal-step-two-pole-audit.v1","status":"hold_unqualified","certificate":null})
    );
    q["independent_calibration_qualified"] = json!(true);
    assert!(!t.run(&q, "bad"));
    assert!(!t.0.join("bad").exists());
}
