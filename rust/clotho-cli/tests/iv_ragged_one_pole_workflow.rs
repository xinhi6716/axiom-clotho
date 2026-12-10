use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};
const EX: &str = include_str!("../../../examples/ragged-one-pole/strict-gap.json");
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-ragged-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, src: &str, name: &str) -> Output {
        fs::write(self.0.join("query"), src).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args([
                "audit-iv-ragged-one-pole",
                "--input",
                "query",
                "--out",
                name,
            ])
            .output()
            .unwrap()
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

#[test]
fn published_ragged_example_and_an_open_rational_boundary() {
    let d = Temp::new();
    assert!(d.run(EX, "gap").status.success());
    let v = d.read("gap");
    assert_eq!(v["status"], "fixed_rate_fixture_excluded");
    assert_eq!(v["certificate"]["independent_compatible"], true);
    assert_eq!(v["certificate"]["endpoints_attained"], false);
    let original = fs::read(d.0.join("gap")).unwrap();
    let mut q: Value = serde_json::from_str(EX).unwrap();
    for (v, name, s) in [
        (json!([107, 70]), "tie", "fixed_rate_fixture_excluded"),
        (json!([106, 70]), "inside", "fixed_rate_fixture_compatible"),
    ] {
        q["reports"][3] = v;
        assert!(d.run(&q.to_string(), name).status.success());
        assert_eq!(d.read(name)["status"], s);
    }
    assert!(!d.run(&q.to_string(), "gap").status.success());
    assert_eq!(fs::read(d.0.join("gap")).unwrap(), original);
}

#[test]
fn unqualified_or_missing_packet_yields_no_numeric_certificate() {
    let d = Temp::new();
    for (i, key) in [
        "same_path_qualified",
        "grid_and_rate_qualified",
        "hard_bounds_qualified",
    ]
    .into_iter()
    .enumerate()
    {
        let mut q: Value = serde_json::from_str(EX).unwrap();
        q[key] = json!(false);
        q["reports"] = json!("markbad");
        let s = q.to_string().replace("\"markbad\"", "1e9999");
        let name = format!("hidden{i}");
        assert!(d.run(&s, &name).status.success());
        assert_eq!(
            d.read(&name),
            json!({"schema":"clotho.iv-ragged-one-pole-audit.v1","status":"hold_unqualified","certificate":null})
        );
    }
    let mut q: Value = serde_json::from_str(EX).unwrap();
    q["reports"] = Value::Null;
    assert!(d.run(&q.to_string(), "missing").status.success());
    assert_eq!(d.read("missing")["status"], "hold_missing_inputs");
    assert_eq!(d.read("missing")["certificate"], Value::Null);
}

#[test]
fn active_malformed_rationals_unknown_and_duplicate_fields_refuse_new_output() {
    let d = Temp::new();
    for (k, v) in [
        ("step_s", json!([0, 1])),
        ("step_s", json!([1, 0])),
        ("pole_ratio", json!(0.5)),
        ("sample_ticks", json!([0, 1, 2, 2])),
        ("reports", json!([[0, 1], [0, 1], [0, 1], [1.2, 3]])),
        ("signed_errors", json!([])),
        ("rate_candidates", json!([[1, 2]])),
    ] {
        let mut q: Value = serde_json::from_str(EX).unwrap();
        q[k] = v;
        assert!(!d.run(&q.to_string(), "bad").status.success());
        assert!(!d.0.join("bad").exists());
    }
    let dup = EX.replacen("\"schema\":", "\"same_path_qualified\":true,\"schema\":", 1);
    assert!(!d.run(&dup, "bad").status.success());
    assert!(!d.0.join("bad").exists());
}
