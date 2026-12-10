use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const EX: &str = include_str!("../../../examples/iv-minimax-read-pair/synthetic-opposite.json");
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static C: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-read-pair-{}-{}",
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
            .args(["plan-iv-minimax-read-pair", "--input", "q", "--out", name])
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
fn two_signed_loadings_recover_information_neither_alone_contains() {
    let t = Temp::new();
    let mut q = load();
    assert!(t.call(&q, "signed"));
    let out = t.read("signed");
    assert_eq!(out["status"], "planned");
    let c = &out["certificate"];
    assert_eq!(pair(&c["no_read"]["width_cf"]), (1, 1));
    assert_eq!(c["best_ids"], json!(["balanced"]));
    assert_eq!(c["latest_ids"], json!(["replicate"]));
    let a = &c["pairs"][0];
    assert_eq!(pair(&a["single_widths_cf"][0]), (1, 1));
    assert_eq!(pair(&a["single_widths_cf"][1]), (1, 1));
    assert_eq!(pair(&a["worst_case"]["width_cf"]), (1, 5));
    assert_eq!(pair(&c["pairs"][1]["worst_case"]["width_cf"]), (1, 1));
    assert!(!t.call(&q, "signed"));
    assert_eq!(out, t.read("signed"));
    for p in q["probes"].as_array_mut().unwrap() {
        p["error"] = json!([[0, 1], [0, 1]])
    }
    assert!(t.call(&q, "zero"));
    assert_eq!(
        pair(&t.read("zero")["certificate"]["pairs"][0]["worst_case"]["width_cf"]),
        (0, 1)
    );
}
#[test]
fn constant_shifts_signed_error_translate_report_not_ambiguity() {
    let t = Temp::new();
    let mut q = load();
    for p in q["probes"].as_array_mut().unwrap() {
        p["error"] = json!([[1, 10], [3, 10]])
    }
    assert!(t.call(&q, "shifted"));
    let c = &t.read("shifted")["certificate"]["pairs"][0]["worst_case"];
    assert_eq!(pair(&c["width_cf"]), (1, 5));
    for name in ["low_world", "high_world"] {
        let w = &c[name];
        let (gn, gd) = pair(&w["gain_cf"]);
        let (bn, bd) = pair(&w["offset_cf"]);
        for (j, r) in [1, -1].iter().enumerate() {
            let (en, ed) = pair(&w["errors_cf"][j]);
            let (yn, yd) = pair(&c["same_report_cf"][j]);
            assert!(10 * en >= ed && 10 * en <= 3 * ed);
            assert_eq!(
                yn * gd * bd * ed,
                yd * (r * gn * bd * ed + bn * gd * ed + en * gd * bd)
            );
        }
    }
}
#[test]
fn calibration_equalities_and_degenerate_differences_remain_closed() {
    let t = Temp::new();
    let mut q = load();
    q["calibration"] = json!([{"id":"past","voltage":[0,1],"acquired_tick":1,"received_tick":2,
        "device":[[0,1],[0,1]],"reference":[[0,1],[0,1]],"latent":[[0,1],[0,1]]}]);
    assert!(t.call(&q, "line"));
    let c = t.read("line")["certificate"].clone();
    for item in c["pairs"].as_array().unwrap() {
        assert_eq!(pair(&item["worst_case"]["width_cf"]), (1, 5)); // offset fixed, each unit loading has same individual information
    }
    assert_eq!(c["best_ids"], json!(["balanced", "replicate"]));
    q["gain"] = json!([[1, 1], [1, 1]]);
    assert!(t.call(&q, "point"));
    assert_eq!(t.read("point")["certificate"]["recommend_no_read"], true);
    q["calibration"][0]["device"] = json!([[2, 1], [3, 1]]);
    assert!(t.call(&q, "empty"));
    assert_eq!(t.read("empty")["status"], "calibration_incompatible");
}
#[test]
fn no_eligible_pairs_remain_in_denominator_and_refuse_malformed_plans() {
    let t = Temp::new();
    let mut q = load();
    q["probes"][1]["acquire_tick"] = json!(7);
    q["pairs"][1]["attainable"] = json!(false);
    assert!(t.call(&q, "hold"));
    let z = t.read("hold");
    assert_eq!(z["status"], "hold_no_eligible");
    let c = &z["certificate"];
    assert_eq!(c["pairs"][0]["status"], "hold_timing");
    assert_eq!(c["pairs"][1]["status"], "hold_unattainable");
    assert_eq!(c["registered_count"], 2);
    assert_eq!(c["eligible_count"], 0);
    assert!(c["pairs"][0]["worst_case"].is_null());
    q["joint_independent_probe_errors_qualified"] = json!(false);
    assert!(t.call(&q, "unqualified"));
    assert_eq!(t.read("unqualified")["status"], "hold_unqualified");
    for variant in 0..5 {
        let mut q = load();
        match variant {
            0 => q["probes"][2]["cost"] = json!(2),
            1 => q["pairs"][0]["second"] = json!("positive"),
            2 => q["pairs"][0]["second"] = json!("unregistered"),
            3 => q["probes"][1]["observed_report"] = json!([2, 1]),
            _ => q["probes"][1]["voltage"] = q["target"][0]["voltage"].clone(),
        }
        let file = format!("bad{variant}");
        assert!(!t.call(&q, &file));
        assert!(!t.0.join(file).exists());
    }
}
