use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-continuous-clock-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn run(i: &Path, o: &Path) -> bool {
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("plan-iv-continuous-clock-probe")
        .arg("--input")
        .arg(i)
        .arg("--out")
        .arg(o)
        .output()
        .unwrap()
        .status
        .success()
}
fn fixture() -> Value {
    serde_json::from_slice(include_bytes!(
        "../../../examples/iv-continuous-clock/plan.json"
    ))
    .unwrap()
}
fn exec(q: &Value, out: &str, success: bool, d: &Dir) -> Value {
    let i = d.0.join("plan.json");
    let o = d.0.join(out);
    fs::write(&i, serde_json::to_vec(q).unwrap()).unwrap();
    assert_eq!(run(&i, &o), success);
    if success {
        serde_json::from_slice(&fs::read(o).unwrap()).unwrap()
    } else {
        assert!(!o.exists());
        Value::Null
    }
}
#[test]
fn scalar_clock_predicts_full_signed_curve_and_retains_witnesses() {
    let d = Dir::new();
    let mut q = fixture();
    let v = exec(&q, "ranked", true, &d);
    let r = &v["result"];
    assert_eq!(v["status"], "predicted_strict_worst_case_improvement");
    assert_eq!(r["selected_probe_id"], "separating");
    assert_eq!(r["baseline"]["diameter_a_cf"], json!([false, ["1010"]]));
    assert_eq!(
        r["probes"][0]["diameter_a_cf"],
        r["baseline"]["diameter_a_cf"]
    );
    assert_eq!(r["probes"][1]["diameter_a_cf"], json!([false, ["0"]]));
    for z in r["probes"].as_array().unwrap() {
        for w in z["worlds"].as_array().unwrap() {
            assert_eq!(w["curve_a_cf"].as_array().unwrap().len(), 4);
            assert_eq!(w["reference_ticks_cf"].as_array().unwrap().len(), 3);
            assert!(w["true_lag_ticks_cf"].is_array());
        }
    }
    let old = fs::read(d.0.join("ranked")).unwrap();
    assert!(!run(&d.0.join("plan.json"), &d.0.join("ranked")));
    assert_eq!(old, fs::read(d.0.join("ranked")).unwrap());
    q["probes"][1]["error_ticks"] = json!([1, 1]);
    let v = exec(&q, "touch", true, &d);
    assert!(v["result"]["selected_probe_index"].is_null());
    assert_eq!(
        v["result"]["probes"][1]["common_report_ticks_cf"],
        json!([false, ["1001"]])
    );
}
#[test]
fn no_hindsight_or_feature_substitution_and_qualification_is_explicit() {
    let d = Dir::new();
    let mut q = fixture();
    q["equal_cost_blind_clock_read_qualified"] = json!(false);
    assert_eq!(
        exec(&q, "hold", true, &d)["status"],
        "hold_unqualified_or_not_prospective"
    );
    q = fixture();
    q["capture_tick"] = q["target_tick"].clone();
    assert!(exec(&q, "late", true, &d)["result"].is_null());
    q = fixture();
    q["actual_target_current"] = json!([1, 1]);
    exec(&q, "bad1", false, &d);
    q = fixture();
    q["probes"][0]["to_reference_id"] = json!("target");
    exec(&q, "bad2", false, &d);
    q = fixture();
    q["cells"][0]["vertices"][0]["curve_a"] = json!([[1, 1]]);
    exec(&q, "bad3", false, &d);
    q = fixture();
    q["cells"][1]["id"] = q["cells"][0]["id"].clone();
    exec(&q, "bad4", false, &d);
}
