//! All inputs are synthetic; the command is analysis-only and drives no hardware.
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static CASE: AtomicUsize = AtomicUsize::new(0);
const EXAMPLE: &str = include_str!("../../../examples/paired-affine-history/synthetic-query.json");
fn packet() -> Value {
    serde_json::from_str(EXAMPLE).unwrap()
}
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let d = std::env::temp_dir().join(format!(
            "clotho-paired-line-{}-{}",
            std::process::id(),
            CASE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&d).unwrap();
        Self(d)
    }
    fn execute(&self, q: &str) -> bool {
        let input = self.0.join("query.json");
        let output = self.0.join("res.json");
        fs::write(&input, q).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("audit-iv-paired-affine-history")
            .arg("--input")
            .arg(input)
            .arg("--out")
            .arg(output)
            .output()
            .unwrap()
            .status
            .success()
    }
    fn run(&self, q: &Value) -> Value {
        assert!(self.execute(&q.to_string()));
        let p = self.0.join("res.json");
        let r = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
        fs::remove_file(p).unwrap();
        r
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn adjacent_nulls_pass_but_nonlocal_triple_falsifies_shared_affine() {
    let d = Dir::new();
    let mut q = packet();
    let r = d.run(&q);
    assert_eq!(r["status"], "affine_excluded");
    assert_eq!(r["affine_extra_cf"], json!([false, ["0", "1000"]]));
    assert_eq!(r["adjacent_extra_cf"], json!([false, ["0"]]));
    assert_eq!(r["constant_extra_cf"], json!([false, ["0", "10"]]));
    assert_eq!(
        r["tight_triple"],
        json!({"indices":[0,1,3],"middle_side":"below"})
    );
    assert_eq!(r["witness"]["slope_cf"], json!([false, ["0", "100"]]));
    assert_eq!(r["witness"]["offset_cf"], json!([true, ["0", "1000"]]));
    // Restore compatibility by enlarging the second history's signed errors by 1/8 on both sides at all knots.
    for (i, p) in q["histories"][1]["points"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        p["signed_error"] = json!([[-1, 8], [if i == 2 { 9 } else { 1 }, 8]]);
    }
    let touch = d.run(&q);
    assert_eq!(touch["status"], "compatible");
    assert!(touch["tight_triple"].is_null());
    assert_eq!(touch["affine_extra_cf"], json!([false, ["0"]]));
    // History reversal leaves slack invariant but reverses the sign of the active discrepancy.
    let mut q = packet();
    q["histories"].as_array_mut().unwrap().reverse();
    let rev = d.run(&q);
    assert_eq!(r["affine_extra_cf"], rev["affine_extra_cf"]);
    assert_eq!(rev["tight_triple"]["middle_side"], "above");
}
#[test]
fn arbitrary_common_fixture_and_genuine_affine_drift_are_not_rejected() {
    let d = Dir::new();
    let mut q = packet();
    for (k, t) in [0, 1, 2, 4].iter().enumerate() {
        let f = [9311, -20131, 701, 99][k];
        q["histories"][0]["points"][k]["report"] = json!([f, 1]);
        q["histories"][1]["points"][k]["report"] = json!([f + 2 * t - 3, 1]);
        q["histories"][1]["points"][k]["signed_error"] = json!([[0, 1], [0, 1]]);
    }
    let r = d.run(&q);
    assert_eq!(r["status"], "compatible");
    assert_eq!(r["constant_extra_cf"], json!([false, ["100"]]));
    assert_eq!(r["witness"]["slope_cf"], json!([false, ["10"]]));
    assert_eq!(r["witness"]["offset_cf"], json!([true, ["11"]]));
}
#[test]
fn unknown_mismatched_late_and_overlapping_are_hold_before_numeric_payload() {
    let d = Dir::new();
    let q = packet();
    for (path, v) in [
        ("/common_fixture_qualified", json!(false)),
        ("/matched_preparation_qualified", Value::Null),
        ("/histories/0/reference_id", json!("unknown")),
        ("/registered_tick", json!(10)),
        ("/issue_tick", json!(35)),
        ("/histories/1/points/2/acquired_tick", json!(33)),
        ("/histories/1/points/2/received_tick", json!(31)),
        ("/registered_delays", json!([0, 2, 1, 4])),
        ("/histories/0/points/0/report", Value::Null),
    ] {
        let mut vq = q.clone();
        *vq.pointer_mut(path).unwrap() = v;
        vq["histories"][1]["points"][1]["report"] = json!("not a reading");
        let z = d.run(&vq);
        assert_eq!(z["status"], "hold");
        assert!(
            z["affine_extra_cf"].is_null()
                && z["witness"].is_null()
                && z["differences_cf"].is_null()
        );
    }
    let mut vq = q.clone();
    vq["histories"][1]["trigger_tick"] = json!(14);
    for (k, t) in [0, 1, 2, 4].iter().enumerate() {
        vq["histories"][1]["points"][k]["acquired_tick"] = json!(14 + t);
        vq["histories"][1]["points"][k]["received_tick"] = json!(15 + t);
    }
    assert_eq!(d.run(&vq)["reason"], "overlapping_histories");
    let mut bad = q.clone();
    bad["histories"][0]["points"][1]["signed_error"] = json!([[0, 1], [-1, 1]]);
    assert!(!d.execute(&bad.to_string()));
    assert!(!d.0.join("res.json").exists());
    fs::write(d.0.join("res.json"), b"keep").unwrap();
    assert!(!d.execute(&q.to_string()));
    assert_eq!(fs::read(d.0.join("res.json")).unwrap(), b"keep");
}
