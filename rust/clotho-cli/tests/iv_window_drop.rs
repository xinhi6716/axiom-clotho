//! Actual executable round trips; no mock scoring API.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const PLAN: &str = include_str!("../../../examples/iv_window_drop/plan.json");
const ACTION: &str = include_str!("../../../examples/iv_window_drop/action.json");
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-drop-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn write(&self, k: &str, v: &Value) {
        fs::write(self.0.join(k), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn read(&self, k: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(k)).unwrap()).unwrap()
    }
    fn digest(&self, k: &str) -> String {
        format!("{:x}", Sha256::digest(fs::read(self.0.join(k)).unwrap()))
    }
    fn run(&self, cmd: &[&str]) -> bool {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args(cmd)
            .output()
            .unwrap()
            .status
            .success()
    }
    fn issue(&self, p: &Value) {
        self.write("p", p);
        assert!(self.run(&["issue-iv-curve-plane", "--input", "p", "--out", "i"]));
    }
    fn predict(&self, a: &Value) -> bool {
        self.write("a", a);
        self.run(&[
            "predict-iv-window-drop",
            "--plan",
            "p",
            "--issue",
            "i",
            "--input",
            "a",
            "--out",
            "o",
        ])
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn fixtures() -> (Value, Value) {
    (
        serde_json::from_str(PLAN).unwrap(),
        serde_json::from_str(ACTION).unwrap(),
    )
}
fn bind(p: &mut Value, a: &Value) {
    p["window_drop_contract"] = [
        "window",
        "threshold",
        "comparison",
        "registered_tick",
        "joint_residual_box_qualified",
    ]
    .iter()
    .map(|&k| (k.to_string(), a[k].clone()))
    .collect::<serde_json::Map<String, Value>>()
    .into();
}
fn execute(mut p: Value, mut a: Value) -> Value {
    let d = Dir::new();
    bind(&mut p, &a);
    d.issue(&p);
    a["plan_sha256"] = d.digest("p").into();
    assert!(d.predict(&a));
    d.read("o")
}
fn cf(mut n: i64, mut d: i64) -> Value {
    let sign = n < 0;
    n = n.abs();
    let mut digits = Vec::new();
    loop {
        digits.push(format!("{:b}", n / d));
        let r = n % d;
        if r == 0 {
            break;
        }
        n = d;
        d = r;
    }
    json!([sign, digits])
}
#[test]
fn synthetic_certified_drop_without_a_guaranteed_fixed_edge() {
    let d = Dir::new();
    fs::write(d.0.join("p"), PLAN).unwrap();
    fs::write(d.0.join("a"), ACTION).unwrap();
    assert!(d.run(&["issue-iv-curve-plane", "--input", "p", "--out", "i"]));
    let cmd = [
        "predict-iv-window-drop",
        "--plan",
        "p",
        "--issue",
        "i",
        "--input",
        "a",
        "--out",
        "o",
    ];
    assert!(d.run(&cmd));
    let j = d.read("o");
    assert_eq!(j["status"], "predicted");
    assert_eq!(
        j["joint"],
        json!({"bounds_cf":[cf(3,4),cf(5,2)],"decision":"must_hit"})
    );
    assert_eq!(
        j["independent_knots"],
        json!({"bounds_cf":[cf(-13,4),cf(21,2)],"decision":"abstain"})
    );
    for e in j["edges"].as_array().unwrap() {
        assert_eq!(e["bounds_cf"], json!([cf(-1, 2), cf(5, 2)]));
    }
    assert_eq!(j["edges"][0]["indices"], json!([1, 2]));
    assert_eq!(j["edges"][1]["bias_uv"], json!([200000, 300000]));
    assert_eq!(j["issue_sha256"], d.digest("i"));
    assert_eq!(j["action_sha256"], d.digest("a"));
    assert_eq!(j["joint_witnesses"].as_array().unwrap().len(), 2);
    assert!(!d.run(&cmd));
    assert_eq!(d.read("o"), j);
}
#[test]
fn strict_nonstrict_ties_and_real_signed_negative_drops() {
    let (p, a) = fixtures();
    for (t, cm, answer) in [
        (json!([3, 4]), "gt", "abstain"),
        (json!([5, 2]), "ge", "abstain"),
        (json!([5, 2]), "gt", "impossible"),
        (json!([1, 2]), "gt", "must_hit"),
    ] {
        let mut a = a.clone();
        a["threshold"] = t;
        a["comparison"] = cm.into();
        assert_eq!(execute(p.clone(), a)["joint"]["decision"], answer);
    }
    let mut p = p;
    p["radius"] = json!([0, 1]);
    p["support"] = json!([[[1, 1], [0, 1]]]);
    for i in 1..=3 {
        p["rows"][i] =
            json!({"base":[i as i64-2,1],"gain_loading":[0,1],"zero_loading":[0,1],"scale":[1,1]});
    }
    let j = execute(p.clone(), a.clone());
    assert_eq!(j["joint"]["bounds_cf"], json!([cf(-1, 1), cf(-1, 1)]));
    assert_eq!(j["joint"]["decision"], "impossible");
    for i in 1..=3 {
        p["rows"][i]["base"] = json!([-(i as i64), 1]);
    }
    for (cm, answer) in [("gt", "impossible"), ("ge", "must_hit")] {
        let mut a = a.clone();
        a["threshold"] = json!([1, 1]);
        a["comparison"] = cm.into();
        let j = execute(p.clone(), a);
        assert_eq!(j["joint"]["bounds_cf"], json!([cf(1, 1), cf(1, 1)]));
        assert_eq!(j["joint"]["decision"], answer);
    }
}
#[test]
fn reject_cross_branch_backdating_changed_threshold_tampering_or_target() {
    let (p, a) = fixtures();
    for (k, v) in [
        ("window", json!([3, 4])),
        ("window", json!([0, 0])),
        ("window", json!([0, 77])),
        ("threshold", json!([0, 1])),
        ("threshold", json!([1, 0])),
        ("comparison", json!("lt")),
        ("fixture_id", json!("other")),
        ("plan_sha256", json!("not-a-hash")),
        ("observed", json!([1, 2, 3])),
    ] {
        let d = Dir::new();
        d.issue(&p);
        let mut a = a.clone();
        a["plan_sha256"] = d.digest("p").into();
        a[k] = v;
        assert!(!d.predict(&a), "{k}");
        assert!(!d.0.join("o").exists());
    }
    let d = Dir::new();
    d.issue(&p);
    let mut a = a;
    a["plan_sha256"] = d.digest("p").into();
    a["threshold"] = json!([1, 2]);
    assert!(!d.predict(&a));
    a["threshold"] = json!([3, 4]);
    let mut raw = fs::read(d.0.join("i")).unwrap();
    raw.push(b' ');
    fs::write(d.0.join("i"), raw).unwrap();
    assert!(!d.predict(&a));
    assert!(!d.0.join("o").exists());
}
#[test]
fn legacy_uncertified_late_and_ineligible_paths_emit_no_numeric_results() {
    let (p, a) = fixtures();
    let checked = |j: Value, status: &str| {
        assert_eq!(j["status"], status);
        for k in ["joint", "edges", "joint_witnesses", "independent_knots"] {
            assert!(j[k].is_null());
        }
    };
    let mut late = a.clone();
    late["registered_tick"] = 2.into();
    checked(execute(p.clone(), late), "hold_action_not_preregistered");
    let mut uncert = a.clone();
    uncert["joint_residual_box_qualified"] = false.into();
    checked(execute(p.clone(), uncert), "hold_uncertified_residual_box");
    let mut bad = p.clone();
    bad["issue_tick"] = 6.into();
    checked(execute(bad, a.clone()), "hold_ineligible_clock");
    let mut bad = p.clone();
    bad["joint_path_qualified"] = false.into();
    checked(execute(bad, a.clone()), "hold_unqualified_transfer");
    let mut legacy = p;
    legacy
        .as_object_mut()
        .unwrap()
        .remove("window_drop_contract");
    let d = Dir::new();
    d.issue(&legacy);
    let mut a = a;
    a["plan_sha256"] = d.digest("p").into();
    assert!(d.predict(&a));
    checked(d.read("o"), "hold_action_not_bound");
}
