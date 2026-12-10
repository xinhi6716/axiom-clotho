use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const PLAN: &str = include_str!("../../../examples/paired-forecast-loss/synthetic-plan.json");
const HELD: &str = include_str!("../../../examples/paired-forecast-loss/synthetic-held.json");
const SEAL: &str =
    include_str!("../../../examples/paired-forecast-loss/synthetic-seal.template.json");
const RECEIPT: &str =
    include_str!("../../../examples/paired-forecast-loss/synthetic-receipt.template.json");
fn j(s: &str) -> Value {
    serde_json::from_str(s).unwrap()
}
struct T(PathBuf);
impl T {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-paired-loss-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn write(&self, k: &str, v: &Value) {
        fs::write(self.0.join(k), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn hash(&self, k: &str) -> Value {
        json!(format!(
            "{:x}",
            Sha256::digest(fs::read(self.0.join(k)).unwrap())
        ))
    }
    fn run(&self, args: &[&str]) -> bool {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
            .status
            .success()
    }
    fn freeze(&self, p: &Value) -> bool {
        self.write("p", p);
        self.run(&[
            "freeze-iv-paired-forecast-loss",
            "--input",
            "p",
            "--out",
            "f",
        ])
    }
    fn score(&self, out: &str) -> bool {
        self.run(&[
            "score-iv-paired-forecast-loss",
            "--prediction",
            "f",
            "--seal",
            "s",
            "--input",
            "h",
            "--receipt",
            "r",
            "--out",
            out,
        ])
    }
    fn setup(&self) {
        assert!(self.freeze(&j(PLAN)));
        let mut s = j(SEAL);
        s["prediction_sha256"] = self.hash("f");
        self.write("s", &s);
    }
    fn packet(&self, h: &Value) {
        self.write("h", h);
        let mut r = j(RECEIPT);
        r["held_sha256"] = self.hash("h");
        self.write("r", &r);
    }
    fn result(&self, k: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(k)).unwrap()).unwrap()
    }
}
impl Drop for T {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn actual_cli_partial_group_box_and_complete_unknown_without_dropping_devices() {
    let t = T::new();
    t.setup();
    t.packet(&j(HELD));
    assert!(t.score("out"));
    let z = t.result("out");
    assert_eq!(z["status"], "partial");
    assert_eq!(z["scored_rows"], 2);
    assert_eq!(z["registered_rows"], 3);
    assert_eq!(z["rows"][0]["decision"], "candidate_strict");
    assert_eq!(z["rows"][1]["decision"], "both_signs");
    assert_eq!(z["rows"][2]["status"], "hold_missing_truth");
    assert_eq!(
        z["full_roster_advantage_cf"],
        json!([[true, ["1", "10"]], [false, ["10", "10"]]])
    );
    let mut empty = j(HELD);
    empty["rows"] = json!([]);
    t.packet(&empty);
    assert!(t.score("none"));
    let v = t.result("none");
    assert_eq!(v["status"], "no_scored_truth");
    assert_eq!(v["unscored_rows"], 3);
    assert!(!v["full_roster_advantage_cf"].is_null());
    let before = fs::read(t.0.join("out")).unwrap();
    assert!(!t.score("out"));
    assert_eq!(before, fs::read(t.0.join("out")).unwrap());
}
#[test]
fn qualification_precedes_truth_decode_wrong_clock_duplicate_and_tampering() {
    let t = T::new();
    t.setup();
    let mut h = j(HELD);
    h["rows"][0]["acquired"] = json!([5, 6]);
    h["rows"][0]["truth"] = json!("never decode");
    t.packet(&h);
    assert!(t.score("early"));
    let v = t.result("early");
    assert_eq!(v["rows"][0]["status"], "hold_held_chronology");
    assert_eq!(v["scored_rows"], 1);
    h["rows"][0]["id"] = json!("s2");
    t.packet(&h);
    assert!(t.score("alias"));
    assert_eq!(t.result("alias")["status"], "hold_roster");
    let h = j(HELD);
    t.packet(&h);
    let mut r = t.result("r");
    r["logged"] = json!([12, 12]);
    t.write("r", &r);
    assert!(t.score("clock"));
    assert_eq!(t.result("clock")["status"], "hold_receipt_chronology");
    t.packet(&h);
    let mut new = h.clone();
    new["rows"][0]["truth"] = json!([[29, 1], [29, 1]]);
    t.write("h", &new);
    assert!(!t.score("tamper"));
    assert!(!t.0.join("tamper").exists());
    t.packet(&h);
    let mut s = t.result("s");
    s["issue"] = json!([2, 4]);
    t.write("s", &s);
    assert!(t.score("issue"));
    assert_eq!(t.result("issue")["status"], "hold_issue_chronology");
}
#[test]
fn refuses_labels_in_issue_and_mixed_metrics() {
    let t = T::new();
    let mut p = j(PLAN);
    p["rows"][0]["truth"] = json!([[1, 1], [2, 1]]);
    assert!(!t.freeze(&p));
    p = j(PLAN);
    p["rows"][0]["shared_input_sha256"] = json!("unbound");
    assert!(!t.freeze(&p));
    p = j(PLAN);
    p["metric"] = json!("absolute_error");
    p["alpha"] = Value::Null;
    assert!(!t.freeze(&p));
    assert!(!t.0.join("f").exists());
    for r in p["rows"].as_array_mut().unwrap() {
        r["candidate"] = json!([[-1, 2], [-1, 2]]);
        r["baseline"] = json!([[1, 2], [1, 2]]);
    }
    assert!(t.freeze(&p));
    let mut s = j(SEAL);
    s["prediction_sha256"] = t.hash("f");
    t.write("s", &s);
    let mut h = j(HELD);
    for r in h["rows"].as_array_mut().unwrap() {
        r["truth"] = json!([[0, 1], [0, 1]]);
    }
    t.packet(&h);
    assert!(t.score("pout"));
    let v = t.result("pout");
    assert_eq!(v["status"], "scored");
    assert_eq!(v["full_roster_decision"], "tie_only");
}
