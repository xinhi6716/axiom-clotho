use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const I: &str = "issue-iv-drift-reuse-challenge";
const S: &str = "score-iv-drift-reuse-challenge";
const HIST: &str = include_str!("../../../examples/iv-drift-reuse-challenge/history.json");
const REP: &str = include_str!("../../../examples/iv-drift-reuse-challenge/replicate.json");
const PLAN: &str = include_str!("../../../examples/iv-drift-reuse-challenge/plan.json");
const REC: &str = include_str!("../../../examples/iv-drift-reuse-challenge/receipt.json");

fn dir() -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!(
        "clotho-drift-reuse-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&d).unwrap();
    for (f, b) in [
        ("hist", HIST),
        ("rep", REP),
        ("plan", PLAN),
        ("receipt", REC),
    ] {
        fs::write(d.join(f), b).unwrap();
    }
    d
}
fn read(d: &Path, p: &str) -> Value {
    serde_json::from_slice(&fs::read(d.join(p)).unwrap()).unwrap()
}
fn put(d: &Path, p: &str, v: &Value) {
    fs::write(d.join(p), serde_json::to_vec(v).unwrap()).unwrap()
}
fn cmd(d: &Path, c: &str, keys: &[(&str, &str)]) -> bool {
    let mut e = Command::new(env!("CARGO_BIN_EXE_clotho"));
    e.arg(c);
    for (k, v) in keys {
        e.arg(k).arg(d.join(v));
    }
    e.output().unwrap().status.success()
}
fn issue(d: &Path, tag: &str) -> bool {
    cmd(
        d,
        I,
        &[("--plan", "plan"), ("--history", "hist"), ("--out", tag)],
    )
}
fn score(d: &Path, tag: &str) -> bool {
    cmd(
        d,
        S,
        &[
            ("--plan", "plan"),
            ("--history", "hist"),
            ("--replicate", "rep"),
            ("--receipt", "receipt"),
            ("--issue", "issued"),
            ("--out", tag),
        ],
    )
}
fn bytes(v: &[u8]) -> String {
    format!("{:x}", Sha256::digest(v))
}
#[test]
fn registered_disjoint_time_rates_do_not_pool_static_intercepts() {
    let d = dir();
    assert!(issue(&d, "issued"));
    assert_eq!(read(&d, "issued")["status"], "issued");
    assert!(score(&d, "scored"));
    let z = read(&d, "scored");
    assert_eq!(
        z["result"]["shared_rate_decision"],
        "falsified_under_registered_bounds"
    );
    assert_eq!(
        z["result"]["rate_difference_cf"],
        json!([[false, ["1"]], [false, ["11"]]])
    );
    assert_eq!(
        z["result"]["accumulated_difference_cf"],
        json!([[false, ["11"]], [false, ["1001"]]])
    );
    assert!(z["result"]["shared_rate_witness"].is_null());
    assert_eq!(z["result"]["budget_decision"], "indeterminate");
    let saved = fs::read(d.join("scored")).unwrap();
    assert!(!score(&d, "scored"));
    assert_eq!(saved, fs::read(d.join("scored")).unwrap());
    // Shift the entire second preparation: interval and conclusion stay unchanged.
    let mut q = read(&d, "rep");
    q["reads"][0]["report"] = json!([900, 1]);
    q["reads"][1]["report"] = json!([908, 1]);
    put(&d, "rep", &q);
    assert!(score(&d, "shifted"));
    assert_eq!(
        read(&d, "shifted")["result"]["rate_difference_cf"],
        z["result"]["rate_difference_cf"]
    );
    // Touch only: h=[1.5,2.5], r=[2.5,3.5], so a common rate is possible.
    q["reads"][1]["report"] = json!([906, 1]);
    put(&d, "rep", &q);
    assert!(score(&d, "contact"));
    let o = read(&d, "contact");
    assert_eq!(o["result"]["shared_rate_decision"], "compatible_not_proven");
    assert_eq!(
        o["result"]["common_rate_cf"],
        json!([[false, ["10", "10"]], [false, ["10", "10"]]])
    );
    assert_eq!(
        o["result"]["shared_rate_witness"]["upper_weight_by_block_cf"],
        json!([[false, ["1"]], [false, ["0"]]])
    );
    fs::remove_dir_all(d).unwrap();
}
#[test]
fn no_post_hoc_receipt_narrowing_or_block_substitution() {
    let d = dir();
    assert!(issue(&d, "issued"));
    assert!(cmd(
        &d,
        S,
        &[
            ("--plan", "plan"),
            ("--history", "hist"),
            ("--replicate", "rep"),
            ("--issue", "issued"),
            ("--out", "absent")
        ]
    ));
    assert_eq!(
        read(&d, "absent")["status"],
        "hold_missing_pre_reveal_publication_receipt"
    );
    let rc: Value = serde_json::from_str(REC).unwrap();
    for (tag, k, v) in [
        ("late", "recorded_tick", json!(30)),
        ("backdate", "recorded_tick", json!(19)),
        (
            "unchecked",
            "independent_immutable_publication_qualified",
            json!(false),
        ),
        ("clock", "clock_id", json!("unrelated-clock")),
    ] {
        let mut r = rc.clone();
        r[k] = v;
        put(&d, "receipt", &r);
        assert!(score(&d, tag));
        assert!(read(&d, tag)["result"].is_null());
    }
    fs::write(d.join("receipt"), REC).unwrap();
    let rr: Value = serde_json::from_str(REP).unwrap();
    for (tag, v) in [
        ("reduced", json!([[0, 1], [0, 1]])),
        ("loose", json!([[-1, 1], [1, 1]])),
    ] {
        let mut r = rr.clone();
        r["reads"][0]["error"] = v;
        put(&d, "rep", &r);
        assert!(score(&d, tag));
        assert!(read(&d, tag)["result"].is_null());
    }
    let mut r = rr.clone();
    r["qualification_ready_tick"] = json!(21);
    put(&d, "rep", &r);
    assert!(score(&d, "latebasis"));
    assert_eq!(
        read(&d, "latebasis")["status"],
        "hold_replicate_not_preregistered_or_expired"
    );
    let mut r = rr.clone();
    r["reads"][0]["event_tick"] = json!(31);
    r["reads"][0]["received_tick"] = json!(31);
    put(&d, "rep", &r);
    assert!(score(&d, "retime"));
    assert!(read(&d, "retime")["result"].is_null());
    fs::write(d.join("rep"), REP).unwrap();
    let mut tampered = read(&d, "issued");
    tampered["issue_tick"] = json!(19);
    put(&d, "issued", &tampered);
    let mut fake = rc;
    fake["issue_sha256"] = json!(bytes(&fs::read(d.join("issued")).unwrap()));
    put(&d, "receipt", &fake);
    assert!(!score(&d, "forged"));
    assert!(!d.join("forged").exists());
    assert!(!cmd(
        &d,
        I,
        &[
            ("--plan", "plan"),
            ("--history", "hist"),
            ("--replicate", "rep"),
            ("--out", "leak")
        ]
    ));
    fs::remove_dir_all(d).unwrap();
}
#[test]
fn original_late_qualification_or_inconsistent_block_is_not_cross_falsification() {
    let d = dir();
    let mut h: Value = serde_json::from_str(HIST).unwrap();
    h["qualification_ready_tick"] = json!(10);
    put(&d, "hist", &h);
    let mut p = read(&d, "plan");
    p["history_sha256"] = json!(bytes(&fs::read(d.join("hist")).unwrap()));
    put(&d, "plan", &p);
    assert!(issue(&d, "oldpost"));
    assert_eq!(
        read(&d, "oldpost")["status"],
        "hold_challenge_basis_or_registration_not_prospective"
    );
    fs::write(d.join("hist"), HIST).unwrap();
    fs::write(d.join("plan"), PLAN).unwrap();
    assert!(issue(&d, "issued"));
    let mut r: Value = serde_json::from_str(REP).unwrap();
    r["reads"][1]["event_tick"] = json!(30);
    put(&d, "rep", &r);
    assert!(score(&d, "self"));
    assert_eq!(
        read(&d, "self")["status"],
        "hold_replicate_not_individually_identified"
    );
    fs::remove_dir_all(d).unwrap();
}
