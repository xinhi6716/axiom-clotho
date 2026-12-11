//! Entire endpoint-only issue and SHA-bound, later center reveal.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Run(PathBuf);
impl Run {
    fn new() -> Self {
        let d = std::env::temp_dir().join(format!(
            "clotho-center-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&d).unwrap();
        Self(d)
    }
    fn put(&self, n: &str, v: &Value) {
        fs::write(self.0.join(n), serde_json::to_vec(v).unwrap()).unwrap()
    }
    fn get(&self, n: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()
    }
    fn run(&self, args: &[&str]) -> bool {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
            .status
            .success()
    }
    fn issue(&self) -> bool {
        self.run(&["issue-iv-center-standard", "--input", "q", "--out", "issue"])
    }
    fn score(&self, n: &str) -> bool {
        self.run(&[
            "score-iv-center-standard",
            "--input",
            "q",
            "--issue",
            "issue",
            "--reveal",
            "r",
            "--out",
            n,
        ])
    }
    fn prepare() -> (Self, Value) {
        let s = Run::new();
        s.put("q", &query());
        assert!(s.issue());
        let mut r: Value = serde_json::from_str(include_str!(
            "../../../examples/iv-center-standard/reveal.json"
        ))
        .unwrap();
        r["issue_sha256"] = json!(digest(&s.0.join("issue")));
        (s, r)
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap()
    }
}
fn digest(p: &Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(p).unwrap()))
}
fn query() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/iv-center-standard/query.json"
    ))
    .unwrap()
}
fn zero() -> Value {
    json!([false, ["0"]])
}
#[test]
fn native_reveal_separates_affine_from_a_monotone_bow() {
    let (s, mut r) = Run::prepare();
    let p = s.get("issue");
    assert_eq!(p["raw_cf"], json!([zero(), zero()]));
    assert_eq!(p["query_sha256"], digest(&s.0.join("q")));
    assert!(!s.issue(), "create-new output only");
    s.put("r", &r);
    assert!(s.score("out"));
    assert!(!s.score("out"));
    let v = s.get("out");
    assert_eq!(v["status"], "affine_excluded_above");
    let q = json!([false, ["0", "100"]]);
    assert_eq!(v["monotone_bow_cf"], json!([q, q]));
    assert_eq!(
        v["monotone_witnesses"][0]["errors_cf"],
        json!([zero(), zero(), zero()])
    );
    r["reported"] = json!([0, 1]);
    s.put("r", &r);
    assert!(s.score("zero"));
    assert_eq!(s.get("zero")["status"], "affine_not_excluded");
    r["reported"] = json!([-3, 4]);
    s.put("r", &r);
    assert!(s.score("reverse"));
    assert_eq!(s.get("reverse")["status"], "affine_excluded_below");
    assert!(s.get("reverse")["monotone_bow_cf"].is_null());
}
#[test]
fn withheld_center_cannot_be_treated_as_a_failure() {
    let (s, r) = Run::prepare();
    for i in 0..7 {
        let mut h = r.clone();
        h["reported"] = json!({"unknown":"not processed"});
        match i {
            0 => h["path"]["plane_id"] = json!("other-plane"),
            1 => h["qualified_independent_attainment"] = json!(false),
            2 => h["event_tick"] = json!(8),
            3 => h["received_tick"] = json!(9),
            4 => h["achieved"] = json!([1, 9]),
            5 => h["achieved"] = Value::Null,
            _ => h["signal_unit"] = json!("V"),
        }
        s.put("r", &h);
        let n = format!("o{i}");
        assert!(s.score(&n));
        let v = s.get(&n);
        assert!(v["status"].as_str().unwrap().starts_with("hold_"));
        for field in [
            "gap_cf",
            "unrestricted_bow_cf",
            "monotone_bow_cf",
            "monotone_witnesses",
        ] {
            assert!(v[field].is_null());
        }
        assert!(!v.to_string().contains("not processed"));
    }
}
#[test]
fn issue_replay_and_reveal_bindings_are_independent() {
    for i in 0..6 {
        let (s, mut r) = Run::prepare();
        match i {
            0 => r["reference_id"] = json!("positive-standard"),
            1 => r["issue_sha256"] = json!("stale"),
            2 => {
                let mut p = s.get("issue");
                p["raw_cf"] = json!([1, 2]);
                s.put("issue", &p);
                r["issue_sha256"] = json!(digest(&s.0.join("issue")));
            }
            3 => {
                let mut q = query();
                q["anchor_reports"][0] = json!([-4, 3]);
                s.put("q", &q);
            }
            4 => r["reported"] = json!([1, -1]),
            _ => r["unregistered_label"] = json!(3),
        }
        s.put("r", &r);
        assert!(!s.score("out"));
        assert!(!s.0.join("out").exists());
    }
}
#[test]
fn issue_uses_only_timely_signed_anchors_and_qualified_design() {
    for i in 0..9 {
        let s = Run::new();
        let mut q = query();
        match i {
            0 => q["anchor_received_ticks"][1] = json!(5),
            1 => q["attained_matched_anchors"] = json!(false),
            2 => q["center_tick"] = json!(4),
            3 => q["independent_standards"] = json!(false),
            4 => q["reference_ids"][2] = json!("positive-standard"),
            5 => q["center_report"] = json!([0, 1]),
            6 => q["levels"][2] = json!([2, 1]),
            7 => q["anchor_reports"][0] = Value::Null,
            _ => q["anchor_reports"][0] = json!([1, 1]),
        }
        if i < 4 {
            q["anchor_reports"][1] = json!("withheld");
        }
        s.put("q", &q);
        if (4..=6).contains(&i) {
            assert!(!s.issue());
            assert!(!s.0.join("issue").exists());
        } else {
            assert!(s.issue());
            let p = s.get("issue");
            assert!(p["raw_cf"].is_null());
            if i == 8 {
                assert_eq!(p["status"], "incompatible_anchors_and_secant_gain");
            } else {
                assert!(p["status"].as_str().unwrap().starts_with("hold_"));
            }
        }
    }
}
