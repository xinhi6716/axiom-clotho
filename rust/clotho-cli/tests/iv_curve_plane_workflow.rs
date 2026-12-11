use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static I: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-curve-plane-{}-{}",
            std::process::id(),
            I.fetch_add(1, Ordering::Relaxed)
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
    fn run(&self, issue: bool, out: &str) -> bool {
        let mut c = Command::new(env!("CARGO_BIN_EXE_clotho"));
        c.current_dir(&self.0);
        if issue {
            c.args(["issue-iv-curve-plane", "--input", "plan"]);
        } else {
            c.args([
                "score-iv-curve-plane",
                "--plan",
                "plan",
                "--issue",
                "issue",
                "--input",
                "held",
            ]);
        }
        c.args(["--out", out]).output().unwrap().status.success()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn inputs() -> (Value, Value) {
    (
        serde_json::from_str(include_str!("../../../examples/iv_curve_plane/plan.json")).unwrap(),
        serde_json::from_str(include_str!(
            "../../../examples/iv_curve_plane/held-template.json"
        ))
        .unwrap(),
    )
}

#[test]
fn roundtrip_projects_but_does_not_confuse_individual_with_joint_coverage() {
    let d = Temp::new();
    let (p, mut h) = inputs();
    d.write("plan", &p);
    assert!(d.run(true, "issue"));
    let i = d.read("issue");
    assert_eq!(i["status"], "issued");
    assert_eq!(i["plan_sha256"], d.digest("plan"));
    assert_eq!(
        i["projection_cf"][2],
        json!([[true, ["10"]], [false, ["10"]]])
    );
    h["issue_sha256"] = d.digest("issue").into();
    d.write("held", &h);
    assert!(d.run(false, "score"));
    let s = d.read("score");
    assert_eq!(s["required_radius_cf"], json!([false, ["0", "11"]]));
    assert_eq!(s["joint_compatible"], false);
    assert_eq!(s["separate_compatible"], true);
    assert_eq!(
        s["optimal_support_cf"],
        json!([[[false, ["10", "11"]], [false, ["0", "11"]]]])
    );
    assert_eq!(s["issued_support_cf"], json!([]));
    assert!(!d.run(false, "score"));
    assert_eq!(d.read("score"), s);
    h["same_path_qualified"] = false.into();
    h["observed"] = Value::Null;
    d.write("held", &h);
    assert!(d.run(false, "unqualified"));
    assert_eq!(
        d.read("unqualified")["status"],
        "hold_held_path_unqualified"
    );
}
#[test]
fn digest_grid_timing_leakage_and_mutated_issue_are_refused() {
    let d = Temp::new();
    let (p, mut h) = inputs();
    d.write("plan", &p);
    assert!(d.run(true, "issue"));
    assert!(!d.run(true, "issue"));
    let mut altered = p.clone();
    altered["observed"] = json!([]);
    d.write("plan", &altered);
    assert!(!d.run(true, "bad"));
    d.write("plan", &p);
    h["issue_sha256"] = d.digest("issue").into();
    for key in [
        "owner",
        "fixture_id",
        "grid",
        "observed_tick",
        "issue_sha256",
        "observed",
    ] {
        let mut hh = h.clone();
        hh[key] = match key {
            "observed_tick" => json!(1),
            "grid" | "observed" => json!([]),
            _ => json!("different"),
        };
        d.write("held", &hh);
        assert!(!d.run(false, "bad"));
        assert!(!d.0.join("bad").exists());
    }
    let mut i = d.read("issue");
    i["radius"] = json!([1, 1]);
    d.write("issue", &i);
    h["issue_sha256"] = d.digest("issue").into();
    d.write("held", &h);
    assert!(!d.run(false, "bad"));
    assert!(!d.0.join("bad").exists());
}
#[test]
fn nonissuance_never_scores_or_reads_a_held_packet() {
    let d = Temp::new();
    let (mut p, _) = inputs();
    p["valid_through_tick"] = json!(8);
    d.write("plan", &p);
    assert!(d.run(true, "issue"));
    let i = d.read("issue");
    assert_eq!(i["status"], "hold_ineligible_clock");
    assert!(i["projection_cf"].is_null());
    assert!(d.run(false, "score"));
    assert!(d.read("score")["joint_compatible"].is_null());
}
