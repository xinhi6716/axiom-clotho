//! Registered mirror pair, shared secant arithmetic and phase-bound scoring.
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
            "clotho-mirror-{}-{}",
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
        self.run(&[
            "issue-iv-mirror-standards",
            "--input",
            "q",
            "--out",
            "issue",
        ])
    }
    fn score(&self, n: &str) -> bool {
        self.run(&[
            "score-iv-mirror-standards",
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
        Self::prepare_q(&query())
    }
    fn prepare_q(q: &Value) -> (Self, Value) {
        let s = Run::new();
        s.put("q", q);
        assert!(s.issue());
        let mut r: Value = serde_json::from_str(include_str!(
            "../../../examples/iv-mirror-standards/reveal.json"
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
        "../../../examples/iv-mirror-standards/query.json"
    ))
    .unwrap()
}
fn zero() -> Value {
    json!([false, ["0"]])
}
#[test]
fn center_blind_monotone_cubic_is_not_affine_or_quadratic() {
    let (s, r) = Run::prepare();
    let p = s.get("issue");
    let half = json!([false, ["0", "10"]]);
    let nhalf = json!([true, ["0", "10"]]);
    let qtr = json!([false, ["0", "100"]]);
    assert_eq!(p["raw_pair_polygon_cf"], json!([[nhalf, half]]));
    assert_eq!(p["s_cf"], half);
    assert!(!s.issue());
    s.put("r", &r);
    assert!(s.score("out"));
    assert!(!s.score("out"));
    let v = s.get("out");
    assert_eq!(v["status"], "shared_affine_excluded");
    assert_eq!(v["coefficient_polygon_cf"], json!([[zero(), qtr]]));
    assert_eq!(v["even_bounds_cf"], json!([zero(), zero()]));
    assert_eq!(v["odd_bounds_cf"], json!([qtr, qtr]));
    assert_eq!(v["affine_compatible"], false);
    assert_eq!(v["quadratic_compatible"], false);
    assert_eq!(v["odd_only_compatible"], true);
}
#[test]
fn separate_affine_checks_do_not_imply_one_feasible_secant() {
    let mut q = query();
    for i in 0..2 {
        q["errors"][i] = json!([[-2, 1], [0, 1]]);
    }
    let (s, mut r) = Run::prepare_q(&q);
    r["reads"][0]["reported"] = json!([-1, 2]);
    r["reads"][1]["reported"] = json!([5, 2]);
    s.put("r", &r);
    assert!(s.score("score"));
    let v = s.get("score");
    assert_eq!(v["separate_affine_compatible"], true);
    assert_eq!(v["affine_compatible"], false);
    r["reads"][0]["reported"] = json!([3, 2]);
    s.put("r", &r);
    assert!(s.score("boundary"));
    assert_eq!(s.get("boundary")["affine_compatible"], true);
}
#[test]
fn each_coefficient_can_be_zero_but_not_for_same_feasible_witness() {
    let mut q = query();
    q["errors"][3] = json!([[-1, 4], [1, 4]]);
    let (s, mut r) = Run::prepare_q(&q);
    r["reads"][0]["reported"] = json!([-1, 4]);
    r["reads"][1]["reported"] = json!([1, 2]);
    s.put("r", &r);
    assert!(s.score("out"));
    let v = s.get("out");
    assert_eq!(v["quadratic_compatible"], true);
    assert_eq!(v["odd_only_compatible"], true);
    assert_eq!(v["affine_compatible"], false);
    assert_eq!(v["coefficient_polygon_cf"].as_array().unwrap().len(), 2);
    assert_eq!(v["vertex_witnesses_cf"].as_array().unwrap().len(), 2);
}
#[test]
fn registered_mirrors_about_physical_midpoint_not_zero_and_rejected_geometry() {
    let mut q = query();
    q["levels"] = json!([[-1, 1], [3, 1], [0, 1], [2, 1]]);
    q["gain_band"] = json!([[1, 2], [1, 2]]);
    let (s, mut r) = Run::prepare_q(&q);
    for (i, level, raw) in [(0, 0, -1), (1, 2, 1)] {
        r["reads"][i]["achieved"] = json!([level, 1]);
        r["reads"][i]["reported"] = json!([raw, 2]);
    }
    s.put("r", &r);
    assert!(s.score("out"));
    assert_eq!(s.get("out")["affine_compatible"], true);
    for (i, levels) in [
        json!([[-1, 1], [1, 1], [-1, 2], [1, 3]]),
        json!([[-1, 1], [1, 1], [0, 1], [0, 1]]),
        json!([[-1, 1], [1, 1], [-1, 1], [1, 1]]),
        json!([[1, 1], [5, 1], [2, 1], [4, 1]]),
    ]
    .iter()
    .enumerate()
    {
        let b = Run::new();
        let mut invalid = query();
        invalid["levels"] = levels.clone();
        b.put("q", &invalid);
        assert!(!b.issue(), "{i}");
        assert!(!b.0.join("issue").exists());
    }
}
#[test]
fn hold_precedes_raw_report_parsing_and_excludes_partial_scores() {
    let (s, r) = Run::prepare();
    for i in 0..10 {
        let mut h = r.clone();
        h["reads"][0]["reported"] = json!({"not_processed":true});
        match i {
            0 => h["reads"][1]["path"]["plane_id"] = json!("other"),
            1 => h["reads"][1]["signal_unit"] = json!("V"),
            2 => h["reads"][0]["event_tick"] = json!(6),
            3 => h["reads"][1]["received_tick"] = json!(9),
            4 => h["reads"][0]["received_tick"] = Value::Null,
            5 => h["reads"][1]["achieved"] = json!([-1, 2]),
            6 => h["reads"][1]["achieved"] = Value::Null,
            7 => h["reads"][1]["reported"] = Value::Null,
            8 => h["reads"][1]["qualified_independent_attainment"] = json!(false),
            _ => h["score_tick"] = json!(6),
        }
        s.put("r", &h);
        let name = format!("v{i}");
        assert!(s.score(&name));
        let v = s.get(&name);
        assert!(v["status"].as_str().unwrap().starts_with("hold_"));
        for k in [
            "affine_compatible",
            "quadratic_compatible",
            "odd_only_compatible",
            "separate_affine_compatible",
            "coefficient_polygon_cf",
            "vertex_witnesses_cf",
            "even_bounds_cf",
            "odd_bounds_cf",
        ] {
            assert!(v[k].is_null());
        }
    }
}
#[test]
fn phase_immutability_identity_and_strict_schema() {
    for i in 0..6 {
        let (s, mut r) = Run::prepare();
        match i {
            0 => r["reads"].as_array_mut().unwrap().swap(0, 1),
            1 => r["issue_sha256"] = json!("old"),
            2 => r["case_id"] = json!("other"),
            3 => r["reads"][0]["unexpected"] = json!(0),
            4 => {
                let p = s.0.join("issue");
                let mut b = fs::read(&p).unwrap();
                b.push(b' ');
                fs::write(&p, b).unwrap();
                r["issue_sha256"] = json!(digest(&p));
            }
            _ => {
                let raw = s.0.join("q");
                let mut bytes = fs::read(&raw).unwrap();
                bytes.push(b' ');
                fs::write(raw, bytes).unwrap();
            }
        }
        s.put("r", &r);
        assert!(!s.score("bad"), "{i}");
        assert!(!s.0.join("bad").exists());
    }
    for i in 0..8 {
        let s = Run::new();
        let mut q = query();
        match i {
            0 => q["reads"] = json!([]),
            1 => q["reference_ids"][2] = q["reference_ids"][1].clone(),
            2 => q["interior_ticks"] = json!([5, 5]),
            3 => q["anchor_received_ticks"][1] = json!(4),
            4 => q["same_path_stable"] = json!(false),
            5 => q["independent_standards"] = json!(false),
            6 => q["anchor_reports"][1] = Value::Null,
            _ => q["gain_band"] = json!([[2, 1], [3, 1]]),
        }
        s.put("q", &q);
        if i < 2 {
            assert!(!s.issue());
            assert!(!s.0.join("issue").exists());
        } else {
            assert!(s.issue());
            let v = s.get("issue");
            assert_ne!(v["status"], "issued");
            assert!(v["raw_pair_polygon_cf"].is_null());
            assert!(!s.score("bad"));
            assert!(!s.0.join("bad").exists());
        }
    }
    let s = Run::new();
    s.put("q", &query());
    assert!(!s.run(&[
        "issue-iv-mirror-standards",
        "--input",
        "q",
        "--reveal",
        "absent",
        "--out",
        "bad"
    ]));
    assert!(!s.0.join("bad").exists());
}
