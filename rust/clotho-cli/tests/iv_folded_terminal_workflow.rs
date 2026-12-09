use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "clotho-folded-{}-{n}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn save(d: &Path, name: &str, v: &Value) {
    fs::write(d.join(name), serde_json::to_vec(v).unwrap()).unwrap();
}
fn read(d: &Path, name: &str) -> Value {
    serde_json::from_slice(&fs::read(d.join(name)).unwrap()).unwrap()
}
fn run(d: &Path, cmd: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg(cmd)
        .args(args)
        .current_dir(d)
        .output()
        .unwrap()
}
fn ok(p: Output) {
    assert!(p.status.success(), "{p:?}");
}
fn plane() -> Value {
    json!({"cohort_id":"qualification","plane_id":"terminal","branch_id":"return","state_id":"prepared"})
}
fn query() -> Value {
    json!({
        "schema":"clotho.iv-folded-terminal-query.v1",
        "case_id":"held-fold", "plane":plane(),
        "config":{
            "terminal_v":2.625,"knots_vi":[[1,2],[3,0]],"segment_allowed":[true],
            "r_ohm":0.125,"k_v_per_a3":0.5,"qualified":true,"local_domain_attested":true
        }
    })
}
fn predict(d: &Path, q: &Value, name: &str) -> Output {
    save(d, "query", q);
    run(d, "predict-iv-folded-terminal", &["--input", "query", "--out", name])
}

#[test]
fn preissues_two_points_not_the_interval_between_them() {
    let t = Temp::new();
    let d = &t.0;
    let q = query();
    ok(predict(d, &q, "issued"));
    let a = read(d, "issued");
    let p = &a["result"];
    assert_eq!(p["status"], "static_support");
    assert_eq!(p["components"].as_array().unwrap().len(), 2);
    for (i, x) in [0.5, 1.0].into_iter().enumerate() {
        assert_eq!(p["components"][i]["kind"], "point");
        assert_eq!(p["components"][i]["lower_a"], json!([x,x]));
        assert_eq!(p["components"][i]["upper_a"], json!([x,x]));
        assert_eq!(p["components"][i]["segment_indices"], json!([0]));
    }
    let raw = fs::read(d.join("issued")).unwrap();
    assert!(!predict(d, &q, "issued").status.success());
    assert_eq!(fs::read(d.join("issued")).unwrap(), raw);
}

#[test]
fn query_refuses_held_current_and_unattested_windows_do_not_exclude() {
    let t = Temp::new();
    let d = &t.0;
    let mut q = query();
    q["config"]["held_current_a"] = json!(0.5);
    assert!(!predict(d, &q, "labels").status.success() && !d.join("labels").exists());
    q["config"].as_object_mut().unwrap().remove("held_current_a");
    q["config"]["local_domain_attested"] = json!(false);
    ok(predict(d, &q, "hold"));
    assert_eq!(read(d, "hold")["result"]["status"], "hold");
    q["config"]["local_domain_attested"] = json!(true);
    q["config"]["terminal_v"] = json!(100);
    ok(predict(d, &q, "empty"));
    assert_eq!(read(d, "empty")["result"]["status"], "no_static_solution");
}

#[test]
fn exact_flat_terminal_law_preissues_a_continuum() {
    let t = Temp::new();
    let d = &t.0;
    let mut q = query();
    q["config"]["terminal_v"] = json!(3.0);
    q["config"]["r_ohm"] = json!(1.0);
    q["config"]["k_v_per_a3"] = json!(0.0);
    ok(predict(d, &q, "issued"));
    let a = read(d, "issued");
    let p = &a["result"];
    assert_eq!(p["components"].as_array().unwrap().len(), 1);
    assert_eq!(p["components"][0]["kind"], "interval");
    assert_eq!(p["components"][0]["lower_a"], json!([0.,0.]));
    assert_eq!(p["components"][0]["upper_a"], json!([2.,2.]));
}

#[test]
fn limits_oversized_queries_even_with_no_active_cells() {
    let t = Temp::new();
    let d = &t.0;
    let mut q = query();
    q["config"]["knots_vi"] = json!((0..4098).map(|x| [x, 0]).collect::<Vec<_>>());
    q["config"]["segment_allowed"] = json!(vec![false;4097]);
    assert!(!predict(d, &q, "oversize").status.success() && !d.join("oversize").exists());
}

fn sha(raw: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(raw))
}
fn observe(d: &Path, v: f64, i: [f64; 2]) -> Value {
    json!({
        "schema":"clotho.iv-folded-terminal-observed.v1",
        "case_id":"held-fold", "plane":plane(),
        "prediction_sha256":sha(&fs::read(d.join("issued")).unwrap()),
        "qualified":true,"observation":{"terminal_v":v,"current_a":i}
    })
}
fn score(d: &Path, h: &Value, name: &str) -> Output {
    save(d, "held", h);
    run(d, "score-iv-folded-terminal", &["--prediction", "issued", "--input", "held", "--out", name])
}

#[test]
fn delayed_current_band_scores_the_gap_not_the_hull_and_binds_identity() {
    let t = Temp::new();
    let d = &t.0;
    ok(predict(d, &query(), "issued"));
    let mut h = observe(d, 2.625, [0.6875, 0.8125]);
    ok(score(d, &h, "no"));
    assert_eq!(read(d, "no")["score"]["relation"], "disjoint");
    h["observation"]["current_a"] = json!([0.25, 0.5]);
    ok(score(d, &h, "yes"));
    assert_eq!(read(d, "yes")["score"]["relation"], "intersects_static_support");
    let raw = fs::read(d.join("yes")).unwrap();
    assert!(!score(d, &h, "yes").status.success());
    assert_eq!(fs::read(d.join("yes")).unwrap(), raw);
    h["qualified"] = json!(false);
    ok(score(d, &h, "unqualified"));
    assert_eq!(read(d, "unqualified")["score"]["relation"], "no_prediction");
    h["observation"]["terminal_v"] = json!(f64::from_bits(2.625f64.to_bits() + 1));
    assert!(!score(d, &h, "wrong_v").status.success() && !d.join("wrong_v").exists());
    h["observation"]["terminal_v"] = json!(2.625);
    h["plane"]["state_id"] = json!("wrong");
    assert!(!score(d, &h, "wrong_plane").status.success() && !d.join("wrong_plane").exists());
    h["plane"] = plane();
    h["observation"]["current_a"] = json!([1.0, 0.0]);
    assert!(!score(d, &h, "reversed").status.success() && !d.join("reversed").exists());
}

#[test]
fn nondyadic_point_rejects_its_own_numeric_display_endpoints() {
    let t = Temp::new();
    let d = &t.0;
    let mut q = query();
    q["config"]["knots_vi"] = json!([[2, 6], [4, 12]]);
    q["config"]["terminal_v"] = json!(10);
    q["config"]["k_v_per_a3"] = json!(0.015625);
    ok(predict(d, &q, "issued"));
    let p = read(d, "issued");
    let a = p["result"]["components"][0]["lower_a"].as_array().unwrap();
    let lo = a[0].as_f64().unwrap();
    let hi = a[1].as_f64().unwrap();
    assert_eq!(lo.to_bits() + 1, hi.to_bits());
    for (name,b,relation) in [
        ("low",[lo,lo],"disjoint"),
        ("high",[hi,hi],"disjoint"),
        ("span",[lo,hi],"intersects_static_support"),
    ] {
        ok(score(d, &observe(d, 10.0, b), name));
        assert_eq!(read(d, name)["score"]["relation"], relation);
    }
}

#[test]
fn tampering_even_with_a_new_digest_cannot_replace_frozen_support() {
    let t = Temp::new();
    let d = &t.0;
    ok(predict(d, &query(), "issued"));
    let mut p = read(d, "issued");
    p["result"]["components"] = json!([]);
    save(d, "issued", &p);
    let h = observe(d, 2.625, [0.5,0.5]);
    assert!(!score(d, &h, "edited").status.success() && !d.join("edited").exists());
}
