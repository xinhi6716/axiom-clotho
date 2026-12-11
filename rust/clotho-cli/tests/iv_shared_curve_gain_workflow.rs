use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Run(PathBuf);
impl Run {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "clotho-shared-curve-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn put(&self, path: &str, data: &Value) {
        fs::write(self.0.join(path), serde_json::to_vec(data).unwrap()).unwrap();
    }
    fn bytes(&self, path: &str) -> Vec<u8> {
        fs::read(self.0.join(path)).unwrap()
    }
    fn json(&self, path: &str) -> Value {
        serde_json::from_slice(&self.bytes(path)).unwrap()
    }
    fn sha(&self, path: &str) -> String {
        format!("{:x}", Sha256::digest(self.bytes(path)))
    }
    fn run(&self, mode: &str, out: &str) -> bool {
        let mut c = Command::new(env!("CARGO_BIN_EXE_clotho"));
        c.current_dir(&self.0).args([
            &format!("{mode}-iv-shared-curve-gain"),
            "--input",
            mode,
            "--out",
            out,
        ]);
        if mode != "fit" {
            c.args(["--artifact", "art"]);
        }
        if mode == "score" {
            c.args(["--issue", "iss"]);
        }
        c.output().unwrap().status.success()
    }
    fn clean_failure(&self, mode: &str) {
        assert!(!self.run(mode, "bad"));
        assert!(!self.0.join("bad").exists());
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn inputs() -> (Value, Value, Value) {
    (
        serde_json::from_str(include_str!(
            "../../../examples/iv_shared_curve_gain/fit.json"
        ))
        .unwrap(),
        serde_json::from_str(include_str!(
            "../../../examples/iv_shared_curve_gain/query.json"
        ))
        .unwrap(),
        serde_json::from_str(include_str!(
            "../../../examples/iv_shared_curve_gain/held-template.json"
        ))
        .unwrap(),
    )
}

#[test]
fn complete_signed_forecast_roundtrip_binds_joint_and_marginal_results() {
    let (f, q, mut h) = inputs();
    let t = Run::new();
    t.put("fit", &f);
    assert!(t.run("fit", "art"));
    let a = t.json("art");
    assert_eq!(a["rank"], 2);
    assert_eq!(a["radius_cf"], json!([false, ["0"]]));
    let raw = String::from_utf8(t.bytes("art")).unwrap();
    for never in [
        "observed",
        "forecast",
        "base_a",
        "reference_a",
        "inputs_ready_tick",
        "rows",
    ] {
        assert!(!raw.contains(never));
    }
    fs::remove_file(t.0.join("fit")).unwrap();
    t.put("issue", &q);
    assert!(t.run("issue", "iss"));
    let i = t.json("iss");
    assert_eq!(i["status"], "issued");
    assert_eq!(i["projection_a_cf"].as_array().unwrap().len(), 4);
    let bytes = t.bytes("iss");
    assert!(!t.run("issue", "iss"));
    assert_eq!(t.bytes("iss"), bytes);
    h["issue_sha256"] = t.sha("iss").into();
    t.put("score", &h);
    assert!(t.run("score", "rep"));
    let r = t.json("rep");
    assert_eq!(r["joint_compatible"], false);
    assert_eq!(r["separate_compatible"], true);
    assert!(r["gain_witness_cf"].is_null());
    assert_eq!(
        r["required_radius_cf"],
        json!([false, ["0", format!("{:b}", 2_000_000)]])
    );
    assert_eq!(
        r["optimal_gain_cf"],
        json!([[false, ["0", "1", "111"]], [false, ["0", "1", "111"]]])
    );
}

#[test]
fn strict_boundaries_reveal_no_result_on_malformed_fit_or_issue() {
    let (f, q, _) = inputs();
    let t = Run::new();
    for i in 0..12 {
        let mut v = f.clone();
        match i {
            0 => v["spec"]["training_owners"] = json!(["held-A"]),
            1 => v["rows"][0]["forecast"]["owner"] = "cal-B".into(),
            2 => {
                v["rows"].as_array_mut().unwrap().pop();
            }
            3 => v["rows"][2]["observed_tick"] = v["artifact_ready_tick"].clone(),
            4 => {
                v["rows"][0]["forecast"]["inputs_ready_tick"] =
                    v["rows"][0]["forecast"]["issue_tick"].clone()
            }
            5 => v["rows"][0]["observed_a"][0] = json!([7, 0]),
            6 => {
                v["rows"][0]["forecast"]["base_a"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }
            7 => v["spec"]["grid"][2]["branch"] = "up".into(),
            8 => v["spec"]["gain_band"][0] = json!([0, 1]),
            9 => v["rows"][0]["forecast"]["gain_band"] = json!([[1, 3], [1, 1]]),
            10 => v["rows"][0]["forecast"]["gain_band"] = Value::Null,
            _ => v["rows"][0]["forecast"]["gain_band"] = json!([[1, 1], [3, 4]]),
        };
        t.put("fit", &v);
        t.clean_failure("fit");
    }
    t.put("fit", &f);
    assert!(t.run("fit", "art"));
    for i in 0..9 {
        let mut v = q.clone();
        match i {
            0 => v["forecast"]["owner"] = "cal-A".into(),
            1 => v["forecast"]["observed_a"] = json!([]),
            2 => v["forecast"]["issue_tick"] = f["artifact_ready_tick"].clone(),
            3 => v["forecast"]["sweep_tick"] = v["forecast"]["issue_tick"].clone(),
            4 => v["predictor_id"] = "different-frozen-model".into(),
            5 => v["grid"].as_array_mut().unwrap().reverse(),
            6 => v["forecast"]["reference_a"][0] = Value::Null,
            7 => v["forecast"]["gain_band"] = json!([[3, 4], [5, 4]]),
            _ => v["forecast"]["gain_band"] = Value::Null,
        };
        t.put("issue", &v);
        t.clean_failure("issue");
    }
}

#[test]
fn post_issue_scoring_checks_digests_endpoints_and_stored_predictions() {
    let (f, mut q, mut h) = inputs();
    let t = Run::new();
    q["forecast"]["gain_band"] = json!([[7, 8], [7, 8]]);
    t.put("fit", &f);
    t.put("issue", &q);
    assert!(t.run("fit", "art") && t.run("issue", "iss"));
    assert_eq!(t.json("iss")["gain_band"], q["forecast"]["gain_band"]);
    h["issue_sha256"] = t.sha("iss").into();
    h["observed_a"] = json!([
        [-7, 2_000_000],
        [7, 2_000_000],
        [7, 2_000_000],
        [-7, 2_000_000]
    ]);
    t.put("score", &h);
    assert!(t.run("score", "good"));
    let r = t.json("good");
    assert_eq!(r["joint_compatible"], true);
    assert_eq!(
        r["gain_witness_cf"],
        json!([[false, ["0", "1", "111"]], [false, ["0", "1", "111"]]])
    );
    for i in 0..5 {
        let mut v = h.clone();
        match i {
            0 => v["owner"] = "cal-A".into(),
            1 => v["observed_tick"] = q["forecast"]["issue_tick"].clone(),
            2 => v["issue_sha256"] = "altered".into(),
            3 => v["grid"].as_array_mut().unwrap().swap(0, 1),
            _ => {
                v["observed_a"].as_array_mut().unwrap().pop();
            }
        };
        t.put("score", &v);
        t.clean_failure("score");
    }
    let mut bad = t.json("iss");
    bad["projection_a_cf"][0] = json!([[false, ["1"]], [false, ["1"]]]);
    t.put("iss", &bad);
    h["issue_sha256"] = t.sha("iss").into();
    t.put("score", &h);
    t.clean_failure("score");
}

#[test]
fn calibration_ranks_whole_joint_distances_not_marginal_errors_and_holds_if_small() {
    let (mut f, q, mut h) = inputs();
    let t = Run::new();
    for idx in [0, 1] {
        f["rows"][idx]["observed_a"] = h["observed_a"].clone();
    }
    t.put("fit", &f);
    t.put("issue", &q);
    assert!(t.run("fit", "art") && t.run("issue", "iss"));
    assert_eq!(
        t.json("art")["radius_cf"],
        json!([false, ["0", format!("{:b}", 2_000_000)]])
    );
    h["issue_sha256"] = t.sha("iss").into();
    t.put("score", &h);
    assert!(t.run("score", "rep"));
    let r = t.json("rep");
    assert_eq!(r["joint_compatible"], true);
    assert_eq!(r["gain_witness_cf"], r["optimal_gain_cf"]);
    let t = Run::new();
    f["spec"]["coverage"] = json!([9, 10]);
    t.put("fit", &f);
    t.put("issue", &q);
    assert!(t.run("fit", "art") && t.run("issue", "iss"));
    assert_eq!(t.json("art")["rank"], 4);
    assert!(t.json("art")["radius_cf"].is_null());
    h["issue_sha256"] = t.sha("iss").into();
    t.put("score", &h);
    assert!(t.run("score", "rep"));
    assert_eq!(t.json("rep")["status"], "hold_insufficient_owners");
    assert!(t.json("rep")["joint_compatible"].is_null());
}
