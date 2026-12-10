use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static COUNT: AtomicUsize = AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-paired-ridge-{}-{}",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn save(&self, name: &str, x: &Value) {
        fs::write(self.0.join(name), serde_json::to_vec(x).unwrap()).unwrap();
    }
    fn call(&self, fit: bool, out: &str) -> bool {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_clotho"));
        cmd.current_dir(&self.0);
        if fit {
            cmd.args(["fit-iv-paired-reference-ridge", "--input", "train"]);
        } else {
            cmd.args([
                "predict-iv-paired-reference-ridge",
                "--artifact",
                "model",
                "--input",
                "query",
            ]);
        }
        cmd.args(["--out", out]).output().unwrap().status.success()
    }
    fn get(&self, p: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(p)).unwrap()).unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn inputs() -> (Value, Value) {
    (
        serde_json::from_str(include_str!(
            "../../../examples/paired-reference-ridge/synthetic-train.json"
        ))
        .unwrap(),
        serde_json::from_str(include_str!(
            "../../../examples/paired-reference-ridge/synthetic-query.json"
        ))
        .unwrap(),
    )
}

#[test]
fn public_cli_affine_prior_signed_outcome_and_row_free_replay() {
    let t = Temp::new();
    let (mut train, query) = inputs();
    t.save("train", &train);
    t.save("query", &query);
    assert!(t.call(true, "model"));
    let m = t.get("model");
    assert!(!m.to_string().contains("synth-train-"));
    assert!(m.get("rows").is_none());
    assert_eq!(m["training_owner_count"], 4);
    // The generic portable scaler may store the first row as origins. Here
    // these are aggregate origins, not the first owner's five signed reads.
    let f = &m["direct"]["feature_scalers"];
    for (i, expected) in [2.0, 2.5, 10.5, 3.25, 8.5].into_iter().enumerate() {
        assert!((f[i]["origin"].as_f64().unwrap() - expected).abs() < 1e-12);
    }
    train["rows"].as_array_mut().unwrap().reverse();
    t.save("train", &train);
    assert!(t.call(true, "reordered"));
    assert_eq!(
        fs::read(t.0.join("model")).unwrap(),
        fs::read(t.0.join("reordered")).unwrap()
    );
    fs::remove_file(t.0.join("train")).unwrap();
    assert!(t.call(false, "issued"));
    let o = t.get("issued");
    assert_eq!(o["registered_held_owners"], 2);
    assert_eq!(o["submitted_owners"], 1);
    assert_eq!(o["issued"], 1);
    let p = &o["rows"][0]["prediction_a"];
    assert_eq!(p["affine_reference"], -17.);
    assert_eq!(p["residual_correction"], -6.5);
    assert_eq!(p["reference_plus_ridge"], -23.5);
    assert_ne!(p["direct_ridge"], p["reference_plus_ridge"]);
    assert!(t.call(false, "again"));
    assert_eq!(
        fs::read(t.0.join("issued")).unwrap(),
        fs::read(t.0.join("again")).unwrap()
    );
    assert!(!t.call(false, "issued"));
    assert_eq!(o, t.get("issued"));
}
#[test]
fn strong_control_direct_wins_when_reference_has_no_predictive_value() {
    let t = Temp::new();
    let (mut train, query) = inputs();
    for r in train["rows"].as_array_mut().unwrap() {
        r["h2_later"]["current_a"] = json!(0.);
    }
    train["alpha"] = json!(10000.);
    t.save("train", &train);
    t.save("query", &query);
    assert!(t.call(true, "model") && t.call(false, "issued"));
    let p = t.get("issued")["rows"][0]["prediction_a"].clone();
    assert_eq!(p["direct_ridge"], 0.);
    assert!(p["reference_plus_ridge"].as_f64().unwrap().abs() > 1.);
}
#[test]
fn refuses_owner_leaks_foreign_specs_target_injection_and_model_scaler_drift() {
    let t = Temp::new();
    let (train, q) = inputs();
    for (ptr, v) in [
        (
            "/held_owners/0",
            train["rows"][0]["visible"]["owner"].clone(),
        ),
        (
            "/rows/1/visible/owner",
            train["rows"][0]["visible"]["owner"].clone(),
        ),
        ("/rows/0/h2_later/acquired", json!(30)),
        ("/rows/0/h2_later/received", json!(20)),
        (
            "/rows/0/visible/matched_pair_and_calibration_qualified",
            json!(false),
        ),
        ("/spec/delay_ticks/2", json!(3)),
    ] {
        let mut x = train.clone();
        *x.pointer_mut(ptr).unwrap() = v;
        t.save("train", &x);
        assert!(!t.call(true, "bad"));
        assert!(!t.0.join("bad").exists());
    }
    t.save("train", &train);
    assert!(t.call(true, "model"));
    for (ptr, v) in [
        ("/spec/fixture_id", json!("other")),
        ("/rows/0/owner", json!("outsider")),
    ] {
        let mut x = q.clone();
        *x.pointer_mut(ptr).unwrap() = v;
        t.save("query", &x);
        assert!(!t.call(false, "bad"));
        assert!(!t.0.join("bad").exists());
    }
    let mut leaked = q.clone();
    leaked["rows"][0]["h2_later"] = json!({"current_a":0.});
    t.save("query", &leaked);
    assert!(!t.call(false, "bad"));
    assert!(!t.0.join("bad").exists());
    let mut model = t.get("model");
    model["residual"]["feature_scalers"][0]["origin"] = json!(99999.);
    t.save("model", &model);
    t.save("query", &q);
    assert!(!t.call(false, "bad"));
    assert!(!t.0.join("bad").exists());
}
#[test]
fn keeps_ineligible_rows_as_holds_without_values_or_imputation() {
    let t = Temp::new();
    let (train, q) = inputs();
    t.save("train", &train);
    assert!(t.call(true, "model"));
    for (i, (ptr, v, expected)) in [
        (
            "/rows/0/h2_prefix/1/received",
            json!(25),
            "not_available_before_issue",
        ),
        (
            "/rows/0/h1/2/acquired",
            json!(10),
            "unmatched_attained_delay",
        ),
        (
            "/rows/0/issue_tick",
            json!(29),
            "registration_history_order_or_target_cutoff",
        ),
        (
            "/rows/0/h1/1/current_a",
            Value::Null,
            "missing_visible_current",
        ),
        (
            "/rows/0/matched_pair_and_calibration_qualified",
            json!(false),
            "unqualified_pair_or_fixture",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut x = q.clone();
        *x.pointer_mut(ptr).unwrap() = v;
        t.save("query", &x);
        let name = format!("hold-{i}");
        assert!(t.call(false, &name));
        let z = t.get(&name);
        assert_eq!(z["issued"], 0);
        assert_eq!(z["submitted_owners"], 1);
        assert_eq!(z["rows"][0]["reason"], expected);
        assert!(z["rows"][0]["prediction_a"].is_null());
    }
}
