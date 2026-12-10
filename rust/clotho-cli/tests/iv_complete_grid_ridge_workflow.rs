use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Run(PathBuf);
impl Run {
    fn new() -> Self {
        static I: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-grid-ridge-{}-{}",
            std::process::id(),
            I.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn put(&self, n: &str, v: &Value) {
        fs::write(self.0.join(n), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn bytes(&self, n: &str) -> Vec<u8> {
        fs::read(self.0.join(n)).unwrap()
    }
    fn json(&self, n: &str) -> Value {
        serde_json::from_slice(&self.bytes(n)).unwrap()
    }
    fn run(&self, fit: bool, output: &str) -> bool {
        let mut c = Command::new(env!("CARGO_BIN_EXE_clotho"));
        c.current_dir(&self.0);
        if fit {
            c.args(["fit-iv-complete-grid-ridge", "--input", "train"]);
        } else {
            c.args([
                "predict-iv-complete-grid-ridge",
                "--artifact",
                "model",
                "--input",
                "query",
            ]);
        }
        c.args(["--out", output]).output().unwrap().status.success()
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn inputs() -> (Value, Value) {
    (
        serde_json::from_str(include_str!(
            "../../../examples/iv_complete_grid_ridge/train.json"
        ))
        .unwrap(),
        serde_json::from_str(include_str!(
            "../../../examples/iv_complete_grid_ridge/query.json"
        ))
        .unwrap(),
    )
}

#[test]
fn actual_cli_full_signed_curve_row_free_and_no_shared_bias_collapse() {
    let (train, query) = inputs();
    let r = Run::new();
    r.put("train", &train);
    r.put("query", &query);
    assert!(r.run(true, "model"));
    let model = r.json("model");
    assert_eq!(model["training_owner_count"], 3);
    assert_eq!(model["heads"].as_array().unwrap().len(), 8);
    assert_eq!(model["feature_scalers"].as_array().unwrap().len(), 2);
    let txt = String::from_utf8(r.bytes("model")).unwrap();
    for s in [
        "train-A",
        "train-B",
        "train-C",
        "rep-",
        "repeats",
        "start_tick",
        "current_a",
        "visible",
    ] {
        assert!(!txt.contains(s), "{s}");
    }
    fs::remove_file(r.0.join("train")).unwrap();
    assert!(r.run(false, "out"));
    let p = r.json("out");
    assert_eq!(p["spec"], train["spec"]);
    assert_eq!(p["issued"], 1);
    assert_eq!(p["registered_held_owners"], 3);
    assert_eq!(p["submitted_owners"], 3);
    // x=(-1,0,1), population-SD scaling, alpha=3: standardized Gram/n=1
    // and slope shrinks by n/(n+alpha)=1/2. The held x=2 contributes one full
    // original slope; unequal repeat counts (1,3,2) must not change that.
    let expected = [4., -6., -2., 6., 3., 3., -7., 3.];
    assert_eq!(p["rows"][0]["owner"], "held-X");
    let pred = p["rows"][0]["curve_a"].as_array().unwrap();
    assert_eq!(pred.len(), expected.len());
    for (g, e) in pred.iter().zip(expected) {
        assert!((g.as_f64().unwrap() - e * 1e-6).abs() < 1e-17);
    }
    // Forward and return share +1 V but have different signed-current heads.
    assert_ne!(pred[3], pred[4]);
    assert_eq!(p["rows"][1]["reason"], "missing_pre_sweep_feature");
    assert_eq!(
        p["rows"][2]["reason"],
        "features_not_available_before_issue"
    );
    assert!(p["rows"][1]["curve_a"].is_null());
    assert!(p["rows"][2]["curve_a"].is_null());
    // A subset query cannot silently omit registered holds from the denominator.
    let mut q = query;
    q["rows"].as_array_mut().unwrap().truncate(1);
    r.put("query", &q);
    assert!(r.run(false, "subset"));
    let q = r.json("subset");
    assert_eq!(q["registered_held_owners"], 3);
    assert_eq!(q["submitted_owners"], 1);
    assert_eq!(q["rows"][1]["reason"], "not_submitted");
    let saved = r.bytes("out");
    assert!(!r.run(false, "out"));
    assert_eq!(r.bytes("out"), saved);
}

#[test]
fn training_rejects_missing_or_misaligned_points_overlap_or_late_features() {
    let (base, _) = inputs();
    let r = Run::new();
    for i in 0..20 {
        let mut f = base.clone();
        match i {
            0 => f["rows"][0]["repeats"][0]["points"][2]["current_a"] = Value::Null,
            1 => {
                f["rows"][0]["repeats"][0]["points"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }
            2 => f["rows"][0]["repeats"][0]["points"]
                .as_array_mut()
                .unwrap()
                .swap(1, 2),
            3 => f["rows"][0]["repeats"][0]["points"][4]["branch"] = json!("forward"),
            4 => f["rows"][0]["repeats"][0]["points"][4]["bias_uv"] = json!(999999),
            5 => f["rows"][0]["visible"]["owner"] = json!("held-X"),
            6 => f["rows"][0]["visible"]["owner"] = json!("train-C"),
            7 => f["held_owners"][1] = json!("held-X"),
            8 => f["rows"][1]["repeats"][2]["repeat_id"] = json!("rep-1"),
            9 => f["rows"][1]["repeats"][2]["start_tick"] = json!(15),
            10 => f["rows"][0]["visible"]["features_ready_tick"] = json!(3),
            11 => f["rows"][0]["visible"]["issue_tick"] = json!(5),
            12 => f["rows"][0]["visible"]["sweep_start_tick"] = json!(4),
            13 => f["rows"][0]["visible"]["features"][0] = Value::Null,
            14 => f["spec"]["features"][0] = json!("current_a"),
            15 => f["spec"]["features"][1] = json!("process_index"),
            16 => f["alpha"] = json!(0),
            17 => f["spec"]["grid"][1]["bias_uv"] = json!(-1000000),
            18 => f["spec"]["grid"][4]["branch"] = json!("gap"),
            19 => f["rows"][0]["visible"]["registered_tick"] = json!(3),
            _ => unreachable!(),
        }
        r.put("train", &f);
        let out = format!("invalid-{i}");
        assert!(!r.run(true, &out), "case {i}");
        assert!(!r.0.join(out).exists());
    }
}

#[test]
fn no_target_carried_in_query_no_tampered_heads_and_numeric_underflow_fails() {
    let (f, query) = inputs();
    let r = Run::new();
    r.put("train", &f);
    r.put("query", &query);
    assert!(r.run(true, "model"));
    let original = r.json("model");
    for i in 0..14 {
        let mut q = query.clone();
        let mut m = original.clone();
        match i {
            0 => q["rows"][0]["current_a"] = json!(0),
            1 => q["rows"][0]["repeats"] = json!([]),
            2 => q["rows"][0]["owner"] = json!("train-A"),
            3 => q["rows"][1]["owner"] = json!("held-X"),
            4 => q["spec"]["features"].as_array_mut().unwrap().reverse(),
            5 => q["spec"]["signal_unit"] = json!("mA"),
            6 => {
                q["rows"][0]["features"].as_array_mut().unwrap().pop();
            }
            7 => m["heads"].as_array_mut().unwrap().swap(0, 1),
            8 => {
                m["heads"][0]["coefficients"].as_array_mut().unwrap().pop();
            }
            9 => m["feature_scalers"][0]["magnitude"] = json!(0),
            10 => m["heads"][0]["target_scaler"]["deviation"] = json!(0),
            11 => m["heads"][0]["target_rows"] = json!([0]),
            12 => q["spec"]["grid"][0]["bias_uv"] = json!(-999999),
            13 => q["rows"][0]["owner"] = json!("unknown"),
            _ => unreachable!(),
        }
        r.put("query", &q);
        r.put("model", &m);
        let out = format!("invalid-{i}");
        assert!(!r.run(false, &out), "case {i}");
        assert!(!r.0.join(out).exists());
    }
    r.put("model", &original);
    let mut marked = query;
    marked["rows"][0]["features"][0] = json!(123456789);
    let raw = serde_json::to_string(&marked)
        .unwrap()
        .replace("123456789", "1e-500");
    fs::write(r.0.join("query"), raw).unwrap();
    assert!(!r.run(false, "underflow"));
    assert!(!r.0.join("underflow").exists());
}

#[test]
fn shuffle_owners_and_repeats_is_deterministic_and_restart_uses_identical_bytes() {
    let (mut f, q) = inputs();
    let r = Run::new();
    r.put("train", &f);
    r.put("query", &q);
    assert!(r.run(true, "model"));
    assert!(r.run(false, "q1"));
    let orig = r.bytes("model");
    f["rows"].as_array_mut().unwrap().reverse();
    for row in f["rows"].as_array_mut().unwrap() {
        row["repeats"].as_array_mut().unwrap().reverse();
    }
    f["held_owners"].as_array_mut().unwrap().reverse();
    r.put("train", &f);
    assert!(r.run(true, "another"));
    assert_eq!(orig, r.bytes("another"));
    fs::remove_file(r.0.join("train")).unwrap();
    assert!(r.run(false, "q2"));
    assert_eq!(r.bytes("q1"), r.bytes("q2"));
}
