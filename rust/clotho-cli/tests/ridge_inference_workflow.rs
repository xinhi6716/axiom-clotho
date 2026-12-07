use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Workspace(PathBuf);
impl Workspace {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-ridge-inference-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn write(&self, name: &str, text: &str) {
        fs::write(self.0.join(name), text).unwrap();
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}


const MODEL: &str = r#"{"schema_version":"clotho.ridge_inference.v1","model":"ridge","features":["x"],"target":"y","state":{"feature_scalers":[{"origin":0.0,"magnitude":1.0,"mean_delta":0.0,"deviation":1.0}],"coefficients":[2.0],"intercept":3.0,"target_scaler":{"origin":0.0,"magnitude":1.0,"deviation":1.0}}}"#;

fn predict(w: &Workspace) -> Output {
    w.run(&[
        "predict", "--ridge-inference", "true", "--artifact", "m.json",
        "--csv", "q.csv", "--out", "out.csv",
    ])
}

fn assert_success(result: Output) {
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
}

#[test]
fn training_source_can_disappear_and_restored_predictions_equal_legacy() {
    let w = Workspace::new();
    w.write("t.csv", "x,fixed,y\n-5,7,100000000000003\n0,7,100000000000007\n2,7,100000000000010\n8,7,100000000000013\n");
    w.write("q.csv", "id,fixed,x\nneg,7,-9\nzero,7,0\npos,7,11\n");
    let common = [
        "fit", "--csv", "t.csv", "--features", "x,fixed", "--target", "y",
        "--model", "ridge", "--alpha", "0.75", "--out",
    ];
    let mut compact = common.to_vec();
    compact.extend(["m.json", "--ridge-inference", "true"]);
    assert_success(w.run(&compact));
    let mut legacy = common.to_vec();
    legacy.push("legacy.json");
    assert_success(w.run(&legacy));
    let bytes = fs::read(w.0.join("m.json")).unwrap();
    let m: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(m.as_object().unwrap().len(), 5);
    assert_eq!(m["schema_version"], "clotho.ridge_inference.v1");
    assert_eq!(m["features"], serde_json::json!(["x", "fixed"]));
    assert_eq!(m["state"].as_object().unwrap().len(), 4);
    assert!(!std::str::from_utf8(&bytes).unwrap().contains("training_"));
    fs::remove_file(w.0.join("t.csv")).unwrap();
    assert_success(predict(&w));
    assert_success(w.run(&[
        "predict", "--artifact", "legacy.json", "--csv", "q.csv", "--out", "legacy.csv",
    ]));
    assert_eq!(fs::read(w.0.join("out.csv")).unwrap(), fs::read(w.0.join("legacy.csv")).unwrap());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for path in ["m.json", "out.csv"] {
            assert_eq!(fs::metadata(w.0.join(path)).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }
    assert!(!predict(&w).status.success());
    assert!(!fs::read_dir(&w.0).unwrap().any(|e| e.unwrap().file_name().to_string_lossy().ends_with(".tmp")));
}

#[test]
fn independent_one_feature_affine_fixture_has_known_predictions() {
    let w = Workspace::new();
    w.write("m.json", MODEL);
    w.write("q.csv", "x\n-3\n0\n9\n");
    assert_success(predict(&w));
    assert_eq!(fs::read_to_string(w.0.join("out.csv")).unwrap(), "row_index,prediction\n0,-3\n1,3\n2,21\n");
}

#[test]
fn malformed_unsupported_and_target_bearing_inputs_leave_no_result() {
    let w = Workspace::new();
    w.write("q.csv", "x\n1\n");
    let bad = [
        MODEL.replace("2.0", "1e-999"),
        MODEL.replace("2.0", "1e999"),
        MODEL.replace("2.0", "null"),
        MODEL.replace("2.0", "2.0,3.0"),
        MODEL.replace("\"intercept\":3.0", "\"intercept\":3.0,\"intercept\":4.0"),
        MODEL.replace("\"intercept\":3.0", "\"intercept\":3.0,\"training_x\":[]"),
        MODEL.replace("\"deviation\":1.0", "\"deviation\":0.0"),
        MODEL.replace("\"magnitude\":1.0", "\"magnitude\":-1.0"),
        MODEL.replace("[\"x\"]", "[\"y\"]"),
        MODEL.replace("ridge_inference.v1", "ridge_inference.v2"),
        format!("{MODEL}{}", " ".repeat(65537)),
        r#"["clotho.ridge_inference.v1","ridge",["x"],"y",{}]"#.into(),
    ];
    for model in bad {
        w.write("m.json", &model);
        assert!(!predict(&w).status.success());
        assert!(!w.0.join("out.csv").exists());
    }
    w.write("m.json", MODEL);
    for query in ["x,y\n1,3\n", "err\n1\n", "x\n1\nNaN\n", "x\n1\n1e-999\n"] {
        w.write("q.csv", query);
        assert!(!predict(&w).status.success());
        assert!(!w.0.join("out.csv").exists());
    }
    w.write("q.csv", "x\n1\n");
    let base = ["predict", "--ridge-inference", "true", "--csv", "q.csv",
        "--artifact", "m.json", "--out", "wrong.csv"];
    for extra in [&["--threshold", "0.5"][..], &["--mean-inference", "true"],
        &["--row-id", "id", "--saved-contract", "contract.json"]] {
        assert!(!w.run(&[&base, extra].concat()).status.success());
        assert!(!w.0.join("wrong.csv").exists());
    }
    assert!(!w.run(&["predict", "--csv", "q.csv", "--artifact", "m.json", "--out", "wrong.csv"]).status.success());
    w.write("train.csv", "x,y\n1,2\n2,3\n");
    let fit = ["fit", "--ridge-inference", "true", "--csv", "train.csv", "--features", "x",
        "--target", "y", "--out", "wrong.json"];
    for extra in [&["--model", "mean"][..], &["--model", "ridge", "--preprocess", "mixed"],
        &["--model", "ridge", "--categorical", "x"]] {
        assert!(!w.run(&[&fit, extra].concat()).status.success());
        assert!(!w.0.join("wrong.json").exists());
    }
}
