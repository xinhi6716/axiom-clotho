use serde_json::Value;
use std::{fs, path::Path, process::{Command, Output}, sync::atomic::{AtomicUsize, Ordering}};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .current_dir(dir).args(args).output().unwrap()
}

fn test_dir() -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("clotho-native-repeat-{}-{}", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed)));
    fs::create_dir(&d).unwrap();
    d
}

#[test]
fn predicts_after_training_deletion_and_rejects_mutated_artifact() {
    let d = test_dir();
    fs::write(d.join("train"), "[[null,2],[1,2],[2,3],[3,4],[3,4]]").unwrap();
    fs::write(d.join("query"), "[null,1,3,5]").unwrap();
    let f = run(&d, &["fit-repeat-endpoint","--train","train","--bins","6","--out","model"]);
    assert!(f.status.success(), "{}", String::from_utf8_lossy(&f.stderr));
    fs::remove_file(d.join("train")).unwrap();
    let p = run(&d, &["predict-repeat-endpoint","--artifact","model","--query","query","--out","result"]);
    assert!(p.status.success(), "{}", String::from_utf8_lossy(&p.stderr));
    let y: Value = serde_json::from_slice(&fs::read(d.join("result")).unwrap()).unwrap();
    assert_eq!(y[0]["transition"], y[0]["unconditional"]);
    assert_eq!(y[3]["persistence"], y[0]["unconditional"]);
    assert_eq!(y[2]["persistence"], serde_json::json!([0.0,0.0,0.0,1.0,0.0,0.0]));
    let mut m: Value = serde_json::from_slice(&fs::read(d.join("model")).unwrap()).unwrap();
    assert_eq!(m.as_object().unwrap().len(), 2);
    assert_eq!(m["transition"].as_object().unwrap().len(), 5);
    m["transition"]["by_previous_bin"][4][0] = serde_json::json!(0.3);
    fs::write(d.join("bad"), serde_json::to_vec(&m).unwrap()).unwrap();
    let bad = run(&d, &["predict-repeat-endpoint","--artifact","bad","--query","query","--out","bad_result"]);
    assert!(!bad.status.success());
    assert!(!d.join("bad_result").exists());
    fs::write(d.join("bad_query"), "[[1,2]]").unwrap();
    let bad = run(&d, &["predict-repeat-endpoint","--artifact","model","--query","bad_query","--out","bad_query_result"]);
    assert!(!bad.status.success());
    assert!(!d.join("bad_query_result").exists());
    fs::remove_dir_all(&d).unwrap();
}
