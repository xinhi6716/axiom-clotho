use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

fn trial(dir: &Path, tag: &str, q: &Value, original: bool) -> Option<Value> {
    let input = dir.join(format!("{tag}.json"));
    let output = dir.join(format!("{tag}.out"));
    fs::write(&input, serde_json::to_vec(q).unwrap()).unwrap();
    if original {
        fs::write(&output, b"preserve-me").unwrap();
    }
    let result = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("identify-iv-repeat-drift")
        .arg("--input")
        .arg(input)
        .arg("--out")
        .arg(&output)
        .output()
        .unwrap();
    if original {
        assert!(!result.status.success());
        assert_eq!(fs::read(output).unwrap(), b"preserve-me");
        return None;
    }
    if !result.status.success() {
        assert!(!output.exists());
        return None;
    }
    Some(serde_json::from_slice(&fs::read(output).unwrap()).unwrap())
}
#[test]
fn exact_native_controls() {
    let dir = std::env::temp_dir().join(format!("clotho-repeat-drift-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let good: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-repeat-drift/shared.json"
    ))
    .unwrap();
    let out = trial(&dir, "valid", &good, false).unwrap();
    assert_eq!(out["status"], "identified");
    // 5/2 = [2;2] as a simple CF; terms are binary strings.
    assert_eq!(
        out["result"]["slope_cf"],
        json!([[false, ["10"]], [false, ["10", "10"]]])
    );
    assert_eq!(out["result"]["active_pairs"], json!([[4, 1], [2, 3]]));
    for (tag, change) in [
        ("unknown-clock", ("clock_id", Value::Null)),
        (
            "temporal-shape",
            ("additive_affine_drift_qualified", json!(false)),
        ),
        (
            "unstable",
            ("static_level_response_qualified", json!(false)),
        ),
        (
            "time-uncertain",
            ("attained_ticks_exact_qualified", json!(false)),
        ),
    ] {
        let mut q = good.clone();
        q[change.0] = change.1;
        let v = trial(&dir, tag, &q, false).unwrap();
        assert!(v["result"].is_null());
    }
    for (tag, key, value) in [
        ("wrong-epoch", "epoch_id", json!("wrong")),
        ("late", "received_tick", json!(18)),
        ("simultaneous", "event_tick", json!(9)),
        ("wrong-level", "achieved", json!([1, 10])),
    ] {
        let mut q = good.clone();
        q["reads"][0][key] = value;
        let v = trial(&dir, tag, &q, false).unwrap();
        assert!(v["result"].is_null());
    }
    let mut q = good.clone();
    q["reads"] = json!([good["reads"][0], good["reads"][1]]);
    let v = trial(&dir, "unbounded", &q, false).unwrap();
    assert_eq!(v["status"], "unbounded");
    assert!(v["result"]["slope_cf"].is_null());
    let mut q = good.clone();
    q["reads"][1]["report"] = json!([31, 1]);
    let v = trial(&dir, "cross", &q, false).unwrap();
    assert_eq!(v["status"], "inconsistent");
    assert_eq!(v["result"]["conflict"], "lower_above_upper");
    let mut q = good.clone();
    q["reads"][0]["unexpected_target"] = json!(43);
    assert!(trial(&dir, "extra", &q, false).is_none());
    trial(&dir, "existing", &good, true);
    fs::remove_dir_all(dir).unwrap();
}
