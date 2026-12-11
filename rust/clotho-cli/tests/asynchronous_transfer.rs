//! Process-level checks for a real issue, nonparametric trajectory, and HOLD boundaries.
use serde_json::{json, Value};
use std::{
    fs,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const QUERY: &str = include_str!("../../../examples/asynchronous-transfer/query.json");
static SEQ: AtomicUsize = AtomicUsize::new(0);
fn run(q: Value) -> Option<Value> {
    let dir = std::env::temp_dir().join(format!(
        "async-transfer-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    let input = dir.join("query");
    let out = dir.join("issued");
    fs::write(&input, serde_json::to_vec(&q).unwrap()).unwrap();
    let invoke = || {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .args(["predict-iv-asynchronous-transfer", "--input"])
            .arg(&input)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap()
    };
    let ok = invoke().status.success();
    assert_eq!(ok, out.is_file());
    let p = if ok {
        let bytes = fs::read(&out).unwrap();
        assert!(!invoke().status.success());
        assert_eq!(bytes, fs::read(&out).unwrap());
        Some(serde_json::from_slice(&bytes).unwrap())
    } else {
        None
    };
    fs::remove_dir_all(dir).unwrap();
    p
}
fn q() -> Value {
    serde_json::from_str(QUERY).unwrap()
}
fn ex(mut a: i64, mut b: i64) -> Value {
    let neg = a < 0;
    if neg {
        a = -a;
    }
    let mut ns = Vec::new();
    while b != 0 {
        ns.push(format!("{:b}", a / b));
        (a, b) = (b, a % b);
    }
    json!([neg, ns])
}
#[test]
fn sharp_gain_and_direction_unavailable_from_marginal_epochs() {
    let p = run(q()).unwrap();
    assert_eq!(p["status"], "issued");
    assert_eq!(p["gain_cf"], json!([ex(3, 4), ex(5, 4)]));
    assert_eq!(p["contrast_cf"], json!([ex(2, 25), ex(22, 15)]));
    assert_eq!(p["same_gain_unlinked_cf"], json!([ex(-6, 5), ex(14, 5)]));
    assert_eq!(p["path_ticks"], json!([-2, 0, 2, 4]));
    assert_eq!(p["endpoints"][0]["gain_cf"], ex(5, 4));
    assert_eq!(p["endpoints"][1]["gain_cf"], ex(3, 4));
    assert_eq!(
        p["endpoints"][0]["standards_cf"],
        json!([[ex(-1, 1), ex(0, 1)], [ex(1, 1), ex(0, 1)]])
    );
}
#[test]
fn signed_one_way_drift_and_asymmetric_report_errors() {
    let mut v = q();
    v["standards"].as_array_mut().unwrap().truncate(1);
    v["gain_prior"] = json!([[1, 1], [1, 1]]);
    v["drift_rate"] = json!([[-2, 1], [-1, 1]]);
    v["next"]["raw_forecast"] = json!([[3, 1], [3, 1]]);
    v["first"]["error"] = json!([[-1, 2], [0, 1]]);
    v["next"]["error"] = json!([[0, 1], [1, 4]]);
    let r = run(v).unwrap();
    assert_eq!(r["contrast_cf"], json!([ex(17, 4), ex(7, 1)]));
}
#[test]
fn shared_constant_zero_cancels_even_if_absolute_level_unidentified() {
    let mut v = q();
    v["standards"].as_array_mut().unwrap().truncate(1);
    v["drift_rate"] = json!([[0, 1], [0, 1]]);
    v["standards"][0]["amplitude"] = json!([[-100, 1], [99, 1]]);
    let r = run(v).unwrap();
    assert_eq!(r["contrast_cf"], json!([ex(3, 10), ex(6, 5)]));
    assert_ne!(r["same_gain_unlinked_cf"], r["contrast_cf"]);
}
#[test]
fn rejected_path_and_timing_do_not_parse_or_issue_numeric_payloads() {
    for k in 0..9 {
        let mut v = q();
        v["gain_prior"] = json!("unavailable");
        match k {
            0 => v["standards"][0]["route_id"] = json!("other"),
            1 => v["first"]["device_id"] = Value::Null,
            2 => v["first"]["history_id"] = v["next"]["history_id"].clone(),
            3 => v["next"]["available_tick"] = v["issue_tick"].clone(),
            4 => v["next"]["target_tick"] = v["issue_tick"].clone(),
            5 => v["standards"][0]["received_tick"] = v["issue_tick"].clone(),
            6 => v["first"]["received_tick"] = json!(1),
            7 => v["valid_through_tick"] = json!(3),
            _ => v["qualified"] = Value::Null,
        }
        let r = run(v).unwrap();
        assert!(r["status"].as_str().unwrap().starts_with("hold_"));
        assert!(r["contrast_cf"].is_null() && r["endpoints"].is_null());
    }
}
#[test]
fn distinct_incompatibility_and_invalid_wire() {
    let mut v = q();
    v["drift_rate"] = json!([[0, 1], [0, 1]]);
    v["gain_prior"] = json!([[2, 1], [2, 1]]);
    let r = run(v).unwrap();
    assert_eq!(r["status"], "incompatible_standards_gain_or_rate");
    assert!(r["contrast_cf"].is_null());
    for k in 0..4 {
        let mut v = q();
        match k {
            0 => v["gain_prior"] = json!([[0, 1], [1, 1]]),
            1 => v["standards"][0]["amplitude"] = json!([[2, 1], [1, 1]]),
            2 => v["next"]["observed"] = json!([1, 1]),
            _ => v["drift_rate"] = json!([[0, 0], [0, 1]]),
        };
        assert!(run(v).is_none());
    }
}
