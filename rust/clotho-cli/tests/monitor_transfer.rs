//! Process-level checks for preissue/as-of, rejection, and create-new behavior.
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{fs, process::Command};
const EXAMPLE: &str = include_str!("../../../examples/monitor-transfer/query.json");
static SEQ: AtomicUsize = AtomicUsize::new(0);
fn call(q: &Value) -> (bool, Option<Value>) {
    let dir = std::env::temp_dir().join(format!(
        "clotho-transfer-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    let (input, out) = (dir.join("in"), dir.join("out"));
    fs::write(&input, serde_json::to_vec(q).unwrap()).unwrap();
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .args(["qualify-iv-monitor-transfer", "--input"])
            .arg(&input)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap()
            .status
            .success()
    };
    let ok = run();
    let bytes = fs::read(&out).ok();
    if ok {
        assert!(!run(), "no overwrite");
        assert_eq!(bytes.as_ref().unwrap(), &fs::read(&out).unwrap());
    }
    let v = bytes.map(|x| serde_json::from_slice(&x).unwrap());
    fs::remove_dir_all(dir).unwrap();
    (ok, v)
}
fn q() -> Value {
    serde_json::from_str(EXAMPLE).unwrap()
}
#[test]
fn signed_closed_transfer_has_certificate_and_joint_weighted_curve() {
    let (ok, p) = call(&q());
    assert!(ok);
    let p = p.unwrap();
    assert_eq!(p["status"], "issued");
    assert!(p["rank_one_witness"].is_object());
    assert_eq!(p["polygon_dimension"], 1);
    assert_eq!(
        p["knots"][0]["corrected_cf"],
        json!([[false, ["1"]], [false, ["1"]]])
    );
    assert_eq!(
        p["functional"]["corrected_cf"],
        json!([[false, ["10"]], [false, ["10"]]])
    );
    assert_eq!(p["vertices"].as_array().unwrap().len(), 2);
}
#[test]
fn gate_unavailable_before_parsing_hidden_payload_leave_no_metrics() {
    for i in 0..7 {
        let mut v = q();
        match i {
            0 => v["standards"][0]["received_tick"] = json!(11),
            1 => v["standards"][0]["received_tick"] = Value::Null,
            2 => v["knots"][0]["available_tick"] = json!(11),
            3 => v["prior_frozen_tick"] = json!(2),
            4 => v["valid_through_tick"] = json!(19),
            5 => v["same_fixed_affine_transfer"] = json!(false),
            _ => v["independent_reference_standards"] = json!(false),
        }
        v["standards"][0]["reported"] = json!({"unavailable":"opaque"});
        v["functional_weights"] = json!("not parsed");
        let (ok, p) = call(&v);
        assert!(ok);
        let p = p.unwrap();
        assert!(p["status"].as_str().unwrap().starts_with("hold_"));
        for key in [
            "knots",
            "gain_cf",
            "vertices",
            "rank",
            "standards_only_gain",
            "functional",
        ] {
            assert!(p[key].is_null());
        }
        assert!(!p.to_string().contains("opaque"));
    }
}
#[test]
fn no_target_columns_aliases_malformed_qualified_inputs_or_missing_fallback() {
    for i in 0..4 {
        let mut v = q();
        match i {
            0 => v["knots"][0]["observed_truth"] = json!(1),
            1 => v["standards"][0]["id"] = json!("up-01"),
            2 => v["gain_prior"] = json!([[1.5, 2], [3, 2]]),
            _ => v["standards"][0]["reported"] = json!([1, 0]),
        }
        let (ok, p) = call(&v);
        assert!(!ok);
        assert!(p.is_none());
    }
    let mut v = q();
    v["standards"][0]["reported"] = Value::Null;
    assert_eq!(call(&v).1.unwrap()["status"], "hold_missing_hard_input");
    let mut v = q();
    v["qualified_raw_domain"] = json!([[0, 1], [1, 1]]);
    assert_eq!(
        call(&v).1.unwrap()["status"],
        "hold_outside_qualified_raw_domain"
    );
}
