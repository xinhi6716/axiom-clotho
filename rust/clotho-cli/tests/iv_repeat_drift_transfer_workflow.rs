use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const CAL: &str = include_str!("../../../examples/iv-repeat-drift-transfer/calibration.json");
const XFER: &str = include_str!("../../../examples/iv-repeat-drift-transfer/transfer.json");
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn dir() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let p = std::env::temp_dir().join(format!(
        "clotho-repeat-transfer-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&p).unwrap();
    p
}
fn cmd(name: &str, vars: &[(&str, &Path)]) -> bool {
    let mut c = Command::new(env!("CARGO_BIN_EXE_clotho"));
    c.arg(name);
    for (key, path) in vars {
        c.arg(key).arg(path);
    }
    c.output().unwrap().status.success()
}
fn read(p: &Path) -> Value {
    serde_json::from_slice(&fs::read(p).unwrap()).unwrap()
}
fn prepare(d: &Path, c: &[u8], p: &mut Value) {
    let (a, i) = (d.join("cal"), d.join("identified"));
    fs::write(&a, c).unwrap();
    assert!(cmd(
        "identify-iv-repeat-drift",
        &[("--input", &a), ("--out", &i)]
    ));
    p["calibration_sha256"] = json!(hash(c));
    p["identification_sha256"] = json!(hash(&fs::read(i).unwrap()));
}
fn issue(d: &Path, tag: &str, q: &Value, preexist: bool) -> Option<Value> {
    let p = d.join(format!("q-{tag}"));
    let o = d.join(format!("o-{tag}"));
    fs::write(&p, serde_json::to_vec(q).unwrap()).unwrap();
    if preexist {
        fs::write(&o, b"unchanged").unwrap();
    }
    let ok = cmd(
        "predict-iv-repeat-drift-transfer",
        &[
            ("--calibration", &d.join("cal")),
            ("--identified", &d.join("identified")),
            ("--input", &p),
            ("--out", &o),
        ],
    );
    if preexist {
        assert!(!ok);
        assert_eq!(fs::read(&o).unwrap(), b"unchanged");
        return None;
    }
    if ok {
        Some(read(&o))
    } else {
        assert!(!o.exists());
        None
    }
}
#[test]
fn pinned_two_stage_endpoint_witnesses_and_refusals() {
    let d = dir();
    let mut p: Value = serde_json::from_str(XFER).unwrap();
    let fixed = p.clone();
    prepare(&d, CAL.as_bytes(), &mut p);
    assert_eq!(p, fixed);
    let out = issue(&d, "good", &p, false).unwrap();
    assert_eq!(out["status"], "predicted");
    assert_eq!(
        out["source_slope_cf"],
        json!([[false, ["10"]], [false, ["10", "10"]]])
    );
    assert_eq!(
        out["result"][0]["support_cf"],
        json!([[false, ["10111"]], [false, ["10111"]]])
    );
    assert_eq!(
        out["result"][1]["support_cf"],
        json!([[false, ["11001"]], [false, ["11001", "10"]]])
    );
    assert_eq!(out["result"][1]["witnesses"][1]["source_witness_index"], 1);
    assert_eq!(out["result"][1]["decision"], "undecided");
    for (tag, ptr, x) in [
        ("epoch", "/fresh_acquisitions/0/epoch_id", json!("wrong")),
        ("id", "/fresh_acquisitions/0/read_id", json!("read-0")),
        ("clock", "/fresh_acquisitions/1/clock_id", json!("wrong")),
        (
            "alias",
            "/fresh_acquisitions/1/reference_id",
            json!("minus"),
        ),
        ("unit", "/stimulus_unit", json!("mV")),
        (
            "separate",
            "/separate_static_responses_and_error_sets_qualified",
            json!(false),
        ),
        (
            "transfer",
            "/common_additive_rate_through_targets_qualified",
            json!(false),
        ),
        ("late-qualification", "/qualification_ready_tick", json!(10)),
        ("registered-too-late", "/registered_tick", json!(8)),
        ("not-prospective", "/forecast/targets/0/tick", json!(39)),
        ("posthoc-plan", "/forecast/plan_tick", json!(11)),
    ] {
        let mut q = p.clone();
        *q.pointer_mut(ptr).unwrap() = x;
        let v = issue(&d, tag, &q, false).unwrap();
        assert!(v["result"].is_null(), "{tag}");
    }
    let mut q = p.clone();
    q["fresh_acquisitions"][0]["event_tick"] = json!(10);
    q["forecast"]["reads"][0]["event_tick"] = json!(10);
    assert_eq!(
        issue(&d, "reused-event", &q, false).unwrap()["status"],
        "hold_transfer_chronology_or_expired_calibration"
    );
    let mut q = p.clone();
    q["forecast"]["valid_ticks"][1] = json!(99);
    q["forecast"]["targets"][0]["tick"] = json!(61);
    assert_eq!(
        issue(&d, "expired", &q, false).unwrap()["status"],
        "hold_transfer_chronology_or_expired_calibration"
    );
    let mut q = p.clone();
    q["forecast"]["slope_per_tick"] = json!([[0, 1], [0, 1]]);
    assert!(issue(&d, "overridden", &q, false).is_none());
    let mut q = p.clone();
    q["calibration_sha256"] = json!("wrong");
    assert!(issue(&d, "pin", &q, false).is_none());
    issue(&d, "noclobber", &p, true);
    let mut old = read(&d.join("identified"));
    old["result"]["slope_cf"][0] = json!([false, ["0"]]);
    let forged = serde_json::to_vec(&old).unwrap();
    fs::write(d.join("identified"), &forged).unwrap();
    p["identification_sha256"] = json!(hash(&forged));
    assert!(issue(&d, "forged-despite-new-pin", &p, false).is_none());
    fs::remove_dir_all(d).unwrap();
}
#[test]
fn cancelled_unbounded_is_not_inconsistent() {
    for contradictory in [false, true] {
        let d = dir();
        let mut c: Value = serde_json::from_str(CAL).unwrap();
        let mut p: Value = serde_json::from_str(XFER).unwrap();
        if contradictory {
            c["reads"][1]["report"] = json!([31, 1]);
        } else {
            c["reads"] = json!([c["reads"][0], c["reads"][1]]);
        }
        prepare(&d, &serde_json::to_vec(&c).unwrap(), &mut p);
        let v = issue(&d, "forecast", &p, false).unwrap();
        if contradictory {
            assert_eq!(v["source_status"], "inconsistent");
            assert!(v["result"].is_null());
        } else {
            assert_eq!(v["status"], "partially_predicted");
            assert_eq!(
                v["result"][0]["witnesses"][0]["source_all_slopes_base"],
                true
            );
            assert!(v["result"][1]["support_cf"].is_null());
        }
        fs::remove_dir_all(d).unwrap();
    }
}
#[test]
fn signed_source_rate_with_denominator_larger_than_i64_max() {
    let d = dir();
    let mut c: Value = serde_json::from_str(CAL).unwrap();
    let mut p: Value = serde_json::from_str(XFER).unwrap();
    let r0 = c["reads"][2].clone();
    let r1 = c["reads"][3].clone();
    c["reads"] = json!([r0, r1]);
    c["levels"] = json!([c["levels"][0]]);
    c["valid_ticks"] = json!([i64::MIN + 1, 60]);
    c["registered_tick"] = json!(i64::MIN + 1);
    c["qualification_ready_tick"] = json!(i64::MIN + 2);
    for (i, t) in [i64::MIN + 6, 6].into_iter().enumerate() {
        c["reads"][i]["event_tick"] = json!(t);
        c["reads"][i]["received_tick"] = json!(t + 1);
        c["reads"][i]["report"] = json!([-(i as i64), 1]);
        c["reads"][i]["error"] = json!([[0, 1], [0, 1]]);
    }
    p["registered_tick"] = json!(i64::MIN + 1);
    p["qualification_ready_tick"] = json!(i64::MIN + 2);
    p["forecast"]["plan_tick"] = json!(i64::MIN + 2);
    p["forecast"]["targets"][1]["threshold"] = json!([23, 1]);
    prepare(&d, &serde_json::to_vec(&c).unwrap(), &mut p);
    let v = issue(&d, "exact", &p, false).unwrap();
    let binary = format!("{:b}", 1u128 << 63);
    assert_eq!(v["source_slope_cf"][0], json!([true, ["0", binary]]));
    // 23-2^-63 is strictly below 23 even though both round to 23 in binary64.
    assert_eq!(v["result"][1]["decision"], "below");
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn source_qualified_after_repeats_is_not_prospective_even_if_it_identified_a_rate() {
    let d = dir();
    let mut cal: Value = serde_json::from_str(CAL).unwrap();
    cal["qualification_ready_tick"] = json!(16); // first old read was at 9, issued at 17
    let mut q: Value = serde_json::from_str(XFER).unwrap();
    prepare(&d, &serde_json::to_vec(&cal).unwrap(), &mut q);
    assert_eq!(read(&d.join("identified"))["status"], "identified");
    let out = issue(&d, "late-source-qualification", &q, false).unwrap();
    assert_eq!(
        out["status"],
        "hold_transfer_chronology_or_expired_calibration"
    );
    assert!(out["result"].is_null());
    fs::remove_dir_all(d).unwrap();
}
