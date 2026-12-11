use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, process::Command};
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn cfint(x: u32) -> Value {
    json!([false, [format!("{x:b}")]])
}
#[test]
fn signed_forecast_changes_only_if_registered_past_timing_distinguishes_modes() {
    let dir = std::env::temp_dir().join(format!("clotho-past-timing-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let plan: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-past-timing-reference/plan.json"
    ))
    .unwrap();
    let read: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-past-timing-reference/readout.json"
    ))
    .unwrap();
    let reg: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-past-timing-reference/receipt.json"
    ))
    .unwrap();
    let run = |label: &str, p: &Value, r: &Value, t: &Value, rebind: bool| {
        let d = dir.join(label);
        fs::create_dir_all(&d).unwrap();
        let pb = serde_json::to_vec(p).unwrap();
        let mut r = r.clone();
        let mut t = t.clone();
        if rebind {
            r["plan_sha256"] = json!(sha(&pb));
            t["plan_sha256"] = json!(sha(&pb));
        }
        let rb = serde_json::to_vec(&r).unwrap();
        if rebind {
            t["readout_sha256"] = json!(sha(&rb));
        }
        fs::write(d.join("p"), pb).unwrap();
        fs::write(d.join("r"), rb).unwrap();
        fs::write(d.join("t"), serde_json::to_vec(&t).unwrap()).unwrap();
        let res = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&d)
            .args([
                "predict-iv-past-timing-reference",
                "--plan",
                "p",
                "--input",
                "r",
                "--receipt",
                "t",
                "--out",
                "o",
            ])
            .output()
            .unwrap();
        (
            res.status.success(),
            fs::read(d.join("o"))
                .ok()
                .map(|b| serde_json::from_slice::<Value>(&b).unwrap()),
        )
    };
    let pu = |l: &str, p: &Value, r: &Value, t: &Value| {
        let (ok, v) = run(l, p, r, t, true);
        assert!(ok, "{l}");
        v.unwrap()
    };
    let y = pu("positive", &plan, &read, &reg);
    assert_eq!(y["status"], "predicted");
    assert_eq!(
        y["result"]["support_union_cf"],
        json!([[cfint(24), cfint(24)]])
    );
    assert_eq!(y["result"]["decision"], "above");
    assert_eq!(
        y["conditioning"]["modes"][0]["retained_delta_ticks_cf"],
        Value::Null
    );
    assert_eq!(y["result"]["modes"][0]["id"], "target-later");
    let y0 = run("positive", &plan, &read, &reg, true);
    assert!(!y0.0);
    assert_eq!(y0.1.unwrap(), y);
    let mut p = plan.clone();
    let base: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-phase-mode-reference/query.json"
    ))
    .unwrap();
    p["forecast"]["modes"] = base["modes"].clone();
    let mut r = read.clone();
    r["reported_delta_ticks"] = json!([5, 4]);
    let v = pu("negative", &p, &r, &reg);
    assert_eq!(
        v["result"]["support_union_cf"],
        json!([[cfint(23), cfint(23)], [cfint(24), cfint(24)]])
    );
    assert_eq!(v["result"]["decision"], "both_sides_threshold_in_gap");
    assert_eq!(v["result"]["threshold_attainable"], false);
    for m in v["conditioning"]["modes"].as_array().unwrap() {
        assert_eq!(m["generators"].as_array().unwrap().len(), 1);
        assert_eq!(m["generators"][0]["parent_indices"], json!([0, 1]));
        assert_eq!(
            m["generators"][0]["second_weight_cf"],
            json!([false, ["0", "10"]])
        );
    }
    r["reported_delta_ticks"] = json!([4, 1]);
    let v = pu("empty", &p, &r, &reg);
    assert_eq!(v["status"], "hold_past_timing_inconsistent_with_all_modes");
    assert!(v["result"].is_null());
    assert_eq!(v["conditioning"]["modes"].as_array().unwrap().len(), 2);
    let mut t = reg.clone();
    t["readout_recorded_tick"] = json!(10);
    assert_eq!(
        pu("late", &plan, &read, &t)["status"],
        "hold_unregistered_or_late_past_timing"
    );
    t["readout_recorded_tick"] = json!(6);
    assert_eq!(
        pu("early", &plan, &read, &t)["status"],
        "hold_unregistered_or_late_past_timing"
    );
    let mut t = reg.clone();
    t["plan_recorded_tick"] = json!(1);
    assert!(pu("late-plan", &plan, &read, &t)["result"].is_null());
    let mut r = read.clone();
    r["captures"] = json!(2);
    assert_eq!(
        pu("picked", &plan, &r, &reg)["status"],
        "hold_missing_or_selected_past_timing"
    );
    let mut r = read.clone();
    r["to_reference_id"] = json!("minus");
    assert_eq!(
        pu("changed-probe", &plan, &r, &reg)["status"],
        "hold_past_timing_scope_or_reference_mismatch"
    );
    let mut r = read.clone();
    r["reported_delta_ticks"] = Value::Null;
    assert!(pu("missing", &plan, &r, &reg)["result"].is_null());
    let mut p = plan.clone();
    p["to_reference_id"] = json!("target");
    assert_eq!(run("future-time", &p, &read, &reg, true), (false, None));
    let mut p = plan.clone();
    p["forecast"]["reads"][0]["report"] = json!([3, 1]);
    assert_eq!(
        run("future-signal-in-plan", &p, &read, &reg, true),
        (false, None)
    );
    let mut r = read.clone();
    r["future_response"] = json!([23, 1]);
    assert_eq!(
        run("future-signal-in-readout", &plan, &r, &reg, true),
        (false, None)
    );
    assert_eq!(
        run("changed-bytes", &plan, &read, &reg, false),
        (false, None)
    );
    // An inadmissible original mode must not be legitimized by discarding it.
    let mut p = plan.clone();
    p["forecast"]["modes"][0]["offsets"][0][4] = json!([-2, 1]);
    assert_eq!(
        pu("bad-prior-timing", &p, &read, &reg)["status"],
        "hold_clock_mode_chronology"
    );
    fs::remove_dir_all(dir).unwrap();
}
