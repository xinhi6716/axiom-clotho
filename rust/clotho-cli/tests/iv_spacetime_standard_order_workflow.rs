use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

fn invoke(dir: &Path, id: &str, q: &Value) -> (bool, Option<Value>) {
    let f = dir.join(format!("{id}-query.json"));
    let o = dir.join(format!("{id}-out.json"));
    fs::write(&f, serde_json::to_vec(q).unwrap()).unwrap();
    let s = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .args(["plan-iv-spacetime-standard-order", "--input"])
        .arg(f)
        .arg("--out")
        .arg(&o)
        .output()
        .unwrap();
    (
        s.status.success(),
        fs::read(&o)
            .ok()
            .map(|b| serde_json::from_slice(&b).unwrap()),
    )
}
fn temp(n: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("clotho-st-order-{}-{}", std::process::id(), n));
    fs::create_dir(&d).unwrap();
    d
}
fn sample() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/iv-spacetime-standard-order/query.json"
    ))
    .unwrap()
}
#[test]
fn exact_unbounded_geometry_and_reveal_refusal() {
    let d = temp("a");
    let mut q = sample();
    let (ok, out) = invoke(&d, "good", &q);
    assert!(ok);
    let o = out.unwrap();
    assert_eq!(o["status"], "planned");
    assert_eq!(o["optimal_ids"], json!(["anchors-first"]));
    assert_eq!(o["minimax_loss_cf"], json!([false, ["0", "100"]]));
    assert_eq!(
        o["candidates"][0]["targets"][0]["drift_sensitivity_ticks_cf"],
        json!([false, ["0"]])
    );
    assert!(o["candidates"][1]["max_loss_cf"].is_null());
    q["targets"] = json!([{"x":[1,1],"importance":[1,1]}]);
    let h = invoke(&d, "impossible", &q).1.unwrap();
    assert_eq!(h["status"], "hold_unbounded_drift_for_every_order");
    assert!(h["optimal_ids"].is_null());
    q["measured_currents"] = json!([0, 0, 0, 0]);
    let (ok, o) = invoke(&d, "no-labels", &q);
    assert!(!ok && o.is_none());
    fs::remove_dir_all(&d).unwrap();
}
#[test]
fn one_invalid_roster_member_is_not_silently_ignored_and_no_overwrite() {
    let d = temp("b");
    let q = sample();
    for (j, value) in [None, Some(Value::Null), Some(json!(false))]
        .into_iter()
        .enumerate()
    {
        let mut bad = q.clone();
        let key = "exact_acquisition_and_prediction_ticks_qualified";
        if let Some(v) = value {
            bad[key] = v;
        } else {
            bad.as_object_mut().unwrap().remove(key);
        }
        let o = invoke(&d, &format!("rounded-{j}"), &bad).1.unwrap();
        assert_eq!(o["status"], "hold_unqualified_actual_tick_precision");
        assert!(o["candidates"].is_null());
    }
    let mut s = q.clone();
    s["candidates"][1]["clock_id"] = Value::Null;
    assert_eq!(
        invoke(&d, "missing-clock", &s).1.unwrap()["status"],
        "hold_unqualified_path_clock_or_schedule"
    );
    let mut s = q.clone();
    s["candidates"][1]["supported_tick"] = json!(0);
    assert_eq!(
        invoke(&d, "late", &s).1.unwrap()["status"],
        "hold_late_or_unknown_schedule_certificate"
    );
    let mut s = q.clone();
    s["additive_affine_time_through_predict_qualified"] = json!(false);
    assert!(invoke(&d, "interaction", &s).1.unwrap()["candidates"].is_null());
    let mut s = q.clone();
    s["slope_per_tick"] = json!([[1, 1], [2, 1]]);
    assert!(invoke(&d, "slope-certificate", &s).1.unwrap()["candidates"].is_null());
    s["slope_interval_qualified"] = json!(true);
    let out = invoke(&d, "bounded", &s).1.unwrap();
    assert_eq!(out["status"], "planned");
    assert!(!out["candidates"][1]["targets"][0]["center_correction_cf"].is_null());
    let bytes = fs::read(d.join("bounded-out.json")).unwrap();
    assert!(!invoke(&d, "bounded", &q).0);
    assert_eq!(fs::read(d.join("bounded-out.json")).unwrap(), bytes);
    fs::remove_dir_all(&d).unwrap();
}
