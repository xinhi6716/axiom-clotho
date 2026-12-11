use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
fn run(dir: &Path, name: &str, q: &Value) -> Value {
    let input = dir.join(format!("{name}.in"));
    let output = dir.join(format!("{name}.out"));
    fs::write(&input, serde_json::to_vec(q).unwrap()).unwrap();
    let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("predict-iv-spacetime-clock-box")
        .arg("--input")
        .arg(&input)
        .arg("--out")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    serde_json::from_slice(&fs::read(output).unwrap()).unwrap()
}
#[test]
fn nominal_cancellation_is_not_a_clock_contract() {
    let dir = std::env::temp_dir().join(format!("clotho-clock-box-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let q: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-spacetime-clock-box/query.json"
    ))
    .unwrap();
    let out = run(&dir, "qualified", &q);
    assert_eq!(out["status"], "predicted");
    assert_eq!(out["result"]["decision"], "undecided");
    assert_eq!(
        out["result"]["witnesses"][0]["clock"]["clock_offsets_cf"][0],
        json!([false, ["0", "100"]])
    );
    // One observed quarter tick changes the interpolation sensitivity, even
    // if the nominal labels make it exactly zero.
    let mut a = q.clone();
    a["slope_per_tick"] = Value::Null;
    let out = run(&dir, "unbounded", &a);
    assert_eq!(out["status"], "hold_unbounded_uncancelled_drift");
    assert!(out["result"]["witnesses"].is_null());
    a["reads"][0]["clock_offset_ticks"] = json!([[0, 1], [0, 1]]);
    let out = run(&dir, "phase", &a);
    assert_eq!(out["status"], "predicted");
    assert_eq!(
        out["result"]["support_cf"],
        json!([[false, ["10111"]], [false, ["10111"]]])
    );
    let gates = [
        "common_clock_phase_qualified",
        "cartesian_clock_offsets_qualified",
        "clock_offsets_independent_of_response_nuisances_qualified",
        "clock_contract_ready_tick",
    ];
    for (k, gate) in gates.iter().enumerate() {
        let mut a = q.clone();
        a.as_object_mut().unwrap().remove(*gate);
        let out = run(&dir, &format!("gate{k}"), &a);
        assert_eq!(out["status"], "hold_unqualified_clock_support");
        assert!(out["result"].is_null());
    }
    let mut a = q.clone();
    a["reads"][1]["clock_offset_ticks"] = json!([[0, 1], [1, 1]]);
    assert_eq!(
        run(&dir, "overlap", &a)["status"],
        "hold_clock_box_chronology"
    );
    let mut a = q.clone();
    a["target"]["clock_offset_ticks"] = json!([[-2, 1], [0, 1]]);
    assert_eq!(
        run(&dir, "preissue", &a)["status"],
        "hold_clock_box_chronology"
    );
    let mut a = q.clone();
    a["reads"][1]["received_tick"] = Value::Null;
    assert_eq!(
        run(&dir, "missing", &a)["status"],
        "hold_missing_clock_or_event_support"
    );
    let mut a = q.clone();
    a["reads"][0]["achieved"] = json!([1, 1]);
    assert_eq!(
        run(&dir, "level", &a)["status"],
        "hold_unmatched_achieved_level"
    );
    let input = dir.join("qualified.in");
    let output = dir.join("qualified.out");
    let old = fs::read(&output).unwrap();
    let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("predict-iv-spacetime-clock-box")
        .arg("--input")
        .arg(input)
        .arg("--out")
        .arg(&output)
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert_eq!(old, fs::read(output).unwrap());
    fs::remove_dir_all(dir).unwrap();
}
