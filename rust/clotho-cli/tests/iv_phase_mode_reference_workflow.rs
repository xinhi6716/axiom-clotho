use serde_json::{json, Value};
use std::{fs, process::Command};

#[test]
fn discrete_phase_gap_chronology_and_registration() {
    let dir = std::env::temp_dir().join(format!(
        "clotho-phase-mode-reference-{}",
        std::process::id()
    ));
    fs::create_dir(&dir).unwrap();
    let initial: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-phase-mode-reference/query.json"
    ))
    .unwrap();
    let run = |q: &Value, label: &str| {
        let i = dir.join(format!("{label}.in"));
        let o = dir.join(format!("{label}.out"));
        fs::write(&i, serde_json::to_vec(q).unwrap()).unwrap();
        let v = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("predict-iv-phase-mode-reference")
            .arg("--input")
            .arg(i)
            .arg("--out")
            .arg(&o)
            .output()
            .unwrap();
        (
            v.status.success(),
            fs::read(o)
                .ok()
                .map(|v| serde_json::from_slice::<Value>(&v).unwrap()),
        )
    };
    let o = run(&initial, "gap").1.unwrap();
    assert_eq!(o["status"], "predicted");
    assert_eq!(o["result"]["threshold_attainable"], false);
    assert_eq!(o["result"]["decision"], "both_sides_threshold_in_gap");
    let z = json!([false, ["10111"]]);
    let o24 = json!([false, ["11000"]]);
    assert_eq!(o["result"]["support_union_cf"], json!([[z, z], [o24, o24]]));
    let mut q = initial.clone();
    q["modes"][0]["qualified_by_tick"] = 1.into();
    assert_eq!(
        run(&q, "late").1.unwrap()["status"],
        "hold_unqualified_clock_support"
    );
    let mut q = initial.clone();
    q["response_contract_ready_tick"] = 1.into();
    assert_eq!(
        run(&q, "late-response").1.unwrap()["status"],
        "hold_unqualified_additive_drift_or_slope_bound"
    );
    let mut q = initial.clone();
    q["modes"][0]["clock_id"] = "out-of-scope".into();
    assert_eq!(
        run(&q, "wrong-clock").1.unwrap()["status"],
        "hold_unqualified_clock_support"
    );
    let mut q = initial.clone();
    q["modes"][1]["exact_convex_cell_qualified"] = false.into();
    assert!(run(&q, "conditional").1.unwrap()["result"].is_null());
    let mut q = initial.clone();
    q["modes"][1]["offsets"][0][4] = json!([-1, 1]);
    assert_eq!(
        run(&q, "same-issue-time").1.unwrap()["status"],
        "hold_clock_mode_chronology"
    );
    let mut q = initial.clone();
    q["outcome_of_future_read"] = 70.into();
    assert_eq!(run(&q, "future-input"), (false, None));
    let bytes = fs::read(dir.join("gap.out")).unwrap();
    assert!(!run(&initial, "gap").0);
    assert_eq!(bytes, fs::read(dir.join("gap.out")).unwrap());
    fs::remove_dir_all(dir).unwrap();
}
