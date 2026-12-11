use serde_json::{json, Value};
use std::{fs, process::Command};
#[test]
fn prospective_qualification_observability_and_no_clobber() {
    let dir = std::env::temp_dir().join(format!(
        "clotho-accel-reference-order-{}",
        std::process::id()
    ));
    fs::create_dir(&dir).unwrap();
    let orig: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv-accel-reference-order/query.json"
    ))
    .unwrap();
    let run = |q: &Value, out: &str| {
        fs::write(dir.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&dir)
            .args([
                "plan-iv-accel-reference-order",
                "--input",
                "q",
                "--out",
                out,
            ])
            .output()
            .unwrap()
            .status
            .success()
    };
    let get =
        |out: &str| serde_json::from_slice::<Value>(&fs::read(dir.join(out)).unwrap()).unwrap();
    assert!(run(&orig, "out"));
    let z = get("out");
    assert_eq!(z["status"], "planned");
    assert_eq!(z["minimizers"], json!(["ABA", "BAB"]));
    assert_eq!(
        z["constant_curvature_only_minimizers"],
        json!(["ABB", "BAA"])
    );
    assert_eq!(z["orders"].as_array().unwrap().len(), 6);
    assert!(!run(&orig, "out"));
    assert_eq!(z, get("out"));
    let mut q = orig.clone();
    q["reachable_ticks"] = json!([[0, 1, 3, 4], [0, 1, 2, 3]]);
    q["valid_through_tick"] = json!(4);
    assert!(run(&q, "joint"));
    assert_eq!(get("joint")["minimizers"], json!(["ABB", "BAA"]));
    for (key, val, status) in [
        (
            "finite_joint_timing_support_qualified",
            json!(false),
            "hold_unqualified_design",
        ),
        (
            "matched_path_and_acceleration_qualified",
            json!(false),
            "hold_unqualified_design",
        ),
        (
            "independent_symmetric_errors_qualified",
            json!(false),
            "hold_unqualified_design",
        ),
        (
            "qualification_ready_tick",
            json!(0),
            "hold_clock_or_validity",
        ),
        ("valid_through_tick", json!(2), "hold_clock_or_validity"),
        ("design_tick", json!(0), "hold_clock_or_validity"),
        (
            "acceleration_bound",
            Value::Null,
            "hold_missing_acceleration_bound",
        ),
    ] {
        let mut q = orig.clone();
        q[key] = val;
        assert!(run(&q, key));
        let v = get(key);
        assert_eq!(v["status"], status);
        assert!(v["orders"].is_null());
    }
    for (key, val) in [
        ("target_report", json!(0)),
        ("anchor_reports", json!([1, 1, 1])),
        ("event_windows", json!([])),
        ("reachable_ticks", json!([[0, 1, 1, 3]])),
        ("acceleration_bound", json!([-1, 1])),
    ] {
        let mut q = orig.clone();
        q[key] = val;
        assert!(!run(&q, "bad"));
        assert!(!dir.join("bad").exists());
    }
    fs::remove_dir_all(dir).unwrap();
}
