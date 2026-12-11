use serde_json::{json, Value};
use std::{fs, process::Command};

#[test]
fn same_clock_cancels_phase_but_not_future_differential_curvature() {
    let d = std::env::temp_dir().join(format!("clotho-paired-horizon-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let mut q: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-paired-current-horizon/query.json"
    ))
    .unwrap();
    let run = |q: &Value, id: &str| {
        let i = d.join(format!("{id}.json"));
        let o = d.join(format!("{id}-out.json"));
        fs::write(&i, serde_json::to_vec(q).unwrap()).unwrap();
        let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("predict-iv-paired-current-horizon")
            .arg("--input")
            .arg(i)
            .arg("--out")
            .arg(&o)
            .output()
            .unwrap();
        assert!(
            r.status.success(),
            "{:?}",
            String::from_utf8_lossy(&r.stderr)
        );
        serde_json::from_slice::<Value>(&fs::read(o).unwrap()).unwrap()
    };
    let o = run(&q, "future");
    assert_eq!(o["contrast_cf"], json!([[true, ["10"]], [false, ["110"]]]));
    assert_eq!(
        o["local_clock_and_current_contrast_cf"],
        json!([[false, ["1"]], [false, ["11"]]])
    );
    assert_eq!(o["decision"], "indeterminate");
    assert_eq!(
        o["endpoint_witnesses"][0]["drift_second_derivative_cf"],
        json!([true, ["0", "100"]])
    );
    q["curvature_abs"] = json!([1, 16]);
    let o = run(&q, "tight");
    assert_eq!(
        o["contrast_cf"],
        json!([[false, ["0", "100"]], [false, ["11", "1", "11"]]])
    );
    assert_eq!(o["decision"], "above");
    q["threshold"] = json!([1, 4]);
    assert_eq!(run(&q, "strict")["decision"], "indeterminate");
    q["valid_repeat_ticks"] = json!([-3, 3]);
    assert_eq!(
        run(&q, "late")["status"],
        "hold_nonprospective_or_outside_valid_horizon"
    );
    q["differential_drift_curvature_through_target_qualified"] = false.into();
    assert!(run(&q, "no-extrapolation")["contrast_cf"].is_null());
    fs::remove_dir_all(d).unwrap();
}
