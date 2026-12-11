use serde_json::{json, Value};
use std::{fs, process::Command};

#[test]
fn equal_cost_order_respects_attained_clock_support() {
    let d = std::env::temp_dir().join(format!("clotho-clockorder-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let mut q: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-clockbox-reference-order/query.json"
    ))
    .unwrap();
    let invoke = |q: &Value, id: &str| {
        let i = d.join(format!("{id}.json"));
        let o = d.join(format!("{id}-out.json"));
        fs::write(&i, serde_json::to_vec(q).unwrap()).unwrap();
        let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("plan-iv-clockbox-reference-order")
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
    let a = invoke(&q, "finite-resolution");
    assert_eq!(a["status"], "hold_unbounded_drift_for_every_order");
    assert_eq!(
        a["candidates"][0]["targets"][0]["drift_sensitivity_range_ticks_cf"],
        json!([[true, ["0", "11000"]], [false, ["0", "11000"]]])
    );
    q["slope_per_tick"] = json!([[-2, 1], [2, 1]]);
    q["slope_interval_qualified"] = json!(true);
    let b = invoke(&q, "slope");
    assert_eq!(b["optimal_ids"], json!(["anchors-first"]));
    assert_eq!(b["minimax_loss_cf"], json!([false, ["0", "11"]]));
    q["clock_offsets"][3] = json!([[0, 1], [1, 1]]);
    assert_eq!(
        invoke(&q, "overlap")["status"],
        "hold_late_or_unknown_schedule_certificate"
    );
    fs::remove_dir_all(d).unwrap();
}
