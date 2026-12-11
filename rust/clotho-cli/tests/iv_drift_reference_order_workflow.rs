use serde_json::{json, Value};
use std::{fs, process::Command};
#[test]
fn planned_order_uses_achieved_clock_box_not_nominal_point() {
    let p = std::env::temp_dir().join(format!("clotho-reference-order-{}", std::process::id()));
    fs::create_dir(&p).unwrap();
    let q0: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv-drift-reference-order/query.json"
    ))
    .unwrap();
    let run = |q: &Value, out: &str| {
        fs::write(p.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&p)
            .args([
                "plan-iv-drift-reference-order",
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
        |path: &str| serde_json::from_slice::<Value>(&fs::read(p.join(path)).unwrap()).unwrap();
    let cf = |v: &Value| {
        let x = v[1].as_array().unwrap().iter().rev().fold(0., |r, t| {
            let n = i64::from_str_radix(t.as_str().unwrap(), 2).unwrap() as f64;
            n + if r == 0. { 0. } else { 1. / r }
        });
        if v[0].as_bool().unwrap() {
            -x
        } else {
            x
        }
    };
    assert!(run(&q0, "out"));
    let v = get("out");
    assert_eq!(v["status"], "planned");
    assert_eq!(v["recommended_order"], "ABA");
    assert_eq!(v["orders"].as_array().unwrap().len(), 6);
    let a = &v["orders"][0];
    assert_eq!(a["order"], "ABA");
    assert_eq!(cf(&a["worst_radius_cf"]), 21. / 8.);
    assert_eq!(cf(&a["worst_check_radius_cf"]), 29. / 8.);
    assert_eq!(cf(&a["nominal_radius_cf"]), 5. / 2.);
    assert_eq!(cf(&a["worst_ticks_cf"][1]), 3. / 4.);
    let w: Vec<_> = a["worst_weights_cf"]
        .as_array()
        .unwrap()
        .iter()
        .map(cf)
        .collect();
    assert_eq!(w, vec![-13. / 16., 1. / 2., 21. / 16.]);
    assert!(!run(&q0, "out"));
    assert_eq!(get("out"), v);
    let mut q = q0.clone();
    q["qualification_ready_tick"] = json!(0);
    assert!(run(&q, "late"));
    assert_eq!(get("late")["status"], "hold_clock_or_validity");
    q = q0.clone();
    q["matched_path_and_affine_time_qualified"] = json!(false);
    assert!(run(&q, "unqualified"));
    assert_eq!(get("unqualified")["status"], "hold_unqualified_design");
    q = q0.clone();
    q["event_windows"][1][1] = json!([2, 1]);
    assert!(!run(&q, "overlap"));
    assert!(!p.join("overlap").exists());
    q = q0.clone();
    q["target_report"] = json!([1, 1]);
    assert!(!run(&q, "leak"));
    assert!(!p.join("leak").exists());
    fs::remove_dir_all(&p).unwrap();
}
