use serde_json::{json, Value};
use std::{fs, process::Command};
#[test]
fn signed_terminal_work_preserves_one_shared_parameter_realization() {
    let p = std::env::temp_dir().join(format!("clotho-terminal-work-{}", std::process::id()));
    fs::create_dir(&p).unwrap();
    let q0: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv-terminal-work/query.json"
    ))
    .unwrap();
    let run = |q: &Value, out: &str| {
        fs::write(p.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&p)
            .args(["predict-iv-terminal-work", "--input", "q", "--out", out])
            .output()
            .unwrap()
            .status
            .success()
    };
    let get =
        |path: &str| serde_json::from_slice::<Value>(&fs::read(p.join(path)).unwrap()).unwrap();
    let cf = |v: &Value| {
        let x = v[1]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .fold(f64::INFINITY, |z, t| {
                i64::from_str_radix(t.as_str().unwrap(), 2).unwrap() as f64 + 1. / z
            });
        if v[0].as_bool().unwrap() {
            -x
        } else {
            x
        }
    };
    assert!(run(&q0, "o"));
    let v = get("o");
    assert_eq!(v["status"], "issued");
    let r = &v["result"];
    let endpoints = r["work_j_cf"].as_array().unwrap();
    assert_eq!(endpoints[0], endpoints[1]);
    let expected = 419. / 120.;
    assert!((cf(&endpoints[0]) - expected).abs() < 1e-14);
    assert!(cf(&r["independent_knots_work_j_cf"][0]) < expected);
    assert!(cf(&r["independent_knots_work_j_cf"][1]) > expected);
    for w in r["witnesses"].as_array().unwrap() {
        let val: f64 = r["coefficients_j_per_signal_cf"]
            .as_array()
            .unwrap()
            .iter()
            .zip(w["currents_cf"].as_array().unwrap())
            .map(|(a, b)| cf(a) * cf(b))
            .sum();
        assert!((val - expected).abs() < 1e-14);
    }
    assert!(!run(&q0, "o"));
    assert_eq!(get("o"), v);
    let mut q = q0.clone();
    q["linear_segments_and_achieved_schedule_qualified"] = json!(false);
    assert!(run(&q, "unqualified"));
    assert_eq!(
        get("unqualified")["status"],
        "hold_unqualified_family_or_schedule"
    );
    q = q0.clone();
    q["support_ready_tick"] = json!(2);
    assert!(run(&q, "late"));
    assert_eq!(get("late")["status"], "hold_ineligible_chronology");
    q = q0.clone();
    q["rows"][1]["tick"] = json!(3);
    assert!(!run(&q, "tied"));
    assert!(!p.join("tied").exists());
    q = q0.clone();
    q["rows"][3]["held_current"] = json!(1);
    assert!(!run(&q, "label"));
    assert!(!p.join("label").exists());
    fs::remove_dir_all(&p).unwrap();
}
