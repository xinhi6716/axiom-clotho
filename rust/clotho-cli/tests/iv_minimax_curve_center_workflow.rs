use serde_json::{json, Value};
use std::{fs, process::Command};
#[test]
fn nominal_and_true_three_support_center_are_noninterchangeable() {
    let p = std::env::temp_dir().join(format!(
        "clotho-minimax-curve-center-{}",
        std::process::id()
    ));
    fs::create_dir(&p).unwrap();
    let q0: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv-minimax-curve-center/query.json"
    ))
    .unwrap();
    let run = |q: &Value, out: &str| {
        fs::write(p.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&p)
            .args([
                "predict-iv-minimax-curve-center",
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
    assert!(run(&q0, "o"));
    let v = get("o");
    assert_eq!(v["status"], "issued");
    assert_eq!(
        v["result"]["center_cf"],
        json!([[false, ["11"]], [false, ["0", "1", "101"]]])
    );
    assert_eq!(v["result"]["nominal_mse_cf"], json!([false, ["1000"]]));
    let decode = |v: &Value| {
        v[1].as_array()
            .unwrap()
            .iter()
            .rev()
            .fold(f64::INFINITY, |x, t| {
                i64::from_str_radix(t.as_str().unwrap(), 2).unwrap() as f64 + 1. / x
            })
    };
    assert!((decode(&v["result"]["center_mse_cf"]) - 169. / 72.).abs() < 1e-14);
    assert_ne!(
        v["result"]["center_curve_cf"],
        v["result"]["nominal_curve_cf"]
    );
    assert!(!run(&q0, "o"));
    assert_eq!(get("o"), v);
    let mut q = q0.clone();
    q["qualified_ready_tick"] = json!(2);
    assert!(run(&q, "late"));
    assert_eq!(get("late")["status"], "hold_ineligible_chronology");
    q = q0.clone();
    q["same_path_qualified"] = json!(false);
    assert!(run(&q, "unqualified"));
    assert_eq!(get("unqualified")["status"], "hold_unqualified_family");
    q = q0.clone();
    q["nominal"] = json!([[5, 1], [3, 1]]);
    assert!(!run(&q, "outside"));
    assert!(!p.join("outside").exists());
    q = q0.clone();
    q["rows"][0]["held_current"] = json!([1, 1]);
    assert!(!run(&q, "label"));
    assert!(!p.join("label").exists());
    fs::remove_dir_all(&p).unwrap();
}
