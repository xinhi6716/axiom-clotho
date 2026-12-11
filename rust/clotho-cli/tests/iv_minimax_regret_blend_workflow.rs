use serde_json::{json, Value};
use std::{fs, process::Command};
#[test]
fn registered_unseen_curve_blends_before_held_reveal() {
    let p = std::env::temp_dir().join(format!("clotho-regret-blend-{}", std::process::id()));
    fs::create_dir(&p).unwrap();
    let q0: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv-minimax-regret-blend/query.json"
    ))
    .unwrap();
    let run = |q: &Value, out: &str| {
        fs::write(p.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&p)
            .args([
                "predict-iv-minimax-regret-blend",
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
    assert_eq!(v["candidate_weight_cf"], json!([false, ["0", "10"]]));
    assert_eq!(v["worst_regret_cf"], json!([false, ["1"]]));
    assert_eq!(
        v["fixed_arm_worst_regrets_cf"],
        json!([[false, ["100"]], [false, ["100"]]])
    );
    assert_eq!(v["curve_cf"], json!(vec![json!([false, ["1"]]); 8]));
    assert!(!run(&q0, "o"));
    assert_eq!(get("o"), v);
    let mut q = q0.clone();
    q["independent_truth_ready_tick"] = json!(3);
    assert!(run(&q, "late"));
    assert_eq!(get("late")["status"], "hold_ineligible_chronology");
    assert!(get("late")["curve_cf"].is_null());
    q = q0.clone();
    q["same_route_and_inputs_qualified"] = json!(false);
    assert!(run(&q, "route"));
    assert_eq!(get("route")["status"], "hold_unqualified_support");
    q = q0.clone();
    q["rows"][0]["current_a"] = json!([1, 1]);
    assert!(!run(&q, "leak"));
    assert!(!p.join("leak").exists());
    fs::remove_dir_all(&p).unwrap();
}
