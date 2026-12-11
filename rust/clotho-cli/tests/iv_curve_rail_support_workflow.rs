use serde_json::{json, Value};
use std::{fs, process::Command};
#[test]
fn individually_permitted_rails_need_not_share_one_curve() {
    let d = std::env::temp_dir().join(format!("clotho-rails-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let src: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv-curve-rail-support/query.json"
    ))
    .unwrap();
    let run = |q: &Value, out: &str| {
        fs::write(d.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&d)
            .args([
                "predict-iv-curve-rail-support",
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
    let read = |p: &str| serde_json::from_slice::<Value>(&fs::read(d.join(p)).unwrap()).unwrap();
    assert!(run(&src, "r"));
    let v = read("r");
    assert_eq!(v["status"], "issued");
    assert_eq!(v["result"]["membership"], "none");
    assert_eq!(v["result"]["marginal_possible"], true);
    assert!(v["result"]["witness_curve_cf"].is_null());
    assert!(!run(&src, "r"));
    let mut q = src.clone();
    q["rails"][1] = json!([[1, 1], [7, 4]]);
    assert!(run(&q, "tie"));
    assert_eq!(read("tie")["result"]["membership"], "some");
    assert_eq!(
        read("tie")["result"]["feasible_support_cf"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    q["rails"][0] = json!([[1, 1], [2, 1]]);
    q["rails"][1] = q["rails"][0].clone();
    assert!(run(&q, "all"));
    assert_eq!(read("all")["result"]["membership"], "all");
    q["joint_residual_box_qualified"] = json!(false);
    assert!(run(&q, "hold"));
    assert!(read("hold")["result"].is_null());
    q["curve"]["rows"][0]["held_current"] = json!([1, 1]);
    assert!(!run(&q, "label"));
    fs::remove_dir_all(&d).unwrap();
}
