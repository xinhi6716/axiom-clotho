use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
fn run(input: &Path, out: &Path) -> bool {
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("plan-iv-shared-origin-clock-bundle")
        .arg("--input")
        .arg(input)
        .arg("--out")
        .arg(out)
        .output()
        .unwrap()
        .status
        .success()
}
#[test]
fn shared_origin_and_not_two_independent_errors() {
    let dir = std::env::temp_dir().join(format!("clotho-bundle-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let input = dir.join("query");
    let out = dir.join("joint");
    let mut v: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv_shared_origin_clock_bundle/example.json"
    ))
    .unwrap();
    fs::write(&input, serde_json::to_vec(&v).unwrap()).unwrap();
    assert!(run(&input, &out));
    let saved = fs::read(&out).unwrap();
    let a: Value = serde_json::from_slice(&saved).unwrap();
    let r = &a["result"];
    assert_eq!(r["selected_bundle_id"], "simultaneous");
    assert_eq!(
        r["bundles"][0]["joint_diameter_a_cf"],
        json!([false, ["0"]])
    );
    assert_eq!(
        r["bundles"][0]["marginal_rectangle_diameter_a_cf"],
        json!([false, ["1010"]])
    );
    assert_eq!(r["bundles"][0]["marginal_only_aliased_world_pairs"], 1);
    assert!(!run(&input, &out));
    assert_eq!(fs::read(&out).unwrap(), saved);
    v["worlds"][1]["reference_ticks"][2] = json!([8, 1]);
    fs::write(&input, serde_json::to_vec(&v).unwrap()).unwrap();
    let out = dir.join("touch");
    assert!(run(&input, &out));
    let a: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(a["status"], "no_strict_worst_case_improvement");
    assert_eq!(
        a["result"]["bundles"][0]["witness"]["common_lag_reports_cf"],
        json!([[false, ["11"]], [false, ["111"]]])
    );
    v["future_labels"] = json!([0, 9]);
    fs::write(&input, serde_json::to_vec(&v).unwrap()).unwrap();
    let out = dir.join("forbidden");
    assert!(!run(&input, &out));
    assert!(!out.exists());
    fs::remove_dir_all(dir).unwrap();
}
