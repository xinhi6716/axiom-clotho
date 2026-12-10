//! Validate strict prospective transport using the actual command/binary.
use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command};

struct Work(PathBuf);
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn strict_new_file_and_no_target_or_hidden_payload_on_disk() {
    let dir =
        Work(std::env::temp_dir().join(format!("clotho-rate-box-workflow-{}", std::process::id())));
    fs::create_dir(&dir.0).unwrap();
    let input = dir.0.join("in.json");
    let output = dir.0.join("out.json");
    let run = |q: &Value| {
        fs::write(&input, serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("issue-iv-two-point-rate-box")
            .arg("--input")
            .arg(&input)
            .arg("--out")
            .arg(&output)
            .output()
            .unwrap()
            .status
            .success()
    };
    let mut q = json!({"schema":"clotho.iv-two-point-rate-box-query.v1","case_id":"transport","signal_unit":"V",
        "issue_at_s":0,"target_at_s":1,"rate_cap":1,"curvature_cap":1,
        "bounds_available_at_s":-2,"independent_bounds_qualified":true,"qualified_clock":true,"ordered_ties":true,
        "points":[{"event_at_s":-1,"available_at_s":-1,"reading":0,"error":[-0.25,0.25]},
                  {"event_at_s":0,"available_at_s":0,"reading":0,"error":[-0.25,0.25]}]});
    q["held_target_voltage"] = json!(4);
    assert!(!run(&q) && !output.exists());
    q.as_object_mut().unwrap().remove("held_target_voltage");
    assert!(run(&q));
    let bytes = fs::read(&output).unwrap();
    let out: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(out["status"], "issued");
    assert_eq!(out["endpoints_attained"], json!([false, false]));
    assert_eq!(out["strict_common_prefix_gain"], false);
    assert_eq!(out["strict_common_prefix_set_gain"], true);
    assert!(!run(&q));
    assert_eq!(fs::read(&output).unwrap(), bytes);
    fs::remove_file(&output).unwrap();
    q["points"][0]["available_at_s"] = json!(0.125);
    q["points"][0]["error"] = json!({"opaque_marker":"late_payload"});
    q["points"][0]["reading"] = json!("late_payload");
    assert!(run(&q));
    let bytes = fs::read_to_string(&output).unwrap();
    assert!(!bytes.contains("late_payload"));
    let out: Value = serde_json::from_str(&bytes).unwrap();
    assert_eq!(out["status"], "point_not_available_at_issue");
    assert!(out["support_cf"].is_null() && out["optimizing_prefixes_cf"].is_null());
}
