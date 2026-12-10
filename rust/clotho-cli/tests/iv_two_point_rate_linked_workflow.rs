use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command};
struct Work(PathBuf);
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn native_linked_route_issues_interior_optimizer_and_does_not_accept_future_label() {
    let w = Work(std::env::temp_dir().join(format!("clotho-linked-{}", std::process::id())));
    fs::create_dir(&w.0).unwrap();
    let (qpath, opath) = (w.0.join("q.json"), w.0.join("out.json"));
    let run = |q: &Value| {
        fs::write(&qpath, serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("issue-iv-two-point-rate-linked")
            .arg("--input")
            .arg(&qpath)
            .arg("--out")
            .arg(&opath)
            .output()
            .unwrap()
            .status
            .success()
    };
    let mut q = json!({"schema":"clotho.iv-two-point-rate-linked-query.v1","case_id":"workflow-1",
        "signal_unit":"V","issue_at_s":0,"target_at_s":1,"rate_cap":1,"curvature_cap":1,
        "calibration":[-0.125,0.125],"bounds_available_at_s":-2,"independent_bounds_qualified":true,
        "qualified_clock":true,"ordered_ties":true,
        "points":[{"event_at_s":-1,"available_at_s":-1,"reading":0,"error_affine":[0,5]},
                  {"event_at_s":0,"available_at_s":0,"reading":0,"error_affine":[0,2]}]});
    q["future_label"] = json!(8);
    assert!(!run(&q) && !opath.exists());
    q.as_object_mut().unwrap().remove("future_label");
    assert!(run(&q));
    let prior = fs::read(&opath).unwrap();
    let issued: Value = serde_json::from_slice(&prior).unwrap();
    assert_eq!(issued["status"], "issued");
    assert_eq!(
        issued["calibration_witnesses_cf"],
        json!([[false, ["0", "10010"]], [true, ["0", "10010"]]])
    );
    assert_eq!(
        issued["support_cf"],
        json!([[true, ["0", "1", "1000"]], [false, ["0", "1", "1000"]]])
    );
    assert_eq!(issued["endpoints_attained"], json!([false, false]));
    assert_eq!(issued["vertex_undercoverage"], true);
    assert!(!run(&q));
    assert_eq!(fs::read(&opath).unwrap(), prior);
    fs::remove_file(&opath).unwrap();
    q["bounds_available_at_s"] = json!(0.5);
    q["calibration"] = json!({"secret-opaque-bound":1});
    assert!(run(&q));
    let held = fs::read_to_string(&opath).unwrap();
    assert!(!held.contains("secret-opaque-bound"));
    let held: Value = serde_json::from_str(&held).unwrap();
    assert_eq!(held["status"], "bounds_not_available_at_issue");
    assert!(held["support_cf"].is_null() && held["calibration_witnesses_cf"].is_null());
}
