use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command};
struct Work(PathBuf);
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn actual_linked_residual_route_keeps_gate_and_never_overwrites() {
    let w = Work(std::env::temp_dir().join(format!(
        "clotho-affine-residual-test-{}",
        std::process::id()
    )));
    fs::create_dir(&w.0).unwrap();
    let (qpath, opath) = (w.0.join("query.json"), w.0.join("issued.json"));
    let run = |q: &Value| {
        fs::write(&qpath, serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("issue-iv-two-point-rate-linked-residual")
            .arg("--input")
            .arg(&qpath)
            .arg("--out")
            .arg(&opath)
            .output()
            .unwrap()
            .status
            .success()
    };
    let mut q = json!({"schema":"clotho.iv-two-point-rate-linked-residual-query.v1","case_id":"affine-residual-23",
        "signal_unit":"A","issue_at_s":0,"target_at_s":1,"rate_cap":1,"curvature_cap":1,
        "calibration":[-0.125,0.125],"bounds_available_at_s":-2,"independent_bounds_qualified":true,
        "qualified_clock":true,"ordered_ties":true,
        "points":[{"event_at_s":-1,"available_at_s":-1,"reading":0,"error_affine":[0,3],"residual":[-0.0625,0.0625]},
                  {"event_at_s":0,"available_at_s":0,"reading":0,"error_affine":[0,1],"residual":[-0.0625,0.0625]}]});
    for arr in [json!([0.5, -0.25]), json!([0]), json!({"oops":1})] {
        let mut bad = q.clone();
        bad["points"][0]["residual"] = arr;
        assert!(!run(&bad) && !opath.exists());
    }
    let mut bad = q.clone();
    bad["points"][0]["target_error"] = json!(0);
    assert!(!run(&bad) && !opath.exists());
    assert!(run(&q));
    let raw = fs::read(&opath).unwrap();
    let p: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(p["status"], "issued");
    assert_eq!(p["support_cf"], json!([[true, ["1"]], [false, ["1"]]]));
    assert_eq!(p["endpoints_attained"], json!([false, false]));
    assert_eq!(
        p["calibration_witnesses_cf"],
        json!([[false, ["0", "10000"]], [true, ["0", "10000"]]])
    );
    assert_eq!(p["vertex_undercoverage"], true);
    assert_eq!(p["cartesian_endpoints_attained"], json!([true, true]));
    assert!(!run(&q) && fs::read(&opath).unwrap() == raw);
    fs::remove_file(&opath).unwrap();
    let mut missing = q.clone();
    missing["points"][0]
        .as_object_mut()
        .unwrap()
        .remove("residual");
    assert!(run(&missing));
    let held: Value = serde_json::from_slice(&fs::read(&opath).unwrap()).unwrap();
    assert_eq!(held["status"], "missing_point_residual");
    assert!(held["support_cf"].is_null() && held["cartesian_hull_cf"].is_null());
    fs::remove_file(&opath).unwrap();
    q["points"][1]["available_at_s"] = json!(1);
    q["points"][0]["residual"] = json!({"opaque":"private-absent"});
    assert!(run(&q));
    let txt = fs::read_to_string(&opath).unwrap();
    assert!(!txt.contains("private-absent"));
    let held: Value = serde_json::from_str(&txt).unwrap();
    assert_eq!(held["status"], "point_not_available_at_issue");
    assert!(held["optimizing_prefixes_cf"].is_null());
}
