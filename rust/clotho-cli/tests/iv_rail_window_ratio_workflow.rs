use serde_json::{json, Value};
use std::{fs, process::Command};
fn run(q: &Value, out: &str, d: &std::path::Path) -> bool {
    fs::write(d.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .current_dir(d)
        .args(["predict-iv-rail-window-ratio", "--input", "q", "--out", out])
        .output()
        .unwrap()
        .status
        .success()
}
fn source() -> Value {
    serde_json::from_slice(include_bytes!(
        "../../../examples/iv-rail-window-ratio/query.json"
    ))
    .unwrap()
}
fn read(d: &std::path::Path, f: &str) -> Value {
    serde_json::from_slice(&fs::read(d.join(f)).unwrap()).unwrap()
}
fn row(b: i64, g: i64, z: i64) -> Value {
    json!({"base":[b,1],"gain_loading":[g,1],"zero_loading":[z,1],"scale":[1,1]})
}
fn band(a: i64, b: i64) -> Value {
    json!([[a, 1], [b, 1]])
}
fn cf(n: i64) -> Value {
    json!([n < 0, [format!("{:b}", n.abs())]])
}
fn dir(s: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "clotho-rail-window-ratio-{}-{}",
        s,
        std::process::id()
    ));
    fs::create_dir(&p).unwrap();
    p
}
#[test]
fn interior_two_line_intersection_not_any_prior_vertex_is_unique_upper_witness() {
    let d = dir("interior");
    let q = source();
    assert!(run(&q, "a", &d));
    let x = read(&d, "a");
    assert_eq!(x["status"], "issued");
    assert_eq!(x["result"]["ratio_cf"], json!([cf(-2), cf(0)]));
    assert_eq!(x["result"]["denominator_cf"], json!([cf(1), cf(1)]));
    let w = &x["result"]["witnesses"][1];
    assert_eq!(w["parameters_cf"], json!([cf(2), cf(0)]));
    assert_eq!(w["means_cf"], json!([cf(0), cf(1)]));
    assert_eq!(
        w["curve_cf"],
        json!([cf(0), cf(0), cf(0), cf(0), cf(1), cf(-1)])
    );
    assert!(!run(&q, "a", &d));
    assert_eq!(read(&d, "a"), x);
    fs::remove_dir_all(d).unwrap();
}
#[test]
fn denominator_can_touch_zero_only_at_an_interior_break_intersection() {
    let d = dir("zero");
    let mut q = source();
    q["curve"]["rows"] = json!([
        row(-1, 1, 0),
        row(3, -1, 0),
        row(1, 0, 1),
        row(1, 0, -1),
        row(1, 0, 0),
        row(0, 0, 0)
    ]);
    q["windows"] = json!([[4, 4], [0, 3]]);
    for i in 0..4 {
        q["rails"][i] = band(0, 10);
    }
    assert!(run(&q, "a", &d));
    let x = read(&d, "a");
    assert_eq!(x["status"], "hold_denominator_not_strictly_positive");
    assert!(x["result"].is_null());
    assert_eq!(x["diagnostic"]["denominator_cf"], json!([cf(0), cf(2)]));
    assert_eq!(
        x["diagnostic"]["minimum_witness"]["parameters_cf"],
        json!([cf(2), cf(0)])
    );
    assert_eq!(
        x["diagnostic"]["minimum_witness"]["means_cf"],
        json!([cf(1), cf(0)])
    );
    fs::remove_dir_all(d).unwrap();
}
#[test]
fn a_non_window_rail_can_restrict_or_preclude_both_windows() {
    let d = dir("rail");
    let mut q = source();
    q["curve"]["radius"] = json!([0, 1]);
    q["windows"] = json!([[0, 0], [1, 1]]);
    q["curve"]["rows"] = json!([
        row(0, -1, 0),
        row(0, 1, 0),
        row(0, 1, 0),
        row(0, 1, 0),
        row(0, 1, 0),
        row(0, 1, 0)
    ]);
    for i in 0..6 {
        q["rails"][i] = band(-10, 10);
    }
    assert!(run(&q, "a", &d));
    let x = read(&d, "a");
    assert_eq!(x["result"]["ratio_cf"], json!([cf(-1), cf(-1)]));
    assert_eq!(
        x["result"]["independent_window_ratio_cf"],
        json!([cf(-3), [true, ["0", "11"]]])
    );
    q["rails"][3] = band(2, 2);
    assert!(run(&q, "b", &d));
    let x = read(&d, "b");
    assert_eq!(
        x["result"]["independent_window_ratio_cf"],
        json!([cf(-1), cf(-1)])
    );
    assert_eq!(x["result"]["denominator_cf"], json!([cf(2), cf(2)]));
    q["rails"][5] = band(3, 3);
    assert!(run(&q, "c", &d));
    let x = read(&d, "c");
    assert_eq!(x["status"], "hold_no_jointly_rail_feasible_curve");
    assert!(x["result"].is_null());
    assert!(x["diagnostic"].is_null());
    fs::remove_dir_all(d).unwrap();
}
#[test]
fn cannot_borrow_an_unqualified_box_mix_branches_or_reuse_held_labels() {
    let d = dir("guard");
    let q = source();
    let mut z = q.clone();
    z.as_object_mut()
        .unwrap()
        .remove("joint_residual_box_qualified");
    assert!(run(&z, "absent", &d));
    assert_eq!(
        read(&d, "absent")["status"],
        "hold_unqualified_or_late_rail_window"
    );
    z = q.clone();
    z["registered_tick"] = json!(2);
    assert!(run(&z, "late", &d));
    assert!(read(&d, "late")["result"].is_null());
    z = q.clone();
    z["curve"]["joint_path_qualified"] = json!(false);
    assert!(run(&z, "path", &d));
    assert_eq!(read(&d, "path")["status"], "hold_unqualified_transfer");
    for (name, value) in [
        ("overlap", json!([[0, 1], [1, 1]])),
        ("cross", json!([[3, 4], [1, 1]])),
        ("bad", json!([[1, 0], [4, 4]])),
    ] {
        z = q.clone();
        z["windows"] = value;
        assert!(!run(&z, name, &d));
        assert!(!d.join(name).exists());
    }
    z = q.clone();
    z["rails"][4] = band(2, 1);
    assert!(!run(&z, "unordered", &d));
    z = q.clone();
    z["rails"].as_array_mut().unwrap().pop();
    assert!(!run(&z, "short", &d));
    z = q;
    z["curve"]["rows"][3]["held_current"] = json!([1, 1]);
    assert!(!run(&z, "leak", &d));
    fs::remove_dir_all(d).unwrap();
}
#[test]
fn singleton_calibration_negative_mean_needs_different_denominator_corners() {
    let d = dir("negative");
    let mut q = source();
    q["curve"]["support"] = json!([[[2, 1], [0, 1]]]);
    q["windows"] = json!([[0, 0], [1, 1]]);
    q["curve"]["rows"][0] = row(-3, 0, 0);
    q["curve"]["rows"][1] = row(2, 0, 0);
    for i in 0..6 {
        q["rails"][i] = band(-10, 10);
    }
    assert!(run(&q, "a", &d));
    let x = read(&d, "a");
    assert_eq!(
        x["result"]["ratio_cf"],
        json!([cf(-4), [true, ["0", "1", "10"]]])
    );
    assert_eq!(
        x["result"]["witnesses"][0]["means_cf"],
        json!([cf(-4), cf(1)])
    );
    assert_eq!(
        x["result"]["witnesses"][1]["means_cf"],
        json!([cf(-2), cf(3)])
    );
    fs::remove_dir_all(d).unwrap();
}
