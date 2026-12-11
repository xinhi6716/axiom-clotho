#[path = "fixtures/paired_mode_native.rs"]
mod f;
use f::*;
use serde_json::json;
#[test]
fn same_protected_physical_owner_row_free_mode_specific_predictions() {
    let (d, mut q) = setup("prediction");
    let r = cmd(&d, PRED, &ARGS, "issue", true).unwrap();
    assert_eq!(r["rows"].as_array().unwrap().len(), 3);
    let z = &r["rows"][0];
    assert_eq!(z["joint_issued"], true);
    assert_eq!(z["bonferroni_issued"], false);
    assert_eq!(z["separate_issued"], true);
    let gentle = &z["modes"][0];
    let fast = &z["modes"][1];
    assert_ne!(gentle["curve_a"], fast["curve_a"]);
    for (row, target) in [(gentle, [-0.5, 0.5, -1., 1.]), (fast, [0.5, -0.5, 1., -1.])] {
        for (y, t) in row["curve_a"].as_array().unwrap().iter().zip(target) {
            assert!((y.as_f64().unwrap() - t).abs() < 1e-14);
        }
    }
    assert_eq!(gentle["joint"]["order_rank"], 9);
    assert_eq!(fast["joint"]["radius_cf"], json!([false, ["1001"]]));
    let original = std::fs::read(d.join("issue")).unwrap();
    cmd(&d, PRED, &ARGS, "issue", false);
    assert_eq!(original, std::fs::read(d.join("issue")).unwrap());
    q["queries"][1]["rows"].as_array_mut().unwrap().pop();
    write(&d, "q", &q);
    let s = cmd(&d, PRED, &ARGS, "sparse", true).unwrap();
    assert_eq!(s["rows"][2]["status"], "hold_missing_registered_mode_query");
    assert!(s["rows"][2]["modes"][0]["curve_a"].is_null());
    assert_eq!(s["rows"][0]["joint_issued"], true);
    q["queries"][0]["rows"][0]["features_ready_tick"] = json!(30);
    write(&d, "q", &q);
    assert_eq!(
        cmd(&d, PRED, &ARGS, "late", true).unwrap()["rows"][0]["status"],
        "hold_nonprospective_or_incomplete_inputs"
    );
    q["queries"][0]["rows"][0]["current_a"] = json!(2);
    write(&d, "q", &q);
    assert!(cmd(&d, PRED, &ARGS, "label", false).is_none());
    cleanup(d)
}
#[test]
fn no_owner_drop_fabricated_calibration_center_or_edited_result() {
    let (d, q) = setup("guards");
    let mut drop = q.clone();
    drop["owners"].as_array_mut().unwrap().pop();
    write(&d, "q", &drop);
    assert!(cmd(&d, PRED, &ARGS, "drop", false).is_none());
    let mut alias = q.clone();
    alias["owners"][0] = json!("cal1");
    write(&d, "q", &alias);
    assert!(cmd(&d, PRED, &ARGS, "alias", false).is_none());
    write(&d, "q", &q);
    let cq = read(&d, "cq");
    let mut wrong = cq.clone();
    wrong["queries"][0]["rows"][0]["features"][0] = json!(1);
    write(&d, "cq", &wrong);
    assert!(cmd(&d, PRED, &ARGS, "different", false).is_none());
    write(&d, "cq", &cq);
    let mut b = std::fs::read(d.join("calout")).unwrap();
    b.push(b' ');
    std::fs::write(d.join("calout"), b).unwrap();
    assert!(cmd(&d, PRED, &ARGS, "edited", false).is_none());
    cleanup(d)
}
