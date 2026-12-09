#[path = "support/iv_conditional_chord_fixture.rs"]
mod fixture;
use fixture::{issue, ok, query, read, Temp};
use serde_json::json;

#[test]
fn forecast_has_an_attained_fixture_extremum_inside_the_calibration_interval() {
    let tmp = Temp::new();
    ok(issue(&tmp.0, &query(), "issued"));
    let out = read(&tmp.0,"issued");
    let r = &out["result"];
    assert_eq!(r["status"],"predicted");
    assert_eq!(out["query"]["config"]["query_current_a"],1.5);
    let lo = r["upper_v"][0].as_f64().unwrap();
    let hi = r["upper_v"][1].as_f64().unwrap();
    assert_eq!(lo.to_bits()+1,hi.to_bits());
    assert!(lo <= 209.0/24.0 && 209.0/24.0 <= hi);
    let kmax = &r["extremizing_k"][1];
    assert!(kmax[0].as_f64().unwrap() <= 5.0/108.0);
    assert!(kmax[1].as_f64().unwrap() >= 5.0/108.0);
    assert!(lo > 69.0/8.0,"checking only the fitted polygon vertices misses this support");
}

#[test]
fn issue_never_fits_to_a_delayed_voltage_short_or_target_side_control() {
    let tmp = Temp::new();
    let mut original = query();
    original["config"]["held_voltage_v"] = json!(8.0);
    assert!(!issue(&tmp.0,&original,"hidden").status.success()&&!tmp.0.join("hidden").exists());
    let mut holdout = query();
    holdout["config"]["training_controls"][0]["kind"] = json!("metal_short");
    assert!(!issue(&tmp.0,&holdout,"short").status.success()&&!tmp.0.join("short").exists());
    let mut wrong_side = query();
    wrong_side["config"]["training_controls"][0]["side"] = json!(2.0);
    let result = issue(&tmp.0,&wrong_side,"wrong_side");
    if result.status.success() {
        assert_eq!(read(&tmp.0,"wrong_side")["result"]["status"],"hold");
    } else {
        assert!(!tmp.0.join("wrong_side").exists());
    }
    let mut q = query();
    q["config"]["common_setup_qualified"] = json!(false);
    ok(issue(&tmp.0,&q,"unqualified"));
    assert_eq!(read(&tmp.0,"unqualified")["result"]["status"],"hold");
    assert!(read(&tmp.0,"unqualified")["result"]["upper_v"].is_null());
}

#[test]
fn incompatible_prefix_is_not_reported_as_a_held_voltage_rejection() {
    let tmp = Temp::new();
    let mut q = query();
    q["config"]["prefix_iv"][1] = json!(100.0);
    ok(issue(&tmp.0,&q,"bad_prefix"));
    let r=read(&tmp.0,"bad_prefix");
    assert_eq!(r["result"]["status"],"prefix_incompatible");
    assert!(r["result"]["upper_v"].is_null());
}
