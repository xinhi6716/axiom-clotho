#[path = "fixtures/censored_mode_native.rs"]
mod setup;
use serde_json::json;
use setup::*;
#[test]
fn upper_bound_is_issued_from_true_saved_model_and_incomplete_rank_stays_unbounded() {
    let d = setup("censored-ridge");
    let result = cmd(&d, PRED, &ARGS, "forecast", true).unwrap();
    let c = read(&d, "cr");
    assert_eq!(result["upper_radius_cf"], c["upper_radius_cf"]);
    assert_eq!(result["lower_radius_diagnostic_cf"], json!([false, ["0"]]));
    assert_ne!(
        result["upper_radius_cf"],
        result["lower_radius_diagnostic_cf"]
    );
    let row = &result["rows"][0];
    assert_eq!(row["upper_issued"], true);
    for cell in row["modes"].as_array().unwrap() {
        assert_eq!(cell["upper_bands_a_cf"].as_array().unwrap().len(), 4);
        assert!(cell.get("lower_bands_a_cf").is_none());
    }
    let x = row["modes"][0]["curve_a"][0].as_f64().unwrap();
    let y = row["modes"][1]["curve_a"][0].as_f64().unwrap();
    assert!((x + 0.5).abs() < 1e-14 && (y - 0.5).abs() < 1e-14);
    // Original fit data were deleted before both calibrating and issuing.
    assert!(!d.join("fit").exists());
    let mut cc = read(&d, "cc");
    cc["rows"][0]["repeats"][0]["bounds_a"][0] = json!([null, [3, 1]]);
    write(&d, "cc", &cc);
    let cr = calibrate(&d, "unbounded-rank");
    write(&d, "cr", &cr);
    let h = cmd(&d, PRED, &ARGS, "abstain", true).unwrap();
    assert!(h["upper_radius_cf"].is_null());
    assert!(h["rows"]
        .as_array()
        .unwrap()
        .iter()
        .all(|z| z["upper_issued"] == false && z["modes"][0]["upper_bands_a_cf"].is_null()));
    cleanup(d);
}
#[test]
fn replays_censored_calibration_centers_and_rejects_label_or_owner_substitution() {
    let d = setup("censored-replay");
    let mut q = read(&d, "q");
    let mut cq = read(&d, "cq");
    let orig = cq.clone();
    cq["queries"][0]["rows"][0]["features"] = json!([2]);
    write(&d, "cq", &cq);
    assert!(cmd(&d, PRED, &ARGS, "bad-center", false).is_none());
    write(&d, "cq", &orig);
    let mut cc = read(&d, "cc");
    let mut p = read(&d, "cp");
    cc["rows"][0]["repeats"][0]["bounds_a"][0] = json!([null, null]);
    p["centers"][0]["predicted_a"][0] = json!(7);
    reseal(&d, &p, &mut cc);
    let cr = calibrate(&d, "bad-cal");
    write(&d, "cr", &cr);
    assert!(cmd(&d, PRED, &ARGS, "even-when-unbounded", false).is_none());
    q["queries"][0]["rows"][0]["curve_a"] = json!([999]);
    write(&d, "q", &q);
    assert!(cmd(&d, PRED, &ARGS, "no-label", false).is_none());
    cleanup(d);
}
