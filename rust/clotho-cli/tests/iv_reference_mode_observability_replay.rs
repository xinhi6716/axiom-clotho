//! Synthetic, closed-form controls through the installed-user command. No device data.
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Run(PathBuf);
impl Run {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-refmode-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn invoke(&self, p: &Value) -> bool {
        fs::write(self.0.join("in.json"), serde_json::to_vec(p).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args([
                "predict-iv-two-mode-reference",
                "--input",
                "in.json",
                "--out",
                "out.json",
            ])
            .output()
            .unwrap()
            .status
            .success()
    }
    fn output(&self) -> Option<Value> {
        fs::read(self.0.join("out.json"))
            .ok()
            .map(|b| serde_json::from_slice(&b).unwrap())
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn eval(p: &Value) -> Value {
    let r = Run::new();
    assert!(r.invoke(p));
    r.output().unwrap()
}
fn packet() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/two-mode-reference/independent-monitors.json"
    ))
    .unwrap()
}
fn cf(mut a: i64, mut b: i64) -> Value {
    let neg = a < 0;
    a = a.abs();
    let mut t = vec![];
    while b != 0 {
        t.push(format!("{:b}", a / b));
        (a, b) = (b, a % b);
    }
    json!([neg, t])
}
fn bounds(v: &Value, lo: (i64, i64), hi: (i64, i64)) {
    assert_eq!(v["status"], "bounded_fixture_at_fifth");
    assert_eq!(
        v["fifth_fixture_bounds_cf"],
        json!([cf(lo.0, lo.1), cf(hi.0, hi.1)])
    );
}
fn same_tick(p: &mut Value) {
    p["clock"]["reference_ticks"] = json!([0, 0]);
    p["clock"]["attained_reference_s"] = json!([[0, 1], [0, 1]]);
}
fn modes(a: i64, b: i64, k: u32) -> (i64, i64) {
    (a + b * 3_i64.pow(k), 4_i64.pow(k))
}
fn band(v: (i64, i64)) -> Value {
    json!([[v.0, v.1], [v.0, v.1]])
}

#[test]
fn identical_entire_dut_histories_can_have_different_fixture_corrections() {
    for (a, b) in [(1, 1), (2, -8)] {
        // World W0: both modes in fixture; W1: fast mode in fixture, slow mode in latent.
        // Both device packets, not just their fifth levels, agree. Only blank truth changes.
        for k in 0..5 {
            let ((sum, d), (f, _), (z, _)) = (modes(a, b, k), modes(a, 0, k), modes(0, b, k));
            assert_eq!(sum, f + z);
            assert_eq!(d, 4_i64.pow(k));
        }
        for blank_slow in [b, 0] {
            let mut p = packet();
            p["reference_truth_bands"] =
                json!([band(modes(a, blank_slow, 0)), band(modes(a, blank_slow, 2))]);
            let r = eval(&p);
            let f = modes(a, blank_slow, 4);
            bounds(&r, f, f);
            // Subtract the correction AFTER the prediction. This is not a device forecast.
            let dut = modes(a, b, 4).0;
            assert_eq!(dut - f.0, if blank_slow == b { 0 } else { 81 * b });
            assert_eq!(r["reference_rank"], 2);
        }
    }
}

#[test]
fn all_equal_budget_time_pairs_against_same_hard_error_and_fixed_target() {
    // Input both zero-centered reference bands ±1. The output is symmetric and its
    // half-width is the sum of absolute dual weights. Earlier input levels add a
    // center shift only; this table is independent pre-data design information.
    let q = [
        (0, 1, 199, 256),
        (0, 2, 169, 256),
        (0, 3, 199, 256),
        (1, 2, 1, 1),
        (1, 3, 217, 256),
        (2, 3, 19, 16),
    ];
    for (i, j, n, d) in q {
        let mut p = packet();
        p["clock"]["reference_ticks"] = json!([i, j]);
        p["clock"]["attained_reference_s"] = json!([[i, 1], [j, 1]]);
        p["clock"]["received_reference_s"] = json!([[i, 1], [j, 1]]);
        p["reference_truth_bands"] = json!([[[-1, 1], [1, 1]], [[-1, 1], [1, 1]]]);
        let out = eval(&p);
        bounds(&out, (-n, d), (n, d));
        println!("same-monitor distinct ticks ({i},{j}): fifth fixture half-width = {n}/{d} × monitor error");
    }
}

#[test]
fn target_rank_is_not_full_state_rank_and_contradictions_are_not_unboundedness() {
    let mut p = packet();
    same_tick(&mut p);
    p["reference_truth_bands"] = json!([[[2, 1], [2, 1]], [[2, 1], [2, 1]]]);
    let u = eval(&p);
    assert_eq!(u["status"], "unbounded_fixture_at_fifth");
    assert_eq!(
        u["amplitude_null_direction_cf"],
        json!([cf(1, 1), cf(-1, 1)])
    );
    assert!(u["fifth_fixture_bounds_cf"].is_null());
    // The load sees only the first mode. The two early monitors both see it,
    // with a signed scale -2 for the second. Rank one is enough, even though
    // no experiment here identifies the other amplitude.
    p["transfer"]["monitor_loadings"] = json!([[[1, 1], [0, 1]], [[-2, 1], [0, 1]]]);
    p["transfer"]["fifth_loading"] = json!([[1, 1], [0, 1]]);
    p["reference_truth_bands"] = json!([[[1, 1], [4, 1]], [[-8, 1], [-4, 1]]]);
    let v = eval(&p);
    assert_eq!(v["reference_rank"], 1);
    bounds(&v, (2, 256), (4, 256));
    p["reference_truth_bands"][0] = json!([[0, 1], [1, 1]]);
    assert_eq!(eval(&p)["status"], "incompatible_reference_bands");
    p["transfer"]["monitor_loadings"] = json!([[[0, 1], [0, 1]], [[0, 1], [0, 1]]]);
    p["reference_truth_bands"] = json!([[[0, 1], [0, 1]], [[-1, 1], [1, 1]]]);
    assert_eq!(eval(&p)["status"], "unbounded_fixture_at_fifth");
    p["transfer"]["fifth_loading"] = json!([[0, 1], [0, 1]]);
    let v = eval(&p);
    assert_eq!(v["reference_rank"], 0);
    bounds(&v, (0, 1), (0, 1));
    p["reference_truth_bands"][0] = json!([[1, 1], [1, 1]]);
    assert_eq!(eval(&p)["status"], "incompatible_reference_bands");
}

#[test]
fn wrong_control_transfer_can_manufacture_history_from_no_device_signal() {
    let mut p = packet();
    // Physical monitor has [1,0], not [1,1]; the actual DUT is pure two-mode fixture.
    p["reference_truth_bands"] = json!([band(modes(1, 0, 0)), band(modes(1, 0, 2))]);
    // *Deliberately false* [1,1] loading attestation would generate 1/256 and fake
    // a residual of 81/256 at the DUT. A plausible smooth blank is not qualification.
    bounds(&eval(&p), (1, 256), (1, 256));
    p["qualifications"]["independently_calibrated_modes_and_loadings"] = json!(false);
    assert_eq!(eval(&p)["status"], "hold_unqualified_reference_transfer");
    p["qualifications"]["independently_calibrated_modes_and_loadings"] = json!(true);
    p["transfer"]["monitor_loadings"] = json!([[[1, 1], [0, 1]], [[1, 1], [0, 1]]]);
    assert_eq!(eval(&p)["status"], "unbounded_fixture_at_fifth");
}

#[test]
fn refuse_held_values_bad_fractions_duplicate_event_and_late_control() {
    for (fld, val) in [
        ("as_of_s", json!([4, 1])),
        ("calibration_frozen_s", json!([0, 1])),
        ("received_reference_s", json!([[0, 1], [7, 2]])),
        ("attained_reference_s", json!([[0, 1], [3, 1]])),
        ("reference_ticks", json!([0, 4])),
    ] {
        let mut p = packet();
        p["clock"][fld] = val;
        p["reference_truth_bands"] = json!("unopened");
        let r = eval(&p);
        assert_eq!(r["status"], "hold_misaligned_or_out_of_time");
        assert!(r["fifth_fixture_bounds_cf"].is_null());
    }
    let mut p = packet();
    p["read_ids"] = json!(["replayed", "replayed"]);
    assert_eq!(eval(&p)["status"], "hold_repeated_acquisition_identity");
    for i in 0..4 {
        let mut p = packet();
        match i {
            0 => p["observed_fifth"] = json!([41, 128]),
            1 => p["transfer"]["rates_per_tick"][1] = json!([1, 4]),
            2 => p["reference_truth_bands"][0] = json!([[2, 1], [1, 1]]),
            _ => p["transfer"]["fifth_loading"][0] = json!([1, 0]),
        };
        let r = Run::new();
        assert!(!r.invoke(&p));
        assert!(r.output().is_none());
    }
    let r = Run::new();
    let p = packet();
    assert!(r.invoke(&p));
    let out = r.output();
    assert!(!r.invoke(&p));
    assert_eq!(r.output(), out);
}
