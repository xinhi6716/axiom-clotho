//! Synthetic fixed-transfer examples; no measured DUT or fixture label.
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
            "clotho-multiref-{}-{}-{}",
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
    fn run(&self, p: &Value) -> bool {
        fs::write(self.0.join("in.json"), serde_json::to_vec(p).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args([
                "predict-iv-multi-reference-fifth",
                "--input",
                "in.json",
                "--out",
                "result.json",
            ])
            .output()
            .unwrap()
            .status
            .success()
    }
    fn value(&self) -> Value {
        serde_json::from_slice(&fs::read(self.0.join("result.json")).unwrap()).unwrap()
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn eval(p: &Value) -> Value {
    let d = Run::new();
    assert!(d.run(p));
    d.value()
}
fn valid() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/multi-reference-fifth/strict-win.json"
    ))
    .unwrap()
}
fn impossible() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/multi-reference-fifth/all-pairs-fit.json"
    ))
    .unwrap()
}
fn cf(a: i64, b: i64) -> Value {
    let negative = a < 0;
    let (mut a, mut b) = (a.abs(), b);
    let mut ns = vec![];
    while b != 0 {
        ns.push(format!("{:b}", a / b));
        (a, b) = (b, a % b);
    }
    json!([negative, ns])
}

#[test]
fn strict_gain_vs_best_single_pair_with_constructive_signed_extrema() {
    let q = valid();
    let o = eval(&q);
    assert_eq!(o["status"], "bounded_fixture_at_fifth");
    assert_eq!(o["pairs"].as_array().unwrap().len(), 3);
    assert_eq!(o["fifth_fixture_bounds_cf"], json!([cf(0, 1), cf(57, 128)]));
    assert_eq!(o["joint_width_cf"], cf(57, 128));
    assert_eq!(o["narrowest_pairs"], json!([[0, 2]]));
    assert_eq!(o["narrowest_pair_width_cf"], cf(61, 64));
    assert_eq!(
        o["amplitude_vertices_cf"],
        json!([
            [cf(-3, 1), cf(2, 1)],
            [cf(-9, 5), cf(4, 5)],
            [cf(0, 1), cf(0, 1)]
        ])
    );
    assert_eq!(
        o["endpoint_amplitudes_cf"],
        json!([[cf(0, 1), cf(0, 1)], [cf(-3, 1), cf(2, 1)]])
    );
    let mut permuted = q;
    permuted["reads"].as_array_mut().unwrap().reverse();
    permuted["clock"]["registered_reads"]
        .as_array_mut()
        .unwrap()
        .rotate_left(1);
    assert_eq!(o, eval(&permuted));
}
#[test]
fn individually_possible_pairs_do_not_rescue_joint_incompatibility() {
    let o = eval(&impossible());
    assert_eq!(o["status"], "incompatible_reference_bands");
    assert_eq!(o["conflicting_ticks"], json!([0, 1, 3]));
    assert!(o["fifth_fixture_bounds_cf"].is_null());
    assert!(o["endpoint_amplitudes_cf"].is_null());
    assert_eq!(o["pairs"].as_array().unwrap().len(), 6);
    assert_eq!(o["narrowest_pairs"].as_array().unwrap().len(), 6);
    assert!(o["pairs"]
        .as_array()
        .unwrap()
        .iter()
        .all(|v| v["width_cf"] == cf(0, 1)));
}
#[test]
fn heterogeneous_signed_target_and_point_amplitudes() {
    let mut p = impossible();
    p["transfer"]["fifth_loading"] = json!([[-2, 1], [3, 1]]);
    for (i, band) in [[-1, 1], [-1, 4], [1, 16], [11, 64]].iter().enumerate() {
        p["reads"][i]["truth_band"] = json!([band, band]);
    }
    let o = eval(&p);
    assert_eq!(
        o["fifth_fixture_bounds_cf"],
        json!([cf(307, 256), cf(307, 256)])
    );
    assert_eq!(o["amplitude_vertices_cf"], json!([[cf(-2, 1), cf(1, 1)]]));
    assert_eq!(o["narrowest_pairs"].as_array().unwrap().len(), 6);
    // Swap mode labels (and transfer columns): the predicted quantity is unchanged.
    p["transfer"]["fifth_loading"]
        .as_array_mut()
        .unwrap()
        .reverse();
    p["transfer"]["rates_per_tick"]
        .as_array_mut()
        .unwrap()
        .reverse();
    let v = eval(&p);
    assert_eq!(v["fifth_fixture_bounds_cf"], o["fifth_fixture_bounds_cf"]);
    assert_eq!(v["amplitude_vertices_cf"], json!([[cf(1, 1), cf(-2, 1)]]));
}
#[test]
fn qualification_clock_roster_and_information_firewall() {
    for (path, new, status) in [
        (
            "/clock/as_of_s",
            json!([4, 1]),
            "hold_misaligned_or_out_of_time",
        ),
        (
            "/reads/2/received_s",
            json!([7, 2]),
            "hold_misaligned_or_out_of_time",
        ),
        (
            "/clock/calibration_frozen_s",
            json!([0, 1]),
            "hold_misaligned_or_out_of_time",
        ),
        ("/reads/1/attained_s", Value::Null, "hold_unknown_clock"),
        (
            "/qualifications/joint_reference_bounds",
            json!(false),
            "hold_unqualified_reference_transfer",
        ),
        (
            "/reads/1/truth_band",
            Value::Null,
            "hold_missing_transfer_or_read",
        ),
        (
            "/reads/0/id",
            json!("ref1"),
            "hold_repeated_acquisition_identity_or_tick",
        ),
        (
            "/clock/registered_reads/1/id",
            json!("omitted_ref"),
            "hold_registered_roster_mismatch",
        ),
        (
            "/clock/registered_reads",
            Value::Null,
            "hold_unknown_registered_roster",
        ),
    ] {
        let mut p = valid();
        *p.pointer_mut(path).unwrap() = new;
        let v = eval(&p);
        assert_eq!(v["status"], status);
        assert!(v["pairs"].is_null());
        assert!(v["fifth_fixture_bounds_cf"].is_null());
    }
    let mut q = impossible();
    q["reads"].as_array_mut().unwrap().pop();
    assert_eq!(eval(&q)["status"], "hold_registered_roster_mismatch");
    for (path, new) in [
        ("/transfer/rates_per_tick/0", json!([6, 8])),
        ("/reads/0/truth_band", json!([[1, 1], [0, 1]])),
        ("/reads/2/received_s", json!([1, 0])),
    ] {
        let mut p = valid();
        *p.pointer_mut(path).unwrap() = new;
        let d = Run::new();
        assert!(!d.run(&p));
        assert!(!d.0.join("result.json").exists());
    }
    for extra in [
        "",
        "/reads/0",
        "/clock",
        "/qualifications",
        "/transfer",
        "/clock/registered_reads/0",
    ] {
        let mut p = valid();
        p.pointer_mut(extra).unwrap()["fifth_dut_value"] = json!(2);
        let d = Run::new();
        assert!(!d.run(&p));
        assert!(!d.0.join("result.json").exists());
    }
    let d = Run::new();
    assert!(d.run(&valid()));
    let first = d.value();
    assert!(!d.run(&impossible()));
    assert_eq!(d.value(), first);
}
