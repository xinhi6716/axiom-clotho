use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-sparse-decay-{}-{}-{}",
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
                "audit-iv-sparse-decaying-pole",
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
    fn out(&self) -> Option<Value> {
        fs::read(self.0.join("out.json"))
            .ok()
            .map(|v| serde_json::from_slice(&v).unwrap())
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn packet() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/sparse-decaying-pole/negative-rate-only.json"
    ))
    .unwrap()
}
#[test]
fn distinguishes_rank_from_decay_and_publishes_cf_certificates_once() {
    let mut p = packet();
    let d = Dir::new();
    assert!(d.run(&p));
    let v = d.out().unwrap();
    assert_eq!(v["schema"], "clotho.iv-sparse-decaying-pole-audited.v1");
    assert_eq!(v["status"], "decaying_pole_and_affine_excluded");
    assert_eq!(v["certificate"]["hankel_zero_possible"], true);
    assert_eq!(v["certificate"]["nonaffine_compatible"], false);
    assert_eq!(
        v["certificate"]["determinant_polynomial_c0_c1_c2_cf"],
        json!([[true, ["1"]], [true, ["110"]], [true, ["11"]]])
    );
    p["report_minus_truth"][2] = json!([[0, 1], [1, 1]]);
    assert!(!d.run(&p));
    assert_eq!(v, d.out().unwrap());
    let d = Dir::new();
    assert!(d.run(&p));
    let v = d.out().unwrap();
    assert_eq!(v["status"], "nonaffine_decaying_pole_compatible");
    assert_eq!(v["certificate"]["affine_compatible"], false);
    let comp = &v["certificate"]["nonaffine_root_components"][0];
    assert_eq!(comp["kind"], "unique_root_in_open_interval");
    assert_eq!(comp["closed"], json!([false, false]));
}
#[test]
fn malformed_active_input_does_not_emit_output_or_unqualified_numbers() {
    let mut p = packet();
    p["independent_rate_band_qualified"] = json!(false);
    p["point_times_s"] = json!("ignore");
    p["readings"] = json!("ignore");
    p["rate_band"] = json!("ignore");
    let d = Dir::new();
    assert!(d.run(&p));
    let v = d.out().unwrap();
    assert_eq!(v["status"], "hold_independent_rate_band_unqualified");
    assert!(v["certificate"].is_null());
    let mut p = packet();
    p["point_times_s"][4] = json!([3, 1]);
    p["readings"] = json!("ignore");
    let d = Dir::new();
    assert!(d.run(&p));
    assert_eq!(
        d.out().unwrap()["status"],
        "hold_nonuniform_or_unordered_attained_times"
    );
    for field in ["extra", "rate_band", "report_minus_truth", "point_times_s"] {
        let mut p = packet();
        match field {
            "extra" => p[field] = json!(true),
            "rate_band" => p[field] = json!([[1, 3], [1, 1]]),
            "report_minus_truth" => p[field][2] = json!([[1, 1], [-1, 1]]),
            _ => p[field][3] = json!([3, 0]),
        }
        let d = Dir::new();
        assert!(!d.run(&p));
        assert!(d.out().is_none());
    }
}
#[test]
fn affine_is_separate_and_missing_or_wide_packets_do_not_exclude() {
    let mut p = packet();
    p["readings"] = json!([[0, 1], [2, 1], [4, 1], [6, 1], [8, 1]]);
    p["report_minus_truth"] = json!(vec![[[0, 1], [0, 1]]; 5]);
    let d = Dir::new();
    assert!(d.run(&p));
    let v = d.out().unwrap();
    assert_eq!(v["status"], "affine_only_compatible");
    assert_eq!(v["certificate"]["affine_compatible"], true);
    assert!(v["certificate"]["varying_read_index"].is_null());
    for j in [1, 4] {
        p["report_minus_truth"][j] = json!([[0, 1], [1, 1]]);
    }
    let d = Dir::new();
    assert!(d.run(&p));
    let v = d.out().unwrap();
    assert_eq!(v["status"], "hold_more_than_one_varying_true_read");
    assert!(v["certificate"].is_null());
    p.as_object_mut().unwrap().remove("rate_band");
    let d = Dir::new();
    assert!(d.run(&p));
    let v = d.out().unwrap();
    assert_eq!(v["status"], "hold_missing_rate_band");
    assert!(v["certificate"].is_null());
}
