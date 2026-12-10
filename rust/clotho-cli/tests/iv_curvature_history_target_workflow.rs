use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
fn cf(x: i64, y: i64) -> Value {
    let mut a = i128::from(x).abs();
    let mut b = i128::from(y);
    let mut terms = Vec::new();
    while b != 0 {
        terms.push(format!("{:b}", a / b));
        let rem = a % b;
        a = b;
        b = rem;
    }
    json!([x < 0, terms])
}
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let d = std::env::temp_dir().join(format!(
            "clotho-curvature-history-target-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&d).unwrap();
        Self(d)
    }
    fn issue(&self, q: &Value, out: &str) -> (bool, Option<Value>) {
        let i = self.0.join("query.json");
        let o = self.0.join(out);
        fs::write(&i, serde_json::to_vec(q).unwrap()).unwrap();
        let p = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("predict-iv-curvature-history-target")
            .arg("--input")
            .arg(i)
            .arg("--out")
            .arg(&o)
            .output()
            .unwrap();
        (
            p.status.success(),
            fs::read(o)
                .ok()
                .map(|x| serde_json::from_slice(&x).unwrap()),
        )
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/curvature-history-target/synthetic-query.json"
    ))
    .unwrap()
}
#[test]
fn clipped_nonuniform_signed_bounds_attain_both_full_report_endpoints() {
    let t = Temp::new();
    let p = fixture();
    let (ok, v) = t.issue(&p, "out");
    let v = v.unwrap();
    assert!(ok);
    assert_eq!(v["status"], "predicted");
    assert_eq!(v["differential_cf"], json!([cf(33, 2), cf(21, 1)]));
    assert_eq!(v["target_report_cf"], json!([cf(185, 4), cf(53, 1)]));
    assert_eq!(
        v["latest_pair_target_report_cf"],
        json!([cf(91, 2), cf(109, 2)])
    );
    assert_eq!(v["affine_target_report_cf"], json!([cf(167, 4), cf(44, 1)]));
    assert_eq!(v["affine_control_status"], "feasible");
    for (side, w) in v["witnesses"].as_array().unwrap().iter().enumerate() {
        let mid = [cf(3, 2), cf(1, 1)][side].clone();
        let curvature = [cf(1, 2), cf(1, 1)][side].clone();
        assert_eq!(
            w["differences_cf"],
            json!([cf(0, 1), mid, cf(6, 1), v["differential_cf"][side]])
        );
        assert_eq!(w["curvatures_cf"], json!([curvature, curvature]));
        assert_eq!(w["target_report_cf"], v["target_report_cf"][side]);
        assert_eq!(
            w["target_fixture_difference_cf"],
            [cf(-1, 4), cf(1, 2)][side]
        );
        assert_eq!(w["target_h1_error_cf"], [cf(1, 2), cf(-1, 4)][side]);
        assert_eq!(w["prefix"][1]["h2_error_cf"], [cf(1, 2), cf(1, 1)][side]);
    }
    let original = fs::read(t.0.join("out")).unwrap();
    assert!(!t.issue(&p, "out").0);
    assert_eq!(original, fs::read(t.0.join("out")).unwrap());
}
#[test]
fn curved_feasible_with_impossible_affine_and_disjoint_curvature_gives_no_release() {
    let t = Temp::new();
    let mut p = fixture();
    let zero = json!([[0, 1], [0, 1]]);
    p["histories"][1]["points"][1]["report"] = json!([-7, 1]); // z1=1 -> k012=1
    p["histories"][1]["points"][1]["signed_error"] = zero.clone();
    p["curvature_band"] = json!([[1, 1], [1, 1]]);
    let v = t.issue(&p, "quadratic").1.unwrap();
    assert_eq!(v["status"], "predicted");
    assert_eq!(v["affine_control_status"], "incompatible_prefix");
    assert!(v["affine_target_report_cf"].is_null());
    assert_eq!(v["differential_cf"], json!([cf(21, 1), cf(21, 1)]));
    p["curvature_band"] = zero;
    let w = t.issue(&p, "inconsistent").1.unwrap();
    assert_eq!(w["status"], "incompatible_prefix");
    assert!(w["target_report_cf"].is_null() && w["witnesses"].is_null());
}
#[test]
fn target_only_offset_shifts_outcome_not_curvature_and_unqualified_drift_holds() {
    let t = Temp::new();
    let mut p = fixture();
    p["target_fixture_difference"] = json!([[100, 1], [100, 1]]);
    let v = t.issue(&p, "jump").1.unwrap();
    assert_eq!(v["differential_cf"], json!([cf(33, 2), cf(21, 1)]));
    assert_eq!(v["target_report_cf"], json!([cf(293, 2), cf(305, 2)]));
    for (i, (key, v)) in [
        ("/target_fixture_difference_qualified", json!(false)),
        ("/target_fixture_difference", Value::Null),
        ("/discrete_curvature_prespecified", json!(false)),
        ("/curvature_band", Value::Null),
        ("/common_fixture_qualified", json!(false)),
        ("/max_trigger_gap_ticks", json!(19)),
        ("/registered_tick", json!(10)),
        ("/target_tick", json!(35)),
        ("/issue_tick", json!(36)),
        ("/histories/0/points/3/received_tick", json!(30)),
        ("/histories/1/points/2/received_tick", json!(34)),
        ("/histories/0/points/3/acquired_tick", json!(14)),
        ("/histories/1/device_id", json!("UNKNOWN")),
        ("/target_signed_error", Value::Null),
    ]
    .into_iter()
    .enumerate()
    {
        let mut x = p.clone();
        *x.pointer_mut(key).unwrap() = v;
        x["histories"][1]["points"][0]["report"] = json!("unread malformed value");
        let v = t.issue(&x, &format!("h{i}")).1.unwrap();
        assert_eq!(v["status"], "hold", "{key}");
        assert!(v["target_report_cf"].is_null());
    }
}
#[test]
fn leaked_target_fields_and_malformed_bands_create_no_file() {
    let t = Temp::new();
    for (i, (key, value)) in [
        ("/curvature_band", json!([[2, 1], [1, 1]])),
        ("/target_fixture_difference", json!([[1, 1], [1, 0]])),
        (
            "/histories/0/points/3/signed_error",
            json!([[1, 1], [-1, 1]]),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut p = fixture();
        *p.pointer_mut(key).unwrap() = value;
        assert_eq!(t.issue(&p, &format!("bad{i}")), (false, None));
    }
    for qualified in [true, false] {
        let mut p = fixture();
        p["target_fixture_difference_qualified"] = json!(qualified);
        let held = p["histories"][0]["points"][3].clone();
        p["histories"][1]["points"]
            .as_array_mut()
            .unwrap()
            .push(held);
        assert_eq!(t.issue(&p, &format!("leak{qualified}")), (false, None));
    }
    let mut p = fixture();
    p["histories"][1]["held_report"] = json!([0, 1]);
    assert_eq!(t.issue(&p, "nested"), (false, None));
    let mut p = fixture();
    p["future_report"] = json!([0, 1]);
    assert_eq!(t.issue(&p, "extra"), (false, None));
}
