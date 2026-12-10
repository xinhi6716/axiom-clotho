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
            "clotho-history-target-{}-{}",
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
            .arg("predict-iv-paired-history-target")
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
        "../../../examples/paired-history-target/synthetic-query.json"
    ))
    .unwrap()
}
#[test]
fn past_full_trace_sharpens_later_target_and_witnesses_report() {
    let t = Temp::new();
    let mut p = fixture();
    let (_, v) = t.issue(&p, "o");
    let v = v.unwrap();
    assert_eq!(v["status"], "predicted");
    assert_eq!(v["differential_cf"], json!([cf(4, 1), cf(4, 1)]));
    assert_eq!(v["target_report_cf"], json!([cf(34, 1), cf(71, 2)]));
    assert_eq!(
        v["latest_pair_target_report_cf"],
        json!([cf(32, 1), cf(75, 2)])
    );
    for (i, w) in v["witnesses"].as_array().unwrap().iter().enumerate() {
        assert_eq!(w["offset_cf"], cf(0, 1));
        assert_eq!(w["slope_cf"], cf(1, 1));
        assert_eq!(w["target_report_cf"], v["target_report_cf"][i]);
        assert_eq!(w["prefix"][1]["h1_corrected_cf"], cf(-8, 1));
        assert_eq!(w["prefix"][1]["h2_corrected_cf"], cf(-7, 1));
        assert_eq!(w["prefix"][1]["h2_error_cf"], cf(1, 1));
    }
    // A fully non-affine fixture sample at the future phase is allowed in
    // both histories. Moving this H1 report translates the forecast, not z.
    p["histories"][0]["points"][3]["report"] = json!([-19, 1]);
    let z = t.issue(&p, "move").1.unwrap();
    assert_eq!(z["differential_cf"], v["differential_cf"]);
    assert_eq!(z["target_report_cf"], json!([cf(-16, 1), cf(-29, 2)]));
    let old = fs::read(t.0.join("o")).unwrap();
    assert!(!t.issue(&p, "o").0);
    assert_eq!(fs::read(t.0.join("o")).unwrap(), old);
}
#[test]
fn impossible_prefix_is_not_a_hold_or_measurement_of_memory() {
    let t = Temp::new();
    let mut p = fixture();
    p["histories"][1]["points"][1]["report"] = json!([50, 1]);
    let z = t.issue(&p, "no-line").1.unwrap();
    assert_eq!(z["status"], "incompatible_prefix");
    assert!(z["target_report_cf"].is_null());
    assert!(z["witnesses"].is_null());
}
#[test]
fn receipts_membership_age_and_future_label_are_fail_closed() {
    let t = Temp::new();
    for (i, (key, x)) in [
        ("/affine_transfer_prespecified", json!(false)),
        ("/max_trigger_gap_ticks", json!(19)),
        ("/registered_tick", json!(10)),
        ("/target_tick", json!(35)),
        ("/issue_tick", json!(34)),
        ("/histories/0/points/3/received_tick", json!(30)),
        ("/histories/1/points/2/received_tick", json!(33)),
        ("/histories/0/points/3/acquired_tick", json!(13)),
        ("/histories/1/points/0/acquired_tick", json!(31)),
        ("/histories/0/reference_id", json!("UNKNOWN")),
        ("/histories/0/device_id", json!("other")),
        ("/target_signed_error", Value::Null),
    ]
    .into_iter()
    .enumerate()
    {
        let mut p = fixture();
        *p.pointer_mut(key).unwrap() = x;
        let (ok, v) = t.issue(&p, &format!("h{}", i));
        let v = v.unwrap();
        assert!(ok);
        assert_eq!(v["status"], "hold", "{key}");
        assert!(v["witnesses"].is_null());
    }
    let mut p = fixture();
    let last = p["histories"][0]["points"][3].clone();
    p["histories"][1]["points"]
        .as_array_mut()
        .unwrap()
        .push(last);
    assert_eq!(t.issue(&p, "leak"), (false, None));
    let mut p = fixture();
    p["future_report"] = json!([0, 1]);
    assert_eq!(t.issue(&p, "inject"), (false, None));
    let mut p = fixture();
    p["target_signed_error"] = json!([[1, 1], [-1, 1]]);
    assert_eq!(t.issue(&p, "bad-error"), (false, None));
}
