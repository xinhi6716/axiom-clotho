use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
fn q() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/iv-affine-gain-target/query.json"
    ))
    .unwrap()
}
fn band(a: i64, b: i64) -> Value {
    json!([[a, 1], [b, 1]])
}
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "cl-affine-target-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn run(&self, v: &Value, tag: &str) -> Option<Value> {
        let input = self.0.join(format!("{}.in.json", tag));
        let output = self.0.join(format!("{}.out.json", tag));
        fs::write(&input, serde_json::to_vec(v).unwrap()).unwrap();
        let p = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("predict-iv-affine-gain-target")
            .arg("--input")
            .arg(input)
            .arg("--out")
            .arg(&output)
            .output()
            .unwrap();
        if p.status.success() {
            Some(serde_json::from_slice(&fs::read(output).unwrap()).unwrap())
        } else {
            assert!(!output.exists());
            None
        }
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn cf(i: i64) -> Value {
    json!([i < 0, [format!("{:b}", i.abs())]])
}
#[test]
fn correlated_calibration_predicts_future_from_frozen_boxes_and_exhibits_both_completions() {
    let d = Dir::new();
    let mut t = q();
    let z = d.run(&t, "full").unwrap();
    assert_eq!(z["status"], "predicted");
    assert_eq!(z["prior_timing"][0]["age_ticks_at_issue"], 9);
    assert_eq!(z["prior_timing"][0]["receipt_age_ticks_at_issue"], 4);
    assert_eq!(z["target_lookahead_ticks"], 5);
    assert_eq!(z["gain_cf"], json!([cf(1), cf(2)]));
    assert_eq!(z["offset_cf"], json!([cf(-1), cf(0)]));
    assert_eq!(z["target_cf"], json!([cf(2), cf(3)]));
    assert_eq!(z["independent_target_cf"], json!([cf(1), cf(4)]));
    for (i, w) in z["witnesses"].as_array().unwrap().iter().enumerate() {
        assert_eq!(w["gain_cf"], cf((i + 1) as i64));
        assert_eq!(w["offset_cf"], cf(-(i as i64)));
        assert_eq!(w["device_cf"], cf((i + 2) as i64));
        assert_eq!(w["reference_cf"], cf(2));
        assert_eq!(w["latent_cf"], cf(0));
        for (j, r) in w["rows"].as_array().unwrap().iter().enumerate() {
            assert_eq!(r["id"], t["rows"][j]["id"]);
            assert_eq!(r["device_cf"], cf(1));
            assert_eq!(r["reference_cf"], cf(1));
            assert_eq!(r["latent_cf"], cf(0));
        }
    }
    t["target"]["reference"] = band(-2, -1);
    t["target"]["latent"] = band(-1, 1);
    assert_eq!(
        d.run(&t, "negative").unwrap()["target_cf"],
        json!([cf(-6), cf(0)])
    );
}
#[test]
fn three_way_conflict_cannot_be_certified_by_pairwise_compatibility() {
    let d = Dir::new();
    let mut t = q();
    t["calibrated_offset"] = band(-1, 1);
    for (i, r) in t["rows"].as_array_mut().unwrap().iter_mut().enumerate() {
        let a = [0, 1, 3][i];
        r["device"] = band(a, a);
        r["reference"] = band(i as i64, i as i64);
    }
    let fail = d.run(&t, "joint").unwrap();
    assert_eq!(fail["status"], "incompatible");
    assert!(fail["target_cf"].is_null() && fail["witnesses"].is_null());
    for k in 0..3 {
        let mut pair = t.clone();
        for f in ["device", "reference"] {
            pair["rows"][k][f] = t["rows"][(k + 1) % 3][f].clone();
        }
        assert_eq!(
            d.run(&pair, &format!("pair{}", k)).unwrap()["status"],
            "predicted"
        );
    }
}
#[test]
fn optimal_offset_occurs_at_an_interior_gain_breakpoint() {
    let d = Dir::new();
    let mut t = q();
    t["calibrated_offset"] = band(-3, 3);
    for (i, (r, lo, hi)) in [(-1, -1, 10), (1, 2, 12), (0, -4, 4)]
        .iter()
        .copied()
        .enumerate()
    {
        t["rows"][i]["reference"] = band(r, r);
        t["rows"][i]["device"] = band(lo, hi);
    }
    t["target"]["reference"] = band(0, 0);
    let z = d.run(&t, "kink").unwrap();
    assert_eq!(z["target_cf"], json!([[false, ["0", "10"]], cf(3)]));
    assert_eq!(z["witnesses"][0]["gain_cf"], json!([false, ["1", "10"]]));
}
#[test]
fn holds_are_non_numeric_and_active_target_label_alias_or_bad_box_is_an_error() {
    let d = Dir::new();
    let cases: [(&str, Value); 6] = [
        ("calibration_ready_tick", json!(11)),
        ("issue_tick", json!(18)),
        ("target_tick", json!(20)),
        ("calibrated_offset", Value::Null),
        ("target_bounds_prespecified", json!(false)),
        ("independent_calibration_qualified", json!(false)),
    ];
    for (f, x) in cases {
        let mut t = q();
        t[f] = x;
        let z = d.run(&t, f).unwrap();
        assert_eq!(z["status"], "hold");
        for field in [
            "gain_cf",
            "offset_cf",
            "target_cf",
            "independent_target_cf",
            "witnesses",
        ] {
            assert!(z[field].is_null());
        }
    }
    let mut t = q();
    t["target"]["available_tick"] = json!(20);
    assert_eq!(d.run(&t, "late").unwrap()["reason"], "ineligible_timing");
    let mut t = q();
    t["rows"].as_array_mut().unwrap().truncate(2);
    assert_eq!(
        d.run(&t, "few").unwrap()["reason"],
        "insufficient_prior_rows"
    );
    let mut t = q();
    t["target"]["device"] = band(7, 7);
    assert!(d.run(&t, "leak").is_none());
    let mut t = q();
    t["target"]["voltage"] = json!([-2, 2]);
    assert!(d.run(&t, "alias").is_none());
    let mut t = q();
    t["calibrated_gain"] = band(0, 1);
    assert!(d.run(&t, "nonpositive").is_none());
    let mut t = q();
    t["rows"][2]["device"] = band(3, 2);
    assert!(d.run(&t, "bad").is_none());
    let mut t = q();
    t["target_bounds_prespecified"] = json!(false);
    t["rows"] = json!("do not consume unqualified payload");
    assert_eq!(d.run(&t, "ignored").unwrap()["status"], "hold");
}
