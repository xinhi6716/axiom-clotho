use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn q() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/iv-shared-affine-curve/query.json"
    ))
    .unwrap()
}
fn band(lo: i64, hi: i64) -> Value {
    json!([[lo, 1], [hi, 1]])
}
fn cf(n: i64, d: i64) -> Value {
    let (mut a, mut b) = (n.unsigned_abs(), d as u64);
    let mut w = Vec::new();
    while b > 0 {
        w.push(format!("{:b}", a / b));
        (a, b) = (b, a % b);
    }
    json!([n < 0, w])
}
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-affine-curve-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, v: &Value, tag: &str) -> Option<Value> {
        let i = self.0.join(format!("{tag}.in"));
        let o = self.0.join(format!("{tag}.out"));
        fs::write(&i, serde_json::to_vec(v).unwrap()).unwrap();
        let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("predict-iv-shared-affine-curve")
            .arg("--input")
            .arg(&i)
            .arg("--out")
            .arg(&o)
            .output()
            .unwrap();
        if r.status.success() {
            Some(serde_json::from_slice(&fs::read(&o).unwrap()).unwrap())
        } else {
            assert!(!o.exists());
            None
        }
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn marginals_revisit_voltage_but_the_witness_reconstructs_one_whole_curve() {
    let d = Dir::new();
    let v = q();
    let z = d.run(&v, "ordered").unwrap();
    assert_eq!(z["status"], "predicted");
    assert_eq!(
        z["query_sha256"],
        format!("{:x}", Sha256::digest(serde_json::to_vec(&v).unwrap()))
    );
    assert_eq!(
        z["range_semantics"],
        "coordinate_projections_not_cartesian_joint_support"
    );
    let expected = [(2, 3), (3, 5), (-1, 0)];
    for (i, &(lo, hi)) in expected.iter().enumerate() {
        let k = &z["knots"][i];
        for f in ["id", "voltage", "branch", "available_tick", "target_tick"] {
            assert_eq!(k[f], v["knots"][i][f]);
        }
        assert_eq!(k["range_cf"], json!([cf(lo, 1), cf(hi, 1)]));
        assert_eq!(k["lookahead_ticks"], (i + 1) as u64);
        for j in 0..2 {
            // The third coordinate decreases with g, unlike the first two.
            let g = if i == 2 { 2 - j } else { 1 + j };
            let e = &k["endpoint_witnesses"][j as usize];
            assert_eq!(e["gain_cf"], cf(g, 1));
            assert_eq!(e["offset_cf"], cf(1 - g, 1));
            assert_eq!(e["latent_cf"], cf(0, 1));
            assert_eq!(e["reference_cf"], cf([2, 3, 0][i], 1));
        }
    }
    // The vector of marginal lows (2,3,-1) needs g=1 and g=2 simultaneously.
    assert_ne!(
        z["knots"][0]["endpoint_witnesses"][0]["gain_cf"],
        z["knots"][2]["endpoint_witnesses"][0]["gain_cf"]
    );
    let w = &z["common_witness"];
    assert_eq!(w["gain_cf"], cf(3, 2));
    assert_eq!(w["offset_cf"], cf(-1, 2));
    let rs = [2, 3, 0];
    for (i, r) in rs.iter().enumerate() {
        let k = &w["knots"][i];
        assert_eq!(k["id"], v["knots"][i]["id"]);
        assert_eq!(k["reference_cf"], cf(*r, 1));
        assert_eq!(k["latent_cf"], cf(0, 1));
        assert_eq!(k["device_cf"], cf(3 * r - 1, 2));
    }
    for (i, r) in w["rows"].as_array().unwrap().iter().enumerate() {
        assert_eq!(r["id"], v["rows"][i]["id"]);
        assert_eq!(r["device_cf"], cf(1, 1));
        assert_eq!(r["reference_cf"], cf(1, 1));
        assert_eq!(r["latent_cf"], cf(0, 1));
    }
}
#[test]
fn kink_point_calibration_and_signed_future_boxes_are_exact() {
    let d = Dir::new();
    let mut v = q();
    v["calibrated_offset"] = band(-3, 3);
    for (i, (r, lo, hi)) in [(-1, -1, 10), (1, 2, 12), (0, -4, 4)]
        .into_iter()
        .enumerate()
    {
        v["rows"][i]["reference"] = band(r, r);
        v["rows"][i]["device"] = band(lo, hi);
    }
    v["knots"][0]["reference"] = band(0, 0);
    let z = d.run(&v, "interior").unwrap();
    let k = &z["knots"][0];
    assert_eq!(k["range_cf"], json!([cf(1, 2), cf(3, 1)]));
    assert_eq!(k["endpoint_witnesses"][0]["gain_cf"], cf(3, 2));
    let mut v = q();
    v["calibrated_gain"] = band(2, 2);
    v["knots"][0]["reference"] = band(-1, 1);
    v["knots"][0]["latent"] = band(-2, 2);
    let z = d.run(&v, "singleton").unwrap();
    let w = &z["common_witness"];
    assert_eq!(z["knots"][0]["range_cf"], json!([cf(-5, 1), cf(3, 1)]));
    assert_eq!(w["gain_cf"], cf(2, 1));
    assert_eq!(w["offset_cf"], cf(-1, 1));
    assert_eq!(w["knots"][0]["device_cf"], cf(-1, 1));
}
#[test]
fn roster_clock_or_joint_fit_failures_do_not_leak_a_partial_forecast() {
    let d = Dir::new();
    let mut cases = Vec::new();
    let mut v = q();
    v["knots"][2]["available_tick"] = json!(20);
    cases.push((v, "late", "hold"));
    let mut v = q();
    v["knots"][0]["target_tick"] = json!(20);
    cases.push((v, "past", "hold"));
    let mut v = q();
    v["knots"][2]["target_tick"] = v["knots"][1]["target_tick"].clone();
    cases.push((v, "reorder", "hold"));
    let mut v = q();
    v["rows"][0]["received_tick"] = json!(20);
    cases.push((v, "receipt", "hold"));
    let mut v = q();
    v["joint_hard_boxes_qualified"] = json!(false);
    v["knots"] = json!("do not consume");
    cases.push((v, "gated", "hold"));
    let mut v = q();
    v["knots"] = Value::Null;
    cases.push((v, "null", "hold"));
    let mut v = q();
    v["rows"].as_array_mut().unwrap().truncate(2);
    cases.push((v, "few", "hold"));
    let mut v = q();
    v["rows"][2]["device"] = band(100, 100);
    cases.push((v, "empty", "incompatible"));
    for (v, tag, status) in cases {
        let z = d.run(&v, tag).unwrap();
        assert_eq!(z["status"], status);
        assert!(z["knots"].is_null() && z["common_witness"].is_null());
    }
    for (tag, field, value) in [
        ("held-current", "device", band(1, 1)),
        ("alias", "voltage", json!([4, 2])),
        ("prior-voltage", "voltage", json!([-2, 2])),
        ("repeated-id", "id", json!("k1")),
        ("empty-branch", "branch", json!("")),
        ("fraction", "voltage", json!([1, 0])),
        ("reversed", "latent", band(1, 0)),
    ] {
        let mut v = q();
        v["knots"][0][field] = value;
        if tag == "repeated-id" {
            v["knots"][1]["id"] = json!("k1");
        }
        assert!(d.run(&v, tag).is_none(), "{tag}");
    }
}
#[test]
fn all_1200_ordered_knots_remain_and_lookahead_widens_before_subtraction() {
    let d = Dir::new();
    let mut v = q();
    let mut ks = Vec::new();
    for i in 0..1200 {
        let mut k = v["knots"][0].clone();
        k["id"] = json!(format!("point-{i}"));
        k["target_tick"] = json!(21 + i);
        k["branch"] = json!(format!("leg-{}", i / 300));
        k["voltage"] = json!([1 + i % 300, 100]);
        ks.push(k);
    }
    v["knots"] = json!(ks);
    let z = d.run(&v, "full-loop").unwrap();
    assert_eq!(z["knots"].as_array().unwrap().len(), 1200);
    assert_eq!(z["common_witness"]["knots"][1199]["id"], "point-1199");
    let mut v = q();
    v["calibration_ready_tick"] = json!(i64::MIN);
    v["issue_tick"] = json!(i64::MIN + 4);
    for r in v["rows"].as_array_mut().unwrap() {
        r["acquired_tick"] = json!(i64::MIN + 1);
        r["received_tick"] = json!(i64::MIN + 2);
    }
    for (i, k) in v["knots"].as_array_mut().unwrap().iter_mut().enumerate() {
        k["available_tick"] = json!(i64::MIN);
        k["target_tick"] = json!(i64::MAX - 2 + i as i64);
    }
    let z = d.run(&v, "extreme-clock").unwrap();
    assert_eq!(z["knots"][2]["lookahead_ticks"], u64::MAX - 4);
}
