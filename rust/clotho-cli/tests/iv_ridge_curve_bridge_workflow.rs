use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
#[path = "bridge_cases/window_drop.rs"]
mod window_drop;

struct Run(PathBuf);
impl Run {
    fn new() -> Self {
        static I: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "clotho-wire-{}-{}",
            std::process::id(),
            I.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&d).unwrap();
        let r = Self(d);
        for (k, txt) in [
            (
                "train",
                include_str!("../../../examples/iv_ridge_curve_bridge/train.json"),
            ),
            (
                "q",
                include_str!("../../../examples/iv_ridge_curve_bridge/query.json"),
            ),
            (
                "c",
                include_str!("../../../examples/iv_ridge_curve_bridge/qualification.json"),
            ),
            (
                "p",
                include_str!("../../../examples/iv_ridge_curve_bridge/plan-template.json"),
            ),
            (
                "h",
                include_str!("../../../examples/iv_ridge_curve_bridge/held-template.json"),
            ),
        ] {
            fs::write(r.0.join(k), txt).unwrap();
        }
        r.ok(&[
            "fit-iv-complete-grid-ridge",
            "--input",
            "train",
            "--out",
            "m",
        ]);
        r.relift("l");
        r.bind();
        r
    }
    fn call(&self, args: &[&str]) -> std::process::Output {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) {
        let o = self.call(args);
        assert!(
            o.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
    }
    fn relift(&self, out: &str) {
        self.ok(&[
            "lift-iv-complete-grid-affine-plane",
            "--artifact",
            "m",
            "--input",
            "q",
            "--out",
            out,
        ]);
    }
    fn run(&self, scoring: bool, out: &str, ok: bool) {
        let mut a = vec![
            if scoring {
                "score-iv-ridge-curve-plane"
            } else {
                "issue-iv-ridge-curve-plane"
            },
            "--artifact",
            "m",
            "--query",
            "q",
            "--lift",
            "l",
            "--qualification",
            "c",
            "--plan",
            "p",
            "--out",
            out,
        ];
        if scoring {
            a.extend(["--issue", "i", "--input", "h"]);
        }
        let o = self.call(&a);
        assert_eq!(
            o.status.success(),
            ok,
            "{a:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        if !ok {
            assert!(!self.0.join(out).exists());
        }
    }
    fn hash(&self, k: &str) -> String {
        format!("{:x}", Sha256::digest(self.bytes(k)))
    }
    fn bytes(&self, k: &str) -> Vec<u8> {
        fs::read(self.0.join(k)).unwrap()
    }
    fn read(&self, k: &str) -> Value {
        serde_json::from_slice(&self.bytes(k)).unwrap()
    }
    fn put(&self, k: &str, v: &Value) {
        fs::write(self.0.join(k), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn pad(&self, k: &str) {
        let mut b = self.bytes(k);
        b.push(b' ');
        fs::write(self.0.join(k), b).unwrap();
    }
    fn bind(&self) {
        let mut p = self.read("p");
        for (f, k) in [
            ("model_sha256", "m"),
            ("query_sha256", "q"),
            ("lift_sha256", "l"),
            ("qualification_sha256", "c"),
        ] {
            p[f] = self.hash(k).into();
        }
        self.put("p", &p);
    }
    fn bindheld(&self) {
        let mut h = self.read("h");
        h["issue_sha256"] = self.hash("i").into();
        self.put("h", &h);
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn fitted_denominator_beyond_u128_survives_issuance_and_exact_held_score() {
    let r = Run::new();
    fs::remove_file(r.0.join("train")).unwrap();
    r.run(false, "i", true);
    let (l, i) = (r.read("l"), r.read("i"));
    assert_eq!(i["status"], "issued");
    for j in 0..4 {
        for (n, f) in ["affine_origin_cf", "gain_loading_cf", "zero_loading_cf"]
            .iter()
            .enumerate()
        {
            assert_eq!(l["knots"][j][f], i["knots_cf"][j][n]);
        }
        let c = &i["knots_cf"][j][1];
        // The first reciprocal quotient itself has >128 binary digits.
        // Since a0=0, the reduced positive denominator is >= that quotient.
        assert_eq!(c[1][0], "0");
        assert!(c[1][1].as_str().unwrap().len() > 128);
        assert_eq!(i["projection_cf"][j][0], i["projection_cf"][j][1]);
    }
    r.bindheld();
    r.run(true, "s", true);
    let s = r.read("s");
    assert_eq!(s["status"], "scored");
    assert_eq!(s["joint_compatible"], false);
    // Known singleton (g,z)=(1,0); four sign-symmetric heads, unit scales,
    // observed zero: the sharp radius is exactly the absolute predicted center.
    let mut expected = i["projection_cf"][0][0].clone();
    expected[0] = false.into();
    assert_eq!(s["required_radius_cf"], expected);
    assert_eq!(s["separate_required_radius_cf"], expected);
    assert_eq!(
        s["witness_pair_cf"],
        json!([[false, ["1"]], [false, ["0"]]])
    );
    for j in 0..4 {
        assert_eq!(s["witness_center_cf"][j], i["projection_cf"][j][0]);
        let mut absolute = s["witness_center_cf"][j].clone();
        absolute[0] = false.into();
        assert_eq!(absolute, expected);
    }
}
#[test]
fn frozen_raw_bytes_and_semantic_replay_both_required() {
    let r = Run::new();
    r.run(false, "i", true);
    r.bindheld();
    for k in ["m", "q", "l", "c", "p", "i"] {
        let b = r.bytes(k);
        r.pad(k);
        r.run(true, "bad", false);
        fs::write(r.0.join(k), b).unwrap();
    }
    let l = r.read("l");
    // A fresh digest does not legitimize an edited output or knot corner.
    for key in [
        "affine_origin_cf",
        "gain_loading_cf",
        "zero_loading_cf",
        "corners_in_gain_zero_order_cf",
        "support_binary64_outward",
    ] {
        let mut x = l.clone();
        x["knots"][1][key] = json!(null);
        r.put("l", &x);
        r.bind();
        r.run(false, "bad", false);
    }
    r.put("l", &l);
    r.bind();
    r.run(false, "restored", true);
    let mut m = r.read("m");
    m["heads"][1]["intercept"] = json!(1);
    r.put("m", &m);
    r.bind();
    r.run(false, "bad", false);
}
#[test]
fn route_dimension_unit_independence_and_proper_subhull_are_enforced() {
    let r = Run::new();
    let (p, c) = (r.read("p"), r.read("c"));
    for (k, f, v) in [
        ("p", "owner", json!("held-Y")),
        ("p", "reference_feature", json!("current_A")),
        ("p", "feature_units", json!(["A"])),
        ("p", "scales_a", json!([[1, 1]])),
        ("p", "scales_a", json!([[1, 1], [2, 1], [0, 1], [1, 1]])),
        ("p", "radius", json!([-1, 1])),
        ("c", "signal_unit", json!("uA")),
        ("c", "zero_unit", json!("A")),
        ("c", "gain_unit", json!("V")),
        (
            "c",
            "coordinate_map",
            json!("gain_times_predicted_current_plus_zero"),
        ),
        ("c", "fixture_id", json!("different")),
        ("c", "features", json!(["other"])),
        ("c", "grid", json!([])),
        ("c", "calibration_owners", json!(["held-Y"])),
        ("c", "calibration_owners", json!(["duplicate", "duplicate"])),
        (
            "c",
            "support",
            json!([[[2, 1], [1152921504606846977_i64, 1152921504606846976_i64]]]),
        ), // 1+2^-60 > exact 1.
        ("c", "support", json!([[[2, 1], [1, 1]], [[4, 2], [1, 1]]])),
    ] {
        r.put("c", &c);
        r.put("p", &p);
        let mut t = r.read(k);
        t[f] = v;
        r.put(k, &t);
        r.bind();
        r.run(false, "bad", false);
    }
    r.put("c", &c);
    let mut z = p;
    z["spec"]["grid"][0]["bias_uv"] = json!(-2);
    r.put("p", &z);
    r.bind();
    r.run(false, "bad", false);
}
#[test]
fn holds_do_not_open_held_and_qualified_held_must_match_whole_signed_route() {
    let r = Run::new();
    let p = r.read("p");
    let c = r.read("c");
    let mut h0 = r.read("h");
    fs::remove_file(r.0.join("h")).unwrap();
    for (k, f, v, expected) in [
        (
            "c",
            "independently_qualified_joint_path",
            json!(false),
            "hold_unqualified_transfer",
        ),
        (
            "c",
            "independently_qualified_support",
            json!(false),
            "hold_unqualified_transfer",
        ),
        ("c", "qualified_at_tick", json!(4), "hold_ineligible_clock"),
        ("c", "valid_through_tick", json!(6), "hold_ineligible_clock"),
        ("p", "design_frozen_tick", json!(2), "hold_ineligible_clock"),
    ] {
        r.put("c", &c);
        r.put("p", &p);
        let mut t = r.read(k);
        t[f] = v;
        r.put(k, &t);
        r.bind();
        r.run(false, "i", true);
        assert_eq!(r.read("i")["status"], expected);
        assert!(r.read("i")["projection_cf"].is_null());
        r.run(true, "s", true);
        assert_eq!(r.read("s")["status"], expected);
        fs::remove_file(r.0.join("i")).unwrap();
        fs::remove_file(r.0.join("s")).unwrap();
    }
    r.put("p", &p);
    r.put("c", &c);
    r.bind();
    r.run(false, "i", true);
    h0["issue_sha256"] = r.hash("i").into();
    for (f, v) in [
        ("signal_unit", json!("uA")),
        ("owner", json!("held-Y")),
        ("observed_tick", json!(6)),
        ("fixture_id", json!("alternate")),
        ("protocol_id", json!("alternate")),
        ("issue_sha256", json!("other")),
        ("observed", json!(null)),
        ("grid", json!([])),
        ("observed", json!([])),
    ] {
        let mut h = h0.clone();
        h[f] = v;
        r.put("h", &h);
        r.run(true, "bad", false);
    }
    let mut h = h0;
    h["same_path_qualified"] = false.into();
    h["observed"] = Value::Null;
    r.put("h", &h);
    r.run(true, "s", true);
    assert_eq!(r.read("s")["status"], "hold_held_path_unqualified");
}

#[test]
fn one_shared_corrected_feature_rejects_four_marginally_possible_currents() {
    let r = Run::new();
    let mut train = r.read("train");
    // Same signs and owner split, but a current of order one makes an
    // independently specified rational held vector convenient.
    for (i, row) in train["rows"].as_array_mut().unwrap().iter_mut().enumerate() {
        let x = if i == 0 { -1 } else { 1 };
        for (j, point) in row["repeats"][0]["points"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            point["current_a"] = json!(if j % 2 == 0 { 2 * x } else { -2 * x });
        }
    }
    r.put("train", &train);
    fs::remove_file(r.0.join("m")).unwrap();
    fs::remove_file(r.0.join("l")).unwrap();
    r.ok(&[
        "fit-iv-complete-grid-ridge",
        "--input",
        "train",
        "--out",
        "m",
    ]);
    let mut q = r.read("q");
    q["zero_band"] = json!([-2, 1]);
    r.put("q", &q);
    r.relift("l");
    let mut c = r.read("c");
    c["support"] = json!([[[1, 1], [-2, 1]], [[2, 1], [0, 1]], [[1, 1], [1, 1]]]);
    r.put("c", &c);
    r.bind();
    r.run(false, "i", true);
    r.bindheld();
    let mut h = r.read("h");
    h["observed"] = json!([[0, 1], [0, 1], [1, 1], [-1, 1]]);
    r.put("h", &h);
    r.run(true, "s", true);
    let s = r.read("s");
    assert_eq!(s["separate_required_radius_cf"], json!([false, ["0"]]));
    assert_eq!(s["required_radius_cf"], json!([false, ["0", "10"]]));
    assert_eq!(s["joint_compatible"], false);
    assert_eq!(s["separate_compatible"], true);
}

#[test]
fn unqualified_upstream_query_cannot_be_promoted_by_an_external_certificate() {
    let r = Run::new();
    let mut q = r.read("q");
    q["independently_qualified_common_gain_zero"] = false.into();
    r.put("q", &q);
    fs::remove_file(r.0.join("l")).unwrap();
    r.relift("l");
    r.bind();
    r.run(false, "i", true);
    assert_eq!(r.read("i")["status"], "hold_upstream_lift");
    assert_eq!(
        r.read("i")["upstream_reason"],
        "unqualified_or_missing_common_gain_zero_certificate"
    );
    fs::remove_file(r.0.join("h")).unwrap();
    r.run(true, "s", true);
    assert!(r.read("s")["joint_compatible"].is_null());
}
