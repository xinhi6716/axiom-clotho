use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
#[path = "bridge_cases/conditioned_modes.rs"]
mod conditioned_modes;
#[path = "bridge_cases/timing_modes.rs"]
mod timing_modes;
#[path = "bridge_cases/rail_ratio.rs"]
mod rail_ratio;
#[path = "bridge_cases/work_charge.rs"]
mod work_charge;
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

impl Run {
    fn terminal(&self, output: &str, extra: &[&str]) -> std::process::Output {
        let mut a = vec![
            "predict-iv-ridge-terminal-work",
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
            "--issue",
            "i",
            "--out",
            output,
        ];
        a.extend_from_slice(extra);
        self.call(&a)
    }
    fn work_schedule(&self) -> (Value, Value) {
        // The extreme (synthetic) scale makes the independently integrated
        // answer exactly the first current. No conversion to floats for testing.
        let s = json!({"clock_id":"bench-clock","ticks":[5,6,7,9],"tick_ns":[3_000_000_000_000_000i64,1]});
        let mut p = self.read("p");
        let mut c = self.read("c");
        p["sweep_end_tick"] = json!(9);
        p["terminal_work"] = s.clone();
        c["valid_through_tick"] = json!(10);
        c["hard_residual_box"] = json!({"model_sha256":p["model_sha256"],"scales_a":p["scales_a"],
            "radius":p["radius"],"independently_qualified_hard_joint_box":true});

        c["terminal_work"] = json!({"schedule":s,"independently_qualified_linear_voltage_and_current":true,
             "independently_qualified_achieved_schedule":true,"independently_qualified_joint_residual_box":true});
        self.put("p", &p);
        self.put("c", &c);
        self.bind();
        (self.read("p"), c)
    }
}
#[test]
fn signed_ridge_work_uses_one_issued_exact_family_no_labels_or_duration_override() {
    let r = Run::new();
    let (p, c) = r.work_schedule();
    fs::remove_file(r.0.join("train")).unwrap();
    fs::remove_file(r.0.join("h")).unwrap();
    r.run(false, "i", true);
    let out = r.terminal("w", &[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let i = r.read("i");
    let w = r.read("w");
    assert_eq!(w["status"], "issued");
    for f in [
        "model_sha256",
        "query_sha256",
        "lift_sha256",
        "plan_sha256",
        "qualification_sha256",
    ] {
        assert_eq!(w[f], i[f]);
    }
    assert_eq!(w["issue_sha256"], r.hash("i"));
    let x = &i["projection_cf"][0][0];
    assert!(x[1][1].as_str().unwrap().len() > 128);
    // I=[x,-x,x,-x]; V=[-1,1,1,-1] microvolts. Multiplying and integrating
    // the lines per interval gives -x, 0, +2x. These are not segment powers.
    assert_eq!(w["result"]["work_j_cf"], json!([x, x]));
    for a in w["result"]["witnesses"].as_array().unwrap() {
        assert_eq!(a["work_j_cf"], *x);
        for j in 0..4 {
            assert_eq!(a["currents_cf"][j], i["projection_cf"][j][0]);
        }
    }
    // No command-side schedule, input observations or manual plane permitted.
    for flag in ["--input", "--dt", "--clock", "--coefficients"] {
        assert!(!r.terminal("bad", &[flag, "never-open"]).status.success());
        assert!(!r.0.join("bad").exists());
    }
    assert!(!r.terminal("w", &[]).status.success()); // no overwrite
    let mut p2 = p;
    let mut c2 = c;
    p2["terminal_work"]["ticks"] = json!([5, 7, 8, 9]);
    c2["terminal_work"]["schedule"] = p2["terminal_work"].clone();
    r.put("p", &p2);
    r.put("c", &c2);
    r.bind();
    // Even a jointly edited, otherwise valid plan/certificate cannot reuse I.
    assert!(!r.terminal("bad", &[]).status.success());
    assert!(!r.0.join("bad").exists());
    fs::rename(r.0.join("i"), r.0.join("prior")).unwrap();
    r.run(false, "i", true);
    assert!(r.terminal("w2", &[]).status.success());
    let mut neg = x.clone();
    neg[0] = true.into();
    assert_eq!(r.read("w2")["result"]["work_j_cf"], json!([neg, neg]));
}
#[test]
fn ridge_work_refuses_misaligned_or_missing_clock_residual_and_path_evidence() {
    let r = Run::new();
    let (p, c) = r.work_schedule();
    for flag in [
        "independently_qualified_linear_voltage_and_current",
        "independently_qualified_achieved_schedule",
        "independently_qualified_joint_residual_box",
    ] {
        let mut v = c.clone();
        v["terminal_work"][flag] = json!(false);
        r.put("c", &v);
        r.bind();
        r.run(false, "i", true);
        assert!(r.terminal("w", &[]).status.success());
        let w = r.read("w");
        assert_eq!(w["status"], "hold_unqualified_work_schedule_or_residuals");
        assert!(w["result"].is_null());
        fs::remove_file(r.0.join("i")).unwrap();
        fs::remove_file(r.0.join("w")).unwrap();
    }
    for (field, value, both) in [
        ("clock_id", json!("different-clock"), false),
        ("tick_ns", json!([1, 1]), false),
        ("ticks", json!([5, 7, 8, 9]), false),
        ("ticks", json!([5, 6, 6, 9]), true),
        ("ticks", json!([5, 7, 9]), true),
        ("ticks", json!([6, 7, 8, 9]), true),
        ("ticks", json!([5, 6, 7, 8]), true),
        ("tick_ns", json!([1, 0]), true),
    ] {
        let mut cc = c.clone();
        let mut pp = p.clone();
        cc["terminal_work"]["schedule"][field] = value.clone();
        if both {
            pp["terminal_work"][field] = value;
        }
        r.put("p", &pp);
        r.put("c", &cc);
        r.bind();
        r.run(false, "i", true);
        assert!(!r.terminal("bad", &[]).status.success(), "accepted {field}");
        assert!(!r.0.join("bad").exists());
        fs::remove_file(r.0.join("i")).unwrap();
    }
    for (drop_plan, drop_cert, unqualified) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let mut cc = c.clone();
        let mut pp = p.clone();
        if drop_plan {
            pp.as_object_mut().unwrap().remove("terminal_work");
        }
        if drop_cert {
            cc.as_object_mut().unwrap().remove("terminal_work");
        }
        if unqualified {
            cc["independently_qualified_support"] = json!(false);
        }
        r.put("p", &pp);
        r.put("c", &cc);
        r.bind();
        r.run(false, "i", true);
        assert!(r.terminal("w", &[]).status.success());
        let w = r.read("w");
        assert_eq!(
            w["status"],
            if unqualified {
                "hold_unqualified_transfer"
            } else {
                "hold_missing_work_schedule_or_qualification"
            }
        );
        assert!(w["result"].is_null());
        fs::remove_file(r.0.join("w")).unwrap();
        fs::remove_file(r.0.join("i")).unwrap();
    }
}

#[test]
fn ridge_work_cannot_rebind_an_independent_hard_residual_certificate() {
    let r = Run::new();
    let (mut p, mut c) = r.work_schedule();
    r.run(false, "i", true);
    assert!(r.terminal("w", &[]).status.success());
    assert_eq!(r.read("w")["status"], "issued");
    // Make the original box nonzero and independently bind that exact box while preserving inputs.
    p["radius"] = json!([1, 10]);
    c["hard_residual_box"]["radius"] = p["radius"].clone();
    r.put("p", &p);
    r.put("c", &c);
    r.bind();
    r.run(false, "valid-nonzero", true);
    // A caller cannot use the same exact certificate to authorize a narrower residual band,
    // even by asking for an entirely new issue and recomputing plan digests.
    p["radius"] = json!([0, 1]);
    r.put("p", &p);
    r.bind();
    r.run(false, "rebinding-forbidden", false);
    assert!(!r.0.join("rebinding-forbidden").exists());
    // Dropping the separate ordered box allows general point/interval issue, but not hard work.
    c.as_object_mut().unwrap().remove("hard_residual_box");
    r.put("c", &c);
    r.bind();
    fs::remove_file(r.0.join("i")).unwrap();
    r.run(false, "i", true);
    assert!(r.terminal("missing-hard-box", &[]).status.success());
    assert_eq!(
        r.read("missing-hard-box")["status"],
        "hold_unqualified_work_schedule_or_residuals"
    );
    assert!(r.read("missing-hard-box")["result"].is_null());
}
