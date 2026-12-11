//! Synthetic native fit → row-free model → exact lift → issue → action/score.
use super::*;

fn contract() -> Value {
    json!({"window":[0,1], "threshold":[1,1], "comparison":"gt", "registered_tick":0,
           "joint_residual_box_qualified":true})
}
fn setup(r: &Run, radius: [i64; 2]) {
    let mut p = r.read("p");
    p["window_drop_contract"] = contract();
    p["radius"] = json!(radius);
    let mut c = r.read("c");
    c["hard_residual_box"] = json!({"model_sha256":r.hash("m"),"radius":radius,
        "scales_a":p["scales_a"],"independently_qualified_hard_joint_box":true});
    r.put("p", &p);
    r.put("c", &c);
    sync(r);
}
fn sync(r: &Run) {
    r.bind();
    let p = r.read("p");
    let mut a = p
        .get("window_drop_contract")
        .cloned()
        .unwrap_or_else(contract);
    a["schema"] = json!("clotho.iv-window-drop-action.v1");
    a["plan_sha256"] = r.hash("p").into();
    a["fixture_id"] = p["spec"]["fixture_id"].clone();
    a["owner"] = p["owner"].clone();
    r.put("a", &a);
}
fn act(r: &Run, out: &str, ok: bool) {
    let o = r.call(&[
        "predict-iv-ridge-window-drop",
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
        "--input",
        "a",
        "--out",
        out,
    ]);
    assert_eq!(
        o.status.success(),
        ok,
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    if !ok {
        assert!(!r.0.join(out).exists());
    }
}
fn remove(r: &Run, k: &str) {
    fs::remove_file(r.0.join(k)).unwrap();
}

#[test]
fn action_and_score_share_exact_beyond_u128_centers_without_training_or_held_input() {
    let r = Run::new();
    setup(&r, [0, 1]);
    remove(&r, "train");
    let original_held = r.bytes("h");
    remove(&r, "h");
    r.run(false, "i", true);
    act(&r, "decision", true);
    let p = r.read("decision");
    let i = r.read("i");
    assert_eq!(p["schema"], "clotho.iv-ridge-window-drop-prediction.v1");
    assert_eq!(p["status"], "predicted");
    assert_eq!(p["issue_sha256"], r.hash("i"));
    for (k, file) in [
        ("model_sha256", "m"),
        ("query_sha256", "q"),
        ("lift_sha256", "l"),
        ("qualification_sha256", "c"),
        ("plan_sha256", "p"),
        ("action_sha256", "a"),
    ] {
        assert_eq!(p[k], r.hash(file));
    }
    assert!(i["knots_cf"][0][1][1][1].as_str().unwrap().len() > 128);
    fs::write(r.0.join("h"), original_held).unwrap();
    r.bindheld();
    r.run(true, "s", true);
    let s = r.read("s");
    assert_eq!(s["status"], "scored");
    for w in p["joint_witnesses"].as_array().unwrap() {
        assert_eq!(w["pair_cf"], s["witness_pair_cf"]);
        for j in 0..2 {
            assert_eq!(w["currents_cf"][j], i["projection_cf"][j][0]);
            assert_eq!(w["currents_cf"][j], s["witness_center_cf"][j]);
        }
    }
    assert_eq!(p["joint"]["decision"], "impossible");
    assert_eq!(p["edges"][0]["bias_uv"], json!([-1, 1]));
}

#[test]
fn sub_ulp_drop_above_one_changes_strict_event_even_if_display_rounds_to_one() {
    let r = Run::new();
    setup(&r, [1, 2]);
    r.run(false, "i", true);
    act(&r, "v", true);
    let v = r.read("v");
    let b = &v["joint"]["bounds_cf"];
    // Upper endpoint = 1 + (center_0 - center_1); the small positive term
    // stays within 2^-128 of 1. Binary64(upper)=1 would wrongly rule out >1.
    let hi = b[1][1].as_array().unwrap();
    assert_eq!(b[1][0], false);
    assert_eq!(hi[0], "1");
    assert!(hi[1].as_str().unwrap().len() > 128);
    assert_eq!(1.0_f64 + 2.0_f64.powi(-128), 1.0);
    assert_eq!(v["joint"]["decision"], "abstain");
    assert_eq!(v["joint"]["bounds_cf"], v["edges"][0]["bounds_cf"]);
}

#[test]
fn action_is_prebound_and_requires_an_independent_model_scoped_hard_residual_certificate() {
    let r = Run::new();
    setup(&r, [0, 1]);
    let (plan, cert) = (r.read("p"), r.read("c"));
    for (which, k, x, status) in [
        ("p", "remove", json!(null), "hold_action_not_bound"),
        (
            "p",
            "registered_tick",
            json!(1),
            "hold_action_not_preregistered",
        ),
        (
            "p",
            "joint_residual_box_qualified",
            json!(false),
            "hold_uncertified_residual_box",
        ),
        ("c", "remove", json!(null), "hold_uncertified_residual_box"),
        (
            "c",
            "independently_qualified_hard_joint_box",
            json!(false),
            "hold_uncertified_residual_box",
        ),
        (
            "c",
            "independently_qualified_joint_path",
            json!(false),
            "hold_unqualified_transfer",
        ),
        ("c", "valid_through_tick", json!(4), "hold_ineligible_clock"),
    ] {
        let mut p = plan.clone();
        let mut c = cert.clone();
        match (which, k) {
            ("p", "remove") => {
                p.as_object_mut().unwrap().remove("window_drop_contract");
            }
            ("p", _) => p["window_drop_contract"][k] = x,
            ("c", "remove") => {
                c.as_object_mut().unwrap().remove("hard_residual_box");
            }
            ("c", "independently_qualified_hard_joint_box") => c["hard_residual_box"][k] = x,
            _ => c[k] = x,
        }
        r.put("p", &p);
        r.put("c", &c);
        sync(&r);
        r.run(false, "i", true);
        act(&r, "v", true);
        let v = r.read("v");
        assert_eq!(v["status"], status);
        for f in ["joint", "joint_witnesses", "independent_knots", "edges"] {
            assert!(v[f].is_null());
        }
        remove(&r, "i");
        remove(&r, "v");
    }
    r.put("p", &plan);
    for (k, value) in [
        ("model_sha256", json!("other")),
        ("scales_a", json!([[1, 1]])),
        ("radius", json!([1, 1])),
    ] {
        let mut c = cert.clone();
        c["hard_residual_box"][k] = value;
        r.put("c", &c);
        sync(&r);
        r.run(false, "not-issued", false);
    }
}

#[test]
fn repackaged_issue_changed_frozen_files_branch_joins_and_target_injection_never_publish() {
    let r = Run::new();
    setup(&r, [0, 1]);
    r.run(false, "i", true);
    for key in ["p", "m", "q", "l", "c", "i"] {
        let raw = r.bytes(key);
        r.pad(key);
        act(&r, "bad", false);
        fs::write(r.0.join(key), raw).unwrap();
    }
    let a = r.read("a");
    for (k, x) in [
        ("registered_tick", json!(-1)),
        ("observed", json!([[0, 1]])),
        ("window", json!([1, 2])),
        ("threshold", json!([2, 1])),
        ("owner", json!("other")),
        ("fixture_id", json!("other")),
        ("plan_sha256", json!("other")),
        ("comparison", json!("ge")),
    ] {
        let mut v = a.clone();
        v[k] = x;
        r.put("a", &v);
        act(&r, "bad", false);
    }
    // A new plan hash cannot retroactively authorize the old issue.
    let mut p = r.read("p");
    p["window_drop_contract"]["comparison"] = "ge".into();
    r.put("p", &p);
    sync(&r);
    act(&r, "bad", false);
}
