use super::*;

const CMD: &str = "predict-iv-ridge-rail-window-ratio";
fn ratio(r: &Run, out: &str, extra: &[&str]) -> std::process::Output {
    let mut args = vec![
        CMD,
        "--artifact",
        "m",
        "--query",
        "q",
        "--lift",
        "l",
        "--plan",
        "p",
        "--qualification",
        "c",
        "--issue",
        "i",
        "--out",
        out,
    ];
    args.extend_from_slice(extra);
    r.call(&args)
}
fn value(r: &Run, out: &str) -> Value {
    let o = ratio(r, out, &[]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    r.read(out)
}
fn reject(r: &Run, out: &str) {
    let o = ratio(r, out, &[]);
    assert!(!o.status.success());
    assert!(!r.0.join(out).exists());
}
fn issue(r: &Run) {
    let i = r.0.join("i");
    if i.exists() {
        fs::remove_file(i).unwrap();
    }
    r.bind();
    r.run(false, "i", true);
}
fn contract() -> Value {
    json!({"registration_id":"design-r","clock_id":"bridge-clock","registered_tick":0,
        "windows":[[0,0],[2,2]],"rails_a":[[[-10,1],[10,1]],[[-10,1],[10,1]],[[-10,1],[10,1]],[[2,1],[5,2]]]})
}
fn register(r: &Run, plan: Value, support: Value) {
    let (mut p, mut c) = (r.read("p"), r.read("c"));
    p["rail_window_ratio"] = plan.clone();
    c["rail_window_ratio"] =
        json!({"owner":p["owner"],"contract":plan,"independently_registered_on_bridge_clock":true});
    c["hard_residual_box"] = json!({"model_sha256":r.hash("m"),"scales_a":p["scales_a"],"radius":p["radius"],
        "independently_qualified_hard_joint_box":true});
    c["support"] = support;
    r.put("c", &c);
    r.put("p", &p);
    issue(r);
}
fn coupled_fit(r: &Run) {
    let mut t = r.read("train");
    t["alpha"] = json!(12);
    let original = t["rows"].as_array().unwrap();
    let rows = (0..4)
        .map(|i| {
            let mut row = original[i % 2].clone();
            row["visible"]["owner"] = json!(format!("sim-{i}"));
            let x = if i % 2 == 0 { -4 } else { 4 };
            for k in row["repeats"][0]["points"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
            {
                k["current_a"] = json!(x);
            }
            row
        })
        .collect::<Vec<_>>();
    t["rows"] = json!(rows);
    r.put("train", &t);
    fs::remove_file(r.0.join("m")).unwrap();
    fs::remove_file(r.0.join("l")).unwrap();
    r.ok(&[
        "fit-iv-complete-grid-ridge",
        "--input",
        "train",
        "--out",
        "m",
    ]);
    r.relift("l");
    fs::remove_file(r.0.join("train")).unwrap();
    fs::remove_file(r.0.join("h")).unwrap();
}
fn cf(mut n: i64, mut d: i64) -> Value {
    let sign = n < 0;
    n = n.abs();
    let mut parts = Vec::new();
    while d != 0 {
        parts.push(format!("{:b}", n / d));
        let a = n % d;
        n = d;
        d = a;
    }
    json!([sign, parts])
}
#[test]
fn ratio_requires_one_fitted_curve_and_all_registered_rails() {
    let r = Run::new();
    coupled_fit(&r);
    let mut p = r.read("p");
    p["radius"] = json!([1, 2]);
    r.put("p", &p);
    register(&r, contract(), json!([[[1, 1], [0, 1]], [[2, 1], [0, 1]]]));
    let j = value(&r, "conditional");
    assert_eq!(j["schema"], "clotho.iv-ridge-rail-window-ratio.v1");
    assert_eq!(j["status"], "issued");
    assert_eq!(j["ratio_unit"], "1");
    assert_eq!(j["current_unit"], "A");
    assert_eq!(j["issue_sha256"], r.hash("i"));
    for k in [
        "model_sha256",
        "query_sha256",
        "lift_sha256",
        "plan_sha256",
        "qualification_sha256",
    ] {
        assert_eq!(j[k], r.read("i")[k]);
    }
    let v = &j["result"];
    assert_eq!(v["ratio_cf"], json!([cf(1, 2), cf(2, 1)]));
    assert_eq!(v["denominator_cf"], json!([cf(1, 1), cf(5, 2)]));
    assert_eq!(
        v["independent_window_ratio_cf"],
        json!([cf(2, 5), cf(5, 2)])
    );
    for (i, (n, d)) in [(1, 2), (2, 1)].into_iter().enumerate() {
        let w = &v["witnesses"][i];
        assert_eq!(w["parameters_cf"], json!([cf(3, 2), cf(0, 1)]));
        assert_eq!(w["means_cf"], json!([cf(n, 1), cf(d, 1)]));
        assert_eq!(
            w["curve_cf"],
            json!([cf(n, 1), cf(1, 1), cf(d, 1), cf(2, 1)])
        );
    }
    let mut relaxed = contract();
    relaxed["rails_a"][3] = json!([[-10, 1], [10, 1]]);
    register(&r, relaxed, json!([[[1, 1], [0, 1]], [[2, 1], [0, 1]]]));
    assert_eq!(
        value(&r, "no_companion_rail")["result"]["ratio_cf"],
        json!([cf(1, 3), cf(3, 1)])
    );
}

#[test]
fn exact_near_zero_fit_is_not_compared_by_projected_float_or_rounded_rail() {
    let r = Run::new();
    let mut a = contract();
    a["rails_a"][3] = json!([[-1, 1], [1, 1]]);
    register(&r, a.clone(), json!([[[1, 1], [0, 1]]]));
    fs::remove_file(r.0.join("train")).unwrap();
    fs::remove_file(r.0.join("h")).unwrap();
    let out = value(&r, "nonzero");
    let d = &out["result"]["denominator_cf"][0];
    assert_eq!(*d, r.read("i")["projection_cf"][2][0]);
    assert!(d[1][1].as_str().unwrap().len() > 128);
    assert_eq!(out["result"]["ratio_cf"], json!([cf(1, 1), cf(1, 1)]));
    a["rails_a"][0] = json!([[0, 1], [0, 1]]);
    register(&r, a, json!([[[1, 1], [0, 1]]]));
    let j = value(&r, "empty");
    assert_eq!(j["status"], "hold_no_jointly_rail_feasible_curve");
    assert!(j["result"].is_null() && j["diagnostic"].is_null());
}

#[test]
fn strict_positivity_requires_a_feasible_full_curve_at_the_zero_witness() {
    let r = Run::new();
    coupled_fit(&r);
    let mut a = contract();
    a["rails_a"][3] = json!([[0, 1], [2, 1]]);
    let s = json!([[[1, 1], [-1, 1]], [[2, 1], [0, 1]]]);
    register(&r, a.clone(), s.clone());
    let v = value(&r, "zero");
    assert_eq!(v["status"], "hold_denominator_not_strictly_positive");
    assert!(v["result"].is_null());
    assert_eq!(
        v["diagnostic"]["denominator_cf"],
        json!([cf(0, 1), cf(2, 1)])
    );
    assert_eq!(
        v["diagnostic"]["minimum_witness"]["curve_cf"],
        json!([cf(0, 1), cf(0, 1), cf(0, 1), cf(0, 1)])
    );
    a["rails_a"][3] = json!([[3, 1], [4, 1]]);
    register(&r, a, s);
    assert_eq!(
        value(&r, "incompatible")["status"],
        "hold_no_jointly_rail_feasible_curve"
    );
}
#[test]
fn new_issue_cannot_borrow_another_policy_owner_or_joint_residual_scope() {
    let r = Run::new();
    let a = contract();
    register(&r, a.clone(), json!([[[1, 1], [0, 1]]]));
    let (p, c) = (r.read("p"), r.read("c"));
    for key in ["m", "q", "l", "c", "p", "i"] {
        let before = r.bytes(key);
        r.pad(key);
        reject(&r, "reject");
        fs::write(r.0.join(key), before).unwrap();
    }
    for opt in ["--input", "--held", "--coefficients", "--rails"] {
        assert!(!ratio(&r, "bad", &[opt, "other"]).status.success());
        assert!(!r.0.join("bad").exists());
    }
    assert!(ratio(&r, "keep", &[]).status.success());
    let keep = r.bytes("keep");
    assert!(!ratio(&r, "keep", &[]).status.success());
    assert_eq!(r.bytes("keep"), keep);
    for x in ["owner", "clock", "window", "rail"] {
        let mut cert = c.clone();
        match x {
            "owner" => cert["rail_window_ratio"]["owner"] = json!("held-Y"),
            "clock" => cert["rail_window_ratio"]["contract"]["clock_id"] = json!("other-clock"),
            "window" => cert["rail_window_ratio"]["contract"]["windows"] = json!([[1, 1], [3, 3]]),
            _ => cert["rail_window_ratio"]["contract"]["rails_a"][0] = json!([[-5, 1], [5, 1]]),
        }
        r.put("c", &cert);
        issue(&r);
        reject(&r, "reject");
    }
    for (k, field, want) in [
        (
            "rail_window_ratio",
            "independently_registered_on_bridge_clock",
            "hold_unqualified_or_late_rail_window",
        ),
        (
            "hard_residual_box",
            "independently_qualified_hard_joint_box",
            "hold_unqualified_or_late_rail_window",
        ),
        ("missing", "none", "hold_missing_rail_window_registration"),
        (
            "hard_absent",
            "none",
            "hold_unqualified_or_late_rail_window",
        ),
    ] {
        let mut cert = c.clone();
        match k {
            "missing" => {
                cert.as_object_mut().unwrap().remove("rail_window_ratio");
            }
            "hard_absent" => {
                cert.as_object_mut().unwrap().remove("hard_residual_box");
            }
            _ => {
                cert[k][field] = false.into();
            }
        }
        r.put("c", &cert);
        issue(&r);
        let j = value(&r, field);
        assert_eq!(j["status"], want);
        assert!(j["result"].is_null());
        fs::remove_file(r.0.join(field)).unwrap();
    }
    let mut late = a.clone();
    late["registered_tick"] = json!(1);
    register(&r, late, json!([[[1, 1], [0, 1]]]));
    assert_eq!(
        value(&r, "late")["status"],
        "hold_unqualified_or_late_rail_window"
    );
    r.put("p", &p);
    let mut wrong = c;
    wrong["hard_residual_box"]["radius"] = json!([1, 10]);
    r.put("c", &wrong);
    r.bind();
    r.run(false, "out-of-scope", false);
}
