use super::*;

const CMD: &str = "predict-iv-ridge-work-charge-modes";

fn action(r: &Run, out: &str, extra: &[&str]) -> std::process::Output {
    let mut a = vec![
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
    a.extend_from_slice(extra);
    r.call(&a)
}
fn set(r: &Run, p: &Value, c: &Value) {
    r.put("p", p);
    r.put("c", c);
    r.bind();
}
fn issue(r: &Run, p: &Value, c: &Value) {
    set(r, p, c);
    if r.0.join("i").exists() {
        fs::remove_file(r.0.join("i")).unwrap();
    }
    r.run(false, "i", true);
}
fn packets(r: &Run, target: Value, flat: bool, radius: i64) -> (Value, Value) {
    if flat {
        super::work_charge::flat(r, radius);
    } else {
        r.work_schedule();
    }
    let mut p = r.read("p");
    let mut c = r.read("c");
    let tick = p["terminal_work"]["tick_ns"].clone();
    p.as_object_mut().unwrap().remove("terminal_work");
    c.as_object_mut().unwrap().remove("terminal_work");
    let time = json!({"clock_id":"bench","tick_ns":tick,"schedules":[{"id":"A","ticks":[5,6,7,9]},{"id":"B","ticks":[5,6,8,9]}]});
    p["timing_modes"] = json!({"registered_tick":1,"time_support":time,"target_j_c":target});
    c["timing_modes"] = json!({"model_sha256":p["model_sha256"],"query_sha256":p["query_sha256"],"lift_sha256":p["lift_sha256"],
         "owner":p["owner"],"scales_a":p["scales_a"],"radius":p["radius"],"support":c["support"],"time_support":time,
         "independently_qualified_common_bridge_clock":true,
         "independently_qualified_exhaustive_achieved_schedules":true,"independently_qualified_linear_voltage_and_current":true,
         "independently_qualified_full_curve_family_for_each_schedule":true});
    (p, c)
}
fn valid(r: &Run, out: &str) -> Value {
    let got = action(r, out, &[]);
    assert!(
        got.status.success(),
        "{}",
        String::from_utf8_lossy(&got.stderr)
    );
    r.read(out)
}

#[test]
fn two_real_fit_clock_lines_exclude_convex_gap_and_recover_one_complete_curve() {
    let r = Run::new();
    let (mut p, c) = packets(&r, json!([[9, 4_000_000], [6, 1]]), true, 0);
    fs::remove_file(r.0.join("train")).unwrap();
    fs::remove_file(r.0.join("h")).unwrap();
    issue(&r, &p, &c);
    let absent = valid(&r, "gap");
    assert_eq!(absent["schema"], "clotho.iv-ridge-work-charge-modes.v1");
    assert_eq!(absent["status"], "issued");
    assert_eq!(absent["result"]["attainable"], false);
    assert_eq!(absent["result"]["attaining_mode_ids"], json!([]));
    assert!(absent["result"]["modes"]
        .as_array()
        .unwrap()
        .iter()
        .all(|v| v["witness"].is_null() && v["vertices"].as_array().unwrap().len() == 2));
    p["timing_modes"]["target_j_c"] = json!([[3, 2_000_000], [6, 1]]);
    issue(&r, &p, &c);
    let v = valid(&r, "yes");
    assert_eq!(v["result"]["attaining_mode_ids"], json!(["A"]));
    let w = &v["result"]["modes"][0]["witness"];
    let three_halves = json!([false, ["1", "10"]]);
    let zero = json!([false, ["0"]]);
    assert_eq!(w["gain_zero_cf"], json!([three_halves, zero]));
    assert!(w["currents_cf"]
        .as_array()
        .unwrap()
        .iter()
        .all(|x| *x == three_halves));
    assert_eq!(w["vertex_weights_cf"].as_array().unwrap().len(), 2);
    assert!(v["result"]["modes"][1]["witness"].is_null());
    p["timing_modes"]["target_j_c"] = json!([[3, 1_000_000], [6, 1]]);
    issue(&r, &p, &c);
    assert_eq!(
        valid(&r, "only-b")["result"]["attaining_mode_ids"],
        json!(["B"])
    );
}

#[test]
fn full_box_can_make_both_modes_attainable_and_tiny_model_remains_exact() {
    let r = Run::new();
    let (p, c) = packets(&r, json!([[0, 1], [0, 1]]), true, 1);
    issue(&r, &p, &c);
    let v = valid(&r, "both");
    assert_eq!(v["result"]["attaining_mode_ids"], json!(["A", "B"]));
    for m in v["result"]["modes"].as_array().unwrap() {
        assert!(m["vertices"].as_array().unwrap().len() > 4);
        assert!(m["witness"]["currents_cf"]
            .as_array()
            .unwrap()
            .iter()
            .all(|x| *x == json!([false, ["0"]])));
    }
    let r = Run::new();
    let (p, c) = packets(&r, json!([[0, 1], [0, 1]]), false, 0);
    issue(&r, &p, &c);
    let v = valid(&r, "tiny");
    assert_eq!(v["result"]["attaining_mode_ids"], json!(["B"]));
    let x = &r.read("i")["projection_cf"][0][0];
    assert!(x[1][1].as_str().unwrap().len() > 128);
    assert_eq!(
        v["result"]["modes"][0]["vertices"][0]["work_charge_cf"],
        json!([x, [false, ["0"]]])
    );
    assert_eq!(v["issue_sha256"], r.hash("i"));
}
#[test]
fn missing_timing_family_and_time_support_scope_are_not_finite_guesses() {
    let r = Run::new();
    let (p, c) = packets(&r, json!([[0, 1], [0, 1]]), false, 0);
    for (j, gate) in [
        "independently_qualified_common_bridge_clock",
        "independently_qualified_exhaustive_achieved_schedules",
        "independently_qualified_linear_voltage_and_current",
        "independently_qualified_full_curve_family_for_each_schedule",
    ]
    .iter()
    .enumerate()
    {
        let mut alt = c.clone();
        alt["timing_modes"][gate] = json!(false);
        issue(&r, &p, &alt);
        let v = valid(&r, &format!("hold-{j}"));
        assert_eq!(
            v["status"],
            "hold_unqualified_timing_or_conditional_curve_family"
        );
        assert!(v["result"].is_null());
    }
    let mut cc = c.clone();
    cc["timing_modes"]["time_support"]["clock_id"] = Value::Null;
    issue(&r, &p, &cc);
    assert!(valid(&r, "unknown-clock")["result"].is_null());
    let mut cc = c.clone();
    cc.as_object_mut().unwrap().remove("hard_residual_box");
    issue(&r, &p, &cc);
    assert!(valid(&r, "no-hard-box")["result"].is_null());
    let mut cc = c.clone();
    cc.as_object_mut().unwrap().remove("timing_modes");
    issue(&r, &p, &cc);
    assert_eq!(
        valid(&r, "unknown")["status"],
        "hold_missing_timing_modes_or_qualification"
    );
    let mut pp = p.clone();
    pp["timing_modes"]["registered_tick"] = p["issue_tick"].clone();
    issue(&r, &pp, &c);
    assert_eq!(valid(&r, "late")["status"], "hold_late_timing_design");
    issue(&r, &p, &c);
    for flag in ["--input", "--clock", "--duration", "--rows"] {
        assert!(!action(&r, "bad", &[flag, "whatever"]).status.success());
        assert!(!r.0.join("bad").exists());
    }
    valid(&r, "keep");
    let keep = r.bytes("keep");
    assert!(!action(&r, "keep", &[]).status.success());
    assert_eq!(r.bytes("keep"), keep);
}
#[test]
fn stale_and_rebound_wrong_certificate_wrong_mode_geometry_are_refused() {
    let r = Run::new();
    let (p, c) = packets(&r, json!([[0, 1], [0, 1]]), false, 0);
    issue(&r, &p, &c);
    let mut changed = p.clone();
    changed["timing_modes"]["target_j_c"] = json!([[4, 1], [1, 1]]);
    set(&r, &changed, &c);
    assert!(!action(&r, "bad", &[]).status.success());
    for (field, replacement) in [
        ("query_sha256", json!("wrong")),
        ("owner", json!("other")),
        ("support", json!([[[2, 1], [0, 1]]])),
        ("radius", json!([8, 1])),
    ] {
        let mut alt = c.clone();
        alt["timing_modes"][field] = replacement;
        issue(&r, &p, &alt);
        assert!(!action(&r, "bad", &[]).status.success());
    }
    for variant in [0, 1, 2, 3] {
        let mut pp = p.clone();
        let mut cc = c.clone();
        if variant == 0 {
            cc["timing_modes"]["time_support"]["clock_id"] = json!("different");
        }
        if variant == 1 {
            cc["timing_modes"]["time_support"]["schedules"][1]["ticks"] = json!([5, 7, 8, 9]);
        }
        if variant == 2 || variant == 3 {
            let bad = if variant == 2 {
                json!([5, 6, 7, 9])
            } else {
                json!([5, 6, 8, 10])
            };
            cc["timing_modes"]["time_support"]["schedules"][1]["ticks"] = bad.clone();
            pp["timing_modes"]["time_support"]["schedules"][1]["ticks"] = bad;
        }
        issue(&r, &pp, &cc);
        assert!(!action(&r, "bad", &[]).status.success());
        assert!(!r.0.join("bad").exists());
    }
}
