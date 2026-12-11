use super::*;

fn packet(r: &Run, support: Value) -> Value {
    let p = r.read("p");
    json!({"schema":"clotho.iv-current-error-contract.v1","owner":p["owner"],"protocol_id":p["spec"]["protocol_id"],
        "fixture_id":p["spec"]["fixture_id"],"clock_id":"bench","grid":p["spec"]["grid"],"signal_unit":"A",
        "qualified_at_tick":2,"valid_through_tick":9,"independently_qualified_joint_use_with_forecast":true,"support":support})
}
fn bind_error(r: &Run, c: &Value, y: Value) {
    bind(r, "A", y);
    r.put("meter", c);
    let mut rec = r.read("receipt");
    rec["schema"] = json!("clotho.iv-conditioned-curve-error-publication.v1");
    rec["error_contract_sha256"] = json!(r.hash("meter"));
    r.put("receipt", &rec);
    let mut held = r.read("seen");
    held["publication_sha256"] = json!(r.hash("receipt"));
    r.put("seen", &held);
}
fn measured(r: &Run, out: &str, ok: bool) -> Value {
    let rcode = r.call(&[
        "score-iv-ridge-conditioned-curve",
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
        "--evidence",
        "e",
        "--issue",
        "i",
        "--forecast",
        "f",
        "--receipt",
        "receipt",
        "--held",
        "seen",
        "--error-contract",
        "meter",
        "--out",
        out,
    ]);
    assert_eq!(
        rcode.status.success(),
        ok,
        "{}",
        String::from_utf8_lossy(&rcode.stderr)
    );
    if ok {
        r.read(out)
    } else {
        Value::Null
    }
}
fn setup_f() -> Run {
    let r = Run::new();
    let (p, c, e) = setup(&r, true, json!([[2, 1_000_000], [8, 1]]));
    fs::remove_file(r.0.join("train")).unwrap();
    fs::remove_file(r.0.join("h")).unwrap();
    issue(&r, &p, &c, &e);
    act(&r, "f", true);
    r
}
fn symmetric(epsilon: [i64; 2]) -> Value {
    json!({"kind":"coordinate_box","lower_a":vec![[-epsilon[0],epsilon[1]];4],"upper_a":vec![epsilon;4]})
}
#[test]
fn exact_threshold_and_closed_boundary_have_different_decisions() {
    let r = setup_f();
    let y = json!([[1, 1], [2, 1], [2, 1], [5, 2]]);
    let z0 = json!([false, ["0"]]);
    for (i, (eps, intersects, d)) in [
        ([1, 2], false, json!([false, ["0", "100"]])),
        ([3, 4], true, z0.clone()),
        ([4, 5], true, z0.clone()),
    ]
    .into_iter()
    .enumerate()
    {
        bind_error(&r, &packet(&r, symmetric(eps)), y.clone());
        let z = measured(&r, &format!("s{i}"), true);
        assert_eq!(z["status"], "scored");
        assert_eq!(z["result"]["intersects"], intersects);
        assert_eq!(z["result"]["distance_a_cf"], d);
        assert_eq!(z["result"]["separating_normal_cf"].is_null(), intersects);
        assert!(z["result"].get("all_compatible").is_none());
    }
    let b = r.bytes("s2");
    measured(&r, "s2", false);
    assert_eq!(b, r.bytes("s2"));
}
#[test]
fn meter_is_not_selectable_after_observation_or_detachable_from_its_publication() {
    let r = setup_f();
    let c = packet(&r, symmetric([0, 1]));
    let y = json!([[1, 1], [1, 1], [1, 1], [1, 1]]);
    bind_error(&r, &c, y.clone());
    score(&r, "unbound", false);
    assert!(!r.0.join("unbound").exists());
    r.pad("meter");
    measured(&r, "tampered", false);
    assert!(!r.0.join("tampered").exists());
    for (i, (field, val, reason)) in [
        (
            "owner",
            json!("other"),
            "hold_unmatched_meter_contract_scope",
        ),
        (
            "clock_id",
            json!("lateclock"),
            "hold_unmatched_meter_contract_scope",
        ),
        (
            "qualified_at_tick",
            json!(4),
            "hold_unqualified_or_stale_meter_contract",
        ),
        (
            "valid_through_tick",
            json!(8),
            "hold_unqualified_or_stale_meter_contract",
        ),
        (
            "independently_qualified_joint_use_with_forecast",
            json!(false),
            "hold_unqualified_or_stale_meter_contract",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut bad = c.clone();
        bad[field] = val;
        bind_error(&r, &bad, y.clone());
        let z = measured(&r, &format!("h{i}"), true);
        assert_eq!(z["status"], reason);
        assert!(z["held_sha256"].is_null());
        assert!(z["result"].is_null());
    }
    let mut bad = c.clone();
    bad["support"]["upper_a"][0] = json!([-1, 1]);
    bind_error(&r, &bad, y.clone());
    measured(&r, "reversed", false);
    assert!(!r.0.join("reversed").exists());
    bind_error(&r, &c, y);
    let mut h = r.read("seen");
    h["observed_a"][1] = Value::Null;
    r.put("seen", &h);
    assert_eq!(
        measured(&r, "missing", true)["status"],
        "hold_incomplete_signed_current_trajectory"
    );
}

#[path = "held_conditioned_meter_profiles.rs"]
mod profiles;
