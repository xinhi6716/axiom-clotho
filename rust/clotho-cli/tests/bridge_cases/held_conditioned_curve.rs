use super::*;

fn bind(r: &Run, mode: &str, y: Value) {
    let p = r.read("p");
    let m = &p["timing_modes"]["time_support"];
    let sched = m["schedules"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["id"] == mode)
        .unwrap();
    let f = r.hash("f");
    r.put("receipt",&json!({"schema":"clotho.iv-conditioned-curve-publication.v1","forecast_sha256":f,"clock_id":m["clock_id"],
        "available_tick":p["issue_tick"],"independently_attested_before_sweep":true}));
    r.put("seen",&json!({"schema":"clotho.iv-conditioned-curve-held.v1","publication_sha256":r.hash("receipt"),
        "forecast_sha256":f,"owner":p["owner"],"mode_id":mode,"protocol_id":p["spec"]["protocol_id"],
        "fixture_id":p["spec"]["fixture_id"],"clock_id":m["clock_id"],"grid":p["spec"]["grid"],
        "ticks":sched["ticks"],"tick_ns":m["tick_ns"],"signal_unit":"A","observed_a":y,
        "received_tick":p["sweep_end_tick"],"actual_voltage_clock_and_same_path_qualified":true}));
}
fn score(r: &Run, out: &str, ok: bool) -> Value {
    let a = r.call(&[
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
        "--issue",
        "i",
        "--evidence",
        "e",
        "--forecast",
        "f",
        "--receipt",
        "receipt",
        "--held",
        "seen",
        "--out",
        out,
    ]);
    assert_eq!(
        a.status.success(),
        ok,
        "{}",
        String::from_utf8_lossy(&a.stderr)
    );
    if ok {
        r.read(out)
    } else {
        Value::Null
    }
}
#[test]
fn common_curve_separates_identical_terminal_work_charge_and_zero_marginal_error() {
    let r = Run::new();
    let (p, c, e) = setup(&r, true, json!([[2, 1_000_000], [8, 1]]));
    fs::remove_file(r.0.join("train")).unwrap();
    fs::remove_file(r.0.join("h")).unwrap();
    issue(&r, &p, &c, &e);
    act(&r, "f", true);
    bind(&r, "A", json!([[1, 1], [2, 1], [2, 1], [5, 2]]));
    let z = score(&r, "z", true);
    assert_eq!(z["status"], "scored");
    let v = &z["result"];
    assert_eq!(v["curve_compatible"], false);
    assert_eq!(v["work_charge_compatible"], true);
    let full = json!([false, ["0", "1", "11"]]);
    let zero = json!([false, ["0"]]);
    assert_eq!(v["distance_a_cf"], full);
    assert_eq!(v["marginal_distance_a_cf"], zero);
    let center = json!([false, ["1", "1", "11"]]); // 7/4 A
    assert_eq!(v["nearest_currents_a_cf"], json!(vec![center; 4]));
    let h = json!([false, ["0", "10"]]);
    assert_eq!(
        v["separating_normal_cf"],
        json!([[true, ["0", "10"]], zero, zero, h])
    );
    bind(&r, "A", json!(vec![[2, 1]; 4]));
    let w = score(&r, "inside", true);
    assert_eq!(w["result"]["curve_compatible"], true);
    assert_eq!(
        w["result"]["observed_work_charge_cf"],
        v["observed_work_charge_cf"]
    );
    assert_eq!(w["result"]["atom_weights_cf"], json!([[0, h], [1, h]]));
    assert!(w["result"]["separating_normal_cf"].is_null());
    let bytes = r.bytes("inside");
    score(&r, "inside", false);
    assert_eq!(r.bytes("inside"), bytes);
}
#[test]
fn hidden_projected_atom_survives_and_false_chronology_or_missing_current_never_scores() {
    let r = Run::new();
    let (p, c, mut e) = setup(&r, true, json!([[0, 1], [0, 1]]));
    let mut another = e["modes"][0]["atoms"][0].clone();
    another["residual_a"] = json!([[-1, 1], [0, 1], [0, 1], [1, 2]]);
    e["modes"][0]["atoms"][1] = another;
    issue(&r, &p, &c, &e);
    let f = act(&r, "f", true);
    assert_eq!(
        f["result"]["modes"][0]["vertices"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    bind(&r, "A", json!([[0, 1], [1, 1], [1, 1], [3, 2]]));
    let v = score(&r, "covered", true);
    assert_eq!(v["result"]["atom_weights_cf"], json!([[1, [false, ["1"]]]]));
    let saved = r.read("seen");
    for (i, (field, val)) in [
        ("mode_id", json!("B")),
        ("ticks", json!([5, 7, 8, 9])),
        ("owner", json!("other")),
        ("clock_id", json!("different")),
        ("observed_a", json!([[0, 1], null, [1, 1], [3, 2]])),
        ("grid", Value::Null),
        ("received_tick", json!(8)),
        ("actual_voltage_clock_and_same_path_qualified", json!(false)),
    ]
    .iter()
    .enumerate()
    {
        let mut h = saved.clone();
        h[*field] = val.clone();
        r.put("seen", &h);
        assert!(score(&r, &format!("hold{i}"), true)["result"].is_null());
    }
    r.put("seen", &saved);
    let mut late = r.read("receipt");
    late["available_tick"] = json!(5);
    r.put("receipt", &late);
    assert_eq!(
        score(&r, "late", true)["status"],
        "hold_unverified_pre_sweep_publication"
    );
    let mut f = r.read("f");
    f["result"]["attainable"] = json!(true);
    r.put("f", &f);
    bind(&r, "A", json!([[0, 1], [1, 1], [1, 1], [3, 2]]));
    score(&r, "tampered", false);
    assert!(!r.0.join("tampered").exists());
}
#[test]
fn arbitrary_width_fit_is_not_reduced_to_small_fraction_during_later_scoring() {
    let r = Run::new();
    let (p, c, e) = setup(&r, false, json!([[0, 1], [0, 1]]));
    issue(&r, &p, &c, &e);
    act(&r, "f", true);
    bind(&r, "A", json!([[0, 1], [0, 1], [0, 1], [0, 1]]));
    let v = score(&r, "tiny-result", true);
    assert!(!v["result"]["curve_compatible"].as_bool().unwrap());
    assert!(v["result"]["distance_a_cf"][1][1].as_str().unwrap().len() > 128);
}

#[path = "held_conditioned_meter.rs"]
mod meter;
