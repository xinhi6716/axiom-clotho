use serde_json::{json, Value};
use std::{fs, process::Command};
#[test]
fn disjoint_timing_hulls_witness_and_fail_closed() {
    let d = std::env::temp_dir().join(format!("clotho-work-charge-modes-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let q: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv-work-charge-modes/query.json"
    ))
    .unwrap();
    let run = |p: &Value, name: &str| {
        fs::write(d.join("input"), serde_json::to_vec(p).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&d)
            .args([
                "predict-iv-work-charge-modes",
                "--input",
                "input",
                "--out",
                name,
            ])
            .output()
            .unwrap()
            .status
            .success()
    };
    let read = |f: &str| serde_json::from_slice::<Value>(&fs::read(d.join(f)).unwrap()).unwrap();
    let cf = |neg: bool, qs: &[&str]| json!([neg, qs]);
    assert!(run(&q, "gap"));
    let r = read("gap");
    assert_eq!(r["status"], "issued");
    assert_eq!(r["attainable"], false);
    assert!(r["modes"]
        .as_array()
        .unwrap()
        .iter()
        .all(|m| m["witness"].is_null() && m["vertices"].as_array().unwrap().len() == 2));
    let mut a = q.clone();
    a["design_target_j_c"] = json!([[4, 1], [3, 1]]);
    assert!(run(&a, "hit"));
    let r = read("hit");
    assert_eq!(r["attainable"], true);
    assert!(r["modes"][1]["witness"].is_null());
    let w = &r["modes"][0]["witness"];
    assert_eq!(w["gain_zero_cf"][0], cf(false, &["1", "10"]));
    assert_eq!(
        w["currents_cf"],
        json!([
            cf(true, &["1", "10"]),
            cf(false, &["1", "10"]),
            cf(false, &["1", "10"]),
            cf(true, &["1", "10"])
        ])
    );
    assert_eq!(
        w["vertex_weights_cf"],
        json!([
            [0, cf(false, &["0", "1", "101"])],
            [1, cf(false, &["0", "110"])]
        ])
    );
    let mut b = a.clone();
    b["signal_unit"] = json!("uA");
    assert!(run(&b, "wrongunit"));
    assert_eq!(read("wrongunit")["attainable"], false);
    b["design_target_j_c"] = json!([[4, 1000000], [3, 1000000]]);
    assert!(run(&b, "micro"));
    assert_eq!(read("micro")["modes"][0]["witness"], *w);
    for (i, (key, change)) in [
        ("clock", json!("other-clock")),
        ("clock", Value::Null),
        ("route", json!("other-route")),
        ("achieved_timing_support_qualified", json!(false)),
        ("ready_tick", json!(3)),
    ]
    .into_iter()
    .enumerate()
    {
        let mut p = a.clone();
        p["schedules"][1][key] = change;
        let name = format!("hold-{i}");
        assert!(run(&p, &name));
        assert!(read(&name)["attainable"].is_null());
        assert!(read(&name)["modes"].is_null());
    }
    let mut unknown = a.clone();
    unknown.as_object_mut().unwrap().remove("clock");
    for mode in unknown["schedules"].as_array_mut().unwrap() {
        mode.as_object_mut().unwrap().remove("clock");
    }
    assert!(run(&unknown, "no-clock"));
    assert_eq!(
        read("no-clock")["status"],
        "hold_unqualified_path_timing_or_history"
    );
    assert!(read("no-clock")["modes"].is_null());
    for key in [
        "exhaustive_elapsed_modes_qualified",
        "linear_segments_and_dwell_invariant_curve_family_qualified",
        "same_path_hard_residual_box_qualified",
    ] {
        let mut p = a.clone();
        p[key] = json!(false);
        let name = format!("hold-{key}");
        assert!(run(&p, &name));
        assert_eq!(
            read(&name)["status"],
            "hold_unqualified_path_timing_or_history"
        );
    }
    for (i, ticks) in [
        json!([0, 1, 3, 4]),
        json!([0, 2, 2, 4]),
        json!([1, 2, 3, 4]),
        json!([0, 2, 4]),
    ]
    .into_iter()
    .enumerate()
    {
        let mut p = a.clone();
        p["schedules"][1]["elapsed_ticks"] = ticks;
        let name = format!("reject-{i}");
        assert!(!run(&p, &name));
        assert!(!d.join(name).exists());
    }
    let mut p = a.clone();
    p["rows"][0]["held_current"] = json!([0, 1]);
    assert!(!run(&p, "leak"));
    assert!(!d.join("leak").exists());
    assert!(!run(&a, "gap"));
    assert_eq!(read("gap")["attainable"], false);
    fs::remove_dir_all(d).unwrap();
}
