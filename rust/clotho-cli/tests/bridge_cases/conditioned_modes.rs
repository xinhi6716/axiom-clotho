use super::*;
const CMD: &str = "predict-iv-ridge-conditioned-work-charge";
fn setup(r: &Run, flat: bool, target: Value) -> (Value, Value, Value) {
    if flat {
        super::work_charge::flat(r, 1);
    } else {
        r.work_schedule();
    }
    let (mut p, mut c) = (r.read("p"), r.read("c"));
    let tick = p["terminal_work"]["tick_ns"].clone();
    p.as_object_mut().unwrap().remove("terminal_work");
    c.as_object_mut().unwrap().remove("terminal_work");
    let a = json!({"id":"A","ticks":[5,6,7,9]});
    let b = json!({"id":"B","ticks":[5,6,8,9]});
    p["timing_modes"] = json!({"registered_tick":1,"time_support":{"clock_id":"bench","tick_ns":tick,"schedules":[a,b]},"target_j_c":target});
    c["conditioned_modes"] = json!({"evidence_sha256":"","independently_qualified_common_bridge_clock":true,
       "independently_qualified_exhaustive_achieved_schedules":true,"independently_qualified_linear_voltage_and_current":true});
    let atom = |g: i64, err: i64| json!({"gain_zero":[[g,1],[0,1]],"residual_a":vec![[err,1];4]});
    let mode = |s: &Value, atoms: Value| {
        json!({"id":s["id"],"ticks":s["ticks"],"atoms":atoms,"qualified_at_tick":2,
        "valid_through_tick":9,"independently_qualified_exact_joint_convex_support":true})
    };
    let m = if flat {
        json!([
            mode(&a, json!([atom(1, 0), atom(2, 1)])),
            mode(&b, json!([atom(1, 1)]))
        ])
    } else {
        json!([mode(&a, json!([atom(1, 0)])), mode(&b, json!([atom(1, 0)]))])
    };
    let e = json!({"schema":"clotho.iv-ridge-conditioned-modes-evidence.v1","owner":p["owner"],
        "model_sha256":p["model_sha256"],"query_sha256":p["query_sha256"],"lift_sha256":p["lift_sha256"],
        "grid":p["spec"]["grid"],"protocol_id":p["spec"]["protocol_id"],"fixture_id":p["spec"]["fixture_id"],
        "clock_id":"bench","tick_ns":tick,"scales_a":p["scales_a"],"radius":p["radius"],"support":c["support"],
        "calibration_owners":c["calibration_owners"],"modes":m});
    (p, c, e)
}
fn issue(r: &Run, p: &Value, c: &Value, e: &Value) {
    r.put("e", e);
    let mut c = c.clone();
    c["conditioned_modes"]["evidence_sha256"] = r.hash("e").into();
    r.put("p", p);
    r.put("c", &c);
    r.bind();
    if r.0.join("i").exists() {
        fs::remove_file(r.0.join("i")).unwrap();
    }
    r.run(false, "i", true);
}
fn act(r: &Run, out: &str, ok: bool) -> Value {
    let a = r.call(&[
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
        "--evidence",
        "e",
        "--issue",
        "i",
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
fn conditioned_fit_does_not_permute_error_profiles_between_clock_modes() {
    let r = Run::new();
    let (mut p, c, e) = setup(&r, true, json!([[2, 1_000_000], [4, 1]]));
    fs::remove_file(r.0.join("train")).unwrap();
    fs::remove_file(r.0.join("h")).unwrap();
    issue(&r, &p, &c, &e);
    // The old unconditional family would put I=1 on B: (2 microjoules,4 C).
    // The declared B state actually requires I=2, while A at 4 C gives 1 microjoule.
    let w = act(&r, "copied", true);
    assert_eq!(w["status"], "issued");
    assert_eq!(w["result"]["attainable"], false);
    for (j, (u, yes)) in [(2, "A"), (3, ""), (4, "B")].iter().enumerate() {
        p["timing_modes"]["target_j_c"] = json!([[u, 1_000_000], [8, 1]]);
        issue(&r, &p, &c, &e);
        let w = act(&r, &format!("w{j}"), true);
        assert_eq!(
            w["result"]["attaining_mode_ids"],
            if yes.is_empty() {
                json!([])
            } else {
                json!([yes])
            }
        );
        if *yes == "A" {
            let w = &w["result"]["modes"][0]["witness"];
            let half = json!([false, ["0", "10"]]);
            assert_eq!(w["atom_weights_cf"], json!([[0, half], [1, half]]));
            assert_eq!(
                w["gain_zero_cf"],
                json!([[false, ["1", "10"]], [false, ["0"]]])
            );
            assert_eq!(w["currents_cf"], json!(vec![json!([false, ["10"]]); 4]));
        }
    }
    assert_eq!(act(&r, "w0", false), Value::Null); // no clobber
    let old = r.bytes("i");
    r.pad("e");
    act(&r, "bad-hash", false);
    assert!(!r.0.join("bad-hash").exists());
    assert_eq!(old, r.bytes("i"));
}
#[test]
fn conditional_tiny_lift_and_independent_gates() {
    let r = Run::new();
    let (p, c, e) = setup(&r, false, json!([[0, 1], [0, 1]]));
    issue(&r, &p, &c, &e);
    let got = act(&r, "tiny", true);
    let x = r.read("i")["projection_cf"][0][0].clone();
    assert!(x[1][1].as_str().unwrap().len() > 128);
    assert_eq!(
        got["result"]["modes"][0]["vertices"][0]["work_charge_cf"],
        json!([x, [false, ["0"]]])
    );
    assert_eq!(got["result"]["attaining_mode_ids"], json!(["B"]));
    for (j, (key, v)) in [
        (
            "independently_qualified_exact_joint_convex_support",
            json!(false),
        ),
        ("valid_through_tick", json!(8)),
        ("qualified_at_tick", json!(4)),
    ]
    .into_iter()
    .enumerate()
    {
        let mut ez = e.clone();
        ez["modes"][1][key] = v;
        issue(&r, &p, &c, &ez);
        let g = act(&r, &format!("hold{j}"), true);
        assert!(g["status"].as_str().unwrap().starts_with("hold_"));
        assert!(g["result"].is_null());
    }
    let mut cz = c.clone();
    cz["conditioned_modes"]["independently_qualified_common_bridge_clock"] = json!(false);
    issue(&r, &p, &cz, &e);
    assert!(act(&r, "clock", true)["result"].is_null());
    for (j, (k, v)) in [
        ("owner", json!("another")),
        ("model_sha256", json!("0")),
        ("calibration_owners", json!(["held-X"])),
        ("clock_id", json!("nominal")),
    ]
    .into_iter()
    .enumerate()
    {
        let mut ez = e.clone();
        ez[k] = v;
        issue(&r, &p, &c, &ez);
        let no = format!("bad{j}");
        act(&r, &no, false);
        assert!(!r.0.join(no).exists());
    }
    for idx in 0..5 {
        let mut ez = e.clone();
        match idx {
            0 => ez["modes"][1]["atoms"][0]["residual_a"][0] = json!([1, 1]), // hard box zero
            1 => ez["modes"][0]["atoms"][0]["gain_zero"][1] = json!([1, 1]), // allowed by raw rectangle, outside joint polygon
            2 => ez["modes"][1]["ticks"] = json!([5, 6, 7, 9]),
            3 => {
                ez["modes"][1]["atoms"] =
                    json!([ez["modes"][1]["atoms"][0], ez["modes"][1]["atoms"][0]])
            }
            _ => ez["modes"][0]["atoms"][0]["unregistered_outcome"] = json!(1),
        }
        issue(&r, &p, &c, &ez);
        let no = format!("invalid{idx}");
        act(&r, &no, false);
        assert!(!r.0.join(no).exists());
    }
}

#[path = "held_conditioned_curve.rs"]
mod held_conditioned_curve;
