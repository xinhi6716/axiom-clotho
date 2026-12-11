use serde_json::{json, Value};
use std::{fs, process::Command};

const CMD: &str = "predict-iv-drop-guarded-regret-blend";
const LEGACY: &str = "predict-iv-minimax-regret-blend";
#[test]
fn preregistered_guard_issues_only_attained_same_branch_decisions() {
    let p = std::env::temp_dir().join(format!("clotho-guarded-regret-{}", std::process::id()));
    fs::create_dir(&p).unwrap();
    let q0: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv-drop-guarded-regret-blend/query.json"
    ))
    .unwrap();
    let run = |cmd: &str, q: &Value, out: &str| {
        fs::write(p.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&p)
            .args([cmd, "--input", "q", "--out", out])
            .output()
            .unwrap()
            .status
            .success()
    };
    let get = |x: &str| serde_json::from_slice::<Value>(&fs::read(p.join(x)).unwrap()).unwrap();
    let primary_fields = [
        "curve_cf",
        "candidate_weight_cf",
        "worst_regret_cf",
        "witness_oracle_arm",
        "witness_gain_zero_cf",
    ];
    assert!(run(CMD, &q0, "normal"));
    let v = get("normal");
    assert_eq!(v["status"], "issued");
    assert_eq!(v["truth_decision"], "must_drop");
    assert_eq!(v["truth_drop_cf"], json!([[false, ["1"]], [false, ["1"]]]));
    assert_eq!(v["weight_endpoint_included"], json!([true, true]));
    assert_eq!(v["candidate_weight_cf"], json!([false, ["0", "10"]]));
    assert_eq!(
        v["unrestricted_weight_cf"],
        json!([false, ["0", "1100110"]])
    );
    assert_eq!(v["query_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(v["operating_drop"], q0["operating_drop"]);
    assert!(!run(CMD, &q0, "normal"));
    assert_eq!(v, get("normal"));

    let mut q = q0.clone();
    q["rows"][0]["anchor"] = json!([0, 1]);
    q["rows"][2]["anchor"] = json!([10, 1]);
    q["rows"][3]["anchor"] = json!([10, 1]);
    assert!(run(CMD, &q, "open"));
    let open = get("open");
    assert_eq!(open["status"], "hold_unattained_infimum");
    assert_eq!(open["truth_decision"], "must_not_drop");
    assert_eq!(open["weight_endpoint_included"], json!([true, false]));
    assert_eq!(open["infimum_weight_cf"], json!([false, ["0", "10"]]));
    assert!(primary_fields.iter().all(|k| open[*k].is_null()));
    q["rows"][1]["zero_loading"] = json!([0, 1]);
    assert!(run(CMD, &q, "ambiguous"));
    assert_eq!(get("ambiguous")["status"], "hold_ambiguous_drop");
    assert!(get("ambiguous")["weight_support_cf"].is_null());

    q = q0.clone();
    q["rows"][0]["candidate"] = json!([0, 1]);
    assert!(run(CMD, &q, "empty"));
    assert_eq!(get("empty")["status"], "hold_no_feasible_weight");
    assert!(get("empty")["weight_support_cf"].is_null());

    for (name, field, val, status) in [
        (
            "unqualified",
            "independent_truth_support_qualified",
            json!(false),
            "hold_unqualified_support",
        ),
        (
            "route",
            "same_route_and_inputs_qualified",
            json!(false),
            "hold_unqualified_support",
        ),
        (
            "late",
            "independent_truth_ready_tick",
            json!(3),
            "hold_ineligible_chronology",
        ),
        (
            "already",
            "future_sweep_tick",
            json!(3),
            "hold_ineligible_chronology",
        ),
    ] {
        let mut x = q0.clone();
        x[field] = val;
        assert!(run(CMD, &x, name));
        let r = get(name);
        assert_eq!(r["status"], status);
        assert!([
            "truth_decision",
            "truth_drop_cf",
            "unrestricted_weight_cf",
            "curve_cf"
        ]
        .iter()
        .all(|k| r[*k].is_null()));
    }
    q = q0.clone();
    q["operating_drop"]["registered_tick"] = json!(1);
    assert!(run(CMD, &q, "late_rule"));
    assert_eq!(get("late_rule")["status"], "hold_ineligible_chronology");
    assert!(get("late_rule")["unrestricted_regret_cf"].is_null());

    for (name, field, val) in [
        ("branch_join", "left_index", json!(2)),
        ("end", "left_index", json!(5)),
        ("neg", "threshold", json!([-1, 1])),
        ("zero", "threshold", json!([0, 1])),
        ("bad_den", "threshold", json!([1, 0])),
        ("leak_rule", "held_drop", json!(true)),
    ] {
        q = q0.clone();
        q["operating_drop"][field] = val;
        assert!(!run(CMD, &q, name));
        assert!(!p.join(name).exists());
    }
    q = q0.clone();
    q["rows"][0]["current_a"] = json!([1, 1]);
    assert!(!run(CMD, &q, "leak"));
    assert!(!p.join("leak").exists());

    q = q0.clone();
    q["operating_drop"] = Value::Null;
    assert!(!run(CMD, &q, "null"));
    q.as_object_mut().unwrap().remove("operating_drop");
    assert!(!run(CMD, &q, "absent"));
    q = q0.clone();
    q["schema"] = json!("clotho.iv-minimax-regret-blend-query.v1");
    assert!(!run(LEGACY, &q, "legacy_guard"));
    q["operating_drop"] = Value::Null;
    assert!(!run(LEGACY, &q, "legacy_null"));
    q.as_object_mut().unwrap().remove("operating_drop");
    assert!(run(LEGACY, &q, "legacy"));
    assert_eq!(
        get("legacy")["candidate_weight_cf"],
        v["unrestricted_weight_cf"]
    );
    assert_eq!(
        get("legacy")["worst_regret_cf"],
        v["unrestricted_regret_cf"]
    );
    fs::remove_dir_all(&p).unwrap();
}
