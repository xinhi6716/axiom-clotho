#[path = "fixtures/paired_mode_native.rs"]
mod f;
use f::*;
const SCORE: &str = "score-iv-ridge-paired-mode-band";
use serde_json::{json, Value};
fn base(
    name: &str,
) -> (
    std::path::PathBuf,
    Value,
    Value,
    Vec<(&'static str, &'static str)>,
) {
    let (d, _) = setup(name);
    let out = cmd(&d, PRED, &ARGS, "issue", true).unwrap();
    let h = hash(&d.join("issue"));
    let seal = json!({"schema":"clotho.iv-paired-ridge-seal.v1","issue_sha256":h,"recorded_tick":35,"independent_pre_acquisition_publication_qualified":true});
    let mut rows = Vec::new();
    for (i, w) in out["rows"].as_array().unwrap().iter().enumerate() {
        for (j, m) in w["modes"].as_array().unwrap().iter().enumerate() {
            if i == 1 && j == 1 {
                continue;
            }
            let t = m["sweep_start_tick"].as_i64().unwrap();
            let center = &m["curve_a"];
            let mut second = center.clone();
            if i == 2 && j == 1 {
                second[2] = json!(center[2].as_f64().unwrap() + 20.);
            }
            if i == 0 && j == 1 {
                second[2] = json!(center[2].as_f64().unwrap() + 18.);
            } // exactly the inclusive boundary
            rows.push(json!({"owner":w["owner"],"mode":m["mode"],"actual_sweep_start_tick":t,"released_tick":t+6,
             "repeats":[{"id":"pass1","tick":t,"curve_a":center},{"id":"pass2","tick":t+1,"curve_a":second}]}));
        }
    }
    let held = json!({"schema":"clotho.iv-paired-ridge-held.v1","issue_sha256":h,"grid":out["grid"],"actual_paired_owner_order_and_fixture_qualified":true,"rows":rows});
    write(&d, "seal", &seal);
    write(&d, "held", &held);
    let mut a = ARGS.to_vec();
    a.extend([("--issue", "issue"), ("--seal", "seal"), ("--held", "held")]);
    (d, seal, held, a)
}
#[test]
fn one_held_owner_all_modes_all_repeats_all_signed_knots_not_marginal_average() {
    let (d, _, mut h, a) = base("paired-score");
    let s = cmd(&d, SCORE, &a, "scores", true).unwrap();
    assert_eq!(s["summary"]["registered_owners"], 3);
    assert_eq!(s["summary"]["fully_observed_owners"], 2);
    assert_eq!(
        s["summary"]["joint"],
        json!({"issued":3,"scored":2,"covered":1})
    );
    assert_eq!(
        s["summary"]["bonferroni"],
        json!({"issued":0,"scored":0,"covered":0})
    );
    assert_eq!(s["summary"]["joint_vs_separate"]["both_cover"], 1);
    assert_eq!(s["summary"]["joint_vs_separate"]["neither_covers"], 1);
    assert!(s["owners"][1]["joint_covered"].is_null());
    assert_eq!(
        s["owners"][1]["modes"][1]["observation_status"],
        "hold_missing_registered_mode"
    );
    let marginal = s["by_mode"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["mode"] == "gentle")
        .unwrap();
    assert_eq!(
        marginal["joint"],
        json!({"issued":3,"scored":3,"covered":3})
    );
    let mut permuted = h.clone();
    permuted["rows"][0]["repeats"]
        .as_array_mut()
        .unwrap()
        .reverse();
    write(&d, "held", &permuted);
    assert_eq!(
        cmd(&d, SCORE, &a, "permuted", true).unwrap()["summary"],
        s["summary"]
    );
    write(&d, "held", &h);
    let bytes = std::fs::read(d.join("scores")).unwrap();
    cmd(&d, SCORE, &a, "scores", false);
    assert_eq!(std::fs::read(d.join("scores")).unwrap(), bytes);
    h["rows"][0]["repeats"][1]["curve_a"] = Value::Null;
    write(&d, "held", &h);
    let second = cmd(&d, SCORE, &a, "incomplete", true).unwrap();
    assert_eq!(
        second["summary"]["joint"],
        json!({"issued":3,"scored":1,"covered":0})
    );
    cleanup(d)
}
#[test]
fn late_or_unqualified_receipts_and_overlapping_sweeps_cannot_score() {
    let (d, mut s, mut h, a) = base("seals");
    s["recorded_tick"] = json!(40);
    write(&d, "seal", &s);
    let x = cmd(&d, SCORE, &a, "late", true).unwrap();
    assert_eq!(x["summary"]["joint"]["scored"], 0);
    assert_eq!(x["summary"]["fully_observed_owners"], 2);
    assert_eq!(x["summary"]["independently_sealed_issuance"]["joint"], 0);
    s["recorded_tick"] = json!(35);
    s["independent_pre_acquisition_publication_qualified"] = json!(false);
    write(&d, "seal", &s);
    assert_eq!(
        cmd(&d, SCORE, &a, "false", true).unwrap()["summary"]["joint"]["scored"],
        0
    );
    s["independent_pre_acquisition_publication_qualified"] = json!(true);
    write(&d, "seal", &s);
    h["rows"][0]["repeats"][1]["tick"] = json!(50);
    h["rows"][0]["released_tick"] = json!(55);
    write(&d, "held", &h);
    let x = cmd(&d, SCORE, &a, "overlap", true).unwrap();
    assert_eq!(
        x["owners"][0]["modes"][0]["observation_status"],
        "hold_achieved_modes_overlap_or_reverse"
    );
    h["rows"][0]["repeats"][1]["id"] = json!("pass1");
    write(&d, "held", &h);
    assert!(cmd(&d, SCORE, &a, "dup", false).is_none());
    // A valid SHA and recent receipt cannot bless a made-up or mutated model issue.
    let mut forged = read(&d, "issue");
    forged["rows"][0]["modes"][0]["curve_a"][0] = json!(100);
    let sha = hash(&write(&d, "issue", &forged));
    s["issue_sha256"] = json!(sha);
    h["issue_sha256"] = json!(sha);
    write(&d, "seal", &s);
    write(&d, "held", &h);
    assert!(cmd(&d, SCORE, &a, "forged", false).is_none());
    cleanup(d)
}
