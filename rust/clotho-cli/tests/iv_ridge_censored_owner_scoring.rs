#[path = "fixtures/censored_mode_native.rs"]
mod helper;
use helper::*;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const CMD: &str = "score-iv-ridge-censored-owner-band";
fn run(d: &Path, n: &str, ok: bool) -> Option<Value> {
    let mut args = ARGS.to_vec();
    args.extend([("--issue", "issue"), ("--seal", "seal"), ("--held", "held")]);
    cmd(d, CMD, &args, n, ok)
}
fn fixture(id: &str) -> PathBuf {
    let d = setup(id);
    let i = cmd(&d, PRED, &ARGS, "issue", true).unwrap();
    let h = hash(&d.join("issue"));
    write(
        &d,
        "seal",
        &json!({"schema":"clotho.iv-censored-ridge-issued-seal.v1","issue_sha256":h,"recorded_tick":35,"independent_pre_acquisition_publication_qualified":true}),
    );
    let mut cells = vec![];
    for (owner, row) in i["rows"].as_array().unwrap().iter().enumerate() {
        for (m, cell) in row["modes"].as_array().unwrap().iter().enumerate() {
            let t = cell["sweep_start_tick"].as_i64().unwrap();
            let reps = i["repeat_ids"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .rev()
                .map(|(j, id)| {
                    let mut y = vec![json!([[-1, 1], [1, 1]]); 4];
                    if j == 0 && m == 1 {
                        if owner == 1 {
                            y[1] = json!([[15, 1], null]);
                        } else if owner == 2 {
                            y[2] = json!([null, null]);
                        }
                    }
                    json!({"id":id,"tick":t+j as i64,"bounds_a":y})
                })
                .collect::<Vec<_>>();
            cells.push(json!({"owner":row["owner"],"mode":cell["mode"],"target_status":"defined","actual_sweep_start_tick":t,"released_tick":t+3,"repeats":reps}));
        }
    }
    write(
        &d,
        "held",
        &json!({"schema":"clotho.iv-censored-ridge-held.v1","issue_sha256":h,"actual_paired_owner_order_and_fixture_qualified":true,"hard_current_support_qualified":true,"grid":i["grid"],"rows":cells}),
    );
    d
}
#[test]
fn held_censoring_identifies_a_coverage_range_not_a_midpoint_hit_rate() {
    let d = fixture("score-certain-unresolved");
    let r = run(&d, "sc", true).unwrap();
    let s = &r["summary"];
    assert_eq!(s["certain_covered"], 1);
    assert_eq!(s["certain_missed"], 1);
    assert_eq!(s["unresolved"], 1);
    assert_eq!(
        s["covered_count_bounds_on_verified_numerical_owners"],
        json!([1, 2])
    );
    assert_eq!(s["verified_numerical_owners"], 3);
    let mut h = read(&d, "held");
    let rows = h["rows"].as_array_mut().unwrap();
    rows.retain(|v| !(v["owner"] == "new-two" && v["mode"] == "fast"));
    rows.iter_mut().find(|v| v["owner"] == "new-three").unwrap()["target_status"] =
        json!("physically_undefined");
    write(&d, "held", &h);
    let t = run(&d, "non-numeric", true).unwrap();
    assert_eq!(t["summary"]["registered"], 3);
    assert_eq!(t["summary"]["unverified"], 1);
    assert_eq!(t["summary"]["physically_undefined"], 1);
    assert_eq!(
        t["summary"]["covered_count_bounds_on_verified_numerical_owners"],
        json!([1, 1])
    );
    h["hard_current_support_qualified"] = json!(false);
    write(&d, "held", &h);
    assert!(run(&d, "unqualified", true).unwrap()["summary"].is_null());
    cleanup(d);
}
#[test]
fn interval_orientation_future_receipt_digest_and_no_clobber() {
    let d = fixture("score-hard-chronology");
    let mut h = read(&d, "held");
    h["rows"][0]["repeats"][0]["bounds_a"][0] = json!([[11, 1], [-2, 1]]);
    write(&d, "held", &h);
    assert!(run(&d, "malformed", false).is_none());
    std::fs::remove_file(d.join("held")).unwrap();
    let mut s = read(&d, "seal");
    s["recorded_tick"] = json!(40);
    write(&d, "seal", &s);
    let r = run(&d, "late", true).unwrap();
    assert_eq!(r["status"], "hold_not_sealed_before_first_issued_sweep");
    assert!(r["held_sha256"].is_null());
    let b = std::fs::read(d.join("late")).unwrap();
    run(&d, "late", false);
    assert_eq!(b, std::fs::read(d.join("late")).unwrap());
    s["issue_sha256"] = json!("0".repeat(64));
    write(&d, "seal", &s);
    assert!(run(&d, "unbound", false).is_none());
    cleanup(d);
}
