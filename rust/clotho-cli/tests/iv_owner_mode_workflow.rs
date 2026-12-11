use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn write(d: &Path, name: &str, v: &Value) -> PathBuf {
    let p = d.join(name);
    fs::write(&p, serde_json::to_vec(v).unwrap()).unwrap();
    p
}
fn hash(p: &Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(p).unwrap()))
}
fn run(d: &Path, name: &str, cmd: &str, args: &[(&str, &Path)], expect: bool) -> Option<Value> {
    let o = d.join(name);
    let mut c = Command::new(env!("CARGO_BIN_EXE_clotho"));
    c.arg(cmd);
    for (k, p) in args {
        c.arg(k).arg(p);
    }
    let r = c.arg("--out").arg(&o).output().unwrap();
    assert_eq!(
        r.status.success(),
        expect,
        "{cmd}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    fs::read(o)
        .ok()
        .map(|v| serde_json::from_slice(&v).unwrap())
}

#[test]
fn row_free_curve_and_prospective_owner_rank_paired_denominators() {
    let d = std::env::temp_dir().join(format!("clotho-owner-mode-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let mut c: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-owner-mode-band/calibration.json"
    ))
    .unwrap();
    let grid = c["grid"].clone();
    let spec = json!({"protocol_id":"p","fixture_id":"fixture","signal_unit":"A","features":["setting"],"grid":grid});
    let vis = |id: &str, x: i64, i: i64, t: i64| json!({"owner":id,"registered_tick":0,"features_ready_tick":1,"issue_tick":i,"sweep_start_tick":t,"features":[x]});
    let obs = grid
        .as_array()
        .unwrap()
        .iter()
        .map(|k| json!({"branch":k["branch"],"bias_uv":k["bias_uv"],"current_a":0}))
        .collect::<Vec<_>>();
    let past = c["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["owner"].as_str().unwrap().to_string())
        .collect::<Vec<_>>();
    let test = ["test-common", "test-rare", "test-unseen", "test-missing"];
    let protected = past
        .iter()
        .map(String::as_str)
        .chain(test)
        .collect::<Vec<_>>();
    let tr = write(
        &d,
        "fit.json",
        &json!({"schema":"clotho.iv-complete-grid-ridge-fit.v1","spec":spec,"alpha":1.0,"held_owners":protected,
      "rows":[{"visible":vis("fit-01",0,3,4),"repeats":[{"repeat_id":"r0","start_tick":4,"points":obs}]},
              {"visible":vis("fit-02",1,3,4),"repeats":[{"repeat_id":"r0","start_tick":4,"points":obs}]}]}),
    );
    run(
        &d,
        "model.json",
        "fit-iv-complete-grid-ridge",
        &[("--input", &tr)],
        true,
    );
    fs::remove_file(tr).unwrap();
    let model = d.join("model.json");
    c["model_sha256"] = json!(hash(&model));
    // Hold the faintly represented mode, but give that mode a wider pooled support.
    for r in c["rows"].as_array_mut().unwrap() {
        if r["mode"] == "rare" {
            r["repeats_a"][1][1] = json!(20);
        }
    }
    let mutate = |o: &mut Value, i: usize| {
        o["rows"][i]["mode_ready_tick"] = json!(3);
    };
    let mut late = c.clone();
    mutate(&mut late, 0);
    let late_file = write(&d, "late.json", &late);
    let late_report = run(
        &d,
        "late-out.json",
        "calibrate-iv-owner-mode-band",
        &[("--input", &late_file)],
        true,
    )
    .unwrap();
    assert!(late_report["modes"].is_null());
    let joined = write(&d, "cal.json", &c);
    let ca = run(
        &d,
        "cal-issued.json",
        "calibrate-iv-owner-mode-band",
        &[("--input", &joined)],
        true,
    )
    .unwrap();
    assert_eq!(ca["modes"]["rare"]["order_rank"], 9);
    assert_eq!(ca["modes"]["common"]["radius_cf"], json!([false, ["1001"]]));
    assert!(ca["modes"]["absent"]["radius_cf"].is_null());
    let cq = write(
        &d,
        "cal-q.json",
        &json!({"schema":"clotho.iv-complete-grid-ridge-query.v1","spec":spec,
       "rows":past.iter().map(|x|vis(x,0,3,4)).collect::<Vec<_>>()}),
    );
    let q = write(
        &d,
        "q.json",
        &json!({"schema":"clotho.iv-complete-grid-ridge-query.v1","spec":spec,
       "rows":test.iter().map(|x|vis(x,0,13,15)).collect::<Vec<_>>()}),
    );
    let mo = write(
        &d,
        "modes.json",
        &json!({"schema":"clotho.iv-ridge-owner-mode-roster.v1","query_sha256":hash(&q),
       "calibration_sha256":hash(&joined),"policy_id":"schedule-policy","same_registered_policy_qualified":true,
       "rows":test.iter().zip(["common","rare","new-mode","common"]).map(|(o,m)|json!({"owner":o,"mode":m,"mode_ready_tick":11,"assigned_before_outcome_qualified":true})).collect::<Vec<_>>()}),
    );
    let ci = d.join("cal-issued.json");
    let args = [
        ("--artifact", model.as_path()),
        ("--calibration", joined.as_path()),
        ("--cal-issued", ci.as_path()),
        ("--cal-query", cq.as_path()),
        ("--input", q.as_path()),
        ("--modes", mo.as_path()),
    ];
    let o = run(
        &d,
        "issue.json",
        "predict-iv-ridge-owner-mode-band",
        &args,
        true,
    )
    .unwrap();
    assert_eq!(
        o["rows"][1]["conditional"]["status"],
        "hold_missing_finite_rank"
    );
    assert_eq!(
        o["rows"][2]["conditional"]["status"],
        "hold_unseen_mode_label"
    );
    assert_eq!(o["rows"][0]["curve_a"], json!([0.0, 0.0, 0.0, 0.0]));
    run(
        &d,
        "issue.json",
        "predict-iv-ridge-owner-mode-band",
        &args,
        false,
    );
    let issue = d.join("issue.json");
    let p = write(
        &d,
        "plan.json",
        &json!({"schema":"clotho.iv-owner-mode-score-plan.v1","grid":grid,"protocol_id":"p","fixture_id":"fixture",
       "policy_id":"schedule-policy","frozen_tick":12,"locked_owner_and_repeat_design_qualified":true,"rows":test.iter().map(|o|json!({"owner":o,"repeat_ids":["a","b"]})).collect::<Vec<_>>()}),
    );
    let mut s = json!({"schema":"clotho.iv-owner-mode-score-seal.v1","plan_sha256":hash(&p),"issue_sha256":hash(&issue),"recorded_tick":14,
       "independent_pre_acquisition_publication_qualified":true});
    let seal = write(&d, "seal.json", &s);
    let held = write(
        &d,
        "held.json",
        &json!({"schema":"clotho.iv-owner-mode-held.v1","grid":grid,"plan_sha256":hash(&p),"issue_sha256":hash(&issue),
       "actual_physical_owners_and_modes_qualified":true,"rows":[
          {"owner":test[0],"mode":"common","actual_sweep_start_tick":15,"released_tick":17,"repeats":[{"id":"a","tick":15,"curve_a":[10,0,0,0]},{"id":"b","tick":16,"curve_a":[0,0,0,0]}]},
          {"owner":test[1],"mode":"rare","actual_sweep_start_tick":15,"released_tick":17,"repeats":[{"id":"a","tick":15,"curve_a":[1,0,0,0]},{"id":"b","tick":16,"curve_a":[0,0,0,0]}]}]}),
    );
    let a = [
        ("--plan", p.as_path()),
        ("--issue", issue.as_path()),
        ("--seal", seal.as_path()),
        ("--held", held.as_path()),
    ];
    let report = run(&d, "score.json", "score-iv-owner-mode-band", &a, true).unwrap();
    assert_eq!(report["summary"]["registered_owners"], 4);
    assert_eq!(
        report["summary"]["conditional"],
        json!({"issued":2,"scored":1,"covered":0})
    );
    assert_eq!(
        report["summary"]["pooled"],
        json!({"issued":4,"scored":2,"covered":2})
    );
    assert_eq!(report["summary"]["common"]["pooled_only_covers"], 1);
    s["recorded_tick"] = json!(15);
    write(&d, "seal.json", &s);
    assert!(
        run(&d, "late-score.json", "score-iv-owner-mode-band", &a, true).unwrap()["summary"]
            .is_null()
    );
    fs::remove_dir_all(d).unwrap();
}
