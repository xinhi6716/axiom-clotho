#[path = "support/iv_four_read_plan_fixture.rs"]
mod fixture;
use fixture::{ok, plan, plan_query, plane, query, read, run, save, Temp, V};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Output};

fn issue(d: &Path, plan_name: &str, out: &str) -> Output {
    run(d, "issue-planned-iv-four-read-terminal", &["--plan",plan_name,"--out",out])
}

#[test]
fn exact_replay_issues_selected_voltage_in_standard_format_and_scores_later() {
    let work = Temp::new();
    let d = &work.0;
    ok(plan(d, &plan_query(), "plan"));
    ok(issue(d, "plan", "issued"));
    let frozen = fs::read(d.join("issued")).unwrap();
    save(d,"standalone_query",&query());
    ok(run(d,"predict-iv-four-read-terminal",&["--input","standalone_query","--out","standalone"]));
    assert_eq!(frozen, fs::read(d.join("standalone")).unwrap());

    let hash = format!("{:x}", Sha256::digest(&frozen));
    for (name, i, expected) in [
        ("excluded", 18.5, "disjoint"),
        ("retained", 18.46875, "intersects_static_support"),
    ] {
        let held = json!({
            "schema":"clotho.iv-four-read-terminal-observed.v1",
            "case_id":"common-path-fourth","plane":plane(),"qualified":true,
            "prediction_sha256":hash,
            "observation":{"terminal_v":V,"current_a":[i,i]}
        });
        save(d,"held",&held);
        ok(run(d,"score-iv-four-read-terminal",&["--prediction","issued","--input","held","--out",name]));
        assert_eq!(read(d,name)["score"]["relation"], expected);
    }
    assert!(!issue(d,"plan","issued").status.success());
    assert_eq!(frozen,fs::read(d.join("issued")).unwrap());
}

#[test]
fn rejects_no_choice_overrides_reformatted_or_forged_plans_and_never_reads_a_label() {
    let work = Temp::new();
    let d = &work.0;
    ok(plan(d,&plan_query(),"plan"));
    let mut forged = read(d,"plan");
    fs::write(d.join("pretty"),serde_json::to_vec_pretty(&forged).unwrap()).unwrap();
    assert!(!issue(d,"pretty","bad1").status.success());
    forged["selected_terminal_v"] = json!(10000.0);
    save(d,"forged",&forged);
    assert!(!issue(d,"forged","bad2").status.success());

    let mut q = plan_query();
    q["probe_current_a"] = json!([18.46875]);
    ok(plan(d,&q,"no_choice"));
    assert!(!issue(d,"no_choice","bad3").status.success());
    assert!(!run(d,"issue-planned-iv-four-read-terminal",
        &["--plan","plan","--input","held","--out","bad4"]).status.success());
    assert!(!run(d,"issue-planned-iv-four-read-terminal",
        &["--plan","plan","--terminal-v","10000","--out","bad5"]).status.success());
    for bad in 1..=5 { assert!(!d.join(format!("bad{bad}")).exists()); }
}
