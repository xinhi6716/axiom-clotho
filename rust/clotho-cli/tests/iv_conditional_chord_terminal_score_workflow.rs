#[path = "support/iv_conditional_chord_fixture.rs"]
mod fixture;
use fixture::{issue, ok, plane, query, read, run, save, Temp};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{fs,path::Path,process::Output};

fn held(d: &Path, voltage: [f64;2]) -> Value {
    let raw=fs::read(d.join("issued")).unwrap();
    json!({"schema":"clotho.iv-conditional-chord-terminal-observed.v1","case_id":"inner-kappa",
        "plane":plane(),"prediction_sha256":format!("{:x}",Sha256::digest(raw)),
        "qualified":true,"observation":{"current_a":1.5,"voltage_v":voltage}})
}
fn score(d: &Path, q: &Value, out: &str) -> Output {
    save(d,"held",q);
    run(d,"score-iv-conditional-chord-terminal",&["--prediction","issued","--input","held","--out",out])
}

#[test]
fn delayed_score_distinguishes_irrational_or_rational_nondyadic_neighbors_exactly() {
    let tmp=Temp::new();
    let d=&tmp.0;
    ok(issue(d,&query(),"issued"));
    let p=read(d,"issued");
    let edge=&p["result"]["upper_v"];
    let lo=edge[0].as_f64().unwrap();
    let hi=edge[1].as_f64().unwrap();
    for (name,volt,relation) in [
        ("above",[hi,hi],"disjoint"),
        ("straddle",[lo,hi],"intersects"),
        ("old_vertex_ceiling",[69./8.,69./8.],"intersects"),
        ("far",[12.,12.],"disjoint"),
    ] {
        ok(score(d,&held(d,volt),name));
        assert_eq!(read(d,name)["score"]["relation"],relation);
    }
}

#[test]
fn score_binds_attained_current_identity_and_canonical_prediction() {
    let tmp=Temp::new();
    let d=&tmp.0;
    ok(issue(d,&query(),"issued"));
    let mut q=held(d,[8.5,8.5]);
    q["qualified"]=json!(false);
    ok(score(d,&q,"unqualified"));
    assert_eq!(read(d,"unqualified")["score"]["relation"],"no_prediction");
    q["observation"]["current_a"]=json!(f64::from_bits(1.5f64.to_bits()+1));
    assert!(!score(d,&q,"wrong_i").status.success()&&!d.join("wrong_i").exists());
    q["observation"]["current_a"]=json!(1.5);
    q["plane"]["state_id"]=json!("different");
    assert!(!score(d,&q,"wrong_state").status.success());
    let mut forged=read(d,"issued");
    forged["result"]["upper_v"]=json!([9.,9.]);
    save(d,"issued",&forged);
    assert!(!score(d,&held(d,[8.5,8.5]),"forged").status.success()&&!d.join("forged").exists());
}
