use serde_json::{json,Value};
use std::{fs,process::Command};

#[test]
fn scores_identical_rosters_and_fails_closed_on_missing_or_duplicate() {
    let d=std::env::temp_dir().join(format!("clotho-native-repeat-score-{}",std::process::id()));
    fs::create_dir(&d).unwrap();
    let a=json!({"device":"a","group":"g","ordinal":2});
    let b=json!({"device":"b","group":"h","ordinal":2});
    let mut req=json!({
        "schema":"clotho-repeat-endpoint-paired-request-v1","bins":4,
        "uniform_mixture":0.05,"weighting":"equal_device","expected":[a.clone(),b.clone()],
        "rows":[
            {"key":a,"observed":1,"candidate":[0,1,0,0],"control":[0,0,1,0]},
            {"key":b,"observed":2,"candidate":[0,0,1,0],"control":[0,0,1,0]}
        ]
    });
    let run=|o:&str| Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&d)
        .args(["score-repeat-endpoint","--input","input","--out",o]).output().unwrap();
    fs::write(d.join("input"),serde_json::to_vec(&req).unwrap()).unwrap();
    let o=run("result");
    assert!(o.status.success(),"{}",String::from_utf8_lossy(&o.stderr));
    let s:Value=serde_json::from_slice(&fs::read(d.join("result")).unwrap()).unwrap();
    assert_eq!(s["repeats"],2);
    assert_eq!(s["devices"],2);
    assert_eq!(s["candidate_raw_zero_count"],0);
    assert_eq!(s["control_raw_zero_count"],1);
    assert_eq!(s["candidate"]["raw_rps"],0.0);
    assert!((s["delta"]["raw_rps"].as_f64().unwrap()+1.0/6.0).abs()<1e-12);
    req["rows"].as_array_mut().unwrap().pop();
    fs::write(d.join("input"),serde_json::to_vec(&req).unwrap()).unwrap();
    assert!(!run("missing").status.success());
    assert!(!d.join("missing").exists());
    let row=req["rows"][0].clone();
    req["rows"].as_array_mut().unwrap().push(row);
    fs::write(d.join("input"),serde_json::to_vec(&req).unwrap()).unwrap();
    assert!(!run("duplicate").status.success());
    assert!(!d.join("duplicate").exists());
    fs::remove_dir_all(d).unwrap();
}
