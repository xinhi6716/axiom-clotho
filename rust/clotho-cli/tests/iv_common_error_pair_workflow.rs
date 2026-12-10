use serde_json::{json, Value};
use std::{fs, process::Command};
fn run(q: &Value, i: u8) -> (bool, Option<Value>) {
    let d = std::env::temp_dir().join(format!("clotho-common-error-{}-{i}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let src = d.join("query");
    let dst = d.join("result");
    fs::write(&src, serde_json::to_vec(q).unwrap()).unwrap();
    let code = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .args(["predict-iv-common-error-pair", "--input"])
        .arg(&src)
        .arg("--out")
        .arg(&dst)
        .output()
        .unwrap();
    let o = fs::read(&dst)
        .ok()
        .map(|x| serde_json::from_slice(&x).unwrap());
    fs::remove_dir_all(d).unwrap();
    (code.status.success(), o)
}
fn packet() -> Value {
    json!({"schema":"clotho.iv-common-error-pair-query.v1","qualified":true,"clock":[0,8,10],
 "gain":[[1,1],[2,1]],"offset":[[-1,1],[1,1]],"common_error":[[-1,5],[1,5]],
 "probes":[{"id":"plus","voltage":[1,1],"reference":[1,1],"latent":[0,1],"report":[3,2],"error":[[-1,20],[1,20]],"acquired_tick":3,"received_tick":4},
 {"id":"minus","voltage":[-1,1],"reference":[-1,1],"latent":[0,1],"report":[-3,2],"error":[[-1,20],[1,20]],"acquired_tick":3,"received_tick":5}],
 "target":{"id":"future","voltage":[2,1],"reference":[2,1],"latent":[0,1],"available_tick":0}})
}
fn f(v: &Value) -> f64 {
    let s = if v[0] == true { -1.0 } else { 1.0 };
    s * v[1].as_array().unwrap().iter().rev().fold(0.0, |a, b| {
        let t = i64::from_str_radix(b.as_str().unwrap(), 2).unwrap() as f64;
        if a == 0.0 {
            t
        } else {
            t + 1.0 / a
        }
    })
}
#[test]
fn exact_common_nuisance_and_hypothetical_independent_control() {
    let a = run(&packet(), 0).1.unwrap();
    assert_eq!(a["status"], "predicted");
    for (i, s) in [-1.0, 1.0].iter().enumerate() {
        let w = &a["witnesses"][i];
        let g = f(&w["gain_cf"]);
        let b = f(&w["offset_cf"]);
        let c = f(&w["shared_error_cf"]);
        let e = &w["local_errors_cf"];
        assert!((g + b + c + f(&e[0]) - 1.5).abs() < 1.0e-10);
        assert!((-g + b + c + f(&e[1]) + 1.5).abs() < 1.0e-10);
        assert!((f(&a["target_cf"][i]) - (3.0 + s * 0.30)).abs() < 1.0e-10);
        assert!((f(&a["independent_target_cf"][i]) - (3.0 + s * 0.50)).abs() < 1.0e-10);
    }
}
#[test]
fn mismatch_and_incompatible_shared_world() {
    let mut q = packet();
    q["probes"][1]["acquired_tick"] = json!(4);
    assert_eq!(run(&q, 1).1.unwrap()["status"], "hold");
    q["probes"][1]["acquired_tick"] = json!(3);
    q["gain"] = json!([[13, 10], [13, 10]]);
    let z = run(&q, 2).1.unwrap();
    assert_eq!(z["status"], "incompatible");
    assert!(!z["independent_target_cf"].is_null());
    q["target"]["voltage"] = json!([2, 2]);
    assert_eq!(run(&q, 3), (false, None));
}
