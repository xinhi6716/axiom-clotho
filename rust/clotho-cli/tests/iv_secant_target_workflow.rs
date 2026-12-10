use serde_json::{json, Value};
use std::{fs, process::Command};
fn run(q: &Value, i: u8) -> (bool, Option<Value>) {
    let d = std::env::temp_dir().join(format!("clotho-secants-target-{}-{i}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let src = d.join("query");
    let dst = d.join("result");
    fs::write(&src, serde_json::to_vec(q).unwrap()).unwrap();
    let code = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .args(["predict-iv-secants-target", "--input"])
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
    json!({"schema":"clotho.iv-secant-target-query.v1","qualified":true,"clock":[0,8,10],
  "calibrated_gain":[[1,2],[3,2]],"calibrated_offset":[[0,1],[0,1]],"rows":[],"slope":[[-1,1],[1,1]],"target_id":"b",
  "knots":[
    {"id":"a","voltage":[0,1],"reference":[[1,1],[1,1]],"latent":[[0,1],[0,1]],"available_tick":0},
    {"id":"b","voltage":[1,1],"reference":[[0,1],[0,1]],"latent":[[-10,1],[10,1]],"available_tick":0},
    {"id":"c","voltage":[2,1],"reference":[[-1,1],[-1,1]],"latent":[[2,1],[2,1]],"available_tick":0}]})
}
#[test]
fn interior_gain_kinks_and_complete_witness_curves() {
    let z = run(&packet(), 0).1.unwrap();
    assert_eq!(z["status"], "predicted");
    assert_eq!(z["target_cf"], json!([[false, ["0"]], [false, ["10"]]]));
    assert_eq!(
        z["unconstrained_target_cf"],
        json!([[true, ["1010"]], [false, ["1010"]]])
    );
    assert_eq!(z["witnesses"][0]["gain_cf"], json!([false, ["1"]]));
    assert_eq!(z["witnesses"][1]["gain_cf"], json!([false, ["1"]]));
    assert_eq!(
        z["witnesses"][0]["device_cf"],
        json!([[false, ["1"]], [false, ["0"]], [false, ["1"]]])
    );
    assert_eq!(
        z["witnesses"][1]["device_cf"],
        json!([[false, ["1"]], [false, ["10"]], [false, ["1"]]])
    );
}
#[test]
fn chronology_target_leak_and_unreachable_slope() {
    let mut q = packet();
    q["knots"][2]["available_tick"] = json!(8);
    assert_eq!(run(&q, 1).1.unwrap()["status"], "hold");
    q["knots"][2]["available_tick"] = json!(0);
    q["knots"][2]["latent"] = json!([[20, 1], [20, 1]]);
    assert_eq!(run(&q, 2).1.unwrap()["status"], "incompatible_slope");
    q["knots"][2]["reported"] = json!([1, 1]);
    assert_eq!(run(&q, 3), (false, None));
}
