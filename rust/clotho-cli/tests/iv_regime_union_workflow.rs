use serde_json::{json, Value};
use std::{fs, process::Command};
fn run(q: &Value, i: u8) -> (bool, Option<Value>) {
    let d = std::env::temp_dir().join(format!("clotho-regime-union-{}-{i}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let src = d.join("query");
    let dst = d.join("result");
    fs::write(&src, serde_json::to_vec(q).unwrap()).unwrap();
    let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .args(["predict-iv-regime-union", "--input"])
        .arg(&src)
        .arg("--out")
        .arg(&dst)
        .output()
        .unwrap();
    let z = fs::read(dst)
        .ok()
        .map(|f| serde_json::from_slice(&f).unwrap());
    fs::remove_dir_all(d).unwrap();
    (r.status.success(), z)
}
fn packet() -> Value {
    json!({"schema":"clotho.iv-regime-union-query.v1","qualified":true,"clock":[0,8,10],
  "gain":[[1,1],[2,1]],"offset":[[0,1],[0,1]],
  "probes":[{"id":"hi","voltage":[1,1],"reference":[1,1],"latent":[0,1],"report":[3,2],"acquired_tick":3,"received_tick":4},
   {"id":"lo","voltage":[-1,1],"reference":[-1,1],"latent":[0,1],"report":[-3,2],"acquired_tick":3,"received_tick":4}],
  "modes":[{"id":"plus","bias":[[1,4],[-1,4]],"errors":[[[0,1],[0,1]],[[0,1],[0,1]]]},
           {"id":"minus","bias":[[-1,4],[1,4]],"errors":[[[0,1],[0,1]],[[0,1],[0,1]]]}],
  "target":{"id":"target","voltage":[2,1],"reference":[1,1],"latent":[0,1],"available_tick":1}})
}
#[test]
fn disconnected_singletons_do_not_become_interval() {
    let p = packet();
    let a = run(&p, 0).1.unwrap();
    let q5 = json!([false, ["1", "100"]]);
    let q7 = json!([false, ["1", "1", "11"]]);
    assert_eq!(a["hull_cf"], json!([q5, q7]));
    assert_eq!(
        a["components"],
        json!([{"bounds_cf":[q5,q5],"regime_ids":["plus"]},{"bounds_cf":[q7,q7],"regime_ids":["minus"]}])
    );
    assert_eq!(a["regimes"][0]["witnesses"][0]["target_cf"], q5);
}
#[test]
fn merges_touching_and_separates_qualification() {
    let mut p = packet();
    for v in p["modes"].as_array_mut().unwrap() {
        v["errors"] = json!([[[-1, 4], [1, 4]], [[-1, 4], [1, 4]]]);
    }
    let a = run(&p, 1).1.unwrap();
    assert_eq!(
        a["components"],
        json!([{"bounds_cf":[[false,["1"]],[false,["10"]]],"regime_ids":["minus","plus"]}])
    );
    p["qualified"] = json!(false);
    assert_eq!(run(&p, 2).1.unwrap()["status"], "hold");
    p["qualified"] = json!(true);
    p["modes"][1]["id"] = json!("plus");
    assert_eq!(run(&p, 3), (false, None));
}
