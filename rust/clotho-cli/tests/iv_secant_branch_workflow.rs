use serde_json::{json, Value};
use std::{fs, process::Command};

fn run(mut p: Value) -> (bool, Option<Value>) {
    let slot = std::env::temp_dir().join(format!(
        "clotho-secants-{}-{}",
        std::process::id(),
        p["case"].as_u64().unwrap()
    ));
    p.as_object_mut().unwrap().remove("case");
    fs::create_dir(&slot).unwrap();
    let i = slot.join("input.json");
    let o = slot.join("result.json");
    fs::write(&i, serde_json::to_vec(&p).unwrap()).unwrap();
    let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("predict-iv-secants")
        .arg("--input")
        .arg(&i)
        .arg("--out")
        .arg(&o)
        .output()
        .unwrap();
    let ans = fs::read(&o)
        .ok()
        .map(|x| serde_json::from_slice(&x).unwrap());
    fs::remove_dir_all(&slot).unwrap();
    (r.status.success(), ans)
}
fn packet() -> Value {
    json!({"case":0,"schema":"clotho.iv-secant-branch-query.v1","qualified":true,
    "calibrated_gain":[[1,1],[2,1]],"calibrated_offset":[[-1,2],[1,2]],"clock":[0,10,20],
    "slope":[[0,1],[1,1]],"rows":[],
    "knots":[
        {"id":"a","voltage":[0,1],"available_tick":1,"reference":[[0,1],[0,1]],"latent":[[0,1],[0,1]]},
        {"id":"b","voltage":[1,1],"available_tick":1,"reference":[[0,1],[0,1]],"latent":[[0,1],[2,1]]},
        {"id":"c","voltage":[2,1],"available_tick":1,"reference":[[0,1],[0,1]],"latent":[[3,1],[3,1]]}
    ]})
}
#[test]
fn all_pairs_and_closed_boundary_and_hold() {
    let mut p = packet();
    assert_eq!(run(p.clone()).1.unwrap()["status"], "incompatible_slope");
    p["case"] = json!(1);
    p["knots"][2]["latent"] = json!([[2, 1], [2, 1]]);
    let w = run(p.clone()).1.unwrap();
    assert_eq!(w["status"], "feasible");
    assert_eq!(w["gain_cf"], json!([[false, ["1"]], [false, ["10"]]]));
    assert_eq!(
        w["witnesses"][0]["device_cf"],
        json!([[true, ["0", "10"]], [false, ["0", "10"]], [false, ["1", "10"]]])
    );
    p["case"] = json!(2);
    p["knots"][2]["available_tick"] = json!(10);
    let z = run(p).1.unwrap();
    assert_eq!(z["status"], "hold");
    assert!(z["witnesses"].is_null());
}
#[test]
fn negative_slopes_preserve_sign_and_reject_voltage_aliases() {
    let mut p = packet();
    p["case"] = json!(3);
    p["slope"] = json!([[-1, 1], [-1, 1]]);
    p["knots"][1]["latent"] = json!([[-3, 1], [2, 1]]);
    p["knots"][2]["latent"] = json!([[-2, 1], [-2, 1]]);
    assert_eq!(run(p.clone()).1.unwrap()["status"], "feasible");
    p["case"] = json!(4);
    p["knots"][2]["voltage"] = json!([2, 2]);
    assert_eq!(run(p), (false, None));
}
