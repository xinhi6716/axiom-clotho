use serde_json::{json, Value};
use std::{fs, process::Command};

fn run(p: &Value, n: u64) -> (bool, Option<Value>) {
    let slot = std::env::temp_dir().join(format!("clotho-ratio-{}-{}", std::process::id(), n));
    fs::create_dir(&slot).unwrap();
    let i = slot.join("query");
    let o = slot.join("result");
    fs::write(&i, serde_json::to_vec(p).unwrap()).unwrap();
    let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .args(["predict-iv-read-ratio", "--input"])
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
    json!({"schema":"clotho.iv-read-ratio-query.v1","qualified":true,
    "calibrated_gain":[[1,1],[2,1]],"calibrated_offset":[[0,1],[1,1]],"clock":[0,10,20],"rows":[],
    "numerator":{"id":"num","voltage":[1,1],"available_tick":1,"reference":[[2,1],[2,1]],"latent":[[0,1],[0,1]]},
    "denominator":{"id":"den","voltage":[2,1],"available_tick":1,"reference":[[1,1],[1,1]],"latent":[[0,1],[0,1]]}})
}
#[test]
fn sharp_shared_positive_and_negative_ratios() {
    let mut p = packet();
    let z = run(&p, 0).1.unwrap();
    assert_eq!(z["status"], "predicted");
    assert_eq!(
        z["ratio_cf"],
        json!([[false, ["1", "10"]], [false, ["10"]]])
    );
    assert_eq!(
        z["independent_ratio_cf"],
        json!([[false, ["0", "1", "10"]], [false, ["101"]]])
    );
    p["numerator"]["reference"] = json!([[-2, 1], [-2, 1]]);
    let z = run(&p, 1).1.unwrap();
    assert_eq!(z["ratio_cf"], json!([[true, ["10"]], [true, ["0", "10"]]]));
}
#[test]
fn positivity_requires_a_strict_uniform_bound() {
    let mut p = packet();
    p["denominator"]["reference"] = json!([[0, 1], [0, 1]]);
    let z = run(&p, 2).1.unwrap();
    assert_eq!(z["reason"], "denominator_not_strictly_positive");
    assert!(z["witnesses"].is_null());
    p["denominator"]["voltage"] = json!([2, 2]);
    assert_eq!(run(&p, 3), (false, None));
}
#[test]
fn common_prior_rows_and_preissue_clock() {
    let mut p = packet();
    p["rows"] = json!([{"id":"previous","voltage":[-1,1],"acquired_tick":1,"received_tick":2,"device":[[2,1],[2,1]],"reference":[[1,1],[1,1]],"latent":[[0,1],[0,1]]}]);
    let v = run(&p, 4).1.unwrap();
    assert_eq!(v["ratio_cf"], v["independent_ratio_cf"]);
    assert_eq!(
        v["witnesses"][1]["calibration_rows"][0]["device_cf"],
        json!([false, ["10"]])
    );
    p["rows"][0]["received_tick"] = json!(10);
    assert_eq!(run(&p, 5).1.unwrap()["status"], "hold");
}
