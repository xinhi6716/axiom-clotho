use serde_json::{json, Value};
use std::{fs, process::Command};
fn run(q: &Value, i: u8) -> (bool, Option<Value>) {
    let d = std::env::temp_dir().join(format!("clotho-chord-{}-{i}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let src = d.join("query");
    let dst = d.join("result");
    fs::write(&src, serde_json::to_vec(q).unwrap()).unwrap();
    let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .args(["predict-iv-secants-chord", "--input"])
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
    let knots:Vec<_>=[(0,0,0,"a"),(1,-10,10,"b"),(2,-10,10,"c"),(3,3,3,"d")].iter().map(|(v,l,u,id)|json!({"id":id,"voltage":[v,1],"reference":[[0,1],[0,1]],"latent":[[l,1],[u,1]],"available_tick":0})).collect();
    json!({"schema":"clotho.iv-secant-chord-query.v1","qualified":true,"clock":[0,8,10],"calibrated_gain":[[1,2],[3,2]],"calibrated_offset":[[0,1],[0,1]],"rows":[],"slope":[[0,1],[1,1]],"left_id":"b","right_id":"c","knots":knots})
}
#[test]
fn global_shape_pins_a_pair_of_otherwise_ambiguous_middle_knots() {
    let p = packet();
    let a = run(&p, 0).1.unwrap();
    assert_eq!(a["chord_cf"], json!([[false, ["1"]], [false, ["1"]]]));
    assert_eq!(
        a["unconstrained_chord_cf"],
        json!([[true, ["10100"]], [false, ["10100"]]])
    );
    assert_eq!(
        a["witnesses"][0]["device_cf"],
        json!([
            [false, ["0"]],
            [false, ["1"]],
            [false, ["10"]],
            [false, ["11"]]
        ])
    );
}
#[test]
fn signed_nonuniform_and_late_refusal() {
    let mut q = packet();
    q["slope"] = json!([[-1, 1], [-1, 1]]);
    q["knots"][2]["voltage"] = json!([5, 2]);
    q["knots"][3]["latent"] = json!([[-3, 1], [-3, 1]]);
    assert_eq!(
        run(&q, 1).1.unwrap()["chord_cf"],
        json!([[true, ["1"]], [true, ["1"]]])
    );
    q["knots"][2]["available_tick"] = json!(8);
    assert_eq!(run(&q, 2).1.unwrap()["status"], "hold");
    q["right_id"] = json!("a");
    assert_eq!(run(&q, 3), (false, None));
}
