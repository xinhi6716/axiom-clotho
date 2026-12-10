use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
fn demo() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/iv-regime-minimax-read/ranking_reversal.json"
    ))
    .unwrap()
}
fn call(dir: &Path, q: &Value) -> bool {
    let src = dir.join("in");
    fs::write(&src, serde_json::to_vec(q).unwrap()).unwrap();
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .args(["plan-iv-regime-minimax-read", "--input"])
        .arg(src)
        .arg("--out")
        .arg(dir.join("out"))
        .output()
        .unwrap()
        .status
        .success()
}
fn run(q: &Value, id: u8) -> Option<Value> {
    let dir = std::env::temp_dir().join(format!("clotho-regime-read-{}-{id}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let ok = call(&dir, q);
    let bytes = fs::read(dir.join("out")).ok();
    assert_eq!(ok, bytes.is_some());
    fs::remove_dir_all(dir).unwrap();
    bytes.map(|b| serde_json::from_slice(&b).unwrap())
}
fn f(n: i64, d: i64) -> Value {
    let (mut a, mut b) = (n.unsigned_abs(), d as u64);
    let mut cf = Vec::new();
    while b > 0 {
        cf.push(format!("{:b}", a / b));
        (a, b) = (b, a % b);
    }
    json!([n < 0, cf])
}
#[test]
fn best_read_changes_when_the_decoder_lacks_the_mode() {
    let p = run(&demo(), 0).unwrap()["plan"].clone();
    assert_eq!(p["best_ids"], json!(["B"]));
    assert_eq!(p["same_mode_only_best_ids"], json!(["A"]));
    assert_eq!(p["no_read_extent_cf"], json!([f(1, 1), f(2, 1)]));
    let a = &p["candidates"][0];
    assert_eq!(a["same_mode_only"]["width_cf"], f(0, 1));
    let full = &a["unidentified"];
    assert_eq!(full["width_cf"], f(1, 2));
    assert_eq!(full["report_cf"], f(5, 4));
    assert_eq!(full["low"]["mode"], "plus");
    assert_eq!(full["low"]["gain_cf"], f(1, 1));
    assert_eq!(full["high"]["mode"], "minus");
    assert_eq!(full["high"]["gain_cf"], f(3, 2));
    assert_eq!(p["candidates"][1]["unidentified"]["width_cf"], f(1, 4));
}
#[test]
fn disjoint_reports_do_not_confuse_modes_but_a_single_shared_endpoint_counts() {
    let mut q = demo();
    q["candidates"].as_array_mut().unwrap().truncate(1);
    let a = &mut q["candidates"][0];
    a["laws"][0]["bias"] = json!([0, 1]);
    a["laws"][1]["bias"] = json!([2, 1]);
    assert_eq!(
        run(&q, 1).unwrap()["plan"]["candidates"][0]["unidentified"]["width_cf"],
        f(0, 1)
    );
    q["candidates"][0]["laws"][1]["bias"] = json!([1, 1]);
    let p = run(&q, 2).unwrap()["plan"].clone();
    let cert = &p["candidates"][0]["unidentified"];
    assert_eq!(cert["width_cf"], f(1, 1));
    assert_eq!(cert["report_cf"], f(2, 1));
    assert_eq!(p["no_read_ties_best"], true);
}
#[test]
fn distinct_calibration_shapes_and_degenerate_projection_are_supported() {
    let mut q = demo();
    q["modes"][0]["vertices"] = json!([[[1, 1], [-1, 1]], [[2, 1], [-1, 1]], [[1, 1], [1, 1]]]);
    q["modes"][1]["vertices"] = json!([[[1, 1], [2, 1]]]);
    q["candidates"].as_array_mut().unwrap().truncate(1);
    q["candidates"][0]["reference"] = json!([0, 1]);
    q["candidates"][0]["laws"][0]["bias"] = json!([0, 1]);
    q["candidates"][0]["laws"][1]["bias"] = json!([-3, 1]);
    let p = run(&q, 3).unwrap()["plan"].clone();
    let a = &p["candidates"][0];
    assert_eq!(a["same_mode_only"]["width_cf"], f(1, 1));
    assert_eq!(a["unidentified"]["width_cf"], f(3, 1));
    assert_eq!(a["unidentified"]["report_cf"], f(-1, 1));
    assert_eq!(a["unidentified"]["low"]["offset_cf"], f(-1, 1));
    assert_eq!(a["unidentified"]["high"]["mode"], "plus");
    assert_eq!(p["no_read_ties_best"], true);
}
#[test]
fn gates_and_bad_packets_never_infer_an_unknown_regime_or_use_a_held_read() {
    let mut p = demo();
    p["candidates"][0]["available_tick"] = json!(20);
    p["candidates"][1]["attainable"] = json!(false);
    let v = run(&p, 4).unwrap();
    assert_eq!(v["status"], "hold_no_eligible");
    assert_eq!(v["plan"]["best_ids"], json!([]));
    assert_eq!(v["plan"]["candidates"][0]["status"], "hold_timing");
    assert_eq!(v["plan"]["candidates"][1]["unidentified"], Value::Null);
    p["clock"] = json!([10, 10, 20]);
    assert_eq!(run(&p, 5).unwrap()["status"], "hold_timing");
    p["catalogue_and_calibration_qualified"] = json!(false);
    p["modes"] = json!([]);
    assert_eq!(run(&p, 6).unwrap()["status"], "hold_unqualified");
    for (i, ptr, val) in [
        (
            7,
            "/target",
            json!({"id":"x","voltage":[0,1],"reference":[1,1],"latent":[0,1],"actual":[1,1]}),
        ),
        (8, "/candidates/0/laws", json!([])),
        (9, "/candidates/0/laws/1/mode", json!("minus")),
        (10, "/candidates/0/laws/0/error", json!([[1, 2], [0, 1]])),
        (11, "/modes/0/vertices/0/0", json!([0, 1])),
        (12, "/candidates/0/cost", json!(2)),
        (13, "/target/voltage", json!([1, 1])),
        (14, "/candidates/1/reference", json!([0, 0])),
    ] {
        let mut q = demo();
        *q.pointer_mut(ptr).unwrap() = val;
        assert!(run(&q, i).is_none());
    }
}
#[test]
fn existing_file_is_not_changed() {
    let dir =
        std::env::temp_dir().join(format!("clotho-regime-read-canary-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("out"), b"keep").unwrap();
    assert!(!call(&dir, &demo()));
    assert_eq!(fs::read(dir.join("out")).unwrap(), b"keep");
    fs::remove_dir_all(dir).unwrap();
}
