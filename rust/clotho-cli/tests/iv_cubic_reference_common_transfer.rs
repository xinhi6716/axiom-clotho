use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
fn run(dir: &Path, name: &str, a: &Value) -> Value {
    let q = dir.join(format!("{name}-in.json"));
    let out = dir.join(format!("{name}-out.json"));
    fs::write(&q, serde_json::to_vec(a).unwrap()).unwrap();
    let cmd = if name.starts_with("plan") {
        "plan-iv-cubic-mirror-design"
    } else {
        "predict-iv-cubic-reference-band"
    };
    let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg(cmd)
        .arg("--input")
        .arg(&q)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    serde_json::from_slice(&fs::read(out).unwrap()).unwrap()
}
#[test]
fn shared_hardware_with_no_temporal_stability_is_not_a_forecast() {
    let d = std::env::temp_dir().join(format!("clotho-cubic-clock-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let mut a: Value = serde_json::from_str(include_str!(
        "../../../examples/iv_cubic_reference_band/quartic_alias.json"
    ))
    .unwrap();
    a["fourth_derivative_abs"] = json!([0, 1]);
    let model = &mut a.as_object_mut().unwrap();
    model.remove("common_transfer_through_predict_qualified");
    let out = run(&d, "missing", &a);
    assert_eq!(out["status"], "hold_unqualified_common_transfer");
    assert!(out["rows"].is_null());
    a["common_transfer_through_predict_qualified"] = json!(false);
    assert!(run(&d, "refused", &a)["rows"].is_null());
    a["common_transfer_through_predict_qualified"] = json!(true);
    assert_eq!(
        run(&d, "qualified", &a)["rows"][0]["support_cf"],
        json!([[false, ["0"]], [false, ["0"]]])
    );
    let mut p = json!({"schema":"clotho.iv-cubic-mirror-design.v1","path_id":"fixture-a","same_path_qualified":true,
         "cartesian_standard_error_qualified":true,"derivative_bound_qualified":true,"radii":[[1,2]],"targets":[[0,1]],
         "errors":[[0,1],[0,1],[0,1],[0,1]],"fourth_derivative_abs":[0,1]});
    let o = run(&d, "plan-unknown", &p);
    assert_eq!(o["status"], "hold_unqualified_common_transfer");
    assert!(o["plan"].is_null());
    p["common_transfer_through_predict_qualified"] = json!(true);
    assert_eq!(run(&d, "plan-qualified", &p)["status"], "planned");
    fs::remove_dir_all(&d).unwrap();
}
