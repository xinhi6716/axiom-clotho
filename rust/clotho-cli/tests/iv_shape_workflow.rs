use serde_json::{json,Value};
use std::{fs,process::Command};

#[test]
fn detached_shape_preserves_null_and_requires_exact_grid() {
    let d=std::env::temp_dir().join(format!("native-iv-shape-{}",std::process::id()));
    fs::create_dir(&d).unwrap();
    let grid=json!([["p",0.1],["n",-0.1],["p",0.2],["n",-0.2]]);
    let model=json!({"schema_version":"clotho.iv_residual_shape.v1","grid":grid,
        "settings":{"degree":1,"encoding_penalty":0.1,"map_penalty":0.1,"current_scale_a":1e-6,"clip_asinh":0.3},
        "feature_count":1,"shape_map":{"feature_means":[0],"feature_scales":[1],
        "coefficient_intercept":[0.25,0.0,-0.25,0.0],"coefficient_slopes":[[0],[0],[0],[0]]}});
    let mut q=json!({"grid":grid,"queries":[{"device_id":"a","features":[1],"baseline_a":[1e-6,-1e-6,null,-2e-6]}]});
    fs::write(d.join("model"),serde_json::to_vec(&model).unwrap()).unwrap();
    let run=|out:&str| Command::new(env!("CARGO_BIN_EXE_clotho"))
        .current_dir(&d).args(["predict-shape-iv","--artifact","model","--query","query","--out",out]).output().unwrap();
    fs::write(d.join("query"),serde_json::to_vec(&q).unwrap()).unwrap();
    let out=run("result");
    assert!(out.status.success(), "{}",String::from_utf8_lossy(&out.stderr));
    let x:Value=serde_json::from_slice(&fs::read(d.join("result")).unwrap()).unwrap();
    let y=x["curves"][0]["current_a"].as_array().unwrap();
    assert!(y[0].as_f64().unwrap()>1e-6 && y[1].as_f64().unwrap() < -1e-6 && y[2].is_null());
    assert_eq!(x["grid"],grid);
    q["grid"] = json!([["p",0.2],["n",-0.1],["p",0.1],["n",-0.2]]);
    fs::write(d.join("query"),serde_json::to_vec(&q).unwrap()).unwrap();
    assert!(!run("bad").status.success());
    assert!(!d.join("bad").exists());
    fs::remove_dir_all(d).unwrap();
}
