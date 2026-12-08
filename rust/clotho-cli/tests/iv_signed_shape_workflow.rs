use serde_json::{json,Value};
use std::{fs,process::Command};

#[test]
fn signed_pipeline_inference_uses_only_stored_shapes_and_preread_features() {
    let d=std::env::temp_dir().join(format!("native-iv-compose-{}",std::process::id()));
    fs::create_dir(&d).unwrap();
    let shape=json!({"schema_version":"clotho.iv_residual_shape.v1","grid":[["pos",0.1],["neg",-0.1],["pos",0.2],["neg",-0.2]],
        "settings":{"degree":1,"encoding_penalty":0.1,"map_penalty":0.1,"current_scale_a":1e-6,"clip_asinh":0.3},
        "feature_count":1,"shape_map":null});
    let mut model=json!({"schema_version":"clotho.iv_portable_sinh_backbone.v1","feature_count":1,
        "grid":[{"branch":"pos","voltage":"1/10"},{"branch":"neg","voltage":"-1/10"},{"branch":"pos","voltage":"1/5"},{"branch":"neg","voltage":"-1/5"}],
        "branches":[{"branch":"pos","fit":{"kind":"CONSTANT","beta":[1],"v0_volts":"1/2","shape_scale":1,"current_scale":1e-6,
           "support":["1/10","1/10"],"feature_stats":[{"lo":1,"hi":1,"scale":0,"center":0}]}},{"branch":"neg","fit":null}]});
    fs::write(d.join("shape"), serde_json::to_vec(&shape).unwrap()).unwrap();
    fs::write(d.join("query"), br#"[{"device_id":"a","features":[1]}]"#).unwrap();
    let run=|out:&str| Command::new(env!("CARGO_BIN_EXE_clotho"))
        .current_dir(&d).args(["predict-signed-shape-iv","--shape","shape","--backbone","backbone","--query","query","--out",out]).output().unwrap();
    fs::write(d.join("backbone"),serde_json::to_vec(&model).unwrap()).unwrap();
    let r=run("out");
    assert!(r.status.success(),"{}",String::from_utf8_lossy(&r.stderr));
    let x:Value=serde_json::from_slice(&fs::read(d.join("out")).unwrap()).unwrap();
    assert_eq!(x["curves"][0]["baseline_a"],x["curves"][0]["current_a"]);
    assert!(x["curves"][0]["current_a"][0].as_f64().unwrap()>0.0);
    assert_eq!(x["curves"][0]["baseline_status"],json!(["PREDICTED","NO_TRAINING_MODEL","OUTSIDE_TRAINING_VOLTAGE_SUPPORT","NO_TRAINING_MODEL"]));
    model["branches"][0]["fit"]["support"][0]=json!("1/9");
    fs::write(d.join("backbone"),serde_json::to_vec(&model).unwrap()).unwrap();
    assert!(!run("bad").status.success());
    assert!(!d.join("bad").exists());
    fs::remove_dir_all(d).unwrap();
}
