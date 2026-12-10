use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn row(id: &str, v: i64, d: i64, r: i64, l: i64) -> Value {
    json!({"id":id,"voltage":[v,1],"device":[[d,1],[d,1]],"reference":[[r,1],[r,1]],"latent":[[l,1],[l,1]]})
}
fn run(input: &Path, out: &Path) -> bool {
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("audit-iv-multivoltage-shared-gain")
        .arg("--input")
        .arg(input)
        .arg("--out")
        .arg(out)
        .output()
        .unwrap()
        .status
        .success()
}
#[test]
fn cli_distinguishes_shared_gain_failure_from_unqualified_or_malformed_data() {
    let dir = std::env::temp_dir().join(format!(
        "clotho-shared-gain-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let input = dir.join("query.json");
    let eval = |q: &Value, out: &str| {
        let path = dir.join(out);
        fs::write(&input, serde_json::to_vec(q).unwrap()).unwrap();
        if run(&input, &path) {
            Some(serde_json::from_slice::<Value>(&fs::read(path).unwrap()).unwrap())
        } else {
            assert!(!path.exists());
            None
        }
    };
    let mut q = json!({"schema":"clotho.iv-multivoltage-shared-gain-query.v1","same_transfer_qualified":true,
        "joint_hard_boxes_qualified":true,"independent_gain_calibration_qualified":true,"latent_bands_prespecified":true,
        "matched_voltages_qualified":true,"calibrated_gain":[[1,1],[2,1]],"rows":[row("pos",1,1,1,0),row("neg",-1,-2,-1,0)]});
    let z = eval(&q, "disjoint").unwrap();
    assert_eq!(z["status"], "incompatible");
    assert_eq!(z["all_separate_compatible"], true);
    assert!(
        z["joint_gain_cf"].is_null()
            && z["witness_gain_cf"].is_null()
            && z["witness_rows"].is_null()
    );
    assert_eq!(z["constraint_extrema"]["lower_ids"], json!(["neg"]));
    assert_eq!(z["constraint_extrema"]["upper_ids"], json!(["pos"]));
    q["rows"][0]["device"] = json!([[1, 1], [2, 1]]);
    let z = eval(&q, "touch").unwrap();
    assert_eq!(z["status"], "compatible");
    assert_eq!(z["witness_gain_cf"], json!([false, ["10"]]));
    assert_eq!(z["witness_rows"][1]["reference_cf"], json!([true, ["1"]]));
    let sentinel = dir.join("touch");
    let original = fs::read(&sentinel).unwrap();
    assert!(!run(&input, &sentinel));
    assert_eq!(fs::read(&sentinel).unwrap(), original);
    q["rows"][0]["voltage"] = json!([-2, 2]); // same rational voltage as row "neg"
    assert!(eval(&q, "duplicate").is_none());
    q["rows"] = json!("opaque");
    q["latent_bands_prespecified"] = json!(false);
    assert_eq!(eval(&q, "hold").unwrap()["status"], "hold");
    q["latent_bands_prespecified"] = json!(true);
    assert!(eval(&q, "malformed").is_none());
    q["rows"] = Value::Null;
    let z = eval(&q, "missing").unwrap();
    assert_eq!(z["reason"], "missing_qualified_packet");
    assert!(z["all_separate_compatible"].is_null());
    fs::remove_dir_all(dir).unwrap();
}
