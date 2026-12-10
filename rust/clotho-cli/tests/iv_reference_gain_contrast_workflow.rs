use serde_json::{json, Value};
use std::{
    fs,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn declares_calibration_ambiguity_and_rejects_unqualified_attribution() {
    let d = std::env::temp_dir().join(format!(
        "clotho-ref-gain-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&d).unwrap();
    let input = d.join("run.json");
    let run = |q: &Value, name: &str| {
        let out = d.join(name);
        fs::write(&input, serde_json::to_vec(q).unwrap()).unwrap();
        let x = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .args(["audit-iv-reference-gain-contrast", "--input"])
            .arg(&input)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        if x.status.success() {
            Some(serde_json::from_slice::<Value>(&fs::read(out).unwrap()).unwrap())
        } else {
            assert!(!out.exists());
            None
        }
    };
    let mut q = json!({"schema":"clotho.iv-reference-gain-contrast-query.v1",
        "same_transfer_qualified":true,"joint_hard_bands_qualified":true,
        "device_difference":[1,1],"reference_difference":[1,1],
        "gain_prior":[0.5,2],"nominal_gain":0.875,"standards":[{"stimulus":[8,8],"response":[7,9]}]});
    let x = run(&q, "issued.json").unwrap();
    assert_eq!(
        x["corrected_cf"],
        json!([[true, ["0", "1000"]], [false, ["0", "1000"]]])
    );
    assert_eq!(x["direction"], "not_certified");
    assert_eq!(x["nominal_direction"], "positive");
    q["standards"] =
        json!([{"stimulus":[8,8],"response":[7,9]},{"stimulus":[1,1],"response":[2,2]}]);
    let x = run(&q, "hold.json").unwrap();
    assert_eq!(x["reason"], "incompatible_common_gain");
    assert!(x["corrected_cf"].is_null());
    q["standards"] = json!("not decoded unless qualified");
    assert!(run(&q, "invalid.json").is_none());
    q["same_transfer_qualified"] = json!(false);
    assert_eq!(
        run(&q, "hold-safe.json").unwrap()["reason"],
        "unqualified_reference_transfer_or_bands"
    );
    fs::remove_dir_all(d).unwrap();
}
