use serde_json::{json, Value};
use std::{
    fs,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn held_lot_power_is_a_fixed_prospective_plan_and_rejects_held_data() {
    let d = std::env::temp_dir().join(format!(
        "clotho-lot-power-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&d).unwrap();
    let (input, out, invalid) = (
        d.join("query.json"),
        d.join("out.json"),
        d.join("invalid.json"),
    );
    let run = |dest: &std::path::Path| {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("plan-iv-held-lot-power")
            .arg("--input")
            .arg(&input)
            .arg("--out")
            .arg(dest)
            .output()
            .unwrap()
    };
    let mut q = json!({
        "schema":"clotho.iv-held-lot-power-query.v1",
        "max_offered_lots":60,
        "success_given_complete":[4,5],
        "per_lot_completion":[9,10],
        "target_power":[4,5],
    });
    fs::write(&input, serde_json::to_vec(&q).unwrap()).unwrap();
    let r = run(&out);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let bytes = fs::read(&out).unwrap();
    let got: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(got["best_design"]["offered_lots"], 8);
    assert_eq!(got["best_design"]["required_joint_successes"], 7);
    let a = got["best_design"]["unconditional_power"]
        .as_array()
        .unwrap();
    let a: Vec<u128> = a
        .iter()
        .map(|x| x.as_str().unwrap().parse().unwrap())
        .collect();
    assert_eq!(a[0] * 152_587_890_625, a[1] * 33_059_881_728);
    assert!(got["minimum_qualifying_lots"].is_null());
    assert!(!run(&out).status.success());
    assert_eq!(fs::read(&out).unwrap(), bytes);
    q["held_labels"] = json!([true]);
    fs::write(&input, serde_json::to_vec(&q).unwrap()).unwrap();
    assert!(!run(&invalid).status.success());
    assert!(!invalid.exists());
    fs::remove_dir_all(d).unwrap();
}
