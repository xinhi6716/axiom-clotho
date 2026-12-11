use serde_json::{json, Value};
use std::{fs, process::Command};
#[test]
fn common_gain_cancels_without_inventing_independent_currents() {
    let d = std::env::temp_dir().join(format!("clotho-window-ratio-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let src: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv-window-read-ratio/query.json"
    ))
    .unwrap();
    let run = |q: &Value, out: &str| {
        fs::write(d.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&d)
            .args(["predict-iv-window-read-ratio", "--input", "q", "--out", out])
            .output()
            .unwrap()
            .status
            .success()
    };
    let read = |p: &str| serde_json::from_slice::<Value>(&fs::read(d.join(p)).unwrap()).unwrap();
    assert!(run(&src, "r"));
    let v = read("r");
    assert_eq!(v["status"], "issued");
    assert_eq!(
        v["result"]["ratio_cf"],
        json!([[false, ["1"]], [false, ["1"]]])
    );
    assert_eq!(
        v["result"]["separate_ratio_cf"],
        json!([[false, ["0", "10"]], [false, ["10"]]])
    );
    assert!(!run(&src, "r"));
    assert_eq!(read("r"), v);
    let mut q = src.clone();
    q["curve"]["rows"][1]["gain_loading"] = json!([0, 1]);
    assert!(run(&q, "z"));
    assert_eq!(
        read("z")["status"],
        "hold_denominator_not_strictly_positive"
    );
    q = src.clone();
    q["windows"] = json!([[0, 1], [1, 1]]);
    assert!(!run(&q, "overlap"));
    q = src;
    q["curve"]["rows"][1]["held_current"] = json!([1, 1]);
    assert!(!run(&q, "label"));
    fs::remove_dir_all(&d).unwrap();
}
