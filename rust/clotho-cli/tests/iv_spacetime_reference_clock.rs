use serde_json::{json, Value};
use std::{fs, process::Command};
#[test]
fn exact_affine_cancellation_requires_more_than_clock_ids() {
    let d = std::env::temp_dir().join(format!("clotho-spacetime-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let mut query: Value = serde_json::from_str(include_str!(
        "../../../examples/iv-spacetime-reference-band/query.json"
    ))
    .unwrap();
    let cases = [None, Some(false), Some(true)];
    for (i, flag) in cases.into_iter().enumerate() {
        if let Some(v) = flag {
            query["read_and_target_clock_ticks_exact_qualified"] = json!(v);
        } else {
            query
                .as_object_mut()
                .unwrap()
                .remove("read_and_target_clock_ticks_exact_qualified");
        }
        let input = d.join(format!("in{i}.json"));
        let out = d.join(format!("out{i}.json"));
        fs::write(&input, serde_json::to_vec(&query).unwrap()).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("predict-iv-spacetime-reference-band")
            .arg("--input")
            .arg(&input)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let result: Value = serde_json::from_slice(&fs::read(out).unwrap()).unwrap();
        if i < 2 {
            assert_eq!(result["status"], "hold_unqualified_exact_clock_attainment");
            assert!(result["result"].is_null());
        } else {
            assert_eq!(result["status"], "partially_predicted");
            assert_eq!(
                result["result"][0]["support_cf"],
                json!([[false, ["10111"]], [false, ["10111"]]])
            );
            assert!(result["result"][1]["support_cf"].is_null());
        }
    }
    fs::remove_dir_all(d).unwrap();
}
