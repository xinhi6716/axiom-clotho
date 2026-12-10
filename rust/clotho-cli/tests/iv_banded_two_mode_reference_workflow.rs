//! Public synthetic: strict pre-target transport, HOLD redaction and no overwrite.
use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command};

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn issued_support_and_same_realization_witnesses_or_no_numbers() {
    let t = Temp(std::env::temp_dir().join(format!("clotho-banded-ref-{}", std::process::id())));
    fs::create_dir(&t.0).unwrap();
    let inp = t.0.join("query.json");
    let out = t.0.join("result.json");
    let base: Value = serde_json::from_str(include_str!(
        "../../../docs/examples/iv_banded_two_mode_reference.json"
    ))
    .unwrap();
    let run = |q: &Value| {
        fs::write(&inp, serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("predict-iv-banded-two-mode-reference")
            .arg("--input")
            .arg(&inp)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap()
            .status
            .success()
    };
    assert!(run(&base));
    let bytes = fs::read(&out).unwrap();
    let forecast: Value = serde_json::from_slice(&bytes).unwrap();
    let low = json!([false, ["0", "10000"]]);
    assert_eq!(forecast["status"], "bounded_fixture_at_fifth");
    assert_eq!(forecast["fifth_fixture_bounds_cf"][0], low);
    assert_eq!(forecast["endpoint_witnesses"][0]["fifth_fixture_cf"], low);
    assert_eq!(
        forecast["endpoint_witnesses"][1]["fifth_fixture_cf"],
        forecast["fifth_fixture_bounds_cf"][1]
    );
    assert_eq!(forecast["independent_coeff_bounds_cf"][0][0], true);
    assert!(!run(&base));
    assert_eq!(fs::read(&out).unwrap(), bytes);
    fs::remove_file(&out).unwrap();

    let cases = [
        (
            "/qualifications/known_achieved_points_same_plane",
            json!(false),
            "hold_unqualified_same_load_reference",
        ),
        (
            "/qualifications",
            Value::Null,
            "hold_unqualified_same_load_reference",
        ),
        ("/clock", Value::Null, "hold_unknown_clock"),
        ("/clock", json!({"origin_s":[1,1]}), "hold_unknown_clock"),
        (
            "/clock/as_of_s",
            json!([5, 1]),
            "hold_misaligned_or_out_of_time",
        ),
        (
            "/clock/calibration_frozen_s",
            json!([1, 1]),
            "hold_misaligned_or_out_of_time",
        ),
        (
            "/clock/reference_ticks",
            json!([2, 0]),
            "hold_misaligned_or_out_of_time",
        ),
        (
            "/clock/attained_reference_s/1",
            json!([31, 10]),
            "hold_misaligned_or_out_of_time",
        ),
        (
            "/clock/received_reference_s/1",
            json!([4, 1]),
            "hold_misaligned_or_out_of_time",
        ),
        (
            "/rate_bands/1/0",
            json!([1, 2]),
            "hold_overlapping_or_touching_rates",
        ),
        (
            "/rate_bands/1/1",
            Value::Null,
            "hold_missing_rate_or_reference",
        ),
        (
            "/reference_truth_bands",
            Value::Null,
            "hold_missing_rate_or_reference",
        ),
        (
            "/read_ids/1",
            base["read_ids"][0].clone(),
            "hold_repeated_acquisition_identity",
        ),
    ];
    for (key, value, reason) in cases {
        let mut q = base.clone();
        *q.pointer_mut(key).unwrap() = value;
        if key == "/clock/as_of_s" || key == "/qualifications/known_achieved_points_same_plane" {
            q["reference_truth_bands"] = json!({"opaque":"late-or-unqualified"});
        }
        assert!(run(&q), "{key}");
        let data = fs::read_to_string(&out).unwrap();
        assert!(!data.contains("late-or-unqualified"));
        let r: Value = serde_json::from_str(&data).unwrap();
        assert_eq!(r["status"], reason, "{key}");
        for n in [
            "fifth_fixture_bounds_cf",
            "independent_coeff_bounds_cf",
            "endpoint_witnesses",
        ] {
            assert!(r[n].is_null());
        }
        fs::remove_file(&out).unwrap();
    }
    for (key, value) in [
        ("fifth_dut", json!([9, 1])),
        ("held_reference", json!([1, 1])),
    ] {
        let mut q = base.clone();
        q[key] = value;
        assert!(!run(&q) && !out.exists());
    }
    let mut nested = base.clone();
    nested["clock"]["held_reference"] = Value::Null;
    assert!(!run(&nested) && !out.exists());
    let mut invalid = base.clone();
    invalid["rate_bands"][0][0] = json!([1, 0]);
    assert!(!run(&invalid) && !out.exists());
}
