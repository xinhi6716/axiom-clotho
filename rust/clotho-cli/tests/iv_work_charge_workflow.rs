use serde_json::{json, Value};
use std::{fs, process::Command};
#[test]
fn one_residual_couples_work_and_charge_witnesses() {
    let d = std::env::temp_dir().join(format!("clotho-work-charge-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let src: Value = serde_json::from_slice(include_bytes!(
        "../../../examples/iv-work-charge-envelope/query.json"
    ))
    .unwrap();
    let run = |q: &Value, out: &str| {
        fs::write(d.join("q"), serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&d)
            .args([
                "predict-iv-work-charge-envelope",
                "--input",
                "q",
                "--out",
                out,
            ])
            .output()
            .unwrap()
            .status
            .success()
    };
    let read = |p: &str| serde_json::from_slice::<Value>(&fs::read(d.join(p)).unwrap()).unwrap();
    let cf = |v: &Value| {
        let u = v[1]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .fold(f64::INFINITY, |r, x| {
                i64::from_str_radix(x.as_str().unwrap(), 2).unwrap() as f64 + 1. / r
            });
        if v[0].as_bool().unwrap() {
            -u
        } else {
            u
        }
    };
    assert!(run(&src, "r"));
    let v = read("r");
    assert_eq!(v["status"], "issued");
    let verts = v["vertices"].as_array().unwrap();
    assert_eq!(verts.len(), 4);
    for w in verts {
        let curr: Vec<_> = w["currents_cf"]
            .as_array()
            .unwrap()
            .iter()
            .map(cf)
            .collect();
        let mut work = 0.;
        let mut charge = 0.;
        for k in 0..curr.len() - 1 {
            let time = 0.2
                * (src["rows"][k + 1]["tick"].as_i64().unwrap()
                    - src["rows"][k]["tick"].as_i64().unwrap()) as f64;
            let a = src["grid"][k]["bias_uv"].as_i64().unwrap() as f64 * 1e-6;
            let b = src["grid"][k + 1]["bias_uv"].as_i64().unwrap() as f64 * 1e-6;
            let l = curr[k];
            let r = curr[k + 1];
            work += time * (a * l + b * r + (a + b) * (l + r)) / 6.;
            charge += time * (l + r) / 2.;
        }
        assert!((cf(&w["work_charge_cf"][0]) - work).abs() < 1e-12);
        assert!((cf(&w["work_charge_cf"][1]) - charge).abs() < 1e-12);
    }
    assert!(!run(&src, "r"));
    assert_eq!(read("r"), v);
    let mut q = src.clone();
    q["linear_segments_and_achieved_schedule_qualified"] = json!(false);
    assert!(run(&q, "hold"));
    assert!(read("hold")["vertices"].is_null());
    q = src;
    q["rows"][0]["held_current"] = json!([1, 1]);
    assert!(!run(&q, "label"));
    fs::remove_dir_all(&d).unwrap();
}
