use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
fn q() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/iv-clockbox-reference-pair/query.json"
    ))
    .unwrap()
}
fn run(root: &Path, slot: &str, q: &Value) -> Value {
    let p = root.join(format!("{slot}-in.json"));
    let o = root.join(format!("{slot}-out.json"));
    fs::write(&p, serde_json::to_vec(q).unwrap()).unwrap();
    let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("predict-iv-clockbox-reference-pair")
        .arg("--input")
        .arg(p)
        .arg("--out")
        .arg(&o)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    serde_json::from_slice(&fs::read(o).unwrap()).unwrap()
}
fn dec(p: &Value) -> (i128, i128) {
    let (mut n, mut d) = (1, 0);
    for a in p[1].as_array().unwrap().iter().rev() {
        let k = i128::from_str_radix(a.as_str().unwrap(), 2).unwrap();
        (n, d) = (k * n + d, n);
    }
    if p[0].as_bool().unwrap() {
        (-n, d)
    } else {
        (n, d)
    }
}
#[test]
fn joint_sign_and_rational_interior_witness_through_real_cli() {
    let d = std::env::temp_dir().join(format!("clotho-clockbox-pair-{}-w", std::process::id()));
    fs::create_dir(&d).unwrap();
    let mut q = q();
    let a = run(&d, "impossible", &q);
    assert_eq!(a["status"], "predicted");
    assert_eq!(a["result"]["modes"].as_array().unwrap().len(), 2);
    assert_eq!(a["result"]["probe"]["attainable"], false);
    for (i, x) in [-4, 4].iter().enumerate() {
        assert_eq!(dec(&a["result"]["contrast_cf"][i]), (*x, 1))
    }
    for (i, (u, v)) in [(3, 4), (-3, -4), (0, 0)].iter().copied().enumerate() {
        q["probe_response"] = json!([[u, 1], [v, 1]]);
        let a = run(&d, &i.to_string(), &q);
        assert_eq!(a["result"]["probe"]["attainable"], true);
        let w = &a["result"]["probe"]["witness"];
        let (b, den) = dec(&w["slope_per_tick_cf"]);
        assert!(b.abs() <= den);
        for j in 0..2 {
            let (k, l) = dec(&w["attained_ticks_cf"][4 + j]);
            let (s, t) = dec(&w["attained_ticks_cf"][2 + j]);
            let z = [u, v][j];
            assert_eq!(b * (k * t - s * l), den * i128::from(z) * l * t);
            assert!(k >= l * [10, 14][j] && k <= l * [12, 16][j]);
        }
    }
    fs::remove_dir_all(d).unwrap();
}
#[test]
fn refusals_do_not_publish_spurious_joint_ranges() {
    let d = std::env::temp_dir().join(format!("clotho-clockbox-pair-{}-g", std::process::id()));
    fs::create_dir(&d).unwrap();
    for (i, key) in [
        "joint_cartesian_clock_noise_slope_qualified",
        "common_clock_origin_qualified",
        "basis_ready_tick",
        "spatial_fourth_derivative_qualified",
        "additive_affine_drift_through_target_qualified",
        "independent_slope_bound_qualified",
    ]
    .iter()
    .enumerate()
    {
        let mut q = q();
        q.as_object_mut().unwrap().remove(*key);
        let a = run(&d, &i.to_string(), &q);
        assert!(a["status"].as_str().unwrap().starts_with("hold"));
        assert!(a["result"].is_null())
    }
    let mut a = q();
    a["basis_ready_tick"] = json!(1);
    assert_eq!(
        run(&d, "late-basis", &a)["status"],
        "hold_basis_not_ready_by_plan"
    );
    let mut a = q();
    a["targets"][1]["attained_ticks"] = json!([[12, 1], [15, 1]]);
    assert_eq!(
        run(&d, "order", &a)["status"],
        "hold_unqualified_clock_or_chronology"
    );
    let mut a = q();
    a["fourth_derivative_abs"] = json!([1, 1]);
    assert_eq!(
        run(&d, "spatial", &a)["status"],
        "hold_joint_requires_cubic_spatial_response"
    );
    fs::remove_dir_all(d).unwrap();
}
