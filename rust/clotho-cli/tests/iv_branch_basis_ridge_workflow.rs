use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Run(PathBuf);
impl Run {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-basis-ridge-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn put(&self, name: &str, v: &Value) {
        fs::write(self.0.join(name), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn get(&self, name: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap()
    }
    fn cli(&self, args: &[&str], success: bool) {
        let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(
            r.status.success(),
            success,
            "{:?}: {}",
            args,
            String::from_utf8_lossy(&r.stderr)
        );
    }
    fn fit(&self, yes: bool) {
        self.cli(
            &[
                "fit-iv-branch-basis-ridge",
                "--input",
                "train",
                "--out",
                "model",
            ],
            yes,
        );
    }
    fn pred(&self, out: &str, yes: bool) {
        self.cli(
            &[
                "predict-iv-branch-basis-ridge",
                "--artifact",
                "model",
                "--input",
                "query",
                "--out",
                out,
            ],
            yes,
        );
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn inputs() -> (Value, Value) {
    (
        serde_json::from_str(include_str!(
            "../../../examples/iv_branch_basis_ridge/train.json"
        ))
        .unwrap(),
        serde_json::from_str(include_str!(
            "../../../examples/iv_branch_basis_ridge/query.json"
        ))
        .unwrap(),
    )
}
fn micro(values: &Value) -> Vec<f64> {
    values
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() * 1e6)
        .collect()
}
#[test]
fn real_cli_no_rows_after_fit_same_heads_as_direct_and_branch_loss_counterexample() {
    let r = Run::new();
    let (f, q) = inputs();
    r.put("train", &f);
    r.put("query", &q);
    r.put("direct-train", &f["training"]);
    r.put("direct-query", &q["query"]);
    r.fit(true);
    r.cli(
        &[
            "fit-iv-complete-grid-ridge",
            "--input",
            "direct-train",
            "--out",
            "direct-model",
        ],
        true,
    );
    assert_eq!(r.get("direct-model"), r.get("model")["direct"]);
    let text = fs::read_to_string(r.0.join("model")).unwrap();
    for x in [
        "synth-train-",
        "rep-a",
        "current_a",
        "repeats",
        "start_tick",
        "visible",
    ] {
        assert!(!text.contains(x), "{}", x);
    }
    fs::remove_file(r.0.join("train")).unwrap();
    fs::remove_file(r.0.join("direct-train")).unwrap();
    r.pred("out", true);
    r.cli(
        &[
            "predict-iv-complete-grid-ridge",
            "--artifact",
            "direct-model",
            "--input",
            "direct-query",
            "--out",
            "control",
        ],
        true,
    );
    let got = r.get("out");
    let control = r.get("control");
    assert_eq!(got["schema"], "clotho.iv-branch-basis-ridge-prediction.v1");
    assert_eq!(got["basis"], f["basis"]);
    assert_eq!(got["registered_held_owners"], 3);
    assert_eq!(got["submitted_owners"], 2);
    assert_eq!(got["issued"], 1);
    for (pair, c) in got["rows"]
        .as_array()
        .unwrap()
        .iter()
        .zip(control["rows"].as_array().unwrap())
    {
        assert_eq!(pair["direct_curve_a"], c["curve_a"]);
        assert_eq!(pair["owner"], c["owner"]);
        assert_eq!(pair["reason"], c["reason"]);
    }
    let rows = got["rows"].as_array().unwrap();
    assert_eq!(rows[0]["reason"], "missing_pre_sweep_feature");
    assert!(rows[0]["basis_curve_a"].is_null());
    assert_eq!(rows[2]["reason"], "not_submitted");
    assert!(rows[2]["direct_curve_a"].is_null());
    let d = micro(&rows[1]["direct_curve_a"]);
    let p = micro(&rows[1]["basis_curve_a"]);
    let targets = [
        [100., 100., 100., -10., -20., -40.],
        [102., 97., 101., -10., -20., -40.],
    ];
    let sse = |v: &[f64], y: &[f64]| v.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
    assert!(sse(&p, &targets[0]) < 1e-18 && (sse(&d, &targets[0]) - 14.).abs() < 1e-8);
    assert!(sse(&d, &targets[1]) < 1e-18 && (sse(&p, &targets[1]) - 14.).abs() < 1e-8);
    assert!(d[0] - d[1] >= 4. && p[0] - p[1] < 4.);
    let keep = fs::read(r.0.join("out")).unwrap();
    r.pred("out", false);
    assert_eq!(fs::read(r.0.join("out")).unwrap(), keep);
}
#[test]
fn refuses_target_leaks_altered_grid_or_plan_without_publishing() {
    let r = Run::new();
    let (base, q) = inputs();
    for i in 0..11 {
        let mut f = base.clone();
        match i {
            0 => f["basis"]["blocks"][0]["end"] = json!(4), // name and sign crossing
            1 => f["basis"]["blocks"][1]["end"] = json!(5), // trailing knot
            2 => f["basis"]["blocks"][0]["end"] = json!(0),
            3 => f["basis"]["blocks"][0]["degree"] = json!(2),
            4 => f["basis"]["blocks"][0]["shrink_ppm"] = json!(1000001),
            5 => f["basis"]["blocks"][0]["fitted_from_held"] = json!(true),
            6 => f["training"]["rows"][0]["repeats"][0]["points"][0]["current_a"] = Value::Null,
            7 => f["training"]["rows"][0]["visible"]["owner"] = json!("held-new"),
            8 => f["training"]["spec"]["features"][0] = json!("basis_curve_a"),
            9 => f["training"]["rows"][0]["repeats"][0]["points"][0]["bias_uv"] = json!(42),
            _ => f["training"]["rows"][0]["visible"]["features_ready_tick"] = json!(3),
        }
        r.put("train", &f);
        r.fit(false);
        assert!(!r.0.join("model").exists());
    }
    r.put("train", &base);
    r.fit(true);
    for i in 0..8 {
        let mut bad = q.clone();
        match i {
            0 => bad["basis"]["blocks"][0]["shrink_ppm"] = json!(500000),
            1 => bad["query"]["rows"][0]["current_a"] = json!(1.),
            2 => bad["query"]["rows"][0]["basis_curve_a"] = json!([0.]),
            3 => bad["query"]["spec"]["grid"][0]["bias_uv"] = json!(42),
            4 => bad["query"]["rows"][0]["owner"] = json!("synth-train-red"),
            5 => bad["basis"]["blocks"][0]["held_targets"] = json!([]),
            6 => bad["query"]["spec"]["fixture_id"] = json!("other"),
            _ => bad["schema"] = json!("clotho.iv-complete-grid-ridge-query.v1"),
        }
        r.put("query", &bad);
        r.pred("invalid", false);
        assert!(!r.0.join("invalid").exists());
    }
}
#[test]
fn structured_numeric_range_keeps_direct_and_denominator() {
    let r = Run::new();
    let (mut f, q) = inputs();
    // The positive direct predictions are constants of maximal finite size.
    // On uneven knots 1,2,4, projection of [-1,+1,+1] is [-3/7,+1/7,+9/7];
    // the third knot overflows. The other arm remains representable.
    for row in f["training"]["rows"].as_array_mut().unwrap() {
        for (j, p) in row["repeats"][0]["points"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            p["current_a"] = json!(if j == 0 {
                -f64::MAX
            } else if j < 3 {
                f64::MAX
            } else {
                0.
            });
        }
    }
    r.put("train", &f);
    r.put("query", &q);
    r.fit(true);
    r.pred("out", true);
    let p = r.get("out");
    let row = &p["rows"][1];
    assert_eq!(p["registered_held_owners"], 3);
    assert_eq!(p["issued"], 0);
    assert_eq!(row["reason"], "basis_numeric_range");
    assert_eq!(row["direct_curve_a"][0].as_f64().unwrap(), -f64::MAX);
    assert!(row["basis_curve_a"].is_null());
}
