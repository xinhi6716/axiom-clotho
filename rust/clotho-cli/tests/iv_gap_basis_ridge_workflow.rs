use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const FIT: &str = "fit-iv-gap-basis-ridge";
const PRED: &str = "predict-iv-gap-basis-ridge";
struct Run(PathBuf);
impl Run {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-gap-basis-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn write(&self, n: &str, v: &Value) {
        fs::write(self.0.join(n), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn read(&self, n: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()
    }
    fn run(&self, cmd: &str, model: Option<&str>, input: &str, out: &str, expect: bool) {
        let mut c = Command::new(env!("CARGO_BIN_EXE_clotho"));
        c.current_dir(&self.0).arg(cmd);
        if let Some(m) = model {
            c.args(["--artifact", m]);
        }
        let res = c.args(["--input", input, "--out", out]).output().unwrap();
        assert_eq!(
            res.status.success(),
            expect,
            "{}: {}",
            cmd,
            String::from_utf8_lossy(&res.stderr)
        );
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn cases() -> (Value, Value) {
    (
        serde_json::from_str(include_str!(
            "../../../examples/iv_gap_basis_ridge/train.json"
        ))
        .unwrap(),
        serde_json::from_str(include_str!(
            "../../../examples/iv_gap_basis_ridge/query.json"
        ))
        .unwrap(),
    )
}
#[test]
fn same_direct_control_after_discarding_training_and_row_order_neutral() {
    let r = Run::new();
    let (mut f, q) = cases();
    r.write("f", &f);
    r.write("d", &f["training"]);
    r.write("q", &q);
    r.run(FIT, None, "f", "m", true);
    r.run("fit-iv-complete-grid-ridge", None, "d", "md", true);
    let m = r.read("m");
    assert_eq!(m["direct"], r.read("md"));
    assert_eq!(m["folds"].as_array().unwrap().len(), 3);
    for b in m["folds"].as_array().unwrap() {
        assert_eq!(b["validation_owners"], 3);
        assert_eq!(b["donor_owners"], 6);
    }
    let bytes = fs::read_to_string(r.0.join("m")).unwrap();
    for key in ["synth-role-", "rep-a", "current_a", "start_tick", "repeats"] {
        assert!(!bytes.contains(key));
    }
    f["training"]["rows"].as_array_mut().unwrap().reverse();
    r.write("f2", &f);
    r.run(FIT, None, "f2", "m2", true);
    assert_eq!(m, r.read("m2"));
    for file in ["f", "d", "f2"] {
        fs::remove_file(r.0.join(file)).unwrap();
    }
    r.run(PRED, Some("m"), "q", "o", true);
    let o = r.read("o");
    assert_eq!(o["schema"], "clotho.iv-gap-basis-ridge-prediction.v1");
    assert_eq!(o["registered_held_owners"], 3);
    assert_eq!(o["issued"], 1);
    assert_eq!(o["validation"]["candidates"][0]["new_misses"], 0);
    assert_eq!(o["gap"], m["gap"]);
    assert_eq!(o["selected_shrink_ppm"], m["selected_shrink_ppm"]);
    assert!(!o["validation"]["candidates"][0]["worst_block_mse_cf"].is_null());
    assert_eq!(o["rows"][1]["status"], "predicted");
    assert_eq!(o["rows"][2]["status"], "hold");
    let first = fs::read(r.0.join("o")).unwrap();
    r.run(PRED, Some("m"), "q", "o", false);
    assert_eq!(first, fs::read(r.0.join("o")).unwrap());
}
#[test]
fn rejects_unsupported_bins_prior_registration_and_forged_receipts_atomically() {
    let r = Run::new();
    let (f, q) = cases();
    r.write("f", &f);
    r.run(FIT, None, "f", "m", true);
    let m = r.read("m");
    for (k, v) in [
        ("registered_tick", json!(3)),
        ("cutpoints", json!([42.])),
        ("embargo", json!(100)),
        ("feature", json!("current_a")),
    ] {
        let mut g = f.clone();
        g["gap"][k] = v;
        r.write("bad", &g);
        r.run(FIT, None, "bad", "nothing", false);
        assert!(!r.0.join("nothing").exists());
    }
    r.write("q", &q);
    for (key, v) in [("donor_owners", json!(0)), ("positive_owners", json!(99))] {
        let mut t = m.clone();
        t["folds"][0][key] = v;
        r.write("tamper", &t);
        r.run(PRED, Some("tamper"), "q", "nothing", false);
        assert!(!r.0.join("nothing").exists());
    }
    let mut t = m.clone();
    t["folds"][0]["cv"][0]["sse_cf"] = json!([false, ["01"]]);
    r.write("tamper", &t);
    r.run(PRED, Some("tamper"), "q", "nothing", false);
    let mut t = m.clone();
    t["selected_shrink_ppm"] = json!(12345);
    r.write("tamper", &t);
    r.run(PRED, Some("tamper"), "q", "nothing", false);
    let mut qq = q;
    qq["gap"]["embargo"] = json!(2);
    r.write("other", &qq);
    r.run(PRED, Some("m"), "other", "nothing", false);
    assert!(!r.0.join("nothing").exists());
}

#[test]
fn closed_margin_moves_neighbors_out_of_the_fit_not_into_the_validation_denominator() {
    let r = Run::new();
    let (mut f, mut q) = cases();
    f["gap"]["embargo"] = json!(1);
    q["gap"]["embargo"] = json!(1);
    r.write("f", &f);
    r.write("q", &q);
    r.run(FIT, None, "f", "m", true);
    let m = r.read("m");
    assert_eq!(m["selected_shrink_ppm"], 0);
    for (i, (donors, purged)) in [(5, 1), (3, 3), (4, 2)].into_iter().enumerate() {
        let fold = &m["folds"][i];
        assert_eq!(fold["validation_owners"], 3);
        assert_eq!(fold["donor_owners"], donors);
        assert_eq!(fold["purged_owners"], purged);
    }
    r.run(PRED, Some("m"), "q", "o", true);
    let o = r.read("o");
    assert_eq!(o["validation"]["positive_design_owners"], 5);
    let last = &o["validation"]["candidates"][4];
    assert_eq!(last["new_misses"], 5);
    assert_eq!(last["eligible"], false);
}

#[test]
fn repeated_setting_twins_reverse_the_selected_strength_without_a_score_weighting_artifact() {
    let r = Run::new();
    let (mut f, _) = cases();
    f["gap"]["embargo"] = json!(0.0);
    f["selection"]["drop"]["protect_direct_hits"] = json!(false);
    f["selection"]["drop"]["threshold_a"] = json!(2.0_f64.powi(-20));
    f["training"]["alpha"] = json!(0.01);
    f["training"]["spec"]["features"] = json!([
        "process_index",
        "setting_low",
        "setting_mid",
        "setting_high"
    ]);
    for (i, row) in f["training"]["rows"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        let k = i / 3;
        let features = [
            [-2, 0, 2][k],
            (k == 0) as i32,
            (k == 1) as i32,
            (k == 2) as i32,
        ];
        row["visible"]["features"] = json!(features);
        let a = [1., -2., 1.][k] * 2.0_f64.powi(-20);
        for (j, p) in row["repeats"][0]["points"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            p["current_a"] = json!(a * [1., -1., 0., -1., 1., 0.][j]);
        }
    }
    r.write("gap-fit", &f);
    r.run(FIT, None, "gap-fit", "gap-model", true);
    f.as_object_mut().unwrap().remove("gap");
    f["schema"] = json!("clotho.iv-oof-basis-ridge-fit.v1");
    r.write("oof-fit", &f);
    r.run("fit-iv-oof-basis-ridge", None, "oof-fit", "oof-model", true);
    let gap = r.read("gap-model");
    let oof = r.read("oof-model");
    assert_eq!(gap["direct"], oof["direct"]);
    assert_eq!(gap["selected_shrink_ppm"], 1000000);
    assert_eq!(oof["selected_shrink_ppm"], 0);
    fn fixture_cf(v: &Value) -> f64 {
        // For this small, finite regression fixture only.
        assert_eq!(v[0], false);
        v[1].as_array()
            .unwrap()
            .iter()
            .rev()
            .fold(f64::INFINITY, |tail, x| {
                let a = x
                    .as_str()
                    .unwrap()
                    .bytes()
                    .fold(0.0, |k, b| 2. * k + f64::from(b - b'0'));
                a + 1.0 / tail
            })
    }
    // All blocks prefer full smoothing to direct on this fixture: the reversal
    // is not just an average-vs-worst contrast. Neither score estimates the future.
    for fold in gap["folds"].as_array().unwrap() {
        assert!(fixture_cf(&fold["cv"][4]["sse_cf"]) < fixture_cf(&fold["cv"][0]["sse_cf"]));
    }
}
