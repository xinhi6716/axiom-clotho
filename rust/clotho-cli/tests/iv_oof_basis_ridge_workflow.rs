use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const FIT: &str = "fit-iv-oof-basis-ridge";
const PRED: &str = "predict-iv-oof-basis-ridge";
struct Run(PathBuf);
impl Run {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-oof-basis-{}-{}",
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
            "../../../examples/iv_oof_basis_ridge/train.json"
        ))
        .unwrap(),
        serde_json::from_str(include_str!(
            "../../../examples/iv_oof_basis_ridge/query.json"
        ))
        .unwrap(),
    )
}
#[test]
fn row_free_fit_keeps_the_direct_control_and_only_training_owner_fold_evidence() {
    let r = Run::new();
    let (mut f, q) = cases();
    r.write("f", &f);
    r.write("q", &q);
    r.write("fd", &f["training"]);
    r.run("fit-iv-complete-grid-ridge", None, "fd", "md", true);
    r.run(FIT, None, "f", "m", true);
    let m = r.read("m");
    assert_eq!(m["direct"], r.read("md"));
    assert_eq!(m["positive_owners"], 4);
    assert_eq!(m["selected_shrink_ppm"], 250000);
    for (i, c) in m["cv"].as_array().unwrap().iter().enumerate() {
        assert_eq!(c["new_misses"], if i >= 2 { 4 } else { 0 });
        assert_eq!(c["eligible"], i < 2);
    }
    assert_eq!(m["direct"]["training_owner_count"], 4);
    let bytes = fs::read_to_string(r.0.join("m")).unwrap();
    for field in [
        "synth-design",
        "rep-a",
        "current_a",
        "start_tick",
        "visible",
        "repeats",
    ] {
        assert!(!bytes.contains(field), "{}", field);
    }
    let rows = f["training"]["rows"].as_array_mut().unwrap();
    rows.reverse();
    // Repeat one design owner's *identical* curves; never count copies as new owners or folds.
    let rep = &mut rows[1]["repeats"].as_array_mut().unwrap();
    let mut again = rep[0].clone();
    again["repeat_id"] = json!("another");
    again["start_tick"] = json!(12);
    rep.push(again);
    rep.reverse();
    r.write("more", &f);
    r.run(FIT, None, "more", "m2", true);
    assert_eq!(m, r.read("m2"));
    fs::remove_file(r.0.join("more")).unwrap();
    fs::remove_file(r.0.join("fd")).unwrap();
    fs::remove_file(r.0.join("f")).unwrap();
    r.run(PRED, Some("m"), "q", "o", true);
    let o = r.read("o");
    assert_eq!(o["registered_held_owners"], 3);
    assert_eq!(o["issued"], 1);
    let rows = o["rows"].as_array().unwrap();
    assert_eq!(rows[0]["reason"], "missing_pre_sweep_feature");
    assert_eq!(rows[2]["reason"], "not_submitted");
    assert_eq!(rows[1]["selected_drop"], true);
    assert_eq!(rows[1]["direct_drop"], true);
    assert_eq!(rows[1]["full_basis_drop"], false);
    assert_eq!(rows[1]["selected_curve_a"][0], 1.5 * 2.0_f64.powi(-20));
    assert_eq!(rows[1]["full_basis_curve_a"][0], 0.);
    let old = fs::read(r.0.join("o")).unwrap();
    r.run(PRED, Some("m"), "q", "o", false);
    assert_eq!(old, fs::read(r.0.join("o")).unwrap());
}
#[test]
fn no_guard_changes_decision_and_registered_query_cannot_overwrite_it() {
    let r = Run::new();
    let (mut f, mut q) = cases();
    f["selection"]["drop"]["protect_direct_hits"] = json!(false);
    r.write("f", &f);
    r.run(FIT, None, "f", "m", true);
    let model = r.read("m");
    assert_eq!(model["selected_shrink_ppm"], 1000000);
    r.write("q", &q);
    r.run(PRED, Some("m"), "q", "bad", false);
    q["selection"]["drop"]["protect_direct_hits"] = json!(false);
    r.write("q", &q);
    r.run(PRED, Some("m"), "q", "out", true);
    assert_eq!(r.read("out")["rows"][1]["selected_drop"], false);
    for j in 0..8 {
        let mut m = model.clone();
        match j {
            0 => m["selected_shrink_ppm"] = json!(0),
            1 => m["cv"][1]["sse_cf"] = json!([false, ["01"]]),
            2 => m["cv"][0]["new_misses"] = json!(1),
            3 => m["cv"][1]["shrink_ppm"] = json!(33),
            4 => m["cv"][3]["false_alarms"] = json!(9),
            5 => m["cv"][2]["eligible"] = json!(false),
            6 => m["cv"][3]["sse_cf"] = json!([true, ["10"]]),
            _ => m["direct"]["heads"][0]["knot"]["bias_uv"] = json!(55),
        }
        r.write("damaged", &m);
        r.run(PRED, Some("damaged"), "q", "bad", false);
    }
    assert!(!r.0.join("bad").exists());
}
#[test]
fn reject_late_or_missing_outcomes_protected_owners_and_undefined_shrink_menu() {
    let r = Run::new();
    let (f, _) = cases();
    for j in 0..11 {
        let mut b = f.clone();
        match j {
            0 => b["selection"]["drop"]["left_index"] = json!(2),
            1 => b["selection"]["drop"]["left_index"] = json!(u64::MAX),
            2 => b["selection"]["drop"]["threshold_a"] = json!(0),
            3 => b["selection"]["candidate_shrink_ppm"] = json!([0, 250000, 250000, 1000000]),
            4 => b["selection"]["candidate_shrink_ppm"] = json!([1, 1000000]),
            5 => b["training"]["rows"][0]["visible"]["owner"] = json!("held-new"),
            6 => b["training"]["rows"][2]["visible"]["features_ready_tick"] = json!(3),
            7 => b["training"]["rows"][0]["repeats"][0]["points"][0]["current_a"] = Value::Null,
            8 => b["training"]["rows"].as_array_mut().unwrap().truncate(2),
            9 => b["training"]["spec"]["features"][0] = json!("selected_drop"),
            _ => b["selection"]["held_thresholds"] = json!([]),
        }
        r.write("bad", &b);
        r.run(FIT, None, "bad", "m", false);
        assert!(!r.0.join("m").exists());
    }
}

#[test]
fn cv_scores_match_separate_public_cli_refits_and_hand_derived_nonuniform_projection() {
    let r = Run::new();
    let (mut f, q) = cases();
    f["selection"]["blocks"][0]["degree"] = json!(1);
    f["selection"]["drop"]["threshold_a"] = json!(0.00000421);
    f["selection"]["drop"]["protect_direct_hits"] = json!(false);
    let xs = [-7., -1.5, 0.25, 2., 17., 18.];
    let mut design = vec![];
    let mut means = vec![];
    for (i, &x) in xs.iter().enumerate() {
        let mut row = f["training"]["rows"][0].clone();
        row["visible"]["owner"] = json!(format!("f{}", i));
        row["visible"]["features"] = json!([x]);
        let k = i as f64;
        let y = [
            0.5 * x + 2. * k * k,
            1.5 - x,
            2. * x + k,
            0.1 * x - 3. * k,
            3. * k - x * x,
            3. - k * x,
        ]
        .map(|v| v * 1e-6);
        for (j, &v) in y.iter().enumerate() {
            row["repeats"][0]["points"][j]["current_a"] = json!(v);
        }
        means.push(y);
        design.push(row);
    }
    f["training"]["rows"] = json!(design);
    r.write("all", &f);
    r.run(FIT, None, "all", "oof", true);
    let m = r.read("oof");
    let mut sse = [0.; 5];
    let mut cm = [[0; 3]; 5];
    for i in 0..xs.len() {
        let mut d = f["training"].clone();
        let v = d["rows"].as_array_mut().unwrap().remove(i);
        d["held_owners"] = json!([v["visible"]["owner"]]);
        let mut a = q["query"].clone();
        a["rows"] = json!([v["visible"]]);
        r.write("sub", &d);
        r.write("ask", &a);
        let name = format!("direct-{}", i);
        let pred = format!("val-{}", i);
        r.run("fit-iv-complete-grid-ridge", None, "sub", &name, true);
        r.run(
            "predict-iv-complete-grid-ridge",
            Some(&name),
            "ask",
            &pred,
            true,
        );
        let values: Vec<_> = r.read(&pred)["rows"][0]["curve_a"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let w = [2., -3., 1.];
        let dot = (0..3).map(|j| w[j] * values[j]).sum::<f64>() / 14.;
        let mean = (values[3] + values[4] + values[5]) / 3.;
        let hit = |a: &[f64]| a[0] - a[1] >= 0.00000421;
        for j in 0..5 {
            let a = j as f64 / 4.;
            let mut curve = values.clone();
            for k in 0..3 {
                curve[k] = values[k] - a * dot * w[k];
                curve[k + 3] = (1. - a) * values[k + 3] + a * mean;
            }
            let yes = hit(&means[i]);
            let tr = hit(&curve);
            cm[j][0] += i32::from(yes && hit(&values) && !tr);
            cm[j][1] += i32::from(yes && !tr);
            cm[j][2] += i32::from(!yes && tr);
            for (a, b) in curve.iter().zip(means[i]) {
                sse[j] += (a - b) * (a - b);
            }
        }
    }
    // The wire uses arbitrary-width unsigned binary continued-fraction coefficients.
    fn exact_to_display(v: &Value) -> f64 {
        assert!(!v[0].as_bool().unwrap());
        let mut tail = None;
        for t in v[1].as_array().unwrap().iter().rev() {
            let q = t
                .as_str()
                .unwrap()
                .bytes()
                .fold(0., |a, b| 2. * a + f64::from(b - b'0'));
            tail = Some(q + tail.map_or(0., |r: f64| 1. / r));
        }
        tail.unwrap()
    }
    for j in 0..5 {
        let c = &m["cv"][j];
        let actual = exact_to_display(&c["sse_cf"]);
        assert!((actual - sse[j]).abs() < sse[j] * 1e-12);
        assert_eq!(c["new_misses"], cm[j][0]);
        assert_eq!(c["misses"], cm[j][1]);
        assert_eq!(c["false_alarms"], cm[j][2]);
    }
    let winner = (0..5)
        .min_by(|&a, &b| sse[a].partial_cmp(&sse[b]).unwrap())
        .unwrap();
    assert_eq!(m["selected_shrink_ppm"], winner * 250000);
}
