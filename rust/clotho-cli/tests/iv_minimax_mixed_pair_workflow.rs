use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const EX: &str =
    include_str!("../../../examples/iv-minimax-mixed-pair/synthetic-rank-reversal.json");
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static C: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-mixed-pair-{}-{}",
            std::process::id(),
            C.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn call(&self, q: &Value, name: &str) -> bool {
        self.run("plan-iv-minimax-mixed-pair", q, name)
    }
    fn run(&self, cmd: &str, q: &Value, name: &str) -> bool {
        fs::write(self.0.join("q"), q.to_string()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args([cmd, "--input", "q", "--out", name])
            .output()
            .unwrap()
            .status
            .success()
    }
    fn read(&self, name: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn load() -> Value {
    serde_json::from_str(EX).unwrap()
}
fn pair(x: &Value) -> (i64, i64) {
    let mut p = 1_i64;
    let mut q = 0_i64;
    for term in x[1].as_array().unwrap().iter().rev() {
        let a = i64::from_str_radix(term.as_str().unwrap(), 2).unwrap();
        (p, q) = (a * p + q, p);
    }
    if x[0] == true {
        p = -p;
    }
    (p, q)
}
// Check the real signed reports exactly, including an offset or local error
// whose band does not contain zero. These synthetic fixtures share a small
// common denominator; encoding acceptance is separate from a floating tolerance.
fn scaled(f: (i64, i64)) -> i64 {
    assert_eq!(6000 % f.1, 0);
    f.0 * (6000 / f.1)
}
fn read_cf(x: &Value) -> i64 {
    scaled(pair(x))
}
fn frac(x: &Value) -> i64 {
    scaled((x[0].as_i64().unwrap(), x[1].as_i64().unwrap()))
}
fn between(value: i64, band: &Value) {
    assert!(frac(&band[0]) <= value && value <= frac(&band[1]));
}
fn replay(q: &Value, c: &Value) {
    for (si, row) in c["pairs"].as_array().unwrap().iter().enumerate() {
        if row["status"] != "eligible" {
            continue;
        }
        let s = &q["pairs"][si];
        let cert = &row["worst_case"];
        for key in ["low_world", "high_world"] {
            let w = &cert[key];
            let eta = read_cf(&w["common_error_cf"]);
            let g = read_cf(&w["gain_cf"]);
            let b = read_cf(&w["offset_cf"]);
            between(g, &q["gain"]);
            between(b, &q["offset"]);
            between(eta, &q["common_error"]);
            let mut summary = 0;
            for (i, t) in q["target"].as_array().unwrap().iter().enumerate() {
                let y = 6000 * (frac(&t["latent"]) + b) + frac(&t["reference"]) * g;
                assert_eq!(6000 * read_cf(&w["knots_cf"][i]), y);
                summary += frac(&t["weight"]) * read_cf(&w["knots_cf"][i]);
            }
            assert_eq!(6000 * read_cf(&w["summary_cf"]), summary);
            for (i, tag) in ["first", "second"].iter().enumerate() {
                let p = q["probes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|p| p["id"] == s[*tag])
                    .unwrap();
                let u = read_cf(&w["local_errors_cf"][i]);
                between(u, &p["error"]);
                let err = frac(&p["common_loading"]) * eta + 6000 * u;
                assert_eq!(6000 * read_cf(&w["errors_cf"][i]), err);
                assert_eq!(
                    6000 * read_cf(&cert["same_report_cf"][i]),
                    6000 * (frac(&p["latent"]) + b) + frac(&p["reference"]) * g + err
                );
            }
        }
        assert_eq!(
            read_cf(&cert["high_world"]["summary_cf"]) - read_cf(&cert["low_world"]["summary_cf"]),
            read_cf(&cert["width_cf"])
        );
    }
}
#[test]
fn one_shared_draw_reverses_the_choice_with_unchanged_marginals() {
    let t = Temp::new();
    let mut q = load();
    assert!(t.call(&q, "mixed"));
    let z = t.read("mixed");
    assert_eq!(z["status"], "planned");
    let c = &z["certificate"];
    replay(&q, c);
    assert_eq!(c["best_ids"], json!(["B"]));
    assert_eq!(c["marginal_best_ids"], json!(["A"]));
    for (i, m, j) in [(0, (1, 5), (1, 5)), (1, (2, 5), (0, 1))] {
        assert_eq!(pair(&c["pairs"][i]["independent_marginal_width_cf"]), m);
        assert_eq!(pair(&c["pairs"][i]["worst_case"]["width_cf"]), j);
    }
    assert!(!t.call(&q, "mixed"));
    assert_eq!(t.read("mixed"), z);
    // Legacy independent-pair engine receives the SAME signed marginal bands.
    q["schema"] = json!("clotho.iv-minimax-read-pair-query.v1");
    q["joint_independent_probe_errors_qualified"] = json!(true);
    for key in ["common_error", "shared_loading_law_qualified"] {
        q.as_object_mut().unwrap().remove(key);
    }
    for p in q["probes"].as_array_mut().unwrap() {
        p.as_object_mut().unwrap().remove("common_loading");
        p["error"] = json!([[-1, 5], [1, 5]]);
    }
    assert!(t.run("plan-iv-minimax-read-pair", &q, "legacy"));
    let old = &t.read("legacy")["certificate"];
    assert_eq!(old["best_ids"], c["marginal_best_ids"]);
    assert_eq!(old["no_read"], c["no_read"]);
    for (i, v) in c["pairs"].as_array().unwrap().iter().enumerate() {
        assert_eq!(
            v["independent_marginal_width_cf"],
            old["pairs"][i]["worst_case"]["width_cf"]
        );
        assert_eq!(v["single_widths_cf"], old["pairs"][i]["single_widths_cf"]);
    }
}
#[test]
fn shifted_signed_errors_and_unequal_probe_loadings_reconstruct_both_worlds() {
    let t = Temp::new();
    let mut q = load();
    // Original widths still 2/5 (common), 1/10 (local), shifted off zero.
    q["common_error"] = json!([[7, 10], [11, 10]]);
    for p in q["probes"].as_array_mut().unwrap() {
        p["error"] = json!([[-3, 10], [-1, 5]]);
        p["latent"] = json!([7, 10]);
    }
    assert!(t.call(&q, "translated"));
    let c = &t.read("translated")["certificate"];
    replay(&q, c);
    assert_eq!(pair(&c["pairs"][1]["worst_case"]["width_cf"]), (1, 10));
    assert_eq!(
        pair(&c["pairs"][1]["independent_marginal_width_cf"]),
        (1, 2)
    );
    q["probes"][0]["common_loading"] = json!([-3, 2]);
    q["probes"][1]["common_loading"] = json!([2, 1]);
    assert!(t.call(&q, "unequal"));
    replay(&q, &t.read("unequal")["certificate"]);
}
#[test]
fn zero_loadings_singletons_and_calibration_equalities_remain_sharp() {
    let t = Temp::new();
    let mut q = load();
    q["calibration"] = json!([{"id":"past","voltage":[0,1],"acquired_tick":1,"received_tick":2,
        "device":[[0,1],[0,1]],"reference":[[0,1],[0,1]],"latent":[[0,1],[0,1]]}]);
    q["probes"][0]["common_loading"] = json!([0, 1]);
    q["probes"][1]["common_loading"] = json!([0, 1]);
    q["probes"][2]["common_loading"] = json!([0, 1]);
    assert!(t.call(&q, "zeros"));
    let c = &t.read("zeros")["certificate"];
    replay(&q, c);
    assert_eq!(c["best_ids"], json!(["A", "B"]));
    assert_eq!(c["marginal_best_ids"], c["best_ids"]);
    for row in c["pairs"].as_array().unwrap() {
        assert_eq!(pair(&row["worst_case"]["width_cf"]), (0, 1));
    }
    q["gain"] = json!([[1, 1], [1, 1]]);
    q["common_error"] = json!([[1, 3], [1, 3]]);
    assert!(t.call(&q, "point"));
    let c = &t.read("point")["certificate"];
    replay(&q, c);
    assert_eq!(c["recommend_no_read"], true);
    q["calibration"][0]["device"] = json!([[2, 1], [3, 1]]);
    assert!(t.call(&q, "empty"));
    assert_eq!(t.read("empty")["status"], "calibration_incompatible");
}
#[test]
fn heterogeneous_qualification_timing_and_raw_observation_fail_closed() {
    let t = Temp::new();
    let mut q = load();
    q["probes"][1]["acquire_tick"] = json!(7);
    q["pairs"][1]["attainable"] = json!(false);
    assert!(t.call(&q, "hold"));
    let z = t.read("hold");
    let c = &z["certificate"];
    assert_eq!(z["status"], "hold_no_eligible");
    assert_eq!(c["registered_count"], 2);
    assert_eq!(c["eligible_count"], 0);
    assert_eq!(c["pairs"][0]["status"], "hold_timing");
    assert_eq!(c["pairs"][1]["status"], "hold_unattainable");
    assert!(c["pairs"][0]["worst_case"].is_null());
    assert!(c["pairs"][1]["independent_marginal_width_cf"].is_null());
    assert_eq!(c["marginal_best_ids"], json!([]));
    q["shared_loading_law_qualified"] = json!(false);
    assert!(t.call(&q, "unqualified"));
    assert_eq!(t.read("unqualified")["status"], "hold_unqualified");
    let mut q = load();
    q.as_object_mut().unwrap().remove("common_error");
    assert!(t.call(&q, "missing"));
    assert_eq!(t.read("missing")["status"], "hold_missing_input");
    for k in 0..6 {
        let mut q = load();
        match k {
            0 => q["common_error"] = json!([[1, 1], [0, 1]]),
            1 => q["probes"][0]["common_loading"] = json!([1, 0]),
            2 => q["probes"][1]["observed_report"] = json!([0, 1]),
            3 => q["probes"][0]["cost"] = json!(2),
            4 => q["probes"][1]["voltage"] = q["target"][0]["voltage"].clone(),
            _ => q["pairs"][1]["second"] = json!("Bp"),
        }
        let f = format!("bad{k}");
        assert!(!t.call(&q, &f));
        assert!(!t.0.join(f).exists());
    }
}
