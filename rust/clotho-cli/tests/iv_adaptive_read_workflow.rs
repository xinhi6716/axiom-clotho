use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const DEMO: &str =
    include_str!("../../../examples/iv-adaptive-second-read/synthetic-triangle.json");
const PLAN: &str = "plan-iv-adaptive-second-read";
const CHOOSE: &str = "choose-iv-adaptive-second-read";
const APPLY: &str = "apply-iv-adaptive-second-read";
struct T(PathBuf);
impl T {
    fn new() -> Self {
        static I: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-adaptive-{}-{}",
            std::process::id(),
            I.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn put(&self, name: &str, v: &Value) {
        fs::write(self.0.join(name), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn raw(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }
    fn get(&self, name: &str) -> Value {
        serde_json::from_slice(&self.raw(name)).unwrap()
    }
    fn h(&self, name: &str) -> String {
        format!("{:x}", Sha256::digest(self.raw(name)))
    }
    fn cmd(&self, cmd: &str, args: &[&str]) -> bool {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .arg(cmd)
            .args(args)
            .output()
            .unwrap()
            .status
            .success()
    }
    fn plan(&self, q: &Value, out: &str) -> Value {
        self.put("q", q);
        assert!(self.cmd(PLAN, &["--input", "q", "--out", out]));
        self.get(out)
    }
    fn choose(&self, f: &Value, out: &str) -> bool {
        self.put("f", f);
        self.cmd(CHOOSE, &["--input", "q", "--first", "f", "--out", out])
    }
    fn apply(&self, o: &Value, out: &str) -> bool {
        self.put("s", o);
        self.cmd(
            APPLY,
            &[
                "--input", "q", "--first", "f", "--choice", "choice", "--second", "s", "--out", out,
            ],
        )
    }
}
impl Drop for T {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn q() -> Value {
    serde_json::from_str(DEMO).unwrap()
}
fn f(v: &Value) -> (i64, i64) {
    let (mut p, mut q) = (1i64, 0i64);
    for a in v[1].as_array().unwrap().iter().rev() {
        let n = i64::from_str_radix(a.as_str().unwrap(), 2).unwrap();
        (p, q) = (p * n + q, p);
    }
    if v[0] == true {
        p = -p;
    }
    (p, q)
}
fn fr(t: &T, x: Value) -> Value {
    json!({"schema":"clotho.iv-adaptive-first-receipt.v1","case_id":"synthetic-triangle","plan_sha256":t.h("q"),"qualified":true,"id":"observe-b","voltage":[1,1],"acquired_tick":6,"received_tick":7,"command_tick":8,"reported":x})
}
fn sr(t: &T, y: Value) -> Value {
    json!({"schema":"clotho.iv-adaptive-second-receipt.v1","case_id":"synthetic-triangle","plan_sha256":t.h("q"),"choice_sha256":t.h("choice"),"qualified":true,"id":"minus","voltage":[-1,1],"command_tick":8,"acquired_tick":9,"received_tick":10,"forecast_tick":11,"reported":y})
}
#[test]
fn general_triangle_switch_interior_and_witnesses() {
    let t = T::new();
    let a = t.plan(&q(), "out");
    let r = &a["certificate"];
    assert_eq!(a["status"], "planned");
    assert_eq!(a["plan_sha256"], t.h("q"));
    assert_eq!(f(&r["best_fixed_width_cf"]), (1, 1));
    assert_eq!(f(&r["adaptive_width_cf"]), (3, 4));
    assert_eq!(f(&r["worst_first_cf"]), (0, 1));
    let ks = r["knots"].as_array().unwrap();
    assert_eq!(
        ks.iter().map(|v| f(&v["first_cf"])).collect::<Vec<_>>(),
        vec![(-3, 2), (-1, 2), (0, 1), (1, 2), (3, 2)]
    );
    assert_eq!(ks[2]["best_ids"], json!(["minus", "plus"]));
    let cells = r["open_cells"].as_array().unwrap();
    for (i, c) in cells.iter().enumerate() {
        assert_eq!(f(&c["first_lo_cf"]), f(&ks[i]["first_cf"]));
        assert_eq!(
            c["best_ids"],
            if i < 2 {
                json!(["plus"])
            } else {
                json!(["minus"])
            }
        );
    }
    for (i, c) in r["worst_witnesses"].as_array().unwrap().iter().enumerate() {
        let (ln, ld) = f(&c["low_world"]["summary_cf"]);
        let (hn, hd) = f(&c["high_world"]["summary_cf"]);
        assert_eq!(4 * (hn * ld - ln * hd), 3 * ld * hd);
        let (s, sd) = f(&c["same_report_cf"][1]);
        let dir = if i == 0 { -1 } else { 1 };
        assert_eq!(f(&c["same_report_cf"][0]), (0, 1));
        for k in ["low_world", "high_world"] {
            let w = &c[k];
            let (g, gd) = f(&w["gain_cf"]);
            let (b, bd) = f(&w["offset_cf"]);
            let (e, ed) = f(&w["errors_cf"][0]);
            assert!(g >= gd && g <= 2 * gd && b.abs() * gd <= (2 * gd - g) * bd);
            assert_eq!(b * ed + e * bd, 0);
            assert!(2 * e.abs() <= ed);
            assert_eq!(f(&w["errors_cf"][1]), (0, 1));
            assert_eq!(sd * (dir * g * bd + b * gd), s * gd * bd);
        }
    }
    assert!(!t.cmd(PLAN, &["--input", "q", "--out", "out"]));
}
#[test]
fn symmetric_noiseless_truncated_and_narrow_noise_controls() {
    let t = T::new();
    let mut v = q();
    v["calibration"] = json!([]);
    let r = t.plan(&v, "rect");
    let c = &r["certificate"];
    assert_eq!(c["adaptive_width_cf"], c["best_fixed_width_cf"]);
    assert_eq!(f(&c["adaptive_width_cf"]), (1, 1));
    v = q();
    v["first"]["error"] = json!([[1, 3], [1, 3]]);
    let r = t.plan(&v, "point");
    let c = &r["certificate"];
    assert_eq!(f(&c["adaptive_width_cf"]), (0, 1));
    assert_eq!(c["adaptive_width_cf"], c["best_fixed_width_cf"]);
    for (i, (cap, eps, fw, aw)) in [
        ([17, 10], [1, 2], (7, 10), (7, 10)),
        ([19, 10], [1, 2], (9, 10), (3, 4)),
        ([2, 1], [1, 4], (1, 2), (1, 2)),
    ]
    .iter()
    .enumerate()
    {
        let mut m = q();
        m["gain"][1] = json!(cap);
        m["first"]["error"] = json!([[-eps[0], eps[1]], eps]);
        let r = t.plan(&m, &format!("cap{i}"));
        let c = &r["certificate"];
        assert_eq!(f(&c["best_fixed_width_cf"]), *fw);
        assert_eq!(f(&c["adaptive_width_cf"]), *aw);
    }
}
#[test]
fn offset_error_translation_constant_target_and_point_support() {
    let t = T::new();
    let mut v = q();
    v["first"]["error"] = json!([[3, 2], [5, 2]]);
    v["second"][1]["error"] = json!([[-2, 3], [-2, 3]]);
    let r = t.plan(&v, "shift");
    let c = &r["certificate"];
    assert_eq!(f(&c["worst_first_cf"]), (2, 1));
    assert_eq!(f(&c["adaptive_width_cf"]), (3, 4));
    let w = &c["worst_witnesses"][1];
    assert_eq!(f(&w["low_world"]["errors_cf"][1]), (-2, 3));
    v["first"]["error"] = json!([[0, 1], [0, 1]]);
    v["gain"] = json!([[1, 1], [1, 1]]);
    v["offset"] = json!([[0, 1], [0, 1]]);
    let r = t.plan(&v, "point");
    let c = &r["certificate"];
    assert_eq!(c["knots"].as_array().unwrap().len(), 1);
    assert_eq!(c["open_cells"], json!([]));
    assert_eq!(f(&c["adaptive_width_cf"]), (0, 1));
    v = q();
    for k in v["target"].as_array_mut().unwrap() {
        k["weight"] = json!([0, 1]);
    }
    let r = t.plan(&v, "null");
    assert_eq!(f(&r["certificate"]["adaptive_width_cf"]), (0, 1));
    assert_eq!(r["certificate"]["best_fixed_ids"], json!(["minus", "plus"]));
}
#[test]
fn cannot_plan_from_held_signal_unqualified_route_or_mismatched_cost() {
    let t = T::new();
    let mut v = q();
    v["target_preregistered"] = json!(false);
    let r = t.plan(&v, "g");
    assert_eq!(r["status"], "hold_unqualified");
    assert!(r["certificate"].is_null());
    v = q();
    v["first"]["available_tick"] = json!(9);
    assert_eq!(t.plan(&v, "time")["status"], "hold_no_eligible");
    v = q();
    v["second"][1]["attainable"] = json!(false);
    let r = t.plan(&v, "subset");
    let c = &r["certificate"];
    assert_eq!(c["excluded"][0]["status"], "hold_unattainable");
    assert_eq!(c["adaptive_width_cf"], c["best_fixed_width_cf"]);
    for (i, (k, value)) in [
        ("reported", json!([0, 1])),
        ("cost", json!(3)),
        ("error", json!([[0, 1], [1, 3]])),
    ]
    .iter()
    .enumerate()
    {
        let mut v = q();
        v["second"][1][k] = value.clone();
        t.put("q", &v);
        let out = format!("bad{i}");
        assert!(!t.cmd(PLAN, &["--input", "q", "--out", &out]));
        assert!(!t.0.join(out).exists());
    }
}
#[test]
fn qualified_first_then_selected_second_condition_attained_target() {
    let t = T::new();
    t.plan(&q(), "plan");
    let first = fr(&t, json!([1, 2]));
    assert!(t.choose(&first, "choice"));
    let choice = t.get("choice");
    assert_eq!(choice["selected_id"], "minus");
    assert_eq!(f(&choice["minimax_width_cf"]), (1, 2));
    let s = sr(&t, json!([-1, 1]));
    assert!(t.apply(&s, "condition"));
    let z = t.get("condition");
    assert_eq!(z["status"], "conditioned");
    assert_eq!(f(&z["target_band_cf"][0]), (1, 1));
    assert_eq!(f(&z["target_band_cf"][1]), (3, 2));
    assert_eq!(f(&z["low_world"]["errors_cf"][0]), (1, 2));
    let mut bad = s.clone();
    bad["id"] = json!("plus");
    assert!(!t.apply(&bad, "wrong"));
    assert!(!t.0.join("wrong").exists());
    let mut wrong = s.clone();
    wrong["reported"] = json!([99, 1]);
    assert!(t.apply(&wrong, "out"));
    assert_eq!(t.get("out")["status"], "hold_reports_incompatible");
    assert!(t.get("out")["target_band_cf"].is_null());
    for (i, (field, value, status)) in [
        ("received_tick", json!(11), "hold_second_timing"),
        ("command_tick", json!(7), "hold_second_timing"),
        ("forecast_tick", json!(20), "hold_second_timing"),
        ("reported", Value::Null, "hold_missing_second"),
        ("qualified", json!(false), "hold_second_unqualified"),
    ]
    .iter()
    .enumerate()
    {
        let mut bad = s.clone();
        bad[field] = value.clone();
        let name = format!("hold{i}");
        assert!(t.apply(&bad, &name));
        assert_eq!(t.get(&name)["status"], *status);
    }
    let mut fake = choice;
    fake["selected_id"] = json!("plus");
    t.put("choice", &fake);
    assert!(!t.apply(&s, "fake"));
}
#[test]
fn decision_uses_no_future_and_never_snaps_infeasible_first() {
    let t = T::new();
    t.plan(&q(), "plan");
    for (i, (field, value, status)) in [
        ("reported", json!([-1, 2]), "chosen"),
        ("reported", json!([0, 1]), "chosen"),
        ("reported", json!([2, 1]), "hold_first_outside_support"),
        ("reported", Value::Null, "hold_missing_first_or_roster"),
        ("command_tick", json!(9), "hold_dispatch_timing"),
        ("received_tick", json!(6), "hold_first_timing"),
        ("qualified", json!(false), "hold_first_unqualified"),
    ]
    .iter()
    .enumerate()
    {
        let mut r = fr(&t, json!([1, 2]));
        r[field] = value.clone();
        let out = format!("case{i}");
        assert!(t.choose(&r, &out));
        let v = t.get(&out);
        assert_eq!(v["status"], *status);
        if i == 0 {
            assert_eq!(v["selected_id"], "plus");
        }
        if i == 1 {
            assert_eq!(v["selected_id"], "minus");
            assert_eq!(v["best_ids"], json!(["minus", "plus"]));
        }
        if i > 1 {
            assert!(v["selected_id"].is_null());
        }
    }
    let mut r = fr(&t, json!([1, 2]));
    r["second_reported"] = json!([-1, 1]);
    assert!(!t.choose(&r, "leak"));
    r = fr(&t, json!([1, 2]));
    r["plan_sha256"] = json!("wrong");
    assert!(!t.choose(&r, "wrongplan"));
}
