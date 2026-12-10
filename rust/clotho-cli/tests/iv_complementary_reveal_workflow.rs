use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const DEMO: &str = include_str!("../../../examples/iv-complementary-reveal/synthetic-menu.json");
struct Disk(PathBuf);
impl Drop for Disk {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Disk {
    fn new() -> Self {
        static I: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-complementary-{}-{}",
            std::process::id(),
            I.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn put(&self, n: &str, v: &Value) {
        fs::write(self.0.join(n), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn get(&self, n: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()
    }
    fn hash(&self, n: &str) -> String {
        format!("{:x}", Sha256::digest(fs::read(self.0.join(n)).unwrap()))
    }
    fn call(&self, mode: &str, out: &str) -> bool {
        let mut c = Command::new(env!("CARGO_BIN_EXE_clotho"));
        c.current_dir(&self.0)
            .arg(format!("{mode}-iv-complementary-reveal"))
            .args(["--input", "q", "--out", out]);
        if mode != "plan" {
            c.args(["--first", "f"]);
        }
        if mode == "apply" {
            c.args(["--choice", "choice", "--second", "s"]);
        }
        c.output().unwrap().status.success()
    }
    fn first(&self, key: &str, x: Value) -> Value {
        json!({"schema":"clotho.iv-complementary-first.v1","case_id":"synthetic-normalized","query_sha256":self.hash("q"),"key":key,"reported":x,"reveal_tick":2,"received_tick":2,"selection_tick":3,"qualified":true})
    }
    fn second(&self, key: &str, x: Value) -> Value {
        json!({"schema":"clotho.iv-complementary-second.v1","case_id":"synthetic-normalized","query_sha256":self.hash("q"),"choice_sha256":self.hash("choice"),"key":key,"reported":x,"selection_tick":3,"reveal_tick":4,"received_tick":4,"forecast_tick":5,"qualified":true})
    }
}
fn menu() -> Value {
    serde_json::from_str(DEMO).unwrap()
}
fn cf(v: &Value) -> (i64, i64) {
    let (mut n, mut d) = (1, 0);
    for x in v[1].as_array().unwrap().iter().rev() {
        let a = i64::from_str_radix(x.as_str().unwrap(), 2).unwrap();
        (n, d) = (a * n + d, n);
    }
    if v[0] == true {
        n = -n;
    }
    (n, d)
}
fn band(v: &Value, a: (i64, i64), b: (i64, i64)) {
    assert_eq!(cf(&v[0]), a);
    assert_eq!(cf(&v[1]), b);
}
#[test]
fn fair_all_pairs_no_prescribed_first_and_drift_sign_controls() {
    for (k, h, c, adaptive, fixed, aa, ab) in [
        (2, 2, 1, 1, 2, 2, 2),
        (-2, 2, 1, 1, 2, 2, 2),
        (0, 2, 1, 1, 1, 2, 1),
        (7, 12, 2, 2, 4, 9, 9),
        (-1, 10, 3, 3, 4, 6, 4),
        (2, 1, 4, 1, 1, 1, 1),
        (6, 12, 0, 0, 0, 6, 6),
        (0, 0, 0, 0, 0, 0, 0),
    ] {
        let t = Disk::new();
        let mut q = menu();
        q["drift"] = json!([k, 1]);
        q["target_span"] = json!([h, 1]);
        q["nuisance_budget"] = json!([c, 1]);
        t.put("q", &q);
        assert!(t.call("plan", "out"));
        let r = t.get("out");
        assert_eq!(r["status"], "planned");
        let v = &r["certificate"];
        assert_eq!(cf(&v["adaptive_width_cf"]), (adaptive, 1));
        assert_eq!(cf(&v["best_fixed_width_cf"]), (fixed, 1));
        let a = v["fixed"].as_array().unwrap();
        assert_eq!(a.len(), 6);
        for (i, (keys, w)) in [
            (json!(["T", "T"]), h),
            (json!(["T", "A"]), h.min(2 * c)),
            (json!(["T", "B"]), h.min(2 * c)),
            (json!(["A", "A"]), aa),
            (json!(["A", "B"]), ab),
            (json!(["B", "B"]), aa),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(a[i]["keys"], keys);
            assert_eq!(cf(&a[i]["witness"]["width_cf"]), (w, 1));
        }
        assert_eq!(
            v["all_three_indistinguishable"]["same_reports_cf"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
    }
}
#[test]
fn adaptive_actual_unequal_tie_and_span_clipped_order() {
    for (tval, second, val, lo, hi, minima, h) in [
        ([1, 4], "A", [2, 1], (5, 4), (7, 4), json!(["A"]), 2),
        ([3, 4], "B", [2, 1], (1, 4), (3, 4), json!(["B"]), 2),
        ([1, 2], "A", [2, 1], (1, 2), (3, 2), json!(["A", "B"]), 2),
        ([1, 1], "B", [2, 1], (0, 1), (0, 1), json!(["B"]), 2),
        (
            [3, 4],
            "B",
            [2, 1],
            (1, 4),
            (1, 2),
            json!(["T", "A", "B"]),
            0,
        ),
    ] {
        let t = Disk::new();
        let mut q = menu();
        if h == 0 {
            q["target_span"] = json!([1, 2]);
        }
        t.put("q", &q);
        t.put("f", &t.first("T", json!(tval)));
        assert!(t.call("choose", "choice"));
        let ch = t.get("choice");
        assert_eq!(ch["selected_key"], second);
        assert_eq!(ch["t_policy_minimizers"], minima);
        t.put("s", &t.second(second, json!(val)));
        assert!(t.call("apply", "result"));
        let r = t.get("result");
        assert_eq!(r["status"], "conditioned");
        band(&r["target_band_cf"], lo, hi);
    }
}
#[test]
fn fixed_ab_unknown_t_and_repeated_frozen_value() {
    for (keys, x, y, expected) in [
        (["A", "B"], [2, 1], [2, 1], Some(((0, 1), (2, 1)))),
        (["B", "A"], [2, 1], [2, 1], Some(((0, 1), (2, 1)))),
        (["A", "A"], [2, 1], [4, 2], Some(((0, 1), (2, 1)))),
        (["A", "A"], [2, 1], [5, 2], None),
        (["B", "A"], [5, 1], [2, 1], None),
        (["T", "T"], [1, 3], [2, 6], Some(((0, 1), (2, 1)))),
    ] {
        let t = Disk::new();
        let mut q = menu();
        q["protocol"] = json!({"kind":"fixed","keys":keys});
        t.put("q", &q);
        t.put("f", &t.first(keys[0], json!(x)));
        assert!(t.call("choose", "choice"));
        let ch = t.get("choice");
        // A first B=5 is outside support: hold rather than treat it as another trace.
        if ch["status"] == "hold_first_incompatible" {
            assert!(expected.is_none());
            continue;
        }
        assert_eq!(ch["selected_key"], keys[1]);
        t.put("s", &t.second(keys[1], json!(y)));
        assert!(t.call("apply", "out"));
        let v = t.get("out");
        if let Some((l, u)) = expected {
            assert_eq!(v["status"], "conditioned");
            band(&v["target_band_cf"], l, u);
        } else {
            assert_eq!(v["status"], "hold_incompatible");
            assert!(v["target_band_cf"].is_null());
        }
    }
}
#[test]
fn unknown_fields_refuse_qualification_and_time_hold_without_artificial_gain() {
    for (field, val, status) in [
        ("joint_family_qualified", json!(false), "hold_unqualified"),
        (
            "same_trace_exact_reveals_qualified",
            json!(false),
            "hold_unqualified",
        ),
        (
            "full_equal_cost_menu_qualified",
            json!(false),
            "hold_unqualified",
        ),
        (
            "target_withheld_until_release",
            json!(false),
            "hold_unqualified",
        ),
        ("drift", Value::Null, "hold_missing_input"),
    ] {
        let t = Disk::new();
        let mut q = menu();
        q[field] = val;
        t.put("q", &q);
        assert!(t.call("plan", "out"));
        let z = t.get("out");
        assert_eq!(z["status"], status);
        assert!(z["certificate"].is_null());
    }
    let t = Disk::new();
    let mut q = menu();
    q["clock"]["forecast_tick"] = json!(6);
    t.put("q", &q);
    assert!(t.call("plan", "order"));
    assert_eq!(t.get("order")["status"], "hold_order");
    q = menu();
    q["future_target"] = json!(2);
    t.put("q", &q);
    assert!(!t.call("plan", "bad"));
    assert!(!t.0.join("bad").exists());
    q = menu();
    q["drift"] = json!([1, 0]);
    t.put("q", &q);
    assert!(!t.call("plan", "denominator"));
    assert!(!t.0.join("denominator").exists());
}
#[test]
fn frozen_query_choice_qualified_receipts_and_never_overwrite() {
    let t = Disk::new();
    t.put("q", &menu());
    let f = t.first("T", json!([1, 4]));
    t.put("f", &f);
    assert!(t.call("choose", "choice"));
    let s = t.second("A", json!([2, 1]));
    let mut bad = s.clone();
    bad["key"] = json!("B");
    t.put("s", &bad);
    assert!(!t.call("apply", "wrong"));
    assert!(!t.0.join("wrong").exists());
    for (name, val, status) in [
        ("forecast_tick", json!(6), "hold_second_timing"),
        ("qualified", json!(false), "hold_second_unqualified"),
        ("reported", Value::Null, "hold_second_missing"),
        ("reported", json!([12, 1]), "hold_incompatible"),
    ] {
        let mut v = s.clone();
        v[name] = val;
        t.put("s", &v);
        assert!(t.call("apply", status));
        let r = t.get(status);
        assert_eq!(r["status"], status);
        assert!(r["target_band_cf"].is_null());
    }
    t.put("s", &s);
    t.put("sentinel", &json!("preserve"));
    assert!(!t.call("apply", "sentinel"));
    assert_eq!(t.get("sentinel"), "preserve");
    let mut choice = t.get("choice");
    choice["selected_key"] = json!("B");
    t.put("choice", &choice);
    assert!(!t.call("apply", "fake"));
    assert!(!t.0.join("fake").exists());
    let mut v = f.clone();
    v["received_tick"] = json!(3);
    t.put("f", &v);
    assert!(t.call("choose", "late"));
    assert_eq!(t.get("late")["status"], "hold_first_timing");
    let mut v = f.clone();
    v["query_sha256"] = json!("wrong");
    t.put("f", &v);
    assert!(!t.call("choose", "binding"));
    let mut v = f;
    v["reported"] = json!([6, 5]);
    t.put("f", &v);
    assert!(t.call("choose", "range"));
    assert_eq!(t.get("range")["status"], "hold_first_incompatible");
}
