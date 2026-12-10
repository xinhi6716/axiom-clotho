use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const DEMO: &str =
    include_str!("../../../examples/iv-noisy-complementary-reveal/synthetic-menu.json");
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
            "clotho-noisy-complementary-{}-{}",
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
            .arg(format!("{mode}-iv-noisy-complementary-reveal"))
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
        json!({"schema":"clotho.iv-noisy-complementary-first.v1","case_id":"synthetic-normalized","query_sha256":self.hash("q"),"key":key,"reported":x,"reveal_tick":2,"received_tick":2,"selection_tick":3,"qualified":true})
    }
    fn second(&self, key: &str, x: Value) -> Value {
        json!({"schema":"clotho.iv-noisy-complementary-second.v1","case_id":"synthetic-normalized","query_sha256":self.hash("q"),"choice_sha256":self.hash("choice"),"key":key,"reported":x,"selection_tick":3,"reveal_tick":4,"received_tick":4,"forecast_tick":5,"qualified":true})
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
fn all_fixed_unrestricted_adaptive_signed_and_bounded_error_controls() {
    // (K, h, sharp adaptive width, sharp best fixed width).
    let cases = [
        ([2, 1], [1, 8], (5, 4), (2, 1)),
        ([-2, 1], [1, 8], (5, 4), (2, 1)),
        ([1, 8], [1, 8], (5, 4), (11, 8)),
        ([-1, 8], [1, 8], (5, 4), (11, 8)),
        ([0, 1], [1, 8], (5, 4), (5, 4)),
        ([0, 1], [0, 1], (1, 1), (1, 1)),
        ([3, 1], [0, 1], (1, 1), (2, 1)),
        ([1, 3], [1, 2], (2, 1), (2, 1)),
        ([-5, 1], [5, 4], (2, 1), (2, 1)),
        ([0, 1], [3, 7], (13, 7), (13, 7)),
    ];
    for (k, h, adaptive, fixed) in cases {
        for mode in ["common", "separate"] {
            let t = Disk::new();
            let mut q = menu();
            q["drift"] = json!(k);
            q["error_halfwidth"] = json!(h);
            q["error_mode"] = json!(mode);
            t.put("q", &q);
            assert!(t.call("plan", "out"));
            let r = t.get("out");
            assert_eq!(r["status"], "planned");
            let v = &r["certificate"];
            assert_eq!(cf(&v["adaptive_width_cf"]), adaptive);
            assert_eq!(cf(&v["best_fixed_width_cf"]), fixed);
            let fs = v["fixed"].as_array().unwrap();
            let keys = [
                ["T", "T"],
                ["T", "A"],
                ["T", "B"],
                ["A", "A"],
                ["A", "B"],
                ["B", "B"],
            ];
            assert_eq!(fs.len(), 6);
            assert_eq!(
                v["best_fixed_pairs"].as_array().unwrap().len(),
                if fixed == (2, 1) { 6 } else { 1 }
            );
            for (i, (p, ks)) in fs.iter().zip(keys).enumerate() {
                assert_eq!(p["keys"], json!(ks));
                let want = if i == 4 { fixed } else { (2, 1) };
                assert_eq!(cf(&p["witness"]["width_cf"]), want);
                check_worlds(&p["witness"], &ks, k, h, mode);
            }
            check_worlds(
                &v["all_three_indistinguishable"],
                &["T", "A", "B"],
                k,
                h,
                mode,
            );
        }
    }
}

// Reconstruct worlds independently of the solver. Each run below is small:
// signed rational cross-products for this test corpus fit i128 exactly.
#[derive(Clone, Copy, Debug)]
struct F(i128, i128);
impl F {
    fn obs(v: &Value) -> F {
        let (p, d) = cf(v);
        F(i128::from(p), i128::from(d))
    }
    fn frac(x: [i64; 2]) -> F {
        F(i128::from(x[0]), i128::from(x[1]))
    }
    fn add(self, b: F) -> F {
        F(self.0 * b.1 + b.0 * self.1, self.1 * b.1)
    }
    fn neg(self) -> F {
        F(-self.0, self.1)
    }
    fn mul(self, b: F) -> F {
        F(self.0 * b.0, self.1 * b.1)
    }
    fn le(self, b: F) -> bool {
        self.0 * b.1 <= b.0 * self.1
    }
    fn eq(self, b: F) -> bool {
        self.0 * b.1 == b.0 * self.1
    }
    fn abs(self) -> F {
        F(self.0.abs(), self.1)
    }
}
fn check_worlds(c: &Value, keys: &[&str], k: [i64; 2], h: [i64; 2], mode: &str) {
    let (h, k) = (F::frac(h), F::frac(k));
    let obs = c["same_reports_cf"].as_array().unwrap();
    assert_eq!(obs.len(), keys.len());
    let low = F::obs(&c["low_qtuveaeb_cf"][0]);
    let high = F::obs(&c["high_qtuveaeb_cf"][0]);
    assert!(high.add(low.neg()).eq(F::obs(&c["width_cf"])));
    for which in ["low_qtuveaeb_cf", "high_qtuveaeb_cf"] {
        let w = c[which].as_array().unwrap();
        assert_eq!(w.len(), 6);
        let a: Vec<_> = w.iter().map(F::obs).collect();
        let (q, t, u, v, ea, eb) = (a[0], a[1], a[2], a[3], a[4], a[5]);
        assert!(F(0, 1).le(q) && q.le(F(2, 1)) && F(0, 1).le(t) && t.le(F(1, 1)));
        assert!(
            u.abs().le(t) && v.abs().le(F(1, 1).add(t.neg())) && ea.abs().le(h) && eb.abs().le(h)
        );
        assert!(mode != "common" || ea.eq(eb));
        for (key, y) in keys.iter().zip(obs) {
            let base = q.add(k.mul(t));
            let z = match *key {
                "T" => t,
                "A" => base.add(u).add(ea),
                "B" => base.add(v).add(eb),
                _ => panic!(),
            };
            assert!(z.eq(F::obs(y)), "infeasible {which} on {key}");
        }
    }
}

#[test]
fn actual_adaptive_receipts_after_first_only_with_all_tie_controls() {
    for (tval, next, val, lo, hi, minima, h, minimax) in [
        (
            [1, 4],
            "A",
            [2, 1],
            (9, 8),
            (15, 8),
            json!(["A"]),
            [1, 8],
            (3, 4),
        ),
        (
            [3, 4],
            "B",
            [2, 1],
            (1, 8),
            (7, 8),
            json!(["B"]),
            [1, 8],
            (3, 4),
        ),
        (
            [1, 2],
            "A",
            [2, 1],
            (3, 8),
            (13, 8),
            json!(["A", "B"]),
            [1, 8],
            (5, 4),
        ),
        (
            [1, 2],
            "A",
            [2, 1],
            (0, 1),
            (2, 1),
            json!(["T", "A", "B"]),
            [1, 2],
            (2, 1),
        ),
        (
            [3, 4],
            "B",
            [2, 1],
            (0, 1),
            (3, 2),
            json!(["T", "A", "B"]),
            [3, 4],
            (2, 1),
        ),
        (
            [0, 1],
            "A",
            [2, 1],
            (2, 1),
            (2, 1),
            json!(["A"]),
            [0, 1],
            (0, 1),
        ),
    ] {
        let t = Disk::new();
        let mut q = menu();
        q["error_halfwidth"] = json!(h);
        t.put("q", &q);
        t.put("f", &t.first("T", json!(tval)));
        assert!(t.call("choose", "choice"));
        let c = t.get("choice");
        assert_eq!(c["selected_key"], next);
        assert_eq!(c["t_policy_minimizers"], minima);
        assert_eq!(cf(&c["conditional_minimax_width_cf"]), minimax);
        t.put("s", &t.second(next, json!(val)));
        assert!(t.call("apply", "out"));
        let v = t.get("out");
        assert_eq!(v["status"], "conditioned");
        band(&v["target_band_cf"], lo, hi);
        check_worlds(&v["witness"], &["T", next], [2, 1], h, "common");
    }
}

#[test]
fn joint_common_vs_separate_error_and_immutable_repeats() {
    // If A=2 and B=0, errors separately may account for the difference of 2;
    // one shared error cannot. Exactly |A-B|=1 is allowed in the common case.
    for (mode, keys, x, y, band_expected) in [
        (
            "separate",
            ["A", "B"],
            [2, 1],
            [0, 1],
            Some(((1, 2), (3, 2))),
        ),
        (
            "separate",
            ["B", "A"],
            [0, 1],
            [2, 1],
            Some(((1, 2), (3, 2))),
        ),
        ("common", ["A", "B"], [2, 1], [0, 1], None),
        ("common", ["B", "A"], [0, 1], [2, 1], None),
        ("common", ["A", "B"], [3, 2], [1, 2], Some(((0, 1), (2, 1)))),
        ("common", ["A", "A"], [2, 1], [4, 2], Some(((1, 2), (2, 1)))),
        ("separate", ["A", "A"], [2, 1], [5, 2], None),
        ("common", ["T", "T"], [1, 3], [2, 6], Some(((0, 1), (2, 1)))),
    ] {
        let t = Disk::new();
        let mut q = menu();
        q["error_mode"] = json!(mode);
        q["drift"] = json!([0, 1]);
        q["error_halfwidth"] = json!([1, 2]);
        q["protocol"] = json!({"kind":"fixed","keys":keys});
        t.put("q", &q);
        t.put("f", &t.first(keys[0], json!(x)));
        assert!(t.call("choose", "choice"));
        let choice = t.get("choice");
        assert_eq!(choice["selected_key"], keys[1]);
        t.put("s", &t.second(keys[1], json!(y)));
        assert!(t.call("apply", "out"));
        let r = t.get("out");
        if let Some((l, u)) = band_expected {
            assert_eq!(r["status"], "conditioned");
            band(&r["target_band_cf"], l, u);
            check_worlds(&r["witness"], &keys, [0, 1], [1, 2], mode);
            assert!(
                F::obs(&r["witness"]["same_reports_cf"][0]).eq(F::frac(x))
                    && F::obs(&r["witness"]["same_reports_cf"][1]).eq(F::frac(y))
            );
        } else {
            assert_eq!(r["status"], "hold_incompatible");
            assert!(r["target_band_cf"].is_null());
        }
    }
}

#[test]
fn noisy_specific_malformed_inputs_fail_without_output() {
    for (name, value) in [
        ("error_mode", json!("gaussian")),
        ("error_halfwidth", json!([-1, 3])),
        ("error_halfwidth", json!([1, 0])),
        ("target_span", json!([2, 1])),
    ] {
        let t = Disk::new();
        let mut q = menu();
        q[name] = value;
        t.put("q", &q);
        assert!(!t.call("plan", "bad"));
        assert!(!t.0.join("bad").exists());
    }
}
#[test]
fn unknown_fields_refuse_qualification_and_time_hold_without_artificial_gain() {
    for (field, val, status) in [
        ("joint_family_qualified", json!(false), "hold_unqualified"),
        (
            "same_trace_registered_reveals_qualified",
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
        ("error_halfwidth", Value::Null, "hold_missing_input"),
        ("error_mode", Value::Null, "hold_missing_input"),
        ("error_model_qualified", json!(false), "hold_unqualified"),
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

#[test]
fn archived_fixture_digest_chain_replays_without_regenerating_receipts() {
    let t = Disk::new();
    fs::write(t.0.join("q"), DEMO).unwrap();
    fs::write(
        t.0.join("f"),
        include_bytes!("../../../examples/iv-noisy-complementary-reveal/synthetic-first.json"),
    )
    .unwrap();
    fs::write(
        t.0.join("s"),
        include_bytes!("../../../examples/iv-noisy-complementary-reveal/synthetic-second.json"),
    )
    .unwrap();
    assert!(t.call("plan", "plan"));
    assert!(t.call("choose", "choice"));
    assert!(t.call("apply", "out"));
    assert_eq!(t.get("choice")["selected_key"], "A");
    band(&t.get("out")["target_band_cf"], (9, 8), (15, 8));
}
