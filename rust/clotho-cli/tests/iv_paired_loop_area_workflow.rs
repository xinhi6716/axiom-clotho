use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static SEQ: AtomicUsize = AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "clotho-paired-area-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn call(&self, q: &Value, name: &str) -> (bool, Option<Value>) {
        let p = self.0.join("q.json");
        let o = self.0.join(name);
        fs::write(&p, serde_json::to_vec(q).unwrap()).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("predict-iv-paired-loop-area")
            .arg("--input")
            .arg(&p)
            .arg("--out")
            .arg(&o)
            .output()
            .unwrap();
        (
            run.status.success(),
            fs::read(o)
                .ok()
                .map(|b| serde_json::from_slice(&b).unwrap()),
        )
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/paired-loop-area/synthetic-query.json"
    ))
    .unwrap()
}
// Independent bounded integer rational oracle for these small fixtures.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
struct F(i128, i128);
impl F {
    fn new(n: i128, d: i128) -> Self {
        assert!(d > 0);
        let (mut a, mut b) = (n.abs(), d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Self(n / a, d / a)
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.0 * o.1 + self.1 * o.0, self.1 * o.1)
    }
    fn mul(self, o: Self) -> Self {
        Self::new(self.0 * o.0, self.1 * o.1)
    }
    fn le(self, o: Self) -> bool {
        self.0 * o.1 <= o.0 * self.1
    }
}
fn read(x: &Value) -> F {
    F::new(
        i128::from(x[0].as_i64().unwrap()),
        i128::from(x[1].as_i64().unwrap()),
    )
}
fn val(x: &Value) -> F {
    let (mut n, mut d) = (1i128, 0i128);
    for a in x[1].as_array().unwrap().iter().rev() {
        let q = i128::from_str_radix(a.as_str().unwrap(), 2).unwrap();
        (n, d) = (q * n + d, n);
    }
    F::new(if x[0] == true { -n } else { n }, d)
}
fn band(o: &Value, key: &str) -> [F; 2] {
    [val(&o[key][0]), val(&o[key][1])]
}
fn replay(q: &Value, o: &Value) {
    let n = q["knots"].as_array().unwrap().len();
    let k = q["prefix"].as_array().unwrap().len();
    for j in 0..2 {
        let wit = &o["endpoint_witnesses"][j];
        let (a, b) = (val(&wit["amplitude_cf"]), val(&wit["drift_per_tick_cf"]));
        assert!(read(&q["amplitude"][0]).le(a) && a.le(read(&q["amplitude"][1])));
        assert!(read(&q["drift_per_tick"][0]).le(b) && b.le(read(&q["drift_per_tick"][1])));
        let shift = i128::from(wit["future_shift_tick"].as_i64().unwrap());
        let mut area = F(0, 1);
        for i in 0..n {
            let row = &q["knots"][i];
            let err = val(&wit["errors_cf"][i]);
            let d = val(&wit["curve_cf"][i]);
            assert!(read(&row["error"][0]).le(err) && err.le(read(&row["error"][1])));
            let dt = i128::from(row["second_tick"].as_i64().unwrap())
                - i128::from(row["first_tick"].as_i64().unwrap())
                + if i < k { 0 } else { shift };
            assert_eq!(
                d,
                a.mul(read(&row["template"])).add(b.mul(F(dt, 1))).add(err)
            );
            if i < k {
                assert_eq!(d, read(&q["prefix"][i]["reported_difference"]));
            }
            assert!(
                val(&o["knot_reports_cf"][i][0]).le(d) && d.le(val(&o["knot_reports_cf"][i][1]))
            );
            if i > 0 {
                let prev = &q["knots"][i - 1];
                let dv = read(&row["voltage"]).add(read(&prev["voltage"]).mul(F(-1, 1)));
                area = area.add(d.add(val(&wit["curve_cf"][i - 1])).mul(dv).mul(F(1, 2)));
            }
        }
        assert_eq!(area, band(o, "report_area_cf")[j]);
        assert_eq!(area, val(&wit["area_cf"]));
    }
}
#[test]
fn conditional_curve_is_not_the_product_of_sharp_knot_ranges() {
    let t = Temp::new();
    let mut q = fixture();
    let out = t.call(&q, "result").1.unwrap();
    assert_eq!(out["status"], "predicted");
    assert_eq!(out["area_unit"], "uA V");
    assert_eq!(band(&out, "report_area_cf"), [F(-2, 1), F(0, 1)]);
    assert_eq!(band(&out, "clean_area_cf"), [F(-2, 1), F(0, 1)]);
    assert_eq!(band(&out, "independent_clock_area_cf"), [F(-2, 1), F(0, 1)]);
    assert_eq!(band(&out, "independent_knots_area_cf"), [F(-4, 1), F(2, 1)]);
    replay(&q, &out);
    q["future_shift_ticks"] = json!([0, 2]);
    let shifted = t.call(&q, "shifted").1.unwrap();
    assert_eq!(band(&shifted, "report_area_cf"), [F(-46, 5), F(0, 1)]);
    assert_eq!(band(&shifted, "clean_area_cf"), [F(-2, 1), F(0, 1)]);
    replay(&q, &shifted);
    assert!(!t.call(&q, "result").0);
    assert_eq!(t.call(&q, "result").1.unwrap(), out);
}
#[test]
fn loose_drift_cancels_but_independently_reselected_slopes_do_not() {
    let t = Temp::new();
    let mut q = fixture();
    q["issue_tick"] = json!(17);
    q["prefix"] = json!([]);
    q["future_shift_ticks"] = json!([-1, 2]);
    q["amplitude"] = json!([[2, 1], [2, 1]]);
    q["drift_per_tick"] = json!([[-1, 1], [2, 1]]);
    let f = t.call(&q, "f").1.unwrap();
    assert_eq!(f["status"], "predicted");
    assert_eq!(band(&f, "report_area_cf"), [F(-2, 1), F(-2, 1)]);
    // Positive and negative weights each have magnitude 3. Largest admissible
    // separation is 22 ticks and the slope range has width 3: 3*22*3=198.
    assert_eq!(
        band(&f, "independent_clock_area_cf"),
        [F(-200, 1), F(196, 1)]
    );
    assert_eq!(
        band(&f, "independent_knots_area_cf"),
        [F(-200, 1), F(196, 1)]
    );
    replay(&q, &f);
}
#[test]
fn signed_errors_are_conditioned_once_and_replayed_with_their_true_signs() {
    let t = Temp::new();
    let mut q = fixture();
    for row in q["knots"].as_array_mut().unwrap().iter_mut().skip(2) {
        row["error"] = json!([[-1, 1], [2, 1]]);
    }
    let f = t.call(&q, "f").1.unwrap();
    assert_eq!(band(&f, "report_area_cf"), [F(-19, 2), F(6, 1)]);
    replay(&q, &f);
    q["prefix"][1]["reported_difference"] = json!([51, 1]);
    let bad = t.call(&q, "bad").1.unwrap();
    assert_eq!(bad["status"], "incompatible_prefix");
    assert!(bad.get("report_area_cf").is_none());
}
#[test]
fn ineligible_clocks_hold_without_decoding_payload_future_labels_rejected() {
    let t = Temp::new();
    let mut q = fixture();
    q["prefix"][0]["reported_difference"] = json!("unavailable");
    q["prefix"][1]["received_tick"] = json!(23);
    let o = t.call(&q, "late").1.unwrap();
    assert_eq!(o["status"], "hold");
    assert_eq!(
        o["reason"],
        "prefix_receipt_not_available_strictly_before_issue"
    );
    let mut q = fixture();
    q["future_shift_ticks"] = json!([-1, 2]);
    assert_eq!(
        t.call(&q, "tie").1.unwrap()["reason"],
        "pending_epoch_not_strictly_future"
    );
    let mut q = fixture();
    q["history_ids"] = json!(["a", "a"]);
    assert_eq!(t.call(&q, "id").1.unwrap()["status"], "hold");
    let mut q = fixture();
    q["qualified"] = json!(false);
    q["amplitude"] = json!("opaque");
    assert_eq!(t.call(&q, "gate").1.unwrap()["status"], "hold");
    let mut q = fixture();
    q["knots"][7]["reported_difference"] = json!([0, 1]);
    assert_eq!(t.call(&q, "leak"), (false, None));
    let mut q = fixture();
    q["knots"][8]["voltage"] = json!([1, 1]);
    assert_eq!(t.call(&q, "open").1.unwrap()["status"], "hold");
    let mut q = fixture();
    q["knots"][3]["template"] = json!([1, 0]);
    assert_eq!(t.call(&q, "invalid"), (false, None));
}
#[test]
fn extreme_time_origin_difference_uses_exact_subtraction_without_i64_overflow() {
    let t = Temp::new();
    let mut q = fixture();
    q["amplitude"] = json!([[0, 1], [0, 1]]);
    q["drift_per_tick"] = json!([[1, 1], [1, 1]]);
    q["registration_tick"] = json!(i64::MIN);
    q["issue_tick"] = json!(0);
    q["prefix"] = json!([]);
    for (i, row) in q["knots"].as_array_mut().unwrap().iter_mut().enumerate() {
        row["first_tick"] = json!(i64::MIN + 100 + i as i64);
        row["second_tick"] = json!(i64::MAX - 200 + i as i64);
    }
    let f = t.call(&q, "f").1.unwrap();
    assert_eq!(band(&f, "report_area_cf"), [F(0, 1), F(0, 1)]);
    replay(&q, &f);
}
