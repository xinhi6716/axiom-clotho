use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const P: &[u8] = include_bytes!("../../../examples/iv-censored-owner/plan.json");
const C: &[u8] = include_bytes!("../../../examples/iv-censored-owner/cal.json");
const S: &[u8] = include_bytes!("../../../examples/iv-censored-owner/seal.json");
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "clotho-censored-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&d).unwrap();
        Self(d)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn run(d: &Temp, out: &Path) -> bool {
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("calibrate-iv-censored-owner-band")
        .arg("--plan")
        .arg(d.path("p"))
        .arg("--input")
        .arg(d.path("c"))
        .arg("--seal")
        .arg(d.path("s"))
        .arg("--out")
        .arg(out)
        .output()
        .unwrap()
        .status
        .success()
}
fn fixtures() -> (Value, Value, Value) {
    (
        serde_json::from_slice(P).unwrap(),
        serde_json::from_slice(C).unwrap(),
        serde_json::from_slice(S).unwrap(),
    )
}
fn write(d: &Temp, p: &Value, c: &Value, s: &Value) {
    let pb = serde_json::to_vec(p).unwrap();
    let digest = format!("{:x}", Sha256::digest(&pb));
    let mut c = c.clone();
    let mut s = s.clone();
    c["plan_sha256"] = json!(digest);
    s["plan_sha256"] = json!(digest);
    fs::write(d.path("p"), pb).unwrap();
    fs::write(d.path("s"), serde_json::to_vec(&s).unwrap()).unwrap();
    fs::write(d.path("c"), serde_json::to_vec(&c).unwrap()).unwrap();
}
fn score(p: &Value, c: &Value, s: &Value) -> Value {
    let d = Temp::new();
    write(&d, p, c, s);
    let out = d.path("o");
    assert!(run(&d, &out));
    serde_json::from_slice(&fs::read(out).unwrap()).unwrap()
}
fn integer(v: &Value) -> i64 {
    assert_eq!(v[0], false);
    let terms = v[1].as_array().unwrap();
    assert_eq!(terms.len(), 1);
    i64::from_str_radix(terms[0].as_str().unwrap(), 2).unwrap()
}
fn make(owners: &[i64], hide_high: bool) -> (Value, Value, Value) {
    let (mut p, mut c, s) = fixtures();
    let basep = p["centers"].as_array().unwrap()[..2].to_vec();
    let basec = c["rows"].as_array().unwrap()[..2].to_vec();
    p["centers"] = json!([]);
    c["rows"] = json!([]);
    p["calibration_owners"] = json!([]);
    for &i in owners {
        let id = format!("D{i}");
        p["calibration_owners"]
            .as_array_mut()
            .unwrap()
            .push(json!(id));
        for j in 0..2 {
            let mut x = basep[j].clone();
            x["owner"] = json!(id);
            p["centers"].as_array_mut().unwrap().push(x);
            let mut y = basec[j].clone();
            y["owner"] = json!(id);
            let val = if j == 0 { 0 } else { i };
            let interval = if hide_high && j == 1 && i == 20 {
                json!([null, null])
            } else {
                json!([[val, 1], [val, 1]])
            };
            y["repeats"][0]["bounds_a"] = json!(vec![interval; 4]);
            c["rows"].as_array_mut().unwrap().push(y);
        }
    }
    (p, c, s)
}

#[test]
fn same_complete_physical_roster_oracle_not_complete_case_screen() {
    let mut counts = [0; 3];
    for held in 0..21 {
        let rest = (0..21).filter(|&i| i != held).collect::<Vec<_>>();
        let (p, c, s) = make(&rest, true);
        let o = score(&p, &c, &s);
        assert_eq!(o["status"], "calibrated");
        assert_eq!(o["order_rank"], 19);
        let upper = integer(&o["upper_radius_cf"]);
        let lower = integer(&o["lower_radius_diagnostic_cf"]);
        let full = (0..21).filter(|&i| i != held).collect::<Vec<_>>();
        let oracle = full[18];
        assert!(lower <= oracle && oracle <= upper);
        let naive = full
            .iter()
            .filter(|&&i| i != 20)
            .copied()
            .collect::<Vec<_>>();
        let n = naive.len() + 1;
        let k = n - n / 10;
        if upper >= held {
            counts[0] += 1;
        }
        if oracle >= held {
            counts[1] += 1;
        }
        if naive[k - 1] >= held {
            counts[2] += 1;
        }
    }
    assert_eq!(counts, [19, 19, 18]);
}

#[test]
fn bounded_censor_unbounded_rank_and_competing_events_are_different() {
    let (mut p, mut c, mut s) = fixtures();
    let out = score(&p, &c, &s);
    assert_eq!(out["status"], "calibrated");
    assert_eq!(integer(&out["lower_radius_diagnostic_cf"]), 8);
    assert_eq!(integer(&out["upper_radius_cf"]), 9);
    c["rows"][17]["repeats"][0]["bounds_a"][0] = json!([[15, 1], null]);
    let o = score(&p, &c, &s);
    assert_eq!(o["status"], "hold_unbounded_upper_rank");
    assert_eq!(integer(&o["lower_radius_diagnostic_cf"]), 15);
    assert_eq!(o["owner_scores"][8]["status"], "upper_unbounded");
    assert_eq!(o["finite_upper_owners"], 8);
    assert!(o["upper_radius_cf"].is_null());
    c["rows"][17]["target_status"] = json!("physically_undefined");
    c["rows"][17]["repeats"] = json!([]);
    c["rows"][17]["actual_sweep_start_tick"] = Value::Null;
    c["rows"][17]["released_tick"] = Value::Null;
    let o = score(&p, &c, &s);
    assert_eq!(
        o["owner_scores"][8]["status"],
        "hold_physically_undefined_target"
    );
    assert!(o["order_rank"].is_null());
    c["rows"].as_array_mut().unwrap().pop();
    let o = score(&p, &c, &s);
    assert_eq!(
        o["owner_scores"][8]["status"],
        "hold_unverified_acquisition"
    );
    p["finite_numerical_targets_predeclared"] = json!(false);
    assert_eq!(
        score(&p, &c, &s)["status"],
        "hold_target_policy_or_hard_bounds_unqualified"
    );
    p["finite_numerical_targets_predeclared"] = json!(true);
    s["recorded_tick"] = json!(10);
    assert_eq!(
        score(&p, &c, &s)["status"],
        "hold_plan_not_sealed_before_acquisition"
    );
}

#[test]
fn finite_rank_depends_on_number_of_registered_not_finitely_measured_owners() {
    let (p, mut c, s) = make(&(0..19).collect::<Vec<_>>(), false);
    for n in 1..=2 {
        c["rows"][2 * n - 1]["repeats"][0]["bounds_a"][0] = json!([null, null]);
        let o = score(&p, &c, &s);
        assert_eq!(o["registered_owners"], 19);
        assert_eq!(o["order_rank"], 18);
        assert_eq!(o["finite_upper_owners"], 19 - n);
        if n == 1 {
            assert_eq!(integer(&o["upper_radius_cf"]), 18);
        } else {
            assert!(o["upper_radius_cf"].is_null());
        }
    }
}

#[test]
fn swapped_plan_aliased_owner_impossible_support_and_clobber_are_refused() {
    let mut p: Value = serde_json::from_slice(P).unwrap();
    let mut c: Value = serde_json::from_slice(C).unwrap();
    let s: Value = serde_json::from_slice(S).unwrap();
    let d = Temp::new();
    write(&d, &p, &c, &s);
    assert!(run(&d, &d.path("o")));
    let original = fs::read(d.path("o")).unwrap();
    assert!(!run(&d, &d.path("o")));
    assert_eq!(fs::read(d.path("o")).unwrap(), original);
    p["issue_tick"] = json!(4);
    fs::write(d.path("p"), serde_json::to_vec(&p).unwrap()).unwrap();
    assert!(!run(&d, &d.path("tamper")));
    p["issue_tick"] = json!(2);
    p["training_owners"] = json!(["device01"]);
    write(&d, &p, &c, &s);
    assert!(!run(&d, &d.path("alias")));
    p["training_owners"] = json!(["train"]);
    c["rows"][1]["repeats"][0]["bounds_a"][0] = json!([[2, 1], [1, 1]]);
    write(&d, &p, &c, &s);
    assert!(!run(&d, &d.path("invalid")));
    for x in ["tamper", "alias", "invalid"] {
        assert!(!d.path(x).exists());
    }
}
