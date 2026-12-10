use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const EX: &str = include_str!("../../../examples/sealed-affine-fifth/query.json");
const P: &str = "predict-iv-sealed-affine-fifth";
const S: &str = "score-iv-sealed-affine-fifth";

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "clotho-sealed-fifth-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&d).unwrap();
        Self(d)
    }
    fn put(&self, n: &str, v: &Value) {
        fs::write(self.0.join(n), serde_json::to_vec(v).unwrap()).unwrap()
    }
    fn get(&self, n: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()
    }
    fn run(&self, args: &[&str]) -> bool {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
            .status
            .success()
    }
    fn issue(&self, q: &Value, n: &str) -> bool {
        self.put("q", q);
        self.run(&[P, "--input", "q", "--out", n])
    }
    fn companions(&self, q: &Value, n: &str) -> (Value, Value) {
        (
            json!({"schema":"clotho.iv-sealed-affine-fifth-seal.v1","slot_id":q["slot_id"],"receipt_clock":q["identity"]["receipt_clock"],"prediction_sha256":format!("{:x}",Sha256::digest(fs::read(self.0.join(n)).unwrap())),"issue_window":[45,46],"unique_external_slot_qualified":true}),
            json!({"schema":"clotho.iv-sealed-affine-fifth-observed.v1","slot_id":q["slot_id"],"identity":q["identity"],"target":q["target"],"acquisition":[50,51],"available":[52,53],"qualified":true,"reported_band":[[1,16],[1,16]]}),
        )
    }
    fn score(&self, p: &str, seal: &Value, h: &Value, n: &str) -> bool {
        self.put("seal", seal);
        self.put("held", h);
        self.run(&[
            S,
            "--prediction",
            p,
            "--seal",
            "seal",
            "--input",
            "held",
            "--out",
            n,
        ])
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn example() -> Value {
    serde_json::from_str(EX).unwrap()
}
fn dec(v: &Value) -> (i128, i128) {
    let mut n = 1;
    let mut d = 0;
    for w in v[1].as_array().unwrap().iter().rev() {
        let t = i128::from_str_radix(w.as_str().unwrap(), 2).unwrap() * n + d;
        d = n;
        n = t;
    }
    (if v[0] == true { -n } else { n }, d)
}
#[test]
fn support_infers_rate_with_either_sign_and_signed_future_error() {
    let t = Temp::new();
    for sign in [1, -1] {
        let mut q = example();
        q["readings"] = json!([[sign, 1], [sign, 2], [sign, 4], [sign, 8]]);
        q["fifth_error"] = json!([[1, 64], [2, 64]]);
        let name = if sign == 1 { "pos" } else { "neg" };
        assert!(t.issue(&q, name));
        let f = t.get(name);
        assert_eq!(f["status"], "issued");
        let v = &f["result"]["reported_band_cf"];
        if sign == 1 {
            assert_eq!((dec(&v[0]), dec(&v[1])), ((-3, 32), (19, 64)));
        } else {
            assert_eq!((dec(&v[0]), dec(&v[1])), ((-1, 4), (9, 64)));
        }
        let r = &f["result"]["fitted_rate_band_cf"];
        assert_eq!((dec(&r[0]), dec(&r[1])), ((1, 4), (3, 4)));
    }
    let mut q = example();
    q["readings"] = json!([[-1, 1], [1, 1], [3, 1], [5, 1]]);
    assert!(t.issue(&q, "flat"));
    assert_eq!(t.get("flat")["result"]["affine_only"], true);
    let f = t.get("flat");
    let b = &f["result"]["reported_band_cf"];
    assert_eq!((dec(&b[0]), dec(&b[1])), ((7, 1), (7, 1)));
    q["readings"][3] = json!([6, 1]);
    assert!(t.issue(&q, "impossible"));
    assert_eq!(t.get("impossible")["status"], "prefix_incompatible");
    let (s, h) = t.companions(&q, "impossible");
    assert!(t.score("impossible", &s, &h, "nopred"));
    assert_eq!(t.get("nopred")["status"], "hold_no_issued_forecast");
}
#[test]
fn closed_edges_and_a_two_mode_fixture_that_appears_single_in_the_prefix() {
    let t = Temp::new();
    let q = example();
    assert!(t.issue(&q, "p"));
    let (s, h) = t.companions(&q, "p");
    for (i, (band, want)) in [
        (json!([[-7, 64], [-7, 64]]), "contained"),
        (json!([[17, 64], [17, 64]]), "contained"),
        (json!([[1, 4], [1, 2]]), "partial_overlap"),
        (json!([[18, 64], [18, 64]]), "outside"),
    ]
    .iter()
    .enumerate()
    {
        let mut g = h.clone();
        g["reported_band"] = band.clone();
        let n = format!("s{i}");
        assert!(t.score("p", &s, &g, &n));
        let v = t.get(&n);
        assert_eq!(v["status"], *want);
        assert_eq!(
            (
                v["registered"].as_u64(),
                v["scored"].as_u64(),
                v["unscored"].as_u64()
            ),
            (Some(1), Some(1), Some(0))
        );
    }
    let mut q = example();
    q["readings"] = json!([[2, 1], [1, 1], [5, 8], [7, 16]]);
    q["fourth_error"] = json!([[0, 1], [0, 1]]);
    assert!(t.issue(&q, "two"));
    let v = t.get("two");
    assert_eq!(dec(&v["result"]["fitted_rate_band_cf"][0]), (3, 10));
    let (s, mut h) = t.companions(&q, "two");
    h["reported_band"] = json!([[41, 128], [41, 128]]);
    assert!(t.score("two", &s, &h, "miss"));
    assert_eq!(t.get("miss")["status"], "outside");
}
#[test]
fn time_uncertainty_and_identity_never_reduce_the_registered_count() {
    let t = Temp::new();
    let q = example();
    assert!(t.issue(&q, "p"));
    let (s, h) = t.companions(&q, "p");
    for (i, mut seal, mut held) in (0..10).map(|i| (i, s.clone(), h.clone())) {
        let status = match i {
            0 => {
                seal["issue_window"] = json!([43, 46]);
                "hold_chronology"
            }
            1 => {
                seal["issue_window"] = json!([46, 50]);
                "hold_chronology"
            }
            2 => {
                held["acquisition"] = json!([44, 45]);
                "hold_chronology"
            }
            3 => {
                held["available"] = json!([51, 53]);
                "hold_chronology"
            }
            4 => {
                held["target"]["grid_tick"] = json!(5);
                "hold_mismatched_slot_or_target"
            }
            5 => {
                held["identity"]["route"] = json!("other");
                "hold_mismatched_slot_or_target"
            }
            6 => {
                seal["unique_external_slot_qualified"] = json!(false);
                "hold_unqualified_seal_or_observation"
            }
            7 => {
                held["acquisition"] = Value::Null;
                "hold_chronology"
            }
            8 => {
                held["identity"]["point_operator"] = json!("boxcar");
                "hold_mismatched_slot_or_target"
            }
            _ => {
                held["reported_band"] = Value::Null;
                "hold_missing_report"
            }
        };
        if i < 9 {
            held["reported_band"] = json!("not a number: unavailable");
        }
        let n = format!("hold{i}");
        assert!(t.score("p", &seal, &held, &n));
        let v = t.get(&n);
        assert_eq!(v["status"], status);
        assert_eq!(
            (
                v["registered"].as_u64(),
                v["scored"].as_u64(),
                v["unscored"].as_u64()
            ),
            (Some(1), Some(0), Some(1))
        );
    }
}
#[test]
fn failed_prior_cannot_leak_raw_data_and_rehashed_tampering_cannot_change_a_forecast() {
    let t = Temp::new();
    let mut q = example();
    q["readings"] = json!("hidden");
    q["calibration"]["available"] = json!([9, 10]);
    assert!(t.issue(&q, "prior"));
    let v = t.get("prior");
    assert_eq!(v["status"], "hold_prior");
    assert_eq!(v["query"]["readings"], Value::Null);
    let q = example();
    assert!(t.issue(&q, "good"));
    let (s, h) = t.companions(&q, "good");
    assert!(t.score("good", &s, &h, "scored"));
    let original = fs::read(t.0.join("scored")).unwrap();
    assert!(!t.score("good", &s, &h, "scored"));
    assert_eq!(fs::read(t.0.join("scored")).unwrap(), original);
    let mut p = t.get("good");
    p["result"]["endpoints_attained"] = json!(false);
    t.put("altered", &p);
    let (s2, h2) = t.companions(&q, "altered");
    assert!(!t.score("altered", &s, &h2, "bad"));
    assert!(!t.score("altered", &s2, &h2, "bad"));
    let mut leak = q.clone();
    leak["target"]["reading"] = json!([9, 1]);
    assert!(!t.issue(&leak, "bad"));
    let mut leak = q.clone();
    leak["readings"] = json!([[1, 1], [2, 1], [3, 1], [4, 1], [5, 1]]);
    assert!(!t.issue(&leak, "bad"));
    let mut bad = q;
    bad["rate_band"] = json!([[0, 1], [3, 4]]);
    assert!(!t.issue(&bad, "bad"));
    assert!(!t.0.join("bad").exists());
}
