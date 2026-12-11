//! Exact, prospective two-issue replay at the native executable boundary.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const H1: &str = include_str!("../../../examples/iv_paired_gain_area/h1.json");
const H2: &str = include_str!("../../../examples/iv_paired_gain_area/h2.json");
const R: &str = include_str!("../../../examples/iv_paired_gain_area/reference.json");
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-paired-gain-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn put(&self, k: &str, bytes: &[u8]) {
        fs::write(self.0.join(k), bytes).unwrap();
    }
    fn get(&self, k: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(k)).unwrap()).unwrap()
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
    fn issue(&self, k: &str, i: &str) {
        assert!(self.run(&["issue-iv-curve-plane", "--input", k, "--out", i]));
    }
    fn paired(&self) -> bool {
        self.run(&[
            "predict-iv-paired-gain-area",
            "--h1-plan",
            "h1",
            "--h1-issue",
            "i1",
            "--h2-plan",
            "h2",
            "--h2-issue",
            "i2",
            "--input",
            "ref",
            "--out",
            "result",
        ])
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn e(n: i64, d: i64) -> Value {
    let (mut n, mut d, sign) = (n.abs(), d, n < 0);
    let mut digits = vec![];
    loop {
        digits.push(format!("{:b}", n / d));
        let r = n % d;
        if r == 0 {
            break;
        }
        n = d;
        d = r;
    }
    json!([sign, digits])
}
fn fixtures() -> ([Value; 2], Value) {
    (
        [
            serde_json::from_str(H1).unwrap(),
            serde_json::from_str(H2).unwrap(),
        ],
        serde_json::from_str(R).unwrap(),
    )
}
fn h(x: &[u8]) -> String {
    format!("{:x}", Sha256::digest(x))
}
fn bind(arms: &mut [Value; 2], r: &Value) {
    let b: Vec<_> = arms
        .iter()
        .map(|v| {
            let mut w = v.clone();
            w.as_object_mut().unwrap().remove("paired_area_contract");
            h(&serde_json::to_vec(&w).unwrap())
        })
        .collect();
    let rh = h(&serde_json::to_vec(r).unwrap());
    for v in arms {
        let s = &mut v["paired_area_contract"]["policy"];
        s["arm_payload_sha256"] = json!(b);
        s["reference_sha256"] = json!(rh);
    }
}
fn write_issue(d: &Dir, a: &[Value; 2], r: &Value) {
    for ((v, k), i) in a.iter().zip(["h1", "h2"]).zip(["i1", "i2"]) {
        d.put(k, &serde_json::to_vec(v).unwrap());
        d.issue(k, i);
    }
    d.put("ref", &serde_json::to_vec(r).unwrap());
}
fn after(f: impl FnOnce(&mut [Value; 2], &mut Value)) -> (bool, Option<Value>) {
    let (mut a, mut r) = fixtures();
    f(&mut a, &mut r);
    bind(&mut a, &r);
    let d = Dir::new();
    write_issue(&d, &a, &r);
    let ok = d.paired();
    (
        ok,
        if ok {
            Some(d.get("result"))
        } else {
            assert!(!d.0.join("result").exists());
            None
        },
    )
}
#[test]
fn example_sharp_contrast_relaxed_control_and_witnesses() {
    let d = Dir::new();
    d.put("h1", H1.as_bytes());
    d.put("h2", H2.as_bytes());
    d.put("ref", R.as_bytes());
    d.issue("h1", "i1");
    d.issue("h2", "i2");
    assert!(d.paired());
    let v = d.get("result");
    assert_eq!(v["sign"], "strictly_positive");
    assert_eq!(v["status"], "predicted");
    assert_eq!(v["shared_bounds_cf"], json!([e(3, 2), e(5, 2)]));
    assert_eq!(
        v["separate_gain_zero_bounds_cf"],
        json!([e(-13, 2), e(21, 2)])
    );
    assert_eq!(
        v["weights_v_cf"],
        json!([e(3, 8), e(1, 1), e(5, 8), e(-1, 2), e(-1, 1), e(-1, 2)])
    );
    for j in 0..2 {
        let w = &v["joint_witnesses"][j];
        assert_eq!(w["contrast_cf"], v["shared_bounds_cf"][j]);
        assert_eq!(w["h1_currents_cf"].as_array().unwrap().len(), 6);
        assert_eq!(w["h2_currents_cf"].as_array().unwrap().len(), 6);
    }
    assert_eq!(v["area_unit"], "uA*V");
    assert_ne!(v["h1_issue_sha256"], v["h2_issue_sha256"]);
    assert!(!d.paired());
    assert_eq!(d.get("result"), v);
}
#[test]
fn withdrawal_or_different_clocks_hold_without_predictions() {
    for (field, val, want) in [
        (
            "common_gain_zero_qualified",
            json!(false),
            "hold_uncertified_paired_transfer",
        ),
        (
            "joint_residual_box_qualified",
            json!(false),
            "hold_uncertified_paired_transfer",
        ),
        (
            "repeat_voltage_grid_qualified",
            json!(false),
            "hold_uncertified_paired_transfer",
        ),
        ("registered_tick", json!(4), "hold_ineligible_paired_clock"),
        ("pair_issue_tick", json!(10), "hold_ineligible_paired_clock"),
        ("pair_issue_tick", json!(6), "hold_ineligible_paired_clock"),
    ] {
        let (_, r) = after(|p, _| {
            for a in p {
                a["paired_area_contract"]["policy"][field] = val.clone()
            }
        });
        let r = r.unwrap();
        assert_eq!(r["status"], want);
        assert!(r["shared_bounds_cf"].is_null() && r["joint_witnesses"].is_null());
    }
    for (key, value) in [
        ("valid_through_tick", json!(18)),
        ("terminal_voltage_qualified", json!(false)),
        ("measured_tick", json!(7)),
    ] {
        let (_, j) = after(|_, r| r[key] = value);
        assert!(j.unwrap()["shared_bounds_cf"].is_null());
    }
    let (_, j) = after(|p, _| p[0]["valid_through_tick"] = json!(16));
    assert_eq!(j.unwrap()["status"], "hold_ineligible_paired_clock");
    let (_, j) = after(|p, _| p[1]["sweep_start_tick"] = json!(13));
    assert_eq!(j.unwrap()["status"], "hold_ineligible_paired_clock");
    let (_, j) = after(|p, _| p[1]["support"][0][0] = json!([1, 2]));
    assert_eq!(j.unwrap()["status"], "hold_unequal_transfer_support");
}
#[test]
fn rejects_incorrect_grid_missing_edges_frozen_reference_arm_substitution_and_target() {
    for key in ["owner", "fixture_id", "protocol_id"] {
        assert!(!after(|p, _| p[1][key] = json!("different")).0);
    }
    assert!(!after(|p, _| p[1]["signal_unit"] = json!("A")).0);
    assert!(!after(|_, r| r["observed"] = json!([1, 1])).0);
    assert!(!after(|_, r| r["grid"][1]["bias_uv"] = json!(-250001)).0);
    assert!(
        !after(|p, r| {
            for v in p {
                v["grid"][3]["bias_uv"] = json!(999999);
            }
            r["grid"][3]["bias_uv"] = json!(999999);
        })
        .0
    );
    assert!(
        !after(|p, r| {
            for v in p {
                v["grid"][5]["bias_uv"] = json!(-999999);
            }
            r["grid"][5]["bias_uv"] = json!(-999999);
        })
        .0
    );
    assert!(!after(|p, _| p[1]["paired_area_contract"]["arm_index"] = json!(0)).0);
    assert!(
        !after(|p, _| p[0]["paired_area_contract"]["policy"]["history_ids"] = json!(["hi", "lo"]))
            .0
    );
    let (mut arms, r) = fixtures();
    bind(&mut arms, &r);
    arms[1]["rows"][0]["base"] = json!([99, 1]);
    let d = Dir::new();
    write_issue(&d, &arms, &r);
    assert!(!d.paired());
    assert!(!d.0.join("result").exists());
    let (mut arms, r) = fixtures();
    bind(&mut arms, &r);
    let d = Dir::new();
    write_issue(&d, &arms, &r);
    let mut bytes = fs::read(d.0.join("i2")).unwrap();
    bytes.push(b' ');
    d.put("i2", &bytes);
    assert!(!d.paired());
}
#[test]
fn predecessor_plan_without_pair_contract_holds_redistributed_support_vertices_ok() {
    let (mut arms, r) = fixtures();
    bind(&mut arms, &r);
    arms[0]
        .as_object_mut()
        .unwrap()
        .remove("paired_area_contract");
    let d = Dir::new();
    write_issue(&d, &arms, &r);
    assert!(d.paired());
    let v = d.get("result");
    assert_eq!(v["status"], "hold_missing_paired_preregistration");
    assert!(v["shared_bounds_cf"].is_null());
    let (_, j) = after(|p, _| {
        p[1]["support"].as_array_mut().unwrap().reverse();
        p[1]["support"]
            .as_array_mut()
            .unwrap()
            .push(json!([[2, 1], [0, 1]]));
    });
    assert_eq!(j.unwrap()["status"], "predicted");
}
