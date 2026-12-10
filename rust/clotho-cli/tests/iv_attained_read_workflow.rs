use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};
const PLAN: &str = include_str!("../../../examples/attained-read-conditioning/synthetic-plan.json");
const READ: &str = include_str!("../../../examples/attained-read-conditioning/synthetic-read.json");
const SEAL: &str = include_str!("../../../examples/attained-read-conditioning/synthetic-seal.json");
const RECEIPT: &str =
    include_str!("../../../examples/attained-read-conditioning/synthetic-receipt.json");
static N: AtomicU64 = AtomicU64::new(0);
struct T(PathBuf);
impl Drop for T {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl T {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "clotho-attained-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        for (f, s) in [("p", PLAN), ("s", SEAL), ("r", READ), ("v", RECEIPT)] {
            fs::write(path.join(f), s).unwrap();
        }
        Self(path)
    }
    fn get(&self, k: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(k)).unwrap()).unwrap()
    }
    fn put(&self, k: &str, v: &Value) {
        fs::write(self.0.join(k), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn update(&self, k: &str, edit: impl FnOnce(&mut Value)) {
        let mut v = self.get(k);
        edit(&mut v);
        self.put(k, &v);
    }
    fn bind(&self) {
        let hash =
            |name: &str| format!("{:x}", Sha256::digest(fs::read(self.0.join(name)).unwrap()));
        self.update("s", |s| s["plan_sha256"] = json!(hash("p")));
        self.update("v", |v| {
            v["plan_sha256"] = json!(hash("p"));
            v["read_sha256"] = json!(hash("r"));
        });
    }
    fn run(&self, out: &str, with_read: bool) -> bool {
        let mut c = Command::new(env!("CARGO_BIN_EXE_clotho"));
        c.arg("condition-iv-attained-read")
            .arg("--plan")
            .arg(self.0.join("p"))
            .arg("--seal")
            .arg(self.0.join("s"));
        if with_read {
            c.arg("--input")
                .arg(self.0.join("r"))
                .arg("--receipt")
                .arg(self.0.join("v"));
        }
        c.arg("--out")
            .arg(self.0.join(out))
            .output()
            .unwrap()
            .status
            .success()
    }
}
fn q(n: i64, d: i64) -> Value {
    let (mut a, mut b) = (n.unsigned_abs(), d as u64);
    let mut v = Vec::new();
    while b != 0 {
        v.push(format!("{:b}", a / b));
        let r = a % b;
        a = b;
        b = r;
    }
    json!([n < 0, v])
}
#[test]
fn actual_report_contracts_and_supplies_two_world_completions() {
    let t = T::new();
    assert!(t.run("o", true));
    let z = t.get("o");
    assert_eq!(z["status"], "conditioned");
    assert_eq!(z["prior_support_cf"], json!([q(1, 1), q(2, 1)]));
    assert_eq!(z["target_support_cf"], json!([q(1, 1), q(23, 20)]));
    assert_eq!(z["width_reduction_cf"], q(17, 20));
    let w = &z["witnesses"][1];
    assert_eq!(w["gain_cf"], q(23, 20));
    assert_eq!(w["offset_cf"], q(0, 1));
    assert_eq!(w["probe"]["true_cf"], q(23, 10));
    assert_eq!(w["probe"]["error_cf"], q(-1, 10));
    assert_eq!(w["knots"][1]["device_cf"], q(23, 20));
    assert!(!t.run("o", true));
    assert_eq!(z, t.get("o"));
    t.update("r", |r| r["voltage"] = json!([9, 9]));
    t.bind();
    assert!(t.run("eq", true));
    assert_eq!(t.get("eq")["target_support_cf"], z["target_support_cf"]);
}
#[test]
fn incompatible_report_vs_incompatible_prior_vs_no_acquisition() {
    let t = T::new();
    assert!(t.run("none", false));
    assert_eq!(t.get("none")["status"], "hold_missing_read");
    t.update("r", |r| r["reported"] = json!([10, 1]));
    t.bind();
    assert!(t.run("bad", true));
    let z = t.get("bad");
    assert_eq!(z["status"], "read_incompatible");
    assert!(z["target_support_cf"].is_null());
    assert!(!z["prior_support_cf"].is_null());
    t.update("p",|p|p["calibration"]=json!([{"id":"cal","voltage":[-1,1],"acquired_tick":-2,"received_tick":-1,"device":[[9,1],[10,1]],"reference":[[0,1],[0,1]],"latent":[[0,1],[0,1]]}]));
    t.bind();
    assert!(t.run("prior", true));
    let v = t.get("prior");
    assert_eq!(v["status"], "prior_incompatible");
    assert!(v["prior_support_cf"].is_null());
}
#[test]
fn binding_actual_identity_deadlines_and_collision_fail_closed() {
    let t = T::new();
    t.update("r", |r| r["reported"] = json!([9, 4]));
    assert!(!t.run("tamper", true));
    assert!(!Path::new(&t.0.join("tamper")).exists());
    t.bind();
    t.update("v", |r| r["tick"] = json!(8));
    assert!(t.run("late", true));
    assert_eq!(t.get("late")["status"], "hold_read_timing");
    t.update("v", |r| r["tick"] = json!(6));
    t.update("r", |r| r["chain_id"] = json!("other"));
    t.bind();
    assert!(t.run("wrong", true));
    assert_eq!(t.get("wrong")["status"], "hold_read_identity");
    t.update("r", |r| r["chain_id"] = json!("route-a"));
    t.update("p", |p| p["targets"][0]["voltage"] = json!([2, 2]));
    t.bind();
    assert!(!t.run("dup", true));
    assert!(!t.0.join("dup").exists());
}
#[test]
fn zero_width_segment_and_signed_local_box_support() {
    let t = T::new();
    t.update("p", |p| {
        p["offset"] = json!([[0, 1], [0, 1]]);
        p["probe"]["error"] = json!([[1, 4], [1, 4]]);
        p["targets"][0]["reference"] = json!([[-3, 1], [-1, 1]]);
        p["targets"][0]["latent"] = json!([[1, 2], [2, 1]]);
    });
    t.update("r", |r| r["reported"] = json!([13, 4]));
    t.bind();
    assert!(t.run("point", true));
    let z = t.get("point");
    assert_eq!(z["status"], "conditioned");
    // g=3/2; signed target = g -(g*[-3,-1]+[1/2,2]).
    assert_eq!(z["target_support_cf"], json!([q(1, 1), q(11, 2)]));
    for w in z["witnesses"].as_array().unwrap() {
        assert_eq!(w["gain_cf"], q(3, 2));
        assert_eq!(w["probe"]["error_cf"], q(1, 4));
    }
}
