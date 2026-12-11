use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};
const Q: &[u8] = include_bytes!("../../../examples/iv-clock-fiber-curve/plan.json");
const PRED: &str = "predict-iv-clock-fiber-curve";
struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Dir {
    fn new() -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-clock-fi-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn p(&self, n: &str) -> PathBuf {
        self.0.join(n)
    }
    fn put(&self, n: &str, v: Value) {
        fs::write(self.p(n), serde_json::to_vec(&v).unwrap()).unwrap();
    }
    fn get(&self, n: &str) -> Value {
        serde_json::from_slice(&fs::read(self.p(n)).unwrap()).unwrap()
    }
    fn hash(&self, n: &str) -> String {
        format!("{:x}", Sha256::digest(fs::read(self.p(n)).unwrap()))
    }
    fn call(&self, cmd: &str, extra: &[(&str, &str)], out: &str) -> bool {
        let mut x = Command::new(env!("CARGO_BIN_EXE_clotho"));
        x.arg(cmd);
        let inputs: &[(&str, &str)] = if cmd == "plan-iv-continuous-clock-probe" {
            &[("--input", "p")]
        } else {
            &[
                ("--plan", "p"),
                ("--design", "d"),
                ("--input", "r"),
                ("--receipt", "t"),
            ]
        };
        for (a, b) in inputs.iter().chain(extra) {
            x.arg(a).arg(self.p(b));
        }
        x.arg("--out")
            .arg(self.p(out))
            .output()
            .unwrap()
            .status
            .success()
    }
    fn setup() -> Self {
        let d = Self::new();
        fs::write(d.p("p"), Q).unwrap();
        assert!(d.call("plan-iv-continuous-clock-probe", &[], "d"));
        assert_eq!(d.get("d")["result"]["selected_probe_id"], "separating");
        d.put("r",json!({"schema":"clotho.iv-clock-fiber-read.v1","design_sha256":d.hash("d"),"owner_id":"dev1","sweep_id":"future","path_id":"matched-line","clock_id":"bench-clock","probe_id":"separating","capture_tick":26,"reported_lag_ticks":[10,1],"captures":1,"unconditional_capture_qualified":true}));
        d.receipt();
        d
    }
    fn receipt(&self) {
        self.put("t",json!({"schema":"clotho.iv-clock-fiber-receipt.v1","plan_sha256":self.hash("p"),"design_sha256":self.hash("d"),"readout_sha256":self.hash("r"),"owner_id":"dev1","sweep_id":"future","design_recorded_tick":1,"readout_recorded_tick":28,"independent_design_and_readout_registration_qualified":true}));
    }
}
#[test]
fn prior_lag_filters_joint_shape_not_a_cartesian_forecast() {
    let d = Dir::setup();
    assert!(d.call(PRED, &[], "f"));
    let z = d.get("f");
    assert_eq!(z["status"], "issued");
    let m = z["result"]["modes"].as_array().unwrap();
    assert_eq!(m.len(), 3);
    let a = &m[0];
    assert_eq!(a["generators"].as_array().unwrap().len(), 2);
    assert_eq!(a["generators"][0]["source_indices"], json!([0, 1]));
    assert_ne!(
        a["knot_extrema"][0]["lower_generator"],
        a["knot_extrema"][1]["lower_generator"]
    );
    assert_eq!(m[1]["generators"].as_array().unwrap().len(), 1);
    assert!(m[2]["knot_extrema"].is_null());
    assert_eq!(m[2]["generators"], json!([]));
    let bytes = fs::read(d.p("f")).unwrap();
    assert!(!d.call(PRED, &[], "f"));
    assert_eq!(bytes, fs::read(d.p("f")).unwrap());
    let mut r = d.get("r");
    r["reported_lag_ticks"] = json!([99, 1]);
    d.put("r", r);
    assert!(!d.call(PRED, &[], "stale"));
    assert!(!d.p("stale").exists());
    d.receipt();
    assert!(d.call(PRED, &[], "empty"));
    assert_eq!(
        d.get("empty")["status"],
        "hold_report_outside_all_clock_modes"
    );
}
#[test]
fn stale_or_selected_clock_cannot_seal_a_forecast() {
    let d = Dir::setup();
    for (key, value, name) in [
        ("captures", json!(2), "repeat"),
        ("unconditional_capture_qualified", json!(false), "selected"),
        ("probe_id", json!("other"), "other"),
        ("reported_lag_ticks", Value::Null, "missing"),
    ] {
        let src = d.get("r");
        let mut v = src.clone();
        v[key] = value;
        d.put("r", v);
        d.receipt();
        assert!(d.call(PRED, &[], name));
        assert!(d.get(name)["result"].is_null());
        d.put("r", src);
    }
    d.receipt();
    for (key, value, name) in [
        ("design_recorded_tick", json!(26), "late-init"),
        ("readout_recorded_tick", json!(35), "late-read"),
        ("owner_id", json!("wrong"), "owner"),
    ] {
        let src = d.get("t");
        let mut v = src.clone();
        v[key] = value;
        d.put("t", v);
        assert!(d.call(PRED, &[], name));
        assert!(d.get(name)["result"].is_null());
        d.put("t", src);
    }
    let mut r = d.get("r");
    r["held_curve_a"] = json!([[1, 1]]);
    d.put("r", r);
    d.receipt();
    assert!(!d.call(PRED, &[], "leak"));
    assert!(!Path::new(&d.p("leak")).exists());
}
