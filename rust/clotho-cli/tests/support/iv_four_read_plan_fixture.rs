use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);
pub struct Temp(pub PathBuf);
impl Temp {
    pub fn new() -> Self {
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "clotho-four-read-plan-{}-{n}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
pub fn save(d: &Path, name: &str, v: &Value) {
    fs::write(d.join(name), serde_json::to_vec(v).unwrap()).unwrap();
}
pub fn read(d: &Path, name: &str) -> Value {
    serde_json::from_slice(&fs::read(d.join(name)).unwrap()).unwrap()
}
pub fn run(d: &Path, cmd: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg(cmd)
        .args(args)
        .current_dir(d)
        .output()
        .unwrap()
}
pub fn ok(p: Output) {
    assert!(p.status.success(), "{p:?}");
}
pub fn plane() -> Value {
    json!({"cohort_id":"qualification","plane_id":"terminal","branch_id":"return","state_id":"prepared"})
}
pub const V: f64 = 54397.0 / 512.0;

fn terminal(x: f64, i: f64) -> f64 {
    x + i / 8.0 + i * i * i / 64.0
}

pub fn query() -> Value {
    let sweep = |side: f64, i: [f64;2], slope: [f64;2]| json!({
        "side":side,"port_v":[terminal(1.,i[0]),terminal(6.,i[1])],
        "current_a":i,"slope_bounds":[slope]
    });
    json!({
        "schema":"clotho.iv-four-read-terminal-query.v1",
        "case_id":"common-path-fourth","plane":plane(),
        "config":{
            "sweeps":[sweep(1.,[1.,9.],[1.,4.]), sweep(2.,[10.,16.],[1.,2.]), sweep(3.,[10.,20.],[2.,2.])],
            "held_side":4.0,"prefix_port_v":[terminal(2.,3.5),terminal(3.,9.375),terminal(4.,12.625)],
            "prefix_current_a":[3.5,9.375,12.625],"local_window":[1.,6.],"terminal_v":V,
            "r_ohm":0.125,"k_v_per_a3":0.015625,"qualified_current_a":[0.,30.],
            "qualified":true,"local_domain_attested":true
        }
    })
}
pub fn plan_query() -> Value {
    let mut template = query();
    template["config"]["terminal_v"] = json!(0.0);
    json!({
        "schema": "clotho.iv-four-read-terminal-plan-query.v1",
        "template": template,
        "candidate_terminal_v": [V, 10000.0],
        "probe_current_a": [0.0, 18.46875, 18.5, 30.0],
    })
}
pub fn plan(d: &Path, q: &Value, out: &str) -> Output {
    save(d, "design", q);
    run(d, "plan-iv-four-read-terminal", &["--input","design","--out",out])
}
