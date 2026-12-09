use serde_json::{json, Value};
use std::{fs, path::{Path, PathBuf}, process::{Command, Output}, sync::atomic::{AtomicUsize, Ordering}};

static NEXT: AtomicUsize = AtomicUsize::new(0);
pub struct Temp(pub PathBuf);
impl Temp {
    pub fn new() -> Self {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("clotho-conditional-chord-{}-{t}-{n}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

pub fn save(d: &Path, name: &str, v: &Value) {
    fs::write(d.join(name), serde_json::to_vec(v).unwrap()).unwrap();
}
pub fn read(d: &Path, name: &str) -> Value {
    serde_json::from_slice(&fs::read(d.join(name)).unwrap()).unwrap()
}
pub fn run(d: &Path, cmd: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_clotho")).arg(cmd).args(args).current_dir(d).output().unwrap()
}
pub fn ok(p: Output) { assert!(p.status.success(), "{p:?}"); }
pub fn plane() -> Value {
    json!({"cohort_id":"synthetic","plane_id":"terminal","branch_id":"outward","state_id":"matched"})
}
pub fn query() -> Value {
    json!({
        "schema":"clotho.iv-conditional-chord-terminal-query.v1","case_id":"inner-kappa","plane":plane(),
        "config":{
            "anchors_iv":[[0.0,0.0],[2.0,12.0]],"prefix_iv":[0.5,2.625],"query_current_a":1.5,
            "source_side":2.0,"training_side":1.0,"r_prior_ohm":[0.5,0.5],"k_prior_v_per_a3":[0.0,0.125],
            "training_controls":[{"id":"training-side-only","copies":2,"side":1.0,"current_a":[0.5,0.5],"voltage_v":[0.0,1.0],"qualified":true}],
            "fixture_aperture_a":[0.0,3.0],"local_curvature_v_per_a2":[0.0,1.0],"orientation":"positive_local_derivative",
            "common_setup_qualified":true,"curvature_family_qualified":true,"panel_exhaustive_for_query":true
        }
    })
}
pub fn issue(d: &Path, q: &Value, out: &str) -> Output {
    save(d, "query", q);
    run(d, "predict-iv-conditional-chord-terminal", &["--input","query","--out",out])
}
