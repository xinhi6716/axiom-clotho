use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "clotho-registered-terminal-{}-{n}-{}",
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
fn save(d: &Path, name: &str, v: &Value) {
    fs::write(d.join(name), serde_json::to_vec(v).unwrap()).unwrap();
}
fn read(d: &Path, name: &str) -> Value {
    serde_json::from_slice(&fs::read(d.join(name)).unwrap()).unwrap()
}
fn run(d: &Path, cmd: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg(cmd)
        .args(args)
        .current_dir(d)
        .output()
        .unwrap()
}
fn ok(p: Output) {
    assert!(p.status.success(), "{p:?}");
}
fn plane() -> Value {
    json!({"cohort_id":"qualification","plane_id":"terminal","branch_id":"return","state_id":"prepared"})
}
fn query(conditioned: bool) -> Value {
    let h = |i: f64| i / 8.0 + i * i * i / 2.0;
    let sweep = |side: f64, y: [f64; 2], slope: [f64; 2]| json!({
        "side":side, "port_v":[1.0+h(y[0]),3.0+h(y[1])],
        "current_a":y,"slope_bounds":[slope]
    });
    let (x,y) = if conditioned {
        ([1.25,1.5],[1.75,1.5])
    } else {
        ([1.0,3.0],[1.75,0.0])
    };
    json!({
        "schema":"clotho.iv-registered-terminal-query.v1",
        "case_id":"withheld-terminal", "plane":plane(),
        "config":{
            "sweeps":[sweep(1.,[4.75,9.],[2.,3.]),sweep(2.,[2.,6.],[2.,2.]),sweep(3.,[1.,3.],[1.,1.])],
            "held_side":4.0,"prefix_port_v":[x[0]+h(y[0]),x[1]+h(y[1])],
            "prefix_current_a":y,"local_window":[1.,3.],"terminal_v":2.625,
            "r_ohm":0.125,"k_v_per_a3":0.5,"qualified_current_a":[0.,10.],
            "qualified":true,"local_domain_attested":true
        }
    })
}

fn predict(d: &Path, q: &Value, name: &str) -> Output {
    save(d, "query", q);
    run(d, "predict-iv-registered-terminal", &["--input","query","--out",name])
}

#[test]
fn preissues_a_disconnected_source_derived_range_and_then_two_isolated_points() {
    let t = Temp::new();
    let d = &t.0;
    ok(predict(d, &query(false), "baseline"));
    let base = read(d, "baseline");
    let parts = base["result"]["components"].as_array().unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["kind"], "interval");
    assert_eq!(parts[1]["kind"], "interval");
    assert_eq!(parts[0]["upper_a"], json!([0.5,0.5]));
    assert_eq!(parts[1]["lower_a"], json!([1.,1.]));
    let lo = parts[0]["lower_a"][0].as_f64().unwrap();
    let hi = parts[1]["upper_a"][1].as_f64().unwrap();
    assert!(0.14458 < lo && lo < 0.14459 && 1.24464 < hi && hi < 1.24465);
    ok(predict(d, &query(true), "issued"));
    let p = read(d, "issued");
    assert_eq!(p["result"]["status"],"static_support");
    let parts = p["result"]["components"].as_array().unwrap();
    assert_eq!(parts.len(),2);
    for (part,i) in parts.iter().zip([0.5,1.0]) {
        assert_eq!(part["kind"],"point");
        assert_eq!(part["lower_a"],json!([i,i]));
        assert_eq!(part["upper_a"],json!([i,i]));
    }
    let raw = fs::read(d.join("issued")).unwrap();
    assert!(!predict(d, &query(true), "issued").status.success());
    assert_eq!(fs::read(d.join("issued")).unwrap(), raw);
}

#[test]
fn issue_rejects_the_answer_and_extrapolated_exhaustiveness() {
    let t = Temp::new();
    let d = &t.0;
    let mut q = query(true);
    q["config"]["held_current_a"] = json!(0.5);
    assert!(!predict(d, &q, "labels").status.success() && !d.join("labels").exists());
    q["config"].as_object_mut().unwrap().remove("held_current_a");
    q["config"]["sweeps"][0]["slope_bounds"][0] = json!(null);
    ok(predict(d, &q, "gap"));
    assert_eq!(read(d, "gap")["result"]["status"],"hold");
    let mut q = query(true);
    q["config"]["local_domain_attested"] = json!(false);
    ok(predict(d, &q, "hold"));
    assert_eq!(read(d, "hold")["result"]["status"],"hold");
    q["config"]["local_domain_attested"] = json!(true);
    q["config"]["terminal_v"] = json!(100.);
    ok(predict(d, &q, "empty"));
    assert_eq!(read(d, "empty")["result"]["status"],"no_static_solution");
}

fn sha(raw: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(raw))
}

fn observe(d: &Path, prediction: &str, current: [f64; 2]) -> Value {
    json!({
        "schema": "clotho.iv-registered-terminal-observed.v1",
        "case_id":"withheld-terminal", "plane":plane(),
        "prediction_sha256":sha(&fs::read(d.join(prediction)).unwrap()),
        "qualified":true,"observation":{"terminal_v":2.625,"current_a":current}
    })
}

fn score(d: &Path, prediction: &str, h: &Value, name: &str) -> Output {
    save(d, "held", h);
    run(d,"score-iv-registered-terminal",&["--prediction",prediction,"--input","held","--out",name])
}

#[test]
fn delayed_scores_distinguish_prefix_information_and_the_disconnected_gap() {
    let t = Temp::new();
    let d = &t.0;
    ok(predict(d, &query(false), "baseline"));
    ok(predict(d, &query(true), "issued"));
    for (p, c, n, rel) in [
        ("baseline",[0.25,0.25],"before","intersects_static_support"),
        ("issued",[0.25,0.25],"after","disjoint"),
        ("baseline",[0.6875,0.8125],"baseline_gap","disjoint"),
        ("issued",[0.6875,0.8125],"conditioned_gap","disjoint"),
        ("issued",[0.5,0.5],"root1","intersects_static_support"),
        ("issued",[1.,1.],"root2","intersects_static_support"),
        ("issued",[-0.125,0.5],"outside_aperture","no_prediction"),
    ] {
        ok(score(d,p,&observe(d,p,c),n));
        assert_eq!(read(d,n)["score"]["relation"], rel);
    }
    let p = read(d,"baseline");
    let bounds = p["result"]["components"][0]["lower_a"].as_array().unwrap();
    let lo = bounds[0].as_f64().unwrap();
    let hi = bounds[1].as_f64().unwrap();
    assert_eq!(lo.to_bits()+1,hi.to_bits());
    for (name,c,rel) in [
        ("below_algebraic",[lo,lo],"disjoint"),
        ("touch_algebraic",[lo,hi],"intersects_static_support")
    ] {
        ok(score(d,"baseline",&observe(d,"baseline",c),name));
        assert_eq!(read(d,name)["score"]["relation"], rel);
    }
}

#[test]
fn replay_binds_exact_issuer_bytes_voltage_identity_and_qualification() {
    let t = Temp::new();
    let d = &t.0;
    ok(predict(d, &query(true), "issued"));
    let mut h = observe(d,"issued",[0.5,0.5]);
    h["qualified"] = json!(false);
    ok(score(d,"issued",&h,"unqualified"));
    assert_eq!(read(d,"unqualified")["score"]["relation"], "no_prediction");
    h["observation"]["terminal_v"] = json!(f64::from_bits(2.625_f64.to_bits()+1));
    assert!(!score(d,"issued",&h,"wrong_voltage").status.success()&&!d.join("wrong_voltage").exists());
    h["observation"]["terminal_v"] = json!(2.625);
    h["plane"]["state_id"] = json!("wrong");
    assert!(!score(d,"issued",&h,"wrong_state").status.success()&&!d.join("wrong_state").exists());
    let mut p = read(d,"issued");
    p["result"]["components"] = json!([]);
    save(d,"issued",&p);
    let h = observe(d,"issued",[0.5,0.5]);
    assert!(!score(d,"issued",&h,"forged").status.success()&&!d.join("forged").exists());
}
