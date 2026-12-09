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
            "clotho-four-read-terminal-{}-{n}-{}",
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
const V: f64 = 54397.0 / 512.0;

fn terminal(x: f64, i: f64) -> f64 {
    x + i / 8.0 + i * i * i / 64.0
}

fn query() -> Value {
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
fn predict(d: &Path, q: &Value, name: &str) -> Output {
    save(d,"query",q);
    run(d,"predict-iv-four-read-terminal",&["--input","query","--out",name])
}
fn pair_query(q: &Value, rem: usize) -> Value {
    let mut q=q.clone();
    q["schema"]=json!("clotho.iv-registered-terminal-query.v1");
    for field in ["prefix_port_v","prefix_current_a"] {
        q["config"][field].as_array_mut().unwrap().remove(rem);
    }
    q
}
fn predict_pair(d: &Path, q: &Value, name: &str) -> Output {
    save(d,"pair_query",q);
    run(d,"predict-iv-registered-terminal",&["--input","pair_query","--out",name])
}

#[test]
fn preissue_uses_one_common_path_for_three_prefixes_and_is_order_invariant() {
    let t=Temp::new();
    let d=&t.0;
    let mut q=query();
    ok(predict(d,&q,"issued"));
    let result=read(d,"issued")["result"].clone();
    assert_eq!(result["status"],"static_support");
    let components=result["components"].as_array().unwrap();
    assert_eq!(components.len(),1);
    assert_eq!(components[0]["kind"],"interval");
    let lo=components[0]["lower_a"][0].as_f64().unwrap();
    let hi=components[0]["upper_a"][1].as_f64().unwrap();
    assert!(18.46050 < lo && lo < 18.46051);
    assert!(18.48857 < hi && hi < 18.48858);
    for j in 0..3 {
        let name=format!("pair{j}");
        ok(predict_pair(d,&pair_query(&q,j),&name));
        let p=read(d,&name);
        assert_eq!(p["result"]["status"],"static_support");
        assert!(p["result"]["components"][0]["upper_a"][1].as_f64().unwrap()>=18.5);
    }
    for field in ["prefix_port_v","prefix_current_a"] {
        q["config"][field].as_array_mut().unwrap().reverse();
    }
    ok(predict(d,&q,"reversed"));
    assert_eq!(read(d,"reversed")["result"]["components"],result["components"]);
}

#[test]
fn preissue_rejects_held_labels_and_does_not_exclude_unqualified_paths() {
    let t=Temp::new();
    let d=&t.0;
    let mut q=query();
    q["config"]["held_current_a"]=json!(18.5);
    assert!(!predict(d,&q,"labels").status.success()&&!d.join("labels").exists());
    q["config"].as_object_mut().unwrap().remove("held_current_a");
    let mut denied=q.clone();
    denied["config"]["sweeps"][0]["slope_bounds"][0]=json!(null);
    ok(predict(d,&denied,"gap"));
    assert_eq!(read(d,"gap")["result"]["status"],"hold");
    q["config"]["local_domain_attested"]=json!(false);
    ok(predict(d,&q,"hold"));
    assert_eq!(read(d,"hold")["result"]["status"],"hold");
    q["config"]["local_domain_attested"]=json!(true);
    q["config"]["terminal_v"]=json!(10000.);
    ok(predict(d,&q,"empty"));
    assert_eq!(read(d,"empty")["result"]["status"],"no_static_solution");
    let a=fs::read(d.join("empty")).unwrap();
    assert!(!predict(d,&q,"empty").status.success());
    assert_eq!(fs::read(d.join("empty")).unwrap(),a);
}

fn digest(raw:&[u8])->String {
    use sha2::{Digest,Sha256};
    format!("{:x}",Sha256::digest(raw))
}
fn held(d:&Path, i:[f64;2])->Value {
    json!({
        "schema":"clotho.iv-four-read-terminal-observed.v1",
        "case_id":"common-path-fourth","plane":plane(),
        "prediction_sha256":digest(&fs::read(d.join("issued")).unwrap()),
        "qualified":true,"observation":{"terminal_v":V,"current_a":i}
    })
}
fn score(d:&Path,h:&Value,name:&str)->Output {
    save(d,"held",h);
    run(d,"score-iv-four-read-terminal",&["--prediction","issued","--input","held","--out",name])
}

#[test]
fn delayed_fourth_rejects_pairwise_only_observation_and_exact_algebraic_edge() {
    let t=Temp::new();
    let d=&t.0;
    ok(predict(d,&query(),"issued"));
    for (name,band,expected) in [
        ("pairwise_only",[18.5,18.5],"disjoint"),
        ("common",[18.46875,18.46875],"intersects_static_support"),
        ("outside_aperture",[18.,31.],"no_prediction"),
    ] {
        ok(score(d,&held(d,band),name));
        assert_eq!(read(d,name)["score"]["relation"],expected);
    }
    let p=read(d,"issued");
    let edge=&p["result"]["components"][0]["upper_a"];
    let hi=edge[1].as_f64().unwrap();
    let lo=edge[0].as_f64().unwrap();
    assert_eq!(lo.to_bits()+1,hi.to_bits());
    ok(score(d,&held(d,[hi,hi]),"above_algebraic"));
    assert_eq!(read(d,"above_algebraic")["score"]["relation"],"disjoint");
    ok(score(d,&held(d,[lo,hi]),"straddles_algebraic"));
    assert_eq!(read(d,"straddles_algebraic")["score"]["relation"],"intersects_static_support");
}

#[test]
fn delayed_fourth_binds_plane_terminal_voltage_and_canonical_receipt() {
    let t=Temp::new();
    let d=&t.0;
    ok(predict(d,&query(),"issued"));
    let mut h=held(d,[18.46875,18.46875]);
    h["qualified"]=json!(false);
    ok(score(d,&h,"unqualified"));
    assert_eq!(read(d,"unqualified")["score"]["relation"],"no_prediction");
    h["observation"]["terminal_v"]=json!(f64::from_bits(V.to_bits()+1));
    assert!(!score(d,&h,"wrong_v").status.success()&&!d.join("wrong_v").exists());
    h["observation"]["terminal_v"]=json!(V);
    h["plane"]["state_id"]=json!("wrong");
    assert!(!score(d,&h,"wrong_state").status.success()&&!d.join("wrong_state").exists());
    let mut forged=read(d,"issued");
    forged["result"]["components"]=json!([]);
    save(d,"issued",&forged);
    let h=held(d,[18.46875,18.46875]);
    assert!(!score(d,&h,"forged").status.success()&&!d.join("forged").exists());
}
