use serde_json::{json, Value};
use std::{fs, path::Path, process::{Command,Output}, sync::atomic::{AtomicUsize,Ordering}};
static COUNT:AtomicUsize=AtomicUsize::new(0);
fn dir()->std::path::PathBuf {
    let p=std::env::temp_dir().join(format!("clotho_read_points_{}_{}",std::process::id(),COUNT.fetch_add(1,Ordering::Relaxed)));
    fs::create_dir(&p).unwrap();p
}
fn put(p:&Path,n:&str,x:&Value){fs::write(p.join(n),serde_json::to_vec(x).unwrap()).unwrap();}
fn get(p:&Path,n:&str)->Value{serde_json::from_slice(&fs::read(p.join(n)).unwrap()).unwrap()}
fn call(p:&Path,c:&[&str])->Output{Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(p).args(c).output().unwrap()}
fn ok(p:&Path,c:&[&str]){let o=call(p,c);assert!(o.status.success(),"{}",String::from_utf8_lossy(&o.stderr));}
fn sample()->Value{
    json!({"schema_version":"clotho.iv_read_point_fit.v1","voltage_v":[0.1],"scale_ua":10.0,"lambda":0.1,
    "rows":[{"device_id":"a","group_id":"g1","feature":0.0,"currents_a":[9e-6,11e-6]},
            {"device_id":"b","group_id":"g2","feature":0.0,"currents_a":[99e-6,101e-6]}]})
}
fn query()->Value {json!({"schema_version":"clotho.iv_read_point_query.v1","voltage_v":[0.1],
    "rows":[{"device_id":"held","feature":7.0}]})}
#[test]
fn detached_shared_mode_uses_same_physical_branch_pair_for_gap_and_power(){
    let p=dir();
    put(&p,"fit",&sample());put(&p,"query",&query());
    ok(&p,&["fit-iv-read-point","--input","fit","--out","model"]);
    fs::remove_file(p.join("fit")).unwrap();
    let m=get(&p,"model");assert!(m.get("rows").is_none());
    ok(&p,&["predict-iv-read-point","--artifact","model","--input","query","--out","pred"]);
    let pred=get(&p,"pred");assert_eq!(pred["feature_support"],json!([0.,0.]));
    let r=&pred["rows"][0];assert_eq!(r["extrapolated"],true);
    let amps=r["paired_currents_ua"]["midgap"].as_array().unwrap();
    let ys=r["predictions"]["midgap"].as_array().unwrap();
    assert!((ys[0].as_f64().unwrap()-2.).abs()<1e-12);
    assert!((ys[1].as_f64().unwrap()-0.1*amps[0].as_f64().unwrap()).abs()<1e-12);
    assert!((ys[2].as_f64().unwrap()-0.1*amps[1].as_f64().unwrap()).abs()<1e-12);
    assert!((r["predictions"]["branches"][0].as_f64().unwrap()-2.863237).abs()<1e-6);
    put(&p,"score",&json!({"schema_version":"clotho.iv_read_point_score.v1",
        "rows":[{"device_id":"held","group_id":"held","observed":ys,"predictions":r["predictions"]}]}));
    ok(&p,&["score-iv-read-point","--input","score","--out","result"]);
    assert_eq!(get(&p,"result")["arms"]["midgap"]["mean_absolute_error"],json!([0.,0.,0.]));
    fs::remove_dir_all(p).unwrap();
}
#[test]
fn outside_grid_and_inference_labels_fail_closed(){
    let p=dir();let mut f=sample();
    f["rows"][1]["device_id"]=json!("a");put(&p,"fit",&f);
    assert!(!call(&p,&["fit-iv-read-point","--input","fit","--out","model"]).status.success());
    assert!(!p.join("model").exists());
    put(&p,"fit",&sample());
    ok(&p,&["fit-iv-read-point","--input","fit","--out","model"]);
    let mut q=query();
    q["rows"][0]["currents_a"]=json!([1e-6,2e-6]);put(&p,"query",&q);
    let cmd=["predict-iv-read-point","--artifact","model","--input","query","--out","pred"];
    assert!(!call(&p,&cmd).status.success());
    q=query();q["voltage_v"]=json!([0.10000000000000002]);put(&p,"query",&q);
    assert!(!call(&p,&cmd).status.success());
    assert!(!p.join("pred").exists());
    fs::remove_dir_all(p).unwrap();
}
