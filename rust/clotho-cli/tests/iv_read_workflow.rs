use serde_json::{json, Value};
use std::{fs, path::Path, process::{Command, Output}, sync::atomic::{AtomicUsize, Ordering}};

static COUNTER: AtomicUsize = AtomicUsize::new(0);
fn test_dir() -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("clotho_reads_{}_{}",std::process::id(),COUNTER.fetch_add(1,Ordering::Relaxed)));
    fs::create_dir(&p).unwrap();
    p
}
fn put(p:&Path, file:&str, v:&Value) { fs::write(p.join(file),serde_json::to_vec(v).unwrap()).unwrap(); }
fn get(p:&Path, file:&str)->Value { serde_json::from_slice(&fs::read(p.join(file)).unwrap()).unwrap() }
fn cmd(p:&Path, args:&[&str]) -> Output { Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(p).args(args).output().unwrap() }
fn ok(p:&Path, args:&[&str]) {
    let o=cmd(p,args); assert!(o.status.success(),"{}",String::from_utf8_lossy(&o.stderr));
}
fn fixed_fit(n:usize)->Value {
    let rows:Vec<_>=(0..n).map(|i|{
        let a = if i%2==0 {1e-6} else {-1e-6};
        json!({"group_id":format!("g{i}"),"device_id":format!("d{i}"),
            "predicted_a":[2e-6,4e-6,8e-6,16e-6,0.0],
            "observed_a":[2e-6+a,4e-6+a,8e-6+a,16e-6+a,1e-3]})
    }).collect();
    json!({"schema_version":"clotho.iv_read_fit.v1","design":{
        "model_id":"a".repeat(64),"voltage_v":[0.1,0.3],"scale_a":1e-6,"alpha":[1,10],
        "grid":[["pos_up",0.1],["pos_down",0.1],["pos_up",0.3],["pos_down",0.3],["neg_down",-0.1]],
        "residual_scales":[10.0,1.0,1.0,10.0,3.0,3.0]},"rows":rows})
}
fn query(fit:&Value, up:Option<f64>)->Value {
    json!({"schema_version":"clotho.iv_read_query.v1","model_id":fit["design"]["model_id"],
        "grid":fit["design"]["grid"],"rows":[{"device_id":"target","predicted_a":[up,4e-6,8e-6,16e-6,null]}]})
}
#[test]
fn detached_read_workflow_tightens_gap_on_common_mode() {
    let p=test_dir();let fit=fixed_fit(9);
    put(&p,"fit.json",&fit);put(&p,"query.json",&query(&fit,Some(2e-6)));
    ok(&p,&["fit-iv-read","--input","fit.json","--out","model.json"]);
    let model=get(&p,"model.json");
    assert_eq!(model["rank"],9);
    assert!(model.get("rows").is_none());
    fs::remove_file(p.join("fit.json")).unwrap();
    ok(&p,&["predict-iv-read","--artifact","model.json","--input","query.json","--out","pred.json"]);
    let pred=get(&p,"pred.json");let r=&pred["rows"][0];
    assert_eq!(r["status"],"FINITE");
    assert!((r["point"][0].as_f64().unwrap()-2.0).abs()<1e-12);
    assert!((r["point"][2].as_f64().unwrap()-0.4).abs()<1e-12);
    assert!(model["full"].as_f64().unwrap()>model["matched"].as_f64().unwrap());
    let w=|arm:&str,i:usize| r[arm]["upper"][i].as_f64().unwrap()-r[arm]["lower"][i].as_f64().unwrap();
    assert!((w("paired",0)-2.0).abs()<1e-12);
    assert!((w("physical",0)-4.0).abs()<1e-12);
    assert!((w("paired",1)-w("physical",1)).abs()<1e-12);
    put(&p,"score.json",&json!({"schema_version":"clotho.iv_read_score.v1","rows":[
        {"physical_group":"new","observed":r["point"],"paired":r["paired"],"cartesian":r["physical"]}]}));
    ok(&p,&["score-iv-read","--input","score.json","--out","scores.json"]);
    assert_eq!(get(&p,"scores.json")["common"]["paired_joint_covered_groups"],1);
    fs::remove_dir_all(p).unwrap();
}
#[test]
fn insufficient_groups_and_unrecorded_partner_hold_and_wrong_grid_fails() {
    let p=test_dir(); let fit=fixed_fit(8);
    put(&p,"f",&fit);
    ok(&p,&["fit-iv-read","--input","f","--out","m"]);
    let m=get(&p,"m");assert_eq!(m["rank"],9);assert!(m["paired"].is_null());
    put(&p,"q",&query(&fit,Some(2e-6)));
    ok(&p,&["predict-iv-read","--artifact","m","--input","q","--out","pr"]);
    assert_eq!(get(&p,"pr")["rows"][0]["status"],"HOLD_RANK");
    put(&p,"q",&query(&fit,None));
    ok(&p,&["predict-iv-read","--artifact","m","--input","q","--out","pr2"]);
    assert_eq!(get(&p,"pr2")["rows"][0]["status"],"HOLD_MISSING_READ_KNOT");
    let mut q=query(&fit,Some(2e-6));q["grid"][1][1]=json!(0.10000000000000002);
    put(&p,"q",&q);
    assert!(!cmd(&p,&["predict-iv-read","--artifact","m","--input","q","--out","no"]).status.success());
    q=query(&fit,Some(2e-6));q["rows"][0]["observed_a"]=json!([]);put(&p,"q",&q);
    assert!(!cmd(&p,&["predict-iv-read","--artifact","m","--input","q","--out","no"]).status.success());
    assert!(!p.join("no").exists());
    fs::remove_dir_all(p).unwrap();
}
