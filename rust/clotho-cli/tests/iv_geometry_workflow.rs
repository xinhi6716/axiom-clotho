use serde_json::{json, Value};
use std::{fs, path::Path, process::{Command,Output}, sync::atomic::{AtomicUsize,Ordering}};
static COUNT:AtomicUsize=AtomicUsize::new(0);
fn dir()->std::path::PathBuf {
    let p=std::env::temp_dir().join(format!("clotho_geom_{}_{}",std::process::id(),COUNT.fetch_add(1,Ordering::Relaxed)));
    fs::create_dir(&p).unwrap();p
}
fn put(p:&Path,n:&str,x:&Value){fs::write(p.join(n),serde_json::to_vec(x).unwrap()).unwrap();}
fn get(p:&Path,n:&str)->Value{serde_json::from_slice(&fs::read(p.join(n)).unwrap()).unwrap()}
fn call(p:&Path,c:&[&str])->Output{Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(p).args(c).output().unwrap()}
fn ok(p:&Path,c:&[&str]){let o=call(p,c);assert!(o.status.success(),"{}",String::from_utf8_lossy(&o.stderr));}
fn fit()->Value {
    json!({"schema_version":"clotho.iv_geometry_fit.v1","reference_um":50.0,"floor_a":1e-7,
        "grid":[["pos_up",0.1],["neg_up",-0.1],["pos_down",0.1]],
        "rows":[{"device_id":"a","group_id":"d25","diameter_um":25.0,"current_a":[2e-6,-4e-6,1e-9]},
                {"device_id":"b","group_id":"d50","diameter_um":50.0,"current_a":[4e-6,-16e-6,-2e-9]}]})
}
fn query(f:&Value)->Value {
    json!({"schema_version":"clotho.iv_geometry_query.v1","grid":f["grid"],
        "rows":[{"device_id":"held","diameter_um":100.0}]})
}
#[test]
fn signed_geometry_detached_mixed_exponent_and_fallback() {
    let p=dir(); let f=fit();
    put(&p,"fit",&f); put(&p,"q",&query(&f));
    ok(&p,&["fit-iv-geometry","--input","fit","--out","m"]);
    fs::remove_file(p.join("fit")).unwrap();
    let m=get(&p,"m"); assert!(m.get("rows").is_none());
    assert!(m["learned_exponents"][2].is_null());
    ok(&p,&["predict-iv-geometry","--artifact","m","--input","q","--out","pred"]);
    let x=get(&p,"pred"); let row=&x["rows"][0];
    assert_eq!(row["outside_diameter_support"],true);
    assert_eq!(x["learned_p0_fallback_indices"],json!([2]));
    let t=&row["predictions"]["learned_fallback"];
    for (i,v) in [8e-6,-64e-6,-2e-9].into_iter().enumerate(){
        assert!((t[i].as_f64().unwrap()-v).abs()<1e-18);
    }
    put(&p,"scores",&json!({"schema_version":"clotho.iv_geometry_score.v1","scale_a":1e-6,
        "rows":[{"device_id":"held","group_id":"diam100","observed_a":t,"predictions":row["predictions"]}]}));
    ok(&p,&["score-iv-geometry","--input","scores","--out","result"]);
    assert_eq!(get(&p,"result")["arms"]["learned_fallback"]["asinh_mae"],0.);
    fs::remove_dir_all(p).unwrap();
}
#[test]
fn one_anchor_does_not_identify_exponent_or_admit_grid_mismatch(){
    let p=dir(); let mut f=fit();
    f["rows"].as_array_mut().unwrap().pop();
    put(&p,"f",&f);
    ok(&p,&["fit-iv-geometry","--input","f","--out","m"]);
    let mut q=query(&f);put(&p,"q",&q);
    ok(&p,&["predict-iv-geometry","--artifact","m","--input","q","--out","pred"]);
    let x=get(&p,"pred");
    assert_eq!(x["learned_p0_fallback_indices"],json!([0,1,2]));
    let a=&x["rows"][0]["predictions"]; assert_eq!(a["p0"],a["learned_fallback"]);
    q["grid"][0][1]=json!(0.10000000000000002);put(&p,"q",&q);
    assert!(!call(&p,&["predict-iv-geometry","--artifact","m","--input","q","--out","no"]).status.success());
    q=query(&f);q["rows"][0]["current_a"]=json!([0.,0.,0.]);put(&p,"q",&q);
    assert!(!call(&p,&["predict-iv-geometry","--artifact","m","--input","q","--out","no"]).status.success());
    assert!(!p.join("no").exists());
    fs::remove_dir_all(p).unwrap();
}
