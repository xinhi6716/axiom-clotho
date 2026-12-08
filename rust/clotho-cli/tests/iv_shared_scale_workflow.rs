use serde_json::{json,Value};
use std::{fs,path::Path,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static COUNT:AtomicUsize=AtomicUsize::new(0);
fn dir()->std::path::PathBuf{
    let p=std::env::temp_dir().join(format!("clotho_scale_{}_{}",std::process::id(),COUNT.fetch_add(1,Ordering::Relaxed)));
    fs::create_dir(&p).unwrap();p
}
fn put(p:&Path,n:&str,x:&Value){fs::write(p.join(n),serde_json::to_vec(x).unwrap()).unwrap();}
fn get(p:&Path,n:&str)->Value{serde_json::from_slice(&fs::read(p.join(n)).unwrap()).unwrap()}
fn call(p:&Path,c:&[&str])->Output{Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(p).args(c).output().unwrap()}
fn ok(p:&Path,c:&[&str]){let o=call(p,c);assert!(o.status.success(),"{}",String::from_utf8_lossy(&o.stderr));}
fn row(id:&str)->Value {
    json!({"device_id":id,"factor":[1.0,3.0],"threshold_a":[10.0,10.0],
        "currents_a":[[4.0,6.0,5.0],[4.0,6.0,5.0]]})
}
#[test]
fn shared_support_detects_joint_and_per_knot_impossibilities(){
    let p=dir(); let q=json!({"schema_version":"clotho.iv_shared_scale_query.v1","rows":[row("a")]});
    put(&p,"q",&q);
    ok(&p,&["compare-iv-shared-scale","--input","q","--out","pred"]);
    let x=get(&p,"pred");
    assert_eq!(x["rows"][0]["joint"],json!([[null,null],[1,1],[0,0]]));
    assert_eq!(x["rows"][0]["pair_counts"],json!([3,9,16]));
    let one=json!({"schema_version":"clotho.iv_shared_scale_score.v1","rows":[
        {"query":row("a"),"group_id":"g","observed":[1,null]},
        {"query":row("b"),"group_id":"g","observed":[1,1]},
        {"query":row("c"),"group_id":"h","observed":[2,2]}]});
    put(&p,"s",&one);ok(&p,&["score-iv-shared-scale","--input","s","--out","metrics"]);
    let m=get(&p,"metrics");
    assert_eq!(m["joint_covered_rows"],1);assert_eq!(m["marginal_covered_rows"],2);
    assert_eq!(m["independent_covered_rows"],3);
    assert_eq!(m["group_macro_coverage_rate"],json!([0.25,0.5,1.0]));
    fs::remove_dir_all(p).unwrap();
}
#[test]
fn exact_endpoint_and_malformed_inputs(){
    let p=dir();
    let mut q=json!({"schema_version":"clotho.iv_shared_scale_query.v1","rows":[row("a")]});
    q["rows"][0]["factor"]=json!([1.0,2.5]);
    put(&p,"q",&q);ok(&p,&["compare-iv-shared-scale","--input","q","--out","pred"]);
    let x=get(&p,"pred");
    assert_eq!(x["rows"][0]["joint"][2],json!([0,0]));
    assert_eq!(x["rows"][0]["cells"][0][2]["upper_closed"],true);
    assert_eq!(x["rows"][0]["cells"][0][1]["upper_closed"],false);
    q["rows"][0]["currents_a"][0][0]=Value::Null;
    put(&p,"q",&q);
    assert!(!call(&p,&["compare-iv-shared-scale","--input","q","--out","no"]).status.success());
    assert!(!p.join("no").exists());
    fs::remove_dir_all(p).unwrap();
}
