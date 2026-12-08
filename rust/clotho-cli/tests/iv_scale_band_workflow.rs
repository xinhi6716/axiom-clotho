use serde_json::{json,Value};
use std::{fs,path::Path,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static COUNT:AtomicUsize=AtomicUsize::new(0);
fn dir()->std::path::PathBuf{
    let p=std::env::temp_dir().join(format!("clotho_factor_band_{}_{}",std::process::id(),COUNT.fetch_add(1,Ordering::Relaxed)));
    fs::create_dir(&p).unwrap();p
}
fn put(p:&Path,n:&str,x:&Value){fs::write(p.join(n),serde_json::to_vec(x).unwrap()).unwrap();}
fn get(p:&Path,n:&str)->Value{serde_json::from_slice(&fs::read(p.join(n)).unwrap()).unwrap()}
fn call(p:&Path,c:&[&str])->Output{Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(p).args(c).output().unwrap()}
fn ok(p:&Path,c:&[&str]){let o=call(p,c);assert!(o.status.success(),"{}",String::from_utf8_lossy(&o.stderr));}
fn row(id:&str)->Value{
    json!({"device_id":id,"factor":[2.,2.],"threshold_a":[10.,10.],
        "currents_a":[[5.],[5.]],"effective_a":[[[10.,10.],[10.,10.]],[[9.,11.],[9.,11.]]]})
}
#[test]
fn registered_band_recovers_synthetic_pair_without_changing_prediction_from_observations(){
    let p=dir();
    put(&p,"q",&json!({"schema_version":"clotho.iv_scale_band_query.v1","rows":[row("a")]}));
    ok(&p,&["compare-iv-scale-band","--input","q","--out","pred"]);
    let x=get(&p,"pred");
    assert_eq!(x["rows"][0]["levels"][0]["joint"],json!([[0,0]]));
    assert_eq!(x["rows"][0]["levels"][1]["pair_counts"],json!([4,4,4]));
    put(&p,"s",&json!({"schema_version":"clotho.iv_scale_band_score.v1","rows":[
        {"query":row("a"),"group_id":"g","observed":[0,null]},
        {"query":row("b"),"group_id":"g","observed":[0,0]},
        {"query":row("c"),"group_id":"h","observed":[null,0]}]}));
    ok(&p,&["score-iv-scale-band","--input","s","--out","metrics"]);
    let m=get(&p,"metrics");
    assert_eq!(m["levels"][0]["joint_covered_rows"],1);
    assert_eq!(m["levels"][0]["wrong_singleton_rows"],json!([2,2,2]));
    assert_eq!(m["levels"][0]["group_macro_coverage_rate"],json!([0.25,0.25,0.25]));
    assert_eq!(m["levels"][1]["joint_covered_rows"],3);
    assert_eq!(m["first_rescue_rows"],json!([0,2]));
    fs::remove_dir_all(p).unwrap();
}
#[test]
fn rejects_non_nested_or_noncommon_registered_levels(){
    let p=dir(); let mut q=json!({"schema_version":"clotho.iv_scale_band_query.v1","rows":[row("a")]});
    q["rows"][0]["effective_a"][1][1]=json!([10.000000000000002,11.]);
    put(&p,"q",&q);
    assert!(!call(&p,&["compare-iv-scale-band","--input","q","--out","no"]).status.success());
    assert!(!p.join("no").exists());
    let mut b=row("b");b["effective_a"][1][1]=json!([9.,11.000000000000002]);
    put(&p,"s",&json!({"schema_version":"clotho.iv_scale_band_score.v1","rows":[
        {"query":row("a"),"group_id":"g","observed":[0,null]},
        {"query":b,"group_id":"h","observed":[0,0]}]}));
    assert!(!call(&p,&["score-iv-scale-band","--input","s","--out","no"]).status.success());
    assert!(!p.join("no").exists());
    fs::remove_dir_all(p).unwrap();
}
